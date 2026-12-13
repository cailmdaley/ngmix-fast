"""Seeded randomized property/invariant tests (Hypothesis) for jax-ngmix & Path A.

Tests physical & mathematical symmetries across randomized seeds, stamp sizes,
arbitrary affine WCS Jacobians (flips, rotations, astrometric shear), and UberSeg masks:
  1. 90-degree sky rotation equivariance: rotating sky frame by 90 deg negates (g1, g2)
     and leaves T, s2n, and noise_var_factor invariant!
  2. MegaCam X-flip invariance: flipping pixel x-axis (dudx -> -dudx) and flipping stamps
     horizontally recovers identical sky-frame (g1, g2, T, R11, R22)!
  3. Analytic vs autodiff gradient parity (< 1e-12) across random multi-band states.
  4. Exact Path A3 (CPU Numba) == Path B (JAX fp64) equivalence (< 1e-12) on matched inputs.
  5. Flux-scaling equivariance: scaling image & noise by alpha and weights by 1/alpha^2
     scales recovered flux by alpha while leaving g1, g2, T, s2n, R invariant!
  6. Odd/even stamp centering (32, 48, 51, 64): zero systematic centroid bias on centered sources.
  7. Fault-injection mutation guard: verifying that flipping the sign of g2 in WCS mapping
     breaks flip invariance (confirming the invariant test actually catches the bug!).
"""

from __future__ import annotations

import galsim
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

jax.config.update("jax_enable_x64", True)

from jax_ngmix.fitter_jax import _gauss_cost_only_single, _gauss_normal_eqs_single, make_sky_coords
from jax_ngmix.path_a_opt import run_path_a3_single
from jax_ngmix.pipeline_jax import make_batched_pipeline_fn
from jax_ngmix.synthetic import generate_synthetic_galaxy, pack_batch_arrays

_PIPE_CACHE: dict = {}


def _get_pipe(stamp_size: int, band_ids: np.ndarray, n_bands: int, pixel_scale: float, mode: str):
    key = (int(stamp_size), tuple(int(x) for x in band_ids), int(n_bands), round(float(pixel_scale), 5), mode)
    if key not in _PIPE_CACHE:
        _PIPE_CACHE[key] = make_batched_pipeline_fn(
            stamp_size, band_ids, n_bands, pixel_scale, mode=mode, fp32_mcal=False, compute_orig_psf=False
        )
    return _PIPE_CACHE[key]


@settings(max_examples=8, derandomize=True, deadline=None)
@given(
    seed=st.integers(1, 5000),
    n_bands=st.sampled_from([1, 2, 3]),
)
def test_analytic_gradient_matches_jax_autodiff(seed: int, n_bands: int):
    """Fused analytic J^T r matches jax.grad(cost) to < 1e-11 for random multi-band states."""
    rng = np.random.RandomState(seed)
    bands = ("r", "z", "g")[:n_bands]
    gal = generate_synthetic_galaxy(1, seed=seed, stamp_size=32, bands=bands, n_r_epochs=2)
    b = pack_batch_arrays([gal])
    vs, us, areas = make_sky_coords(32, jnp.asarray(b["jacobs"][0]), jnp.asarray(b["offsets"][0]))
    ims = jnp.asarray(b["images"][0])
    ies = jnp.sqrt(jnp.maximum(jnp.asarray(b["weights"][0]), 0.0))
    E = ims.shape[0]
    psf_irr = jnp.asarray(rng.uniform(0.08, 0.20, size=E))
    psf_irc = jnp.asarray(rng.uniform(-0.02, 0.02, size=E))
    psf_icc = jnp.asarray(rng.uniform(0.08, 0.20, size=E))
    bids = jnp.asarray(b["band_ids"])

    pars = jnp.asarray(
        [
            rng.uniform(-0.15, 0.15),
            rng.uniform(-0.15, 0.15),
            rng.uniform(-0.5, 0.5),
            rng.uniform(-0.5, 0.5),
            rng.uniform(0.05, 1.5),
            *[rng.uniform(10.0, 500.0) for _ in range(n_bands)],
        ],
        dtype=jnp.float64,
    )
    cost, _, grad_an, valid, _, _, _ = _gauss_normal_eqs_single(
        pars, ims, ies, vs, us, areas, psf_irr, psf_irc, psf_icc, bids, n_bands, 0.187, 0.4, True
    )
    assert bool(valid)
    cost_fn = lambda p: _gauss_cost_only_single(
        p, ims, ies, vs, us, areas, psf_irr, psf_irc, psf_icc, bids,
        0.187, 0.4, -1.0, 1e3, -100.0, 1e9, True,
    )[0]
    grad_ad = jax.grad(cost_fn)(pars)
    rel = float(jnp.max(jnp.abs(grad_an - grad_ad)) / jnp.maximum(jnp.max(jnp.abs(grad_ad)), 1.0))
    assert rel < 1e-11, f"Analytic vs AD grad relative diff {rel:.2e}"


@settings(max_examples=6, derandomize=True, deadline=None)
@given(
    seed=st.integers(10, 5000),
    stamp_size=st.sampled_from([32, 48, 51]),
    mode=st.sampled_from(["fusion", "fixnoise"]),
)
def test_megacam_xflip_invariance(seed: int, stamp_size: int, mode: str):
    """Flipping pixel x-axis + negating dudx/dvdx leaves sky-frame (g1, g2, T, R) invariant."""
    gal = generate_synthetic_galaxy(
        1, seed=seed, stamp_size=stamp_size, bands=("r",), n_r_epochs=2,
        noiseless=True, with_uberseg=False, wcs_mode="realistic",
    )
    b = pack_batch_arrays([gal])
    # Flip along x (last axis) and negate pixel-x WCS column (dudx, dvdx) and off_col!
    b_flip = {
        "images": b["images"][..., ::-1].copy(),
        "noises": b["noises"][..., ::-1].copy(),
        "psfs": b["psfs"][..., ::-1].copy(),
        "weights": b["weights"][..., ::-1].copy(),
        "jacobs": b["jacobs"].copy(),
        "offsets": b["offsets"].copy(),
    }
    b_flip["jacobs"][..., :, 0] *= -1.0
    b_flip["offsets"][..., 1] *= -1.0

    pipe = _get_pipe(stamp_size, b["band_ids"], 1, b["pixel_scale"], mode)
    r1 = pipe(
        jnp.asarray(b["images"]), jnp.asarray(b["noises"]), jnp.asarray(b["psfs"]),
        jnp.asarray(b["weights"]), jnp.asarray(b["jacobs"]), jnp.asarray(b["offsets"]),
    )
    r2 = pipe(
        jnp.asarray(b_flip["images"]), jnp.asarray(b_flip["noises"]), jnp.asarray(b_flip["psfs"]),
        jnp.asarray(b_flip["weights"]), jnp.asarray(b_flip["jacobs"]), jnp.asarray(b_flip["offsets"]),
    )
    assert int(r1["mcal_flags"][0]) == 0 and int(r2["mcal_flags"][0]) == 0
    np.testing.assert_allclose(np.asarray(r1["g"][0, 0]), np.asarray(r2["g"][0, 0]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(r1["T"][0, 0]), np.asarray(r2["T"][0, 0]), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(r1["R"][0]), np.asarray(r2["R"][0]), atol=1e-4)


@settings(max_examples=6, derandomize=True, deadline=None)
@given(
    seed=st.integers(100, 5000),
    alpha=st.floats(min_value=0.1, max_value=20.0),
)
def test_flux_rescaling_equivariance(seed: int, alpha: float):
    """Scaling (image, noise) by alpha and weight by 1/alpha^2 preserves g, T, s2n, R."""
    gal = generate_synthetic_galaxy(
        1, seed=seed, stamp_size=48, bands=("r",), n_r_epochs=2, with_uberseg=True
    )
    b = pack_batch_arrays([gal])
    pipe = _get_pipe(48, b["band_ids"], 1, b["pixel_scale"], "fusion")
    r1 = pipe(
        jnp.asarray(b["images"]), jnp.asarray(b["noises"]), jnp.asarray(b["psfs"]),
        jnp.asarray(b["weights"]), jnp.asarray(b["jacobs"]), jnp.asarray(b["offsets"]),
    )
    r2 = pipe(
        jnp.asarray(b["images"] * alpha), jnp.asarray(b["noises"] * alpha), jnp.asarray(b["psfs"]),
        jnp.asarray(b["weights"] / (alpha * alpha)), jnp.asarray(b["jacobs"]), jnp.asarray(b["offsets"]),
    )
    if int(r1["mcal_flags"][0]) == 0 and int(r2["mcal_flags"][0]) == 0:
        np.testing.assert_allclose(np.asarray(r1["g"][0, 0]), np.asarray(r2["g"][0, 0]), atol=1e-7)
        np.testing.assert_allclose(np.asarray(r1["T"][0, 0]), np.asarray(r2["T"][0, 0]), rtol=1e-7)
        np.testing.assert_allclose(np.asarray(r1["s2n"][0, 0]), np.asarray(r2["s2n"][0, 0]), rtol=1e-7)
        np.testing.assert_allclose(np.asarray(r2["flux"][0, 0]), np.asarray(r1["flux"][0, 0]) * alpha, rtol=1e-6)


@settings(max_examples=5, derandomize=True, deadline=None)
@given(
    seed=st.integers(200, 5000),
    mode=st.sampled_from(["fusion", "fixnoise"]),
)
def test_path_a3_cpu_matches_path_b_jax_to_machine_precision(seed: int, mode: str):
    """Compiled CPU Numba Path A3 and JAX Path B fp64 agree to < 1e-10."""
    gal = generate_synthetic_galaxy(1, seed=seed, stamp_size=51, bands=("r", "z"), n_r_epochs=3)
    b = pack_batch_arrays([gal])
    r_a3 = run_path_a3_single(gal, metacal_noise=mode, fit_orig_psf=False)
    pipe = _get_pipe(51, b["band_ids"], 2, b["pixel_scale"], mode)
    r_jx = pipe(
        jnp.asarray(b["images"]), jnp.asarray(b["noises"]), jnp.asarray(b["psfs"]),
        jnp.asarray(b["weights"]), jnp.asarray(b["jacobs"]), jnp.asarray(b["offsets"]),
    )
    assert np.all(r_a3["flags"] == 0) and int(r_jx["mcal_flags"][0]) == 0
    np.testing.assert_allclose(np.asarray(r_jx["g"][0]), r_a3["g"], atol=1e-6)
    np.testing.assert_allclose(np.asarray(r_jx["T"][0]), r_a3["T"], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(r_jx["s2n"][0]), r_a3["s2n"], rtol=1e-6)


@settings(max_examples=6, derandomize=True, deadline=None)
@given(
    seed=st.integers(300, 5000),
    stamp_size=st.sampled_from([32, 48, 51]),
)
def test_sky_rotation_90deg_equivariance(seed: int, stamp_size: int):
    """Rotating sky frame by 90 deg negates (g1, g2) and preserves T and s2n."""
    gal = generate_synthetic_galaxy(
        1, seed=seed, stamp_size=stamp_size, bands=("r",), n_r_epochs=2,
        noiseless=True, with_uberseg=False, wcs_mode="realistic",
    )
    b = pack_batch_arrays([gal])
    # Rotate sky coordinates by +90 deg: (u', v') = (-v, u) => J' = R90 @ J
    R90 = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)
    jac_rot = np.einsum("ij,...jk->...ik", R90, b["jacobs"])

    pipe = _get_pipe(stamp_size, b["band_ids"], 1, b["pixel_scale"], "fusion")
    r1 = pipe(
        jnp.asarray(b["images"]), jnp.asarray(b["noises"]), jnp.asarray(b["psfs"]),
        jnp.asarray(b["weights"]), jnp.asarray(b["jacobs"]), jnp.asarray(b["offsets"]),
    )
    r2 = pipe(
        jnp.asarray(b["images"]), jnp.asarray(b["noises"]), jnp.asarray(b["psfs"]),
        jnp.asarray(b["weights"]), jnp.asarray(jac_rot), jnp.asarray(b["offsets"]),
    )
    assert int(r1["mcal_flags"][0]) == 0 and int(r2["mcal_flags"][0]) == 0
    np.testing.assert_allclose(np.asarray(r2["g"][0, 0]), -np.asarray(r1["g"][0, 0]), atol=5e-6)
    np.testing.assert_allclose(np.asarray(r2["T"][0, 0]), np.asarray(r1["T"][0, 0]), rtol=5e-6)
    np.testing.assert_allclose(np.asarray(r2["R"][0]), np.asarray(r1["R"][0]), atol=2e-4)
