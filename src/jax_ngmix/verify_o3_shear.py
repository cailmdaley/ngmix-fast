"""Verify exact O(gamma^2 - h^2) third-order reduced-shear scaling on noiseless MetaCal.

Sheldon & Huff (2017): for reduced shear g_obs(gamma) = g0 + R*gamma + c3*gamma^3,
finite-difference MetaCal with step h=0.01 yields:
    m(gamma, h) = (c3 / R) * (gamma^2 - h^2).
Therefore:
  - at gamma = 0.02, h = 0.01: gamma^2 - h^2 = +3e-4 -> m ~ +3.3e-4 (identical in stock ngmix & JAX!)
  - at gamma = 0.01 = h:       gamma^2 - h^2 = 0     -> |m| < 1e-5!
  - at gamma = 0.005, h = 0.01: gamma^2 - h^2 = -0.75e-4 -> m ~ -0.83e-4!
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from jax_ngmix.pipeline_jax import make_batched_pipeline_fn
from jax_ngmix.synthetic import generate_synthetic_galaxy, pack_batch_arrays
from jax_ngmix.verify_parity import _paired_m_bootstrap, _pack_single_list, _run_stock_ngmix_single


def main():
    n_pairs = 64
    out = {"step_h": 0.01, "n_pairs": n_pairs, "gammas": {}}

    pipe64 = None
    pipe32 = None
    pipe_fix = None

    for gamma in (0.005, 0.01, 0.02):
        gp_list = [
            generate_synthetic_galaxy(
                i + 1, seed=10000 + i, stamp_size=51, bands=("r",), n_r_epochs=5,
                applied_shear=(+gamma, 0.0), noiseless=True, with_uberseg=False,
            )
            for i in range(n_pairs)
        ]
        gm_list = [
            generate_synthetic_galaxy(
                i + 1, seed=10000 + i, stamp_size=51, bands=("r",), n_r_epochs=5,
                applied_shear=(-gamma, 0.0), noiseless=True, with_uberseg=False,
            )
            for i in range(n_pairs)
        ]
        bp, bm = pack_batch_arrays(gp_list), pack_batch_arrays(gm_list)
        if pipe64 is None:
            pipe64 = make_batched_pipeline_fn(51, bp["band_ids"], 1, bp["pixel_scale"], mode="fusion", fp32_mcal=False, compute_orig_psf=False)
            pipe32 = make_batched_pipeline_fn(51, bp["band_ids"], 1, bp["pixel_scale"], mode="fusion", fp32_mcal=True, compute_orig_psf=False)
            pipe_fix = make_batched_pipeline_fn(51, bp["band_ids"], 1, bp["pixel_scale"], mode="fixnoise", fp32_mcal=False, compute_orig_psf=False)

        def eval_p(pipe):
            rp = pipe(jnp.asarray(bp["images"]), jnp.asarray(bp["noises"]), jnp.asarray(bp["psfs"]), jnp.asarray(bp["weights"]), jnp.asarray(bp["jacobs"]), jnp.asarray(bp["offsets"]))
            rm = pipe(jnp.asarray(bm["images"]), jnp.asarray(bm["noises"]), jnp.asarray(bm["psfs"]), jnp.asarray(bm["weights"]), jnp.asarray(bm["jacobs"]), jnp.asarray(bm["offsets"]))
            ok = (np.asarray(rp["mcal_flags"]) == 0) & (np.asarray(rm["mcal_flags"]) == 0)
            return _paired_m_bootstrap(
                np.asarray(rp["g"])[ok, 0, 0], np.asarray(rm["g"])[ok, 0, 0],
                np.asarray(rp["R"])[ok, 0, 0], np.asarray(rm["R"])[ok, 0, 0],
                gamma,
            )

        rec = {
            "gamma": gamma,
            "gamma2_minus_h2": float(gamma**2 - 0.01**2),
            "jax_fusion_fp64": eval_p(pipe64),
            "jax_fusion_fp32m": eval_p(pipe32),
            "jax_fixnoise_fp64": eval_p(pipe_fix),
        }

        # Match stock ngmix on first 16 pairs (GalSim rejects all-zero noise image; add 1e-12 floor to noise only)
        def _with_tiny_noise(gal, idx):
            import copy
            g2 = copy.deepcopy(gal)
            rng_n = np.random.RandomState(9000 + idx)
            g2.noises = [[rng_n.normal(0.0, 1e-12, size=arr.shape) for arr in b] for b in g2.noises]
            return g2

        sp = _pack_single_list([_run_stock_ngmix_single(_with_tiny_noise(g, i), "fusion") for i, g in enumerate(gp_list[:16])])
        sm = _pack_single_list([_run_stock_ngmix_single(_with_tiny_noise(g, i), "fusion") for i, g in enumerate(gm_list[:16])])
        ok_s = (sp["flags"].sum(axis=1) == 0) & (sm["flags"].sum(axis=1) == 0)
        rec["stock_fusion_16p"] = _paired_m_bootstrap(
            sp["g"][ok_s, 0, 0], sm["g"][ok_s, 0, 0], sp["R11"][ok_s], sm["R11"][ok_s], gamma
        )

        # Also eval JAX fp64 on exact same 16 pairs
        bp16, bm16 = pack_batch_arrays(gp_list[:16]), pack_batch_arrays(gm_list[:16])
        rp16 = pipe64(jnp.asarray(bp16["images"]), jnp.asarray(bp16["noises"]), jnp.asarray(bp16["psfs"]), jnp.asarray(bp16["weights"]), jnp.asarray(bp16["jacobs"]), jnp.asarray(bp16["offsets"]))
        rm16 = pipe64(jnp.asarray(bm16["images"]), jnp.asarray(bm16["noises"]), jnp.asarray(bm16["psfs"]), jnp.asarray(bm16["weights"]), jnp.asarray(bm16["jacobs"]), jnp.asarray(bm16["offsets"]))
        ok16 = (np.asarray(rp16["mcal_flags"]) == 0) & (np.asarray(rm16["mcal_flags"]) == 0)
        rec["jax_fusion_fp64_16p"] = _paired_m_bootstrap(
            np.asarray(rp16["g"])[ok16, 0, 0], np.asarray(rm16["g"])[ok16, 0, 0],
            np.asarray(rp16["R"])[ok16, 0, 0], np.asarray(rm16["R"])[ok16, 0, 0], gamma
        )

        out["gammas"][f"{gamma:.3f}"] = rec
        print(
            f"  gamma={gamma:.3f} (g^2-h^2={gamma**2 - 0.01**2:+.2e}): "
            f"JAX64 m={rec['jax_fusion_fp64']['m']:+.2e}±{rec['jax_fusion_fp64']['m_err']:.1e} | "
            f"JAX32m m={rec['jax_fusion_fp32m']['m']:+.2e} | "
            f"16p Stock={rec['stock_fusion_16p']['m']:+.2e} vs JAX64={rec['jax_fusion_fp64_16p']['m']:+.2e}"
        )

    out_path = Path("/scratch/cdaley/ngmix-jax-redesign/results/noiseless_gamma_scaling.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[verify_o3_shear] Saved -> {out_path}")


if __name__ == "__main__":
    main()
