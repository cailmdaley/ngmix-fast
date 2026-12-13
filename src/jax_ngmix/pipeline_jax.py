"""End-to-end batched JAX MetaCal + multi-epoch/multi-band fitter pipeline (Path B).

Combines:
  1. Batched original PSF Gaussian fit (matching ShapePipe *_psf_orig columns)
  2. Batched JAX MetaCal (FusionFilter or fixnoise, fitgauss or azgauss, arbitrary WCS)
  3. Analytic reconvolution PSF moments (eliminating ShapePipe's 25x redundant LM fits)
  4. Batched multi-epoch, multi-band galaxy fitter (Gauss LM, GaussMom, or BDF LM)
     with symmetric noshear -> {1p, 1m, 2p, 2m} warm-starting!
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jax_ngmix.fitter_jax import (
    fit_bdf_lm_batch,
    fit_gauss_lm_batch,
    fit_gaussmom_batch,
    fit_psf_gauss_batch,
    make_sky_coords,
    psf_template_flux_init,
)
from jax_ngmix.metacal_jax import (
    METACAL_TYPES,
    SHEAR_STEP,
    make_batched_metacal_fn,
)


def make_batched_pipeline_fn(
    stamp_size: int,
    band_ids: np.ndarray,
    n_bands: int,
    pixel_scale: float = 0.187,
    mode: str = "fusion",
    psf_mode: str = "fitgauss",
    gal_model: str = "gauss",
    fp32_mcal: bool = False,
    compute_orig_psf: bool = True,
    step: float = SHEAR_STEP,
    max_iter_ns: int = 30,
    max_iter_sh: int = 18,
    gaussmom_fwhm: float = 1.2,
    use_warmstart: bool = True,
):
    """Build a single JIT-compiled end-to-end batched JAX MetaCal + Fit pipeline.

    Input shapes:
      images:  (B, E, N, N) float64
      noises:  (B, E, N, N) float64
      psfs:    (B, E, N, N) float64
      weights: (B, E, N, N) float64
      jacobs:  (B, E, 2, 2) float64  [[dudx, dudy], [dvdx, dvdy]]
      offsets: (B, E, 2)    float64  [off_row, off_col]
    """
    mcal_fn = make_batched_metacal_fn(
        stamp_size=stamp_size,
        mode=mode,
        psf_mode=psf_mode,
        fp32=fp32_mcal,
        step=step,
    )
    band_ids_j = jnp.asarray(band_ids, dtype=jnp.int32)
    P = 5 + n_bands

    @jax.jit
    def run_pipeline(images, noises, psfs, weights, jacobs, offsets):
        B, E, N, _ = images.shape

        # 1. Original PSF fit (matching ShapePipe average_original_psf)
        if compute_orig_psf:
            orig_psf = fit_psf_gauss_batch(psfs, jacobs, cen_sigma=pixel_scale)
            raw_w = jnp.sum(weights, axis=(2, 3)) * (orig_psf["flags"] == 0)
            wsum_o = jnp.maximum(jnp.sum(raw_w, axis=1), 1e-30)
            g_psf_orig = jnp.sum(orig_psf["g"] * raw_w[:, :, None], axis=1) / wsum_o[:, None]
            T_psf_orig = jnp.sum(orig_psf["T"] * raw_w, axis=1) / wsum_o
        else:
            g_psf_orig = jnp.zeros((B, 2), dtype=jnp.float64)
            T_psf_orig = jnp.zeros((B,), dtype=jnp.float64)

        # 2. Batched MetaCal (5 views x E epochs)
        mcal_ims, mcal_wts, reconv_sig, nvf = mcal_fn(images, noises, psfs, weights, jacobs)

        # Analytic reconvolution PSF second moments (round Gaussian: irr = icc = sig^2, irc = 0)
        psf_irr = reconv_sig * reconv_sig
        psf_icc = psf_irr
        psf_irc = jnp.zeros_like(psf_irr)

        # Weight-averaged reconvolution PSF size T_psf_reconv (matches average_multiepoch_psf)
        mw_sum = jnp.sum(mcal_wts, axis=(2, 3))
        T_psf_reconv = jnp.sum((2.0 * psf_irr) * mw_sum, axis=1) / jnp.maximum(
            jnp.sum(mw_sum, axis=1), 1e-30
        )

        # Sky coordinates (shared across all 5 metacal views!)
        vs, us, areas = make_sky_coords(N, jacobs, offsets)

        # 3. Galaxy measurement across all 5 metacal views
        if gal_model == "gaussmom":
            # Flatten (B, 5) -> (5*B,) and run exact non-iterative GaussMom
            ims_5 = mcal_ims.reshape(B * 5, E, N, N)
            wts_5 = jnp.broadcast_to(mcal_wts[:, None, :, :, :], (B, 5, E, N, N)).reshape(B * 5, E, N, N)
            vs_5 = jnp.broadcast_to(vs[:, None, :, :, :], (B, 5, E, N, N)).reshape(B * 5, E, N, N)
            us_5 = jnp.broadcast_to(us[:, None, :, :, :], (B, 5, E, N, N)).reshape(B * 5, E, N, N)
            ar_5 = jnp.broadcast_to(areas[:, None, :], (B, 5, E)).reshape(B * 5, E)
            gm = fit_gaussmom_batch(ims_5, wts_5, vs_5, us_5, ar_5, fwhm=gaussmom_fwhm)
            g_all = gm["g"].reshape(B, 5, 2)
            T_all = gm["T"].reshape(B, 5)
            s2n_all = gm["s2n"].reshape(B, 5)
            flags_all = gm["flags"].reshape(B, 5)
            flux_all = gm["flux"].reshape(B, 5, 1)
            niter_all = jnp.ones((B, 5), dtype=jnp.int32)
        elif gal_model == "bdf":
            # Analytic PSF-template flux init on noshear
            f_init = jax.vmap(
                lambda im, wt, v, u, a, pr, px, pc: psf_template_flux_init(
                    im, wt, v, u, a, pr, px, pc, band_ids_j, n_bands
                )
            )(mcal_ims[:, 0], mcal_wts, vs, us, areas, psf_irr, psf_irc, psf_icc)
            init6 = jnp.zeros((B, 6 + n_bands), dtype=jnp.float64)
            init6 = init6.at[:, 4].set(0.25)
            init6 = init6.at[:, 5].set(0.5)
            init6 = init6.at[:, 6:].set(f_init)

            res_ns = fit_bdf_lm_batch(
                mcal_ims[:, 0], mcal_wts, vs, us, areas, psf_irr, psf_irc, psf_icc,
                band_ids_j, n_bands, init6, cen_sigma=pixel_scale, max_iter=20,
            )
            init_sh = jnp.where((res_ns["flags"] == 0)[:, None], res_ns["pars"], init6)
            init_sh4 = jnp.broadcast_to(init_sh[:, None, :], (B, 4, 6 + n_bands)).reshape(B * 4, 6 + n_bands)
            ims_sh = mcal_ims[:, 1:].reshape(B * 4, E, N, N)
            wts_4 = jnp.broadcast_to(mcal_wts[:, None], (B, 4, E, N, N)).reshape(B * 4, E, N, N)
            vs_4 = jnp.broadcast_to(vs[:, None], (B, 4, E, N, N)).reshape(B * 4, E, N, N)
            us_4 = jnp.broadcast_to(us[:, None], (B, 4, E, N, N)).reshape(B * 4, E, N, N)
            ar_4 = jnp.broadcast_to(areas[:, None], (B, 4, E)).reshape(B * 4, E)
            pr_4 = jnp.broadcast_to(psf_irr[:, None], (B, 4, E)).reshape(B * 4, E)
            px_4 = jnp.broadcast_to(psf_irc[:, None], (B, 4, E)).reshape(B * 4, E)
            pc_4 = jnp.broadcast_to(psf_icc[:, None], (B, 4, E)).reshape(B * 4, E)
            res_sh = fit_bdf_lm_batch(
                ims_sh, wts_4, vs_4, us_4, ar_4, pr_4, px_4, pc_4,
                band_ids_j, n_bands, init_sh4, cen_sigma=pixel_scale, max_iter=12,
            )
            g_all = jnp.concatenate([res_ns["g"][:, None, :], res_sh["g"].reshape(B, 4, 2)], axis=1)
            T_all = jnp.concatenate([res_ns["T"][:, None], res_sh["T"].reshape(B, 4)], axis=1)
            flux_all = jnp.concatenate([res_ns["flux"][:, None, :], res_sh["flux"].reshape(B, 4, n_bands)], axis=1)
            flags_all = jnp.concatenate([res_ns["flags"][:, None], res_sh["flags"].reshape(B, 4)], axis=1)
            s2n_all = jnp.zeros((B, 5), dtype=jnp.float64)
            niter_all = jnp.full((B, 5), 20, dtype=jnp.int32)
        else:
            # Production ShapePipe model='gauss'
            # Analytic PSF-template flux init on noshear
            f_init = jax.vmap(
                lambda im, wt, v, u, a, pr, px, pc: psf_template_flux_init(
                    im, wt, v, u, a, pr, px, pc, band_ids_j, n_bands
                )
            )(mcal_ims[:, 0], mcal_wts, vs, us, areas, psf_irr, psf_irc, psf_icc)
            init_ns = jnp.zeros((B, P), dtype=jnp.float64)
            init_ns = init_ns.at[:, 4].set(0.25)
            init_ns = init_ns.at[:, 5:].set(f_init)

            if use_warmstart:
                # Step 3a: Fit noshear (B lanes)
                res_ns = fit_gauss_lm_batch(
                    images=mcal_ims[:, 0],
                    weights=mcal_wts,
                    vs=vs,
                    us=us,
                    areas=areas,
                    psf_irr=psf_irr,
                    psf_irc=psf_irc,
                    psf_icc=psf_icc,
                    band_ids=band_ids_j,
                    n_bands=n_bands,
                    init_pars=init_ns,
                    cen_sigma=pixel_scale,
                    max_iter=max_iter_ns,
                )
                # Step 3b: Symmetric warm-start of 1p, 1m, 2p, 2m from converged noshear!
                init_sh_1 = jnp.where((res_ns["flags"] == 0)[:, None], res_ns["pars"], init_ns)
                init_sh = jnp.broadcast_to(init_sh_1[:, None, :], (B, 4, P)).reshape(B * 4, P)
                ims_sh = mcal_ims[:, 1:].reshape(B * 4, E, N, N)
                wts_4 = jnp.broadcast_to(mcal_wts[:, None], (B, 4, E, N, N)).reshape(B * 4, E, N, N)
                vs_4 = jnp.broadcast_to(vs[:, None], (B, 4, E, N, N)).reshape(B * 4, E, N, N)
                us_4 = jnp.broadcast_to(us[:, None], (B, 4, E, N, N)).reshape(B * 4, E, N, N)
                ar_4 = jnp.broadcast_to(areas[:, None], (B, 4, E)).reshape(B * 4, E)
                pr_4 = jnp.broadcast_to(psf_irr[:, None], (B, 4, E)).reshape(B * 4, E)
                px_4 = jnp.broadcast_to(psf_irc[:, None], (B, 4, E)).reshape(B * 4, E)
                pc_4 = jnp.broadcast_to(psf_icc[:, None], (B, 4, E)).reshape(B * 4, E)

                res_sh = fit_gauss_lm_batch(
                    images=ims_sh,
                    weights=wts_4,
                    vs=vs_4,
                    us=us_4,
                    areas=ar_4,
                    psf_irr=pr_4,
                    psf_irc=px_4,
                    psf_icc=pc_4,
                    band_ids=band_ids_j,
                    n_bands=n_bands,
                    init_pars=init_sh,
                    cen_sigma=pixel_scale,
                    max_iter=max_iter_sh,
                )
                g_all = jnp.concatenate([res_ns["g"][:, None, :], res_sh["g"].reshape(B, 4, 2)], axis=1)
                T_all = jnp.concatenate([res_ns["T"][:, None], res_sh["T"].reshape(B, 4)], axis=1)
                s2n_all = jnp.concatenate([res_ns["s2n"][:, None], res_sh["s2n"].reshape(B, 4)], axis=1)
                flux_all = jnp.concatenate([res_ns["flux"][:, None, :], res_sh["flux"].reshape(B, 4, n_bands)], axis=1)
                flags_all = jnp.concatenate([res_ns["flags"][:, None], res_sh["flags"].reshape(B, 4)], axis=1)
                niter_all = jnp.concatenate([res_ns["niter"][:, None], res_sh["niter"].reshape(B, 4)], axis=1)
            else:
                init_5 = jnp.broadcast_to(init_ns[:, None, :], (B, 5, P)).reshape(B * 5, P)
                ims_5 = mcal_ims.reshape(B * 5, E, N, N)
                wts_5 = jnp.broadcast_to(mcal_wts[:, None], (B, 5, E, N, N)).reshape(B * 5, E, N, N)
                vs_5 = jnp.broadcast_to(vs[:, None], (B, 5, E, N, N)).reshape(B * 5, E, N, N)
                us_5 = jnp.broadcast_to(us[:, None], (B, 5, E, N, N)).reshape(B * 5, E, N, N)
                ar_5 = jnp.broadcast_to(areas[:, None], (B, 5, E)).reshape(B * 5, E)
                pr_5 = jnp.broadcast_to(psf_irr[:, None], (B, 5, E)).reshape(B * 5, E)
                px_5 = jnp.broadcast_to(psf_irc[:, None], (B, 5, E)).reshape(B * 5, E)
                pc_5 = jnp.broadcast_to(psf_icc[:, None], (B, 5, E)).reshape(B * 5, E)
                res_5 = fit_gauss_lm_batch(
                    images=ims_5, weights=wts_5, vs=vs_5, us=us_5, areas=ar_5,
                    psf_irr=pr_5, psf_irc=px_5, psf_icc=pc_5,
                    band_ids=band_ids_j, n_bands=n_bands, init_pars=init_5,
                    cen_sigma=pixel_scale, max_iter=max_iter_ns,
                )
                g_all = res_5["g"].reshape(B, 5, 2)
                T_all = res_5["T"].reshape(B, 5)
                s2n_all = res_5["s2n"].reshape(B, 5)
                flux_all = res_5["flux"].reshape(B, 5, n_bands)
                flags_all = res_5["flags"].reshape(B, 5)
                niter_all = res_5["niter"].reshape(B, 5)

        # Compute 2x2 MetaCal response R = [[R11, R12], [R21, R22]]
        # Order: 0=noshear, 1=1p, 2=1m, 3=2p, 4=2m
        R11 = (g_all[:, 1, 0] - g_all[:, 2, 0]) / (2.0 * step)
        R21 = (g_all[:, 1, 1] - g_all[:, 2, 1]) / (2.0 * step)
        R12 = (g_all[:, 3, 0] - g_all[:, 4, 0]) / (2.0 * step)
        R22 = (g_all[:, 3, 1] - g_all[:, 4, 1]) / (2.0 * step)
        R = jnp.stack([jnp.stack([R11, R12], axis=-1), jnp.stack([R21, R22], axis=-1)], axis=-2)

        return {
            "g": g_all,                 # (B, 5, 2)
            "T": T_all,                 # (B, 5)
            "s2n": s2n_all,             # (B, 5)
            "flux": flux_all,           # (B, 5, n_bands)
            "flags": flags_all,         # (B, 5)
            "mcal_flags": jnp.any(flags_all != 0, axis=1).astype(jnp.int32),
            "R": R,                     # (B, 2, 2)
            "nvf": nvf,                 # (B, E)
            "T_psf_reconv": T_psf_reconv,
            "g_psf_orig": g_psf_orig,
            "T_psf_orig": T_psf_orig,
            "niter": niter_all,
        }

    return run_pipeline
