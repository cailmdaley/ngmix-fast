"""Differentiability probe: exact autodiff ∂e/∂g vs finite-difference MetaCal response R.

Compares:
  1. Exact Implicit Function Theorem differentiation through the converged multi-epoch
     Gaussian LM MAP solution:
         ∂θ*/∂g = -(∇²_{θθ} L(θ*; I(0)))⁻¹ · ∂/∂g [∇_θ L(θ*; I(g))]|_{g=0}
     using ONE noshear fit + ONE 2-tangent JVP through the differentiable JAX MetaCal operator.
  2. Exact forward-mode JVP ∂e/∂g through non-iterative GaussMom.
  3. Standard finite-difference MetaCal R_FD = (e(+Δg) - e(-Δg)) / (2 Δg).

Evaluates three regimes:
  (A) Isolated galaxies (noiseless & noisy, fixed selection): measures exact O(Δg²) agreement.
  (B) Selection-cut ensemble (S/N >= 15 & T/T_psf >= 0.5): quantifies missing R_sel for
      pure R_AD, and tests first-order Taylor selection response using (∂SNR/∂g, ∂T/∂g)
      from the same implicit-diff solve!
  (C) Pixel-level blended galaxies + detection/threshold shifts: demonstrates why finite-
      difference MetaCal/MetaDetect remains required for detection & blending response.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jax_ngmix.fitter_jax import (
    _gprior_ba_resid_and_jac,
    fit_gauss_lm_batch,
    fit_gaussmom_batch,
    make_sky_coords,
    psf_template_flux_init,
)
from jax_ngmix.metacal_jax import (
    _QUINTIC_COEFFS_NP,
    LANCZOS15_KRANGE_PIX,
    _build_ktable,
    _maxk_scan_jax,
    _quintic_gather_2d,
    _ring_mask_and_index_np,
    default_pad_and_npix,
    fitgauss_target_sigma_jax,
)


def differentiable_metacal_image_single(
    shear_g: jax.Array,      # (2,) [g1, g2] — differentiable input!
    image: jax.Array,        # (N, N)
    noise: jax.Array,        # (N, N)
    psf: jax.Array,          # (N, N)
    jmat: jax.Array,         # (2, 2)
    sigma_target: jax.Array, # scalar
    npad: int,
    npix: int,
    ring_mask: jax.Array,
    ring_idx: jax.Array,
    qcoeffs: jax.Array,
    with_fixnoise: bool = True,
) -> jax.Array:
    """Smoothly differentiable MetaCal image operator I_mcal(g1, g2) for exact JVP ∂/∂g."""
    n = image.shape[0]
    nhalf = npix // 2 + 1
    lo = (npix - n) // 2

    g1, g2 = shear_g[0], shear_g[1]
    fac = 1.0 / jnp.sqrt(1.0 - g1 * g1 - g2 * g2)
    S = fac * jnp.array([[1.0 + g1, g2], [g2, 1.0 - g1]], dtype=jnp.float64)

    ky_1d = jnp.asarray(2.0 * np.pi * np.fft.fftfreq(npix), dtype=jnp.float64)
    kx_1d = jnp.asarray(2.0 * np.pi * np.fft.rfftfreq(npix), dtype=jnp.float64)
    kxg, kyg = jnp.meshgrid(kx_1d, ky_1d)
    cen_shift = lo + (n - 1.0) / 2.0
    ramp = jnp.exp(-1j * (kxg + kyg) * cen_shift)

    j_t = jmat.T
    j_inv_t = jnp.linalg.inv(jmat).T
    k_sky_x = j_inv_t[0, 0] * kxg + j_inv_t[0, 1] * kyg
    k_sky_y = j_inv_t[1, 0] * kxg + j_inv_t[1, 1] * kyg
    k_sky2 = k_sky_x * k_sky_x + k_sky_y * k_sky_y

    psf_flux = jnp.sum(psf)
    that = psf_flux * jnp.exp(-0.5 * (sigma_target * sigma_target) * k_sky2)
    tr = that * ramp

    t_psf = _build_ktable(psf, npad, jnp.float64)
    psf_maxk = jax.lax.stop_gradient(_maxk_scan_jax(t_psf, psf_flux, npad, ring_mask, ring_idx))
    t_img = _build_ktable(image, npad, jnp.float64)
    img_maxk = jax.lax.stop_gradient(
        jnp.minimum(_maxk_scan_jax(t_img, jnp.sum(image), npad, ring_mask, ring_idx), psf_maxk)
    )

    M = j_t @ S @ j_inv_t
    kx_A = M[0, 0] * kxg + M[0, 1] * kyg
    ky_A = M[1, 0] * kxg + M[1, 1] * kyg
    arg2_A = jax.lax.stop_gradient(kx_A * kx_A + ky_A * ky_A)

    den = _quintic_gather_2d(t_psf, kx_A, ky_A, npad, qcoeffs)
    den_safe = jnp.where(jnp.abs(den) > 1e-30, den, 1.0 + 0.0j)
    fA = jnp.where((arg2_A <= img_maxk * img_maxk) & (jnp.abs(den) > 1e-30), tr / den_safe, 0.0 + 0.0j)
    gA = _quintic_gather_2d(t_img, kx_A, ky_A, npad, qcoeffs)
    im_gal = jnp.fft.irfft2(gA * fA, s=(npix, npix), axes=(-2, -1))[lo : lo + n, lo : lo + n]

    if not with_fixnoise:
        return im_gal

    noise_rot = jnp.rot90(noise, k=1)
    t_noi = _build_ktable(noise_rot, npad, jnp.float64)
    noi_maxk = jax.lax.stop_gradient(
        jnp.minimum(_maxk_scan_jax(t_noi, jnp.sum(noise_rot), npad, ring_mask, ring_idx), psf_maxk)
    )
    fN = jnp.where((arg2_A <= noi_maxk * noi_maxk) & (jnp.abs(den) > 1e-30), tr / den_safe, 0.0 + 0.0j)
    gN = _quintic_gather_2d(t_noi, kx_A, ky_A, npad, qcoeffs)
    im_noi = jnp.fft.irfft2(gN * fN, s=(npix, npix), axes=(-2, -1))[lo : lo + n, lo : lo + n]
    return im_gal + jnp.rot90(im_noi, k=3)


def make_autodiff_response_fn(
    stamp_size: int,
    pixel_scale: float = 0.187,
    g_sigma: float = 0.4,
    with_fixnoise: bool = True,
    gaussmom_fwhm: float = 1.2,
):
    """Build JIT-compiled exact AD response calculators for both Gauss LM (IFT) and GaussMom (JVP)."""
    npad, npix = default_pad_and_npix(stamp_size)
    rm_np, ri_np = _ring_mask_and_index_np(npad)
    ring_mask = jnp.asarray(rm_np)
    ring_idx = jnp.asarray(ri_np)
    qcoeffs = jnp.asarray(_QUINTIC_COEFFS_NP, dtype=jnp.float64)

    def mcal_epochs_for_g(shear_g, images, noises, psfs, jacobs, sigmas):
        return jax.vmap(
            lambda im, no, ps, jm, sg: differentiable_metacal_image_single(
                shear_g, im, no, ps, jm, sg, npad, npix, ring_mask, ring_idx, qcoeffs, with_fixnoise
            )
        )(images, noises, psfs, jacobs, sigmas)

    def map_loss(pars, shear_g, images, noises, psfs, mcal_wts, jacobs, vs, us, areas, sigmas):
        """Exact MAP negative log-posterior L(pars; I_mcal(shear_g))."""
        ims_g = mcal_epochs_for_g(shear_g, images, noises, psfs, jacobs, sigmas)
        cv, cu, g1, g2, T, F = pars[0], pars[1], pars[2], pars[3], pars[4], pars[5]
        gsq = g1 * g1 + g2 * g2
        e1 = 2.0 * g1 / (1.0 + gsq)
        e2 = 2.0 * g2 / (1.0 + gsq)
        psf_irr = sigmas * sigmas
        irr = 0.5 * T * (1.0 - e1) + psf_irr
        irc = 0.5 * T * e2
        icc = 0.5 * T * (1.0 + e1) + psf_irr
        det = irr * icc - irc * irc
        idet = 1.0 / det
        drr, drc, dcc = irr * idet, irc * idet, icc * idet
        norm = 1.0 / (2.0 * np.pi * jnp.sqrt(det))

        dv = vs - cv
        du = us - cu
        chi2 = (
            dcc[:, None, None] * dv * dv
            + drr[:, None, None] * du * du
            - 2.0 * drc[:, None, None] * dv * du
        )
        mod = F * areas[:, None, None] * norm[:, None, None] * jnp.exp(-0.5 * jnp.clip(chi2, 0.0, 200.0))
        data_loss = 0.5 * jnp.sum((mod - ims_g) ** 2 * mcal_wts)

        # Priors
        r1, r2, _, _, _, _ = _gprior_ba_resid_and_jac(g1, g2, g_sigma)
        pri_loss = 0.5 * (cv * cv + cu * cu) / (pixel_scale * pixel_scale) + 0.5 * (r1 * r1 + r2 * r2)
        return data_loss + pri_loss

    grad_theta = jax.grad(map_loss, argnums=0)
    hess_theta = jax.jacfwd(grad_theta, argnums=0)
    cross_g = jax.jacfwd(grad_theta, argnums=1)

    def s2n_fn(pars, shear_g, images, noises, psfs, mcal_wts, jacobs, vs, us, areas, sigmas):
        ims_g = mcal_epochs_for_g(shear_g, images, noises, psfs, jacobs, sigmas)
        cv, cu, g1, g2, T, F = pars[0], pars[1], pars[2], pars[3], pars[4], pars[5]
        gsq = g1 * g1 + g2 * g2
        e1 = 2.0 * g1 / (1.0 + gsq)
        e2 = 2.0 * g2 / (1.0 + gsq)
        psf_irr = sigmas * sigmas
        irr = 0.5 * T * (1.0 - e1) + psf_irr
        irc = 0.5 * T * e2
        icc = 0.5 * T * (1.0 + e1) + psf_irr
        det = irr * icc - irc * irc
        idet = 1.0 / det
        drr, drc, dcc = irr * idet, irc * idet, icc * idet
        norm = 1.0 / (2.0 * np.pi * jnp.sqrt(det))
        dv = vs - cv
        du = us - cu
        chi2 = (
            dcc[:, None, None] * dv * dv
            + drr[:, None, None] * du * du
            - 2.0 * drc[:, None, None] * dv * du
        )
        mod = F * areas[:, None, None] * norm[:, None, None] * jnp.exp(-0.5 * jnp.clip(chi2, 0.0, 200.0))
        num = jnp.sum(ims_g * mod * mcal_wts)
        den = jnp.sum(mod * mod * mcal_wts)
        return num / jnp.sqrt(jnp.maximum(den, 1e-30))

    def gaussmom_e_for_g(shear_g, images, noises, psfs, mcal_wts, jacobs, vs, us, areas, sigmas):
        ims_g = mcal_epochs_for_g(shear_g, images, noises, psfs, jacobs, sigmas)
        gm = fit_gaussmom_batch(
            ims_g[None], mcal_wts[None], vs[None], us[None], areas[None], fwhm=gaussmom_fwhm
        )
        return gm["e"][0]

    jac_gaussmom = jax.jacfwd(gaussmom_e_for_g, argnums=0)

    @jax.jit
    def probe_batch(images, noises, psfs, weights, jacobs, offsets):
        """For a batch (B, E, N, N), return BOTH exact AD responses and FD MetaCal responses."""
        B, E, N, _ = images.shape
        sigmas = jax.vmap(jax.vmap(fitgauss_target_sigma_jax))(psfs, jacobs)
        nvf = 2.0 if with_fixnoise else 1.0
        mcal_wts = weights / nvf
        vs, us, areas = make_sky_coords(N, jacobs, offsets)
        g0 = jnp.zeros((2,), dtype=jnp.float64)

        # Build the 5 finite-difference sheared views for direct apples-to-apples comparison
        shears_5 = jnp.array(
            [[0.0, 0.0], [0.01, 0.0], [-0.01, 0.0], [0.0, 0.01], [0.0, -0.01]], dtype=jnp.float64
        )

        def build_5_one(im, no, ps, jm, sg):
            return jax.vmap(lambda s: mcal_epochs_for_g(s, im, no, ps, jm, sg))(shears_5)

        mcal_ims_5 = jax.vmap(build_5_one)(images, noises, psfs, jacobs, sigmas)  # (B, 5, E, N, N)

        # 1. Fit Gauss LM on noshear + all 4 sheared views
        psf_irr = sigmas * sigmas
        psf_irc = jnp.zeros_like(psf_irr)
        psf_icc = psf_irr
        band_ids = jnp.zeros((E,), dtype=jnp.int32)

        f_init = jax.vmap(
            lambda im, wt, v, u, a, pr, px, pc: psf_template_flux_init(
                im, wt, v, u, a, pr, px, pc, band_ids, 1
            )
        )(mcal_ims_5[:, 0], mcal_wts, vs, us, areas, psf_irr, psf_irc, psf_icc)
        init_ns = jnp.zeros((B, 6), dtype=jnp.float64).at[:, 4].set(0.25).at[:, 5:].set(f_init)

        res_ns = fit_gauss_lm_batch(
            mcal_ims_5[:, 0], mcal_wts, vs, us, areas, psf_irr, psf_irc, psf_icc,
            band_ids, 1, init_ns, cen_sigma=pixel_scale, max_iter=35, ftol=1e-10, xtol=1e-10,
        )
        # Fit 4 sheared views warm-started from noshear with tight tol=1e-10
        init_sh = jnp.broadcast_to(res_ns["pars"][:, None, :], (B, 4, 6)).reshape(B * 4, 6)
        res_sh = fit_gauss_lm_batch(
            mcal_ims_5[:, 1:].reshape(B * 4, E, N, N),
            jnp.broadcast_to(mcal_wts[:, None], (B, 4, E, N, N)).reshape(B * 4, E, N, N),
            jnp.broadcast_to(vs[:, None], (B, 4, E, N, N)).reshape(B * 4, E, N, N),
            jnp.broadcast_to(us[:, None], (B, 4, E, N, N)).reshape(B * 4, E, N, N),
            jnp.broadcast_to(areas[:, None], (B, 4, E)).reshape(B * 4, E),
            jnp.broadcast_to(psf_irr[:, None], (B, 4, E)).reshape(B * 4, E),
            jnp.broadcast_to(psf_irc[:, None], (B, 4, E)).reshape(B * 4, E),
            jnp.broadcast_to(psf_icc[:, None], (B, 4, E)).reshape(B * 4, E),
            band_ids, 1, init_sh, cen_sigma=pixel_scale, max_iter=20, ftol=1e-10, xtol=1e-10,
        )
        g_lm = jnp.concatenate([res_ns["g"][:, None, :], res_sh["g"].reshape(B, 4, 2)], axis=1)
        T_lm = jnp.concatenate([res_ns["T"][:, None], res_sh["T"].reshape(B, 4)], axis=1)
        s2n_lm = jnp.concatenate([res_ns["s2n"][:, None], res_sh["s2n"].reshape(B, 4)], axis=1)
        flags_lm = jnp.concatenate([res_ns["flags"][:, None], res_sh["flags"].reshape(B, 4)], axis=1)

        R_lm_fd = jnp.stack(
            [
                jnp.stack([(g_lm[:, 1, 0] - g_lm[:, 2, 0]) / 0.02, (g_lm[:, 3, 0] - g_lm[:, 4, 0]) / 0.02], axis=-1),
                jnp.stack([(g_lm[:, 1, 1] - g_lm[:, 2, 1]) / 0.02, (g_lm[:, 3, 1] - g_lm[:, 4, 1]) / 0.02], axis=-1),
            ],
            axis=-2,
        )

        # 2. Exact Implicit-Diff ∂θ*/∂g and ∂(s2n)/∂g from noshear ONLY!
        def ift_one(pars_star, im, no, ps, wt, jm, v, u, a, sg):
            H = hess_theta(pars_star, g0, im, no, ps, wt, jm, v, u, a, sg)
            Bmat = cross_g(pars_star, g0, im, no, ps, wt, jm, v, u, a, sg)
            dtheta_dg = -jnp.linalg.solve(H + 1e-12 * jnp.eye(6), Bmat)  # (6, 2)
            # Total derivative d(s2n)/dg = ∂s2n/∂g + (∂s2n/∂θ) @ (∂θ*/∂g)
            ds2n_dp = jax.grad(s2n_fn, argnums=0)(pars_star, g0, im, no, ps, wt, jm, v, u, a, sg)
            ds2n_dg_dir = jax.grad(s2n_fn, argnums=1)(pars_star, g0, im, no, ps, wt, jm, v, u, a, sg)
            ds2n_dg = ds2n_dg_dir + ds2n_dp @ dtheta_dg
            return dtheta_dg, ds2n_dg

        dtheta_dg, ds2n_dg = jax.vmap(ift_one)(
            res_ns["pars"], images, noises, psfs, mcal_wts, jacobs, vs, us, areas, sigmas
        )
        R_lm_ad = dtheta_dg[:, 2:4, :]  # (B, 2, 2)

        # 3. GaussMom exact JVP vs FD
        gm_5 = fit_gaussmom_batch(
            mcal_ims_5.reshape(B * 5, E, N, N),
            jnp.broadcast_to(mcal_wts[:, None], (B, 5, E, N, N)).reshape(B * 5, E, N, N),
            jnp.broadcast_to(vs[:, None], (B, 5, E, N, N)).reshape(B * 5, E, N, N),
            jnp.broadcast_to(us[:, None], (B, 5, E, N, N)).reshape(B * 5, E, N, N),
            jnp.broadcast_to(areas[:, None], (B, 5, E)).reshape(B * 5, E),
            fwhm=gaussmom_fwhm,
        )
        e_gm = gm_5["e"].reshape(B, 5, 2)
        R_gm_fd = jnp.stack(
            [
                jnp.stack([(e_gm[:, 1, 0] - e_gm[:, 2, 0]) / 0.02, (e_gm[:, 3, 0] - e_gm[:, 4, 0]) / 0.02], axis=-1),
                jnp.stack([(e_gm[:, 1, 1] - e_gm[:, 2, 1]) / 0.02, (e_gm[:, 3, 1] - e_gm[:, 4, 1]) / 0.02], axis=-1),
            ],
            axis=-2,
        )
        R_gm_ad = jax.vmap(
            lambda im, no, ps, wt, jm, v, u, a, sg: jac_gaussmom(
                g0, im, no, ps, wt, jm, v, u, a, sg
            )
        )(images, noises, psfs, mcal_wts, jacobs, vs, us, areas, sigmas)

        T_psf_reconv = jnp.mean(2.0 * psf_irr, axis=1)
        return {
            "g_lm": g_lm,
            "T_lm": T_lm,
            "s2n_lm": s2n_lm,
            "flags_lm": flags_lm,
            "R_lm_fd": R_lm_fd,
            "R_lm_ad": R_lm_ad,
            "dT_dg_ad": dtheta_dg[:, 4, :],
            "ds2n_dg_ad": ds2n_dg,
            "T_psf_reconv": T_psf_reconv,
            "e_gm": e_gm,
            "R_gm_fd": R_gm_fd,
            "R_gm_ad": R_gm_ad,
        }

    return probe_batch
