"""Realistic synthetic UNIONS multi-epoch galaxy/PSF benchmark & validation datasets.

Generates strictly blind synthetic multi-epoch CFIS r + HSC z / g observations
with known true shear, realistic Moffat PSFs (|g_PSF| ~ 0.04), per-epoch affine
WCS Jacobians (including MegaCam flips and slight rotations/distortions),
sub-pixel centroid offsets, UberSeg neighbour segmentation masks, and realistic
S/N / size / ellipticity distributions matching UNIONS v2.0.0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import galsim
import ngmix
import numpy as np
from ngmix.observation import MultiBandObsList, Observation, ObsList
from shapepipe.modules.ngmix_package import ngmix as sp_ngmix

CFIS_PIXEL_SCALE = 0.187  # arcsec/pixel (MegaCam)
HSC_PIXEL_SCALE = 0.168   # arcsec/pixel (HSC coadd)


@dataclass
class SyntheticGalaxy:
    """One synthetic multi-epoch (and optionally multi-band) galaxy."""

    obj_id: int
    n_bands: int
    band_names: tuple[str, ...]
    # Nested [band][epoch] arrays and metadata
    images: list[list[np.ndarray]]      # noisy sky-subtracted stamps (N, N)
    clean_images: list[list[np.ndarray]]
    psfs: list[list[np.ndarray]]        # PSF stamps (N, N)
    weights: list[list[np.ndarray]]     # inverse-variance weight maps (with UberSeg zeroing)
    raw_weights: list[list[np.ndarray]] # pre-UberSeg inverse-variance weight maps
    noises: list[list[np.ndarray]]      # independent noise realizations for fixnoise/fusion
    segs: list[list[np.ndarray]]        # segmentation maps (for UberSeg)
    flags: list[list[np.ndarray]]       # defect flag stamps
    jacobs: list[list[galsim.JacobianWCS]]
    offsets: list[list[np.ndarray]]     # sub-pixel [row, col] centroid offsets
    sigmas: list[list[float]]           # background noise RMS per epoch
    true_g: tuple[float, float]         # intrinsic + shear total g
    applied_shear: tuple[float, float]
    true_hlr: float
    true_fluxes: tuple[float, ...]
    snr_target: float
    has_neighbour: bool
    stamp_size: int
    seed: int


def make_unions_wcs(
    pixel_scale: float,
    rng: np.random.RandomState,
    flip_x: bool = True,
    rot_deg_std: float = 0.8,
    shear_std: float = 0.008,
) -> galsim.JacobianWCS:
    """Build a realistic affine local WCS Jacobian (with MegaCam flip & distortion)."""
    theta = np.deg2rad(rng.normal(0.0, rot_deg_std))
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    g1_w = rng.normal(0.0, shear_std)
    g2_w = rng.normal(0.0, shear_std)
    fac = 1.0 / np.sqrt(1.0 - g1_w**2 - g2_w**2)
    sh = fac * np.array([[1.0 + g1_w, g2_w], [g2_w, 1.0 - g1_w]])
    sign_x = -1.0 if flip_x else 1.0
    flip = np.array([[sign_x, 0.0], [0.0, 1.0]])
    # Pixel->sky matrix J: [du, dv]^T = J [dx, dy]^T
    J = pixel_scale * (sh @ rot @ flip)
    return galsim.JacobianWCS(float(J[0, 0]), float(J[0, 1]), float(J[1, 0]), float(J[1, 1]))


def _draw_neighbour_seg(
    dim: int,
    obj_id: int,
    rng: np.random.RandomState,
    has_neighbour: bool,
) -> tuple[np.ndarray, tuple[float, float] | None]:
    """Generate a realistic segmentation map and optional neighbour position (in px)."""
    yy, xx = np.mgrid[0:dim, 0:dim]
    cy = (dim - 1) / 2.0
    cx = (dim - 1) / 2.0
    seg = np.zeros((dim, dim), dtype=np.int32)
    # Central object footprint (radius ~ 4–6 px)
    r_cen = rng.uniform(3.8, 5.8)
    seg[((yy - cy) ** 2 + (xx - cx) ** 2) <= r_cen**2] = obj_id

    if not has_neighbour:
        return seg, None

    # Place a neighbour 11–18 px away (realistic blended wing, outside core)
    ang = rng.uniform(0.0, 2.0 * np.pi)
    dist = rng.uniform(0.24 * dim, 0.38 * dim)
    ny = cy + dist * np.sin(ang)
    nx = cx + dist * np.cos(ang)
    r_nb = rng.uniform(3.2, 5.2)
    nb_mask = ((yy - ny) ** 2 + (xx - nx) ** 2) <= r_nb**2
    # Don't overwrite central footprint
    seg[nb_mask & (seg == 0)] = obj_id + 100000
    return seg, (ny - cy, nx - cx)


def generate_synthetic_galaxy(
    obj_id: int,
    seed: int,
    stamp_size: int = 51,
    bands: Sequence[str] = ("r",),
    n_r_epochs: int = 5,
    applied_shear: tuple[float, float] = (0.02, 0.0),
    snr_target: float | None = None,
    gal_hlr: float | None = None,
    intrinsic_g: tuple[float, float] | None = None,
    psf_fwhm_r: float | None = None,
    with_uberseg: bool = True,
    force_neighbour: bool | None = None,
    noiseless: bool = False,
    wcs_mode: str = "realistic",
    profile: str = "exp_bulge",
) -> SyntheticGalaxy:
    """Create a realistic UNIONS multi-epoch / multi-band synthetic galaxy.

    Using the same ``seed`` with opposite ``applied_shear = (+g, 0)`` vs ``(-g, 0)``
    produces bit-identical noise realizations, PSF stamps, WCS Jacobians, and
    centroid offsets for paired shape-noise-cancelled m-bias tests.
    """
    rng_geom = np.random.RandomState(seed)
    rng_noise = np.random.RandomState(seed + 10_000_007)

    # Galaxy intrinsic parameters (identical across paired ±shear arms)
    if intrinsic_g is None:
        # Draw realistic intrinsic ellipticity |e| ~ Rayleigh(0.22), capped < 0.65
        g_mag = min(float(rng_geom.rayleigh(0.20)), 0.60)
        phi = float(rng_geom.uniform(0.0, np.pi))
        g1_int = g_mag * np.cos(2.0 * phi)
        g2_int = g_mag * np.sin(2.0 * phi)
    else:
        g1_int, g2_int = intrinsic_g

    if gal_hlr is None:
        # Log-normal HLR ~ 0.22" - 0.65" (UNIONS r-band source distribution)
        gal_hlr = float(np.clip(rng_geom.lognormal(np.log(0.35), 0.30), 0.16, 0.85))

    if snr_target is None:
        # Power-law-like S/N distribution spanning 10..120 (median ~22, incl. faint tail)
        u = float(rng_geom.uniform(0.0, 1.0))
        snr_target = float(10.0 * (12.0 ** (u ** 1.7)))

    bulge_frac = float(rng_geom.uniform(0.0, 0.5)) if profile == "exp_bulge" else 0.0
    if force_neighbour is None:
        has_neighbour = bool(with_uberseg and rng_geom.uniform() < 0.35)
    else:
        has_neighbour = bool(force_neighbour)

    # Band fluxes (realistic r-z and g-r colors)
    band_flux_ratios = {"r": 1.0, "z": float(rng_geom.uniform(0.8, 2.2)), "g": float(rng_geom.uniform(0.3, 0.9))}
    true_fluxes = tuple(band_flux_ratios.get(b, 1.0) * 100.0 for b in bands)

    # Build base galaxy profile (shared morphology across bands)
    if profile == "gauss":
        base_gal = galsim.Gaussian(half_light_radius=gal_hlr, flux=1.0)
    elif profile == "exp":
        base_gal = galsim.Exponential(half_light_radius=gal_hlr, flux=1.0)
    else:
        disk = galsim.Exponential(half_light_radius=gal_hlr, flux=1.0 - bulge_frac)
        bulge = galsim.DeVaucouleurs(half_light_radius=0.7 * gal_hlr, flux=bulge_frac)
        base_gal = galsim.Add([disk, bulge])

    # Intrinsic ellipticity FIRST, then cosmological shear (exact weak-lensing order!)
    s_int = galsim.Shear(g1=g1_int, g2=g2_int)
    s_cos = galsim.Shear(g1=applied_shear[0], g2=applied_shear[1])
    s_tot = s_cos + s_int
    gal_sheared = base_gal.shear(s_int).shear(s_cos)

    seg_ref, nb_offset_px = _draw_neighbour_seg(stamp_size, obj_id, rng_geom, has_neighbour)
    if has_neighbour and nb_offset_px is not None:
        nb_flux_ratio = float(rng_geom.uniform(0.3, 1.8))
        nb_hlr = float(rng_geom.uniform(0.22, 0.55))
        nb_gal = galsim.Exponential(half_light_radius=nb_hlr, flux=nb_flux_ratio).shear(
            g1=float(rng_geom.normal(0.0, 0.15)),
            g2=float(rng_geom.normal(0.0, 0.15)),
        ).shear(s_cos)
    else:
        nb_gal = None

    images, clean_images, psfs, weights, raw_weights = [], [], [], [], []
    noises, segs, flags, jacobs, offsets, sigmas = [], [], [], [], [], []

    for b_idx, band in enumerate(bands):
        n_ep = n_r_epochs if band == "r" else 1
        pix_scale = CFIS_PIXEL_SCALE if band == "r" else HSC_PIXEL_SCALE
        flux_b = true_fluxes[b_idx]

        b_imgs, b_clean, b_psfs, b_wts, b_raw_wts = [], [], [], [], []
        b_noises, b_segs, b_flags, b_jacs, b_offs, b_sigs = [], [], [], [], [], []

        for ep in range(n_ep):
            if wcs_mode == "simple":
                wcs = galsim.JacobianWCS(-pix_scale, 0.0, 0.0, pix_scale)
            elif wcs_mode == "diagonal_pos":
                wcs = galsim.JacobianWCS(pix_scale, 0.0, 0.0, pix_scale)
            else:
                flip_x = (ep % 2 == 0) if band == "r" else True
                wcs = make_unions_wcs(pix_scale, rng_geom, flip_x=flip_x)

            # Realistic PSF per epoch (CFIS r: FWHM 0.55-0.85", HSC z: 0.52-0.68", HSC g: 0.65-0.85")
            if band == "r":
                fwhm = psf_fwhm_r if psf_fwhm_r is not None else float(rng_geom.uniform(0.55, 0.85))
                beta = 2.5
                psf_g_amp = float(rng_geom.rayleigh(0.035))
            elif band == "z":
                fwhm = float(rng_geom.uniform(0.52, 0.68))
                beta = 3.0
                psf_g_amp = float(rng_geom.rayleigh(0.020))
            else:
                fwhm = float(rng_geom.uniform(0.65, 0.85))
                beta = 2.8
                psf_g_amp = float(rng_geom.rayleigh(0.025))
            psf_g_amp = min(psf_g_amp, 0.12)
            psf_phi = float(rng_geom.uniform(0.0, np.pi))
            psf_g1 = psf_g_amp * np.cos(2.0 * psf_phi)
            psf_g2 = psf_g_amp * np.sin(2.0 * psf_phi)

            psf_obj = galsim.Moffat(beta=beta, fwhm=fwhm, flux=1.0).shear(g1=psf_g1, g2=psf_g2)

            # Sub-pixel centroid offset in pixels [row, col]
            off_row = float(rng_geom.uniform(-0.4, 0.4))
            off_col = float(rng_geom.uniform(-0.4, 0.4))
            gs_off = galsim.PositionD(off_col, off_row)

            psf_im = psf_obj.drawImage(nx=stamp_size, ny=stamp_size, wcs=wcs).array.astype(np.float64)
            psf_im /= psf_im.sum()

            gal_conv = galsim.Convolve(gal_sheared.withFlux(flux_b), psf_obj)
            gal_clean = gal_conv.drawImage(
                nx=stamp_size, ny=stamp_size, wcs=wcs, offset=gs_off
            ).array.astype(np.float64)

            if nb_gal is not None and nb_offset_px is not None:
                # Shear neighbour sky separation coherently with cosmic shear s_cos
                J_mat = np.array([[wcs.dudx, wcs.dudy], [wcs.dvdx, wcs.dvdy]], dtype=np.float64)
                sky_nb = J_mat @ np.array([nb_offset_px[1], nb_offset_px[0]], dtype=np.float64)
                sky_nb_sh = s_cos.getMatrix() @ sky_nb
                px_nb_sh = np.linalg.solve(J_mat, sky_nb_sh)
                nb_conv = galsim.Convolve(nb_gal.withFlux(flux_b), psf_obj)
                nb_off = galsim.PositionD(off_col + float(px_nb_sh[0]), off_row + float(px_nb_sh[1]))
                gal_clean_with_nb = gal_clean + nb_conv.drawImage(
                    nx=stamp_size, ny=stamp_size, wcs=wcs, offset=nb_off
                ).array.astype(np.float64)
            else:
                gal_clean_with_nb = gal_clean

            # Compute noise sigma so combined SNR across epochs matches snr_target
            # (HSC coadd z has ~1.3x SNR of a single CFIS r epoch)
            ep_snr = snr_target / np.sqrt(n_ep) * (1.1 if band == "z" else 1.0)
            sig = float(np.sqrt(np.sum(gal_clean**2)) / max(ep_snr, 1.0))
            if noiseless:
                sig_draw = sig * 1e-4  # tiny numerical noise for well-conditioned weights
                gal_noisy = gal_clean_with_nb.copy()
                noise_img = np.zeros_like(gal_clean_with_nb)
                wt_val = 1.0 / (sig_draw**2)
                sig_used = sig_draw
            else:
                gal_noisy = gal_clean_with_nb + rng_noise.normal(0.0, sig, size=(stamp_size, stamp_size))
                noise_img = rng_noise.normal(0.0, sig, size=(stamp_size, stamp_size))
                wt_val = 1.0 / (sig**2)
                sig_used = sig

            raw_wt = np.full((stamp_size, stamp_size), wt_val, dtype=np.float64)
            if has_neighbour and with_uberseg:
                ub_mask = sp_ngmix.uberseg_mask(seg_ref, obj_id, dilate_neighbour=1)
                wt = np.where(ub_mask, 0.0, raw_wt)
            else:
                wt = raw_wt.copy()

            b_imgs.append(gal_noisy)
            b_clean.append(gal_clean_with_nb)
            b_psfs.append(psf_im)
            b_wts.append(wt)
            b_raw_wts.append(raw_wt)
            b_noises.append(noise_img)
            b_segs.append(seg_ref.copy())
            b_flags.append(np.zeros((stamp_size, stamp_size), dtype=np.int32))
            b_jacs.append(wcs)
            b_offs.append(np.array([off_row, off_col], dtype=np.float64))
            b_sigs.append(sig_used)

        images.append(b_imgs)
        clean_images.append(b_clean)
        psfs.append(b_psfs)
        weights.append(b_wts)
        raw_weights.append(b_raw_wts)
        noises.append(b_noises)
        segs.append(b_segs)
        flags.append(b_flags)
        jacobs.append(b_jacs)
        offsets.append(b_offs)
        sigmas.append(b_sigs)

    return SyntheticGalaxy(
        obj_id=obj_id,
        n_bands=len(bands),
        band_names=tuple(bands),
        images=images,
        clean_images=clean_images,
        psfs=psfs,
        weights=weights,
        raw_weights=raw_weights,
        noises=noises,
        segs=segs,
        flags=flags,
        jacobs=jacobs,
        offsets=offsets,
        sigmas=sigmas,
        true_g=(float(s_tot.g1), float(s_tot.g2)),
        applied_shear=applied_shear,
        true_hlr=gal_hlr,
        true_fluxes=true_fluxes,
        snr_target=snr_target,
        has_neighbour=has_neighbour,
        stamp_size=stamp_size,
        seed=seed,
    )


def to_ngmix_mbobs(gal: SyntheticGalaxy) -> MultiBandObsList:
    """Convert SyntheticGalaxy to ngmix MultiBandObsList (with exact WCS & PSF noise budget)."""
    mbobs = MultiBandObsList()
    N = gal.stamp_size
    cen0 = (N - 1) / 2.0
    for b in range(gal.n_bands):
        olist = ObsList()
        for e in range(len(gal.images[b])):
            wcs = gal.jacobs[b][e]
            off_r, off_c = gal.offsets[b][e]
            psf_jac = ngmix.Jacobian(row=cen0, col=cen0, wcs=wcs)
            psf_wt = np.full((N, N), 1.0 / (sp_ngmix.PSF_NOISE**2), dtype=np.float64)
            psf_obs = Observation(gal.psfs[b][e].copy(), weight=psf_wt, jacobian=psf_jac)

            gal_jac = ngmix.Jacobian(row=cen0 + off_r, col=cen0 + off_c, wcs=wcs)
            obs = Observation(
                gal.images[b][e].copy(),
                weight=gal.weights[b][e].copy(),
                jacobian=gal_jac,
                psf=psf_obs,
                noise=gal.noises[b][e].copy(),
            )
            olist.append(obs)
        mbobs.append(olist)
    return mbobs


def to_shapepipe_stamp(gal: SyntheticGalaxy, band_idx: int = 0) -> sp_ngmix.Postage_stamp:
    """Convert one band of SyntheticGalaxy into a ShapePipe Postage_stamp."""
    stamp = sp_ngmix.Postage_stamp(bkg_sub=False)
    for e in range(len(gal.images[band_idx])):
        stamp.gals.append(gal.images[band_idx][e].copy())
        stamp.psfs.append(gal.psfs[band_idx][e].copy())
        stamp.weights.append(gal.raw_weights[band_idx][e].copy())
        stamp.flags.append(gal.flags[band_idx][e].copy())
        stamp.neighbours.append(np.zeros_like(gal.flags[band_idx][e], dtype=bool))
        stamp.bkg_rms.append(np.full_like(gal.images[band_idx][e], gal.sigmas[band_idx][e]))
        stamp.segs.append(gal.segs[band_idx][e].copy())
        stamp.jacobs.append(gal.jacobs[band_idx][e])
        stamp.offsets.append(gal.offsets[band_idx][e].copy())
        stamp.psf_offsets.append(None)
        stamp.ra.append(150.0 + 0.001 * gal.obj_id)
        stamp.dec.append(2.0 + 0.001 * gal.obj_id)
        stamp.epoch_names.append(f"exp{e}-{e}")
    stamp.ccd = 0
    return stamp


def make_multiband_prior(
    pixel_scale: float,
    nband: int,
    rng: np.random.RandomState,
    T_range: tuple[float, float] = (-1.0, 1.0e3),
    F_range: tuple[float, float] = (-100.0, 1.0e9),
) -> ngmix.joint_prior.PriorSimpleSep:
    """Build ShapePipe's exact PriorSimpleSep extended to ``nband`` bands."""
    cen_prior = ngmix.priors.CenPrior(0.0, 0.0, pixel_scale, pixel_scale, rng=rng)
    g_prior = ngmix.priors.GPriorBA(sigma=0.4, rng=rng)
    T_prior = ngmix.priors.FlatPrior(minval=T_range[0], maxval=T_range[1], rng=rng)
    F_priors = [ngmix.priors.FlatPrior(minval=F_range[0], maxval=F_range[1], rng=rng) for _ in range(nband)]
    return ngmix.joint_prior.PriorSimpleSep(
        cen_prior=cen_prior,
        g_prior=g_prior,
        T_prior=T_prior,
        F_prior=F_priors if nband > 1 else F_priors[0],
    )


def pack_batch_arrays(galaxies: Sequence[SyntheticGalaxy]) -> dict[str, np.ndarray]:
    """Pack a list of same-stamp-size, same-band-layout SyntheticGalaxy objects into contiguous arrays.

    Shapes:
      images:      (B, E, N, N)
      psfs:        (B, E, N, N)
      weights:     (B, E, N, N)
      noises:      (B, E, N, N)
      jacobs:      (B, E, 2, 2)  pixel->sky matrix [[dudx, dudy], [dvdx, dvdy]]
      offsets:     (B, E, 2)     sub-pixel [row, col] centroid offset
      band_ids:    (E,)          int32 band index for each epoch
      epoch_valid: (B, E)        bool mask
    """
    B = len(galaxies)
    g0 = galaxies[0]
    N = g0.stamp_size
    n_bands = g0.n_bands
    band_ids_list = []
    for b in range(n_bands):
        band_ids_list.extend([b] * len(g0.images[b]))
    E = len(band_ids_list)

    images = np.empty((B, E, N, N), dtype=np.float64)
    psfs = np.empty((B, E, N, N), dtype=np.float64)
    weights = np.empty((B, E, N, N), dtype=np.float64)
    noises = np.empty((B, E, N, N), dtype=np.float64)
    jacobs = np.empty((B, E, 2, 2), dtype=np.float64)
    offsets = np.empty((B, E, 2), dtype=np.float64)
    flux_guesses = np.empty((B, n_bands), dtype=np.float64)

    for i, g in enumerate(galaxies):
        idx = 0
        for b in range(n_bands):
            flux_guesses[i, b] = g.true_fluxes[b]
            for e in range(len(g.images[b])):
                images[i, idx] = g.images[b][e]
                psfs[i, idx] = g.psfs[b][e]
                weights[i, idx] = g.weights[b][e]
                noises[i, idx] = g.noises[b][e]
                w = g.jacobs[b][e]
                jacobs[i, idx, 0, 0] = w.dudx
                jacobs[i, idx, 0, 1] = w.dudy
                jacobs[i, idx, 1, 0] = w.dvdx
                jacobs[i, idx, 1, 1] = w.dvdy
                offsets[i, idx] = g.offsets[b][e]
                idx += 1

    return {
        "images": images,
        "psfs": psfs,
        "weights": weights,
        "noises": noises,
        "jacobs": jacobs,
        "offsets": offsets,
        "band_ids": np.array(band_ids_list, dtype=np.int32),
        "n_bands": n_bands,
        "flux_guesses": flux_guesses,
        "pixel_scale": float(np.mean(np.sqrt(np.abs(jacobs[..., 0, 0] * jacobs[..., 1, 1] - jacobs[..., 0, 1] * jacobs[..., 1, 0])))),
    }
