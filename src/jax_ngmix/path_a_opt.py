"""Path A: Surgical optimization of ShapePipe + ngmix + esheldon/metacal on CPU.

Implements three progressive, drop-in optimization tiers so the exact speedup
contribution and parity of each surgical change are isolated:

  Tier A1 (ShapePipe wrapper only, ~25 LOC, zero ngmix/metacal fork):
    - Replace 25x redundant reconvolution PSF LM fits with exact analytic round
      Gaussian GMixModel (from target_psf.sigma * (1 + 2*step)).
    - Fix orig_psf TFluxGuesser flux guess (psf.sum() instead of galaxy FLUX_AUTO).

  Tier A2 (A1 + fast CPU MetaCal engine in Numba + PocketFFT/PyFFTW):
    - Replace GalSim InterpolatedImage/drawKImage + DeltaImpulse passes +
      Python _trapz_weights loop with a compiled @njit Numba half-plane 6x6
      Quintic k-table gather, direct |fA|^2/|fN|^2 impulse transfers, cached
      Voronoi quadrature geometry, and scipy.fft rfft2/irfft2 (arbitrary 2x2 WCS!).

  Tier A3 (A2 + compiled @njit Analytic-Jacobian LM + noshear warm-start):
    - Replace scipy.optimize.leastsq finite-difference lmdif (7-9 exp()/pixel/iter)
      with a single compiled @njit analytic-Jacobian LM loop (1 exp()/pixel/iter,
      analytic PSF-template flux init, symmetric noshear -> {1p,1m,2p,2m} warm-start)
      plus compiled @njit original-PSF fit. Measures the true single-galaxy CPU ceiling!
"""

from __future__ import annotations

import math
from functools import lru_cache

import galsim
import metacal
import ngmix
import numpy as np
from metacal.metacalibration import Metacal as MetacalEngine
from metacal.obs import package_metacal_obs
from metacal.result import MetacalResult as MetacalRes
from ngmix.metacal.fitgauss_target_psf import get_fitgauss_target_psf
from ngmix.observation import MultiBandObsList, Observation, ObsList
from numba import njit
from scipy import fft as sp_fft
from shapepipe.modules.ngmix_package import ngmix as sp_ngmix

from jax_ngmix.metacal_jax import (
    _QUINTIC_COEFFS_NP,
    LANCZOS15_KRANGE_PIX,
    METACAL_TYPES,
    SHEAR_STEP,
    _ring_mask_and_index_np,
    default_pad_and_npix,
    shear_matrices_np,
)

_QC = np.ascontiguousarray(_QUINTIC_COEFFS_NP, dtype=np.float64)
_SHEAR_MATS = np.ascontiguousarray(shear_matrices_np(SHEAR_STEP), dtype=np.float64)
_R90 = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)


# --------------------------------------------------------------------------- #
# Numba kernels for Tier A2: Fast CPU MetaCal + FusionFilter / fixnoise
# --------------------------------------------------------------------------- #

@njit(cache=True)
def _qxval_nb(x, qc):
    ax = abs(x)
    a = int(math.floor(ax))
    if a > 2:
        return 0.0
    t = ax - a
    return qc[a, 0] + t * (qc[a, 1] + t * (qc[a, 2] + t * (qc[a, 3] + t * (qc[a, 4] + t * qc[a, 5]))))


@njit(cache=True)
def _mirror_rfft_nb(half, npad):
    """Mirror (npad, npad//2+1) rfft2 table -> full (npad, npad) periodic complex128 table."""
    nhalf = npad // 2 + 1
    out = np.empty((npad, npad), dtype=np.complex128)
    for iy in range(npad):
        for ix in range(nhalf):
            out[iy, ix] = half[iy, ix]
        neg_y = (npad - iy) % npad
        for ix in range(nhalf, npad):
            out[iy, ix] = np.conj(half[neg_y, npad - ix])
    return out


@njit(cache=True)
def _maxk_scan_nb(tab, flux, npad, ring_mask, ring_idx, krange_pix):
    no2 = npad // 2
    dk = 2.0 * math.pi / npad
    thresh2 = (1.0e-3 * flux) ** 2
    hits = np.zeros(no2 + 1, dtype=np.uint8)
    for iy in range(npad):
        for ix in range(npad):
            if ring_mask[iy, ix]:
                val = tab[iy, ix]
                if (val.real * val.real + val.imag * val.imag) > thresh2:
                    hits[ring_idx[iy, ix]] = 1
    max_ix = int(math.ceil(krange_pix / dk))
    if max_ix > no2:
        max_ix = no2
    maxk_ix = 0
    nb = 0
    for ix in range(max_ix + 1):
        if hits[ix]:
            maxk_ix = ix
            nb = 0
        else:
            nb += 1
            if nb == 5:
                break
    return (maxk_ix + 1) * dk


@njit(cache=True)
def _gather_point_nb(tab, npad, inv_dk, kx, ky, qc):
    fx = kx * inv_dk
    fy = ky * inv_dk
    jx0 = int(math.floor(fx)) - 2
    jy0 = int(math.floor(fy)) - 2

    wx0 = _qxval_nb(fx - (jx0 + 0), qc)
    wx1 = _qxval_nb(fx - (jx0 + 1), qc)
    wx2 = _qxval_nb(fx - (jx0 + 2), qc)
    wx3 = _qxval_nb(fx - (jx0 + 3), qc)
    wx4 = _qxval_nb(fx - (jx0 + 4), qc)
    wx5 = _qxval_nb(fx - (jx0 + 5), qc)

    ix0 = (jx0 + 0) % npad
    ix1 = (jx0 + 1) % npad
    ix2 = (jx0 + 2) % npad
    ix3 = (jx0 + 3) % npad
    ix4 = (jx0 + 4) % npad
    ix5 = (jx0 + 5) % npad

    acc_r = 0.0
    acc_i = 0.0
    for a in range(6):
        wy = _qxval_nb(fy - (jy0 + a), qc)
        iy = (jy0 + a) % npad
        c0 = tab[iy, ix0]
        c1 = tab[iy, ix1]
        c2 = tab[iy, ix2]
        c3 = tab[iy, ix3]
        c4 = tab[iy, ix4]
        c5 = tab[iy, ix5]
        rr = c0.real * wx0 + c1.real * wx1 + c2.real * wx2 + c3.real * wx3 + c4.real * wx4 + c5.real * wx5
        ri = c0.imag * wx0 + c1.imag * wx1 + c2.imag * wx2 + c3.imag * wx3 + c4.imag * wx4 + c5.imag * wx5
        acc_r += rr * wy
        acc_i += ri * wy
    return complex(acc_r, acc_i)


@njit(cache=True)
def _build_mcal_factors_and_gal_nb(
    t_img, t_psf, npad, npix, k1_y, k1_x, ramp, j_inv_t, j_t,
    shear_mats, psf_flux, sigma_target, kcut_img2, pk2, dc2, qc,
    compute_fusion, frac, gauss_cut2,
):
    """Fused single-pass half-plane gather for galaxy pass + PSF factors (A & N)."""
    nhalf = npix // 2 + 1
    inv_dk = npad / (2.0 * math.pi)
    sig2 = sigma_target * sigma_target

    khs_gal = np.zeros((5, npix, nhalf), dtype=np.complex128)
    fA = np.zeros((5, npix, nhalf), dtype=np.complex128)
    fN = np.zeros((5, npix, nhalf), dtype=np.complex128)
    pts_h = np.zeros((5, npix, nhalf), dtype=np.float64)
    pts_rot_h = np.zeros((5, npix, nhalf), dtype=np.float64)

    # Precompute 2x2 pixel-frame transform matrices M_A, M_pN, M_iN for all 5 types
    M_A = np.empty((5, 2, 2), dtype=np.float64)
    M_pN = np.empty((5, 2, 2), dtype=np.float64)
    M_iN = np.empty((5, 2, 2), dtype=np.float64)
    R90 = np.array([[0.0, -1.0], [1.0, 0.0]])
    R90T = np.array([[0.0, 1.0], [-1.0, 0.0]])
    for t in range(5):
        S = shear_mats[t]
        M_A[t] = j_t @ S @ j_inv_t
        if compute_fusion:
            M_pN[t] = j_t @ (S @ R90) @ j_inv_t
            M_iN[t] = j_t @ (R90T @ S @ R90) @ j_inv_t

    for iy in range(npix):
        ky = k1_y[iy]
        for ix in range(nhalf):
            kx = k1_x[ix]
            ksx = j_inv_t[0, 0] * kx + j_inv_t[0, 1] * ky
            ksy = j_inv_t[1, 0] * kx + j_inv_t[1, 1] * ky
            ks2 = ksx * ksx + ksy * ksy
            that = psf_flux * math.exp(-0.5 * sig2 * ks2)
            tr = that * ramp[iy, ix]
            in_gmask = ks2 <= gauss_cut2

            for t in range(5):
                # Galaxy pass A
                kxA = M_A[t, 0, 0] * kx + M_A[t, 0, 1] * ky
                kyA = M_A[t, 1, 0] * kx + M_A[t, 1, 1] * ky
                a2A = kxA * kxA + kyA * kyA
                if a2A <= pk2:
                    denA = _gather_point_nb(t_psf, npad, inv_dk, kxA, kyA, qc)
                    dmag2 = denA.real * denA.real + denA.imag * denA.imag
                    if dmag2 > 1e-60:
                        fa = tr / denA
                        fA[t, iy, ix] = fa
                        if a2A <= dc2:
                            pts_h[t, iy, ix] = fa.real * fa.real + fa.imag * fa.imag
                        if a2A <= kcut_img2:
                            ga = _gather_point_nb(t_img, npad, inv_dk, kxA, kyA, qc)
                            khs_gal[t, iy, ix] = ga * fa

                if compute_fusion and in_gmask:
                    kxp = M_pN[t, 0, 0] * kx + M_pN[t, 0, 1] * ky
                    kyp = M_pN[t, 1, 0] * kx + M_pN[t, 1, 1] * ky
                    a2N = kxp * kxp + kyp * kyp
                    if a2N <= pk2:
                        denN = _gather_point_nb(t_psf, npad, inv_dk, kxp, kyp, qc)
                        dmag2 = denN.real * denN.real + denN.imag * denN.imag
                        if dmag2 > 1e-60:
                            kxi = M_iN[t, 0, 0] * kx + M_iN[t, 0, 1] * ky
                            kyi = M_iN[t, 1, 0] * kx + M_iN[t, 1, 1] * ky
                            ang = ((kxi + kyi) - (kxp + kyp)) * frac
                            ph = complex(math.cos(ang), math.sin(ang))
                            fn = (tr * ph) / denN
                            fN[t, iy, ix] = fn
                            if a2N <= dc2:
                                pts_rot_h[t, iy, ix] = fn.real * fn.real + fn.imag * fn.imag

    return khs_gal, fA, fN, pts_h, pts_rot_h, M_A, M_pN, M_iN


@njit(cache=True)
def _add_noise_pass_fusion_nb(
    khs_gal, t_noi, fN, hfilt_h, M_pN, M_iN, npad, npix, k1_y, k1_x, kcut_noi2, qc
):
    nhalf = npix // 2 + 1
    inv_dk = npad / (2.0 * math.pi)
    khs_tot = khs_gal.copy()
    for iy in range(npix):
        ky = k1_y[iy]
        for ix in range(nhalf):
            kx = k1_x[ix]
            for t in range(5):
                hf = hfilt_h[t, iy, ix]
                if hf == 0.0:
                    continue
                kxp = M_pN[t, 0, 0] * kx + M_pN[t, 0, 1] * ky
                kyp = M_pN[t, 1, 0] * kx + M_pN[t, 1, 1] * ky
                if (kxp * kxp + kyp * kyp) <= kcut_noi2:
                    kxi = M_iN[t, 0, 0] * kx + M_iN[t, 0, 1] * ky
                    kyi = M_iN[t, 1, 0] * kx + M_iN[t, 1, 1] * ky
                    gn = _gather_point_nb(t_noi, npad, inv_dk, kxi, kyi, qc)
                    khs_tot[t, iy, ix] += gn * fN[t, iy, ix] * hf
    return khs_tot


@njit(cache=True)
def _gather_noise_fixnoise_nb(t_noi, fA, M_A, npad, npix, k1_y, k1_x, kcut_noi2, qc):
    nhalf = npix // 2 + 1
    inv_dk = npad / (2.0 * math.pi)
    khs_noi = np.zeros((5, npix, nhalf), dtype=np.complex128)
    for iy in range(npix):
        ky = k1_y[iy]
        for ix in range(nhalf):
            kx = k1_x[ix]
            for t in range(5):
                fa = fA[t, iy, ix]
                if fa.real == 0.0 and fa.imag == 0.0:
                    continue
                kxA = M_A[t, 0, 0] * kx + M_A[t, 0, 1] * ky
                kyA = M_A[t, 1, 0] * kx + M_A[t, 1, 1] * ky
                if (kxA * kxA + kyA * kyA) <= kcut_noi2:
                    gn = _gather_point_nb(t_noi, npad, inv_dk, kxA, kyA, qc)
                    khs_noi[t, iy, ix] = gn * fa
    return khs_noi


@njit(cache=True)
def _trapz_weights_nb(theta_flat, ibin_flat, nb):
    """Compiled @njit exact Voronoi/trapezoidal azimuthal quadrature weights."""
    m = theta_flat.size
    # Bucket indices into bins in O(M) instead of O(nb * M) Python loop!
    counts = np.zeros(nb, dtype=np.int32)
    for i in range(m):
        counts[ibin_flat[i]] += 1
    offsets = np.zeros(nb + 1, dtype=np.int32)
    for b in range(nb):
        offsets[b + 1] = offsets[b] + counts[b]
    pos = offsets[:-1].copy()
    idx_by_bin = np.empty(m, dtype=np.int32)
    for i in range(m):
        b = ibin_flat[i]
        idx_by_bin[pos[b]] = i
        pos[b] += 1

    w = np.zeros(m, dtype=np.float64)
    two_pi = 2.0 * math.pi
    for b in range(nb):
        s0 = offsets[b]
        s1 = offsets[b + 1]
        n = s1 - s0
        if n == 0:
            continue
        if n <= 2:
            val = 1.0 / n
            for k in range(s0, s1):
                w[idx_by_bin[k]] = val
            continue
        sel = idx_by_bin[s0:s1]
        th = np.empty(n, dtype=np.float64)
        for k in range(n):
            th[k] = theta_flat[sel[k]]
        order = np.argsort(th)
        a = np.empty(n, dtype=np.float64)
        for k in range(n):
            a[k] = th[order[k]]
        gap = np.empty(n, dtype=np.float64)
        for k in range(n - 1):
            gap[k] = a[k + 1] - a[k]
        gap[n - 1] = a[0] + two_pi - a[n - 1]
        csum = 0.0
        cell = np.empty(n, dtype=np.float64)
        for k in range(n):
            prev = gap[n - 1] if k == 0 else gap[k - 1]
            c = 0.5 * (gap[k] + prev)
            cell[k] = c
            csum += c
        inv_s = 1.0 / csum
        for k in range(n):
            w[sel[order[k]]] = cell[k] * inv_s
    return w


@njit(cache=True)
def _solve_fusion_filters_nb(pts_h, pts_rot_h, jmat, npix, ktol=1.0e-4, full=False):
    """Exact compiled FusionFilter harmonic deficit solve on arbitrary 2x2 WCS."""
    nhalf = npix // 2 + 1
    det = jmat[0, 0] * jmat[1, 1] - jmat[0, 1] * jmat[1, 0]
    scale = math.sqrt(abs(det))
    j_inv_t = np.linalg.inv(jmat).T
    dk_pix = 2.0 * math.pi / npix
    dk = 2.0 * math.pi / (npix * scale)

    k1 = np.empty(npix, dtype=np.float64)
    for i in range(npix):
        k1[i] = dk_pix * (i if i < npix // 2 else i - npix)

    m = npix * npix
    kmag = np.empty(m, dtype=np.float64)
    theta = np.empty(m, dtype=np.float64)
    ibin = np.empty(m, dtype=np.int32)
    max_b = 0
    for iy in range(npix):
        ky0 = k1[iy]
        row_off = iy * npix
        for ix in range(npix):
            kx0 = k1[ix]
            kx = j_inv_t[0, 0] * kx0 + j_inv_t[0, 1] * ky0
            ky = j_inv_t[1, 0] * kx0 + j_inv_t[1, 1] * ky0
            km = math.hypot(kx, ky)
            th = math.atan2(ky, kx)
            b = int(round(km / dk))
            if b > max_b:
                max_b = b
            kmag[row_off + ix] = km
            theta[row_off + ix] = th
            ibin[row_off + ix] = b

    nb = max_b + 1
    wgrid = _trapz_weights_nb(theta, ibin, nb)

    # Mirror pts_h (5, npix, nhalf) -> flat projections using O(npix^2) pass
    means = np.zeros((5, nb), dtype=np.float64)
    c2 = np.zeros((5, nb), dtype=np.float64)
    s2 = np.zeros((5, nb), dtype=np.float64)
    c6 = np.zeros((5, nb), dtype=np.float64)
    s6 = np.zeros((5, nb), dtype=np.float64)

    for iy in range(npix):
        neg_y = (npix - iy) % npix
        row_off = iy * npix
        for ix in range(npix):
            idx = row_off + ix
            b = ibin[idx]
            w = wgrid[idx]
            th = theta[idx]
            wc2 = w * math.cos(2.0 * th)
            ws2 = w * math.sin(2.0 * th)
            wc6 = w * math.cos(6.0 * th)
            ws6 = w * math.sin(6.0 * th)
            if ix < nhalf:
                sy, sx = iy, ix
            else:
                sy, sx = neg_y, npix - ix
            for t in range(5):
                p = pts_h[t, sy, sx]
                means[t, b] += w * p
                c2[t, b] += wc2 * p
                s2[t, b] += ws2 * p
                c6[t, b] += wc6 * p
                s6[t, b] += ws6 * p

    cmean = np.zeros(nb, dtype=np.float64)
    camp2 = np.zeros(nb, dtype=np.float64)
    camp6 = np.zeros(nb, dtype=np.float64)
    for b in range(nb):
        mm = 0.0
        a2 = 0.0
        a6 = 0.0
        for t in range(5):
            if means[t, b] > mm:
                mm = means[t, b]
            v2 = 2.0 * math.hypot(c2[t, b], s2[t, b])
            if v2 > a2:
                a2 = v2
            v6 = 2.0 * math.hypot(c6[t, b], s6[t, b])
            if v6 > a6:
                a6 = v6
        cmean[b] = mm
        camp2[b] = a2
        camp6[b] = a6

    # Build half-plane H_t directly with linear interpolation on uniform grid kprof = b * dk
    hfilt_h = np.zeros((5, npix, nhalf), dtype=np.float64)
    inv_dk = 1.0 / dk
    for t in range(5):
        pt_max = 0.0
        for iy in range(npix):
            for ix in range(nhalf):
                v = pts_rot_h[t, iy, ix]
                if v > pt_max:
                    pt_max = v
        eps = ktol * pt_max

        for iy in range(npix):
            row_off = iy * npix
            for ix in range(nhalf):
                pt = pts_rot_h[t, iy, ix]
                if pt <= 0.0:
                    continue
                taper = pt / (pt + eps)
                if full:
                    hfilt_h[t, iy, ix] = taper
                    continue
                idx = row_off + ix
                kf = kmag[idx] * inv_dk
                b0 = int(kf)
                if b0 >= nb - 1:
                    b0 = nb - 2
                    frac_b = 1.0
                else:
                    frac_b = kf - b0
                b1 = b0 + 1
                omf = 1.0 - frac_b

                dm = omf * (cmean[b0] - means[t, b0]) + frac_b * (cmean[b1] - means[t, b1])
                c2k = omf * c2[t, b0] + frac_b * c2[t, b1]
                s2k = omf * s2[t, b0] + frac_b * s2[t, b1]
                a2k = omf * camp2[b0] + frac_b * camp2[b1]
                c6k = omf * c6[t, b0] + frac_b * c6[t, b1]
                s6k = omf * s6[t, b0] + frac_b * s6[t, b1]
                a6k = omf * camp6[b0] + frac_b * camp6[b1]

                th = theta[idx]
                padd = dm
                padd += a2k - 2.0 * c2k * math.cos(2.0 * th) - 2.0 * s2k * math.sin(2.0 * th)
                padd += a6k - 2.0 * c6k * math.cos(6.0 * th) - 2.0 * s6k * math.sin(6.0 * th)
                if padd <= 0.0:
                    hfilt_h[t, iy, ix] = 0.0
                else:
                    hraw = math.sqrt(padd / pt)
                    if hraw > 1.0:
                        hraw = 1.0
                    hfilt_h[t, iy, ix] = hraw * taper

    # Exact Parseval noise_var_factor on noshear (t=0)
    v_plain = 0.0
    v_added = 0.0
    for iy in range(npix):
        for ix in range(nhalf):
            mult = 1.0 if (ix == 0 or ix == nhalf - 1) else 2.0
            v_plain += mult * pts_h[0, iy, ix]
            hf = hfilt_h[0, iy, ix]
            v_added += mult * hf * hf * pts_rot_h[0, iy, ix]
    nvf = 1.0 + (v_added / v_plain if v_plain > 0.0 else 0.0)
    return hfilt_h, nvf


@lru_cache(maxsize=16)
def _cpu_static_grids(dim: int, npad: int, npix: int):
    rm, ri = _ring_mask_and_index_np(npad)
    k1_y = np.ascontiguousarray(2.0 * np.pi * np.fft.fftfreq(npix), dtype=np.float64)
    k1_x = np.ascontiguousarray(2.0 * np.pi * np.fft.rfftfreq(npix), dtype=np.float64)
    lo = (npix - dim) // 2
    cen_shift = lo + (dim - 1.0) / 2.0
    kxg, kyg = np.meshgrid(k1_x, k1_y)
    ramp = np.ascontiguousarray(np.exp(-1j * (kxg + kyg) * cen_shift), dtype=np.complex128)
    return rm, ri, k1_y, k1_x, ramp, lo


@njit(cache=True)
def _admom_psf_nb(psf_img, jmat):
    """Fast compiled Admom for fitgauss target PSF sigma [arcsec]."""
    n = psf_img.shape[0]
    cen = (n - 1.0) / 2.0
    area = abs(jmat[0, 0] * jmat[1, 1] - jmat[0, 1] * jmat[1, 0])
    irr = 2.0 * area
    icc = 2.0 * area
    irc = 0.0
    v0 = 0.0
    u0 = 0.0
    e1_old = 1e9
    e2_old = 1e9
    T_old = 1e9
    ok = False
    for _ in range(100):
        det = irr * icc - irc * irc
        if det <= 1e-200:
            break
        idet = 1.0 / det
        drr = irr * idet
        drc = irc * idet
        dcc = icc * idet
        sv = 0.0
        su = 0.0
        sf = 0.0
        for r in range(n):
            dr = r - cen
            for c in range(n):
                dc = c - cen
                u = jmat[0, 0] * dc + jmat[0, 1] * dr
                v = jmat[1, 0] * dc + jmat[1, 1] * dr
                dv = v - v0
                du = u - u0
                chi2 = dcc * dv * dv + drr * du * du - 2.0 * drc * dv * du
                if 0.0 <= chi2 < 100.0:
                    wd = math.exp(-0.5 * chi2) * psf_img[r, c]
                    sv += wd * v
                    su += wd * u
                    sf += wd
        if sf <= 0.0:
            break
        v0 = sv / sf
        u0 = su / sf

        s1 = 0.0
        s2 = 0.0
        sT = 0.0
        sf = 0.0
        for r in range(n):
            dr = r - cen
            for c in range(n):
                dc = c - cen
                u = jmat[0, 0] * dc + jmat[0, 1] * dr
                v = jmat[1, 0] * dc + jmat[1, 1] * dr
                dv = v - v0
                du = u - u0
                chi2 = dcc * dv * dv + drr * du * du - 2.0 * drc * dv * du
                if 0.0 <= chi2 < 100.0:
                    wd = math.exp(-0.5 * chi2) * psf_img[r, c]
                    s1 += wd * (du * du - dv * dv)
                    s2 += wd * (2.0 * dv * du)
                    sT += wd * (du * du + dv * dv)
                    sf += wd
        if sf <= 0.0 or sT <= 0.0:
            break
        finv = 1.0 / sf
        M1 = s1 * finv
        M2 = s2 * finv
        Tm = sT * finv
        Irr = 0.5 * (Tm - M1)
        Icc = 0.5 * (Tm + M1)
        Irc = 0.5 * M2
        e1 = (Icc - Irr) / Tm
        e2 = 2.0 * Irc / Tm
        if abs(e1 - e1_old) < 1e-5 and abs(e2 - e2_old) < 1e-5 and abs(Tm / T_old - 1.0) < 1e-5:
            ok = True
            break
        detm = Irr * Icc - Irc * Irc
        if detm <= 1e-200:
            break
        idetm = 1.0 / detm
        Nrr = Icc * idetm - icc * idet
        Ncc = Irr * idetm - irr * idet
        Nrc = -Irc * idetm + irc * idet
        detn = Nrr * Ncc - Nrc * Nrc
        if detn <= 1e-200:
            break
        idetn = 1.0 / detn
        irr = Ncc * idetn
        icc = Nrr * idetn
        irc = -Nrc * idetn
        e1_old = e1
        e2_old = e2
        T_old = Tm

    T_out = irr + icc if ok and (irr + icc) > 0.0 else 4.0 * area
    e1_o = (icc - irr) / T_out if ok else 0.0
    e2_o = 2.0 * irc / T_out if ok else 0.0
    emag = math.hypot(e1_o, e2_o)
    dil = min(1.0 + 2.0 * (math.sqrt(1.0 + emag) - 1.0), 1.1)
    return math.sqrt(0.5 * T_out * dil) * (1.0 + 2.0 * SHEAR_STEP)


def fast_cpu_metacal_epoch(
    image: np.ndarray,
    noise: np.ndarray,
    psf: np.ndarray,
    jmat: np.ndarray,
    mode: str = "fusion",
) -> tuple[np.ndarray, float, float]:
    """Fast CPU MetaCal (Tier A2) for 1 epoch. Returns (ims_5xNxN, sigma_reconv, nvf)."""
    dim = image.shape[0]
    npad, npix = default_pad_and_npix(dim)
    rm, ri, k1_y, k1_x, ramp, lo = _cpu_static_grids(dim, npad, npix)
    r = dim // 2
    frac = (dim - 1.0) / 2.0 - r

    sigma_target = _admom_psf_nb(psf, jmat)
    psf_flux = float(psf.sum())

    # Build padded k-tables via PocketFFT rfft2
    pad = np.zeros((npad, npad), dtype=np.float64)
    pad[:dim, :dim] = psf
    t_psf = _mirror_rfft_nb(sp_fft.rfft2(np.roll(pad, (-r, -r), axis=(0, 1))), npad)
    psf_maxk = _maxk_scan_nb(t_psf, psf_flux, npad, rm, ri, LANCZOS15_KRANGE_PIX)
    pk2 = psf_maxk * psf_maxk

    dk_pad = 2.0 * math.pi / npad
    max_ix_d = min(int(math.ceil(LANCZOS15_KRANGE_PIX / dk_pad)), npad // 2)
    dc = min((max_ix_d + 1) * dk_pad, psf_maxk)
    dc2 = dc * dc
    gauss_cut2 = 2.0 * math.log(1.0e5) / (sigma_target * sigma_target)

    pad.fill(0.0)
    pad[:dim, :dim] = image
    t_img = _mirror_rfft_nb(sp_fft.rfft2(np.roll(pad, (-r, -r), axis=(0, 1))), npad)
    kcut_img = min(_maxk_scan_nb(t_img, float(image.sum()), npad, rm, ri, LANCZOS15_KRANGE_PIX), psf_maxk)

    j_t = np.ascontiguousarray(jmat.T)
    j_inv_t = np.ascontiguousarray(np.linalg.inv(jmat).T)
    is_fusion = mode in ("fusion", "fusion_full")

    khs_gal, fA, fN, pts_h, pts_rot_h, M_A, M_pN, M_iN = _build_mcal_factors_and_gal_nb(
        t_img, t_psf, npad, npix, k1_y, k1_x, ramp, j_inv_t, j_t,
        _SHEAR_MATS, psf_flux, sigma_target, kcut_img * kcut_img, pk2, dc2, _QC,
        is_fusion, frac, gauss_cut2,
    )

    if mode == "fixnoise":
        n_rot = np.rot90(noise, k=1)
        pad.fill(0.0)
        pad[:dim, :dim] = n_rot
        t_noi = _mirror_rfft_nb(sp_fft.rfft2(np.roll(pad, (-r, -r), axis=(0, 1))), npad)
        kcut_noi = min(_maxk_scan_nb(t_noi, float(n_rot.sum()), npad, rm, ri, LANCZOS15_KRANGE_PIX), psf_maxk)
        khs_noi = _gather_noise_fixnoise_nb(t_noi, fA, M_A, npad, npix, k1_y, k1_x, kcut_noi * kcut_noi, _QC)
        im_gal = sp_fft.irfft2(khs_gal, s=(npix, npix), axes=(-2, -1))[:, lo : lo + dim, lo : lo + dim]
        im_noi = sp_fft.irfft2(khs_noi, s=(npix, npix), axes=(-2, -1))[:, lo : lo + dim, lo : lo + dim]
        return im_gal + np.rot90(im_noi, k=3, axes=(-2, -1)), sigma_target, 2.0

    # FusionFilter
    hfilt_h, nvf = _solve_fusion_filters_nb(
        pts_h, pts_rot_h, jmat, npix, full=(mode == "fusion_full")
    )
    pad.fill(0.0)
    pad[:dim, :dim] = noise
    t_noi = _mirror_rfft_nb(sp_fft.rfft2(np.roll(pad, (-r, -r), axis=(0, 1))), npad)
    kcut_noi = min(_maxk_scan_nb(t_noi, float(noise.sum()), npad, rm, ri, LANCZOS15_KRANGE_PIX), psf_maxk)
    khs_tot = _add_noise_pass_fusion_nb(
        khs_gal, t_noi, fN, hfilt_h, M_pN, M_iN, npad, npix, k1_y, k1_x, kcut_noi * kcut_noi, _QC
    )
    ims = sp_fft.irfft2(khs_tot, s=(npix, npix), axes=(-2, -1))[:, lo : lo + dim, lo : lo + dim]
    return ims, sigma_target, float(nvf)


# --------------------------------------------------------------------------- #
# Numba kernels for Tier A3: Analytic-Jacobian Multi-Epoch LM Fitter
# --------------------------------------------------------------------------- #

@njit(cache=True)
def _gauss_eval_normal_nb(
    pars, images, ierrs, vs, us, areas, psf_irr, psf_irc, psf_icc,
    band_ids, n_bands, cen_sigma, g_sigma, use_prior
):
    P = 5 + n_bands
    H = np.zeros((P, P), dtype=np.float64)
    grad = np.zeros(P, dtype=np.float64)

    cv = pars[0]
    cu = pars[1]
    g1 = pars[2]
    g2 = pars[3]
    T = pars[4]
    gsq = g1 * g1 + g2 * g2
    denom = 1.0 + gsq
    denom2 = denom * denom
    e1 = 2.0 * g1 / denom
    e2 = 2.0 * g2 / denom
    de1_dg1 = 2.0 * (1.0 - g1 * g1 + g2 * g2) / denom2
    de1_dg2 = -4.0 * g1 * g2 / denom2
    de2_dg2 = 2.0 * (1.0 + g1 * g1 - g2 * g2) / denom2

    E, Ny, Nx = images.shape
    chi2_data = 0.0
    s2n_num = 0.0
    s2n_den = 0.0
    jvec = np.empty(6, dtype=np.float64)

    for e in range(E):
        b = band_ids[e]
        F = pars[5 + b]
        irr = 0.5 * T * (1.0 - e1) + psf_irr[e]
        irc = 0.5 * T * e2 + psf_irc[e]
        icc = 0.5 * T * (1.0 + e1) + psf_icc[e]
        det = irr * icc - irc * irc
        if det <= 1e-12 or (irr + icc) <= 1e-12:
            return 1e300, H, grad, False, 0.0, 0.0, 0.0
        idet = 1.0 / det
        drr = irr * idet
        drc = irc * idet
        dcc = icc * idet
        anorm = areas[e] / (2.0 * math.pi * math.sqrt(det))

        H6 = np.zeros((6, 6), dtype=np.float64)
        g6 = np.zeros(6, dtype=np.float64)

        for r in range(Ny):
            for c in range(Nx):
                ie = ierrs[e, r, c]
                if ie <= 0.0:
                    continue
                dv = vs[e, r, c] - cv
                du = us[e, r, c] - cu
                chi2 = dcc * dv * dv + drr * du * du - 2.0 * drc * dv * du
                if chi2 > 200.0:
                    phi = 0.0
                else:
                    phi = anorm * math.exp(-0.5 * chi2)
                m = F * phi
                im = images[e, r, c]
                res = (m - im) * ie
                chi2_data += res * res
                iv = ie * ie
                s2n_num += im * m * iv
                s2n_den += m * m * iv

                mi = m * ie
                qv = dcc * dv - drc * du
                qu = drr * du - drc * dv
                j_irr = 0.5 * mi * (qv * qv - dcc)
                j_icc = 0.5 * mi * (qu * qu - drr)
                j_irc = mi * (qv * qu + drc)
                j_e1 = 0.5 * T * (j_icc - j_irr)
                j_e2 = 0.5 * T * j_irc

                jvec[0] = mi * qv
                jvec[1] = mi * qu
                jvec[2] = j_e1 * de1_dg1 + j_e2 * de1_dg2
                jvec[3] = j_e1 * de1_dg2 + j_e2 * de2_dg2
                jvec[4] = 0.5 * (1.0 - e1) * j_irr + 0.5 * e2 * j_irc + 0.5 * (1.0 + e1) * j_icc
                jvec[5] = phi * ie

                for p1 in range(6):
                    jp1 = jvec[p1]
                    g6[p1] += jp1 * res
                    for p2 in range(p1, 6):
                        H6[p1, p2] += jp1 * jvec[p2]

        fb_idx = 5 + b
        for p1 in range(5):
            grad[p1] += g6[p1]
            for p2 in range(p1, 5):
                H[p1, p2] += H6[p1, p2]
            H[p1, fb_idx] += H6[p1, 5]
        grad[fb_idx] += g6[5]
        H[fb_idx, fb_idx] += H6[5, 5]

    for p1 in range(P):
        for p2 in range(p1 + 1, P):
            H[p2, p1] = H[p1, p2]

    cost = 0.5 * chi2_data
    if use_prior:
        inv_cs2 = 1.0 / (cen_sigma * cen_sigma)
        H[0, 0] += inv_cs2
        H[1, 1] += inv_cs2
        grad[0] += cv * inv_cs2
        grad[1] += cu * inv_cs2
        cost += 0.5 * (cv * cv + cu * cu) * inv_cs2

        inv_gs2 = 1.0 / (g_sigma * g_sigma)
        if gsq < 1e-6:
            ratio = 1.0 + gsq * (0.5 + gsq * (1.0 / 3.0 + 0.25 * gsq))
            dratio = 0.5 + gsq * (2.0 / 3.0 + gsq * 0.75)
        else:
            ratio = -math.log1p(-gsq) / gsq
            dratio = (1.0 / (1.0 - gsq) + math.log1p(-gsq) / gsq) / gsq
        alpha = inv_gs2 + 4.0 * ratio
        s = math.sqrt(alpha)
        ds = 2.0 * dratio / s
        r1 = s * g1
        r2 = s * g2
        j11 = s + 2.0 * g1 * g1 * ds
        j12 = 2.0 * g1 * g2 * ds
        j22 = s + 2.0 * g2 * g2 * ds
        H[2, 2] += j11 * j11 + j12 * j12
        H[2, 3] += j11 * j12 + j12 * j22
        H[3, 2] = H[2, 3]
        H[3, 3] += j12 * j12 + j22 * j22
        grad[2] += j11 * r1 + j12 * r2
        grad[3] += j12 * r1 + j22 * r2
        cost += 0.5 * (r1 * r1 + r2 * r2)

    return cost, H, grad, True, chi2_data, s2n_num, s2n_den


@njit(cache=True)
def _gauss_cost_only_nb(
    pars, images, ierrs, vs, us, areas, psf_irr, psf_irc, psf_icc,
    band_ids, cen_sigma, g_sigma, T_min, T_max, F_min, F_max, use_prior
):
    cv, cu, g1, g2, T = pars[0], pars[1], pars[2], pars[3], pars[4]
    gsq = g1 * g1 + g2 * g2
    if gsq >= 0.998 * 0.998 or T < T_min or T > T_max:
        return 1e300, False
    for i in range(5, pars.size):
        if pars[i] < F_min or pars[i] > F_max or not math.isfinite(pars[i]):
            return 1e300, False
    denom = 1.0 + gsq
    e1 = 2.0 * g1 / denom
    e2 = 2.0 * g2 / denom
    E, Ny, Nx = images.shape
    chi2_data = 0.0
    for e in range(E):
        F = pars[5 + band_ids[e]]
        irr = 0.5 * T * (1.0 - e1) + psf_irr[e]
        irc = 0.5 * T * e2 + psf_irc[e]
        icc = 0.5 * T * (1.0 + e1) + psf_icc[e]
        det = irr * icc - irc * irc
        if det <= 1e-12 or (irr + icc) <= 1e-12:
            return 1e300, False
        idet = 1.0 / det
        drr = irr * idet
        drc = irc * idet
        dcc = icc * idet
        anorm = areas[e] / (2.0 * math.pi * math.sqrt(det))
        for r in range(Ny):
            for c in range(Nx):
                ie = ierrs[e, r, c]
                if ie <= 0.0:
                    continue
                dv = vs[e, r, c] - cv
                du = us[e, r, c] - cu
                chi2 = dcc * dv * dv + drr * du * du - 2.0 * drc * dv * du
                m = 0.0 if chi2 > 200.0 else F * anorm * math.exp(-0.5 * chi2)
                res = (m - images[e, r, c]) * ie
                chi2_data += res * res
    cost = 0.5 * chi2_data
    if use_prior:
        cost += 0.5 * (cv * cv + cu * cu) / (cen_sigma * cen_sigma)
        cost += 0.5 * (gsq / (g_sigma * g_sigma) - 4.0 * math.log1p(-gsq))
    return cost, True


@njit(cache=True)
def _lm_solve_nb(
    init_pars, images, ierrs, vs, us, areas, psf_irr, psf_irc, psf_icc,
    band_ids, n_bands, cen_sigma, g_sigma=0.4, max_iter=30, ftol=1e-7, xtol=1e-7,
    use_prior=True
):
    P = init_pars.size
    pars = init_pars.copy()
    cost, H, grad, valid, chi2_d, s2n_num, s2n_den = _gauss_eval_normal_nb(
        pars, images, ierrs, vs, us, areas, psf_irr, psf_irc, psf_icc,
        band_ids, n_bands, cen_sigma, g_sigma, use_prior
    )
    if not valid:
        return pars, 1, 0.0, 0
    lam = 1e-3
    converged = False
    niter = 0
    A = np.empty((P, P), dtype=np.float64)
    for it in range(max_iter):
        niter = it + 1
        for i in range(P):
            for j in range(P):
                A[i, j] = H[i, j]
            d = H[i, i] if H[i, i] > 1e-6 else 1e-6
            A[i, i] += lam * d + 1e-12
        dp = np.linalg.solve(A, -grad)
        trial = pars + dp
        tcost, tvalid = _gauss_cost_only_nb(
            trial, images, ierrs, vs, us, areas, psf_irr, psf_irc, psf_icc,
            band_ids, cen_sigma, g_sigma, -1.0, 1e3, -100.0, 1e9, use_prior
        )
        if tvalid and tcost < cost:
            rel_df = abs(cost - tcost) / (cost if cost > 1e-12 else 1e-12)
            pnorm = 0.0
            dnorm = 0.0
            for i in range(P):
                pnorm += pars[i] * pars[i]
                dnorm += dp[i] * dp[i]
            rel_dx = math.sqrt(dnorm) / (math.sqrt(pnorm) if pnorm > 1e-12 else 1e-6)
            pars = trial
            cost, H, grad, valid, chi2_d, s2n_num, s2n_den = _gauss_eval_normal_nb(
                pars, images, ierrs, vs, us, areas, psf_irr, psf_irc, psf_icc,
                band_ids, n_bands, cen_sigma, g_sigma, use_prior
            )
            lam = max(lam * 0.3, 1e-10)
            if rel_df < ftol or rel_dx < xtol:
                converged = True
                break
        else:
            lam = min(lam * 5.0, 1e10)
            if lam >= 1e9:
                break
    s2n = s2n_num / math.sqrt(s2n_den) if s2n_den > 0.0 else 0.0
    flags = 0 if converged else 1
    return pars, flags, s2n, niter


@njit(cache=True)
def _psf_template_flux_nb(images, weights, vs, us, areas, psf_irr, band_ids, n_bands):
    E, Ny, Nx = images.shape
    xc = np.zeros(n_bands, dtype=np.float64)
    m2 = np.zeros(n_bands, dtype=np.float64)
    for e in range(E):
        b = band_ids[e]
        sig2 = psf_irr[e]
        inv_sig2 = 1.0 / max(sig2, 1e-12)
        anorm = areas[e] / (2.0 * math.pi * max(sig2, 1e-12))
        for r in range(Ny):
            for c in range(Nx):
                w = weights[e, r, c]
                if w <= 0.0:
                    continue
                r2 = vs[e, r, c] * vs[e, r, c] + us[e, r, c] * us[e, r, c]
                chi2 = r2 * inv_sig2
                if chi2 > 200.0:
                    continue
                tpl = anorm * math.exp(-0.5 * chi2)
                xc[b] += tpl * images[e, r, c] * w
                m2[b] += tpl * tpl * w
    out = np.empty(n_bands, dtype=np.float64)
    for b in range(n_bands):
        f = xc[b] / m2[b] if m2[b] > 1e-30 else 10.0
        out[b] = min(max(f, 1.0), 1e8)
    return out


# --------------------------------------------------------------------------- #
# Tier A1, A2, A3 Runners on SyntheticGalaxy
# --------------------------------------------------------------------------- #

def run_path_a1_single(gal, metacal_noise: str = "fusion") -> dict:
    """Tier A1: Stock ngmix/metacal + analytic reconv PSF (skip 25x LM) + fixed orig_psf guess."""
    rng = np.random.RandomState(gal.seed + 999)
    n_bands = gal.n_bands
    N = gal.stamp_size
    types = list(METACAL_TYPES)
    cen0 = (N - 1) / 2.0

    mbobs = MultiBandObsList()
    pix_scales = []
    for b in range(n_bands):
        olist = ObsList()
        for e in range(len(gal.images[b])):
            wcs = gal.jacobs[b][e]
            pix_scales.append(np.sqrt(abs(wcs.pixelArea())))
            psf_jac = ngmix.Jacobian(row=cen0, col=cen0, wcs=wcs)
            psf_wt = np.full((N, N), 1.0 / (sp_ngmix.PSF_NOISE**2), dtype=np.float64)
            psf_obs = Observation(gal.psfs[b][e].copy(), weight=psf_wt, jacobian=psf_jac)
            off_r, off_c = gal.offsets[b][e]
            gal_jac = ngmix.Jacobian(row=cen0 + off_r, col=cen0 + off_c, wcs=wcs)
            olist.append(
                Observation(
                    gal.images[b][e].copy(), weight=gal.weights[b][e].copy(),
                    jacobian=gal_jac, psf=psf_obs, noise=gal.noises[b][e].copy(),
                )
            )
        mbobs.append(olist)

    pixel_scale = float(np.mean(pix_scales))
    prior = ngmix.joint_prior.PriorSimpleSep(
        ngmix.priors.CenPrior(0.0, 0.0, pixel_scale, pixel_scale, rng=rng),
        ngmix.priors.GPriorBA(0.4, rng=rng),
        ngmix.priors.FlatPrior(-1.0, 1e3, rng=rng),
        [ngmix.priors.FlatPrior(-100.0, 1e9, rng=rng) for _ in range(n_bands)]
        if n_bands > 1 else ngmix.priors.FlatPrior(-100.0, 1e9, rng=rng),
    )
    psf_prior = ngmix.joint_prior.PriorSimpleSep(
        ngmix.priors.CenPrior(0.0, 0.0, pixel_scale, pixel_scale, rng=rng),
        ngmix.priors.GPriorBA(0.4, rng=rng),
        ngmix.priors.FlatPrior(-1.0, 1e3, rng=rng),
        ngmix.priors.FlatPrior(-100.0, 1e9, rng=rng),
    )
    fitter = ngmix.fitting.Fitter(model="gauss", prior=prior)
    guesser = ngmix.guessers.TPSFFluxAndPriorGuesser(rng=rng, T=0.25, prior=prior)
    psf_fitter = ngmix.fitting.Fitter(model="gauss", prior=psf_prior)
    # Tier A1 fix: PSF flux guess = 1.0 (not galaxy's FLUX_AUTO!)
    psf_guesser = ngmix.guessers.TFluxGuesser(rng=rng, T=0.25, prior=psf_prior, flux=1.0)
    psf_runner = ngmix.runners.PSFRunner(fitter=psf_fitter, guesser=psf_guesser, ntry=2)
    runner = ngmix.runners.Runner(fitter=fitter, guesser=guesser, ntry=5)

    # Orig PSF fit (1x per epoch)
    for b in range(n_bands):
        for obs in mbobs[b]:
            psf_runner.go(obs.psf.copy())

    # MetaCal + set analytic reconv PSF gmix directly (SKIP 25x reconv PSF LM fits!)
    obsdict = {t: (ObsList() if n_bands == 1 else MultiBandObsList()) for t in types}
    if metacal_noise == "fixnoise":
        obs_in = mbobs[0] if n_bands == 1 else mbobs
        obsdict = ngmix.metacal.get_all_metacal(
            obs_in, psf="fitgauss", step=0.01, fixnoise=True, use_noise_image=True, rng=rng, types=types,
        )
        # Fit reconv PSF ONCE on noshear and share across 1p/1m/2p/2m!
        psf_runner.go(obsdict["noshear"])
        for t in types[1:]:
            if n_bands == 1:
                for i_e in range(len(obsdict[t])):
                    obsdict[t][i_e].psf.gmix = obsdict["noshear"][i_e].psf.gmix
                    obsdict[t][i_e].psf.meta["result"] = obsdict["noshear"][i_e].psf.meta["result"]
            else:
                for b in range(n_bands):
                    for i_e in range(len(obsdict[t][b])):
                        obsdict[t][b][i_e].psf.gmix = obsdict["noshear"][b][i_e].psf.gmix
                        obsdict[t][b][i_e].psf.meta["result"] = obsdict["noshear"][b][i_e].psf.meta["result"]
    else:
        nf = metacal.FusionFilter()
        nk = metacal.DeltaImpulse()
        for b in range(n_bands):
            if n_bands > 1:
                for t in types:
                    obsdict[t].append(ObsList())
            for obs in mbobs[b]:
                tpsf = get_fitgauss_target_psf(obs.psf.copy(), rng=rng, flux=float(obs.psf.image.sum()))
                todict = metacal.metacal_obs(obs=obs, noise_filter=nf, noise_kernel=nk, target_psf=tpsf, rng=rng, types=types)
                sig_rec = tpsf.sigma * (1.0 + 2.0 * SHEAR_STEP)
                reconv_gmix = ngmix.GMixModel([0.0, 0.0, 0.0, 0.0, 2.0 * sig_rec * sig_rec, float(obs.psf.image.sum())], "gauss")
                for t in types:
                    todict[t].psf.gmix = reconv_gmix
                    todict[t].psf.meta["result"] = {"flags": 0, "g": np.zeros(2), "T": 2.0 * sig_rec * sig_rec}
                    if n_bands == 1:
                        obsdict[t].append(todict[t])
                    else:
                        obsdict[t][b].append(todict[t])

    # Galaxy fit (stock ngmix LM, skipping reconv PSF runner!)
    resdict = {t: runner.go(obsdict[t]) for t in types}
    return {
        "g": np.array([resdict[t]["g"] if resdict[t]["flags"] == 0 else [np.nan, np.nan] for t in types]),
        "T": np.array([resdict[t].get("T", np.nan) for t in types]),
        "s2n": np.array([resdict[t].get("s2n", np.nan) for t in types]),
        "flags": np.array([resdict[t]["flags"] for t in types], dtype=np.int32),
    }


def run_path_a2_single(gal, metacal_noise: str = "fusion") -> dict:
    """Tier A2: A1 + Fast compiled CPU MetaCal engine (replaces GalSim FFTs) + stock ngmix LM."""
    rng = np.random.RandomState(gal.seed + 999)
    n_bands = gal.n_bands
    N = gal.stamp_size
    types = list(METACAL_TYPES)
    cen0 = (N - 1) / 2.0

    pix_scales = []
    obsdict = {t: (ObsList() if n_bands == 1 else MultiBandObsList()) for t in types}
    if n_bands > 1:
        for b in range(n_bands):
            for t in types:
                obsdict[t].append(ObsList())

    for b in range(n_bands):
        for e in range(len(gal.images[b])):
            wcs = gal.jacobs[b][e]
            jmat = np.array([[wcs.dudx, wcs.dudy], [wcs.dvdx, wcs.dvdy]], dtype=np.float64)
            pix_scales.append(np.sqrt(abs(wcs.pixelArea())))
            ims_5, sig_rec, nvf = fast_cpu_metacal_epoch(
                gal.images[b][e], gal.noises[b][e], gal.psfs[b][e], jmat, mode=metacal_noise
            )
            wt_mcal = gal.weights[b][e] / nvf
            off_r, off_c = gal.offsets[b][e]
            gal_jac = ngmix.Jacobian(row=cen0 + off_r, col=cen0 + off_c, wcs=wcs)
            psf_jac = ngmix.Jacobian(row=cen0, col=cen0, wcs=wcs)
            reconv_gmix = ngmix.GMixModel(
                [0.0, 0.0, 0.0, 0.0, 2.0 * sig_rec * sig_rec, float(gal.psfs[b][e].sum())], "gauss"
            )
            psf_dummy = Observation(gal.psfs[b][e], jacobian=psf_jac)
            psf_dummy.gmix = reconv_gmix
            psf_dummy.meta["result"] = {"flags": 0}
            for ti, t in enumerate(types):
                o = Observation(ims_5[ti], weight=wt_mcal, jacobian=gal_jac, psf=psf_dummy)
                if n_bands == 1:
                    obsdict[t].append(o)
                else:
                    obsdict[t][b].append(o)

    pixel_scale = float(np.mean(pix_scales))
    prior = ngmix.joint_prior.PriorSimpleSep(
        ngmix.priors.CenPrior(0.0, 0.0, pixel_scale, pixel_scale, rng=rng),
        ngmix.priors.GPriorBA(0.4, rng=rng),
        ngmix.priors.FlatPrior(-1.0, 1e3, rng=rng),
        [ngmix.priors.FlatPrior(-100.0, 1e9, rng=rng) for _ in range(n_bands)]
        if n_bands > 1 else ngmix.priors.FlatPrior(-100.0, 1e9, rng=rng),
    )
    fitter = ngmix.fitting.Fitter(model="gauss", prior=prior)
    guesser = ngmix.guessers.TPSFFluxAndPriorGuesser(rng=rng, T=0.25, prior=prior)
    runner = ngmix.runners.Runner(fitter=fitter, guesser=guesser, ntry=5)
    resdict = {t: runner.go(obsdict[t]) for t in types}
    return {
        "g": np.array([resdict[t]["g"] if resdict[t]["flags"] == 0 else [np.nan, np.nan] for t in types]),
        "T": np.array([resdict[t].get("T", np.nan) for t in types]),
        "s2n": np.array([resdict[t].get("s2n", np.nan) for t in types]),
        "flags": np.array([resdict[t]["flags"] for t in types], dtype=np.int32),
    }


def run_path_a3_single(gal, metacal_noise: str = "fusion", fit_orig_psf: bool = True) -> dict:
    """Tier A3: A2 + compiled @njit Analytic-Jacobian LM + symmetric noshear warm-start."""
    n_bands = gal.n_bands
    N = gal.stamp_size
    cen0 = (N - 1.0) / 2.0
    band_ids_list = []
    for b in range(n_bands):
        band_ids_list.extend([b] * len(gal.images[b]))
    E = len(band_ids_list)
    band_ids = np.array(band_ids_list, dtype=np.int32)

    mcal_ims = np.empty((5, E, N, N), dtype=np.float64)
    mcal_wts = np.empty((E, N, N), dtype=np.float64)
    vs = np.empty((E, N, N), dtype=np.float64)
    us = np.empty((E, N, N), dtype=np.float64)
    areas = np.empty(E, dtype=np.float64)
    psf_irr = np.empty(E, dtype=np.float64)
    psf_irc = np.zeros(E, dtype=np.float64)
    psf_icc = np.empty(E, dtype=np.float64)
    grid_1d = np.arange(N, dtype=np.float64) - cen0
    rg, cg = np.meshgrid(grid_1d, grid_1d, indexing="ij")

    idx = 0
    pix_scales = []
    for b in range(n_bands):
        for e in range(len(gal.images[b])):
            wcs = gal.jacobs[b][e]
            jmat = np.array([[wcs.dudx, wcs.dudy], [wcs.dvdx, wcs.dvdy]], dtype=np.float64)
            area = abs(wcs.pixelArea())
            pix_scales.append(math.sqrt(area))
            areas[idx] = area

            # Fast compiled orig_psf fit (optional, matching ShapePipe orig_psf column)
            if fit_orig_psf:
                u_p = jmat[0, 0] * cg + jmat[0, 1] * rg
                v_p = jmat[1, 0] * cg + jmat[1, 1] * rg
                p_init = np.array([0.0, 0.0, 0.0, 0.0, 0.25, float(gal.psfs[b][e].sum())])
                _lm_solve_nb(
                    p_init,
                    gal.psfs[b][e][None],
                    np.full((1, N, N), 1.0 / sp_ngmix.PSF_NOISE),
                    v_p[None], u_p[None], np.array([area]),
                    np.zeros(1), np.zeros(1), np.zeros(1),
                    np.zeros(1, dtype=np.int32), 1, math.sqrt(area), 0.4, 25, 1e-7, 1e-7, True,
                )

            ims_5, sig_rec, nvf = fast_cpu_metacal_epoch(
                gal.images[b][e], gal.noises[b][e], gal.psfs[b][e], jmat, mode=metacal_noise
            )
            mcal_ims[:, idx] = ims_5
            mcal_wts[idx] = gal.weights[b][e] / nvf
            psf_irr[idx] = sig_rec * sig_rec
            psf_icc[idx] = sig_rec * sig_rec

            off_r, off_c = gal.offsets[b][e]
            drow = rg - off_r
            dcol = cg - off_c
            us[idx] = jmat[0, 0] * dcol + jmat[0, 1] * drow
            vs[idx] = jmat[1, 0] * dcol + jmat[1, 1] * drow
            idx += 1

    pixel_scale = float(np.mean(pix_scales))
    ierrs = np.sqrt(np.maximum(mcal_wts, 0.0))
    f_init = _psf_template_flux_nb(mcal_ims[0], mcal_wts, vs, us, areas, psf_irr, band_ids, n_bands)
    init_ns = np.zeros(5 + n_bands, dtype=np.float64)
    init_ns[4] = 0.25
    init_ns[5:] = f_init

    g_out = np.empty((5, 2), dtype=np.float64)
    T_out = np.empty(5, dtype=np.float64)
    s2n_out = np.empty(5, dtype=np.float64)
    flags_out = np.empty(5, dtype=np.int32)

    p_ns, fl_ns, s2n_ns, _ = _lm_solve_nb(
        init_ns, mcal_ims[0], ierrs, vs, us, areas, psf_irr, psf_irc, psf_icc,
        band_ids, n_bands, pixel_scale, 0.4, 35, 1e-9, 1e-9, True,
    )
    g_out[0] = p_ns[2:4]
    T_out[0] = p_ns[4]
    s2n_out[0] = s2n_ns
    flags_out[0] = fl_ns

    warm_init = p_ns if fl_ns == 0 else init_ns
    for ti in range(1, 5):
        p_t, fl_t, s2n_t, _ = _lm_solve_nb(
            warm_init, mcal_ims[ti], ierrs, vs, us, areas, psf_irr, psf_irc, psf_icc,
            band_ids, n_bands, pixel_scale, 0.4, 20, 1e-9, 1e-9, True,
        )
        g_out[ti] = p_t[2:4]
        T_out[ti] = p_t[4]
        s2n_out[ti] = s2n_t
        flags_out[ti] = fl_t

    return {"g": g_out, "T": T_out, "s2n": s2n_out, "flags": flags_out}
