"""Fine-grained ground-truth hot-path profiler for stock ShapePipe ngmix MetaCal.

Measures exact wall-time breakdown (after full Numba JIT warmup) across:
  - SQLite (SqliteDict) + FITS I/O
  - Stamp prep (WCS Jacobian, UberSeg cKDTree, defect/weight prep, Observation construction)
  - Original PSF fit (average_original_psf, 1x per epoch)
  - MetaCal target PSF (get_fitgauss_target_psf / AZGauss)
  - MetaCal FFT reconvolution & noise symmetrization:
      * fixnoise (GalSim InterpolatedImage + drawImage x 2 passes x 5 types)
      * FusionFilter (delta impulse transfer + harmonic deficit solve + gal/noise drawKImage + ifft2)
  - Reconvolution PSF LM fitting inside bootstrap (5 types x E epochs!)
  - Galaxy LM fitting (guesser + calc_fdiff/Numba pixel loop + MINPACK LM + retries)
  - Result compilation & FITS writing

Covers:
  - fixnoise + fitgauss vs fusion + fitgauss vs fusion + azgauss
  - single-band r (5 epochs), multi-band r+z (6 epochs), multi-band r+g+z (7 epochs)
  - stamp sizes 32x32, 48x48, 51x51 (production ShapePipe), 64x64
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import galsim
import metacal
from metacal.metacalibration import Metacal as MetacalEngine
from metacal.obs import package_metacal_obs
from metacal.result import MetacalResult as MetacalRes
import ngmix
import numpy as np
from astropy.io import fits
from ngmix.metacal.fitgauss_target_psf import get_fitgauss_target_psf
from ngmix.observation import MultiBandObsList, Observation, ObsList
from shapepipe.modules.ngmix_package import ngmix as sp_ngmix
from sqlitedict import SqliteDict

from jax_ngmix.synthetic import (
    generate_synthetic_galaxy,
    make_multiband_prior,
    to_ngmix_mbobs,
    to_shapepipe_stamp,
)


def _profile_sqlite_and_fits_io(galaxies, tmpdir: Path) -> dict[str, float]:
    """Measure realistic ShapePipe SqliteDict unpickling + FITS catalogue write per galaxy."""
    n = len(galaxies)
    gal_db_path = tmpdir / "gal_vignet.sqlite"
    psf_db_path = tmpdir / "psf_vignet.sqlite"
    wt_db_path = tmpdir / "wt_vignet.sqlite"
    fl_db_path = tmpdir / "fl_vignet.sqlite"
    rms_db_path = tmpdir / "rms_vignet.sqlite"

    # Populate SqliteDict stores in exact ShapePipe schema
    with (
        SqliteDict(str(gal_db_path), autocommit=False) as gdb,
        SqliteDict(str(psf_db_path), autocommit=False) as pdb,
        SqliteDict(str(wt_db_path), autocommit=False) as wdb,
        SqliteDict(str(fl_db_path), autocommit=False) as fdb,
        SqliteDict(str(rms_db_path), autocommit=False) as rdb,
    ):
        for g in galaxies:
            k = str(g.obj_id)
            gd, pd, wd, fd, rd = {}, {}, {}, {}, {}
            for b in range(g.n_bands):
                for e in range(len(g.images[b])):
                    ek = f"exp{b}_{e}-{e}"
                    gd[ek] = {
                        "VIGNET": g.images[b][e].astype(np.float32),
                        "SEG_VIGNET": g.segs[b][e],
                        "NEIGHBOUR": np.zeros_like(g.flags[b][e], dtype=bool),
                        "OFF_TILE": np.zeros_like(g.flags[b][e], dtype=bool),
                        "OFFSET": g.offsets[b][e],
                    }
                    pd[ek] = {"VIGNET": g.psfs[b][e].astype(np.float32)}
                    wd[ek] = {"VIGNET": g.raw_weights[b][e].astype(np.float32)}
                    fd[ek] = {"VIGNET": g.flags[b][e]}
                    rd[ek] = {"VIGNET": np.full_like(g.images[b][e], g.sigmas[b][e], dtype=np.float32)}
            gdb[k], pdb[k], wdb[k], fdb[k], rdb[k] = gd, pd, wd, fd, rd
        for db in (gdb, pdb, wdb, fdb, rdb):
            db.commit()

    # Time reads (ShapePipe reads each store once per object)
    t0 = time.perf_counter()
    with (
        SqliteDict(str(gal_db_path)) as gdb,
        SqliteDict(str(psf_db_path)) as pdb,
        SqliteDict(str(wt_db_path)) as wdb,
        SqliteDict(str(fl_db_path)) as fdb,
        SqliteDict(str(rms_db_path)) as rdb,
    ):
        for g in galaxies:
            k = str(g.obj_id)
            _ = pdb[k]
            _ = gdb[k]
            _ = wdb[k]
            _ = fdb[k]
            _ = rdb[k]
    t_sqlite_read = (time.perf_counter() - t0) / n

    # Time FITS output write (5 HDUs x 35 columns)
    t0 = time.perf_counter()
    out_dict = sp_ngmix.empty_metacal_output()
    for name in out_dict:
        for col in out_dict[name]:
            out_dict[name][col] = np.zeros(n, dtype=np.float64)
    hdus = [fits.PrimaryHDU()]
    for name, cols in out_dict.items():
        fitscols = [fits.Column(name=c, format="D", array=v) for c, v in cols.items()]
        hdus.append(fits.BinTableHDU.from_columns(fitscols, name=name.upper()))
    fits.HDUList(hdus).writeto(tmpdir / "ngmix_out.fits", overwrite=True)
    t_fits_write = (time.perf_counter() - t0) / n

    return {"sqlite_read_ms": t_sqlite_read * 1e3, "fits_write_ms": t_fits_write * 1e3}


def profile_single_config(
    galaxies,
    metacal_noise: str = "fixnoise",
    metacal_psf: str = "fitgauss",
    blend_handling: str = "uberseg",
) -> dict:
    """Instrument every stage of ShapePipe's ngmix pipeline on a list of SyntheticGalaxies."""
    timers = defaultdict(float)
    n_ok = 0
    n_fail = 0
    n_retry_extra = 0
    total_nfev_gal = 0
    total_nfev_psf = 0
    n_gal = len(galaxies)
    n_bands = galaxies[0].n_bands
    types = list(sp_ngmix.METACAL_TYPES)

    for g in galaxies:
        rng = np.random.RandomState(g.seed + 999)
        t_obj_start = time.perf_counter()

        # --- Stage 1: WCS + UberSeg/weights + ngmix Observation/MultiBandObsList build ---
        t0 = time.perf_counter()
        mbobs = MultiBandObsList()
        pix_scales = []
        N = g.stamp_size
        cen0 = (N - 1) / 2.0
        for b in range(n_bands):
            olist = ObsList()
            for e in range(len(g.images[b])):
                wcs = g.jacobs[b][e]
                pix_scales.append(np.sqrt(abs(wcs.pixelArea())))
                obs = sp_ngmix.make_ngmix_observation(
                    g.images[b][e],
                    g.raw_weights[b][e],
                    g.flags[b][e],
                    g.psfs[b][e],
                    wcs,
                    rng,
                    bkg_rms=np.full((N, N), g.sigmas[b][e]),
                    centroid_source="wcs",
                    offset=g.offsets[b][e],
                    blend_handling=blend_handling,
                    seg=g.segs[b][e],
                    object_number=g.obj_id,
                    dilate_neighbour=1,
                    metacal_noise=metacal_noise,
                )
                olist.append(obs)
            mbobs.append(olist)
        obs_input = mbobs[0] if n_bands == 1 else mbobs
        pixel_scale = float(np.mean(pix_scales))
        prior = make_multiband_prior(pixel_scale, n_bands, rng)
        flux_guess = g.true_fluxes[0]
        # ShapePipe's runner uses the same prior for PSF (1-band) and galaxy (n_bands)
        psf_prior = make_multiband_prior(pixel_scale, 1, rng)
        fitter = ngmix.fitting.Fitter(model="gauss", prior=prior)
        guesser = ngmix.guessers.TPSFFluxAndPriorGuesser(rng=rng, T=0.25, prior=prior)
        psf_fitter = ngmix.fitting.Fitter(model="gauss", prior=psf_prior)
        psf_guesser = ngmix.guessers.TFluxGuesser(rng=rng, T=0.25, prior=psf_prior, flux=flux_guess)
        runner = ngmix.runners.Runner(fitter=fitter, guesser=guesser, ntry=5)
        psf_runner = ngmix.runners.PSFRunner(fitter=psf_fitter, guesser=psf_guesser, ntry=2)
        timers["obs_and_uberseg_prep"] += time.perf_counter() - t0

        # --- Stage 2: Original PSF fit (average_original_psf, 1x per epoch) ---
        t0 = time.perf_counter()
        for b in range(n_bands):
            for obs in mbobs[b]:
                psf_copy = obs.psf.copy()
                psf_runner.go(psf_copy)
                total_nfev_psf += psf_copy.meta["result"].get("nfev", 0)
        timers["orig_psf_fit"] += time.perf_counter() - t0

        # --- Stage 3: MetaCal shearing + noise symmetrization ---
        if metacal_noise == "fixnoise":
            t0 = time.perf_counter()
            obsdict = ngmix.metacal.get_all_metacal(
                obs_input,
                psf=metacal_psf,
                step=0.01,
                fixnoise=True,
                use_noise_image=True,
                rng=rng,
                types=types,
            )
            timers["metacal_fft_and_noise"] += time.perf_counter() - t0
        else:
            # Fine-grained split of FusionFilter: target_psf vs filter_build vs image+noise FFT
            noise_filter = metacal.FusionFilter(full=(metacal_noise == "fusion_full"))
            noise_kernel = metacal.DeltaImpulse()
            obsdict = {t: (ObsList() if n_bands == 1 else MultiBandObsList()) for t in types}
            for b in range(n_bands):
                if n_bands > 1:
                    for t in types:
                        obsdict[t].append(ObsList())
                for obs in mbobs[b]:
                    t1 = time.perf_counter()
                    tpsf = sp_ngmix._resolve_fusion_target_psf(obs, metacal_psf, rng)
                    timers["fusion_target_psf"] += time.perf_counter() - t1

                    wcs = obs.jacobian.get_galsim_wcs()
                    t1 = time.perf_counter()
                    hfilt, nvf = noise_filter(
                        psf_image=obs.psf.image,
                        wcs=wcs,
                        target_psf=tpsf,
                        dim=obs.image.shape[0],
                        types=types,
                        noise_kernel=noise_kernel,
                    )
                    timers["fusion_filter_build"] += time.perf_counter() - t1

                    t1 = time.perf_counter()
                    npix = hfilt[types[0]].shape[0]
                    mc_im = MetacalEngine(
                        image=obs.image, psf_image=obs.psf.image, wcs=wcs,
                        target_psf=tpsf, types=types, npix=npix,
                    )
                    mc_ims = mc_im.get_images()
                    mc_no = MetacalEngine(
                        image=obs.noise, psf_image=obs.psf.image, wcs=wcs,
                        target_psf=tpsf, types=types, npix=npix,
                        rotation=90 * galsim.degrees,
                    )
                    mc_nos = mc_no.get_filtered_images(hfilt)
                    od = {t: mc_ims[t] + mc_nos[t] for t in types}
                    res_mc = MetacalRes(
                        images=od, psf_image=mc_im.get_target_psf_image(), noise_var_factor=nvf,
                    )
                    todict = package_metacal_obs(res=res_mc, obs=obs, rng=rng)
                    timers["fusion_gal_noise_fft"] += time.perf_counter() - t1

                    for t in types:
                        if n_bands == 1:
                            obsdict[t].append(todict[t])
                        else:
                            obsdict[t][b].append(todict[t])
            timers["metacal_fft_and_noise"] = (
                timers["fusion_target_psf"]
                + timers["fusion_filter_build"]
                + timers["fusion_gal_noise_fft"]
            )

        # --- Stage 4: Reconvolution PSF fits inside bootstrap (5 types x E epochs!) ---
        t0 = time.perf_counter()
        clean_obsdict = {}
        for t, tobs in obsdict.items():
            psf_runner.go(tobs)
            clean_obsdict[t] = ngmix.bootstrap.remove_failed_psf_obs(tobs)
            # Count PSF nfev
            if n_bands == 1:
                for o in tobs:
                    total_nfev_psf += o.psf.meta["result"].get("nfev", 0)
            else:
                for ol in tobs:
                    for o in ol:
                        total_nfev_psf += o.psf.meta["result"].get("nfev", 0)
        timers["reconv_psf_fit_5x"] += time.perf_counter() - t0

        # --- Stage 5: Galaxy LM fits (5 metacal types, incl. guesser & retries) ---
        t0 = time.perf_counter()
        all_ok = True
        for t, tobs in clean_obsdict.items():
            # Explicitly track guesser vs LM + retries
            res = None
            for itry in range(5):
                tg = time.perf_counter()
                guess = guesser(obs=tobs)
                timers["gal_guesser"] += time.perf_counter() - tg

                tl = time.perf_counter()
                res = fitter.go(obs=tobs, guess=guess)
                timers["gal_lm_solve"] += time.perf_counter() - tl

                total_nfev_gal += max(int(res.get("nfev", 0)), 0)
                if res["flags"] == 0:
                    break
                n_retry_extra += 1
            if res is None or res["flags"] != 0:
                all_ok = False
        timers["gal_fit_total"] += time.perf_counter() - t0

        timers["total_obj_compute"] += time.perf_counter() - t_obj_start
        if all_ok:
            n_ok += 1
        else:
            n_fail += 1

    # Convert to ms/galaxy
    ms_per_gal = {k: (v / n_gal) * 1e3 for k, v in timers.items()}
    return {
        "metacal_noise": metacal_noise,
        "metacal_psf": metacal_psf,
        "stamp_size": galaxies[0].stamp_size,
        "bands": list(galaxies[0].band_names),
        "n_epochs_total": sum(len(x) for x in galaxies[0].images),
        "n_galaxies": n_gal,
        "n_ok": n_ok,
        "n_fail": n_fail,
        "extra_retries_per_gal": n_retry_extra / n_gal,
        "mean_nfev_gal_per_obj": total_nfev_gal / n_gal,
        "mean_nfev_psf_per_obj": total_nfev_psf / n_gal,
        "ms_per_gal": ms_per_gal,
        "gal_per_sec_1core": 1000.0 / ms_per_gal["total_obj_compute"],
    }


def run_full_profile(out_path: Path, n_gal: int = 30) -> dict:
    """Run complete profiling matrix after Numba warmup."""
    print(f"[profile_stock] Warming up Numba & GalSim...")
    warm = [generate_synthetic_galaxy(0, seed=1, stamp_size=48, bands=("r",), n_r_epochs=2)]
    profile_single_config(warm, metacal_noise="fixnoise", metacal_psf="fitgauss")
    profile_single_config(warm, metacal_noise="fusion", metacal_psf="fitgauss")
    profile_single_config(warm, metacal_noise="fusion", metacal_psf="azgauss")
    print("[profile_stock] Warmup done. Generating realistic UNIONS synthetic ensembles...")

    results = {"n_gal_per_cfg": n_gal, "configs": [], "io": {}}

    # Primary 51x51 (UNIONS production size) realistic ensembles: r (5 ep), r+z (6 ep), r+g+z (7 ep)
    gals_r_51 = [generate_synthetic_galaxy(i + 1, seed=1000 + i, stamp_size=51, bands=("r",), n_r_epochs=5) for i in range(n_gal)]
    gals_rz_51 = [generate_synthetic_galaxy(i + 1, seed=1000 + i, stamp_size=51, bands=("r", "z"), n_r_epochs=5) for i in range(n_gal)]
    gals_rgz_51 = [generate_synthetic_galaxy(i + 1, seed=1000 + i, stamp_size=51, bands=("r", "g", "z"), n_r_epochs=5) for i in range(n_gal)]

    # Measure SQLite + FITS I/O on r (5 ep) and r+z (6 ep)
    with tempfile.TemporaryDirectory(prefix="ngmix_io_") as td:
        results["io"]["r_51"] = _profile_sqlite_and_fits_io(gals_r_51, Path(td))
    with tempfile.TemporaryDirectory(prefix="ngmix_io_rz_") as td:
        results["io"]["rz_51"] = _profile_sqlite_and_fits_io(gals_rz_51, Path(td))

    # Stamp-size sweep (32, 48, 64) for r (5 ep)
    gals_r_32 = [generate_synthetic_galaxy(i + 1, seed=1000 + i, stamp_size=32, bands=("r",), n_r_epochs=5) for i in range(min(20, n_gal))]
    gals_r_48 = [generate_synthetic_galaxy(i + 1, seed=1000 + i, stamp_size=48, bands=("r",), n_r_epochs=5) for i in range(min(20, n_gal))]
    gals_r_64 = [generate_synthetic_galaxy(i + 1, seed=1000 + i, stamp_size=64, bands=("r",), n_r_epochs=5) for i in range(min(20, n_gal))]

    matrix = [
        ("r_51_fixnoise_fitgauss", gals_r_51, "fixnoise", "fitgauss"),
        ("r_51_fusion_fitgauss", gals_r_51, "fusion", "fitgauss"),
        ("r_51_fusion_azgauss", gals_r_51, "fusion", "azgauss"),
        ("rz_51_fixnoise_fitgauss", gals_rz_51, "fixnoise", "fitgauss"),
        ("rz_51_fusion_fitgauss", gals_rz_51, "fusion", "fitgauss"),
        ("rgz_51_fusion_fitgauss", gals_rgz_51, "fusion", "fitgauss"),
        ("r_32_fixnoise_fitgauss", gals_r_32, "fixnoise", "fitgauss"),
        ("r_32_fusion_fitgauss", gals_r_32, "fusion", "fitgauss"),
        ("r_48_fixnoise_fitgauss", gals_r_48, "fixnoise", "fitgauss"),
        ("r_48_fusion_fitgauss", gals_r_48, "fusion", "fitgauss"),
        ("r_64_fixnoise_fitgauss", gals_r_64, "fixnoise", "fitgauss"),
        ("r_64_fusion_fitgauss", gals_r_64, "fusion", "fitgauss"),
    ]

    for label, ds, noise_mode, psf_mode in matrix:
        r = profile_single_config(ds, metacal_noise=noise_mode, metacal_psf=psf_mode)
        r["label"] = label
        results["configs"].append(r)
        m = r["ms_per_gal"]
        tot = m["total_obj_compute"]
        print(
            f"  {label:28s} | total={tot:6.1f} ms/gal ({r['gal_per_sec_1core']:5.2f} gal/s) | "
            f"prep={m['obs_and_uberseg_prep']:4.1f} origPSF={m['orig_psf_fit']:4.1f} "
            f"mcalFFT={m['metacal_fft_and_noise']:5.1f} reconvPSF5x={m['reconv_psf_fit_5x']:5.1f} "
            f"galFit={m['gal_fit_total']:5.1f} (LM={m['gal_lm_solve']:5.1f}) | ok={r['n_ok']}/{r['n_galaxies']}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[profile_stock] Saved -> {out_path}")
    return results


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    run_full_profile(Path("/scratch/cdaley/ngmix-jax-redesign/results/stock_profile.json"), n_gal=30)
