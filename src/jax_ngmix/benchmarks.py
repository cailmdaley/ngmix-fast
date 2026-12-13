"""Real hardware throughput benchmarks on Rorqual H100 80GB GPU and 192-core CPU node.

Usage:
  GPU suite:  python -m jax_ngmix.benchmarks --mode gpu --out /scratch/cdaley/ngmix-jax-redesign/results/bench_gpu.json
  CPU suite:  python -m jax_ngmix.benchmarks --mode cpu --cores 192 --out /scratch/cdaley/ngmix-jax-redesign/results/bench_cpu.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np

from jax_ngmix.synthetic import generate_synthetic_galaxy, pack_batch_arrays


def _tile_batch(n_gal: int, stamp_size: int, bands: tuple[str, ...], n_r_epochs: int = 5) -> dict:
    """Build a synthetic batch by generating 16 unique realistic galaxies and tiling to n_gal."""
    n_base = min(16, n_gal)
    base = [
        generate_synthetic_galaxy(
            i + 1, seed=70000 + i, stamp_size=stamp_size, bands=bands, n_r_epochs=n_r_epochs
        )
        for i in range(n_base)
    ]
    gals = [base[i % n_base] for i in range(n_gal)]
    return pack_batch_arrays(gals)


def _gpu_peak_mem_mb() -> float:
    try:
        import jax
        st = jax.devices()[0].memory_stats()
        if st and "peak_bytes_in_use" in st:
            return float(st["peak_bytes_in_use"]) / (1024**2)
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0])
    except Exception:
        return -1.0


def run_io_benchmark() -> dict:
    """Measure contiguous HDF5 vs SqliteDict stamp read/write throughput for 2,000 galaxies (5 ep, 51x51)."""
    n_gal = 2000
    E, N = 5, 51
    rng = np.random.default_rng(42)
    imgs = rng.standard_normal((n_gal, E, N, N)).astype(np.float32)
    psfs = rng.standard_normal((n_gal, E, N, N)).astype(np.float32)
    wts = np.ones((n_gal, E, N, N), dtype=np.float32)
    jacs = np.broadcast_to(np.array([[-0.187, 0.0], [0.0, 0.187]], dtype=np.float64), (n_gal, E, 2, 2)).copy()
    offs = np.zeros((n_gal, E, 2), dtype=np.float64)

    with tempfile.TemporaryDirectory(prefix="ngmix_h5io_") as td:
        p = Path(td) / "tile_stamps.h5"
        t0 = time.perf_counter()
        with h5py.File(p, "w") as f:
            f.create_dataset("images", data=imgs, chunks=(256, E, N, N))
            f.create_dataset("psfs", data=psfs, chunks=(256, E, N, N))
            f.create_dataset("weights", data=wts, chunks=(256, E, N, N))
            f.create_dataset("jacobs", data=jacs)
            f.create_dataset("offsets", data=offs)
        t_h5_write = (time.perf_counter() - t0) / n_gal * 1e3

        t0 = time.perf_counter()
        with h5py.File(p, "r") as f:
            for start in range(0, n_gal, 512):
                end = min(start + 512, n_gal)
                _ = f["images"][start:end]
                _ = f["psfs"][start:end]
                _ = f["weights"][start:end]
                _ = f["jacobs"][start:end]
                _ = f["offsets"][start:end]
        t_h5_read = (time.perf_counter() - t0) / n_gal * 1e3
        file_mb = p.stat().st_size / (1024**2)

    return {
        "n_gal": n_gal,
        "hdf5_read_ms_per_gal": t_h5_read,
        "hdf5_write_ms_per_gal": t_h5_write,
        "hdf5_gal_per_sec_read": 1000.0 / t_h5_read,
        "hdf5_size_mb_per_100k_gal": file_mb * (100_000 / n_gal),
    }


def run_gpu_benchmarks(out_path: Path) -> dict:
    """Run full Rorqual H100 80GB GPU benchmark suite."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from jax_ngmix.pipeline_jax import make_batched_pipeline_fn

    dev = str(jax.devices()[0])
    print(f"[bench_gpu] Device: {dev}")
    results = {
        "device": dev,
        "gpu_name": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).strip(),
        "batch_scaling": [],
        "config_matrix": [],
        "io_hdf5": run_io_benchmark(),
    }

    def bench_one(
        label: str,
        stamp_size: int,
        bands: tuple[str, ...],
        batch_size: int,
        mode: str = "fusion",
        gal_model: str = "gauss",
        fp32_mcal: bool = True,
        compute_orig_psf: bool = True,
        n_repeats: int = 5,
    ) -> dict:
        b = _tile_batch(batch_size, stamp_size, bands, n_r_epochs=5)
        args = (
            jnp.asarray(b["images"]),
            jnp.asarray(b["noises"]),
            jnp.asarray(b["psfs"]),
            jnp.asarray(b["weights"]),
            jnp.asarray(b["jacobs"]),
            jnp.asarray(b["offsets"]),
        )
        pipe = make_batched_pipeline_fn(
            stamp_size=stamp_size,
            band_ids=b["band_ids"],
            n_bands=b["n_bands"],
            pixel_scale=b["pixel_scale"],
            mode=mode,
            psf_mode="fitgauss",
            gal_model=gal_model,
            fp32_mcal=fp32_mcal,
            compute_orig_psf=compute_orig_psf,
        )

        # Compile + warmup
        tc0 = time.perf_counter()
        out = pipe(*args)
        jax.block_until_ready(out["g"])
        t_compile = time.perf_counter() - tc0

        # One more warmup so cuFFT plans & memory pools are steady
        out = pipe(*args)
        jax.block_until_ready(out["g"])

        # Sustained steady-state timing (device-resident)
        times = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            out = pipe(*args)
            jax.block_until_ready(out["g"])
            times.append(time.perf_counter() - t0)

        # Host-to-device + compute + device-to-host end-to-end timing
        t0 = time.perf_counter()
        for _ in range(3):
            a_h2d = (
                jnp.asarray(b["images"]),
                jnp.asarray(b["noises"]),
                jnp.asarray(b["psfs"]),
                jnp.asarray(b["weights"]),
                jnp.asarray(b["jacobs"]),
                jnp.asarray(b["offsets"]),
            )
            o_e2e = pipe(*a_h2d)
            _ = np.asarray(o_e2e["g"])
        t_e2e = (time.perf_counter() - t0) / 3.0

        t_med = float(np.median(times))
        gps = batch_size / t_med
        gps_e2e = batch_size / t_e2e
        ms_gal = 1000.0 / gps
        ms_gal_e2e = 1000.0 / gps_e2e
        mem_mb = _gpu_peak_mem_mb()
        n_ok = int(np.sum(np.asarray(out["mcal_flags"]) == 0))

        rec = {
            "label": label,
            "stamp_size": stamp_size,
            "bands": list(bands),
            "n_epochs": int(len(b["band_ids"])),
            "batch_size": batch_size,
            "mode": mode,
            "gal_model": gal_model,
            "fp32_mcal": fp32_mcal,
            "compute_orig_psf": compute_orig_psf,
            "compile_sec": t_compile,
            "steady_batch_sec": t_med,
            "gal_per_sec": gps,
            "gal_per_sec_e2e": gps_e2e,
            "ms_per_gal": ms_gal,
            "ms_per_gal_e2e": ms_gal_e2e,
            "sec_per_100k_tile": 100_000.0 / gps_e2e,
            "mem_used_mb": mem_mb,
            "ok_frac": n_ok / batch_size,
        }
        print(
            f"  {label:36s} | B={batch_size:4d} | {gps:7.1f} gal/s (e2e {gps_e2e:7.1f}) | "
            f"{ms_gal:5.3f} ms/gal | 100k={100_000/gps_e2e:5.1f}s | compile={t_compile:4.1f}s | VRAM={mem_mb:.0f}MB"
        )
        return rec

    out_path.parent.mkdir(parents=True, exist_ok=True)
    print("\n--- GPU Batch Size Scaling (r 5-ep, 51x51, FusionFilter fp32_mcal + fp64 LM) ---")
    for B in [32, 64, 128, 256, 512, 1024]:
        results["batch_scaling"].append(
            bench_one(f"r_51_fusion_fp32m_B{B}", 51, ("r",), B, mode="fusion", fp32_mcal=True)
        )
        out_path.write_text(json.dumps(results, indent=2))

    print("\n--- GPU Full Configuration Matrix (B=512; B=128 for BDF) ---")
    matrix = [
        ("r_51_fixnoise_fp64", 51, ("r",), 512, "fixnoise", "gauss", False),
        ("r_51_fixnoise_fp32m", 51, ("r",), 512, "fixnoise", "gauss", True),
        ("r_51_fusion_fp64", 51, ("r",), 512, "fusion", "gauss", False),
        ("r_51_fusion_fp32m", 51, ("r",), 512, "fusion", "gauss", True),
        ("rz_51_fixnoise_fp32m", 51, ("r", "z"), 512, "fixnoise", "gauss", True),
        ("rz_51_fusion_fp64", 51, ("r", "z"), 512, "fusion", "gauss", False),
        ("rz_51_fusion_fp32m", 51, ("r", "z"), 512, "fusion", "gauss", True),
        ("rgz_51_fusion_fp64", 51, ("r", "g", "z"), 512, "fusion", "gauss", False),
        ("rgz_51_fusion_fp32m", 51, ("r", "g", "z"), 512, "fusion", "gauss", True),
        ("r_32_fusion_fp32m", 32, ("r",), 512, "fusion", "gauss", True),
        ("r_48_fusion_fp32m", 48, ("r",), 512, "fusion", "gauss", True),
        ("r_64_fusion_fp32m", 64, ("r",), 512, "fusion", "gauss", True),
        ("r_51_fusion_gaussmom", 51, ("r",), 512, "fusion", "gaussmom", True),
        ("r_51_fusion_bdf", 51, ("r",), 128, "fusion", "bdf", True),
    ]
    for label, dim, bands, B, mode, model, fp32 in matrix:
        results["config_matrix"].append(
            bench_one(label, dim, bands, B, mode=mode, gal_model=model, fp32_mcal=fp32)
        )
        out_path.write_text(json.dumps(results, indent=2))

    print(f"[bench_gpu] Saved -> {out_path}")
    return results


# --- Worker functions for CPU multiprocess benchmarks ---
def _worker_stock(args):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"
    wid, n_gal, dim, bands, mode = args
    from jax_ngmix.verify_parity import _run_stock_ngmix_single

    base = generate_synthetic_galaxy(1, seed=80000 + wid, stamp_size=dim, bands=bands, n_r_epochs=5)
    # Warmup 1
    _ = _run_stock_ngmix_single(base, mode)
    t0 = time.perf_counter()
    for _ in range(n_gal):
        _ = _run_stock_ngmix_single(base, mode)
    return time.perf_counter() - t0, n_gal


def _worker_path_a3(args):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"
    wid, n_gal, dim, bands, mode = args
    from jax_ngmix.path_a_opt import run_path_a3_single

    base = generate_synthetic_galaxy(1, seed=80000 + wid, stamp_size=dim, bands=bands, n_r_epochs=5)
    _ = run_path_a3_single(base, mode, fit_orig_psf=True)
    t0 = time.perf_counter()
    for _ in range(n_gal):
        _ = run_path_a3_single(base, mode, fit_orig_psf=True)
    return time.perf_counter() - t0, n_gal


def _worker_jax_cpu(args):
    wid, n_batches, batch_size, dim, bands, mode, fp32, n_threads = args
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["JAX_ENABLE_X64"] = "1"
    os.environ["XLA_FLAGS"] = (
        f"--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads={n_threads}"
    )
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n_threads)

    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from jax_ngmix.pipeline_jax import make_batched_pipeline_fn

    b = _tile_batch(batch_size, dim, bands, n_r_epochs=5)
    pipe = make_batched_pipeline_fn(
        stamp_size=dim,
        band_ids=b["band_ids"],
        n_bands=b["n_bands"],
        pixel_scale=b["pixel_scale"],
        mode=mode,
        psf_mode="fitgauss",
        gal_model="gauss",
        fp32_mcal=fp32,
        compute_orig_psf=True,
    )
    in_a = (
        jnp.asarray(b["images"]),
        jnp.asarray(b["noises"]),
        jnp.asarray(b["psfs"]),
        jnp.asarray(b["weights"]),
        jnp.asarray(b["jacobs"]),
        jnp.asarray(b["offsets"]),
    )
    # Compile + warmup
    o = pipe(*in_a)
    jax.block_until_ready(o["g"])
    t0 = time.perf_counter()
    for _ in range(n_batches):
        o = pipe(*in_a)
        jax.block_until_ready(o["g"])
    return time.perf_counter() - t0, n_batches * batch_size


def run_cpu_benchmarks(out_path: Path, n_cores: int = 192) -> dict:
    """Run full Rorqual 192-core CPU node benchmark (stock vs Path A3 vs Path B JAX CPU)."""
    cpu_model = subprocess.check_output(
        "lscpu | grep 'Model name' | head -n 1", shell=True, text=True
    ).strip()
    print(f"[bench_cpu] CPU: {cpu_model} | allocated cores={n_cores}")
    results = {"cpu_model": cpu_model, "n_cores": n_cores, "configs": []}

    # Pre-warm Numba disk cache in main process before spawning workers
    from jax_ngmix.path_a_opt import run_path_a3_single

    for bds in (("r",), ("r", "z"), ("r", "g", "z")):
        g0 = generate_synthetic_galaxy(1, seed=1, stamp_size=51, bands=bds, n_r_epochs=5)
        run_path_a3_single(g0, "fusion", fit_orig_psf=True)
        run_path_a3_single(g0, "fixnoise", fit_orig_psf=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 1. Stock ngmix scaled across n_cores workers (1 core per worker, matching production ShapePipe)
    for label, bands, mode, n_per_w in [
        ("stock_r_51_fixnoise", ("r",), "fixnoise", 6),
        ("stock_r_51_fusion", ("r",), "fusion", 4),
        ("stock_rz_51_fusion", ("r", "z"), "fusion", 3),
        ("stock_rgz_51_fusion", ("r", "g", "z"), "fusion", 3),
    ]:
        t_wall0 = time.perf_counter()
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_cores) as ex:
            res_w = list(ex.map(_worker_stock, [(i, n_per_w, 51, bands, mode) for i in range(n_cores)]))
        # Use median worker compute time (excludes process startup/Numba warmup!)
        worker_secs = [r[0] for r in res_w]
        tot_gals = sum(r[1] for r in res_w)
        # Sustained node throughput = sum(n_i / t_i)
        node_gps = float(sum(n / t for t, n in res_w))
        per_core_gps = node_gps / n_cores
        rec = {
            "label": label,
            "engine": "stock_ngmix",
            "bands": list(bands),
            "mode": mode,
            "workers": n_cores,
            "threads_per_worker": 1,
            "node_gal_per_sec": node_gps,
            "per_core_gal_per_sec": per_core_gps,
            "ms_per_gal_1core": 1000.0 / per_core_gps,
            "sec_per_100k_tile_1node": 100_000.0 / node_gps,
            "median_worker_sec": float(np.median(worker_secs)),
            "wall_incl_warmup_sec": time.perf_counter() - t_wall0,
            "total_galaxies_measured": tot_gals,
        }
        results["configs"].append(rec)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"  {label:28s} ({n_cores}c) | node={node_gps:7.1f} gal/s ({per_core_gps:5.2f}/c, {1000/per_core_gps:6.1f} ms/c) | 100k={100_000/node_gps:6.1f}s")

    # 2. Path A3 scaled across n_cores workers (1 core per worker)
    for label, bands, mode, n_per_w in [
        ("path_a3_r_51_fixnoise", ("r",), "fixnoise", 60),
        ("path_a3_r_51_fusion", ("r",), "fusion", 40),
        ("path_a3_rz_51_fusion", ("r", "z"), "fusion", 35),
        ("path_a3_rgz_51_fusion", ("r", "g", "z"), "fusion", 30),
    ]:
        t_wall0 = time.perf_counter()
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_cores) as ex:
            res_w = list(ex.map(_worker_path_a3, [(i, n_per_w, 51, bands, mode) for i in range(n_cores)]))
        worker_secs = [r[0] for r in res_w]
        tot_gals = sum(r[1] for r in res_w)
        node_gps = float(sum(n / t for t, n in res_w))
        per_core_gps = node_gps / n_cores
        rec = {
            "label": label,
            "engine": "path_a3_numba",
            "bands": list(bands),
            "mode": mode,
            "workers": n_cores,
            "threads_per_worker": 1,
            "node_gal_per_sec": node_gps,
            "per_core_gal_per_sec": per_core_gps,
            "ms_per_gal_1core": 1000.0 / per_core_gps,
            "sec_per_100k_tile_1node": 100_000.0 / node_gps,
            "median_worker_sec": float(np.median(worker_secs)),
            "wall_incl_warmup_sec": time.perf_counter() - t_wall0,
            "total_galaxies_measured": tot_gals,
        }
        results["configs"].append(rec)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"  {label:28s} ({n_cores}c) | node={node_gps:7.1f} gal/s ({per_core_gps:5.2f}/c, {1000/per_core_gps:6.1f} ms/c) | 100k={100_000/node_gps:6.1f}s")

    # 3. Path B (JAX CPU backend): 16 workers x 12 threads = 192 cores, B=16 (fits cleanly in RAM)
    n_threads = 12 if n_cores >= 48 else (4 if n_cores >= 16 else 1)
    n_workers = max(1, n_cores // n_threads)
    for label, bands, mode, fp32, B, n_b in [
        ("jax_cpu_r_51_fixnoise_fp32m", ("r",), "fixnoise", True, 16, 3),
        ("jax_cpu_r_51_fusion_fp32m", ("r",), "fusion", True, 16, 3),
        ("jax_cpu_r_51_fusion_fp64", ("r",), "fusion", False, 16, 2),
        ("jax_cpu_rz_51_fusion_fp32m", ("r", "z"), "fusion", True, 16, 2),
        ("jax_cpu_rgz_51_fusion_fp32m", ("r", "g", "z"), "fusion", True, 16, 2),
    ]:
        t_wall0 = time.perf_counter()
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            res_w = list(
                ex.map(
                    _worker_jax_cpu,
                    [(i, n_b, B, 51, bands, mode, fp32, n_threads) for i in range(n_workers)],
                )
            )
        worker_secs = [r[0] for r in res_w]
        tot_gals = sum(r[1] for r in res_w)
        node_gps = float(sum(n / t for t, n in res_w))
        per_core_gps = node_gps / n_cores
        rec = {
            "label": label,
            "engine": "jax_cpu",
            "bands": list(bands),
            "mode": mode,
            "fp32_mcal": fp32,
            "batch_size": B,
            "workers": n_workers,
            "threads_per_worker": n_threads,
            "node_gal_per_sec": node_gps,
            "per_core_gal_per_sec": per_core_gps,
            "ms_per_gal_1core": 1000.0 / per_core_gps,
            "sec_per_100k_tile_1node": 100_000.0 / node_gps,
            "median_worker_sec": float(np.median(worker_secs)),
            "wall_incl_warmup_sec": time.perf_counter() - t_wall0,
            "total_galaxies_measured": tot_gals,
        }
        results["configs"].append(rec)
        out_path.write_text(json.dumps(results, indent=2))
        print(
            f"  {label:28s} ({n_workers}x{n_threads}c) | node={node_gps:7.1f} gal/s ({per_core_gps:5.2f}/c, {1000/per_core_gps:6.1f} ms/c) | 100k={100_000/node_gps:6.1f}s"
        )

    print(f"[bench_cpu] Saved -> {out_path}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gpu", "cpu"], required=True)
    ap.add_argument("--cores", type=int, default=192)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.mode == "gpu":
        run_gpu_benchmarks(args.out)
    else:
        run_cpu_benchmarks(args.out, n_cores=args.cores)


if __name__ == "__main__":
    main()
