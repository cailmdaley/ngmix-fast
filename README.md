# ngmix-fast

Prototype fast engines for ngmix metacalibration as run by ShapePipe for UNIONS
(FusionFilter: multi-epoch r-band, `fitgauss`, joint response).

- `src/jax_ngmix/path_a_opt.py` — Path A3, CPU: Numba + SciPy half-plane metacal,
  analytic reconvolution PSF, compiled analytic-Jacobian Levenberg–Marquardt.
- `src/jax_ngmix/metacal_jax.py`, `fitter_jax.py`, `pipeline_jax.py` — batched JAX engine (GPU).
- `src/jax_ngmix/verify_parity.py`, `benchmarks.py`, `profile_stock.py` — parity against stock ngmix and timing.
- `tests/test_invariants.py` — invariants.
- `metacal-local.patch` — local change to `esheldon/metacal` used by the prototype
  (the campaign pins `cailmdaley/metacal@808cb293`).
- `results/` — benchmark/parity JSON and figures from synthetic stamps on Rorqual.

Notes: pando fiber `unions/ngmix-jax-speedup-redesign`.
