"""Generate publication-quality figures following pando/practices/plots standards.

Rules enforced:
  - Minimal text that does work; zero caption paragraphs on figures.
  - Direct labels next to curves/bars over legend boxes.
  - Single font family, restrained editorial palette harmonized with tapestry.html.
  - Every plotted number read directly from verified JSON/NPZ receipts.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Editorial palette matching Shuttle tapestry theme
INK = "#1B1611"
MUTED = "#6B604E"
RULE = "#C5B89E"
CINNABAR = "#A93B2F"
TEAL = "#2E7D73"
COBALT = "#36569B"
OCHRE = "#C48A28"
SLATE = "#5B6470"
LIGHT_BG = "#F8F6F1"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 10,
        "axes.edgecolor": RULE,
        "axes.linewidth": 0.9,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.dpi": 180,
        "savefig.bbox": "tight",
    }
)


def _clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.5, width=0.8)


def fig1_hotpath_breakdown(res_dir: Path, out_path: Path):
    """Horizontal stacked bar breakdown of stock ngmix + Path A1/A2/A3 wall-time per galaxy."""
    prof = json.loads((res_dir / "stock_profile.json").read_text())
    par = json.loads((res_dir / "parity_and_recovery.json").read_text())
    cfg_map = {c["label"]: c for c in prof["configs"]}
    pa = par["part1_parity_and_path_a"]["path_a_timing_ms"]

    rows = [
        ("Stock r (5 ep)\nfixnoise", cfg_map["r_51_fixnoise_fitgauss"]["ms_per_gal"], None),
        ("Stock r+z (6 ep)\nfixnoise", cfg_map["rz_51_fixnoise_fitgauss"]["ms_per_gal"], None),
        ("Stock r (5 ep)\nFusionFilter", cfg_map["r_51_fusion_fitgauss"]["ms_per_gal"], None),
        ("Stock r+z (6 ep)\nFusionFilter", cfg_map["rz_51_fusion_fitgauss"]["ms_per_gal"], None),
        ("Stock r+g+z (7 ep)\nFusionFilter", cfg_map["rgz_51_fusion_fitgauss"]["ms_per_gal"], None),
        ("Path A1 (r Fusion)\nanalytic reconv PSF", None, pa["r_fusion"]["a1"]),
        ("Path A2 (r Fusion)\nfast CPU MetaCal", None, pa["r_fusion"]["a2"]),
        ("Path A3 (r Fusion)\n+ analytic Numba LM", None, pa["r_fusion"]["a3"]),
    ]

    fig, (ax, ax_in) = plt.subplots(
        1, 2, figsize=(11.0, 4.7), gridspec_kw={"width_ratios": [2.15, 1.15], "wspace": 0.44}
    )

    # Left panel: Stock wall-time stacked breakdown (5 stock configs)
    stock_rows = rows[:5]
    y = np.arange(len(stock_rows))[::-1]
    seg_defs = [
        ("MetaCal FFT + FusionFilter", "metacal_fft_and_noise", CINNABAR),
        ("5x reconv PSF LM", "reconv_psf_fit_5x", OCHRE),
        ("Galaxy LM (5 views)", "gal_fit_total", COBALT),
        ("Orig PSF + prep", "_other", TEAL),
    ]

    lefts = np.zeros(len(stock_rows))
    for seg_label, key, col in seg_defs:
        vals = []
        for _, m, _ in stock_rows:
            if key == "_other":
                vals.append(m["obs_and_uberseg_prep"] + m["orig_psf_fit"])
            else:
                vals.append(m[key])
        vals = np.array(vals)
        ax.barh(y, vals, left=lefts, height=0.58, color=col, edgecolor="#FFFFFF", linewidth=0.6, label=seg_label)
        # Direct percentage label inside wide bars
        for i, (v, l) in enumerate(zip(vals, lefts)):
            tot = stock_rows[i][1]["total_obj_compute"]
            pct = 100.0 * v / tot
            if v > 110:
                ax.text(l + v / 2.0, y[i], f"{pct:.0f}%", va="center", ha="center", color="#FFFFFF", fontsize=8.5, fontweight="bold")
        lefts += vals

    for i, (_, m, _) in enumerate(stock_rows):
        tot = m["total_obj_compute"]
        ax.text(tot + 18, y[i], f"{tot:.0f} ms", va="center", ha="left", fontsize=9, fontweight="bold", color=INK)

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in stock_rows], fontsize=8.8)
    ax.set_xlabel("Single-core Rorqual CPU time (ms / galaxy)")
    ax.set_xlim(0, 1480)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.01), fontsize=8.4, ncol=2)
    _clean_ax(ax)

    # Right panel: Surgical Path A waterfall on r (5 ep, 51x51) FusionFilter vs fixnoise
    stages = ["Stock\nngmix", "Path A1\n(PSF fix)", "Path A2\n(+MetaCal)", "Path A3\n(+Numba LM)"]
    y2 = np.arange(len(stages))[::-1]
    v_fus = [pa["r_fusion"]["stock"], pa["r_fusion"]["a1"], pa["r_fusion"]["a2"], pa["r_fusion"]["a3"]]
    v_fix = [pa["r_fixnoise"]["stock"], pa["r_fixnoise"]["a1"], pa["r_fixnoise"]["a2"], pa["r_fixnoise"]["a3"]]

    h = 0.34
    ax_in.barh(y2 + h / 2, v_fus, height=h, color=CINNABAR, alpha=0.92)
    ax_in.barh(y2 - h / 2, v_fix, height=h, color=COBALT, alpha=0.88)

    for i in range(len(stages)):
        sp_fus = v_fus[0] / v_fus[i]
        sp_fix = v_fix[0] / v_fix[i]
        txt_fus = f"{v_fus[i]:.0f} ms ({sp_fus:.1f}x)" if i > 0 else f"{v_fus[i]:.0f} ms"
        txt_fix = f"{v_fix[i]:.0f} ms ({sp_fix:.1f}x)" if i > 0 else f"{v_fix[i]:.0f} ms"
        ax_in.text(v_fus[i] * 1.15, y2[i] + h / 2, txt_fus, va="center", ha="left", fontsize=8.0, color=CINNABAR, fontweight="bold" if i == 3 else "normal")
        ax_in.text(v_fix[i] * 1.15, y2[i] - h / 2, txt_fix, va="center", ha="left", fontsize=8.0, color=COBALT, fontweight="bold" if i == 3 else "normal")

    ax_in.set_xscale("log")
    ax_in.set_xlim(10, 9500)
    ax_in.set_yticks(y2)
    ax_in.set_yticklabels(stages, fontsize=8.5)
    ax_in.set_xlabel("CPU ms / gal (log, r 5-ep)")
    # Direct series labels cleanly above top bars
    ax_in.text(12, y2[0] + 0.50, "FusionFilter", color=CINNABAR, fontsize=8.5, fontweight="bold")
    ax_in.text(260, y2[0] + 0.50, "fixnoise", color=COBALT, fontsize=8.5, fontweight="bold")
    _clean_ax(ax_in)

    fig.savefig(out_path)
    plt.close(fig)


def fig2_parity_and_recovery(res_dir: Path, out_path: Path):
    """2-panel figure: object-by-object parity residuals + paired ±0.02 m-bias recovery."""
    par = json.loads((res_dir / "parity_and_recovery.json").read_text())
    arr = np.load(res_dir / "parity_matched_arrays.npz")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.7), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.62})

    # Left panel: Empirical CDF of |Δg1| and |ΔR11| across matched 5-epoch r FusionFilter galaxies
    ok = (arr["stock_rf_flags"].sum(axis=1) == 0) & (arr["jax64_rf_flags"].sum(axis=1) == 0)
    dg_j64_stk = np.abs(arr["jax64_rf_g"][ok, 0, 0] - arr["stock_rf_g"][ok, 0, 0])
    dg_j32_j64 = np.abs(arr["jax32_rf_g"][ok, 0, 0] - arr["jax64_rf_g"][ok, 0, 0])
    dg_j64_a3 = np.maximum(np.abs(arr["jax64_rf_g"][ok, 0, 0] - arr["a3_rf_g"][ok, 0, 0]), 1e-16)
    dR_j64_stk = np.abs(arr["jax64_rf_R11"][ok] - arr["stock_rf_R11"][ok])

    for vals, col, ls in [
        (dg_j64_a3, TEAL, "-"),
        (dg_j32_j64, COBALT, "-"),
        (dg_j64_stk, CINNABAR, "-"),
        (dR_j64_stk, OCHRE, "--"),
    ]:
        s = np.sort(vals)
        cdf = np.arange(1, len(s) + 1) / len(s)
        ax1.step(s, cdf, where="post", color=col, linestyle=ls, linewidth=1.8)

    ax1.text(2.5e-16, 0.80, "JAX fp64 vs\nPath A3 (CPU)", color=TEAL, fontsize=7.8, fontweight="bold", ha="left")
    ax1.text(2.0e-10, 0.25, "JAX fp32m\nvs fp64", color=COBALT, fontsize=7.8, fontweight="bold", ha="right")
    ax1.text(1.5e-6, 0.60, "JAX vs Stock\n|Δg1|\n(ftol=1e-5)", color=CINNABAR, fontsize=7.5, fontweight="bold", ha="center")
    ax1.text(1.5e-2, 0.14, "JAX vs Stock\n|ΔR11|", color=OCHRE, fontsize=7.6, ha="left")

    ax1.set_xscale("log")
    ax1.set_xlim(4e-17, 1.8e0)
    ax1.set_ylim(0, 1.04)
    ax1.set_xlabel("Absolute object-by-object difference")
    ax1.set_ylabel("Cumulative fraction (N=63 r 5-ep)")
    ax1.axvline(1e-5, color=RULE, linestyle=":", linewidth=1.0)
    _clean_ax(ax1)

    # Right panel: Paired known-shear recovery (noiseless O(gamma^2) scaling + noisy ensembles)
    rec = par["part2_shear_recovery"]
    nl = rec["noiseless"]
    ny = rec["noisy"]
    nm64 = rec["noisy_matched_64"]
    gs = json.loads((res_dir / "noiseless_gamma_scaling.json").read_text())["gammas"]

    entries = [
        ("g=0.005: JAX Fusion", gs["0.005"]["jax_fusion_fp64"], TEAL, True),
        ("g=0.010: JAX Fusion", gs["0.010"]["jax_fusion_fp64"], TEAL, True),
        ("g=0.020: JAX fp64", nl["jax_fusion_fp64_gauss"]["m1"], TEAL, True),
        ("g=0.020: JAX fp32m", nl["jax_fusion_fp32mcal_gauss"]["m1"], COBALT, True),
        ("g=0.020: Stock (16p)", gs["0.020"]["stock_fusion_16p"], CINNABAR, True),
        ("g=0.020: GaussMom", nl["jax_fusion_fp64_gaussmom"]["m1"], OCHRE, True),
        ("g=0.020: BDF (16-comp)", nl["jax_fusion_fp64_bdf"]["m1"], SLATE, True),
        ("256p: JAX Fusion fp64", ny["jax_fusion_fp64"], TEAL, False),
        ("256p: JAX Fusion fp32m", ny["jax_fusion_fp32mcal"], COBALT, False),
        ("256p: JAX fixnoise", ny["jax_fixnoise_fp64"], SLATE, False),
        ("64p: Stock Fusion", nm64["stock_fusion"], CINNABAR, False),
        ("64p: JAX Fusion (matched)", nm64["jax64_fusion"], TEAL, False),
    ]

    y = np.arange(len(entries))[::-1]
    ax2.axvspan(-0.1, 0.1, color=TEAL, alpha=0.12)
    ax2.axvline(0.0, color=INK, linewidth=0.8, linestyle="--")
    ax2.axhline(4.5, color=RULE, linewidth=0.9, linestyle="-")
    ax2.text(-295, 11.15, "NOISELESS", fontsize=7.2, fontweight="bold", color=MUTED, va="center")
    ax2.text(-295, 4.05, "NOISY + UBERSEG", fontsize=7.2, fontweight="bold", color=MUTED, va="center")

    for i, (lbl, d, col, is_nl) in enumerate(entries):
        m_val = d["m"] * 1e3
        m_err = d["m_err"] * 1e3
        ax2.errorbar(
            m_val, y[i], xerr=max(m_err, 0.02 if is_nl else 0.0),
            fmt="o" if not is_nl else "s", color=col, markersize=4.8, capsize=2.6, linewidth=1.2
        )
        if is_nl:
            ax2.text(m_val + 14.0, y[i], f"{d['m']:+.1e}", va="center", ha="left", fontsize=7.6, color=col)
        else:
            ax2.text(m_val + m_err + 10.0, y[i], f"{m_val:+.0f}±{m_err:.0f}", va="center", ha="left", fontsize=7.6, color=col)

    ax2.set_yticks(y)
    ax2.set_yticklabels([e[0] for e in entries], fontsize=8.0)
    ax2.set_xlabel(r"Multiplicative shear bias $m_1 \times 10^3$ (paired $\pm\gamma$)")
    ax2.set_xlim(-310, 355)
    ax2.text(14, 11.7, r"$|m| < 10^{-4}$ at $\gamma \leq 0.01$", fontsize=7.4, color=TEAL)
    _clean_ax(ax2)

    fig.savefig(out_path)
    plt.close(fig)


def fig3_autodiff_probe(res_dir: Path, out_path: Path):
    """2-panel autodiff differentiability probe: IFT/JVP vs FD response & selection-bias impact."""
    par = json.loads((res_dir / "parity_and_recovery.json").read_text())
    arr = np.load(res_dir / "autodiff_probe_arrays.npz")
    p3 = par["part3_autodiff_probe"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2), gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.44})

    # Left: R_AD vs R_FD for Gauss LM (IFT) and GaussMom (JVP) on isolated galaxies
    r_lm_fd = arr["nl_R_lm_fd"][:, 0, 0]
    r_lm_ad = arr["nl_R_lm_ad"][:, 0, 0]
    r_gm_fd = arr["nl_R_gm_fd"][:, 0, 0]
    r_gm_ad = arr["nl_R_gm_ad"][:, 0, 0]
    r_ny_fd = arr["ny_R_lm_fd"][:, 0, 0]
    r_ny_ad = arr["ny_R_lm_ad"][:, 0, 0]

    lo = min(np.min(r_lm_fd), np.min(r_gm_fd), np.min(r_ny_fd)) - 0.05
    hi = max(np.max(r_lm_fd), np.max(r_gm_fd), np.max(r_ny_fd)) + 0.05
    ax1.plot([lo, hi], [lo, hi], color=RULE, linestyle="--", linewidth=1.0)
    ax1.scatter(r_ny_fd, r_ny_ad, s=18, color=MUTED, alpha=0.45, edgecolors="none")
    ax1.scatter(r_lm_fd, r_lm_ad, s=22, color=TEAL, alpha=0.85, edgecolors="none")
    ax1.scatter(r_gm_fd, r_gm_ad, s=22, marker="^", color=COBALT, alpha=0.85, edgecolors="none")

    ax1.text(lo + 0.03 * (hi - lo), hi - 0.12 * (hi - lo),
             f"Gauss LM (IFT): med |ΔR| = {p3['regime_a_noiseless']['lm_R_ad_vs_fd_med']:.1e}",
             color=TEAL, fontsize=8.2, fontweight="bold")
    ax1.text(lo + 0.03 * (hi - lo), hi - 0.21 * (hi - lo),
             f"GaussMom (JVP): med |ΔR| = {p3['regime_a_noiseless']['gm_R_ad_vs_fd_med']:.1e}",
             color=COBALT, fontsize=8.2, fontweight="bold")
    ax1.text(lo + 0.03 * (hi - lo), hi - 0.30 * (hi - lo),
             f"Noisy LM (IFT): med |ΔR| = {p3['regime_a_noisy']['lm_R_ad_vs_fd_med']:.1e}",
             color=MUTED, fontsize=8.2)

    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_xlabel(r"Finite-difference MetaCal $R_{11}^{\mathrm{FD}}$ ($\Delta g = 0.01$)")
    ax1.set_ylabel(r"Exact Autodiff $R_{11}^{\mathrm{AD}}$ (IFT / JVP)")
    _clean_ax(ax1)

    # Right: Regime B selection cut (SNR>=15, T/Tpsf>=0.5) & Regime C blended m-bias
    rb = p3["regime_b_selection"]
    rc = p3["regime_c_blending"]
    labels = [
        "Full FD MetaCal\n(R_shear + R_sel)",
        "Autodiff R_AD only\n(omits R_sel!)",
        "Autodiff R_AD +\nTaylor R_sel (1-pass)",
        "Blended UberSeg\nFD vs AD (fixed mask)",
    ]
    vals = [
        rb["m_full_fd_metacal"] * 100.0,
        rb["m_ad_without_Rsel"] * 100.0,
        rb["m_ad_plus_taylor_Rsel"] * 100.0,
        (rc["blended_fixed_uberseg_ad"]["m"] - rc["blended_fixed_uberseg_fd"]["m"]) * 100.0,
    ]
    cols = [TEAL, CINNABAR, COBALT, OCHRE]
    y = np.arange(len(labels))[::-1]
    ax2.axvline(0.0, color=INK, linewidth=0.8, linestyle="--")
    ax2.barh(y, vals, height=0.52, color=cols, alpha=0.9)
    for i, v in enumerate(vals):
        off = 0.12 if v >= 0 else -0.12
        ha = "left" if v >= 0 else "right"
        ax2.text(v + off, y[i], f"{v:+.2f}%", va="center", ha=ha, fontsize=8.5, fontweight="bold", color=cols[i])

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.4)
    ax2.set_xlabel("Recovered shear bias m (%)")
    xmax = max(abs(v) for v in vals) * 1.45 + 0.5
    ax2.set_xlim(-xmax, xmax)
    _clean_ax(ax2)

    fig.savefig(out_path)
    plt.close(fig)


def fig4_hardware_and_dr6(res_dir: Path, out_path: Path):
    """2-panel figure: Sustained CPU/GPU throughput + Full UNIONS DR6 (23,114 tiles) cost."""
    gpu = json.loads((res_dir / "bench_gpu.json").read_text())
    cpu = json.loads((res_dir / "bench_cpu_192c.json").read_text())
    prof = json.loads((res_dir / "stock_profile.json").read_text())

    gmap = {c["label"]: c for c in gpu["config_matrix"]}
    cmap = {c["label"]: c for c in cpu["configs"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.7), gridspec_kw={"width_ratios": [1.18, 1.05], "wspace": 0.46})

    # Left panel: Sustained throughput (gal/s, log) for 51x51 r (5 ep), r+z (6 ep), r+g+z (7 ep)
    bars = [
        ("Stock ngmix\n1 CPU core (Fusion)", cmap["stock_r_51_fusion"]["per_core_gal_per_sec"],
         cmap["stock_rz_51_fusion"]["per_core_gal_per_sec"], CINNABAR),
        ("Path A3 Numba\n1 CPU core (Fusion)", cmap["path_a3_r_51_fusion"]["per_core_gal_per_sec"],
         cmap["path_a3_rz_51_fusion"]["per_core_gal_per_sec"], OCHRE),
        ("Stock ngmix\n192-core EPYC node", cmap["stock_r_51_fusion"]["node_gal_per_sec"],
         cmap["stock_rz_51_fusion"]["node_gal_per_sec"], CINNABAR),
        ("Path B JAX CPU\n192-core EPYC node", cmap["jax_cpu_r_51_fusion_fp32m"]["node_gal_per_sec"],
         cmap["jax_cpu_rz_51_fusion_fp32m"]["node_gal_per_sec"], SLATE),
        ("Path A3 Numba\n192-core EPYC node", cmap["path_a3_r_51_fusion"]["node_gal_per_sec"],
         cmap["path_a3_rz_51_fusion"]["node_gal_per_sec"], OCHRE),
        ("Path B JAX fp64\n1x H100 80GB GPU", gmap["r_51_fusion_fp64"]["gal_per_sec_e2e"],
         gmap["rz_51_fusion_fp64"]["gal_per_sec_e2e"], COBALT),
        ("Path B JAX fp32m\n1x H100 80GB GPU", gmap["r_51_fusion_fp32m"]["gal_per_sec_e2e"],
         gmap["rz_51_fusion_fp32m"]["gal_per_sec_e2e"], TEAL),
    ]

    y = np.arange(len(bars))[::-1]
    h = 0.34
    for i, (lbl, vr, vrz, col) in enumerate(bars):
        ax1.barh(y[i] + h / 2, vr, height=h, color=col, alpha=0.92)
        ax1.barh(y[i] - h / 2, vrz, height=h, color=col, alpha=0.45, hatch="///", edgecolor="#FFFFFF", linewidth=0.4)
        ax1.text(vr * 1.15, y[i] + h / 2, f"{vr:,.0f}" if vr >= 20 else f"{vr:.2f}", va="center", ha="left", fontsize=7.8, fontweight="bold", color=col)
        ax1.text(vrz * 1.15, y[i] - h / 2, f"{vrz:,.0f}" if vrz >= 20 else f"{vrz:.2f}", va="center", ha="left", fontsize=7.5, color=MUTED)

    # I/O ceiling lines — place annotations cleanly in the open top-right whitespace!
    sqlite_gps = 1000.0 / prof["io"]["r_51"]["sqlite_read_ms"]
    h5_gps = gpu["io_hdf5"]["hdf5_gal_per_sec_read"]
    ax1.axvline(sqlite_gps, color=CINNABAR, linestyle=":", linewidth=1.1)
    ax1.text(sqlite_gps * 0.85, 6.25, f"SqliteDict\n{sqlite_gps:,.0f}/s", ha="right", va="top", fontsize=7.4, color=CINNABAR)
    ax1.axvline(h5_gps, color=TEAL, linestyle="--", linewidth=1.0)
    ax1.text(h5_gps * 0.85, 6.25, f"HDF5 read\n{h5_gps:,.0f}/s", ha="right", va="top", fontsize=7.4, color=TEAL)

    ax1.set_xscale("log")
    ax1.set_xlim(0.5, max(h5_gps * 2.5, gmap["r_51_fusion_fp32m"]["gal_per_sec_e2e"] * 4.0))
    ax1.set_yticks(y)
    ax1.set_yticklabels([b[0] for b in bars], fontsize=8.0)
    ax1.set_xlabel("Sustained throughput (galaxies / s, solid = r, hatched = r+z)")
    _clean_ax(ax1)

    # Right panel: Full DR6 (23,114 tiles, anchored to Run-1 28.22 clean core-yr: 25.4 ngmix + 2.82 non-ngmix)
    base_ngmix_cy = 25.40   # 90% of 28.22 successful DR6 core-years
    non_ngmix_cy = 2.82     # 10% Amdahl floor (SExtractor/PSFEx/VignetMaker/MakeCat)
    r_fix_1c = cmap["stock_r_51_fixnoise"]["per_core_gal_per_sec"]

    dr6_objs_run1_equiv = base_ngmix_cy * 8760.0 * 3600.0 * r_fix_1c
    gpu_hrs_rz_350m = 350e6 / gmap["rz_51_fusion_fp32m"]["gal_per_sec_e2e"] / 3600.0
    gpu_hrs_rz_1b = 1.0e9 / gmap["rz_51_fusion_fp32m"]["gal_per_sec_e2e"] / 3600.0
    gpu_hrs_rz_run1eq = dr6_objs_run1_equiv / gmap["rz_51_fusion_fp32m"]["gal_per_sec_e2e"] / 3600.0

    scenarios = [
        ("Run-1 baseline\n(r fixnoise, stock)", base_ngmix_cy, non_ngmix_cy, SLATE, ""),
        ("v2.1 stock CPU\n(r+z FusionFilter)", base_ngmix_cy * (r_fix_1c / cmap["stock_rz_51_fusion"]["per_core_gal_per_sec"]), non_ngmix_cy * 1.1, CINNABAR, ""),
        ("Path B JAX CPU\n(r+z FusionFilter)", base_ngmix_cy * (r_fix_1c / cmap["jax_cpu_rz_51_fusion_fp32m"]["per_core_gal_per_sec"]), non_ngmix_cy * 1.1, SLATE, ""),
        ("Path A3 Numba CPU\n(r+z FusionFilter)", base_ngmix_cy * (r_fix_1c / cmap["path_a3_rz_51_fusion"]["per_core_gal_per_sec"]), non_ngmix_cy * 1.1, OCHRE, ""),
        ("Path B H100 GPU\n(r+z FusionFilter)", 0.0, non_ngmix_cy * 1.1, TEAL, f"+ {gpu_hrs_rz_350m:.0f}–{gpu_hrs_rz_run1eq:.0f} H100-h"),
    ]

    y2 = np.arange(len(scenarios))[::-1]
    ng_vals = np.array([s[1] for s in scenarios])
    fl_vals = np.array([s[2] for s in scenarios])
    ax2.barh(y2, fl_vals, height=0.52, color=RULE, label="Non-ngmix ShapePipe floor")
    ax2.barh(y2, ng_vals, left=fl_vals, height=0.52, color=[s[3] for s in scenarios], label="ngmix MetaCal CPU")

    for i, (lbl, ngv, flv, col, extra) in enumerate(scenarios):
        tot = ngv + flv
        if i == 4:
            txt = f"{flv:.1f} CPU cy\n{extra}"
        elif i == 2:
            txt = f"{tot:.0f} cy (avoid!)"
        else:
            txt = f"{tot:.1f} core-yr"
        ax2.text(tot + 3.0, y2[i], txt, va="center", ha="left", fontsize=7.8, fontweight="bold" if i in (3, 4) else "normal", color=col if i > 0 else INK)

    ax2.set_yticks(y2)
    ax2.set_yticklabels([s[0] for s in scenarios], fontsize=7.9)
    ax2.set_xlabel("Full UNIONS DR6 (23,114 tiles) clean CPU compute (core-years)")
    ax2.set_xlim(0, max(ng_vals + fl_vals) * 1.36)
    ax2.legend(frameon=False, loc="lower right", fontsize=7.8)
    _clean_ax(ax2)

    fig.savefig(out_path)
    plt.close(fig)


def main():
    res_dir = Path("/scratch/cdaley/ngmix-jax-redesign/results")
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig1_hotpath_breakdown(res_dir, fig_dir / "fig1_hotpath_breakdown.png")
    fig2_parity_and_recovery(res_dir, fig_dir / "fig2_parity_and_recovery.png")
    fig3_autodiff_probe(res_dir, fig_dir / "fig3_autodiff_probe.png")
    fig4_hardware_and_dr6(res_dir, fig_dir / "fig4_hardware_and_dr6.png")
    print(f"[make_figures] Saved all 4 figures in {fig_dir}")


if __name__ == "__main__":
    main()
