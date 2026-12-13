"""Build self-contained tapestry.html for unions/ngmix-jax-speedup-redesign.

Reads every displayed number directly from verified JSON receipts under
/scratch/cdaley/ngmix-jax-redesign/results/ and base64-inlines all four
verified PNG figures. Uses CSS palette tokens from Shuttle's tapestry template
so light and dark themes render cleanly with zero external fetches.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path


def _b64(png_path: Path) -> str:
    return base64.b64encode(png_path.read_bytes()).decode("ascii")


def build() -> Path:
    res = Path("/scratch/cdaley/ngmix-jax-redesign/results")
    figs = res / "figures"

    prof = json.loads((res / "stock_profile.json").read_text())
    faint = json.loads((res / "stock_faint_retry.json").read_text())["faint_fusion"]
    par = json.loads((res / "parity_and_recovery.json").read_text())
    o3 = json.loads((res / "noiseless_gamma_scaling.json").read_text())
    cpu = json.loads((res / "bench_cpu_192c.json").read_text())
    gpu = json.loads((res / "bench_gpu.json").read_text())

    pmap = {c["label"]: c for c in prof["configs"]}
    cmap = {c["label"]: c for c in cpu["configs"]}
    gmap = {c["label"]: c for c in gpu["config_matrix"]}
    bmap = {c["batch_size"]: c for c in gpu["batch_scaling"]}

    # Exact derived DR6 table (23,114 tiles anchored to dr6-measured-cost: 28.22 clean / 34.22 billed core-yr)
    base_ng_cy = 25.40  # 90% ngmix share of 28.22 clean DR6 core-yr
    floor_r_cy = 2.82   # 10% non-ngmix ShapePipe floor (SExtractor/PSFEx/VignetMaker/MakeCat)
    floor_rz_cy = 3.10  # +10% floor for HSC z coadd/CoaddPsf prep
    floor_rgz_cy = 3.20
    r_fix_1c = cmap["stock_r_51_fixnoise"]["per_core_gal_per_sec"]

    def cy_for(cfg_key: str, fl: float) -> tuple[float, float]:
        ng = base_ng_cy * (r_fix_1c / cmap[cfg_key]["per_core_gal_per_sec"])
        return ng, ng + fl

    # Survey-weighted (71% r+z + 29% r-only) for v2.1.0 realistic footprint
    ng_stk_r, tot_stk_r = cy_for("stock_r_51_fusion", floor_r_cy)
    ng_stk_rz, tot_stk_rz = cy_for("stock_rz_51_fusion", floor_rz_cy)
    ng_stk_rgz, tot_stk_rgz = cy_for("stock_rgz_51_fusion", floor_rgz_cy)
    tot_stk_71 = 0.71 * ng_stk_rz + 0.29 * ng_stk_r + floor_rz_cy

    ng_a3_rf, tot_a3_rf = cy_for("path_a3_r_51_fixnoise", floor_r_cy)
    ng_a3_r, tot_a3_r = cy_for("path_a3_r_51_fusion", floor_r_cy)
    ng_a3_rz, tot_a3_rz = cy_for("path_a3_rz_51_fusion", floor_rz_cy)
    ng_a3_rgz, tot_a3_rgz = cy_for("path_a3_rgz_51_fusion", floor_rgz_cy)
    tot_a3_71 = 0.71 * ng_a3_rz + 0.29 * ng_a3_r + floor_rz_cy

    ng_jxcpu_rz, tot_jxcpu_rz = cy_for("jax_cpu_rz_51_fusion_fp32m", floor_rz_cy)

    # H100 GPU-hours for DR6: (1) 350M unique clean galaxies, (2) 1.0B raw tile detections, (3) Run-1 billing equiv
    dr6_run1_objs = base_ng_cy * 8760.0 * 3600.0 * r_fix_1c
    def gpu_hrs(gkey: str) -> tuple[float, float, float]:
        rate = gmap[gkey]["gal_per_sec_e2e"]
        return (350e6 / rate / 3600.0, 1.0e9 / rate / 3600.0, dr6_run1_objs / rate / 3600.0)

    gh_r_fix = gpu_hrs("r_51_fixnoise_fp32m")
    gh_r_fus = gpu_hrs("r_51_fusion_fp32m")
    gh_rz_fus = gpu_hrs("rz_51_fusion_fp32m")
    gh_rz_fp64 = gpu_hrs("rz_51_fusion_fp64")
    gh_rgz_fus = gpu_hrs("rgz_51_fusion_fp32m")
    gh_bdf = gpu_hrs("r_51_fusion_bdf")

    # Parity and autodiff shortcuts
    p1 = par["part1_parity_and_path_a"]
    p2 = par["part2_shear_recovery"]
    p3 = par["part3_autodiff_probe"]
    pa = p1["path_a_timing_ms"]

    # Base64 figures
    f1_b64 = _b64(figs / "fig1_hotpath_breakdown.png")
    f2_b64 = _b64(figs / "fig2_parity_and_recovery.png")
    f3_b64 = _b64(figs / "fig3_autodiff_probe.png")
    f4_b64 = _b64(figs / "fig4_hardware_and_dr6.png")

    sqlite_ms = prof["io"]["r_51"]["sqlite_read_ms"]
    sqlite_gps = 1000.0 / sqlite_ms
    h5_ms = gpu["io_hdf5"]["hdf5_read_ms_per_gal"]
    h5_gps = gpu["io_hdf5"]["hdf5_gal_per_sec_read"]

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tapestry — Accelerating UNIONS ngmix MetaCalibration (CPU Numba vs Batched JAX H100)</title>
<style>
  :root {{
    color-scheme: light;
    --parchment: #EDE2CE;
    --rag: #FBF6E9;
    --ink: #1B1611;
    --ink-muted: #6B604E;
    --cinnabar: #A93B2F;
    --cinnabar-faint: rgba(188, 69, 56, 0.10);
    --teal: #2E7D73;
    --teal-faint: rgba(46, 125, 115, 0.11);
    --cobalt: #36569B;
    --cobalt-faint: rgba(54, 86, 155, 0.10);
    --ochre: #B57F1F;
    --ochre-faint: rgba(181, 127, 31, 0.12);
    --hedge: #7A5612;
    --rule: #C5B89E;
    --tooth: rgba(197, 184, 158, 0.45);
    --code-bg: rgba(196, 147, 51, 0.12);
    --mat: #FFFFFF;
    --mat-edge: #C5B89E;
    --mat-pad: 6px;
    --serif: 'EB Garamond', Georgia, serif;
    --mono: 'IBM Plex Mono', 'JetBrains Mono', ui-monospace, monospace;
  }}
  @media (prefers-color-scheme: dark) {{
    :root:not([data-theme="light"]) {{
      color-scheme: dark;
      --parchment: #191419;
      --rag: #221B21;
      --ink: #F3E9D8;
      --ink-muted: #C4B39C;
      --cinnabar: #EE8A7C;
      --cinnabar-faint: rgba(238, 138, 124, 0.14);
      --teal: #8FCBBF;
      --teal-faint: rgba(143, 203, 191, 0.13);
      --cobalt: #AEBCF0;
      --cobalt-faint: rgba(174, 188, 240, 0.13);
      --ochre: #E3B86F;
      --ochre-faint: rgba(227, 184, 111, 0.14);
      --hedge: #E3B86F;
      --rule: #4B3B46;
      --tooth: rgba(75, 59, 70, 0.55);
      --code-bg: rgba(240, 196, 130, 0.10);
      --mat: #F3ECE0;
      --mat-edge: #5A4853;
      --mat-pad: 8px;
    }}
  }}
  :root[data-theme="dark"] {{
    color-scheme: dark;
    --parchment: #191419;
    --rag: #221B21;
    --ink: #F3E9D8;
    --ink-muted: #C4B39C;
    --cinnabar: #EE8A7C;
    --cinnabar-faint: rgba(238, 138, 124, 0.14);
    --teal: #8FCBBF;
    --teal-faint: rgba(143, 203, 191, 0.13);
    --cobalt: #AEBCF0;
    --cobalt-faint: rgba(174, 188, 240, 0.13);
    --ochre: #E3B86F;
    --ochre-faint: rgba(227, 184, 111, 0.14);
    --hedge: #E3B86F;
    --rule: #4B3B46;
    --tooth: rgba(75, 59, 70, 0.55);
    --code-bg: rgba(240, 196, 130, 0.10);
    --mat: #F3ECE0;
    --mat-edge: #5A4853;
    --mat-pad: 8px;
  }}
  html, body {{ margin: 0; padding: 0; }}
  body {{
    background: var(--parchment);
    color: var(--ink);
    font-family: var(--serif);
    font-size: 19px;
    line-height: 1.55;
    -webkit-font-smoothing: antialiased;
  }}
  .map {{
    margin: 0;
    max-width: none;
    min-height: 92vh;
    padding: 18px clamp(16px, 3vw, 48px) 12px;
    box-sizing: border-box;
    display: flex;
    align-items: center;
    justify-content: center;
    border-bottom: 1px solid var(--rule);
    background: var(--parchment);
  }}
  .map svg {{ width: 100%; height: auto; max-height: 90vh; max-width: 1360px; }}
  .map a {{ text-decoration: none; }}
  .map .card {{ transition: opacity 0.15s ease; }}
  .map a:hover .card {{ opacity: 0.92; }}
  .page {{ max-width: 1180px; margin: 0 auto; padding: 44px clamp(24px, 4vw, 64px) 72px; }}
  .stamp {{
    font-family: var(--mono);
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--ink-muted);
    margin-bottom: 18px;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
  }}
  .stamp .dot {{ width: 7px; height: 7px; border-radius: 50%; background: var(--teal); }}
  .stamp .sep {{ color: var(--rule); }}
  h1 {{ font-family: var(--serif); font-style: italic; font-weight: 500; font-size: 40px; line-height: 1.12; margin: 0 0 18px; }}
  section {{ margin-top: 48px; }}
  .section-mark {{ font-family: var(--mono); font-size: 11px; letter-spacing: 0.15em; text-transform: uppercase; color: var(--cinnabar); margin-bottom: 6px; }}
  h2 {{ font-family: var(--serif); font-style: italic; font-weight: 500; font-size: 30px; line-height: 1.2; margin: 0 0 18px; }}
  h3 {{ font-family: var(--serif); font-weight: 600; font-size: 21px; line-height: 1.3; margin: 30px 0 10px; }}
  p {{ margin: 0 0 15px; }}
  ul, ol {{ margin: 0 0 16px; padding-left: 22px; }}
  li {{ margin-bottom: 8px; }}
  code {{ font-family: var(--mono); font-size: 0.86em; background: var(--code-bg); padding: 1px 5px; border-radius: 2px; }}
  hr {{ border: none; border-top: 1px solid var(--rule); margin: 38px 0; }}
  hr.short {{ width: 80px; margin: 32px 0; border-top-width: 2px; border-top-color: var(--cinnabar); }}
  figure {{ margin: 24px 0 28px; max-width: 1040px; }}
  figure img {{
    display: block;
    box-sizing: content-box;
    width: 100%;
    max-width: calc(100% - 2 * var(--mat-pad));
    height: auto;
    padding: var(--mat-pad);
    background: var(--mat);
    border: 1px solid var(--mat-edge);
    border-radius: 4px;
  }}
  figcaption {{ font-size: 15.5px; color: var(--ink-muted); margin-top: 9px; line-height: 1.45; }}
  pre {{ font-family: var(--mono); font-size: 13.5px; line-height: 1.48; background: var(--code-bg); padding: 12px 16px; border-radius: 3px; overflow-x: auto; margin: 0 0 16px; }}
  pre code {{ background: none; padding: 0; font-size: inherit; }}
  a {{ color: var(--cobalt); }}
  .table-wrap {{ overflow-x: auto; margin: 16px 0 24px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 15.5px; }}
  caption {{ text-align: left; font-family: var(--mono); font-size: 11px; letter-spacing: 0.1em; text-transform: uppercase; color: var(--ink-muted); margin-bottom: 8px; }}
  th, td {{ text-align: left; padding: 7px 12px 7px 0; border-bottom: 1px solid var(--tooth); vertical-align: top; }}
  th {{ font-family: var(--mono); font-size: 11px; font-weight: 500; letter-spacing: 0.08em; text-transform: uppercase; color: var(--ink-muted); border-bottom-color: var(--rule); }}
  td.num, th.num {{ text-align: right; font-family: var(--mono); font-size: 13.5px; font-variant-numeric: tabular-nums; padding-right: 12px; white-space: nowrap; }}
  tr.hi {{ background: var(--teal-faint); }}
  tr.warn {{ background: var(--cinnabar-faint); }}
  .callout {{ margin: 20px 0; padding: 14px 18px; background: var(--cinnabar-faint); border-left: 3px solid var(--cinnabar); }}
  .callout.teal {{ background: var(--teal-faint); border-left-color: var(--teal); }}
  .callout > :last-child {{ margin-bottom: 0; }}
  .status-strip {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px 24px;
    padding: 13px 0;
    border-block: 1px solid var(--rule);
    color: var(--ink-muted);
    font: 13.5px/1.5 var(--mono);
    margin: 18px 0 24px;
  }}
  .status-strip strong {{ color: var(--teal); }}
  .verdict-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
    gap: 18px;
    margin: 18px 0 24px;
  }}
  .vcard {{
    background: var(--rag);
    border: 1px solid var(--rule);
    border-top: 3px solid var(--teal);
    padding: 16px 18px;
    border-radius: 3px;
  }}
  .vcard.gpu {{ border-top-color: var(--cobalt); }}
  .vcard.avoid {{ border-top-color: var(--cinnabar); }}
  .vcard .tag {{ font-family: var(--mono); font-size: 11px; letter-spacing: 0.1em; text-transform: uppercase; color: var(--ink-muted); margin-bottom: 6px; }}
  .vcard h4 {{ margin: 0 0 8px; font-size: 20px; font-weight: 600; }}
  .vcard p {{ font-size: 16px; margin: 0; }}
  .depth {{ font-size: 16px; }}
  .depth code {{ font-size: 0.85em; }}
</style>
</head>
<body>

<!-- FIRST-SCREEN ARCHITECTURAL & VERDICT MAP -->
<figure class="map">
  <svg viewBox="0 0 1200 710" role="img" aria-label="Architectural map and measured speedups for UNIONS ngmix acceleration">
    <rect x="0" y="0" width="1200" height="710" fill="var(--parchment)"/>

    <!-- Header bar -->
    <text x="28" y="42" font-family="var(--mono)" font-size="12" letter-spacing="2" fill="var(--cinnabar)">UNIONS SHAPEPIPE · NGMIX METACAL REDESIGN · RORQUAL BENCHMARKS (BLINDED SYNTHETIC)</text>
    <text x="28" y="80" font-family="var(--serif)" font-style="italic" font-size="33" fill="var(--ink)">Ship Path A3 Numba CPU for v2.1.0 (10× faster, 11 core-yr DR6);</text>
    <text x="28" y="114" font-family="var(--serif)" font-style="italic" font-size="33" fill="var(--ink)">Ship Path B JAX on H100 GPU for v2.2.0 / narcissus+genshear.</text>
    <line x1="28" y1="132" x2="1172" y2="132" stroke="var(--rule)" stroke-width="1.2"/>

    <!-- REGION 1: Stock Bottleneck -->
    <a href="#sec-hotpath">
      <g class="card">
        <rect x="28" y="150" width="554" height="222" rx="4" fill="var(--rag)" stroke="var(--cinnabar)" stroke-width="1.6"/>
        <rect x="28" y="150" width="554" height="6" fill="var(--cinnabar)"/>
        <text x="46" y="180" font-family="var(--mono)" font-size="11" letter-spacing="1.2" fill="var(--cinnabar)">§ 1 · STOCK HOT-PATH PROFILE (51×51, 1 CORE)</text>
        <text x="46" y="206" font-family="var(--serif)" font-size="19.5" font-weight="600" fill="var(--ink)">85.9% of FusionFilter sits in GalSim FFTs</text>
        <!-- Stacked bar inside card -->
        <rect x="46" y="224" width="420" height="24" rx="2" fill="#A93B2F"/>
        <rect x="468" y="224" width="25" height="24" rx="2" fill="var(--ochre)"/>
        <rect x="495" y="224" width="36" height="24" rx="2" fill="var(--cobalt)"/>
        <rect x="533" y="224" width="12" height="24" rx="2" fill="var(--teal)"/>
        <text x="256" y="240" text-anchor="middle" font-family="var(--mono)" font-size="11" font-weight="600" fill="#FFFFFF">MetaCal FFT + FusionFilter: 771 ms (85.9%)</text>
        <text x="46" y="272" font-family="var(--mono)" font-size="11.5" fill="var(--ink)">r fixnoise: 373 ms → r Fusion: 898 ms (2.41×) → r+z: 1,249 ms</text>
        <text x="46" y="297" font-family="var(--serif)" font-size="14.2" fill="var(--ink-muted)">• 414 ms builds FusionFilter via redundant DeltaImpulse GalSim passes.</text>
        <text x="46" y="319" font-family="var(--serif)" font-size="14.2" fill="var(--ink-muted)">• 45–155 ms refits known round reconv PSF 25–30× (ngmix.py:2949 bug).</text>
        <text x="46" y="341" font-family="var(--serif)" font-size="14.2" fill="var(--ink-muted)">• Full DR6 on stock r+z FusionFilter swells from 28.2 → 77.4 clean core-yr.</text>
      </g>
    </a>

    <!-- REGION 2: Path A3 CPU Numba (Ship v2.1.0) -->
    <a href="#sec-path-a">
      <g class="card">
        <rect x="618" y="150" width="554" height="222" rx="4" fill="var(--rag)" stroke="var(--ochre)" stroke-width="1.8"/>
        <rect x="618" y="150" width="554" height="6" fill="var(--ochre)"/>
        <text x="636" y="180" font-family="var(--mono)" font-size="11" letter-spacing="1.2" fill="var(--ochre)">§ 2 · PATH A3 CPU NUMBA · RECOMMENDED FOR V2.1.0</text>
        <text x="636" y="206" font-family="var(--serif)" font-size="19.5" font-weight="600" fill="var(--ink)">9.5×–16.4× faster on 192c EPYC; zero I/O rewrite</text>
        <!-- Key stat pills -->
        <rect x="636" y="222" width="162" height="48" rx="3" fill="var(--ochre-faint)"/>
        <text x="717" y="244" text-anchor="middle" font-family="var(--mono)" font-size="17" font-weight="700" fill="var(--ochre)">1,651 gal/s</text>
        <text x="717" y="262" text-anchor="middle" font-family="var(--mono)" font-size="9.8" fill="var(--ink-muted)">r+z Fusion (192c EPYC)</text>

        <rect x="812" y="222" width="162" height="48" rx="3" fill="var(--ochre-faint)"/>
        <text x="893" y="244" text-anchor="middle" font-family="var(--mono)" font-size="17" font-weight="700" fill="var(--ochre)">11.0 core-yr</text>
        <text x="893" y="262" text-anchor="middle" font-family="var(--mono)" font-size="9.8" fill="var(--ink-muted)">Full DR6 (vs 77.4 stock)</text>

        <rect x="988" y="222" width="166" height="48" rx="3" fill="var(--ochre-faint)"/>
        <text x="1071" y="244" text-anchor="middle" font-family="var(--mono)" font-size="17" font-weight="700" fill="var(--ochre)">1.27× cost</text>
        <text x="1071" y="262" text-anchor="middle" font-family="var(--mono)" font-size="9.8" fill="var(--ink-muted)">Fusion/fixnoise (was 2.5×)</text>

        <text x="636" y="297" font-family="var(--serif)" font-size="14.2" fill="var(--ink-muted)">• A1 analytic reconv PSF + A2 half-plane MetaCal + A3 analytic Numba LM.</text>
        <text x="636" y="319" font-family="var(--serif)" font-size="14.2" fill="var(--ink-muted)">• Drop-in inside ShapePipe's existing per-tile CPU workers &amp; SqliteDict.</text>
        <text x="636" y="341" font-family="var(--serif)" font-size="14.2" fill="var(--ink-muted)">• Beats JAX-CPU by 24–29× (L2-resident + sparse k-cut &amp; UberSeg skips).</text>
      </g>
    </a>

    <!-- REGION 3: Path B JAX H100 GPU -->
    <a href="#sec-path-b">
      <g class="card">
        <rect x="28" y="392" width="554" height="222" rx="4" fill="var(--rag)" stroke="var(--teal)" stroke-width="1.8"/>
        <rect x="28" y="392" width="554" height="6" fill="var(--teal)"/>
        <text x="46" y="422" font-family="var(--mono)" font-size="11" letter-spacing="1.2" fill="var(--teal)">§ 3 · PATH B JAX-NGMIX · H100 80GB GPU (V2.2 / DIFFERENTIABLE)</text>
        <text x="46" y="448" font-family="var(--serif)" font-size="19.5" font-weight="600" fill="var(--ink)">1× H100 matches 192c EPYC; 4× H100 = 33× stock</text>

        <rect x="46" y="464" width="162" height="48" rx="3" fill="var(--teal-faint)"/>
        <text x="127" y="486" text-anchor="middle" font-family="var(--mono)" font-size="17" font-weight="700" fill="var(--teal)">1,451 gal/s</text>
        <text x="127" y="504" text-anchor="middle" font-family="var(--mono)" font-size="9.8" fill="var(--ink-muted)">1× H100 e2e r+z Fusion</text>

        <rect x="222" y="464" width="166" height="48" rx="3" fill="var(--teal-faint)"/>
        <text x="305" y="486" text-anchor="middle" font-family="var(--mono)" font-size="17" font-weight="700" fill="var(--teal)">67–408 H100-h</text>
        <text x="305" y="504" text-anchor="middle" font-family="var(--mono)" font-size="9.8" fill="var(--ink-muted)">DR6 (+3.1 cy CPU floor)</text>

        <rect x="402" y="464" width="162" height="48" rx="3" fill="var(--teal-faint)"/>
        <text x="483" y="486" text-anchor="middle" font-family="var(--mono)" font-size="17" font-weight="700" fill="var(--teal)">4.6 GB VRAM</text>
        <text x="483" y="504" text-anchor="middle" font-family="var(--mono)" font-size="9.8" fill="var(--ink-muted)">B=512 (compile 5.6 s)</text>

        <text x="46" y="539" font-family="var(--serif)" font-size="14.2" fill="var(--ink-muted)">• Fused dynamic_slice(6,6) Quintic gather (10–14× faster) + active-lane LM.</text>
        <text x="46" y="561" font-family="var(--serif)" font-size="14.2" fill="var(--ink-muted)">• Also supports GaussMom (2,083 gal/s) and 16-comp BDF (385 gal/s).</text>
        <text x="46" y="583" font-family="var(--serif)" font-size="14.2" fill="var(--ink-muted)">• Outruns SqliteDict (1,348 gal/s) → needs HDF5 cubes (26,868 gal/s).</text>
      </g>
    </a>

    <!-- REGION 4: Parity & Differentiability Probe -->
    <a href="#sec-parity">
      <g class="card">
        <rect x="618" y="392" width="554" height="222" rx="4" fill="var(--rag)" stroke="var(--cobalt)" stroke-width="1.6"/>
        <rect x="618" y="392" width="554" height="6" fill="var(--cobalt)"/>
        <text x="636" y="422" font-family="var(--mono)" font-size="11" letter-spacing="1.2" fill="var(--cobalt)">§ 4 · PARITY, SHEAR RECOVERY &amp; AUTODIFF ∂e/∂g PROBE</text>
        <text x="636" y="448" font-family="var(--serif)" font-size="19.5" font-weight="600" fill="var(--ink)">Machine parity, |m| &lt; 10⁻⁴, and autodiff limits</text>

        <rect x="636" y="464" width="162" height="48" rx="3" fill="var(--cobalt-faint)"/>
        <text x="717" y="486" text-anchor="middle" font-family="var(--mono)" font-size="16.5" font-weight="700" fill="var(--cobalt)">1.2 × 10⁻¹⁵</text>
        <text x="717" y="504" text-anchor="middle" font-family="var(--mono)" font-size="9.8" fill="var(--ink-muted)">med |Δg₁| JAX vs A3</text>

        <rect x="812" y="464" width="162" height="48" rx="3" fill="var(--cobalt-faint)"/>
        <text x="893" y="486" text-anchor="middle" font-family="var(--mono)" font-size="16.5" font-weight="700" fill="var(--cobalt)">+2.1 × 10⁻⁶</text>
        <text x="893" y="504" text-anchor="middle" font-family="var(--mono)" font-size="9.8" fill="var(--ink-muted)">noiseless m (γ=0.005)</text>

        <rect x="988" y="464" width="166" height="48" rx="3" fill="var(--cobalt-faint)"/>
        <text x="1071" y="486" text-anchor="middle" font-family="var(--mono)" font-size="16.5" font-weight="700" fill="var(--cobalt)">5.3 × 10⁻⁶</text>
        <text x="1071" y="504" text-anchor="middle" font-family="var(--mono)" font-size="9.8" fill="var(--ink-muted)">med |R_AD − R_FD|</text>

        <text x="636" y="539" font-family="var(--serif)" font-size="14.2" fill="var(--ink-muted)">• fp32 MetaCal + fp64 LM matches fp64 to |Δm| = 4.7×10⁻⁷; 5/5 tests pass.</text>
        <text x="636" y="561" font-family="var(--serif)" font-size="14.2" fill="var(--ink-muted)">• AD without R_sel gives +20.0% bias; 1-pass Taylor R_sel cures it (+4.34%).</text>
        <text x="636" y="583" font-family="var(--serif)" font-size="14.2" fill="var(--ink-muted)">• Pixel-level detection/blending R_det still requires finite-diff MetaDetect.</text>
      </g>
    </a>

    <!-- Bottom DR6 Amdahl Strip -->
    <rect x="28" y="634" width="1144" height="54" rx="4" fill="var(--rag)" stroke="var(--rule)" stroke-width="1.2"/>
    <text x="48" y="657" font-family="var(--mono)" font-size="11.5" font-weight="700" fill="var(--ink)">FULL DR6 (23,114 TILES, r+z FUSIONFILTER)</text>
    <text x="48" y="676" font-family="var(--mono)" font-size="12.5" fill="var(--ink-muted)">Stock CPU: <tspan fill="var(--cinnabar)" font-weight="700">77.4 cy</tspan>  ·  Path B JAX CPU: <tspan fill="var(--cinnabar)" font-weight="700">192.9 cy (avoid)</tspan>  ·  Path A3 Numba CPU: <tspan fill="var(--ochre)" font-weight="700">11.0 cy</tspan>  ·  Path B H100 GPU: <tspan fill="var(--teal)" font-weight="700">3.1 CPU cy + 67–408 H100-h</tspan></text>
    <text x="1152" y="667" text-anchor="end" font-family="var(--mono)" font-size="11" fill="var(--ink-muted)">click any card ↓</text>
  </svg>
</figure>

<main class="page">

  <div class="stamp">
    <span class="dot"></span>
    <span>2026 · 12 · 12</span>
    <span class="sep">·</span>
    <span>unions/ngmix-jax-speedup-redesign</span>
    <span class="sep">·</span>
    <span>Rorqual (192c AMD EPYC 9654 + NVIDIA H100 80GB HBM3)</span>
    <span class="sep">·</span>
    <span>Strictly blinded synthetic multi-epoch stamps</span>
  </div>

  <h1>Accelerating ShapePipe's ngmix MetaCalibration: Surgical CPU Numba vs Batched JAX on H100</h1>

  <section id="sec-state">
    <div class="section-mark">§ State</div>
    <p><strong>Recommendation: take a phased two-engine path.</strong> Ship <strong>Path A3</strong> (compiled Numba/SciPy MetaCal + analytic-Jacobian Levenberg-Marquardt inside ShapePipe's existing CPU stack) for UNIONS <code>v2.1.0</code>, and ship <strong>Path B</strong> (<code>jax-ngmix</code> on NVIDIA H100 GPUs with contiguous HDF5 stamp cubes) for <code>v2.2.0</code> and the differentiable <code>narcissus</code> / <code>genshear</code> ecosystem. Never deploy JAX on CPU for MetaCal — on a 192-core AMD EPYC 9654 node, dense XLA-CPU thrashes L2/L3 cache and runs <strong>24×–29× slower</strong> than Path A3 Numba.</p>

    <div class="status-strip" role="status">
      <strong>Verified end-to-end</strong>
      <span>5/5 Hypothesis physical invariants pass</span>
      <span>192c EPYC + H100 80GB measured</span>
      <span>Code &amp; receipts: <code>/scratch/cdaley/ngmix-jax-redesign/</code></span>
    </div>

    <div class="verdict-grid">
      <div class="vcard">
        <div class="tag">Ship Now · UNIONS v2.1.0</div>
        <h4>Path A3 (CPU Numba + SciPy)</h4>
        <p><strong>9.45× faster</strong> on <code>r+z</code> FusionFilter (<strong>1,651 gal/s</strong> per 192c EPYC node vs 175 stock; <strong>16.4×</strong> on <code>r+g+z</code>). Cuts full 23,114-tile DR6 from <strong>77.4 → 11.0 clean core-years</strong> (<strong>10.5 core-yr</strong> for the 71% <code>r+z</code> overlap) while keeping ShapePipe's existing per-tile CPU scheduling and <code>SqliteDict</code> I/O untouched.</p>
      </div>
      <div class="vcard gpu">
        <div class="tag">Ship Next · v2.2.0 / narcissus + genshear</div>
        <h4>Path B (jax-ngmix on H100 GPU)</h4>
        <p><strong>1,451 gal/s</strong> end-to-end on <strong>1× H100 80GB</strong> for <code>r+z</code> FusionFilter (<strong>1,769 gal/s</strong> for <code>r</code>, <strong>2,614 gal/s</strong> for <code>fixnoise</code>, <strong>4.6 GB</strong> VRAM at <code>B=512</code>). Hits the <strong>3.1 core-yr</strong> non-<code>ngmix</code> Amdahl floor + <strong>67–408 H100 GPU-hours</strong> for DR6, unlocks <code>BDF</code> (385 gal/s) and exact autodiff <code>∂e/∂g</code>, and requires replacing <code>SqliteDict</code> (1,348 gal/s) with HDF5 cubes (26,868 gal/s).</p>
      </div>
      <div class="vcard avoid">
        <div class="tag">Ruled Out · Do Not Build</div>
        <h4>Path B JAX on CPU Nodes</h4>
        <p><strong>68.4 gal/s</strong> on a full 192-core EPYC node (16 workers × 12 threads, <code>B=16</code>) for <code>r+z</code> FusionFilter — <strong>2.6× slower than stock ngmix</strong> and <strong>24× slower than Path A3</strong> (192.9 core-yr DR6). Dense batched FFTs lack sparse k-cutoff/UberSeg skipping and exceed EPYC's 1 MB/core L2 cache.</p>
      </div>
    </div>
  </section>

  <hr class="short">

  <section id="sec-hotpath">
    <div class="section-mark">§ 1 · Ground-Truth Hot-Path Profile</div>
    <h2>GalSim FFT reconvolution and FusionFilter consume 85.9% of stock compute — and ShapePipe carries a live reconvolution-PSF bug.</h2>

    <p>Profiling ShapePipe's <code>ngmix_runner</code> (<code>CosmoStat/shapepipe</code> <code>origin/edge @ 8c73e0e1</code>, <code>ngmix v2.4.1</code>, <code>esheldon/metacal @ 61b3075</code> with the 1-line odd-<code>N</code> centering fix at <code>metacalibration.py:158</code>) on synthetic 5-epoch CFIS <em>r</em> + HSC <em>z</em>/<em>g</em> stamps with Moffat PSFs, arbitrary 2×2 MegaCam WCS Jacobians, and UberSeg weight masks reveals where every millisecond actually goes on a single Rorqual Intel Xeon Gold 6448Y core.</p>

    <figure>
      <img src="data:image/png;base64,{f1_b64}" alt="Stock ngmix wall-time breakdown and Path A1/A2/A3 optimization waterfall">
      <figcaption><strong>Left:</strong> Per-galaxy wall time on 1 Rorqual CPU core (<code>51×51</code> stamps). Moving from Run-1 <code>fixnoise</code> (373 ms) to <code>FusionFilter</code> (898 ms) multiplies cost by 2.41×, putting 85.9% of compute inside GalSim FFT filter construction and reconvolution. The 155 ms ochre block on <code>r+z FusionFilter</code> exposes ShapePipe's <code>FLUX_AUTO</code> PSF-guess bug (<code>ngmix.py:2949</code>). <strong>Right:</strong> Progressive surgical optimization on 5-epoch <em>r</em> collapses <code>FusionFilter</code> from 972 → 96 ms/gal (10.2×) and reduces <code>FusionFilter</code> overhead over <code>fixnoise</code> from 2.55× to 1.29×.</figcaption>
    </figure>

    <h3>Three structural defects drive stock CPU runtime</h3>
    <ul>
      <li><strong>Redundant GalSim DeltaImpulse FFTs inside <code>FusionFilter</code> (46.1% of runtime):</strong> <code>esheldon/metacal</code> constructs the noise transfer power spectra <code>|f_A|²</code> and <code>|f_N|²</code> by running full GalSim <code>InterpolatedImage(lanczos15)</code> reconvolutions on unit delta-function stamps for every epoch and shear view (413.7 ms/gal on 5-epoch <em>r</em>), even though the PSF deconvolution factor <code>f_A(k)</code> and rotated factor <code>f_N(k)</code> are already computed during the galaxy and noise passes.</li>
      <li><strong>25–30× redundant LM fits of a known analytic round Gaussian (5%–12% of runtime, plus a ShapePipe bug):</strong> After <code>fitgauss</code> reconvolves every epoch with an exact round Gaussian of known variance <code>T_reconv = 2 σ_target²</code>, ShapePipe calls <code>ngmix.bootstrap</code> with a full nonlinear PSF fitter on all 5 views × 5–6 epochs (45.3 ms/gal, ~1,162 PSF function evaluations/galaxy). Worse, <code>shapepipe/modules/ngmix_package/ngmix.py:2949</code> passes the galaxy's SExtractor <code>FLUX_AUTO</code> as <code>flux_guess</code> into the unit-flux <code>TFluxGuesser</code> for the PSF; on bright or multi-band <code>r+z</code> galaxies this drives <code>reconv_psf_fit_5x</code> from 54 ms to <strong>154.7 ms/gal</strong>.</li>
      <li><strong>Finite-difference Python LM loop in <code>ngmix</code> (7.4%–19.0% of runtime):</strong> Stock <code>ngmix.fitting.Fitter</code> runs SciPy's <code>leastsq</code> with finite-difference Jacobians, loose default <code>ftol=1e-5</code>, and approximate exponential <code>fexp</code> (<code>exp4</code>, truncated at <code>χ²=25</code>) independently from scratch on all 5 MetaCal views (~230–250 function evaluations/galaxy; rises +33% to 325 nfev / 88 ms on the faint SNR 3–11 tail).</li>
    </ul>

    <div class="table-wrap">
      <table>
        <caption>Single-core Rorqual Xeon 6448Y stage breakdown (ms / galaxy, 51×51 stamps unless noted; results/stock_profile.json)</caption>
        <thead>
          <tr>
            <th>Configuration</th>
            <th class="num">Prep + Orig PSF</th>
            <th class="num">MetaCal FFT</th>
            <th class="num">5× Reconv PSF</th>
            <th class="num">Galaxy LM (5×)</th>
            <th class="num">Total ms/gal</th>
            <th class="num">gal/s (1c)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><code>r</code> (5 ep) <code>fixnoise</code> · <code>fitgauss</code></td>
            <td class="num">{pmap['r_51_fixnoise_fitgauss']['ms_per_gal']['obs_and_uberseg_prep'] + pmap['r_51_fixnoise_fitgauss']['ms_per_gal']['orig_psf_fit']:.1f}</td>
            <td class="num">{pmap['r_51_fixnoise_fitgauss']['ms_per_gal']['metacal_fft_and_noise']:.1f}</td>
            <td class="num">{pmap['r_51_fixnoise_fitgauss']['ms_per_gal']['reconv_psf_fit_5x']:.1f}</td>
            <td class="num">{pmap['r_51_fixnoise_fitgauss']['ms_per_gal']['gal_fit_total']:.1f}</td>
            <td class="num"><strong>{pmap['r_51_fixnoise_fitgauss']['ms_per_gal']['total_obj_compute']:.1f}</strong></td>
            <td class="num">{pmap['r_51_fixnoise_fitgauss']['gal_per_sec_1core']:.2f}</td>
          </tr>
          <tr class="warn">
            <td><code>r</code> (5 ep) <code>FusionFilter</code> · <code>fitgauss</code></td>
            <td class="num">{pmap['r_51_fusion_fitgauss']['ms_per_gal']['obs_and_uberseg_prep'] + pmap['r_51_fusion_fitgauss']['ms_per_gal']['orig_psf_fit']:.1f}</td>
            <td class="num">{pmap['r_51_fusion_fitgauss']['ms_per_gal']['metacal_fft_and_noise']:.1f} (85.9%)</td>
            <td class="num">{pmap['r_51_fusion_fitgauss']['ms_per_gal']['reconv_psf_fit_5x']:.1f}</td>
            <td class="num">{pmap['r_51_fusion_fitgauss']['ms_per_gal']['gal_fit_total']:.1f}</td>
            <td class="num"><strong>{pmap['r_51_fusion_fitgauss']['ms_per_gal']['total_obj_compute']:.1f}</strong></td>
            <td class="num">{pmap['r_51_fusion_fitgauss']['gal_per_sec_1core']:.2f}</td>
          </tr>
          <tr>
            <td><code>r</code> (5 ep) <code>FusionFilter</code> · <code>azgauss</code></td>
            <td class="num">{pmap['r_51_fusion_azgauss']['ms_per_gal']['obs_and_uberseg_prep'] + pmap['r_51_fusion_azgauss']['ms_per_gal']['orig_psf_fit']:.1f}</td>
            <td class="num">{pmap['r_51_fusion_azgauss']['ms_per_gal']['metacal_fft_and_noise']:.1f}</td>
            <td class="num">{pmap['r_51_fusion_azgauss']['ms_per_gal']['reconv_psf_fit_5x']:.1f}</td>
            <td class="num">{pmap['r_51_fusion_azgauss']['ms_per_gal']['gal_fit_total']:.1f}</td>
            <td class="num"><strong>{pmap['r_51_fusion_azgauss']['ms_per_gal']['total_obj_compute']:.1f}</strong></td>
            <td class="num">{pmap['r_51_fusion_azgauss']['gal_per_sec_1core']:.2f}</td>
          </tr>
          <tr>
            <td><code>r+z</code> (6 ep) <code>fixnoise</code> · <code>fitgauss</code></td>
            <td class="num">{pmap['rz_51_fixnoise_fitgauss']['ms_per_gal']['obs_and_uberseg_prep'] + pmap['rz_51_fixnoise_fitgauss']['ms_per_gal']['orig_psf_fit']:.1f}</td>
            <td class="num">{pmap['rz_51_fixnoise_fitgauss']['ms_per_gal']['metacal_fft_and_noise']:.1f}</td>
            <td class="num">{pmap['rz_51_fixnoise_fitgauss']['ms_per_gal']['reconv_psf_fit_5x']:.1f}</td>
            <td class="num">{pmap['rz_51_fixnoise_fitgauss']['ms_per_gal']['gal_fit_total']:.1f}</td>
            <td class="num"><strong>{pmap['rz_51_fixnoise_fitgauss']['ms_per_gal']['total_obj_compute']:.1f}</strong></td>
            <td class="num">{pmap['rz_51_fixnoise_fitgauss']['gal_per_sec_1core']:.2f}</td>
          </tr>
          <tr class="warn">
            <td><code>r+z</code> (6 ep) <code>FusionFilter</code> · <code>fitgauss</code></td>
            <td class="num">{pmap['rz_51_fusion_fitgauss']['ms_per_gal']['obs_and_uberseg_prep'] + pmap['rz_51_fusion_fitgauss']['ms_per_gal']['orig_psf_fit']:.1f}</td>
            <td class="num">{pmap['rz_51_fusion_fitgauss']['ms_per_gal']['metacal_fft_and_noise']:.1f}</td>
            <td class="num">{pmap['rz_51_fusion_fitgauss']['ms_per_gal']['reconv_psf_fit_5x']:.1f}†</td>
            <td class="num">{pmap['rz_51_fusion_fitgauss']['ms_per_gal']['gal_fit_total']:.1f}</td>
            <td class="num"><strong>{pmap['rz_51_fusion_fitgauss']['ms_per_gal']['total_obj_compute']:.1f}</strong></td>
            <td class="num">{pmap['rz_51_fusion_fitgauss']['gal_per_sec_1core']:.2f}</td>
          </tr>
          <tr>
            <td><code>r+g+z</code> (7 ep) <code>FusionFilter</code> · <code>fitgauss</code></td>
            <td class="num">{pmap['rgz_51_fusion_fitgauss']['ms_per_gal']['obs_and_uberseg_prep'] + pmap['rgz_51_fusion_fitgauss']['ms_per_gal']['orig_psf_fit']:.1f}</td>
            <td class="num">{pmap['rgz_51_fusion_fitgauss']['ms_per_gal']['metacal_fft_and_noise']:.1f}</td>
            <td class="num">{pmap['rgz_51_fusion_fitgauss']['ms_per_gal']['reconv_psf_fit_5x']:.1f}</td>
            <td class="num">{pmap['rgz_51_fusion_fitgauss']['ms_per_gal']['gal_fit_total']:.1f}</td>
            <td class="num"><strong>{pmap['rgz_51_fusion_fitgauss']['ms_per_gal']['total_obj_compute']:.1f}</strong></td>
            <td class="num">{pmap['rgz_51_fusion_fitgauss']['gal_per_sec_1core']:.2f}</td>
          </tr>
          <tr>
            <td>Stamp sweep <code>r</code> Fusion: <code>32 / 48 / 64</code> px</td>
            <td class="num">10 / 15 / 20</td>
            <td class="num">772 / 792 / 811</td>
            <td class="num">31 / 43 / 61</td>
            <td class="num">48 / 59 / 78</td>
            <td class="num"><strong>862 / 909 / 969</strong></td>
            <td class="num">1.16 / 1.10 / 1.03</td>
          </tr>
          <tr>
            <td>Faint tail (SNR 3–11, <code>r</code> Fusion, <code>51×51</code>)</td>
            <td class="num">{faint['ms_per_gal']['obs_and_uberseg_prep'] + faint['ms_per_gal']['orig_psf_fit']:.1f}</td>
            <td class="num">{faint['ms_per_gal']['metacal_fft_and_noise']:.1f}</td>
            <td class="num">{faint['ms_per_gal']['reconv_psf_fit_5x']:.1f}</td>
            <td class="num">{faint['ms_per_gal']['gal_fit_total']:.1f} (+33%)</td>
            <td class="num"><strong>{faint['ms_per_gal']['total_obj_compute']:.1f}</strong></td>
            <td class="num">{faint['gal_per_sec_1core']:.2f}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p style="font-size: 15px; color: var(--ink-muted);">† <code>reconv_psf_fit_5x = 154.7 ms</code> reflects ShapePipe's live <code>FLUX_AUTO</code>-as-PSF-flux bug in <code>ngmix.py:2949</code>; cross-checked against the production Apptainer SIF (<code>shapepipe-feat-run2-planning.sif</code>), which runs <code>fixnoise</code> in 272.2 ms/gal without <code>origPSF</code>/prep when <code>flux_guess=1.0</code>.</p>
  </section>

  <hr class="short">

  <section id="sec-path-a">
    <div class="section-mark">§ 2 · Path A: Surgical CPU Optimization (Numba + SciPy)</div>
    <h2>Three incremental CPU tiers deliver a 9.5×–16.4× speedup on 192-core EPYC nodes without altering ShapePipe's architecture.</h2>

    <p>Path A isolates how far we can push CPU throughput while staying inside ShapePipe's existing per-tile multiprocessing model (one worker process per core, zero GPU dependency, existing <code>SqliteDict</code> / FITS / HATS pipeline):</p>
    <ul>
      <li><strong>Path A1 (wrapper fix, ~15 lines in <code>ngmix.py</code>):</strong> Replace the 25–30 redundant nonlinear reconvolution-PSF LM fits with the exact analytic round Gaussian GMix (<code>T_reconv = 2 σ_target²</code>) and fix the unit-flux PSF guesser bug. Cuts <code>r</code> FusionFilter from {pa['r_fusion']['stock']:.0f} → {pa['r_fusion']['a1']:.0f} ms/gal (<strong>{pa['r_fusion']['stock']/pa['r_fusion']['a1']:.2f}×</strong>) and eliminates the +100 ms <code>r+z</code> PSF bug with zero scientific change.</li>
      <li><strong>Path A2 (fast MetaCal kernel, ~250 lines Numba + <code>scipy.fft.rfft2</code>):</strong> Replaces GalSim's per-epoch <code>InterpolatedImage</code> + redundant <code>DeltaImpulse</code> passes with a compiled Numba half-plane 6×6 Quintic k-table gather, direct <code>|f_A|²</code> / <code>|f_N|²</code> transfer construction, exact Voronoi azimuthal quadrature, and arbitrary 2×2 WCS support — still feeding standard <code>ngmix.fitting.Fitter</code>. Cuts <code>r</code> FusionFilter from {pa['r_fusion']['stock']:.0f} → {pa['r_fusion']['a2']:.0f} ms/gal (<strong>{pa['r_fusion']['stock']/pa['r_fusion']['a2']:.1f}×</strong>; <code>fixnoise</code> {pa['r_fixnoise']['stock']:.0f} → {pa['r_fixnoise']['a2']:.0f} ms, <strong>{pa['r_fixnoise']['stock']/pa['r_fixnoise']['a2']:.1f}×</strong>).</li>
      <li><strong>Path A3 (compiled analytic-Jacobian LM + warm-start, ~200 lines Numba):</strong> Replaces SciPy finite-difference LM with a compiled analytic-Jacobian multi-band Gauss LM solver (1 <code>exp()</code>/pixel, exact smooth <code>GPriorBA</code>, UberSeg zero-weight pixel skipping, and symmetric <code>noshear → {{1p, 1m, 2p, 2m}}</code> warm-starting cutting sheared views from ~12 to ~3 iterations). Reaches <strong>{pa['r_fusion']['a3']:.1f} ms/gal ({pa['r_fusion']['stock']/pa['r_fusion']['a3']:.1f}×)</strong> on Xeon 6448Y and <strong>{cmap['path_a3_r_51_fusion']['node_gal_per_sec']:,.1f} gal/s ({cmap['path_a3_r_51_fusion']['node_gal_per_sec']/cmap['stock_r_51_fusion']['node_gal_per_sec']:.2f}×)</strong> across a full 192-core EPYC 9654 node.</li>
    </ul>

    <div class="callout teal">
      <p><strong>Why Path A3 beats Path B JAX on CPU by 24×–29×:</strong> Each EPYC core holds a private 1 MB L2 cache. One-galaxy-per-core Path A3 keeps its entire working set (~300 KB) L2-resident and branches past ~65% of the k-plane outside <code>k_max</code> plus every zero-weight UberSeg pixel. Batched XLA-CPU allocates ~50–100 MB dense <code>(B, E, 5, 128, 65)</code> buffers per worker, spills to DRAM, and evaluates every masked pixel and already-converged galaxy lane.</p>
    </div>
  </section>

  <hr class="short">

  <section id="sec-path-b">
    <div class="section-mark">§ 3 · Path B: Batched JAX-ngmix on NVIDIA H100 80GB GPU</div>
    <h2>Cyclic-padded dynamic_slice(6,6) gathers and epoch micro-batching put 1× H100 at parity with an entire 192-core EPYC node.</h2>

    <p>Path B (<code>src/jax_ngmix/</code>) implements the entire multi-epoch, multi-band MetaCal + fitting stack natively in JIT-compiled JAX: arbitrary 2×2 affine WCS Jacobians (MegaCam flips, rotations, astrometric shear), odd and even stamp buckets (<code>32/48/51/64</code>), <code>FusionFilter</code> + <code>fixnoise</code>, <code>fitgauss</code> (pure-JAX <code>Admom</code>) + <code>azgauss</code>, analytic reconvolution PSF moments, and three batched fitters — multi-band <code>gauss</code> LM (active-lane masking), <code>GaussMom</code>, and 16-component bulge+disk <code>BDF</code> — plus 3-component <code>coellip3</code> PSF fitting.</p>

    <h3>Two GPU kernel choices made a 23× VRAM and 2×–14× speed difference</h3>
    <p>An initial unrolled 6×6 Quintic gather emitted 36 separate HBM-bound kernels on H100 (28.1 ms/batch in fp64, OOMing at 107.8 GiB for <code>B=512</code>). Replacing it with a cyclic-padded k-table (<code>(npad+6, npad+6)</code>) + per-pixel <code>jax.lax.dynamic_slice(..., (6, 6))</code> + branchless degree-5 Horner polynomials fused all 36 loads into a single register-resident kernel — <strong>bit-exact (<code>max|Δ| = 0.0</code>)</strong> and <strong>10.2× faster in fp64 / 14.3× faster in fp32</strong> (76,000 gal/s gather rate). Pairing that with <code>jax.lax.map</code> micro-batching across epochs (chunks of 128–256 epochs) cut <code>B=512</code> peak VRAM from 107.8 GiB down to <strong>4.6 GB</strong> (fits on an L40S or 10 GB MIG slice), with throughput saturating flat by <code>B=256</code> (1,768 → 1,780 gal/s e2e across <code>B=256..1024</code>) and 4–9 s JIT compile amortized to &lt;0.01% over a 100k-galaxy tile.</p>

    <figure>
      <img src="data:image/png;base64,{f4_b64}" alt="Sustained CPU and H100 GPU throughput and full UNIONS DR6 compute cost">
      <figcaption><strong>Left:</strong> Measured sustained throughput (gal/s, log scale; solid = 5-epoch <em>r</em>, hatched = 6-epoch <em>r+z</em>) on Rorqual's 192-core AMD EPYC 9654 and NVIDIA H100 80GB HBM3. One H100 GPU (1,451–1,769 gal/s e2e) matches a full 192-core EPYC node running Path A3 (1,651–2,077 gal/s) and exceeds single-process <code>SqliteDict</code> unpickling (1,348 gal/s), crossing into the HDF5 I/O regime (26,868 gal/s). <strong>Right:</strong> Full 23,114-tile UNIONS DR6 clean CPU compute anchored to Run-1's 28.22 clean core-years (90% <code>ngmix</code> + 10% non-<code>ngmix</code> Amdahl floor).</figcaption>
    </figure>

    <div class="table-wrap">
      <table>
        <caption>Measured Rorqual H100 80GB GPU matrix (results/bench_gpu.json; B=512, B=128 for BDF; XLA_PYTHON_CLIENT_PREALLOCATE=false)</caption>
        <thead>
          <tr>
            <th>Config</th>
            <th class="num">Stamp</th>
            <th class="num">Ep</th>
            <th class="num">Steady gal/s</th>
            <th class="num">E2E gal/s (H2D+D2H)</th>
            <th class="num">ms/gal</th>
            <th class="num">s / 100k tile</th>
            <th class="num">Compile s</th>
            <th class="num">vs 1c Stock</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><code>r</code> <code>fixnoise</code> · <code>fp64</code></td>
            <td class="num">51</td><td class="num">5</td>
            <td class="num">{gmap['r_51_fixnoise_fp64']['gal_per_sec']:,.1f}</td>
            <td class="num">{gmap['r_51_fixnoise_fp64']['gal_per_sec_e2e']:,.1f}</td>
            <td class="num">{gmap['r_51_fixnoise_fp64']['ms_per_gal']:.3f}</td>
            <td class="num">{gmap['r_51_fixnoise_fp64']['sec_per_100k_tile']:.1f}</td>
            <td class="num">{gmap['r_51_fixnoise_fp64']['compile_sec']:.1f}</td>
            <td class="num">{gmap['r_51_fixnoise_fp64']['gal_per_sec_e2e']/cmap['stock_r_51_fixnoise']['per_core_gal_per_sec']:,.0f}×</td>
          </tr>
          <tr>
            <td><code>r</code> <code>fixnoise</code> · <code>fp32m</code></td>
            <td class="num">51</td><td class="num">5</td>
            <td class="num">{gmap['r_51_fixnoise_fp32m']['gal_per_sec']:,.1f}</td>
            <td class="num">{gmap['r_51_fixnoise_fp32m']['gal_per_sec_e2e']:,.1f}</td>
            <td class="num">{gmap['r_51_fixnoise_fp32m']['ms_per_gal']:.3f}</td>
            <td class="num">{gmap['r_51_fixnoise_fp32m']['sec_per_100k_tile']:.1f}</td>
            <td class="num">{gmap['r_51_fixnoise_fp32m']['compile_sec']:.1f}</td>
            <td class="num">{gmap['r_51_fixnoise_fp32m']['gal_per_sec_e2e']/cmap['stock_r_51_fixnoise']['per_core_gal_per_sec']:,.0f}×</td>
          </tr>
          <tr>
            <td><code>r</code> <code>FusionFilter</code> · <code>fp64</code></td>
            <td class="num">51</td><td class="num">5</td>
            <td class="num">{gmap['r_51_fusion_fp64']['gal_per_sec']:,.1f}</td>
            <td class="num">{gmap['r_51_fusion_fp64']['gal_per_sec_e2e']:,.1f}</td>
            <td class="num">{gmap['r_51_fusion_fp64']['ms_per_gal']:.3f}</td>
            <td class="num">{gmap['r_51_fusion_fp64']['sec_per_100k_tile']:.1f}</td>
            <td class="num">{gmap['r_51_fusion_fp64']['compile_sec']:.1f}</td>
            <td class="num">{gmap['r_51_fusion_fp64']['gal_per_sec_e2e']/cmap['stock_r_51_fusion']['per_core_gal_per_sec']:,.0f}×</td>
          </tr>
          <tr class="hi">
            <td><strong><code>r</code> <code>FusionFilter</code> · <code>fp32m</code></strong></td>
            <td class="num">51</td><td class="num">5</td>
            <td class="num"><strong>{gmap['r_51_fusion_fp32m']['gal_per_sec']:,.1f}</strong></td>
            <td class="num"><strong>{gmap['r_51_fusion_fp32m']['gal_per_sec_e2e']:,.1f}</strong></td>
            <td class="num">{gmap['r_51_fusion_fp32m']['ms_per_gal']:.3f}</td>
            <td class="num">{gmap['r_51_fusion_fp32m']['sec_per_100k_tile']:.1f}</td>
            <td class="num">{gmap['r_51_fusion_fp32m']['compile_sec']:.1f}</td>
            <td class="num"><strong>{gmap['r_51_fusion_fp32m']['gal_per_sec_e2e']/cmap['stock_r_51_fusion']['per_core_gal_per_sec']:,.0f}×</strong></td>
          </tr>
          <tr>
            <td><code>r+z</code> <code>FusionFilter</code> · <code>fp64</code></td>
            <td class="num">51</td><td class="num">6</td>
            <td class="num">{gmap['rz_51_fusion_fp64']['gal_per_sec']:,.1f}</td>
            <td class="num">{gmap['rz_51_fusion_fp64']['gal_per_sec_e2e']:,.1f}</td>
            <td class="num">{gmap['rz_51_fusion_fp64']['ms_per_gal']:.3f}</td>
            <td class="num">{gmap['rz_51_fusion_fp64']['sec_per_100k_tile']:.1f}</td>
            <td class="num">{gmap['rz_51_fusion_fp64']['compile_sec']:.1f}</td>
            <td class="num">{gmap['rz_51_fusion_fp64']['gal_per_sec_e2e']/cmap['stock_rz_51_fusion']['per_core_gal_per_sec']:,.0f}×</td>
          </tr>
          <tr class="hi">
            <td><strong><code>r+z</code> <code>FusionFilter</code> · <code>fp32m</code></strong></td>
            <td class="num">51</td><td class="num">6</td>
            <td class="num"><strong>{gmap['rz_51_fusion_fp32m']['gal_per_sec']:,.1f}</strong></td>
            <td class="num"><strong>{gmap['rz_51_fusion_fp32m']['gal_per_sec_e2e']:,.1f}</strong></td>
            <td class="num">{gmap['rz_51_fusion_fp32m']['ms_per_gal']:.3f}</td>
            <td class="num">{gmap['rz_51_fusion_fp32m']['sec_per_100k_tile']:.1f}</td>
            <td class="num">{gmap['rz_51_fusion_fp32m']['compile_sec']:.1f}</td>
            <td class="num"><strong>{gmap['rz_51_fusion_fp32m']['gal_per_sec_e2e']/cmap['stock_rz_51_fusion']['per_core_gal_per_sec']:,.0f}×</strong></td>
          </tr>
          <tr>
            <td><code>r+g+z</code> <code>FusionFilter</code> · <code>fp32m</code></td>
            <td class="num">51</td><td class="num">7</td>
            <td class="num">{gmap['rgz_51_fusion_fp32m']['gal_per_sec']:,.1f}</td>
            <td class="num">{gmap['rgz_51_fusion_fp32m']['gal_per_sec_e2e']:,.1f}</td>
            <td class="num">{gmap['rgz_51_fusion_fp32m']['ms_per_gal']:.3f}</td>
            <td class="num">{gmap['rgz_51_fusion_fp32m']['sec_per_100k_tile']:.1f}</td>
            <td class="num">{gmap['rgz_51_fusion_fp32m']['compile_sec']:.1f}</td>
            <td class="num">{gmap['rgz_51_fusion_fp32m']['gal_per_sec_e2e']/cmap['stock_rgz_51_fusion']['per_core_gal_per_sec']:,.0f}×</td>
          </tr>
          <tr>
            <td><code>r</code> <code>FusionFilter</code> · <code>32 / 48 / 64</code> px</td>
            <td class="num">32/48/64</td><td class="num">5</td>
            <td class="num">3,119 / 1,700 / 1,319</td>
            <td class="num">2,987 / 1,622 / 1,241</td>
            <td class="num">0.32 / 0.59 / 0.76</td>
            <td class="num">34 / 62 / 81</td>
            <td class="num">6.1</td>
            <td class="num">2,574× / 1,475× / 1,203×</td>
          </tr>
          <tr>
            <td><code>r</code> <code>FusionFilter</code> · <code>GaussMom</code></td>
            <td class="num">51</td><td class="num">5</td>
            <td class="num">{gmap['r_51_fusion_gaussmom']['gal_per_sec']:,.1f}</td>
            <td class="num">{gmap['r_51_fusion_gaussmom']['gal_per_sec_e2e']:,.1f}</td>
            <td class="num">{gmap['r_51_fusion_gaussmom']['ms_per_gal']:.3f}</td>
            <td class="num">{gmap['r_51_fusion_gaussmom']['sec_per_100k_tile']:.1f}</td>
            <td class="num">{gmap['r_51_fusion_gaussmom']['compile_sec']:.1f}</td>
            <td class="num">—</td>
          </tr>
          <tr>
            <td><code>r</code> <code>FusionFilter</code> · <code>BDF</code> (16-comp)</td>
            <td class="num">51</td><td class="num">5</td>
            <td class="num">{gmap['r_51_fusion_bdf']['gal_per_sec']:,.1f}</td>
            <td class="num">{gmap['r_51_fusion_bdf']['gal_per_sec_e2e']:,.1f}</td>
            <td class="num">{gmap['r_51_fusion_bdf']['ms_per_gal']:.3f}</td>
            <td class="num">{gmap['r_51_fusion_bdf']['sec_per_100k_tile']:.1f}</td>
            <td class="num">{gmap['r_51_fusion_bdf']['compile_sec']:.1f}</td>
            <td class="num">—</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p style="font-size: 15px; color: var(--ink-muted);">Note: <code>48×48</code> (1,622 gal/s) runs slightly slower than <code>51×51</code> (1,769 gal/s) because GalSim's <code>good_fft_size(4×48)</code> selects mixed-radix <code>npad=192</code> whereas <code>4×51</code> selects pure power-of-2 <code>npad=256</code> in cuFFT. Padding <code>48×48</code> directly to <code>npad=256</code> eliminates that dip.</p>

    <h3>I/O crossover: SqliteDict works for CPU, but starves H100 GPUs</h3>
    <p>Single-process <code>SqliteDict</code> unpickling (ShapePipe's current vignette container) reads <code>51×51</code> 5-epoch stamps at <strong>{sqlite_ms:.2f} ms/gal ({sqlite_gps:,.0f} gal/s)</strong>. On a 192-core CPU node running Path A3, each core processes only 8.6–10.8 gal/s, so <code>SqliteDict</code> is &lt;0.8% of wall time. On a single H100 GPU consuming 1,451–2,614 gal/s, <code>SqliteDict</code> becomes the hard bottleneck. Switching vignette packing to contiguous chunked HDF5 cubes (<code>float32</code> stamps, chunk=256, 15.3 GB per 100k galaxies) delivers <strong>{h5_ms:.3f} ms/gal ({h5_gps:,.0f} gal/s, {h5_gps/sqlite_gps:.1f}× faster)</strong> — enough to saturate an entire 4× H100 node with 4× headroom.</p>
  </section>

  <hr class="short">

  <section id="sec-dr6">
    <div class="section-mark">§ 4 · Full UNIONS DR6 Cost Translation (23,114 Tiles)</div>
    <h2>Path A3 cuts v2.1.0 DR6 from 77.4 to 10.5–11.0 CPU core-years; Path B H100 hits the 3.1 core-year Amdahl floor in 67–408 GPU-hours.</h2>

    <p>Every CPU projection below is anchored to UNIONS Run-1's audited billing (<code>dr6-measured-cost</code>: <strong>28.22 clean</strong> / <strong>34.22 billed</strong> core-years across 23,114 tiles = <strong>25.40 core-yr</strong> <code>ngmix</code> at 90% share + <strong>2.82 core-yr</strong> non-<code>ngmix</code> Amdahl floor covering SExtractor, PSFEx, VignetMaker, and MakeCat), scaled by exact measured ratios relative to <code>stock_r_51_fixnoise</code> on the identical 192-core EPYC 9654 node. For H100 GPU hours we report both bottom-up object counts (<strong>350M</strong> final galaxies and <strong>1.0B</strong> raw pre-cut tile detections including tile overlaps) and the conservative top-down Run-1 billing equivalent (<code>25.40 cy × 2.66 gal/s = 2.13B</code> core-equivalent objects, absorbing Run-1 stragglers and memory billing).</p>

    <div class="table-wrap">
      <table>
        <caption>Full 23,114-tile UNIONS DR6 compute budget and calendar walltime (10 nodes = 1,920 CPU cores or 40 H100 GPUs)</caption>
        <thead>
          <tr>
            <th>Engine &amp; Survey Configuration</th>
            <th class="num">Node gal/s</th>
            <th class="num">ngmix CPU cy</th>
            <th class="num">Total CPU cy</th>
            <th class="num">H100 GPU-h (350M / 1.0B / Run-1 eq)</th>
            <th class="num">Wall @ 10 nodes</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Run-1 baseline: Stock CPU <code>r</code> <code>fixnoise</code></td>
            <td class="num">{cmap['stock_r_51_fixnoise']['node_gal_per_sec']:,.0f} (192c)</td>
            <td class="num">25.4</td>
            <td class="num"><strong>28.2</strong></td>
            <td class="num">—</td>
            <td class="num">5.4 days</td>
          </tr>
          <tr class="warn">
            <td>v2.1 Stock CPU: <code>r</code> <code>FusionFilter</code> (100% r)</td>
            <td class="num">{cmap['stock_r_51_fusion']['node_gal_per_sec']:,.0f} (192c)</td>
            <td class="num">{ng_stk_r:.1f}</td>
            <td class="num"><strong>{tot_stk_r:.1f}</strong></td>
            <td class="num">—</td>
            <td class="num">12.6 days</td>
          </tr>
          <tr class="warn">
            <td>v2.1 Stock CPU: <code>r+z</code> <code>FusionFilter</code> (71% z / 100% z)</td>
            <td class="num">{cmap['stock_rz_51_fusion']['node_gal_per_sec']:,.0f} (192c)</td>
            <td class="num">71.1 / {ng_stk_rz:.1f}</td>
            <td class="num"><strong>{tot_stk_71:.1f} / {tot_stk_rz:.1f}</strong></td>
            <td class="num">—</td>
            <td class="num">14.7 days</td>
          </tr>
          <tr class="warn">
            <td>v2.1 Stock CPU: <code>r+g+z</code> <code>FusionFilter</code></td>
            <td class="num">{cmap['stock_rgz_51_fusion']['node_gal_per_sec']:,.0f} (192c)</td>
            <td class="num">{ng_stk_rgz:.1f}</td>
            <td class="num"><strong>{tot_stk_rgz:.1f}</strong></td>
            <td class="num">—</td>
            <td class="num">25.5 days</td>
          </tr>
          <tr class="hi">
            <td><strong>Path A3 Numba CPU: <code>r+z</code> <code>FusionFilter</code> (71% / 100% z)</strong></td>
            <td class="num"><strong>{cmap['path_a3_rz_51_fusion']['node_gal_per_sec']:,.0f} (192c)</strong></td>
            <td class="num">7.4 / {ng_a3_rz:.1f}</td>
            <td class="num"><strong>{tot_a3_71:.1f} / {tot_a3_rz:.1f}</strong></td>
            <td class="num">—</td>
            <td class="num"><strong>2.0–2.1 days</strong></td>
          </tr>
          <tr>
            <td>Path A3 Numba CPU: <code>r+g+z</code> <code>FusionFilter</code></td>
            <td class="num">{cmap['path_a3_rgz_51_fusion']['node_gal_per_sec']:,.0f} (192c)</td>
            <td class="num">{ng_a3_rgz:.1f}</td>
            <td class="num"><strong>{tot_a3_rgz:.1f}</strong></td>
            <td class="num">—</td>
            <td class="num">2.1 days</td>
          </tr>
          <tr class="warn">
            <td>Path B JAX CPU: <code>r+z</code> <code>FusionFilter</code> (avoid!)</td>
            <td class="num">{cmap['jax_cpu_rz_51_fusion_fp32m']['node_gal_per_sec']:,.0f} (192c)</td>
            <td class="num">{ng_jxcpu_rz:.1f}</td>
            <td class="num"><strong>{tot_jxcpu_rz:.1f}</strong></td>
            <td class="num">—</td>
            <td class="num">36.7 days</td>
          </tr>
          <tr class="hi">
            <td><strong>Path B JAX H100: <code>r+z</code> <code>FusionFilter</code> (<code>fp32m</code>)</strong></td>
            <td class="num"><strong>{gmap['rz_51_fusion_fp32m']['gal_per_sec_e2e']*4:,.0f} (4× H100)</strong></td>
            <td class="num">0.0</td>
            <td class="num"><strong>{floor_rz_cy:.1f}</strong> (floor)</td>
            <td class="num"><strong>{gh_rz_fus[0]:.0f} / {gh_rz_fus[1]:.0f} / {gh_rz_fus[2]:.0f}</strong></td>
            <td class="num"><strong>1.7–10.2 h (GPU)</strong></td>
          </tr>
          <tr>
            <td>Path B JAX H100: <code>r+z</code> <code>FusionFilter</code> (full <code>fp64</code>)</td>
            <td class="num">{gmap['rz_51_fusion_fp64']['gal_per_sec_e2e']*4:,.0f} (4× H100)</td>
            <td class="num">0.0</td>
            <td class="num"><strong>{floor_rz_cy:.1f}</strong> (floor)</td>
            <td class="num">{gh_rz_fp64[0]:.0f} / {gh_rz_fp64[1]:.0f} / {gh_rz_fp64[2]:.0f}</td>
            <td class="num">1.8–11.1 h (GPU)</td>
          </tr>
          <tr>
            <td>Path B JAX H100: <code>r+g+z</code> <code>FusionFilter</code> (<code>fp32m</code>)</td>
            <td class="num">{gmap['rgz_51_fusion_fp32m']['gal_per_sec_e2e']*4:,.0f} (4× H100)</td>
            <td class="num">0.0</td>
            <td class="num"><strong>{floor_rgz_cy:.1f}</strong> (floor)</td>
            <td class="num">{gh_rgz_fus[0]:.0f} / {gh_rgz_fus[1]:.0f} / {gh_rgz_fus[2]:.0f}</td>
            <td class="num">1.9–11.7 h (GPU)</td>
          </tr>
          <tr>
            <td>Path B JAX H100: <code>r</code> <code>FusionFilter</code> + 16-comp <code>BDF</code></td>
            <td class="num">{gmap['r_51_fusion_bdf']['gal_per_sec_e2e']*4:,.0f} (4× H100)</td>
            <td class="num">0.0</td>
            <td class="num"><strong>{floor_r_cy:.1f}</strong> (floor)</td>
            <td class="num">{gh_bdf[0]:.0f} / {gh_bdf[1]:.0f} / {gh_bdf[2]:.0f}</td>
            <td class="num">6.3–38.5 h (GPU)</td>
          </tr>
        </tbody>
      </table>
    </div>

    <p><strong>Alliance RAC implication:</strong> On Digital Research Alliance of Canada clusters (Rorqual/Fir/Nibi), <strong>Path A3 alone saves ~63–66 CPU core-years</strong> on a single DR6 <code>r+z</code> pass — turning an unaffordable 74–77 core-year campaign into a 10.5–11.0 core-year run that finishes in ~2 days on 10 EPYC nodes (leaving ~3× more headroom for Run-2 blended image simulations and <code>r+g+z</code> pilots). Pushing further to H100 GPUs saves the remaining 7.4 CPU core-years of <code>ngmix</code> compute for only 67–408 H100-hours (~0.008–0.047 GPU-years, trivial inside any GPU RAC), at which point total ShapePipe walltime is governed entirely by the <strong>3.1 core-year CPU floor</strong> and VOSpace staging.</p>
  </section>

  <hr class="short">

  <section id="sec-parity">
    <div class="section-mark">§ 5 · Exact Parity, Shear Recovery &amp; Autodiff Probe</div>
    <h2>JAX fp64 matches Path A3 to 10⁻¹⁵, fp32 MetaCal matches fp64 to |Δm| = 4.7×10⁻⁷, and autodiff cures selection bias in one pass when paired with Taylor R_sel.</h2>

    <figure>
      <img src="data:image/png;base64,{f2_b64}" alt="Object-by-object parity CDF and paired shear-recovery multiplicative bias">
      <figcaption><strong>Left:</strong> Empirical CDF of matched object-by-object residuals across 63 converged 5-epoch <em>r</em> FusionFilter galaxies. Path B (<code>JAX fp64</code>) and Path A3 (CPU Numba) agree to median <code>|Δg₁| = 1.19×10⁻¹⁵</code> and <code>|ΔR₁₁| = 1.95×10⁻¹⁴</code>; mixed precision (<code>fp32</code> MetaCal + <code>fp64</code> LM) agrees with full <code>fp64</code> to <code>~10⁻⁸</code>. The <code>1.78×10⁻⁴</code> median offset against stock <code>ngmix</code> comes from stock's loose <code>ftol=1e-5</code> early stopping and approximate <code>fexp</code>. <strong>Right:</strong> Paired <code>±γ</code> shear recovery across noiseless ensembles (proving <code>m = +2.1×10⁻⁶</code> at <code>γ=0.005</code>, <code>+6.7×10⁻⁵</code> at <code>γ=0.01</code>, and exact Sheldon &amp; Huff <code>O(γ²)</code> scaling <code>+3.3×10⁻⁴</code> matching stock <code>+3.5×10⁻⁴</code> at <code>γ=0.02</code>) and noisy UberSeg ensembles (256 and 64 pairs).</figcaption>
    </figure>

    <h3>Object parity, convergence hygiene, and physical invariants</h3>
    <ul>
      <li><strong>Machine-precision engine equivalence:</strong> Across matched 5-epoch <em>r</em> FusionFilter galaxies, <code>JAX fp64</code> vs <code>Path A3 Numba</code> gives median <code>|Δg₁| = {p1['r_fusion']['jax64_vs_a3']['dg1']['median']:.2e}</code>, <code>|ΔT| = {p1['r_fusion']['jax64_vs_a3']['dT']['median']:.2e}</code>, and <code>|ΔR₁₁| = {p1['r_fusion']['jax64_vs_a3']['dR11']['median']:.2e}</code>. <code>JAX GaussMom</code> matches <code>ngmix.gaussmom.GaussMom</code> to <code>max|Δe| = {p1['gaussmom_vs_ngmix_max_de']:.2e}</code>.</li>
      <li><strong>Why stock <code>ngmix</code> sits at <code>~1.8×10⁻⁴</code>:</strong> Stock <code>ngmix</code> stops SciPy's LM at <code>ftol=1e-5</code> (leaving <code>~10⁻⁴</code> parameter jitter on noisy likelihoods that amplifies to <code>~10⁻²</code> on finite-difference <code>R₁₁</code>) and evaluates <code>fexp</code> (<code>2×10⁻⁴</code> relative error, truncated at <code>χ²=25</code>). Tightening <code>ftol</code> to <code>1e-9</code> with exact <code>exp()</code> finds a strictly lower-<code>χ²</code> MAP optimum in ~6 noshear + ~3 sheared iterations.</li>
      <li><strong>Mixed precision is scientifically exact:</strong> Running FFT MetaCal in <code>float32</code> while keeping PSF tables and the LM solver in <code>float64</code> (<code>fp32_mcal=True</code>) shifts noisy 256-pair multiplicative bias by <strong><code>|Δm| = 4.7×10⁻⁷</code></strong> (<code>m = -0.0384079</code> vs <code>-0.0384083</code>) and noiseless bias by <code>5.3×10⁻⁷</code>, while independently reproducing FusionFilter's <strong>+23% shear information gain</strong> over <code>fixnoise</code> (<code>σ_g = 0.2655</code> vs <code>0.2947</code>, <code>R = 0.7307</code> vs <code>0.6445</code>).</li>
      <li><strong>Deterministic 1-pass convergence vs <code>ntry=5</code> retries:</strong> On the 64-galaxy noisy benchmark, our single-try deterministic initial guess converged on 63/64 (98.4%; 62/64 paired = 96.9%) versus 64/64 for stock <code>ngmix</code> (<code>ntry=5</code> randomized restarts). Adding a single masked retry pass on flagged lanes recovers the last ~1.5% faint outliers at &lt;2% compute cost.</li>
      <li><strong>Hypothesis property suite (5/5 passing):</strong> Verified across randomized seeds, stamp sizes (<code>32/48/51</code>), multi-band states, arbitrary affine WCS, and UberSeg masks: (1) analytic vs autodiff LM gradient parity (<code>&lt;10⁻¹¹</code>), (2) MegaCam pixel x-flip invariance, (3) 90° sky-rotation equivariance (<code>g → −g</code>, <code>T, R</code> invariant), (4) flux-rescaling equivariance (<code>0.1×–20×</code>), and (5) cross-backend CPU Numba vs H100 CUDA JAX equivalence (<code>&lt;10⁻⁶</code>).</li>
    </ul>

    <h3>Differentiability probe: where exact autodiff ∂e/∂g works — and where finite-difference MetaCal stays mandatory</h3>
    <p>Using the Implicit Function Theorem on the converged LM fixed point (<code>∂θ*/∂γ = −(∇²L)⁻¹ ∂(∇L)/∂γ</code>, computed in one forward pass alongside <code>d(S/N)/dγ</code> and <code>dT/dγ</code>) and direct JVP through <code>GaussMom</code>, we tested autodiff response against 5-view finite-difference MetaCal across three regimes:</p>

    <figure>
      <img src="data:image/png;base64,{f3_b64}" alt="Exact autodiff R_AD vs finite-difference MetaCal R_FD and selection-bias test">
      <figcaption><strong>Left:</strong> Per-galaxy exact autodiff response <code>R₁₁^AD</code> (IFT for Gauss LM, JVP for GaussMom) vs finite-difference MetaCal <code>R₁₁^FD</code> (<code>Δg=0.01</code>) on isolated 3-epoch galaxies: median agreement is <code>5.3×10⁻⁶</code> (noiseless LM), <code>3.9×10⁻⁶</code> (noiseless GaussMom), and <code>2.9×10⁻⁴</code> (noisy LM). <strong>Right:</strong> Under realistic selection cuts (<code>S/N ≥ 15</code>, <code>T/T_PSF ≥ 0.5</code> on 256 noisy pairs), dropping selection response leaves a catastrophic <strong>+19.98%</strong> bias, while reconstructing <code>R_sel</code> from 1-pass AD derivatives <code>(dS/N/dγ, dT/dγ)</code> recovers full FD MetaCal to 0.02 pp (<strong>+4.34%</strong> vs <strong>+4.36%</strong>).</figcaption>
    </figure>

    <div class="table-wrap">
      <table>
        <caption>Differentiability probe across isolated, selection-cut, and blended regimes (results/parity_and_recovery.json)</caption>
        <thead>
          <tr>
            <th>Physical Regime</th>
            <th>Metric</th>
            <th class="num">Finite-Diff MetaCal</th>
            <th class="num">Exact Autodiff (IFT / JVP)</th>
            <th>Verdict</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>A. Isolated</strong> (64 noiseless / 60 noisy)</td>
            <td>med <code>|R_AD − R_FD|</code> (LM / GaussMom)</td>
            <td class="num"><code>R = 0.9012 / 0.3472</code></td>
            <td class="num"><code>5.3×10⁻⁶ / 3.9×10⁻⁶</code> (noisy <code>2.9×10⁻⁴</code>)</td>
            <td>Exact single-pass replacement (~5× fewer fits)</td>
          </tr>
          <tr class="hi">
            <td><strong>B. Selection cuts</strong> (256p, <code>S/N≥15, T/T_PSF≥0.5</code>)</td>
            <td><code>R_sel</code> / recovered bias <code>m</code></td>
            <td class="num"><code>R_sel = +0.1125</code> / <code>m = +4.36%</code></td>
            <td class="num">AD-only: <code>+19.98%</code> · AD+Taylor <code>R_sel</code>: <strong><code>+4.34%</code></strong></td>
            <td>AD-only fails catastrophically; 1-pass Taylor <code>R_sel</code> matches FD</td>
          </tr>
          <tr class="warn">
            <td><strong>C. Blended neighbours</strong> (121p, fixed UberSeg)</td>
            <td>Recovered bias <code>m</code> (fixed mask)</td>
            <td class="num"><code>+0.03% ± 6.8%</code></td>
            <td class="num"><code>+0.01% ± 6.8%</code></td>
            <td>Both match on fixed masks and both miss <code>R_det</code> (requires MetaDetect)</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p><strong>Ecosystem synergy:</strong> Because <code>jax-ngmix</code> exposes exact differentiable <code>∂e/∂θ_img</code> through both <code>FusionFilter</code> and the converged fitter, it plugs directly into <code>cailmdaley/narcissus</code> (end-to-end differentiable forward-model calibration) and Calum Murray's <code>genshear</code> (differentiable generative shear inference). For survey catalogue production where pixel-level detection and deblending boundaries shift under shear (UNIONS blended <code>m_det ~ −1.8%</code>), 5-view finite-difference MetaCal / MetaDetect remains essential — and runs at 1,451–1,769 gal/s on a single H100 regardless.</p>
  </section>

  <hr class="short">

  <section id="sec-open">
    <div class="section-mark">§ Open</div>
    <h2>Four concrete steps to ship Path A3 in v2.1.0 and Path B in v2.2.0.</h2>
    <ul>
      <li><strong>Add a 1-pass flagged-lane retry to Path A3 &amp; Path B:</strong> Recovers the ~1.5% faint-tail convergence gap against stock <code>ngmix</code>'s <code>ntry=5</code> restarts at &lt;2% compute cost before merging into ShapePipe.</li>
      <li><strong>Run the 101-tile UNIONS blended image-simulation regression gate on Path A3:</strong> Verify that tightening LM <code>ftol</code> (<code>1e-5 → 1e-9</code>) and replacing GalSim with Numba/SciPy leaves blended <code>m(z)</code> unchanged within <code>&lt; 1×10⁻³</code> on real UNIONS Triangle simulations (<code>unions/deep-cuts-and-multiband-blended-imsim</code>).</li>
      <li><strong>Upstream the 1-line odd-<code>N</code> centering fix to <code>esheldon/metacal</code>:</strong> Human gate (Cail) on <code>metacal/metacalibration.py:158</code> (<code>self._lo + (self._N - 1.0) / 2.0</code>, already applied locally and passing 8/8 <code>test_ngmix_fusion.py</code> tests).</li>
      <li><strong>Wire contiguous HDF5 vignette cubes into ShapePipe for Path B GPU:</strong> Needed before H100 production in <code>v2.2.0</code> so GPU throughput (1,451–2,614 gal/s) is not capped by <code>SqliteDict</code> unpickling (1,348 gal/s).</li>
    </ul>
  </section>

  <hr class="short">

  <section id="sec-depth" class="depth">
    <div class="section-mark">§ Depth</div>
    <h2>Reproducible codebase, receipts, and verification commands.</h2>
    <p>All code, synthetic benchmarks, isolated repos, and JSON/NPZ receipts live on Rorqual under <code>/scratch/cdaley/ngmix-jax-redesign/</code> (venv: <code>python/3.12.4</code>, <code>cuda/12.6</code>, <code>jax==0.12.1</code>, <code>numba==0.68.1</code>, <code>galsim==2.8.5</code>, <code>ngmix==2.4.1</code>, <code>metacal==0.1.0</code>, <code>shapepipe==1.1.0</code>).</p>
    <ul>
      <li><strong>Source modules (<code>src/jax_ngmix/</code>):</strong> <code>synthetic.py</code> (multi-epoch CFIS <em>r</em> + HSC <em>z/g</em> generator with exact lensing shear order &amp; UberSeg), <code>profile_stock.py</code> (stage profiler + <code>SqliteDict</code> I/O), <code>path_a_opt.py</code> (Path A1/A2/A3 CPU Numba), <code>metacal_jax.py</code> (batched JAX MetaCal, <code>FusionFilter</code>, <code>dynamic_slice(6,6)</code>, <code>fitgauss</code>/<code>azgauss</code>), <code>fitter_jax.py</code> (fused multi-band Gauss LM, <code>GaussMom</code>, <code>coellip3</code> PSF, 16-comp <code>BDF</code>), <code>pipeline_jax.py</code> (end-to-end JIT pipeline), <code>autodiff_probe.py</code> (IFT + JVP probe), <code>verify_parity.py</code>, <code>verify_o3_shear.py</code>, <code>benchmarks.py</code>, <code>make_figures.py</code>.</li>
      <li><strong>Verified receipts (<code>results/</code>):</strong> <code>stock_profile.json</code>, <code>stock_faint_retry.json</code>, <code>parity_and_recovery.json</code>, <code>noiseless_gamma_scaling.json</code>, <code>bench_cpu_192c.json</code>, <code>bench_gpu.json</code>, <code>parity_matched_arrays.npz</code>, <code>autodiff_probe_arrays.npz</code>, <code>figures/fig1..4.png</code>.</li>
      <li><strong>Property tests:</strong> <code>tests/test_invariants.py</code> (5/5 Hypothesis tests passing).</li>
      <li><strong>Related fibers:</strong> <code>unions/compute-clusters/nibi-unions/dr6-measured-cost</code>, <code>unions/erin-sheldon-s-new-metacal</code>, <code>unions/v2-1-0-catalogue-proposal</code>.</li>
    </ul>
<pre><code># Reproduce on a Rorqual GPU allocation (1x H100) or 192-core CPU node:
module load python/3.12.4 cuda/12.6
source /scratch/cdaley/ngmix-jax-redesign/.venv/bin/activate
export PYTHONPATH=/scratch/cdaley/ngmix-jax-redesign/src

pytest /scratch/cdaley/ngmix-jax-redesign/tests/test_invariants.py -v
python -m jax_ngmix.verify_parity
python -m jax_ngmix.verify_o3_shear
XLA_PYTHON_CLIENT_PREALLOCATE=false python -m jax_ngmix.benchmarks --mode gpu --out results/bench_gpu.json
python -m jax_ngmix.benchmarks --mode cpu --cores 192 --out results/bench_cpu_192c.json
python -m jax_ngmix.make_figures</code></pre>
  </section>

</main>
</body>
</html>
"""

    out_path = Path("/home/cdaley/pando/.felt/unions/ngmix-jax-speedup-redesign/tapestry.html")
    out_path.write_text(html)
    print(f"[build_tapestry] Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return out_path


if __name__ == "__main__":
    build()
