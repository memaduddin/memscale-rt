#!/usr/bin/env python3
"""Draw the paper's result figures (Figs. 2 to 5) from the summary files in results/.

    python paper_figures.py [--results results] [--out figs]

Writes fig_storage.pdf, fig_detect_delays.pdf, fig_capacity.pdf and fig_time_breakdown.pdf.
Needs only numpy, pandas and matplotlib; no E3SM data.

Inputs (all produced by the job scripts in slurm/ and collected by slurm/collect_results.sh):
  results/storage/storage.json      Fig. 2   (03_node_storage.sh)
  results/detect/detect_table*.csv  Fig. 3   (07, 08, 09 and 34_detect_*.sh)
  results/msrt/<run>/metrics.json   Fig. 4   (33_gpu_ranks.sh, 35_repeat_gpu.sh, 26_msrt_cpu_scaling.sh,
                                              36_repeat_cpu.sh, 30_spark_cpu.sh, 37_repeat_spark.sh)
  results/msrt/report/runs.csv      Fig. 5   (the GPU runs of 33 and 35)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from matplotlib.transforms import blended_transform_factory

# ---------------------------------------------------------------- style
CYAN, BLUE, RED, MAGENTA, ROSY, REF = "#00BFBF", "#0000FF", "#FF0000", "#BF00BF", "#BC8F8F", "#8a8a8a"
STYLE = {
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": True, "axes.spines.right": True, "axes.grid": False,
    "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.labelweight": "normal",
    "legend.frameon": True, "legend.fancybox": True, "legend.edgecolor": "#cccccc",
    "lines.linewidth": 1.5, "patch.linewidth": 0.6,
    "figure.dpi": 200, "savefig.dpi": 400, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,
}


def ink(c):
    """Text colour: the series colour, darkened until it reaches 3:1 contrast on white."""
    rgb = np.array(to_rgb(c))

    def lum(v):
        v = np.where(v <= 0.03928, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]
    while 1.05 / (lum(rgb) + 0.05) < 3.0:
        rgb = rgb * 0.9
    return tuple(rgb)


def log2_nodes(ax, nodes):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(nodes)); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))


# ---------------------------------------------------------------- Fig. 2: storage tiers
def fig_storage(results):
    st = json.load(open(os.path.join(results, "storage", "storage.json")))
    rows = {(r["tier"], r["pattern"], r["threads"]): r for r in st["tests"]}
    read_tiers, kc_tiers = ["dram", "scratch", "netcdf_cfs"], ["dram", "scratch", "netcdf"]
    labels = ["Memory", "All-flash\nscratch", "Output\narchive"]
    reads = [[rows[(t, "rand", 1)][k] / 1000 for t in read_tiers] for k in ("p50_us", "p99_us")]
    upd = [[st["kcusum"][t]["step_latency"][k] / 1000 for t in kc_tiers] for k in ("p50_us", "p99_us")]
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 2.15), sharey=True)
    x = np.arange(3)
    bars = [("median", "#87CEFA", "////"), ("99th percentile", "#FFDAB9", "\\\\\\\\")]
    for ax, data, title in ((axes[0], reads, "(a) Read one snapshot\nat random"), (axes[1], upd, "(b) One KCUSUM\nupdate")):
        for k, (lab, face, hatch) in enumerate(bars):
            ax.bar(x + (k - 0.5) * 0.38, data[k], 0.38, color=face, edgecolor="black", linewidth=0.6, hatch=hatch, label=lab)
        ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Latency (ms)"); axes[0].set_ylim(0.05, 5000)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.86))
    return fig


# ---------------------------------------------------------------- Fig. 3: detection delays
DETS = [("global_full", "KCUSUM, global", "full snapshot"), ("global_means", "KCUSUM, global", "channel means"),
        ("regional_full", "KCUSUM, regional", "full values"), ("regional_means", "KCUSUM, regional", "channel means"),
        ("mcusum_global", "MCUSUM, global", "daily means"), ("mcusum_regional", "MCUSUM, regional", "daily means"),
        ("ocd_regional", "OCD, regional", "daily means")]


def detection_values(results):
    D = os.path.join(results, "detect")
    t = pd.concat([pd.read_csv(f"{D}/detect_table.csv").assign(shift_kind="mean"),
                   pd.read_csv(f"{D}/detect_table_dipole.csv"),
                   pd.read_csv(f"{D}/detect_table_ocd.csv").assign(shift_kind="mean")], ignore_index=True)
    # rolling one-year reference, one false alarm per five years, 1 SD
    t = t[(t["mode"] == "rolling:1") & np.isclose(t.target_per_year, 0.2) & np.isclose(t.shift_sd, 1.0)]
    g = t.groupby(["shift_kind", "detector", "regions_changed"]).agg(
        delay=("median_delay_days", "median"), share=("p_detect", "mean")).reset_index()
    return {(r.shift_kind, r.detector, r.regions_changed): (r.delay, r.share) for r in g.itertuples()}


def _fig_detect(val, xr):
    FULL, AVG, OFF = CYAN, BLUE, 0.15
    strip = (190 + xr) / 2
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True)
    ys = np.arange(len(DETS))[::-1]
    for ax, n, title in zip(axes, (1, 9, 72), ("Change in 1 region", "Change in 9 regions", "Change in all 72 regions")):
        ax.axvspan(190, xr, color="#efefef", lw=0, zorder=0)
        ax.text(strip, len(DETS) - 0.3, "not\ndetected", ha="center", va="bottom", fontsize=7, color="#555555")
        for (key, _, _), yy in zip(DETS, ys):
            col = FULL if "full" in key else AVG
            pts = {}
            for kind in ("mean", "dipole"):
                d, s = val.get((kind, key, n), (np.nan, np.nan))
                if kind == "dipole" and key.startswith(("mcusum", "ocd")):
                    d, s = np.nan, 0.0          # not run: their input is unchanged by a balanced shift
                pts[kind] = (d if np.isfinite(d) else strip, np.isfinite(d), s)
            ym, yb = yy + OFF, yy - OFF
            if pts["mean"][1] and pts["dipole"][1]:
                ax.plot([pts["mean"][0], pts["dipole"][0]], [ym, yb], color=col, lw=1.2, alpha=0.6, zorder=1)
            ax.plot(pts["mean"][0], ym, marker="o", ms=5, color=col, mec="black", mew=0.6, zorder=3)
            ax.plot(pts["dipole"][0], yb, marker="D", ms=4.5, mfc="white", mec=col, mew=1.2, zorder=4)
            for kind, yl in (("mean", ym + 0.33), ("dipole", yb - 0.33)):
                x, ok, s = pts[kind]
                if ok and s < 0.95:
                    ax.text(x, yl, f"{100 * s:.0f}%", ha="center", va="center", fontsize=7, color=ink(col))
        ax.set_xlim(-10, xr); ax.set_xticks([0, 50, 100, 150]); ax.set_ylim(-0.75, len(DETS) + 1.25)
        ax.set_title(title, fontsize=8, loc="left")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ys); axes[0].set_yticklabels([f"{nm} ({inp})" for _, nm, inp in DETS])
    axes[1].set_xlabel("Median detection delay (days)")
    h = [Line2D([], [], ls="none", marker="o", ms=5, color="#555555", mec="black", label="mean shift"),
         Line2D([], [], ls="none", marker="D", ms=4.5, mfc="white", mec="#555555", mew=1.2,
                label="balanced shift (regional averages unchanged)"),
         Patch(color=FULL, label="sees every value"), Patch(color=AVG, label="sees only averages")]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.0), handlelength=1.2, columnspacing=1.4)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9), w_pad=0.6)
    return fig


def fig_detect(results):
    val = detection_values(results)
    xr = 236
    for _ in range(25):   # widen the grey strip until "not detected" clears the right spine
        fig = _fig_detect(val, xr); fig.canvas.draw(); r = fig.canvas.get_renderer()
        if all(max(t.get_window_extent(r).x1 for t in ax.texts if "detected" in t.get_text()) + 3
               <= ax.get_window_extent(r).x1 for ax in fig.axes):
            return fig
        plt.close(fig); xr += 4
    return fig


# ---------------------------------------------------------------- Fig. 4: capacity
def sypd_runs(results, tag):
    out = []
    for t in (tag, tag + "_r2", tag + "_r3"):
        p = os.path.join(results, "msrt", t, "metrics.json")
        if os.path.exists(p):
            out.append(json.load(open(p))["latency"]["sustainable_sypd_mean"])
    return out


def fig_capacity(results):
    nodes = [1, 2, 4, 8]
    series = [("MemScale, GPU nodes\n(4 A100s, 18 processes per node)", "cap_gpu18r_E64_N{}", CYAN, "v", "-", 1.035),
              ("MemScale, CPU nodes", "cap_cpu_E64_N{}", BLUE, "o", "--", 1 / 1.035),
              ("Spark, CPU nodes", "spark_cpu_E64_N{}", RED, "s", ":", 1.0)]
    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    for z, (lab, tag, col, mk, ls, dodge) in zip((4, 3, 3), series):
        pts = [(n, sypd_runs(results, tag.format(n))) for n in nodes]
        pts = [(n, v) for n, v in pts if v]
        x = np.array([p[0] for p in pts], float) * dodge
        y = np.array([np.median(p[1]) for p in pts])                      # median of the runs
        lo = np.array([min(p[1]) for p in pts]); hi = np.array([max(p[1]) for p in pts])   # range
        mkw = dict(marker=mk, ms=5.5, mfc=to_rgba(col, 0.3), mec="none", mew=0)   # 30% fill, no outline: short bars show through
        ax.plot(x, y, color=col, lw=1.6, ls=ls, zorder=z - 1)
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor=col, elinewidth=1.0, capsize=2.5, capthick=1.0, zorder=z + 1)
        ax.plot(x, y, ls="none", zorder=z, **mkw)
        ax.plot([], [], color=col, lw=1.6, ls=ls, label=lab, **mkw)
        if tag.startswith("cap_gpu"):
            g1 = y[0]
    xs = np.array([1, 8.0])
    ax.plot(xs, g1 * xs, ls=(0, (4, 3)), color=REF, lw=1.0, zorder=2, label="Perfect scaling from 1 GPU node")
    log2_nodes(ax, nodes); ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([30, 100, 300, 1000, 3000, 10000])); ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.set_xlim(0.85, 9.5); ax.set_ylim(22, 13000)
    ax.set_xlabel("Nodes"); ax.set_ylabel("Simulated years per day\nper simulation (64 simulations)")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=1, handlelength=1.8, bbox_to_anchor=(0.6, 1.0))   # right of the y label
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.68))
    return fig


# ---------------------------------------------------------------- Fig. 5: time per stage
STAGES = [("t_pack_s", "1. split new snapshots (CPU)", BLUE, 1.0),
          ("t_exchange_s", "2. send pieces to ranks (MPI)", CYAN, 1.0),
          ("t_standardize_s", "3. convert to anomalies", RED, 1.13),
          ("t_compute_s", "4. detector update (GPU)", MAGENTA, 1 / 1.1),
          ("t_combine_s", "5. merge results (MPI)", ROSY, 1 / 1.06)]


def stage_medians(results, nodes=(1, 2, 4, 8)):
    rc = pd.read_csv(os.path.join(results, "msrt", "report", "runs.csv"))
    med = {}
    for n in nodes:
        sub = rc[rc.tag.isin([f"cap_gpu18r_E64_N{n}", f"cap_gpu18r_E64_N{n}_r2", f"cap_gpu18r_E64_N{n}_r3"])]
        assert len(sub) == 3, f"expected three runs at {n} nodes, found {len(sub)}"
        med[n] = {c: 1e3 * float(np.median(sub[c])) for c in ["service_mean_s"] + [s[0] for s in STAGES]}
    return med


def fig_breakdown(results):
    nodes = [1, 2, 4, 8]
    med = stage_medians(results, nodes)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    x = np.array(nodes, float)
    tr = blended_transform_factory(ax.transAxes, ax.transData)     # labels just outside the right spine
    for key, lab, col, nudge in STAGES:
        y = np.array([med[n][key] for n in nodes])
        ax.plot(x, y, color=col, lw=1.5, marker="o", ms=3.5, zorder=3)
        ax.text(1.03, y[-1] * nudge, lab, color=ink(col), fontsize=7, va="center", ha="left", transform=tr, clip_on=False)
    ys = np.array([med[n]["service_mean_s"] for n in nodes])
    ax.plot(x, ys, color="black", lw=2.2, marker="o", ms=4, zorder=4)
    ax.text(1.03, ys[-1], "total time per instant", color="black", fontsize=7, va="center", ha="left",
            fontweight="bold", transform=tr, clip_on=False)
    log2_nodes(ax, nodes); ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50])); ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(0.8, 10); ax.set_ylim(0.9, 70)
    ax.set_xlabel("GPU nodes (18 ranks each), 64 simulations", loc="left")
    ax.set_ylabel("Time per output instant (ms)")
    fig.tight_layout(pad=0.3)
    return fig


FIGURES = {"fig_storage.pdf": fig_storage, "fig_detect_delays.pdf": fig_detect,
           "fig_capacity.pdf": fig_capacity, "fig_time_breakdown.pdf": fig_breakdown}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    ap.add_argument("--out", default="figs")
    ns = ap.parse_args(argv)
    os.makedirs(ns.out, exist_ok=True)
    plt.rcParams.update(STYLE)
    for name, fn in FIGURES.items():
        fig = fn(ns.results)
        fig.savefig(os.path.join(ns.out, name))
        plt.close(fig)
        print("wrote", os.path.join(ns.out, name))


if __name__ == "__main__":
    main()
