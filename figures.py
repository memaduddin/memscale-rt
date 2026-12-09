#!/usr/bin/env python3
"""Figures and an evidence table from characterize.py outputs.

Writes PDFs at 3.45 in wide (one IEEE column) with STIX fonts and TrueType
embedding, plus evidence.md: each paper statement next to the measured value.
"""
import argparse
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
                     "legend.fontsize": 6.5, "legend.frameon": False})
W = 3.45
FIELD_COLORS = {"T": "#c0392b", "U": "#2471a3", "V": "#17a589", "Q": "#7d3c98", "PS": "#555555"}


def fcol(label):
    return FIELD_COLORS.get(label.split("_")[0], "k")


def fig_acf(d, r, out):
    z = np.load(os.path.join(d, "acf.npz"))
    labels = r["frame"]["channels"]
    hrs = z["lags"] * float(z["dt_h"])
    fig, ax = plt.subplots(1, 2, figsize=(W, 1.6), sharey=True)
    for c, lab in enumerate(labels):
        if lab.endswith("_4") or lab == "PS":
            ax[0].plot(hrs, z["cell_raw"][:, c], "--", color=fcol(lab), lw=0.8)
            ax[0].plot(hrs, z["cell_anom"][:, c], "-", color=fcol(lab), label=lab)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("Lag (hours)")
    ax[0].set_ylabel("Autocorrelation")
    ax[0].axhline(1 / np.e, color="0.6", lw=0.5, ls=":")
    ax[0].set_title("(a) Cells: raw (dashed), anomaly (solid)", fontsize=7)
    ax[0].legend(ncol=2, loc="lower left")
    g = z["glob_acf"]
    lag_h = np.arange(g.shape[1]) * float(z["dt_h"])
    m = lag_h <= 24 * 60
    for c, lab in enumerate(labels):
        if lab.endswith("_4") or lab == "PS":
            ax[1].plot(lag_h[m] / 24, g[c, m], color=fcol(lab))
    ax[1].axhline(1 / np.e, color="0.6", lw=0.5, ls=":")
    ax[1].set_xlabel("Lag (days)")
    ax[1].set_title("(b) Global-mean anomaly", fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out, "fig_eamv3_acf.pdf"))
    plt.close(fig)


def fig_spatial(d, r, out):
    z = np.load(os.path.join(d, "spatial.npz"), allow_pickle=True)
    fig, ax = plt.subplots(figsize=(W, 1.7))
    for c, lab in enumerate(z["labels"]):
        if lab.endswith("_4") or lab.endswith("_7") or lab == "PS":
            ls = "-" if lab.endswith("_4") or lab == "PS" else "--"
            ax.plot(z["mids"], z["binned"][c], ls, color=fcol(str(lab)), label=str(lab))
    ax.axhline(1 / np.e, color="0.6", lw=0.5, ls=":")
    ax.set_xlim(0, 6000)
    ax.set_xlabel("Great-circle distance (km)")
    ax.set_ylabel("Anomaly correlation")
    ax.legend(ncol=3)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out, "fig_eamv3_spatial.pdf"))
    plt.close(fig)


def fig_eof(d, r, out):
    z = np.load(os.path.join(d, "eofs.npz"))
    fig, ax = plt.subplots(1, 2, figsize=(W, 1.6))
    gc = z["global_cum"]
    if gc.size:
        ax[0].plot(np.arange(1, len(gc) + 1), 100 * gc, color="k")
        ax[0].set_xscale("log")
    ax[0].set_xlabel("Number of global EOFs")
    ax[0].set_ylabel("Variance explained (%)")
    ax[0].set_title("(a) Global, training years", fontsize=7)
    ks, held = z["ks"], z["held_r"]
    ax[1].plot(ks, 100 * np.nanmedian(held, 0), "o-", ms=2.5, color="#2471a3", label="median region")
    ax[1].plot(ks, 100 * np.nanmax(held, 0), "s--", ms=2.5, color="#c0392b", label="worst region")
    ax[1].set_xlabel("EOFs per region")
    ax[1].set_ylabel("Held-out unexplained (%)")
    ax[1].set_title("(b) Regional, held-out years", fontsize=7)
    ax[1].legend()
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out, "fig_eamv3_eof.pdf"))
    plt.close(fig)


def fig_kernel(r, out):
    k = r["kernel"]
    names = list(k["representations"])
    short = {"full_frame": "Full frame", "region_frame": "Region frame",
             "region_channel_means": "Region means", "region_8_pcs": "Region 8 PCs"}
    fig, ax = plt.subplots(1, 2, figsize=(W, 1.8))
    med = [k["representations"][n]["median_sq_distance"] for n in names]
    dim = [k["representations"][n]["dimension"] for n in names]
    ax[0].bar(range(len(names)), med, color="0.5")
    ax[0].axhline(2 * 745, color="#c0392b", lw=0.8, ls="--")
    ax[0].text(len(names) - 0.5, 2 * 745 * 1.3, "bandwidth 1 underflows", ha="right", fontsize=6, color="#c0392b")
    ax[0].set_yscale("log")
    ax[0].set_xticks(range(len(names)))
    ax[0].set_xticklabels([f"{short.get(n, n)}\n(d={d:,})" for n, d in zip(names, dim)], rotation=45, ha="right", fontsize=5.5)
    ax[0].set_ylabel("Median squared distance")
    ax[0].set_title("(a) Distances between frames", fontsize=7)
    sizes = sorted(k["injected_shift_in_target_region"][names[0]]["median"].keys(), key=float)
    size = sizes[-1]
    x = np.arange(len(names))
    for j, (bw, col) in enumerate((("bw1", "#c0392b"), ("median", "#2471a3"))):
        vals = [k["injected_shift_in_target_region"][n][bw][size]["shift_mean"] for n in names]
        ax[1].bar(x + (j - 0.5) * 0.38, np.clip(vals, 1e-8, None), 0.38, color=col,
                  label="bandwidth 1" if bw == "bw1" else "median heuristic")
    ax[1].axhline(1 / 16, color="k", lw=0.8, ls="--")
    ax[1].text(len(names) - 0.5, 1 / 16 * 1.4, r"$\delta=1/16$", ha="right", fontsize=6)
    ax[1].set_yscale("log")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([short.get(n, n) for n in names], rotation=45, ha="right", fontsize=5.5)
    ax[1].set_ylabel(r"MMD$^2$ of a %s SD shift" % size)
    ax[1].set_title("(b) Regional shift", fontsize=7)
    ax[1].legend(loc="lower left")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out, "fig_eamv3_kernel.pdf"))
    plt.close(fig)


def fig_enso(d, r, out):
    p = os.path.join(d, "enso.npz")
    if not os.path.exists(p):
        return
    z = np.load(p)
    t = z["months"] / 12.0
    fig, ax = plt.subplots(figsize=(W, 1.4))
    ax.fill_between(t, 0, z["oni"], where=z["oni"] >= 0.5, color="#c0392b", lw=0)
    ax.fill_between(t, 0, z["oni"], where=z["oni"] <= -0.5, color="#2471a3", lw=0)
    ax.plot(t, z["oni"], color="k", lw=0.6)
    ax.axhline(0, color="0.5", lw=0.4)
    ax.set_ylabel("Nino 3.4 index (K)")
    ax.set_xlabel("Year")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out, "fig_eamv3_enso.pdf"))
    plt.close(fig)


def fig_trend(d, r, out):
    s = np.load(os.path.join(d, "series.npz"))
    labels = r["frame"]["channels"]
    yrs = s["year"]
    uy = np.unique(yrs)
    fig, ax = plt.subplots(figsize=(W, 1.5))
    for c, lab in enumerate(labels):
        if lab.startswith("T_"):
            ann = np.array([s["global_raw"][yrs == y, c].mean() for y in uy])
            ax.plot(uy, ann - ann[:10].mean(), color=fcol(lab), alpha=0.4 + 0.2 * int(lab[-1]) / 7, label=lab)
    ax.set_ylabel("Global-mean T anomaly (K)")
    ax.set_xlabel("Year")
    ax.legend(ncol=3)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out, "fig_eamv3_trend.pdf"))
    plt.close(fig)


def fmt(x, nd=3):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}g}"
    return str(x)


def evidence(r, out):
    f = r["frame"]
    t = r.get("temporal", {})
    k = r.get("kernel", {})
    e = r.get("eof", {})
    lines = ["# Evidence for the paper statements (generated by figures.py)", "",
             "| the paper statement | Measured on EAMv3 | Source key |", "|---|---|---|"]

    def row(a, b, c):
        lines.append(f"| {a} | {b} | `{c}` |")

    row("Frame of 13 channels on 180 by 360: 842,400 values, 3.4 MB",
        f"{f['nlat']} by {f['nlon']}, {f['values']:,} values, {f['MB_float32']:.2f} MB", "frame")
    row("6-hourly output, 1,460 frames and about 4.9 GB per simulated year",
        f"{f['output_interval_hours']} h, {f['frames_per_year_median']:.0f} frames, {f['GB_per_year']:.2f} GB", "frame")
    fc = t.get("fraction_of_raw_variance_explained_by_seasonal_and_diurnal_climatology_median_by_channel", {})
    row("Seasonal-cycle removal is required", "share of raw variance in the seasonal and diurnal climatology (median cell): "
        + ", ".join(f"{c} {fmt(v,2)}" for c, v in fc.items()), "temporal")
    ac = t.get("cell_autocorrelation_by_lag_hours", {})
    if ac:
        first = sorted(ac, key=lambda s: float(s[:-1]))[0]
        row("Serial dependence remains after deseasonalizing",
            f"anomaly autocorrelation at {first}: " + ", ".join(f"{c} {fmt(v,2)}" for c, v in ac[first]["anomaly_median"].items()),
            "temporal.cell_autocorrelation_by_lag_hours")
    ef = t.get("regional_mean_anomaly_efolding_hours_median", {})
    row("(new) Persistence time of regional anomalies", ", ".join(f"{c} {fmt(v,3)} h" for c, v in ef.items()),
        "temporal.regional_mean_anomaly_efolding_hours_median")
    qc = r.get("pass2", {}).get("nan_and_out_of_range_all_years", {})
    row("Missing-value masking is required", "NaN or fill, out of range: " + ", ".join(f"{c} {v[0]}/{v[1]}" for c, v in qc.items()),
        "pass2.nan_and_out_of_range_all_years")
    sp = r.get("spatial", {}).get("anomaly_decorrelation_length_km_by_channel", {})
    row("Spatial redundancy (Sample A: 1/e at 2,050 to 2,450 km, monthly mean)",
        "6-hourly anomaly 1/e distance: " + ", ".join(f"{c} {fmt(v,3)} km" for c, v in sp.items()), "spatial")
    if "regional" in e:
        rg = e["regional"]
        row("Frame reduction feasible without substantial loss",
            f"EOFs per region for 90/95/99% (median): {rg['k_for_90_95_99_median_over_regions']}; "
            f"held-out unexplained by k: " + ", ".join(f"k={kk} {fmt(v,2)}" for kk, v in rg["heldout_unexplained_fraction_median_by_k"].items()),
            "eof.regional")
        yy = rg.get("heldout_unexplained_fraction_k8_by_year_median_over_regions", {})
        if yy:
            vals = list(yy.values())
            row("variance retained over time", f"held-out unexplained at k=8 by year: min {fmt(min(vals),2)}, max {fmt(max(vals),2)}",
                "eof.regional.heldout_unexplained_fraction_k8_by_year_median_over_regions")
    if "global" in e:
        row("(context) Global EOFs for 90/95/99%", str(e["global"]["k_for_90_95_99"]), "eof.global")
    if k:
        rep = k["representations"]
        row("Bandwidth-1 kernel gives zero similarity for full frames",
            ", ".join(f"{n} (d={v['dimension']:,}): {100*v['fraction_kernel_exactly_zero_bandwidth1']:.0f}% exactly zero" for n, v in rep.items()),
            "kernel.representations")
        sh = k["injected_shift_in_target_region"]
        for n, v in sh.items():
            for bw in ("bw1", "median"):
                for s, x in v[bw].items():
                    row(f"(new) {s} SD shift in one region, {n}, {'bandwidth 1' if bw=='bw1' else 'median heuristic'}",
                        f"MMD^2 {fmt(x['shift_mean'])} (null {fmt(x['null_mean'])} +/- {fmt(x['null_sd'])}); "
                        f"signal/null SD {fmt(x['signal_to_null_sd'],3)}; exceeds 1/16: {x['shift_mmd2_exceeds_published_drift_1_16']}",
                        "kernel.injected_shift_in_target_region")
    tr = r.get("trend_global_mean_physical_units", {})
    row("Dataset contains a warming trend", ", ".join(f"{c} {fmt(v['per_decade'],2)}+/-{fmt(v['se_per_decade'],2)}/decade" for c, v in tr.items() if c.startswith("T")),
        "trend_global_mean_physical_units")
    en = r.get("enso", {})
    if en.get("index"):
        top = en["strongest_frame_correlations"][:3]
        row("Dataset contains several ENSO cycles; El Nino onset visible in the frame without SST",
            f"{en['n_el_nino']} El Nino and {en['n_la_nina']} La Nina episodes; strongest frame correlations: "
            + "; ".join(f"{x['channel']} lat {x['region']['lat']} lon {x['region']['lon']}: {x['corr']:.2f}" for x in top),
            "enso")
    with open(os.path.join(out, "evidence.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True, help="characterize.py output directory")
    ap.add_argument("--out", help="figure directory (default: <dir>/figs)")
    args = ap.parse_args()
    out = args.out or os.path.join(args.dir, "figs")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(args.dir, "results.json")) as f:
        r = json.load(f)
    fig_acf(args.dir, r, out)
    fig_spatial(args.dir, r, out)
    fig_eof(args.dir, r, out)
    fig_kernel(r, out)
    fig_enso(args.dir, r, out)
    fig_trend(args.dir, r, out)
    evidence(r, out)


if __name__ == "__main__":
    main()
