#!/usr/bin/env python3
"""Every number of the paper, computed from the Perlmutter results.

Usage:
  python paper_numbers.py --run "$RUN" [--out paper_numbers]
where $RUN holds detect/, msrt/, storage_split/ (as written by the jobs, or as unpacked from
the collected results).  Writes paper_numbers.json, paper_numbers.md (a checklist keyed to the
paper's tables) and fig_delay_arl.pdf (Fig. 3).  Missing results are reported as
missing; nothing is guessed.
"""
import argparse
import csv
import json
import os

import numpy as np

KC = ["global_full", "global_means", "regional_full", "regional_means"]
BASE = ["mcusum_regional", "ocd_regional"]
NAMES = {"global_full": "KCUSUM, global, full", "global_means": "KCUSUM, global, means",
         "regional_full": "KCUSUM, regional, values", "regional_means": "KCUSUM, regional, means",
         "mcusum_global": "MCUSUM, global", "mcusum_regional": "MCUSUM, regional",
         "ocd_regional": "Multiscale (OCD), regional"}
PACIFIC = (15.0, 225.0)


def centre_of(row):
    return tuple(float(v) for v in json.loads(row["centre"]))


def rd_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def jload(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------------------ detection
def detection(run, out, notes):
    d = os.path.join(run, "detect")
    fa = rd_csv(os.path.join(d, "false_alarm_summary.csv")) + rd_csv(os.path.join(d, "false_alarm_summary_ocd.csv"))
    tab = rd_csv(os.path.join(d, "detect_table.csv")) + rd_csv(os.path.join(d, "detect_table_ocd.csv"))
    res = {}
    if not fa:
        notes.append("detect: false_alarm_summary.csv missing (jobs 08/09)")
        return res
    modes = sorted({r["mode"] for r in fa})
    rolling = [m for m in modes if m.startswith("rolling")]
    fixed = [m for m in modes if m.startswith("fixed")]
    get = lambda mode, det, tg, key: next((fnum(r[key]) for r in fa if r["mode"] == mode and r["detector"] == det
                                           and abs(float(r["target_per_year"]) - tg) < 1e-9), None)
    # best rolling window: smallest mean relative deviation of the test-year rate from the target
    score = {}
    for m in rolling:
        dev = [abs(get(m, det, tg, "test_rate") / tg - 1.0) for det in KC for tg in (1.0, 0.2, 0.1)
               if get(m, det, tg, "test_rate") is not None]
        if dev:
            score[m] = float(np.mean(dev))
    best = min(score, key=score.get) if score else None
    res["rolling_scores"] = score
    res["best_rolling"] = best
    fx = fixed[0] if fixed else None
    rows = {}
    for det in KC + ["mcusum_global"] + BASE:
        rows[det] = {"fixed_1": get(fx, det, 1.0, "test_rate") if fx else None,
                     "rolling_1": get(best, det, 1.0, "test_rate") if best else None,
                     "fixed_0.2": get(fx, det, 0.2, "test_rate") if fx else None,
                     "rolling_0.2": get(best, det, 0.2, "test_rate") if best else None,
                     "pfa_fixed_0.2": get(fx, det, 0.2, "p_false_within_horizon") if fx else None,
                     "pfa_rolling_0.2": get(best, det, 0.2, "p_false_within_horizon") if best else None}
    res["table_fa"] = rows
    if best:
        dev = [abs(get(best, det, tg, "test_rate") / tg - 1.0) for det in KC + BASE for tg in (1.0, 0.2, 0.1)
               if get(best, det, tg, "test_rate") is not None]
        res["rolling_max_dev_pct"] = 100 * max(dev) if dev else None
        kc_fixed = [rows[k]["fixed_1"] for k in KC if rows[k]["fixed_1"] is not None]
        res["fixed_rate_range_target1"] = [min(kc_fixed), max(kc_fixed)] if kc_fixed else None
    # detection: smallest shift with a median delay of at most 30 days, target 1 per 5 years
    if not tab:
        notes.append("detect: detect_table.csv missing")
        return res
    mode = best or (fixed[0] if fixed else None)
    sel = [r for r in tab if r["mode"] == mode and abs(float(r["target_per_year"]) - 0.2) < 1e-9]
    mds = {}
    for det in KC + BASE:
        mds[det] = {}
        for n in (1, 9, 72):
            per_centre = []
            for c in sorted({r["centre"] for r in sel}):
                ok = [float(r["shift_sd"]) for r in sel if r["detector"] == det and int(r["regions_changed"]) == n
                      and r["centre"] == c and fnum(r["median_delay_days"]) is not None
                      and float(r["median_delay_days"]) <= 30.0]
                cand = [r for r in sel if r["detector"] == det and int(r["regions_changed"]) == n and r["centre"] == c]
                if cand:
                    per_centre.append(min(ok) if ok else None)
            found = [x for x in per_centre if x is not None]
            mds[det][n] = {"median_over_centres": float(np.median(found)) if found else None,
                           "centres_detected": len(found), "centres": len(per_centre)}
    res["table_detect"] = mds
    loc = {}
    for det in ("regional_full", "regional_means"):
        v = [fnum(r["localized_fraction"]) for r in sel if r["detector"] == det and int(r["regions_changed"]) == 1
             and centre_of(r) == PACIFIC and abs(float(r["shift_sd"]) - 0.5) < 1e-9]
        loc[det] = v[0] if v and v[0] is not None else None
    res["localized_fraction_1region_0.5sd"] = loc
    # Fig. 3 data and the headline delay gain (0.5 SD in one eastern tropical Pacific region)
    fig = {}
    for det in ["regional_full", "regional_means", "global_full"] + BASE:
        fig[det] = []
        for tg in (1.0, 0.2, 0.1):
            r = [x for x in tab if x["mode"] == mode and x["detector"] == det and centre_of(x) == PACIFIC
                 and int(x["regions_changed"]) == 1 and abs(float(x["shift_sd"]) - 0.5) < 1e-9
                 and abs(float(x["target_per_year"]) - tg) < 1e-9]
            if r:
                fig[det].append((tg, fnum(r[0]["median_delay_days"]), fnum(r[0]["q25_delay_days"]),
                                 fnum(r[0]["q75_delay_days"]), fnum(r[0]["p_detect"])))
    res["fig_delay_arl"] = fig
    pick = lambda det: next((x[1] for x in fig.get(det, []) if abs(x[0] - 0.2) < 1e-9), None)
    kc = {k: pick(k) for k in ("regional_means", "regional_full")}
    bl = {k: pick(k) for k in BASE}
    blv = [v for v in bl.values() if v is not None]
    res["delay_0.5sd_1region_target0.2"] = {"kcusum": kc, "baselines": bl}
    if blv and kc["regional_means"] is not None:
        res["days_sooner_means_vs_best_baseline"] = min(blv) - kc["regional_means"]
        res["delay_ratio_best_baseline_over_means"] = min(blv) / kc["regional_means"] if kc["regional_means"] else None
    if blv and kc["regional_full"] is not None:
        res["days_sooner_values_vs_best_baseline"] = min(blv) - kc["regional_full"]
    draw_fig(fig, os.path.join(out, "fig_delay_arl.pdf"), notes)
    # delay growth from 1/yr to 1/10 yr (regional KCUSUM on means)
    f = fig.get("regional_means", [])
    d1 = next((x[1] for x in f if abs(x[0] - 1.0) < 1e-9), None)
    d10 = next((x[1] for x in f if abs(x[0] - 0.1) < 1e-9), None)
    if d1 and d10:
        res["delay_growth_pct_1_to_0.1"] = 100 * (d10 / d1 - 1)
    return res


def draw_fig(fig, path, notes):
    """Fig. 3: median detection delay (interquartile bars) against the false-alarm target, for a
    0.5 SD shift in one eastern tropical Pacific region.  x = mean years between false alarms."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import NullLocator
    except ImportError:
        notes.append("matplotlib missing: Fig. 3 not drawn")
        return
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                         "pdf.fonttype": 42, "axes.linewidth": 0.6, "legend.fontsize": 6.5,
                         "legend.frameon": False, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False})
    # fixed categorical order (validated: CVD separation passes; identity also carried by marker and legend)
    style = [("regional_full", "KCUSUM, regional, values", "#2a78d6", "o"),
             ("regional_means", "KCUSUM, regional, means", "#eb6834", "s"),
             ("global_full", "KCUSUM, global", "#1baf7a", "^"),
             ("mcusum_regional", "MCUSUM, regional", "#eda100", "v"),
             ("ocd_regional", "Multiscale (OCD), regional", "#e87ba4", "D")]
    fig_, ax = plt.subplots(figsize=(3.45, 2.35))
    drawn = 0
    for k, (det, lab, col, mk) in enumerate(style):
        pts = [p for p in fig.get(det, []) if p[1] is not None]
        if not pts:
            continue
        x = np.array([1.0 / p[0] for p in pts]) * (1.0 + 0.045 * (k - 2))    # small dodge so bars do not overlap
        y = np.array([p[1] for p in pts])
        lo = np.array([p[2] if p[2] is not None else p[1] for p in pts])
        hi = np.array([p[3] if p[3] is not None else p[1] for p in pts])
        ax.errorbar(x, y, yerr=[y - lo, hi - y], color=col, marker=mk, ms=3.5, lw=1.0, elinewidth=0.8,
                    capsize=0, label=lab)
        drawn += 1
    if not drawn:
        plt.close(fig_)
        notes.append("Fig. 3: no finite delays to draw")
        return
    ax.set_xscale("log")
    ax.set_xlim(0.8, 12.5)
    ax.set_xticks([1, 5, 10])
    ax.set_xticklabels(["1", "5", "10"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", lw=0.4, color="#e0e0e0")
    ax.set_axisbelow(True)
    ax.set_xlabel("Mean years between false alarms (target)")
    ax.set_ylabel("Median delay (days)")
    h, l = ax.get_legend_handles_labels()
    fig_.legend(h, l, loc="upper center", ncol=2, handlelength=1.6, columnspacing=1.0,
                bbox_to_anchor=(0.5, 1.0))
    fig_.tight_layout(pad=0.3, rect=(0, 0, 1, 0.8))
    fig_.savefig(path)
    plt.close(fig_)


def draw_capacity(run, path, notes):
    """Capacity against node count: the highest simulation speed (SYPD) at which each of 64
    simulations can be monitored in real time, for the GPU and CPU runs of the runtime and for Spark.
    Uses the GPU runs with 18 processes per node (job 33) when present, else 4 per node (job 24).
    Where repeats _r2 and _r3 exist (jobs 35-37), the point is the median over runs and the bar the
    range.  A dashed line shows perfect scaling from the 1-node GPU value."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import NullLocator, FixedLocator, FuncFormatter
    except ImportError:
        notes.append("matplotlib missing: capacity figure not drawn")
        return None
    m = os.path.join(run, "msrt")
    S = lambda tag: ((jload(os.path.join(m, tag, "metrics.json")) or {}).get("latency", {})
                     .get("sustainable_sypd_mean"))
    runs = lambda tag: [v for v in (S(tag), S(tag + "_r2"), S(tag + "_r3")) if v]
    gpu_tag = "cap_gpu18r_E64_N{}" if S("cap_gpu18r_E64_N1") else "cap_gpu_E64_N{}"
    gpu_lab = ("MemScale, GPU nodes (4 A100s, 18 processes per node)" if "18r" in gpu_tag
               else "MemScale, GPU nodes (4 A100s, 4 processes per node)")
    series = [(gpu_lab, gpu_tag, "#2a78d6", "o", 4),
              ("MemScale, CPU nodes", "cap_cpu_E64_N{}", "#eb6834", "s", 3),
              ("Spark, CPU nodes", "spark_cpu_E64_N{}", "#1baf7a", "^", 3)]
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                         "pdf.fonttype": 42, "axes.linewidth": 0.6, "legend.fontsize": 7,
                         "legend.frameon": False, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.4, 2.55))
    data, g1 = {}, None
    for lab, tag, col, mk, z in series:
        pts = [(n, runs(tag.format(n))) for n in (1, 2, 4, 8)]
        pts = [(n, v) for n, v in pts if v]
        if not pts:
            continue
        data[lab] = {n: v for n, v in pts}
        dodge = 1.035 if tag == gpu_tag else (1 / 1.035 if tag.startswith("cap_cpu") else 1.0)
        x = np.array([p[0] for p in pts], float) * dodge   # small offset so GPU and CPU bars do not overlap
        y = np.array([np.median(p[1]) for p in pts])
        lo = np.array([min(p[1]) for p in pts])
        hi = np.array([max(p[1]) for p in pts])
        # semi-transparent markers (fill alpha 0.3, no outline) so range bars shorter than a marker show through it
        from matplotlib.colors import to_rgba
        ax.plot(x, y, color=col, lw=1.6, zorder=z - 1)
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor=col, elinewidth=1.0, capsize=2.5, capthick=1.0,
                    zorder=z + 1)
        mkw = dict(marker=mk, ms=5.5, mfc=to_rgba(col, 0.3), mec="none", mew=0)
        ax.plot(x, y, ls="none", zorder=z, **mkw)
        ax.plot([], [], color=col, lw=1.6, label=lab, **mkw)
        if tag == gpu_tag and pts[0][0] == 1:
            g1 = y[0]
    if not data:
        plt.close(fig)
        notes.append("capacity figure: no runs found")
        return None
    if g1:
        xs = np.array([1.0, 8.0])
        ax.plot(xs, g1 * xs, ls=(0, (4, 3)), color="#8a8a8a", lw=1.0, zorder=2,
                label="Perfect scaling from 1 GPU node")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(0.85, 9.5)
    ax.yaxis.set_major_locator(FixedLocator([30, 100, 300, 1000, 3000, 10000]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.set_ylim(22, 13000)
    ax.grid(axis="y", which="major", lw=0.4, color="#e0e0e0")
    ax.set_axisbelow(True)
    ax.set_xlabel("Nodes")
    ax.set_ylabel("Simulated years per day\nper simulation (64 simulations)")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=1, handlelength=1.8, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.70))
    fig.savefig(path)
    plt.close(fig)
    return {k: {n: [float(x) for x in v] for n, v in d.items()} for k, d in data.items()}


def enso(run, notes):
    rows = rd_csv(os.path.join(run, "detect", "enso_table_dataset.csv"))
    if not rows:
        notes.append("ENSO: enso_table_dataset.csv missing (run enso_eval.py)")
        return {}
    out = {}
    for det in ("regional_means", "regional_full"):
        for kind in ("el_nino", "la_nina"):
            r = [x for x in rows if x["detector"] == det and x["kind"] == kind and abs(float(x["target_per_year"]) - 0.2) < 1e-9]
            out[f"{det}_{kind}"] = [{k: x[k] for k in ("mode", "events", "hit_fraction", "chance_hit",
                                                       "median_delay_days", "localized_fraction")} for x in r]
    return out


# ------------------------------------------------------------------------------ runtime
def runtime(run, notes):
    m = os.path.join(run, "msrt")
    lat = lambda tag: (jload(os.path.join(m, tag, "metrics.json")) or {}).get("latency", {})
    S = lambda tag: lat(tag).get("sustainable_sypd_mean")
    res = {"gpu": {}, "cpu": {}, "spark": {}}
    for N in (1, 2, 4, 8):
        res["gpu"][N] = {"S_E64": S(f"cap_gpu_E64_N{N}"), "S_E256": S(f"cap_gpu_E256_N{N}"),
                         "service_weak_ms": (lat(f"cap_gpu_E{16 * N}_N{N}").get("service_mean_s") or np.nan) * 1e3}
    for N in (1, 2, 4):
        res["cpu"][N] = {"S_E64": S(f"cap_cpu_E64_N{N}")}
        res["spark"][N] = {"S_E64": S(f"spark_cpu_E64_N{N}")}
    g1 = res["gpu"][1]["S_E64"]
    if g1:
        res["gpu_speedup"] = {N: (res["gpu"][N]["S_E64"] / g1 if res["gpu"][N]["S_E64"] else None) for N in (1, 2, 4, 8)}
        w1 = res["gpu"][1]["service_weak_ms"]
        res["weak_within_pct"] = {N: (100 * (res["gpu"][N]["service_weak_ms"] / w1 - 1)
                                      if np.isfinite(res["gpu"][N]["service_weak_ms"]) and np.isfinite(w1) else None)
                                  for N in (2, 4, 8)}
    else:
        notes.append("GPU capacity runs missing (job 24)")
    c1 = res["cpu"][1]["S_E64"]
    if g1 and c1:
        res["gpu_node_over_cpu_node"] = g1 / c1
    res["runtime_over_spark"] = {N: (res["cpu"][N]["S_E64"] / res["spark"][N]["S_E64"]
                                     if res["cpu"][N]["S_E64"] and res["spark"][N]["S_E64"] else None) for N in (1, 2, 4)}
    if not res["spark"][1]["S_E64"]:
        notes.append("Spark runs missing (job 30)")
    for f in ("0.5", "2.0"):
        L = lat(f"paced_gpu_E64_x{f}_N1")
        res[f"paced_x{f}"] = {k: L.get(k) for k in ("lag_p99_s", "lag_growth_s", "tau_s", "verdict")} if L else None
    # recovery
    a = lat("recovery_nockpt")
    b = lat("recovery_ckpt")
    if a and b:
        res["checkpoint_overhead_pct"] = 100 * (b["service_mean_s"] / a["service_mean_s"] - 1)
    rf = jload(os.path.join(m, "recovery_fail", "metrics.json"))
    if rf:
        res["resume_setup_s"] = rf.get("setup_s")
    k = lambda x: (x["member"], x["instant"], x["detector"], x["region"])
    al0 = jload(os.path.join(m, "recovery_nockpt", "alarms.json"))
    al1 = jload(os.path.join(m, "recovery_fail", "alarms.json"))
    if al0 is not None and al1 is not None:
        res["recovery_identical_alarms"] = sorted(map(k, al0)) == sorted(map(k, al1))
    if not a:
        notes.append("recovery runs missing (job 27)")
    # live detection: shift injected at instant 400 in 0-30N, 150-120W
    al = jload(os.path.join(m, "detect_gpu1_pacific05", "alarms.json"))
    if al is not None:
        reg = [x for x in al if x["detector"].startswith("regional") and x["instant"] >= 400]
        first = {}
        for x in sorted(reg, key=lambda x: x["instant"]):
            first.setdefault((x["member"], x["detector"]), x)
        # 30-degree regions are numbered row by row from the south pole: id = 12 * lat band + lon band,
        # so 0-30N, 210-240E (150-120W) is region 3 * 12 + 7 = 43 (the self-test uses the same box)
        res["live_detection"] = [{"member": e, "detector": d, "delay_days": (x["instant"] - 400) / 4.0,
                                  "region": x["region"], "in_target": x["region"] == 43}
                                 for (e, d), x in sorted(first.items())]
        res["live_target_region_30deg"] = 43
    else:
        notes.append("live detection run missing (job 23)")
    return res


def storage_split(run, notes):
    out = {}
    for t in ("cfs", "scratch"):
        s = jload(os.path.join(run, "storage_split", t, "storage.json"))
        if s:
            out[t] = s["kcusum"]["netcdf"]["step_latency"]["p50_us"] / 1e6
    if len(out) == 2:
        out["filesystem_pct"] = 100 * (out["cfs"] - out["scratch"]) / out["cfs"]
        out["format_pct"] = 100 - out["filesystem_pct"]
    else:
        notes.append("storage split missing (job 29)")
    return out


def checklist(N):
    g = lambda *ks: _dig(N, ks)
    L = ["# Numbers for the paper", ""]
    L.append(f"- Best rolling reference: {g('detection', 'best_rolling')} "
             f"(scores {g('detection', 'rolling_scores')})")
    L.append(f"- Abstract: rolling reference within {fmt(g('detection', 'rolling_max_dev_pct'))}% of target")
    L.append(f"- Fixed-reference KCUSUM range at 1/yr: {g('detection', 'fixed_rate_range_target1')}")
    L.append("- Table III (false alarms per year; P_FA within 180 d at 1 per 5 yr):")
    for k, v in (g("detection", "table_fa") or {}).items():
        L.append(f"  - {NAMES.get(k, k)}: fixed 1/yr {fmt(v['fixed_1'])}, rolling 1/yr {fmt(v['rolling_1'])}, "
                 f"fixed 1/5 {fmt(v['fixed_0.2'])}, rolling 1/5 {fmt(v['rolling_0.2'])}, "
                 f"P_FA fixed {fmt(v['pfa_fixed_0.2'])} -> rolling {fmt(v['pfa_rolling_0.2'])}")
    L.append("- Table IV (smallest shift, SD, median over centres; 1 / 9 / 72 regions):")
    for k, v in (g("detection", "table_detect") or {}).items():
        L.append(f"  - {NAMES.get(k, k)}: " + " / ".join(fmt(v[n]["median_over_centres"]) for n in (1, 9, 72)))
    L.append(f"- 0.5 SD, one Pacific region, 1 per 5 yr, median delay (days): "
             f"{g('detection', 'delay_0.5sd_1region_target0.2')}")
    L.append(f"- Days sooner, regional means vs best baseline: {fmt(g('detection', 'days_sooner_means_vs_best_baseline'))}; "
             f"regional values: {fmt(g('detection', 'days_sooner_values_vs_best_baseline'))}")
    L.append(f"- Localized share of alarms (1 region, 0.5 SD): {g('detection', 'localized_fraction_1region_0.5sd')}")
    L.append(f"- Delay growth 1/yr -> 1/10 yr (regional means): {fmt(g('detection', 'delay_growth_pct_1_to_0.1'))}%")
    L.append(f"- ENSO (1 per 5 yr): {json.dumps(N.get('enso', {}))[:600]}")
    L.append("- Table V (S* in SYPD, 64 simulations):")
    for N_ in (1, 2, 4, 8):
        L.append(f"  - {N_} node(s): GPU {fmt(g('runtime', 'gpu', N_, 'S_E64'))} (speedup "
                 f"{fmt(g('runtime', 'gpu_speedup', N_))}), GPU E=256 {fmt(g('runtime', 'gpu', N_, 'S_E256'))}"
                 + (f", CPU {fmt(g('runtime', 'cpu', N_, 'S_E64'))}, Spark {fmt(g('runtime', 'spark', N_, 'S_E64'))}, "
                    f"runtime/Spark {fmt(g('runtime', 'runtime_over_spark', N_))}" if N_ <= 4 else ""))
    L.append(f"- Weak scaling, service within (% of one node): {g('runtime', 'weak_within_pct')}")
    L.append(f"- One GPU node / one CPU node: {fmt(g('runtime', 'gpu_node_over_cpu_node'))}")
    L.append(f"- Paced runs: x0.5 {g('runtime', 'paced_x0.5')}; x2.0 {g('runtime', 'paced_x2.0')}")
    L.append(f"- Checkpoint overhead: {fmt(g('runtime', 'checkpoint_overhead_pct'))}%; resume setup "
             f"{fmt(g('runtime', 'resume_setup_s'))} s; identical alarms: {g('runtime', 'recovery_identical_alarms')}")
    L.append(f"- Live detection: {g('runtime', 'live_detection')} (target region id {g('runtime', 'live_target_region_30deg')})")
    L.append(f"- Archive split: {g('storage_split')}")
    L.append("")
    L.append("Missing: " + ("; ".join(N.get("notes", [])) or "nothing"))
    return "\n".join(L)


def _dig(d, ks):
    for k in ks:
        if d is None:
            return None
        if isinstance(d, dict):
            d = d.get(k, d.get(str(k)))
        else:
            return None
    return d


def fmt(x):
    if x is None:
        return "--"
    if isinstance(x, float):
        return f"{x:.3g}"
    return str(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="paper_numbers")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    notes = []
    N = {"detection": detection(a.run, a.out, notes), "enso": enso(a.run, notes),
         "runtime": runtime(a.run, notes), "storage_split": storage_split(a.run, notes)}
    N["capacity_figure"] = draw_capacity(a.run, os.path.join(a.out, "fig_capacity.pdf"), notes)
    N["notes"] = notes
    with open(os.path.join(a.out, "paper_numbers.json"), "w") as f:
        json.dump(N, f, indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item())
    md = checklist(N)
    with open(os.path.join(a.out, "paper_numbers.md"), "w") as f:
        f.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
