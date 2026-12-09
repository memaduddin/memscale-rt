"""Collect runs into one table and draw the runtime figures.

  python -m memscale_rt report --runs $RUN/msrt --out $RUN/msrt/report

Table (runs.csv): one row per run directory that holds metrics.json.
Figures (only for the run families present):
  capacity.pdf sustainable SYPD against node count, one line per device and ensemble size
               (tags cap_<cpu|gpu>_E<members>_N<nodes>); scaling.csv: strong (E = 64) and weak
               (16 or 8 members per node) scaling with parallel efficiency
  stages.pdf   mean time per stage for each run tagged tier_* (ingest-tier comparison)
  lag.pdf      lag over time for paced runs tagged paced_*
"""
import csv
import glob
import json
import os
import re

import numpy as np

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def collect(root):
    rows = []
    for mpath in sorted(glob.glob(os.path.join(root, "**", "metrics.json"), recursive=True)):
        d = os.path.dirname(mpath)
        try:
            m = json.load(open(mpath))
            c = json.load(open(os.path.join(d, "config.json")))
        except (OSError, ValueError):
            continue
        lat = m.get("latency", {})
        lay, mem = m.get("layout", {}), m.get("memory", {})      # Spark runs write a shorter layout block
        gb = lambda v: v / 1e9 if v is not None else None
        row = {"dir": os.path.relpath(d, root), "tag": c.get("tag"), "source": c.get("source"), "tier": c.get("tier"),
               "device": c.get("device"), "processes": lay.get("processes"), "partitions": lay.get("nparts"),
               "virtual": lay.get("virtual"), "members": c.get("members"), "readers": c.get("readers"),
               "region_deg": c.get("region_deg"), "halo": c.get("halo"), "sypd": c.get("sypd"), "paced": c.get("paced"),
               "values_held": lay.get("values_held"), "D": lay.get("D"),
               "alarms": len(m.get("alarms", [])), "store_build_s": m.get("store_build_s"),
               "max_block_GB": gb(mem.get("max_block_bytes")), "max_rss_GB": gb(mem.get("max_rss_bytes"))}
        for k in ("lag_p50_s", "lag_p99_s", "lag_growth_s", "service_mean_s", "service_p99_s", "tau_s",
                  "utilization", "sustainable_sypd_mean", "sustainable_sypd_p99", "verdict", "note"):
            row[k] = lat.get(k)
        for s, v in (lat.get("stage_mean_s") or {}).items():
            row[f"t_{s}_s"] = v
        rows.append(row)
    return rows


def _style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def _lines(ax, groups, x, y):
    for i, (label, rs) in enumerate(sorted(groups.items())):
        rs = sorted(rs, key=lambda r: r[x])
        ax.plot([r[x] for r in rs], [r[y] for r in rs], color=SERIES[i % 8], marker=MARKERS[i % 8],
                markersize=5, linewidth=1.6, label=label)
    if len(groups) > 1:
        ax.legend(fontsize=7, frameon=False)


def parse_tag(tag):
    """cap_gpu_E64_N2 -> ("gpu", 64, 2); None for other tags."""
    m = re.match(r"cap_(cpu|gpu)_E(\d+)_N(\d+)$", tag)
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else None


def scaling_table(rows, out):
    """Strong scaling (E = 64 at every node count) and weak scaling (E = 16 or 8 members per node)."""
    cap = {}
    for r in rows:
        k = parse_tag(r["tag"])
        if k and r.get("service_mean_s"):
            cap[k] = r
    lines = ["device,series,nodes,members,service_mean_s,sustainable_sypd,efficiency"]
    for dev, per_node in (("gpu", 16), ("cpu", 8)):
        nodes = sorted({n for d, e, n in cap if d == dev})
        if 1 not in nodes:
            continue
        for series, members in (("strong", lambda n: 64), ("weak", lambda n: per_node * n)):
            base = cap.get((dev, members(1), 1))
            for n in nodes:
                r = cap.get((dev, members(n), n))
                if r is None or base is None:
                    continue
                s1, sn = base["service_mean_s"], r["service_mean_s"]
                eff = s1 / (n * sn) if series == "strong" else s1 / sn
                lines.append(f"{dev},{series},{n},{members(n)},{sn:.6g},{r['sustainable_sypd_mean']:.6g},{eff:.4f}")
    with open(os.path.join(out, "scaling.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return cap


def figures(rows, out, target_sypd=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    made = []
    cap = scaling_table(rows, out)
    if cap:
        groups = {}
        for (dev, e, n), r in cap.items():
            if e in (16, 64, 256):
                groups.setdefault(f"{dev.upper()}, E={e}", []).append(dict(r, nodes=n))
        fig, ax = plt.subplots(figsize=(3.4, 2.5))
        _lines(ax, groups, "nodes", "sustainable_sypd_mean")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        if target_sypd:
            ax.axhline(target_sypd, color=INK2, linestyle="--", linewidth=1)
        _style(ax, "nodes", "sustainable SYPD")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "capacity.pdf"))
        made.append("capacity.pdf")
    tiers = [r for r in rows if r["tag"].startswith("tier")]
    if tiers:
        stages = [s for s in ("read", "pack", "wait", "exchange", "standardize", "compute", "combine")
                  if any(r.get(f"t_{s}_s") for r in tiers)]
        fig, ax = plt.subplots(figsize=(3.4, 2.5))
        n = len(tiers)
        w = 0.8 / n
        x = np.arange(len(stages))
        for i, r in enumerate(sorted(tiers, key=lambda r: r["tag"])):
            ax.bar(x + (i - (n - 1) / 2) * w, [1e3 * (r.get(f"t_{s}_s") or 0) for s in stages], width=w * 0.9,
                   color=SERIES[i % 8], label=r["tag"].replace("tier_", ""), edgecolor="white", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(stages, rotation=30, ha="right")
        ax.set_yscale("log")
        if n > 1:
            ax.legend(fontsize=7, frameon=False)
        _style(ax, "", "mean time per instant (ms)")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "stages.pdf"))
        made.append("stages.pdf")
    paced = [r for r in rows if r["paced"] and r["tag"].startswith("paced")]
    if paced and len(paced) <= 8:
        fig, ax = plt.subplots(figsize=(3.4, 2.5))
        for i, r in enumerate(sorted(paced, key=lambda r: r["tag"])[:8]):
            lag = np.genfromtxt(os.path.join(out, "..", r["dir"], "lag.csv"), delimiter=",", names=True)
            ax.plot(lag["instant"], lag["lag"] / r["tau_s"], color=SERIES[i], linewidth=1.2,
                    label=f"{r['tag']} ({r['verdict']})")
        ax.axhline(1.0, color=INK2, linestyle="--", linewidth=1)
        ax.set_yscale("log")
        if len(paced) > 1:
            ax.legend(fontsize=6, frameon=False)
        _style(ax, "output instant", "lag / tau")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "lag.pdf"))
        made.append("lag.pdf")
    return made


def report(runs, out, target_sypd=None):
    os.makedirs(out, exist_ok=True)
    rows = collect(runs)
    if not rows:
        print(f"no runs with metrics.json under {runs}")
        return 1
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(out, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    made = figures(rows, out, target_sypd)
    print(f"{len(rows)} runs -> {os.path.join(out, 'runs.csv')}; figures: {', '.join(made) or 'none'}")
    return 0
