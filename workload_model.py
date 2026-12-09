#!/usr/bin/env python3
"""Workload model: when does one node stop being enough?

Symbols (all per detector design)
---------------------------------
  C        channels per frame            N_cell   grid columns
  D = C N_cell values per frame           F = 4 D bytes (float32)
  dt_out   output interval (hours)        Y = 8760 / dt_out frames per simulated year
  S        model speed (simulated years per day, SYPD)
  E        ensemble members streamed together
  tau = 86400 / (S Y)   wall seconds between output instants
  lambda = E / tau      frames per second the node must absorb
  w, N_ref, B, k, R     window length, reference frames, block size,
                        EOFs per region, regions

Single-node conditions (u = utilization target for bounded lag, eta =
usable memory fraction):
  (1) memory     M_shared + E M_member  <=  eta M_node
  (2) bandwidth  E b_frame / beta_node  <=  u tau        (aggregate memory traffic)
  (3) latency    b_frame / beta_frame <= u tau          (one frame done before the next
                 instant; beta_frame = beta_node when a frame is split across cores,
                 as MemScale partitions do, or beta_core with --intra-frame 0)
  (4) ingest     E F / beta_io  <=  u tau                 (only when frames come from a file system)
where b_frame is the bytes each frame moves through memory:
  regional  (anomaly 17 F for harmonic climatology, or 4 F with a table) + (k + 1) F
  fullwin   anomaly + (w + N_ref) F
  kcusum    anomaly + 5 F (two reference frames per two frames, four distances)
E_max is the largest E meeting all four; the binding condition says why one
node stops being enough.  Measured values from node_probe.py, storage_bench.py
and stream_bench.py replace the assumed defaults (each value is labelled).
"""
import argparse
import csv
import glob
import json
import math
import os

GRIDS = [  # name, columns, note
    ("EAMv3 AI data 180x360", 64_800, "dataset used in the paper"),
    ("0.25 deg 720x1440", 1_036_800, "regridded higher resolution"),
    ("ne30pg2 native", 21_600, "6 x 30^2 x 4 physics columns"),
    ("ne120pg2 native", 345_600, "6 x 120^2 x 4"),
    ("ne256pg2 native", 1_572_864, "6 x 256^2 x 4"),
    ("ne1024pg2 native", 25_165_824, "6 x 1024^2 x 4 (kilometre scale)"),
]
CHANNELS = [(13, "13-channel frame (paper)"), (33, "all 33 ACE-format channels"),
            (289, "4 fields x 72 levels + PS (native)")]


def params(args):
    P = {"mem_node_GB": (512 * 1.073741824, "Perlmutter CPU node 512 GiB (NERSC)"),
         "eta": (args.eta, "usable memory fraction (assumed)"),
         "u": (args.u, "utilization target for bounded lag (assumed)"),
         "beta_node_GBps": (200.0, "ASSUMED placeholder; replace with node_probe.py"),
         "beta_core_GBps": (10.0, "ASSUMED placeholder; replace with node_probe.py"),
         "cores": (128, "Perlmutter CPU node, 2 x 64 cores (NERSC)"),
         "beta_io_GBps": (1.0, "ASSUMED placeholder; replace with storage_bench.py netcdf_cfs"),
         "eff": ({"regional": 1.0, "fullwin": 1.0, "kcusum": 1.0}, "model efficiency (1 = pure bandwidth)")}
    if args.node and os.path.exists(args.node):
        n = json.load(open(args.node))
        P["beta_node_GBps"] = (n["read_bandwidth_node_GBps"], "measured, node_probe.py")
        P["beta_core_GBps"] = (n["read_bandwidth_one_core_GBps"], "measured, node_probe.py")
        P["cores"] = (n["logical_cpus"] // 2 if n["logical_cpus"] > 128 else n["logical_cpus"], "measured")
        if n.get("mem_total_GiB"):
            P["mem_node_GB"] = (n["mem_total_GiB"] * 1.073741824, "measured")
    if args.storage and os.path.exists(args.storage):
        s = json.load(open(args.storage))
        nc = [t for t in s["tests"] if t["tier"] == "netcdf_cfs" and t["pattern"] == "seq"]
        if nc:
            P["beta_io_GBps"] = (max(t["GB_per_s"] for t in nc), "measured, storage_bench.py netcdf_cfs seq")
    if args.stream_dir:
        ratios = {}
        for f in glob.glob(os.path.join(args.stream_dir, "*.json")):
            r = json.load(open(f))
            if r.get("status") != "ok" or not r.get("unpaced"):
                continue
            c = r["config"]
            mode = "harmonic" if c.get("clim") else "table"     # what that run actually did
            b = bytes_per_frame(r["detector"], 4 * r["D"], c["k"], c["window"], c["nref"], mode)
            implied = r["throughput_frames_per_s"] * b / 1e9           # GB/s the run actually moved
            bw = min(P["beta_core_GBps"][0] * r["procs"], P["beta_node_GBps"][0])
            ratios.setdefault(r["detector"], []).append(implied / bw)
        if ratios:
            eff = dict(P["eff"][0])
            for k, v in ratios.items():
                eff[k] = sorted(v)[len(v) // 2]
            P["eff"] = (eff, "measured: sustained / modelled bandwidth in stream_bench.py unpaced runs")
    return P


def bytes_per_frame(det, F, k, w, nref, anomaly):
    anom = 17 * F if anomaly == "harmonic" else 4 * F
    if det == "regional":
        return anom + (k + 1) * F
    if det == "fullwin":
        return anom + (w + nref) * F
    return anom + 5 * F


def memory(det, F, a, E):
    clim = 14 * F if a.anomaly == "harmonic" else 2 * 4 * F   # coefficients, or a 4-slot table
    if det == "regional":
        shared = clim + a.k * F + a.nref * a.regions * a.k * 4
        member = a.block * a.regions * a.k * 4 + 2 * F
    elif det == "fullwin":
        shared = clim + (0 if a.ref_per_member else a.nref * F)
        member = a.window * F + (a.nref * F if a.ref_per_member else 0) + 2 * F
    else:
        shared = clim + (0 if a.ref_per_member else a.nref * F)
        member = 2 * F + (a.nref * F if a.ref_per_member else 0)
    return shared, member


def emax(det, D, S, a, P, ingest_file):
    F = 4.0 * D
    Y = 8760.0 / a.output_hours
    tau = 86400.0 / (S * Y)
    u = P["u"][0]
    eff = P["eff"][0].get(det, 1.0)
    bnode = P["beta_node_GBps"][0] * 1e9 * eff
    bcore = P["beta_core_GBps"][0] * 1e9 * eff
    cores = P["cores"][0]
    b = bytes_per_frame(det, F, a.k, a.window, a.nref, a.anomaly)
    shared, member = memory(det, F, a, 1)
    M = P["eta"][0] * P["mem_node_GB"][0] * 1e9
    lim = {}
    lim["memory"] = math.floor((M - shared) / member) if M > shared else 0
    lim["bandwidth"] = math.floor(u * tau * bnode / b)
    t1 = b / (bnode if a.intra_frame else bcore)
    lim["latency"] = (10 ** 9 if a.intra_frame else cores * math.floor(u * tau / t1)) if t1 <= u * tau else 0
    if ingest_file:
        lim["ingest"] = math.floor(u * tau * P["beta_io_GBps"][0] * 1e9 / F)
    bind = min(lim, key=lim.get)
    return {"E_max": max(0, lim[bind]), "binding": bind, "limits": lim, "tau_s": tau,
            "frame_MB": F / 1e6, "bytes_per_frame_GB": b / 1e9, "t_frame_s": t1,
            "shared_GB": shared / 1e9, "per_member_GB": member / 1e9}


def emit_sweep(a, P):
    """Commands that bracket the predicted single-node limit ("measure there").
    Grids are emulated by scaling the 180x360 frame (--grid-scale 1, 2, 4)."""
    import copy
    a = copy.copy(a)
    a.anomaly = "table"      # the sweep runs use synthetic frames without --clim
    Y = 8760.0 / a.output_hours
    cores = int(P["cores"][0])
    common = (f"--nref {a.nref} --window {a.window} --k {a.k} --block {a.block} "
              f"--ref-per-member {a.ref_per_member} --instants {a.sweep_instants} --out stream_sweep")
    cmds = ["#!/bin/bash", "# generated by workload_model.py --emit-sweep", "set -x"]
    for det in ("regional", "fullwin", "kcusum"):
        for scale in (1, 2, 4):
            D = 13 * 64_800 * scale * scale
            cmds.append(f"{a.bench} --detector {det} --grid-scale {scale} --members {cores} --procs {cores} "
                        f"--unpaced {common} --tag {det}_g{scale}_unpaced")
            for S in a.sweep_sypd:
                r = emax(det, D, S, a, P, False)
                E0 = r["E_max"]
                if E0 < 1:
                    Es = [1, 2]
                else:
                    Es = sorted({max(1, int(round(f * E0))) for f in (0.5, 0.8, 1.0, 1.25, 1.6)})
                for E in Es:
                    if E > 4096:
                        continue
                    procs = min(E, cores)
                    cmds.append(f"{a.bench} --detector {det} --grid-scale {scale} --members {E} --procs {procs} "
                                f"--rate {S * Y / 86400:.6f} {common} --tag {det}_g{scale}_S{S:g}_E{E} "
                                f"# predicted E_max {E0} ({r['binding']})")
    with open(a.emit_sweep, "w") as f:
        f.write("\n".join(cmds) + "\n")
    print(f"wrote {len(cmds) - 3} benchmark commands to {a.emit_sweep}")


def compare(a, P):
    """Measured single-node limit (largest E that stayed real-time) against the model."""
    groups = {}
    for f in glob.glob(os.path.join(a.compare, "*.json")):
        r = json.load(open(f))
        if r.get("unpaced"):
            continue
        rate = 1.0 / r["tau_s"]
        key = (r["detector"], r["D"], round(rate, 6))
        groups.setdefault(key, []).append(r)
    Y = 8760.0 / a.output_hours
    out = []
    for (det, D, rate), rs in sorted(groups.items()):
        S = rate * 86400.0 / Y
        import copy
        a2 = copy.copy(a)
        a2.anomaly = "harmonic" if rs[0]["config"].get("clim") else "table"
        ok = [r["members"] for r in rs if r.get("status") == "ok" and r.get("real_time")]
        late = [r["members"] for r in rs if r.get("status") == "ok" and not r.get("real_time")]
        cap = [r["members"] for r in rs if r.get("status") == "capacity_exceeded_predicted"]
        pred = emax(det, D, S, a2, P, False)
        out.append({"detector": det, "D": D, "sypd": round(S, 3),
                    "measured_largest_real_time_E": max(ok) if ok else 0,
                    "measured_smallest_late_E": min(late) if late else None,
                    "smallest_E_over_memory": min(cap) if cap else None,
                    "model_E_max": pred["E_max"], "model_binding": pred["binding"],
                    "runs": len(rs)})
    if not out:
        print("no paced runs found in", a.compare)
        return
    with open(os.path.join(a.out, "model_vs_measured.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print("model against measurement:")
    for o in out:
        print("  ", o)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--node")
    ap.add_argument("--storage")
    ap.add_argument("--stream-dir")
    ap.add_argument("--out", default="workload_out")
    ap.add_argument("--sypd", type=float, nargs="+", default=[1, 10, 100])
    ap.add_argument("--output-hours", type=float, default=6.0)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--regions", type=int, default=72)
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--nref", type=int, default=1460, help="reference frames (1460 = one year, 6-hourly)")
    ap.add_argument("--ref-per-member", type=int, default=1)
    ap.add_argument("--anomaly", choices=["harmonic", "table"], default="harmonic")
    ap.add_argument("--eta", type=float, default=0.85)
    ap.add_argument("--u", type=float, default=0.7)
    ap.add_argument("--ingest", choices=["memory", "file"], default="memory",
                    help="frames handed over in memory (coupled) or read from the file system")
    ap.add_argument("--intra-frame", type=int, default=1, help="1: a frame is split across cores")
    ap.add_argument("--compare", help="directory of stream_bench.py results from the sweep: compare with the model")
    ap.add_argument("--emit-sweep", help="write stream_bench.py commands around the predicted limits to this file")
    ap.add_argument("--sweep-sypd", type=float, nargs="+", default=[100, 1000])
    ap.add_argument("--sweep-instants", type=int, default=100)
    ap.add_argument("--bench", default="python stream_bench.py")
    ap.add_argument("--calib-boot", type=int, default=1000, help="bootstrap replays for threshold calibration")
    ap.add_argument("--calib-years", type=int, default=10)
    ap.add_argument("--turnaround-h", type=float, default=1.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = params(a)
    rows = []
    for det in ("regional", "fullwin", "kcusum"):
        for gname, ncell, _ in GRIDS:
            for C, cname in CHANNELS:
                for S in a.sypd:
                    D = C * ncell
                    r = emax(det, D, S, a, P, a.ingest == "file")
                    rows.append({"detector": det, "grid": gname, "columns": ncell, "channels": C, "D": D,
                                 "sypd": S, **{k: v for k, v in r.items() if k != "limits"},
                                 **{f"limit_{k}": v for k, v in r["limits"].items()}})
    with open(os.path.join(a.out, "workload_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    # replay / calibration workload (frames do not wait for the model)
    Y = 8760.0 / a.output_hours
    calib = []
    for det in ("regional", "fullwin", "kcusum"):
        for gname, ncell, _ in GRIDS[:2] + GRIDS[5:]:
            D = 13 * ncell
            b = bytes_per_frame(det, 4.0 * D, a.k, a.window, a.nref, a.anomaly)
            frames = a.calib_boot * a.calib_years * Y
            bw = P["beta_node_GBps"][0] * 1e9 * P["eff"][0].get(det, 1.0)
            if det == "regional":   # project once, then replay the reduced stream
                b_red = a.regions * a.k * 4 * (3 * a.block)
                node_s = (a.calib_years * Y * b + frames * b_red) / bw
            else:
                node_s = frames * b / bw
            calib.append({"detector": det, "grid": gname, "frames": frames, "node_hours_one_node": node_s / 3600,
                          "nodes_for_turnaround": math.ceil(node_s / 3600 / a.turnaround_h)})
    with open(os.path.join(a.out, "calibration_replay.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(calib[0].keys()))
        w.writeheader()
        w.writerows(calib)
    json.dump({"parameters": {k: {"value": v[0], "source": v[1]} for k, v in P.items()},
               "settings": vars(a)}, open(os.path.join(a.out, "workload_params.json"), "w"), indent=1)

    # human summary
    lines = ["Workload model summary", "", "Parameters:"]
    lines += [f"  {k}: {v[0]}  ({v[1]})" for k, v in P.items()]
    lines += ["", "Largest ensemble one node can stream in real time (13 channels):"]
    for S in a.sypd:
        lines.append(f"  S = {S:g} SYPD (tau = {86400/(S*Y):.2f} s between output instants)")
        for det in ("regional", "fullwin", "kcusum"):
            parts = []
            for gname, ncell, _ in GRIDS:
                r = next(x for x in rows if x["detector"] == det and x["grid"] == gname and x["channels"] == 13 and x["sypd"] == S)
                parts.append(f"{gname.split()[0]}: {r['E_max']} ({r['binding']})")
            lines.append(f"    {det:9s} " + "; ".join(parts))
    lines += ["", f"Threshold calibration by replay ({a.calib_boot} replays of {a.calib_years} years):"]
    for c in calib:
        lines.append(f"  {c['detector']:9s} {c['grid']:22s} {c['node_hours_one_node']:10.1f} node-hours on one node; "
                     f"{c['nodes_for_turnaround']} nodes for {a.turnaround_h:g} h turnaround")
    txt = "\n".join(lines)
    open(os.path.join(a.out, "workload_summary.txt"), "w").write(txt + "\n")
    print(txt)
    if a.emit_sweep:
        emit_sweep(a, P)
    if a.compare:
        compare(a, P)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 8, "pdf.fonttype": 42})
        fig, axes = plt.subplots(1, len(a.sypd), figsize=(3.45 * len(a.sypd) / 1.6, 1.9), sharey=True)
        for ax, S in zip(np.atleast_1d(axes), a.sypd):
            for det, col in (("regional", "#2471a3"), ("fullwin", "#c0392b"), ("kcusum", "#555555")):
                pts = sorted([(x["columns"], max(x["E_max"], 0.5)) for x in rows
                              if x["detector"] == det and x["channels"] == 13 and x["sypd"] == S])
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", ms=2.5, color=col, label=det)
            ax.axhline(1, color="0.5", lw=0.5, ls=":")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{S:g} SYPD", fontsize=8)
            ax.set_xlabel("Grid columns")
        np.atleast_1d(axes)[0].set_ylabel("Members one node can stream")
        np.atleast_1d(axes)[0].legend(frameon=False, fontsize=6)
        fig.tight_layout(pad=0.3)
        fig.savefig(os.path.join(a.out, "fig_workload_emax.pdf"))
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)


if __name__ == "__main__":
    import numpy as np
    main()
