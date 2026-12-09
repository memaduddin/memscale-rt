#!/usr/bin/env python3
"""Measure the node parameters the workload model needs.

* cores, memory, CPU model
* aggregate memory bandwidth with P concurrent processes (read-only dot
  product and copy), for P = 1, 2, 4, ... up to the core count
* single-process matrix-vector throughput (the inner loop of kernel distances)

Writes node.json.  Run on an otherwise idle node (exclusive allocation).
"""
import argparse
import json
import multiprocessing as mp
import os
import platform
import socket
import time

import numpy as np


def meminfo_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return None


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _bw_worker(args):
    n, reps, barrier, kind = args
    os.environ["OMP_NUM_THREADS"] = "1"
    a = np.ones(n)
    b = np.full(n, 2.0)
    barrier.wait()
    t0 = time.perf_counter()
    for _ in range(reps):
        if kind == "read":
            float(a @ b)              # reads 2 arrays
        else:
            np.copyto(a, b)           # reads 1, writes 1
    dt = time.perf_counter() - t0
    return 2 * n * 8 * reps, dt


def bandwidth(nproc, n, reps, kind):
    ctx = mp.get_context("fork")
    with ctx.Manager() as m:
        bar = m.Barrier(nproc)
        with ctx.Pool(nproc) as pool:
            res = pool.map(_bw_worker, [(n, reps, bar, kind)] * nproc)
    tot = sum(r[0] for r in res)
    wall = max(r[1] for r in res)
    return tot / wall / 1e9


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="node.json")
    ap.add_argument("--array-mb", type=float, default=256.0, help="per-array size per process")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--max-procs", type=int, default=os.cpu_count())
    args = ap.parse_args()
    n = int(args.array_mb * 1e6 / 8)
    cores = os.cpu_count()
    res = {"host": socket.gethostname(), "cpu_model": cpu_model(), "logical_cpus": cores,
           "mem_total_GiB": meminfo_gb(), "numpy": np.__version__, "bandwidth_GBps": {}}
    p = 1
    while p <= min(args.max_procs, cores):
        res["bandwidth_GBps"][p] = {"read": bandwidth(p, n, args.reps, "read"),
                                    "copy": bandwidth(p, n, args.reps, "copy")}
        print(p, res["bandwidth_GBps"][p], flush=True)
        p *= 2
    best = max(v["read"] for v in res["bandwidth_GBps"].values())
    res["read_bandwidth_node_GBps"] = best
    res["read_bandwidth_one_core_GBps"] = res["bandwidth_GBps"][1]["read"]
    # matrix-vector: N reference frames of D float32 times one frame
    D, N = 842_400, 256
    X = np.random.default_rng(0).standard_normal((N, D), dtype=np.float32)
    z = np.ones(D, np.float32)
    X @ z
    t0 = time.perf_counter()
    for _ in range(5):
        X @ z
    dt = (time.perf_counter() - t0) / 5
    res["gemv_one_process"] = {"D": D, "N": N, "seconds": dt, "GBps": X.nbytes / dt / 1e9}
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
