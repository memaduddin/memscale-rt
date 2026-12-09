#!/usr/bin/env python3
"""Memory against all-flash storage for E3SM-sized frames (the comparison the
the paper argues).

Tiers (pick with --tiers):
  dram     frames in this process's memory; a "read" copies one frame
  shm      frame store in /dev/shm (memory-backed file system, kernel copy path)
  scratch  frame store on $SCRATCH (Perlmutter all-flash Lustre), O_DIRECT so
           the page cache cannot hide the device
  cfs      frame store in a writable CFS directory (optional), O_DIRECT
  netcdf   the real EAMv3 NetCDF files on CFS, through the same reader the
           analysis uses (needs --index); frames are sampled without
           replacement so each read is a first touch
  *_warm   buffered reads after the store has been read once (page cache)

Access patterns: seq (streaming ingest) and rand (reference-store draws).
Concurrency: --threads 1 4 16 64 (independent readers).
Detector step: --kcusum-steps runs the KCUSUM pair update with its two
reference frames fetched from each tier, so the difference shows up as
per-step latency of the detector rather than raw device numbers.

Outputs: storage.csv (one row per test) and storage.json (summary).
Latency is per read (time from request to data in the buffer); throughput is
bytes delivered divided by wall time; they are reported separately.
"""
import argparse
import csv
import json
import mmap
import multiprocessing as mp
import os
import threading
import time

import numpy as np

PAGE = 4096


def padded(nbytes):
    return (nbytes + PAGE - 1) // PAGE * PAGE


def pct(a):
    a = np.asarray(a)
    return {"p50_us": float(np.percentile(a, 50)), "p90_us": float(np.percentile(a, 90)),
            "p99_us": float(np.percentile(a, 99)), "p999_us": float(np.percentile(a, 99.9)),
            "mean_us": float(a.mean()), "max_us": float(a.max())}


def make_store(path, nframes, rec, frame_bytes, rng):
    """Write nframes padded records of random float32 data."""
    with open(path, "wb") as f:
        buf = bytearray(rec)
        for i in range(nframes):
            buf[:frame_bytes] = rng.standard_normal(frame_bytes // 4, dtype=np.float32).tobytes()
            f.write(buf)
        f.flush()
        os.fsync(f.fileno())


def run_file_reads(path, rec, idx, threads, direct):
    flags = os.O_RDONLY | (os.O_DIRECT if direct and hasattr(os, "O_DIRECT") else 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        if not direct:
            raise
        return None  # O_DIRECT not supported here
    lat = np.empty(len(idx))
    parts = np.array_split(np.arange(len(idx)), threads)

    def worker(p):
        buf = mmap.mmap(-1, rec)  # page-aligned
        for k in p:
            t0 = time.perf_counter_ns()
            n = os.preadv(fd, [buf], int(idx[k]) * rec)
            lat[k] = (time.perf_counter_ns() - t0) / 1e3
            if n != rec:
                raise IOError(f"short read {n} of {rec}")
        buf.close()

    try:
        worker(parts[0][:min(8, len(parts[0]))])  # warm the code path, not the data
    except OSError:
        os.close(fd)
        return None
    ths = [threading.Thread(target=worker, args=(p,)) for p in parts]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = time.perf_counter() - t0
    os.close(fd)
    return lat, wall


def run_dram_reads(store, idx, threads):
    lat = np.empty(len(idx))
    parts = np.array_split(np.arange(len(idx)), threads)

    def worker(p):
        buf = np.empty(store.shape[1], store.dtype)
        for k in p:
            t0 = time.perf_counter_ns()
            np.copyto(buf, store[idx[k]])
            lat[k] = (time.perf_counter_ns() - t0) / 1e3

    ths = [threading.Thread(target=worker, args=(p,)) for p in parts]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    return lat, time.perf_counter() - t0


def _netcdf_worker(args):
    tl, ch, gidx, bar = args
    import common as C
    rdr = C.FrameReader(tl, ch)
    lat = np.empty(len(gidx))
    nbytes = 0
    bar.wait()
    t_start = time.time()
    for k in range(len(gidx)):
        t0 = time.perf_counter_ns()
        arr = rdr.read(gidx[k:k + 1])
        lat[k] = (time.perf_counter_ns() - t0) / 1e3
        nbytes = arr.nbytes
    t_end = time.time()
    rdr.close()
    return lat, t_start, t_end, nbytes


def kcusum_steps(fetch, D, steps, rng, nframes):
    """Flynn-Yoo pair update with reference frames fetched by fetch(i)."""
    D = fetch(0).size                     # frame size of this tier
    x1 = rng.standard_normal(D, dtype=np.float32)
    x2 = rng.standard_normal(D, dtype=np.float32)
    s2 = float(2 * D)  # median-heuristic scale for standardized frames
    lat, fetch_t = np.empty(steps), np.empty(steps)
    Z = 0.0
    for s in range(steps):
        t0 = time.perf_counter_ns()
        y1 = fetch(int(rng.integers(nframes)))
        y2 = fetch(int(rng.integers(nframes)))
        t1 = time.perf_counter_ns()
        k = lambda a, b: np.exp(-float(np.dot(a - b, a - b)) / (2 * s2))
        h = k(x1, x2) + k(y1, y2) - k(x1, y2) - k(x2, y1)
        Z = max(0.0, Z + h - 1 / 16)
        lat[s] = (time.perf_counter_ns() - t0) / 1e3
        fetch_t[s] = (t1 - t0) / 1e3
    return lat, fetch_t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiers", nargs="+", default=["dram", "shm", "scratch", "netcdf"])
    ap.add_argument("--shm-dir", default=f"/dev/shm/{os.environ.get('USER', 'u')}_bench")
    ap.add_argument("--scratch-dir", default=os.path.join(os.environ.get("SCRATCH", "/tmp"), "memscale_bench"))
    ap.add_argument("--cfs-dir", help="writable CFS directory for the cfs tier")
    ap.add_argument("--index", help="index.json from inventory.py (netcdf tier)")
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 4, 7])
    ap.add_argument("--frame-bytes", type=int, default=13 * 180 * 360 * 4)
    ap.add_argument("--nframes", type=int, default=1000, help="frames in each store")
    ap.add_argument("--reads", type=int, default=2000, help="reads per test")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--patterns", nargs="+", default=["seq", "rand"])
    ap.add_argument("--warm", type=int, default=1, help="also run buffered warm-cache tests")
    ap.add_argument("--kcusum-steps", type=int, default=500)
    ap.add_argument("--out", default="storage_out")
    ap.add_argument("--keep", action="store_true", help="keep store files")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    fb = args.frame_bytes
    rec = padded(fb)
    D = fb // 4
    rows, summary = [], {"frame_bytes": fb, "record_bytes": rec, "nframes": args.nframes,
                         "store_GB": args.nframes * rec / 1e9, "tests": [], "kcusum": {}}

    def idx_for(pattern, n, nframes):
        if pattern == "seq":
            start = int(rng.integers(nframes))
            return (start + np.arange(n)) % nframes
        return rng.integers(0, nframes, size=n)

    def record(tier, pattern, threads, direct, lat, wall, n, fbytes=None):
        fbytes = fbytes or fb
        row = {"tier": tier, "pattern": pattern, "threads": threads, "direct": direct, "reads": n,
               "frame_bytes": fbytes,
               **pct(lat), "wall_s": wall, "frames_per_s": n / wall, "GB_per_s": n * fbytes / wall / 1e9}
        rows.append(row)
        summary["tests"].append(row)
        print(f"{tier:>12} {pattern:>4} T={threads:<3} p50={row['p50_us']:9.1f}us "
              f"p99={row['p99_us']:9.1f}us  {row['frames_per_s']:9.1f} frames/s {row['GB_per_s']:7.2f} GB/s", flush=True)

    stores = {}
    for tier in args.tiers:
        if tier == "dram":
            t0 = time.time()
            store = rng.standard_normal((args.nframes, D), dtype=np.float32)
            print(f"dram store {store.nbytes/1e9:.2f} GB in {time.time()-t0:.0f}s")
            for pat in args.patterns:
                for T in args.threads:
                    idx = idx_for(pat, args.reads, args.nframes)
                    lat, wall = run_dram_reads(store, idx, T)
                    record("dram", pat, T, False, lat, wall, len(idx))
            stores["dram"] = store
        elif tier in ("shm", "scratch", "cfs"):
            d = {"shm": args.shm_dir, "scratch": args.scratch_dir, "cfs": args.cfs_dir}[tier]
            if not d:
                print(f"skip {tier}: no directory given")
                continue
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f"framestore_{fb}.bin")
            t0 = time.time()
            if not (os.path.exists(path) and os.path.getsize(path) == args.nframes * rec):
                make_store(path, args.nframes, rec, fb, rng)
            print(f"{tier} store {path} ready in {time.time()-t0:.0f}s")
            stores[tier] = path
            for pat in args.patterns:
                for T in args.threads:
                    idx = idx_for(pat, args.reads, args.nframes)
                    r = run_file_reads(path, rec, idx, T, direct=True)
                    if r is None:
                        r = run_file_reads(path, rec, idx, T, direct=False)
                        record(tier + "_buffered", pat, T, False, *r, len(idx))
                    else:
                        record(tier, pat, T, True, *r, len(idx))
            if args.warm:
                run_file_reads(path, rec, np.arange(args.nframes), 16, direct=False)  # fill cache
                for T in args.threads:
                    idx = idx_for("rand", args.reads, args.nframes)
                    record(tier + "_warm", "rand", T, False, *run_file_reads(path, rec, idx, T, False), len(idx))
        elif tier == "netcdf":
            if not args.index:
                print("skip netcdf: --index not given")
                continue
            import common as C
            index = C.load_json(args.index)
            all_vars = sorted({v for f in index["files"] if "vars" in f for v in f["vars"]})
            ch = C.resolve_channels(all_vars, layers=args.layers)
            tl = C.Timeline(index, [v for _, v in ch])
            perm = rng.permutation(tl.n)
            used = 0
            for pat in args.patterns:
                for T in args.threads:
                    n = min(args.reads // 4, tl.n - used)
                    if n <= 0:
                        break
                    if pat == "seq":
                        g0 = int(perm[used]) if tl.n > n else 0
                        gidx = (g0 + np.arange(n)) % tl.n
                    else:
                        gidx = perm[used:used + n]
                    used += n
                    # netCDF-C/HDF5 is not thread-safe: use processes, not threads
                    parts = np.array_split(gidx, T)
                    ctx = mp.get_context("fork")
                    with ctx.Manager() as m:
                        bar = m.Barrier(T)
                        with ctx.Pool(T) as pool:
                            res = pool.map(_netcdf_worker, [(tl, ch, p, bar) for p in parts])
                    lat = np.concatenate([r[0] for r in res])
                    wall = max(r[2] for r in res) - min(r[1] for r in res)
                    nc_frame_bytes = res[0][3]
                    record("netcdf_cfs", pat, T, False, lat, wall, n, fbytes=nc_frame_bytes)
            stores["netcdf"] = (tl, ch)

    # KCUSUM pair update with reference frames fetched from each tier
    if args.kcusum_steps:
        for tier, st in stores.items():
            if tier == "dram":
                fetch = lambda i, st=st: st[i]
            elif tier == "netcdf":
                import common as C
                tl, ch = st
                rdr = C.FrameReader(tl, ch)
                fetch = lambda i, rdr=rdr, n=tl.n: rdr.read(np.array([i % n])).reshape(-1)
            else:
                flags = os.O_RDONLY | (os.O_DIRECT if tier != "shm" else 0)
                try:
                    fd = os.open(st, flags)
                except OSError:
                    fd = os.open(st, os.O_RDONLY)
                buf = mmap.mmap(-1, rec)
                view = np.frombuffer(buf, dtype=np.float32, count=D)

                def fetch(i, fd=fd, buf=buf, view=view):
                    os.preadv(fd, [buf], i * rec)
                    return view.copy()
            nfr = args.nframes if tier != "netcdf" else st[0].n
            steps = args.kcusum_steps if tier != "netcdf" else max(20, args.kcusum_steps // 10)
            lat, ft = kcusum_steps(fetch, D, steps, rng, nfr)
            summary["kcusum"][tier] = {"steps": steps, "step_latency": pct(lat), "fetch_latency": pct(ft),
                                       "steps_per_s": float(1e6 / lat.mean())}
            print(f"kcusum step with reference store in {tier:>8}: p50 {np.percentile(lat,50):9.1f}us "
                  f"p99 {np.percentile(lat,99):9.1f}us (fetch p50 {np.percentile(ft,50):9.1f}us)", flush=True)

    with open(os.path.join(args.out, "storage.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "storage.json"), "w") as f:
        json.dump(summary, f, indent=1)
    if not args.keep:
        for tier, st in stores.items():
            if isinstance(st, str) and os.path.exists(st):
                os.remove(st)
    print("wrote", os.path.join(args.out, "storage.csv"))


if __name__ == "__main__":
    main()
