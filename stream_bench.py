#!/usr/bin/env python3
"""Real-time streaming benchmark on one node.

Definitions used in the paper (see README, "Real-time"):
  * Output instant j arrives at a_j = t0 + j * tau, with
        tau = 86400 / (S * Y)  seconds of wall time,
    S = model throughput in simulated years per day (SYPD) and
    Y = frames per simulated year (1460 at 6-hourly output, noleap calendar).
    Each instant carries E frames, one per ensemble member.
  * Lag of a frame = completion time - arrival time a_j.
  * Service time = completion time - start time (work on that frame only).
  * The detector is real-time with lag bound L if the 99th-percentile lag is
    at most L AND the lag does not grow over the run (fitted slope of
    per-instant maximum lag over the second half, times the number of
    instants in that half, is below L/2).  Default L = tau: a frame is
    finished before the next output instant arrives.
  * Throughput is measured separately with --unpaced (frames always
    available): frames completed per second of wall time.

Detectors (cost models of the candidates, same arithmetic as the real ones):
  regional  frame -> standardized anomaly -> k EOF scores per region ->
            block MMD^2 against a random reference block, CUSUM per region,
            alarm on the maximum over regions (the proposed redesign)
  fullwin   windowed full-frame kernel statistic: each new frame against the
            w frames in the window and N reference frames (O((w+N) D) reads)
  kcusum    Flynn-Yoo pair update on full frames with reference frames drawn
            from DRAM or from a file store (--ref-tier)

Frame sources: dram (frames already in memory), store (padded frame file on
$SCRATCH read with O_DIRECT), netcdf (the EAMv3 files through common.py).
"""
import argparse
import json
import mmap
import multiprocessing as mp
import os
import resource
import time

import numpy as np

PAGE = 4096


def pct(a, qs=(50, 90, 99)):
    a = np.asarray(a)
    return {f"p{q}": float(np.percentile(a, q)) for q in qs} | {"mean": float(a.mean()), "max": float(a.max())}


# --------------------------------------------------------------------------
class Source:
    def __init__(self, a, D, member_ids, rng):
        self.a, self.D = a, D
        self.kind = a.source
        if self.kind == "dram":
            self.pool = rng.standard_normal((a.pool, D), dtype=np.float32) + 1.0
            self.buf = np.empty(D, np.float32)
        elif self.kind == "store":
            self.rec = (D * 4 + PAGE - 1) // PAGE * PAGE
            self.path = os.path.join(a.store_dir, f"stream_store_{D}.bin")
            self.n = os.path.getsize(self.path) // self.rec
            flags = os.O_RDONLY | getattr(os, "O_DIRECT", 0)
            self.fd = os.open(self.path, flags)
            self.mm = mmap.mmap(-1, self.rec)
            self.view = np.frombuffer(self.mm, np.float32, count=D)
        elif self.kind == "netcdf":
            import common as C
            index = C.load_json(a.index)
            vars_ = sorted({v for f in index["files"] if "vars" in f for v in f["vars"]})
            ch = C.resolve_channels(vars_, layers=a.layers)
            self.tl = C.Timeline(index, [v for _, v in ch])
            self.rdr = C.FrameReader(self.tl, ch)

    def get(self, member, j):
        if self.kind == "dram":
            np.copyto(self.buf, self.pool[(member * 7 + j) % len(self.pool)])
            return self.buf
        if self.kind == "store":
            os.preadv(self.fd, [self.mm], ((member * 9973 + j) % self.n) * self.rec)
            return self.view
        g = (j + member * 1460 * 3) % self.tl.n
        return np.nan_to_num(self.rdr.read(np.array([g])).reshape(-1))


class Anomaly:
    def __init__(self, a, D, rng):
        self.clim = None
        if a.clim:
            import common as C
            c = C.FittedClimatology.load(a.clim)
            if c.a.shape[2] == D:
                self.clim = c
        if self.clim is None:
            self.mu = rng.standard_normal((4, D), dtype=np.float32) * 0.1 + 1.0
            self.inv = np.full((4, D), 1.0, np.float32)
        self.z = np.empty(D, np.float32)

    def __call__(self, x, j):
        if self.clim is not None:
            mu, inv = self.clim.mean_sd(np.array([1 + (j // 4) % 365]), np.array([6 * (j % 4)]))
            np.subtract(x, mu[0], out=self.z)
            np.multiply(self.z, inv[0], out=self.z)
        else:
            s = j % 4
            np.subtract(x, self.mu[s], out=self.z)
            np.multiply(self.z, self.inv[s], out=self.z)
        return self.z


# --------------------------------------------------------------------------
class Regional:
    """Projection on per-region EOFs, then block-MMD CUSUM per region."""

    def __init__(self, a, D, nmem, rng):
        self.k, self.B = a.k, a.block
        if a.eofs and os.path.exists(a.eofs):
            z = np.load(a.eofs)
            kmax, lens = int(z["kmax"]), z["lens"]
            offs = np.concatenate([[0], np.cumsum(lens)])
            if offs[-1] == D:
                self.cols = [z["cols"][offs[r]:offs[r + 1]] for r in range(len(lens))]
                self.comps = [z["comps"][offs[r] * kmax:offs[r + 1] * kmax].reshape(kmax, lens[r])[:self.k].copy()
                              for r in range(len(lens))]
        if not hasattr(self, "cols"):
            R = a.regions
            perm = np.arange(D)
            self.cols = np.array_split(perm, R)
            self.comps = [rng.standard_normal((self.k, len(c)), dtype=np.float32) / np.sqrt(len(c)) for c in self.cols]
        self.R = len(self.cols)
        self.ref = rng.standard_normal((a.nref, self.R, self.k)).astype(np.float32)
        self.s2 = np.full(self.R, 2.0 * self.k)                   # median heuristic for unit-variance scores
        self.delta = np.full(self.R, 0.01)
        self.h = 5.0
        self.win = np.zeros((nmem, self.B, self.R, self.k), np.float32)
        self.S = np.zeros((nmem, self.R))
        self.rng = rng

    def bytes_per_member(self):
        return self.win[0].nbytes

    def shared_bytes(self, D):
        return sum(c.nbytes for c in self.comps) + self.ref.nbytes

    def step(self, m, z, j):
        y = np.empty((self.R, self.k), np.float32)
        for r in range(self.R):
            y[r] = self.comps[r] @ z[self.cols[r]]
        self.win[m, j % self.B] = y
        if j + 1 < self.B:
            return False
        X = self.win[m].transpose(1, 0, 2)                         # [R, B, k]
        Y = self.ref[self.rng.integers(0, len(self.ref), self.B)].transpose(1, 0, 2)

        def K(P, Q):
            d = (P * P).sum(-1)[:, :, None] + (Q * Q).sum(-1)[:, None, :] - 2 * np.einsum("rik,rjk->rij", P, Q)
            return np.exp(-np.clip(d, 0, None) / (2 * self.s2[:, None, None]))

        Kxx, Kyy, Kxy = K(X, X), K(Y, Y), K(X, Y)
        B = self.B
        off = lambda M: (M.sum((1, 2)) - np.trace(M, axis1=1, axis2=2)) / (B * (B - 1))
        mmd = off(Kxx) + off(Kyy) - 2 * Kxy.mean((1, 2))
        self.S[m] = np.maximum(0.0, self.S[m] + mmd - self.delta)
        return bool(self.S[m].max() > self.h)


class FullWindow:
    """Windowed full-frame kernel statistic with incremental kernel matrices."""

    def __init__(self, a, D, nmem, rng):
        self.w, self.N = a.window, a.nref
        nref_sets = nmem if a.ref_per_member else 1
        self.ref = [rng.standard_normal((self.N, D), dtype=np.float32) for _ in range(nref_sets)]
        self.refn = [np.einsum("ij,ij->i", r, r) for r in self.ref]
        self.win = np.zeros((nmem, self.w, D), np.float32)
        self.winn = np.zeros((nmem, self.w))
        self.Kwr = np.zeros((nmem, self.w, self.N))
        self.Kww = np.zeros((nmem, self.w, self.w))
        self.s2 = 2.0 * D
        self.krr = 0.5
        self.h = 1.0
        self.per_member = a.ref_per_member

    def step(self, m, z, j):
        R = self.ref[m if self.per_member else 0]
        Rn = self.refn[m if self.per_member else 0]
        zz = float(z @ z)
        kr = np.exp(-np.clip(zz + Rn - 2.0 * (R @ z), 0, None) / (2 * self.s2))
        kw = np.exp(-np.clip(zz + self.winn[m] - 2.0 * (self.win[m] @ z), 0, None) / (2 * self.s2))
        p = j % self.w
        self.win[m, p] = z
        self.winn[m, p] = zz
        self.Kwr[m, p] = kr
        self.Kww[m, p, :] = kw
        self.Kww[m, :, p] = kw
        n = min(j + 1, self.w)
        Kww = self.Kww[m, :n, :n]
        score = (Kww.sum() - np.trace(Kww)) / max(n * (n - 1), 1) + self.krr - 2 * self.Kwr[m, :n].mean()
        return score > self.h


class KCusum:
    """Flynn-Yoo pair update; reference frames from DRAM or a file store."""

    def __init__(self, a, D, nmem, rng):
        self.rng = rng
        self.prev = np.zeros((nmem, D), np.float32)
        self.S = np.zeros(nmem)
        self.s2 = 2.0 * D
        self.tier = a.ref_tier
        if self.tier == "dram":
            self.ref = rng.standard_normal((a.nref, D), dtype=np.float32)
        else:
            self.rec = (D * 4 + PAGE - 1) // PAGE * PAGE
            path = os.path.join(a.store_dir, f"stream_store_{D}.bin")
            self.n = os.path.getsize(path) // self.rec
            self.fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECT", 0))
            self.mm = [mmap.mmap(-1, self.rec) for _ in range(2)]
            self.views = [np.frombuffer(b, np.float32, count=D) for b in self.mm]

    def _ref(self, i):
        if self.tier == "dram":
            return self.ref[self.rng.integers(len(self.ref))]
        os.preadv(self.fd, [self.mm[i]], int(self.rng.integers(self.n)) * self.rec)
        return self.views[i]

    def step(self, m, z, j):
        if j % 2 == 0:
            np.copyto(self.prev[m], z)
            return False
        y1, y2 = self._ref(0), self._ref(1)
        x1, x2 = self.prev[m], z
        k = lambda u, v: np.exp(-float(np.dot(u - v, u - v)) / (2 * self.s2))
        h = k(x1, x2) + k(y1, y2) - k(x1, y2) - k(x2, y1)
        self.S[m] = max(0.0, self.S[m] + h - 1 / 16)
        return self.S[m] > 6


DETECTORS = {"regional": Regional, "fullwin": FullWindow, "kcusum": KCusum}


def predicted_bytes(a, D, nmem):
    F = 4 * D
    base = 3 * F + (a.pool * F if a.source == "dram" else 0) + 8 * F
    if a.detector == "fullwin":
        ref = (nmem if a.ref_per_member else 1) * a.nref * F
        return base + ref + nmem * a.window * F + nmem * a.window * a.nref * 8
    if a.detector == "kcusum":
        return base + (a.nref * F if a.ref_tier == "dram" else 0) + nmem * F
    return base + a.k * F + a.nref * a.regions * a.k * 4


# --------------------------------------------------------------------------
def worker(args):
    a, members, t0, D, seed = args
    rng = np.random.default_rng(seed)
    src = Source(a, D, members, rng)
    anom = Anomaly(a, D, rng)
    det = DETECTORS[a.detector](a, D, len(members), rng)
    J = a.instants
    nrec = J * len(members)
    rec = np.zeros((nrec, 8))
    tau = a.tau
    i = 0
    # warm-up: one frame per member, not recorded
    for mi, m in enumerate(members):
        det.step(mi, anom(src.get(m, 0), 0), 0)
    while time.time() < t0:
        time.sleep(0.001)
    base = time.perf_counter() - (time.time() - t0)   # perf_counter value at t0
    for j in range(J):
        arr = base + (0.0 if a.unpaced else j * tau)
        now = time.perf_counter()
        if now < arr:
            if arr - now > 0.002:
                time.sleep(arr - now - 0.001)
            while time.perf_counter() < arr:
                pass
        for mi, m in enumerate(members):
            s = time.perf_counter()
            x = src.get(m, j + 1)
            t1 = time.perf_counter()
            z = anom(x, j + 1)
            t2 = time.perf_counter()
            det.step(mi, z, j + 1)
            e = time.perf_counter()
            rec[i] = (m, j, arr - base, s - base, e - base, t1 - s, t2 - t1, e - t2)
            i += 1
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return rec, rss


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", choices=list(DETECTORS), default="regional")
    ap.add_argument("--members", type=int, default=1)
    ap.add_argument("--sypd", type=float, default=1.0)
    ap.add_argument("--output-hours", type=float, default=6.0)
    ap.add_argument("--rate", type=float, help="output instants per second (overrides --sypd)")
    ap.add_argument("--instants", type=int, default=200)
    ap.add_argument("--unpaced", action="store_true", help="throughput mode")
    ap.add_argument("--channels", type=int, default=13)
    ap.add_argument("--nlat", type=int, default=180)
    ap.add_argument("--nlon", type=int, default=360)
    ap.add_argument("--grid-scale", type=float, default=1.0, help="multiply nlat and nlon (emulate finer grids)")
    ap.add_argument("--source", choices=["dram", "store", "netcdf"], default="dram")
    ap.add_argument("--pool", type=int, default=8, help="frames kept in memory for --source dram")
    ap.add_argument("--store-dir", default=os.path.join(os.environ.get("SCRATCH", "/tmp"), "memscale_bench"))
    ap.add_argument("--store-frames", type=int, default=500)
    ap.add_argument("--index")
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 4, 7])
    ap.add_argument("--clim", help="climatology.npz (real anomaly cost)")
    ap.add_argument("--eofs", help="eofs.npz (real regional bases)")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--regions", type=int, default=72)
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--nref", type=int, default=1460)
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--ref-per-member", type=int, default=0)
    ap.add_argument("--ref-tier", choices=["dram", "store"], default="dram")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--lag-bound", type=float, help="seconds; default tau")
    ap.add_argument("--mem-fraction", type=float, default=0.85)
    ap.add_argument("--out", default="stream_out")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    nlat, nlon = int(round(a.nlat * a.grid_scale)), int(round(a.nlon * a.grid_scale))
    D = a.channels * nlat * nlon
    if a.source == "netcdf":
        import common as C
        idx = C.load_json(a.index)
        vars_ = sorted({v for f in idx["files"] if "vars" in f for v in f["vars"]})
        ch = C.resolve_channels(vars_, layers=a.layers)
        tl = C.Timeline(idx, [v for _, v in ch])
        rdr = C.FrameReader(tl, ch)
        D = rdr.read(np.array([0])).size
        rdr.close()
    Y = 365.0 * 24.0 / a.output_hours
    a.tau = 1.0 / a.rate if a.rate else 86400.0 / (a.sypd * Y)
    lag_bound = a.lag_bound or a.tau
    pace = "unpaced" if a.unpaced else (f"R{a.rate:g}" if a.rate else f"S{a.sypd:g}")
    tag = a.tag or f"{a.detector}_E{a.members}_{pace}_D{D}_P{a.procs}_{a.source}"
    procs = min(a.procs, a.members)
    groups = [list(g) for g in np.array_split(np.arange(a.members), procs)]
    try:
        import psutil
        avail = psutil.virtual_memory().available
    except ImportError:
        avail = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    need = sum(predicted_bytes(a, D, len(g)) for g in groups)
    summary = {"tag": tag, "detector": a.detector, "members": a.members, "sypd": a.sypd, "D": D,
               "frame_MB": 4 * D / 1e6, "procs": procs, "tau_s": a.tau, "lag_bound_s": lag_bound,
               "arrival_rate_frames_per_s": a.members / a.tau, "unpaced": a.unpaced,
               "predicted_memory_GB": need / 1e9, "available_memory_GB": avail / 1e9,
               "config": {k: v for k, v in vars(a).items()}}
    if need > a.mem_fraction * avail:
        summary["status"] = "capacity_exceeded_predicted"
        print(json.dumps({k: summary[k] for k in ("tag", "status", "predicted_memory_GB", "available_memory_GB")}))
        with open(os.path.join(a.out, f"{tag}.json"), "w") as f:
            json.dump(summary, f, indent=1)
        return
    if a.source == "store" or (a.detector == "kcusum" and a.ref_tier == "store"):
        os.makedirs(a.store_dir, exist_ok=True)
        path = os.path.join(a.store_dir, f"stream_store_{D}.bin")
        rec = (D * 4 + PAGE - 1) // PAGE * PAGE
        if not (os.path.exists(path) and os.path.getsize(path) == a.store_frames * rec):
            rng = np.random.default_rng(1)
            with open(path, "wb") as f:
                buf = bytearray(rec)
                for _ in range(a.store_frames):
                    buf[:4 * D] = rng.standard_normal(D, dtype=np.float32).tobytes()
                    f.write(buf)
    t0 = time.time() + 2.0 + 0.5 * procs
    ctx = mp.get_context("fork")
    with ctx.Pool(procs) as pool:
        res = pool.map(worker, [(a, g, t0, D, 100 + i) for i, g in enumerate(groups)])
    rec = np.concatenate([r[0] for r in res])
    rss = sum(r[1] for r in res)
    arr, start, end = rec[:, 2], rec[:, 3], rec[:, 4]
    service = end - start
    lag = end - arr
    J = a.instants
    inst = rec[:, 1].astype(int)
    maxlag = np.array([lag[inst == j].max() for j in range(J)])
    half = np.arange(J // 2, J)
    slope = float(np.polyfit(half, maxlag[half], 1)[0]) if len(half) > 2 else 0.0
    growth = slope * len(half)
    wall = end.max() - arr.min()
    summary.update({
        "status": "ok", "frames": int(len(rec)), "wall_s": float(wall),
        "service_s": pct(service, (50, 99)),
        "stage_mean_s": {"ingest": float(rec[:, 5].mean()), "anomaly": float(rec[:, 6].mean()),
                         "detect": float(rec[:, 7].mean())},
        "utilization": float(service.sum() / procs / wall),
        "peak_rss_GB": rss / 1e9,
    })
    if a.unpaced:   # throughput only: frames are always waiting, so lag is not meaningful
        summary["throughput_frames_per_s"] = float(len(rec) / wall)
        summary["throughput_GB_per_s"] = float(len(rec) * 4 * D / wall / 1e9)
    else:           # latency only: completion rate equals the arrival rate when keeping up
        summary["lag_s"] = pct(lag, (50, 90, 99))
        summary["lag_growth_over_second_half_s"] = growth
        summary["completed_frames_per_s"] = float(len(rec) / wall)
    if not a.unpaced:
        ok = summary["lag_s"]["p99"] <= lag_bound and growth < 0.5 * lag_bound
        summary["real_time"] = bool(ok)
        summary["headroom"] = float(a.tau / max(summary["service_s"]["mean"] * a.members / procs, 1e-12))
    np.savez_compressed(os.path.join(a.out, f"{tag}_frames.npz"), rec=rec)
    with open(os.path.join(a.out, f"{tag}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    keys = ["tag", "status", "throughput_frames_per_s", "service_s", "lag_s", "real_time", "headroom", "peak_rss_GB"]
    print(json.dumps({k: summary.get(k) for k in keys}))


if __name__ == "__main__":
    main()
