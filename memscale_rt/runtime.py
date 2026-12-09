"""MemScale runtime for E3SM change-point detection.

It implements the three MemScale design decisions with MPI processes instead of
Spark executors and an Ignite tier:

  1. Storage-tier substitution.  Frames are served from the fastest tier available
     (NetCDF archive, a staged file on flash scratch, or reader memory); the tier is a
     run-time choice, so its effect on lag can be measured.
  2. Stateful in-memory processing.  Each owner keeps its regions' reference stores,
     climatology slices and KCUSUM statistics resident (DRAM or GPU HBM) for the whole
     run; only frames move.  Checkpoints hold the small statistics; the stores are
     derived state and are rebuilt from the source after a failure (as Spark rebuilds
     lost partitions from lineage).
  3. Storage-aware partitioning.  Regions (with optional halos) are assigned to owners
     so that every owner holds about the same number of values; readers send each owner
     only its slices (one Alltoallv per output instant).

Per output instant j (one frame per ensemble member):
  read (readers) -> pack and Alltoallv -> standardize at owners -> on odd j: KCUSUM update
  for every member and unit -> combine: Allreduce SUM (global partial distances) and
  Allreduce MAX (largest statistic per member and detector, stage times) -> alarm decision.

Virtual mode (one process holding V region blocks) measures each block's work separately
and models the parallel service time and the queueing lag; results are labelled "modeled".
"""
import json
import os
import time

import numpy as np

from . import calibrate as CAL
from . import metrics as M
from .comm import CommModel
from .detector import DETECTORS, RegionBlock, draws, get_xp, kernel_h, sync, to_host
from .layout import assign_regions, build_layout
from .sources import make_source

REGIONAL = ("regional_full", "regional_means")
GLOBAL = ("global_full", "global_means")
KEY = {"regional_full": "rf", "regional_means": "rm"}


def log(comm, msg):
    if comm.rank == 0:
        print(f"[memscale_rt {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Runtime:
    def __init__(self, cfg, comm, mode="run"):
        self.t_start = time.perf_counter()
        self.cfg, self.comm, self.mode = cfg, comm, mode
        for d in cfg.detectors:
            if d not in DETECTORS:
                raise SystemExit(f"unknown detector {d}; choose from {DETECTORS}")
        self.dets = list(cfg.detectors)
        self.rdets = [d for d in self.dets if d in REGIONAL]
        self.gdets = [d for d in self.dets if d in GLOBAL]
        self.xp = get_xp(cfg.device)
        if cfg.device == "gpu":
            ndev = self.xp.cuda.runtime.getDeviceCount()
            self.xp.cuda.Device(getattr(comm, "local_rank", 0) % ndev).use()
        self.src = make_source(cfg)
        self.C = self.src.nchan
        # readers never outnumber the simulations: a reader with no simulation to serve would
        # have nothing to preload and would leave the others waiting in the first collective
        self.k = max(1, min(cfg.readers, comm.size, cfg.members))
        self.preloaded = 0
        if hasattr(self.src, "preload") and comm.rank < self.k:
            # memory tier: each reader holds the frames of the members it serves
            mine = range(comm.rank, cfg.members, self.k)
            self.preloaded = self.src.preload(self.src.rows_for(mine, cfg.warmup + cfg.instants))
        self.layout = build_layout(self.src.lat, self.src.lon, self.C, cfg.region_deg, cfg.halo)
        self.V = max(1, cfg.virtual_ranks)
        self.virtual = (not comm.is_mpi) and self.V > 1
        self.nparts = comm.size * self.V
        if self.layout.R < self.nparts:
            raise SystemExit(f"{self.layout.R} regions cannot fill {self.nparts} partitions; "
                             f"use a smaller --region-deg")
        self.parts = assign_regions(self.layout, self.nparts)
        mine = self.parts[comm.rank * self.V:(comm.rank + 1) * self.V]
        self.blocks = [RegionBlock(self.layout, rids, self.xp, self.src.clim, cfg.members, self.dets)
                       for rids in mine]
        self.rids_local = np.concatenate([b.rids for b in self.blocks])
        self.proc_idx = []
        for p in range(comm.size):
            ids = [self.layout.regions[r].idx for part in self.parts[p * self.V:(p + 1) * self.V]
                   for r in part]
            self.proc_idx.append(np.concatenate(ids))
        offs = np.cumsum([0] + [b.Vo for b in self.blocks])
        self.block_slices = [slice(int(offs[i]), int(offs[i + 1])) for i in range(len(self.blocks))]
        # injected shifts on real data (staged or archive): added to the standardized values, so the
        # shift is in units of the climatological standard deviation, as in the detection replay.
        # The synthetic source injects them itself (its values are already unit-variance).
        self.inj = []
        if cfg.inject and cfg.source != "synthetic":
            lat2 = np.repeat(np.asarray(self.src.lat, "f8")[:, None], len(self.src.lon), 1)
            lon2 = np.repeat(np.mod(np.asarray(self.src.lon, "f8"), 360.0)[None, :], len(self.src.lat), 0)
            for spec in cfg.inject:
                lo, hi = spec["lon"][0] % 360.0, spec["lon"][1] % 360.0
                inlon = (lon2 >= lo) & (lon2 < hi) if lo < hi else (lon2 >= lo) | (lon2 < hi)
                cell = ((lat2 >= spec["lat"][0]) & (lat2 < spec["lat"][1]) & inlon).ravel()
                flat = np.tile(cell, self.C)
                masks = [self.xp.asarray(flat[b.idx].astype("f4")) for b in self.blocks]
                self.inj.append((spec, masks))
            log(comm, f"injection on real data: {len(self.inj)} shift(s); "
                      f"{int(cell.sum())} grid cells in the last box")
        self.kv = max(1, min(cfg.readers, self.V))                 # virtual readers (modeling)
        self.E, self.m = cfg.members, cfg.ref_pairs
        self.out = os.path.join(cfg.out, cfg.tag)
        if comm.rank == 0:
            os.makedirs(self.out, exist_ok=True)
        comm.barrier()
        self.model = CommModel(self.V, cfg.virtual_ranks_per_node) if self.virtual else None
        self.total_values = int(sum(len(r.idx) for r in self.layout.regions))
        if self.preloaded:
            log(comm, f"memory tier: {self.preloaded / 1e9:.2f} GB of staged frames preloaded per reader")
        log(comm, f"layout: {self.layout.R} regions of {cfg.region_deg} deg, halo {cfg.halo}, "
                  f"D={self.layout.D}, values held {self.total_values} "
                  f"({self.total_values / self.layout.D:.3f} x D); {self.nparts} partitions over "
                  f"{comm.size} process(es){' (virtual)' if self.virtual else ''}; device {cfg.device}")

    # ------------------------------------------------------------------ data movement
    def _items_of(self, n, r):
        return list(range(r, n, self.k)) if r < self.k else []

    def exchange(self, n, fetch):
        """Readers fetch items (reader r takes items r, r+k, ...) and send each process its
        values.  Returns (n, values of this process) float32, stage times, per-item read times."""
        comm = self.comm
        mine = self._items_of(n, comm.rank)
        t0 = comm.wtime()
        frames, item_t = [], []
        for i in mine:
            ti = comm.wtime()
            frames.append(np.asarray(fetch(i), dtype="f4"))
            item_t.append(comm.wtime() - ti)
        t1 = comm.wtime()
        if mine:
            X = np.stack(frames)
            send = np.concatenate([X[:, idx].ravel() for idx in self.proc_idx])
        else:
            send = np.empty(0, "f4")
        scounts = [len(mine) * len(idx) for idx in self.proc_idx]
        tw = comm.wtime()
        if self.cfg.profile_barriers:
            comm.barrier()
        t2 = comm.wtime()
        Vo = len(self.proc_idx[comm.rank])
        rcounts = [len(self._items_of(n, r)) * Vo for r in range(comm.size)]
        recv = comm.alltoallv(send, scounts, rcounts)
        out = np.empty((n, Vo), "f4")
        off = 0
        for r in range(comm.size):
            its = self._items_of(n, r)
            c = len(its) * Vo
            if c:
                out[its] = recv[off:off + c].reshape(len(its), Vo)
            off += c
        t3 = comm.wtime()
        return out, (t1 - t0, tw - t1, t2 - tw, t3 - t2), item_t

    def to_blocks(self, X, cal, instant=None):
        doys = np.array([c[0] for c in cal])
        hours = np.array([c[1] for c in cal])
        zps, tb = [], []
        for bi, (b, sl) in enumerate(zip(self.blocks, self.block_slices)):
            t = time.perf_counter()
            z = b.standardize(X[:, sl], doys, hours)
            if instant is not None:
                for spec, masks in self.inj:
                    if instant < spec["start"]:
                        continue
                    who = spec.get("member")
                    rows = range(z.shape[0]) if who is None else [who] if who < z.shape[0] else []
                    for e in rows:
                        z[e] += np.float32(spec["shift"]) * masks[bi]
            zp = b.pad(z)
            sync(self.xp)
            tb.append(time.perf_counter() - t)
            zps.append(zp)
        return zps, tb

    # ------------------------------------------------------------------ reference stores
    def build_store(self):
        t0 = time.perf_counter()
        P = self.src.pool_size()
        self.P = P
        for b in self.blocks:
            b.alloc_store(P)
        gpart = np.zeros((P, self.C))
        bs = max(self.k, self.cfg.pool_batch)
        for i0 in range(0, P, bs):
            n = min(bs, P - i0)
            X, _, _ = self.exchange(n, lambda i: self.src.get_pool(i0 + i))
            cal = [self.src.pool_calendar(i0 + i) for i in range(n)]
            doys = np.array([c[0] for c in cal])
            hours = np.array([c[1] for c in cal])
            for b, sl in zip(self.blocks, self.block_slices):
                z = b.standardize(X[:, sl], doys, hours)
                gpart[i0:i0 + n] += to_host(self.xp, b.add_pool(i0, z))
        self.gpool = self.comm.allreduce_sum(gpart)
        sync(self.xp)
        self.t_store = time.perf_counter() - t0
        log(self.comm, f"reference stores: {P} frames in {self.t_store:.1f}s; "
                       f"{sum(b.nbytes() for b in self.blocks) / 1e9:.3f} GB resident on rank 0")

    def bandwidths(self, npairs):
        """Median-heuristic sigma^2 for every unit of every detector (identical on all ranks)."""
        rng = np.random.default_rng([self.cfg.seed, 5])
        i = rng.integers(0, self.P, npairs)
        j = rng.integers(0, self.P, npairs)
        keep = i != j
        i, j = i[keep], j[keep]
        n = len(i)
        core = np.zeros(n)
        rf, rm = [], []
        for b in self.blocks:
            fl, ml = [], []
            for c0 in range(0, n, 32):
                f, mm, cc = b.pool_pair_distances(i[c0:c0 + 32], j[c0:c0 + 32])
                fl.append(to_host(self.xp, f))
                ml.append(to_host(self.xp, mm))
                core[c0:c0 + 32] += to_host(self.xp, cc)
            rf.append(np.median(np.concatenate(fl), 0))
            rm.append(np.median(np.concatenate(ml), 0))
        core = self.comm.allreduce_sum(core)
        local = (self.rids_local, np.concatenate(rf), np.concatenate(rm))
        sig = {"regional_full": np.empty(self.layout.R), "regional_means": np.empty(self.layout.R)}
        for rids, a, c in self.comm.allgather(local):
            sig["regional_full"][rids] = a
            sig["regional_means"][rids] = c
        sig["global_full"] = np.array([np.median(core)])
        sig["global_means"] = np.array([np.median(((self.gpool[i] - self.gpool[j]) ** 2).sum(-1))])
        return sig

    def signature(self):
        c = self.cfg
        return {"R": self.layout.R, "D": self.layout.D, "region_deg": c.region_deg, "halo": c.halo,
                "P": self.P, "seed": c.seed, "source": c.source}

    def set_params(self, params, kappa):
        xp = self.xp
        self.kappa = kappa
        self.H = np.array([float(params[d]["H"]) for d in self.dets])
        for b in self.blocks:
            b.par = {d: {k: xp.asarray(np.asarray(params[d][k], "f8")[b.rids]) for k in ("sigma2", "mu0", "sd0")}
                     for d in self.rdets}
        self.gpar = {d: {k: float(np.asarray(params[d][k]).ravel()[0]) for k in ("sigma2", "mu0", "sd0")}
                     for d in self.gdets}

    def global_h(self, gsum, y1, y2):
        m, C = self.m, self.C
        out = {}
        if "global_full" in self.gdets:
            out["global_full"] = kernel_h(np, gsum[:, 0:1], gsum[:, None, 1:1 + m], gsum[:, None, 1 + m:1 + 2 * m],
                                          gsum[:, None, 1 + 2 * m:1 + 3 * m], self.gpar["global_full"]["sigma2"])[:, 0]
        if "global_means" in self.gdets:
            ga, gb = gsum[:, 1 + 3 * m:1 + 3 * m + C], gsum[:, 1 + 3 * m + C:]
            g1, g2 = self.gpool[y1], self.gpool[y2]                 # (E, m, C)
            sq = lambda d: (d ** 2).sum(-1)
            out["global_means"] = kernel_h(np, sq(ga - gb)[:, None], sq(g1 - g2)[:, None], sq(ga[:, None] - g2)[:, None],
                                           sq(gb[:, None] - g1)[:, None], self.gpar["global_means"]["sigma2"])[:, 0]
        return out

    # ------------------------------------------------------------------ checkpoints
    def _ckpt_dir(self):
        return os.path.join(self.out, "ckpt")

    def checkpoint(self, j, st):
        d = self._ckpt_dir()
        os.makedirs(d, exist_ok=True)
        arrs = {"instant": j, "nparts": self.nparts, "R": self.layout.R}
        for bi, b in enumerate(self.blocks):
            for det in self.rdets:
                arrs[f"Z_{bi}_{det}"] = to_host(self.xp, b.Z[det])
        for det in self.gdets:
            arrs[f"gZ_{det}"] = self.gZ[det]
        for det, lst in st["incr"].items():
            if lst:
                arrs[f"incr_{det}"] = np.stack(lst)
        if self.comm.rank == 0:
            arrs["rows"] = np.array(st["rows"], "f8")
            arrs["ztrace"] = np.array(st["ztrace"], "f8")
            arrs["alarms"] = json.dumps(st["alarms"])
        path = os.path.join(d, f"rank{self.comm.rank:05d}.npz")
        with open(path + ".tmp", "wb") as f:
            np.savez(f, **arrs)
        os.replace(path + ".tmp", path)
        self.comm.barrier()
        if self.comm.rank == 0:
            with open(os.path.join(d, "latest.json"), "w") as f:
                json.dump({"instant": j, "nparts": self.nparts}, f)

    def restore(self, d):
        with open(os.path.join(d, "latest.json")) as f:
            meta = json.load(f)
        if meta["nparts"] != self.nparts:
            raise SystemExit("checkpoint was written with a different number of partitions")
        z = np.load(os.path.join(d, f"rank{self.comm.rank:05d}.npz"), allow_pickle=False)
        for bi, b in enumerate(self.blocks):
            for det in self.rdets:
                b.Z[det] = self.xp.asarray(z[f"Z_{bi}_{det}"])
        for det in self.gdets:
            self.gZ[det] = np.array(z[f"gZ_{det}"])
        st = {"incr": {det: (list(z[f"incr_{det}"]) if f"incr_{det}" in z.files else []) for det in self.dets},
              "rows": [], "ztrace": [], "alarms": []}
        if self.comm.rank == 0:
            st["rows"] = [list(r) for r in z["rows"]]
            st["ztrace"] = list(z["ztrace"])
            st["alarms"] = json.loads(str(z["alarms"]))
        return int(meta["instant"]) + 1, st

    # ------------------------------------------------------------------ main loop
    def _wait(self, a):
        while True:
            r = a - self.comm.wtime()
            if r <= 0:
                return
            time.sleep(r - 0.0005 if r > 0.002 else 0)

    def run(self, record=False):
        cfg, comm, xp = self.cfg, self.comm, self.xp
        E, m, C = self.E, self.m, self.C
        nd = len(self.dets)
        N = cfg.warmup + cfg.instants
        self.gZ = {d: np.zeros(E) for d in self.gdets}
        st = {"incr": {d: [] for d in self.dets}, "rows": [], "ztrace": [], "alarms": []}
        j0 = 0
        if cfg.resume:
            j0, st = self.restore(cfg.resume)
            log(comm, f"resumed after instant {j0 - 1}; setup (layout + stores) took "
                      f"{time.perf_counter() - self.t_start:.1f}s")
        tau = cfg.tau()
        paced = cfg.paced and not self.virtual
        comm.barrier()
        t0 = comm.wtime() + (0.05 if paced else 0.0)
        n_gp = 1 + 3 * m + 2 * C
        frame_bytes_busiest = int(np.ceil(E / self.kv)) * self.total_values * 4
        log(comm, f"{'calibration' if record else 'run'}: instants {j0}..{N - 1}, members {E}, "
                  f"tau {tau:.4g}s ({'paced' if paced else 'unpaced'}), readers {self.k}")
        # warm-up instants run unpaced, so one-time start-up costs (CuPy compiles its GPU kernels on
        # first use, about 2-3 s) do not leave a backlog that the paced instants inherit
        jp = max(j0, cfg.warmup) if paced else j0
        for j in range(j0, N):
            if paced and j == jp and j > j0:
                comm.barrier()
                t0 = comm.wtime() + 0.05 - (j - j0) * tau
            a_j = t0 + (j - j0) * tau
            if paced and j >= jp:
                self._wait(a_j)
            ts = comm.wtime()
            if paced and j < jp:
                a_j = ts
            X, (t_read, t_pack, t_wait, t_x), item_t = self.exchange(E, lambda e: self.src.get(e, j))
            cal = [self.src.calendar(e, j) for e in range(E)]
            zps, t_std_b = self.to_blocks(X, cal, instant=j)
            t_comp_b = [0.0] * len(self.blocks)
            odd = j % 2 == 1
            if not odd:
                for b, zp in zip(self.blocks, zps):
                    b.prev[...] = zp
            else:
                ku = j // 2
                y1, y2 = draws(cfg.seed, range(E), ku, self.P, m)
                gp = np.zeros((E, n_gp))
                rec = {d: [] for d in self.rdets}
                for bi, (b, zp) in enumerate(zip(self.blocks, zps)):
                    t = time.perf_counter()
                    T = b.update_terms(b.prev, zp, y1, y2)
                    for d in self.rdets:
                        p = b.par[d]
                        h = kernel_h(xp, *T[KEY[d]], p["sigma2"])                # (E, Rl)
                        if record:
                            rec[d].append(to_host(xp, h))
                        b.Z[d] = xp.maximum(0.0, b.Z[d] + (h - p["mu0"]) / p["sd0"] - self.kappa)
                    gp += to_host(xp, T["gp"])
                    sync(xp)
                    t_comp_b[bi] = time.perf_counter() - t
                if record:
                    for d in self.rdets:
                        st["incr"][d].append(np.concatenate(rec[d], axis=1))
            t_c0 = comm.wtime()
            if odd:
                gsum = comm.allreduce_sum(gp)
                hg = self.global_h(gsum, y1, y2)
                for d in self.gdets:
                    p = self.gpar[d]
                    if record and comm.rank == 0:
                        st["incr"][d].append(hg[d][:, None])
                    self.gZ[d] = np.maximum(0.0, self.gZ[d] + (hg[d] - p["mu0"]) / p["sd0"] - self.kappa)
            zloc = np.zeros((E, nd))
            arg = {}
            for di, d in enumerate(self.dets):
                if d in REGIONAL:
                    zz = np.concatenate([to_host(xp, b.Z[d]) for b in self.blocks], axis=1)
                    zloc[:, di] = zz.max(1)
                    arg[d] = self.rids_local[zz.argmax(1)]
                else:
                    zloc[:, di] = self.gZ[d]
            stage = np.array([t_read, t_pack, t_wait, t_x, sum(t_std_b), sum(t_comp_b)])
            red = comm.allreduce_max(np.concatenate([zloc.ravel(), stage]))
            zg = red[:E * nd].reshape(E, nd)
            stage_max = red[E * nd:]
            for di, d in enumerate(self.dets):
                if d in GLOBAL:
                    self.gZ[d] = zg[:, di].copy()          # identical on every rank
            hit = zg > self.H[None, :]
            if hit.any():
                cand = np.full((E, nd), -1.0)
                for e, di in zip(*np.nonzero(hit)):
                    d = self.dets[di]
                    if d in REGIONAL and zloc[e, di] == zg[e, di]:
                        cand[e, di] = arg[d][e]
                rid = comm.allreduce_max(cand)
                for e, di in zip(*np.nonzero(hit)):
                    d = self.dets[di]
                    st["alarms"].append({"member": int(e), "instant": int(j), "update": int(j // 2), "detector": d,
                                         "region": int(rid[e, di]) if d in REGIONAL else None,
                                         "Z": float(zg[e, di])})
                    if d in REGIONAL:
                        for b in self.blocks:
                            b.Z[d][e] = 0.0
                    else:
                        self.gZ[d][e] = 0.0
            if odd and comm.rank == 0:
                st["ztrace"].append(zg.copy())
            t_comb = comm.wtime() - t_c0
            t_ck = 0.0
            if cfg.checkpoint_every and odd and (j + 1) % cfg.checkpoint_every == 0 and j + 1 < N:
                t = comm.wtime()
                self.checkpoint(j, st)
                t_ck = comm.wtime() - t
            tc = comm.wtime()
            if comm.rank == 0:
                row = [j, a_j - t0, ts - t0, tc - t0, tc - a_j, tc - ts, *stage_max, t_comb, t_ck]
                if self.virtual:
                    read_m = max(sum(item_t[e] for e in range(r, E, self.kv)) for r in range(self.kv))
                    pack_m = t_pack * np.ceil(E / self.kv) / E
                    x_m = self.model.alltoallv(frame_bytes_busiest)
                    blk_m = max(a + b for a, b in zip(t_std_b, t_comp_b))
                    comb_m = self.model.allreduce(8 * (E * nd + 6)) + (self.model.allreduce(8 * E * n_gp) if odd else 0.0)
                    row.append(read_m + pack_m + x_m + blk_m + comb_m + t_comb + t_ck)
                st["rows"].append(row)
            if j == cfg.fail_at:
                comm.barrier()
                log(comm, f"simulated failure after instant {j}")
                raise SystemExit(17)
        return self.finish(st, record, j0)

    # ------------------------------------------------------------------ results
    def finish(self, st, record, j0):
        cfg, comm = self.cfg, self.comm
        res = {"setup_s": time.perf_counter() - self.t_start, "store_build_s": getattr(self, "t_store", None)}
        if record:
            gathered = comm.gather({d: (self.rids_local, np.stack(st["incr"][d]) if st["incr"][d] else None)
                                    for d in self.rdets})
        mem = {"block_bytes": int(sum(b.nbytes() for b in self.blocks)), "rss_bytes": M.rss_bytes()}
        if cfg.device == "gpu":
            mem["gpu_pool_bytes"] = int(self.xp.get_default_memory_pool().total_bytes())
        mems = comm.gather(mem)
        if comm.rank != 0:
            return None
        cols = ["instant", "arrival", "start", "completion", "lag", "service"] + \
               [f"t_{s}" for s in M.STAGES] + (["service_modeled"] if self.virtual else [])
        rows = np.array(st["rows"], "f8")
        with open(os.path.join(self.out, "lag.csv"), "w") as f:
            f.write(",".join(cols) + "\n")
            for r in rows:
                f.write(",".join(f"{v:.6g}" for v in r) + "\n")
        meas = rows[rows[:, 0] >= cfg.warmup] if len(rows) else rows
        tau = cfg.tau()
        L = cfg.lag_bound or tau
        if self.virtual:
            svc = meas[:, -1]
            res["latency"] = M.summarize(M.modeled_lag(svc, tau), svc, tau, L, cfg.frames_per_year,
                                         meas[:, 6:6 + len(M.STAGES)])
            res["latency"]["note"] = "modeled: virtual mode, parallel service time and queueing lag are modeled"
            res["latency_single_process_measured"] = M.summarize(M.modeled_lag(meas[:, 5], tau), meas[:, 5], tau, L,
                                                                 cfg.frames_per_year)
        else:
            lag = meas[:, 4] if cfg.paced else M.modeled_lag(meas[:, 5], tau)
            res["latency"] = M.summarize(lag, meas[:, 5], tau, L, cfg.frames_per_year, meas[:, 6:6 + len(M.STAGES)])
            res["latency"]["note"] = "measured" if cfg.paced else "unpaced: service measured, lag from queue model"
        res["resumed_from_instant"] = j0 if cfg.resume else None
        res["alarms"] = st["alarms"]
        res["memory"] = {"per_rank": mems, "max_block_bytes": max(x["block_bytes"] for x in mems),
                         "max_rss_bytes": max(x["rss_bytes"] for x in mems)}
        res["layout"] = {"R": self.layout.R, "nparts": self.nparts, "processes": comm.size, "virtual": self.virtual,
                         "values_held": self.total_values, "D": self.layout.D}
        np.save(os.path.join(self.out, "ztrace.npy"), np.array(st["ztrace"], "f8"))
        with open(os.path.join(self.out, "alarms.json"), "w") as f:
            json.dump(st["alarms"], f, indent=1)
        with open(os.path.join(self.out, "config.json"), "w") as f:
            f.write(cfg.to_json())
        if record:
            incr = {}
            for d in self.rdets:
                parts = [g[d] for g in gathered]
                K = parts[0][1].shape[0]
                a = np.empty((self.E, K, self.layout.R))
                for rids, arr in parts:
                    a[:, :, rids] = np.moveaxis(arr, 0, 1)
                incr[d] = a
            for d in self.gdets:
                incr[d] = np.moveaxis(np.stack(st["incr"][d]), 0, 1)       # (E, K, 1)
            res["increments"] = incr
        with open(os.path.join(self.out, "metrics.json"), "w") as f:
            json.dump({k: v for k, v in res.items() if k != "increments"}, f, indent=1, default=float)
        return res


# ---------------------------------------------------------------------- commands
def cmd_calibrate(cfg, comm):
    rt = Runtime(cfg, comm, mode="calibrate")
    rt.build_store()
    sig = rt.bandwidths(cfg.sigma_pairs)
    p0 = {d: {"sigma2": sig[d], "mu0": np.zeros_like(sig[d]), "sd0": np.ones_like(sig[d]), "H": np.inf}
          for d in rt.dets}
    rt.set_params(p0, kappa=0.0)
    res = rt.run(record=True)
    if comm.rank != 0:
        return None
    params = CAL.fit(res["increments"], sig, cfg.kappa, cfg.false_alarms_per_year, cfg.frames_per_year / 2)
    path = os.path.join(rt.out, "params.npz")
    CAL.save(path, params, cfg.kappa, rt.signature())
    for d, p in params.items():
        log(comm, f"{d}: sigma2 median {np.median(p['sigma2']):.4g}, H={p['H']:.2f}, "
                  f"calibration false alarms/yr {p['fa_per_year_calibration']:.2f}")
    log(comm, f"parameters: {path}")
    return params


def cmd_run(cfg, comm):
    rt = Runtime(cfg, comm, mode="run")
    if not cfg.params and not cfg.timing_only:
        raise SystemExit("run needs --params (write them with the calibrate command) or --timing-only true")
    rt.build_store()
    if cfg.timing_only:
        # Same arithmetic as a calibrated run (bandwidths from the pool, H = infinity): used for
        # scaling runs whose layouts have no calibration.  No alarms are raised.
        sig = rt.bandwidths(cfg.sigma_pairs)
        params = {d: {"sigma2": sig[d], "mu0": np.zeros_like(sig[d]), "sd0": np.ones_like(sig[d]), "H": np.inf}
                  for d in rt.dets}
        kappa = cfg.kappa
    else:
        params, kappa, sig = CAL.load(cfg.params)
        mine = rt.signature()
        bad = [k for k in ("R", "D", "region_deg", "halo", "P", "seed") if str(sig.get(k)) != str(mine[k])]
        if bad:
            raise SystemExit(f"parameters do not match this layout/pool: {bad}")
    rt.set_params(params, kappa)
    res = rt.run()
    if res is not None:
        lat = res["latency"]
        log(comm, f"lag p50 {lat['lag_p50_s']:.4g}s p99 {lat['lag_p99_s']:.4g}s (tau {lat['tau_s']:.4g}s); "
                  f"service {lat['service_mean_s']:.4g}s; sustainable SYPD ~{lat['sustainable_sypd_mean']:.3g}; "
                  f"{lat['verdict']} [{lat['note']}]; alarms {len(res['alarms'])}")
    return res
