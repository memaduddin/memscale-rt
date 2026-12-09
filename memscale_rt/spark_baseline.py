"""Spark baseline: the runtime's regional KCUSUM, executed as Spark micro-batches.

This is MemScale's Spark design applied to the same workload as the MPI runtime:

  * Partitions.  The globe is split into the same regions and partitions as the MPI runtime
    (memscale_rt.layout).  Spark runs one task per partition.
  * Stateful in-memory processing.  Each partition's reference store, its standardized
    snapshot values and its KCUSUM statistics are built once and then kept in node memory
    (/dev/shm, mapped by whichever Spark Python worker runs the partition's task), so no
    task rereads or rebuilds state; climatology slices are cached per worker.
  * Micro-batches.  Every KCUSUM update (two output instants) is one Spark job: each task
    standardizes its values of the two snapshots of every simulation, updates its regions'
    statistics in place, and returns its partial sums for the global detector and its
    largest statistic per simulation; the driver combines them, as MPI_Allreduce does in the
    runtime.  This is how Spark streaming processes data, and its per-job scheduling cost is
    what the comparison measures.
  * Same arithmetic.  The per-region work is the runtime's own code (RegionBlock), with the
    same reference draws, so the statistics match the MPI runtime's to rounding.
  * Data distribution.  Each task reads its own values (preloaded before timing starts, like
    the memory tier) instead of readers plus MPI_Alltoallv; this spares Spark the exchange,
    so the comparison favors Spark.

Timing: the service time of an output instant is half the wall time of its update job
(driver submit to combined result), measured after the warmup instants.  Metrics are
written in the runtime's format (metrics.json, lag.csv) so the report treats both alike.

Run (one CPU node, local mode, 72 tasks):
  python -m memscale_rt spark --spark-master local[72] --partitions 72 --source staged \
      --staged $STAGED --members 64 --instants 200 --warmup 8 --region-deg 15 \
      --timing-only true --paced false --out $MSRT --tag spark_cpu_E64_N1
"""
import json
import os
import shutil
import time

import numpy as np


REGIONAL = ("regional_full", "regional_means")
GLOBAL = ("global_full", "global_means")
KEY = {"regional_full": "rf", "regional_means": "rm"}
_CACHE = {}                    # per Python worker: partition -> (RegionBlock skeleton, store views)


def _shm(cfg):
    return cfg["shm"]


def _layout_parts(cfg, src):
    from .layout import assign_regions, build_layout
    layout = build_layout(src.lat, src.lon, src.nchan, cfg["region_deg"], cfg["halo"])
    return layout, assign_regions(layout, cfg["partitions"])


def _source(cfg):
    from .sources import StagedSource
    return StagedSource(cfg["staged"], cfg.get("clim"), tier="scratch",
                        member_offset_days=cfg["member_offset_days"])


def _block(cfg, p):
    """RegionBlock skeleton for partition p (index arrays and climatology slices), cached."""
    if p in _CACHE:
        return _CACHE[p], False
    from .detector import RegionBlock
    rebuilt = False
    if not os.path.exists(os.path.join(_shm(cfg), f"p{p:05d}", "rows.npy")):
        _build_state(cfg, p)                  # the task ran on a node that does not hold p's state
        rebuilt = True
    src = _source(cfg)
    layout, parts = _layout_parts(cfg, src)
    b = RegionBlock(layout, parts[p], np, src.clim, cfg["members"], cfg["detectors"])
    d = os.path.join(_shm(cfg), f"p{p:05d}")
    b.ref = np.load(os.path.join(d, "ref.npy"), mmap_mode="r")
    b.refm = np.load(os.path.join(d, "refm.npy"), mmap_mode="r")
    buf = np.load(os.path.join(d, "buf.npy"), mmap_mode="r")
    rows = np.load(os.path.join(d, "rows.npy"))
    Z = {det: np.load(os.path.join(d, f"Z_{det}.npy"), mmap_mode="r+") for det in REGIONAL
         if det in cfg["detectors"]}
    _CACHE[p] = (b, buf, rows, Z, src)
    return _CACHE[p], rebuilt


def _build_state(cfg, p, pairs=None):
    """Build partition p's state and park it in this node's memory.  With pairs, also return
    what the driver needs for the bandwidths and the global means."""
    if True:
        from .detector import RegionBlock
        src = _source(cfg)
        layout, parts = _layout_parts(cfg, src)
        idx = np.concatenate([layout.regions[r].idx for r in parts[p]])
        b = RegionBlock(layout, parts[p], np, src.clim, cfg["members"], cfg["detectors"])
        P = src.pool_size()
        b.alloc_store(P)
        gpart = np.zeros((P, src.nchan))
        for i0 in range(0, P, 32):
            n = min(32, P - i0)
            X = np.stack([np.asarray(src.get_pool(i0 + i))[idx] for i in range(n)])
            cal = [src.pool_calendar(i0 + i) for i in range(n)]
            z = b.standardize(X, np.array([c[0] for c in cal]), np.array([c[1] for c in cal]))
            gpart[i0:i0 + n] += b.add_pool(i0, z)
        i, j = pairs if pairs is not None else (np.zeros(0, int), np.zeros(0, int))
        fl, ml, core = [np.zeros((0, b.Rl))], [np.zeros((0, b.Rl))], np.zeros(len(i))
        for c0 in range(0, len(i), 32):
            f, mm, cc = b.pool_pair_distances(i[c0:c0 + 32], j[c0:c0 + 32])
            fl.append(f)
            ml.append(mm)
            core[c0:c0 + 32] += cc
        rows = np.unique(src.rows_for(range(cfg["members"]), cfg["warmup"] + cfg["instants"]))
        buf = np.empty((len(rows), len(idx)), "f4")
        for k, r in enumerate(rows):
            buf[k] = src._clipped(np.array(src._stream[r]))[idx]
        d = os.path.join(_shm(cfg), f"p{p:05d}")
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "ref.npy"), b.ref)
        np.save(os.path.join(d, "refm.npy"), b.refm)
        np.save(os.path.join(d, "buf.npy"), buf)
        np.save(os.path.join(d, "rows.npy"), rows)
        for det in REGIONAL:
            if det in cfg["detectors"]:
                np.save(os.path.join(d, f"Z_{det}.npy"), np.zeros((cfg["members"], b.Rl)))
        if pairs is None:
            return None
        return (p, b.rids, gpart, np.median(np.concatenate(fl), 0), np.median(np.concatenate(ml), 0), core,
                int(b.ref.nbytes + buf.nbytes))


def _setup(cfg, pairs):
    """Spark task: build partition p's state and park it in node memory."""
    def run(p, _it):
        yield _build_state(cfg, p, pairs)
    return run


def _update(cfg, j, y1, y2, cal_a, cal_b, sig_reg, restart):
    """Spark task: one KCUSUM update (instants j-1 and j) for partition p."""
    def run(p, _it):
        t0 = time.perf_counter()
        from .detector import kernel_h
        (b, buf, rows, Z, src), rebuilt = _block(cfg, p)
        E = cfg["members"]
        ra = [np.searchsorted(rows, src._row(e, j - 1)) for e in range(E)]
        rb = [np.searchsorted(rows, src._row(e, j)) for e in range(E)]
        za = b.pad(b.standardize(buf[ra], cal_a[0], cal_a[1]))
        zb = b.pad(b.standardize(buf[rb], cal_b[0], cal_b[1]))
        T = b.update_terms(za, zb, y1, y2)
        zmax, arg = {}, {}
        for det, Zd in Z.items():
            if restart.get(det) is not None:
                Zd[np.asarray(restart[det], bool)] = 0.0
            s2 = sig_reg[det][b.rids]
            h = kernel_h(np, *T[KEY[det]], s2)
            Zd[...] = np.maximum(0.0, Zd + h - cfg["kappa"])        # timing-only: mu0 = 0, sd0 = 1
            zmax[det] = Zd.max(1)
            arg[det] = b.rids[Zd.argmax(1)]
        yield (p, T["gp"], zmax, arg, time.perf_counter() - t0, rebuilt)
    return run


def spark_main(rcfg, master, partitions, driver_memory="64g", extra_conf=None):
    from pyspark.sql import SparkSession
    from . import metrics as M
    from .detector import draws, kernel_h
    if rcfg.source != "staged":
        raise SystemExit("the Spark baseline reads staged snapshots: use --source staged --staged DIR")
    if not rcfg.timing_only:
        raise SystemExit("the Spark baseline is a timing comparison: use --timing-only true")
    cfg = {k: getattr(rcfg, k) for k in ("staged", "clim", "member_offset_days", "region_deg", "halo",
                                          "members", "detectors", "warmup", "instants", "kappa", "tag",
                                          "seed", "ref_pairs", "sigma_pairs")}
    cfg["partitions"] = partitions
    cfg["shm"] = os.path.join(os.environ.get("MEMSCALE_SPARK_SHM", "/dev/shm"),
                              f"memscale_spark_{os.environ.get('USER', 'u')}_{rcfg.tag}")
    out = os.path.join(rcfg.out, rcfg.tag)
    os.makedirs(out, exist_ok=True)
    shm = _shm(cfg)
    shutil.rmtree(shm, ignore_errors=True)
    os.makedirs(shm, exist_ok=True)
    b_ = (SparkSession.builder.master(master).appName(f"memscale-spark-{rcfg.tag}")
          .config("spark.ui.enabled", "false")
          .config("spark.driver.memory", driver_memory)
          .config("spark.python.worker.reuse", "true")
          .config("spark.task.maxFailures", "1")
          .config("spark.locality.wait", "30s")
          # standalone cluster: start only once every worker has registered, so the anchor RDD
          # spreads the partitions evenly (one task slot per partition)
          .config("spark.scheduler.minRegisteredResourcesRatio", "1.0")
          .config("spark.scheduler.maxRegisteredResourcesWaitingTime", "180s")
          .config("spark.executor.memory", "8g"))
    # executors need the bundle on their path and the same numerical settings as the driver
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {"PYTHONPATH": os.pathsep.join(x for x in (root, os.environ.get("PYTHONPATH", "")) if x),
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "EAMV3_CLIP_NONNEG": os.environ.get("EAMV3_CLIP_NONNEG", "1")}
    for k, v in env.items():
        b_ = b_.config(f"spark.executorEnv.{k}", v)
    for k, v in (extra_conf or {}).items():
        b_ = b_.config(k, v)
    spark = b_.getOrCreate()
    sc = spark.sparkContext
    sc.setLogLevel("WARN")
    try:
        src = _source(cfg)
        layout, parts = _layout_parts(cfg, src)
        P = src.pool_size()
        E, m, C = rcfg.members, rcfg.ref_pairs, src.nchan
        dets = list(rcfg.detectors)
        rng = np.random.default_rng([rcfg.seed, 5])                 # same pairs as the runtime
        i = rng.integers(0, P, rcfg.sigma_pairs)
        jj = rng.integers(0, P, rcfg.sigma_pairs)
        keep = i != jj
        pairs = (i[keep], jj[keep])
        # A cached anchor RDD gives each partition a preferred executor (where its block is
        # cached), so the scheduler keeps sending partition p to the node that holds its state.
        rdd = sc.parallelize(range(partitions), partitions).cache()
        rdd.count()
        t = time.perf_counter()
        setup = rdd.mapPartitionsWithIndex(_setup(cfg, pairs)).collect()
        t_setup = time.perf_counter() - t
        gpool = np.zeros((P, C))
        core = np.zeros(len(pairs[0]))
        sig = {"regional_full": np.empty(layout.R), "regional_means": np.empty(layout.R)}
        state_bytes = 0
        for p, rids, gpart, rf, rm, cc, nb in setup:
            gpool += gpart
            core += cc
            sig["regional_full"][rids] = rf
            sig["regional_means"][rids] = rm
            state_bytes += nb
        sig["global_full"] = float(np.median(core))
        a, bb = pairs
        sig["global_means"] = float(np.median(((gpool[a] - gpool[bb]) ** 2).sum(-1)))
        print(f"[spark] setup: {partitions} partitions, {state_bytes / 1e9:.2f} GB of state in {shm}, "
              f"{t_setup:.1f}s", flush=True)
        gZ = {d: np.zeros(E) for d in dets if d in GLOBAL}
        restart = {d: None for d in dets if d in REGIONAL}
        N = rcfg.warmup + rcfg.instants
        rows_out, ztrace = [], []
        rebuilds = 0
        cal = lambda j: (np.array([src.calendar(e, j)[0] for e in range(E)]),
                         np.array([src.calendar(e, j)[1] for e in range(E)]))
        for j in range(1, N, 2):                                    # one job per update (odd instants)
            y1, y2 = draws(rcfg.seed, range(E), j // 2, P, m)
            ts = time.perf_counter()
            res = rdd.mapPartitionsWithIndex(_update(cfg, j, y1, y2, cal(j - 1), cal(j), sig, restart)).collect()
            t_job = time.perf_counter() - ts
            gp = np.sum([r[1] for r in res], axis=0)
            zg = {}
            for d in dets:
                if d in REGIONAL:
                    zz = np.stack([r[2][d] for r in res], axis=1)      # (E, partitions)
                    zg[d] = zz.max(1)
                if d == "global_full":
                    h = kernel_h(np, gp[:, 0:1], gp[:, None, 1:1 + m], gp[:, None, 1 + m:1 + 2 * m],
                                 gp[:, None, 1 + 2 * m:1 + 3 * m], sig["global_full"])[:, 0]
                    gZ[d] = np.maximum(0.0, gZ[d] + h - rcfg.kappa)
                    zg[d] = gZ[d]
                if d == "global_means":
                    ga, gb = gp[:, 1 + 3 * m:1 + 3 * m + C], gp[:, 1 + 3 * m + C:]
                    g1, g2 = gpool[y1], gpool[y2]
                    sq = lambda x: (x ** 2).sum(-1)
                    h = kernel_h(np, sq(ga - gb)[:, None], sq(g1 - g2)[:, None], sq(ga[:, None] - g2)[:, None],
                                 sq(gb[:, None] - g1)[:, None], sig["global_means"])[:, 0]
                    gZ[d] = np.maximum(0.0, gZ[d] + h - rcfg.kappa)
                    zg[d] = gZ[d]
            t_tot = time.perf_counter() - ts
            ztrace.append(np.stack([zg[d] for d in dets], axis=1))
            tc = max(r[4] for r in res)
            rebuilds += sum(bool(r[5]) for r in res)
            for jj_ in (j - 1, j):
                rows_out.append([jj_, t_tot / 2, tc / 2, (t_job - tc) / 2, (t_tot - t_job) / 2])
        rows_out = np.array(rows_out)
        meas = rows_out[rows_out[:, 0] >= rcfg.warmup]
        tau = rcfg.tau()
        svc = meas[:, 1]
        lat = M.summarize(M.modeled_lag(svc, tau), svc, tau, rcfg.lag_bound or tau, rcfg.frames_per_year)
        lat["note"] = "Spark micro-batches, one job per update; service = half the job time per instant"
        lat["stage_mean_s"] = {"task_compute": float(meas[:, 2].mean()), "spark_overhead": float(meas[:, 3].mean()),
                               "driver_combine": float(meas[:, 4].mean())}
        res = {"latency": lat, "setup_s": t_setup, "alarms": [],
               "layout": {"R": layout.R, "nparts": partitions, "processes": partitions, "virtual": False,
                          "D": layout.D},
               "spark": {"master": master, "partitions": partitions, "state_bytes": state_bytes,
                         "state_rebuilds": int(rebuilds),
                         "note": "MemScale on Spark: state in node memory, one job per update"}}
        with open(os.path.join(out, "metrics.json"), "w") as f:
            json.dump(res, f, indent=1, default=float)
        with open(os.path.join(out, "lag.csv"), "w") as f:
            f.write("instant,service,task_compute,spark_overhead,driver_combine\n")
            for r in rows_out:
                f.write(",".join(f"{v:.6g}" for v in r) + "\n")
        np.save(os.path.join(out, "ztrace.npy"), np.array(ztrace))
        with open(os.path.join(out, "config.json"), "w") as f:
            f.write(rcfg.to_json())
        print(f"[spark] {rcfg.tag}: service {lat['service_mean_s']:.4g}s per instant "
              f"(task compute {lat['stage_mean_s']['task_compute']:.4g}s, Spark overhead "
              f"{lat['stage_mean_s']['spark_overhead']:.4g}s); sustainable SYPD ~{lat['sustainable_sypd_mean']:.3g}",
              flush=True)
        return res
    finally:
        try:                                   # free the state on every node
            sc.parallelize(range(partitions), partitions).foreachPartition(
                lambda _it, d=shm: shutil.rmtree(d, ignore_errors=True))
        except Exception:
            pass
        spark.stop()
        shutil.rmtree(shm, ignore_errors=True)
