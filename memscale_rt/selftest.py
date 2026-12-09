"""Self-tests on synthetic data (minutes on a laptop or a login node; no data needed).

  T1  increments equal a direct implementation of the KCUSUM formula (all four detectors)
  T2  one process, virtual partitions and (if mpiexec exists) MPI ranks raise the same alarms
  T3  an injected regional shift is detected and localized; halos do not break localization
  T4  failure after a checkpoint, then resume, reproduces the uninterrupted run
  T5  the real-time verdict passes when service < tau and fails when the queue grows
"""
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

from .comm import LocalComm
from .config import RunConfig
from .detector import draws
from .runtime import Runtime, cmd_calibrate, cmd_run

INJ = [{"start": 300, "lat": [0, 30], "lon": [210, 240], "shift": 0.6}]


DEVICE = "cpu"


def _cfg(out, tag, **kw):
    base = dict(device=DEVICE, source="synthetic", pool=128, members=2, instants=600, warmup=2, paced=False,
                out=out, tag=tag, stream_start_year=2011)
    base.update(kw)
    return RunConfig(**base)


def _alarms(res):
    return sorted((a["member"], a["instant"], a["detector"], a["region"]) for a in res["alarms"])


def t1_formula(out):
    cfg = _cfg(out, "t1", instants=12, warmup=0, members=2, halo=1, ref_pairs=3)
    rt = Runtime(cfg, LocalComm(), mode="calibrate")
    rt.build_store()
    sig = rt.bandwidths(200)
    p0 = {d: {"sigma2": sig[d], "mu0": np.zeros_like(sig[d]), "sd0": np.ones_like(sig[d]), "H": np.inf}
          for d in rt.dets}
    rt.set_params(p0, 0.0)
    res = rt.run(record=True)
    src, L = rt.src, rt.layout
    pool = np.stack([src.get_pool(i) for i in range(src.pool_size())])
    area = L.cell_area
    gmean = lambda z: np.array([(z[c * L.ncell:(c + 1) * L.ncell] * area).sum() for c in range(L.nchan)])
    worst = 0.0
    for e in range(cfg.members):
        for ku in range(cfg.instants // 2):
            a, b = src.get(e, 2 * ku), src.get(e, 2 * ku + 1)
            y1, y2 = draws(cfg.seed, [e], ku, rt.P, cfg.ref_pairs)
            y1, y2 = y1[0], y2[0]
            k = lambda d, s2: np.exp(-d / (2 * s2))
            for r, g in enumerate(L.regions):
                ix = g.idx
                s2 = sig["regional_full"][r]
                h = (k(((a[ix] - b[ix]) ** 2).sum(), s2) + np.mean([k(((pool[i][ix] - pool[j][ix]) ** 2).sum(), s2)
                     for i, j in zip(y1, y2)]) - np.mean([k(((a[ix] - pool[j][ix]) ** 2).sum(), s2) for j in y2])
                     - np.mean([k(((b[ix] - pool[i][ix]) ** 2).sum(), s2) for i in y1]))
                worst = max(worst, abs(h - res["increments"]["regional_full"][e, ku, r]))
                mw = lambda z: (z[ix].reshape(L.nchan, -1) * g.w).sum(1)
                s2 = sig["regional_means"][r]
                h = (k(((mw(a) - mw(b)) ** 2).sum(), s2)
                     + np.mean([k(((mw(pool[i]) - mw(pool[j])) ** 2).sum(), s2) for i, j in zip(y1, y2)])
                     - np.mean([k(((mw(a) - mw(pool[j])) ** 2).sum(), s2) for j in y2])
                     - np.mean([k(((mw(b) - mw(pool[i])) ** 2).sum(), s2) for i in y1]))
                worst = max(worst, abs(h - res["increments"]["regional_means"][e, ku, r]))
            s2 = sig["global_full"][0]
            h = (k(((a - b) ** 2).sum(), s2) + np.mean([k(((pool[i] - pool[j]) ** 2).sum(), s2) for i, j in zip(y1, y2)])
                 - np.mean([k(((a - pool[j]) ** 2).sum(), s2) for j in y2]) - np.mean([k(((b - pool[i]) ** 2).sum(), s2) for i in y1]))
            worst = max(worst, abs(h - res["increments"]["global_full"][e, ku, 0]))
            s2 = sig["global_means"][0]
            ga, gb = gmean(a), gmean(b)
            h = (k(((ga - gb) ** 2).sum(), s2)
                 + np.mean([k(((gmean(pool[i]) - gmean(pool[j])) ** 2).sum(), s2) for i, j in zip(y1, y2)])
                 - np.mean([k(((ga - gmean(pool[j])) ** 2).sum(), s2) for j in y2])
                 - np.mean([k(((gb - gmean(pool[i])) ** 2).sum(), s2) for i in y1]))
            worst = max(worst, abs(h - res["increments"]["global_means"][e, ku, 0]))
    return worst < 1e-4, f"max |h_runtime - h_direct| = {worst:.2e} (halo 1, m=3)"


def t2_modes(out, params):
    common = dict(params=params, inject=INJ, members=3)
    r1 = cmd_run(_cfg(out, "t2_one", **common), LocalComm())
    rv = cmd_run(_cfg(out, "t2_virt", virtual_ranks=5, readers=2, **common), LocalComm())
    ok = _alarms(r1) == _alarms(rv)
    msg = f"1 process vs 5 virtual partitions: {'same' if ok else 'DIFFERENT'} alarms ({len(r1['alarms'])})"
    launcher = ["srun", "-n", "3"] if os.environ.get("SLURM_JOB_ID") and shutil.which("srun") else \
        (["mpiexec", "-n", "3"] if shutil.which("mpiexec") else None)
    if launcher:
        cmd = launcher + [sys.executable, "-m", "memscale_rt", "run", "--source", "synthetic",
               "--pool", "128", "--members", "3", "--instants", "600", "--warmup", "2", "--paced", "false",
               "--stream-start-year", "2011", "--readers", "2", "--params", params, "--inject", json.dumps(INJ),
               "--device", DEVICE, "--out", out, "--tag", "t2_mpi"]
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(__file__)))
        if p.returncode == 0:
            am = sorted((a["member"], a["instant"], a["detector"], a["region"])
                        for a in json.load(open(os.path.join(out, "t2_mpi", "alarms.json"))))
            okm = am == _alarms(r1)
            ok &= okm
            msg += f"; 3 MPI ranks ({launcher[0]}): {'same' if okm else 'DIFFERENT'}"
        else:
            ok = False
            msg += f"; MPI run failed: {p.stderr[-400:]}"
    else:
        msg += "; no MPI launcher found, MPI comparison skipped"
    return ok, msg


def t3_detect(out, params, params_halo):
    rows = []
    ok = True
    inj = [dict(INJ[0], shift=1.0)]
    for tag, halo, prm in (("t3", 0, params), ("t3_halo", 2, params_halo)):
        res = cmd_run(_cfg(out, tag, params=prm, inject=inj, members=4, halo=halo), LocalComm())
        for e in range(4):
            post = [a for a in res["alarms"] if a["member"] == e and a["instant"] >= INJ[0]["start"]
                    and a["detector"] == "regional_full"]
            first = min(post, key=lambda a: a["instant"]) if post else None
            hit = first is not None and first["region"] == 43
            ok &= hit
            rows.append(f"{tag} m{e}: " + (f"delay {(first['instant'] - INJ[0]['start']) / 4:.1f} d, region {first['region']}"
                                           if first else "missed"))
    return ok, "; ".join(rows)


def t4_recovery(out, params):
    common = dict(params=params, inject=INJ, members=2)
    full = cmd_run(_cfg(out, "t4_full", **common), LocalComm())
    try:
        cmd_run(_cfg(out, "t4_crash", checkpoint_every=100, fail_at=451, **common), LocalComm())
        return False, "the simulated failure did not happen"
    except SystemExit as e:
        if e.code != 17:
            raise
    t = time.perf_counter()
    res = cmd_run(_cfg(out, "t4_crash", resume=os.path.join(out, "t4_crash", "ckpt"), **common), LocalComm())
    zf = np.load(os.path.join(out, "t4_full", "ztrace.npy"))
    zr = np.load(os.path.join(out, "t4_crash", "ztrace.npy"))
    same = _alarms(full) == _alarms(res) and zf.shape == zr.shape and np.allclose(zf, zr, atol=1e-9)
    return same, (f"resumed at instant {res['resumed_from_instant']} after checkpoint at 399; alarms and statistics "
                  f"{'identical' if same else 'DIFFERENT'}; restart + store rebuild {time.perf_counter() - t:.2f}s")


def t5_verdict(out, params):
    okrun = cmd_run(_cfg(out, "t5_ok", params=params, paced=True, sypd=3000, instants=120, warmup=4), LocalComm())
    bad = cmd_run(_cfg(out, "t5_overload", params=params, paced=True, sypd=3e6, instants=240, warmup=4, members=6),
                  LocalComm())
    a, b = okrun["latency"], bad["latency"]
    ok = a["real_time"] and not b["real_time"]
    return ok, (f"tau {a['tau_s'] * 1e3:.1f} ms: p99 lag {a['lag_p99_s'] * 1e3:.2f} ms -> {a['verdict']}; "
                f"tau {b['tau_s'] * 1e3:.3f} ms: p99 lag {b['lag_p99_s'] * 1e3:.1f} ms, growth "
                f"{b['lag_growth_s'] * 1e3:.1f} ms -> {b['verdict']}")


def selftest(out, quick=False, device="cpu"):
    global DEVICE
    DEVICE = device
    os.makedirs(out, exist_ok=True)
    print("calibrating synthetic detectors (2 members x 2 years) ...", flush=True)
    cal = dict(instants=2920, warmup=0, members=2, stream_start_year=2006)
    cmd_calibrate(_cfg(out, "cal", **cal), LocalComm())
    cmd_calibrate(_cfg(out, "cal_halo", halo=2, **cal), LocalComm())
    params = os.path.join(out, "cal", "params.npz")
    params_halo = os.path.join(out, "cal_halo", "params.npz")
    tests = [("T1 formula", lambda: t1_formula(out)),
             ("T2 modes", lambda: t2_modes(out, params)),
             ("T3 detection", lambda: t3_detect(out, params, params_halo)),
             ("T4 recovery", lambda: t4_recovery(out, params)),
             ("T5 real-time verdict", lambda: t5_verdict(out, params))]
    if quick:
        tests = [tests[0], tests[3]]
    results = []
    for name, fn in tests:
        ok, msg = fn()
        results.append({"test": name, "pass": bool(ok), "detail": msg})
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {msg}", flush=True)
    with open(os.path.join(out, "selftest.json"), "w") as f:
        json.dump(results, f, indent=1)
    allok = all(r["pass"] for r in results)
    print("ALL PASS" if allok else "SOME TESTS FAILED", flush=True)
    return 0 if allok else 1
