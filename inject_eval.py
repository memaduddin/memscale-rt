#!/usr/bin/env python3
"""Global versus regional KCUSUM on EAMv3 frames, with injected regional mean shifts.

Question
--------
How well does KCUSUM detect a change confined to part of the globe?  We compare,
at the same false-alarm rate, a single detector on the whole frame with one
detector per 30-degree region (alarm when any region alarms), on full values and
on channel means:

  global_full     one KCUSUM on the 842,400 standardized values
  regional_full   72 KCUSUMs, one per region (11,700 values each); alarm = any region
  global_means    one KCUSUM on the 13 area-weighted global channel means
  regional_means  72 KCUSUMs on each region's 13 area-weighted channel means; alarm = any region

Changes are added to real EAMv3 background: from a start time t0 in the test
years, s standard deviations are added to every value of a set of n regions
grown outward from a centre region.  The background, including its seasonal
residue, persistence, ENSO and trend, is unmodified model output.

KCUSUM configuration (Flynn and Yoo update, calibrated drift and threshold)
------------------------------------------------------------------------
Each update uses two new frames a, b (consecutive output times) and m pairs of
reference frames (y1, y2) drawn at random from a reference pool:
    h = k(a,b) + mean k(y1,y2) - mean k(a,y2) - mean k(b,y1),   k = exp(-d / (2 sigma^2))
sigma^2 is the median squared distance between pool frames (median heuristic),
separately for every unit (the whole frame, or one region).  Because consecutive
6-hourly frames are strongly correlated, k(a,b) is larger than the cross terms
even without a change, so the published fixed drift does not apply.  We
calibrate on calibration years, separately for every unit:
    drift      delta_u = mu0_u + kappa * sd0_u      (mu0, sd0: mean and SD of h with no change)
    statistic  Z_u = max(0, Z_u + h - delta_u),  alarm when max_u Z_u / sd0_u > H
H is set so that the detector raises the target number of false alarms per
year on the calibration years (restarting after each alarm).

How the run is organized
------------------------
Phase "gram" (Perlmutter, one CPU node) reads every needed frame once,
standardizes it with the climatology written by characterize.py, and stores for
each stream frame t and region r:
    G[t, r, j]  inner product with pool frame j over the values of region r
    Q[t, r]     squared norm over region r
    A[t, r]     inner product with frame t-1 over region r
    S[t, r, c]  sum of the standardized values of channel c over region r
    W[t, r, c]  area-weighted mean of channel c over region r
and the same for the pool (GR[r, i, j], QR, SR).  Every distance the detectors
need, with or without a shift, follows exactly from these, because
    ||x_r - y_r||^2 = Q_x + Q_y - 2 G,
and adding s to every value of region r adds  2 s (sum(x_r) - sum(y_r)) + s^2 n_r.
Phase "evaluate" reads no frames: it calibrates and replays every detector,
shift size, region count and start time from the stored arrays.

Usage (see slurm/05_inject.sh):
  python inject_eval.py gram --index IDX --clim CLIM --out DIR [--pool-years ..] [--calib-years ..] [--test-years ..]
  python inject_eval.py evaluate --out DIR
"""
import argparse
import csv
import multiprocessing as mp
import os
import time

import numpy as np

import common as C

G = {}  # read-only state shared with forked workers

DETECTORS = ["global_full", "regional_full", "global_means", "regional_means"]
LABELS = {"global_full": "Global, full frame", "regional_full": "Regional, full values",
          "global_means": "Global, channel means", "regional_means": "Regional, channel means"}


# ==========================================================================
# Phase 1: gram
# ==========================================================================
def setup_gram(args):
    index = C.load_json(args.index)
    all_vars = sorted({v for f in index["files"] if "vars" in f for v in f["vars"]})
    override = C.load_json(args.var_map) if args.var_map else None
    channels = C.resolve_channels(all_vars, layers=args.layers, override=override)
    tl = C.Timeline(index, [v for _, v in channels])
    lat, lon, gw, ginfo = C.find_grid(index, channels[0][1])
    nlat, nlon = len(lat), len(lon)
    ncell, nchan = nlat * nlon, len(channels)
    clim = C.FittedClimatology.load(args.clim)
    if clim.a.shape[2] != nchan * ncell:
        raise SystemExit(f"climatology has {clim.a.shape[2]} values per frame, frames have "
                         f"{nchan * ncell}: use the climatology from the same channels and grid")
    regions = C.make_regions(lat, lon, args.region_deg)
    wflat = C.area_weights(lat, nlon, gw).ravel()
    cols, offs, wr = [], [0], []
    for reg in regions:
        cells = np.sort(reg["cells"])
        cols.append(np.concatenate([c * ncell + cells for c in range(nchan)]))
        offs.append(offs[-1] + len(cols[-1]))
        wr.append(wflat[cells] / wflat[cells].sum())
    perm = np.concatenate(cols)
    G.update(dict(index=index, channels=channels, tl=tl, lat=lat, lon=lon, nchan=nchan, ncell=ncell,
                  regions=regions, R=len(regions), perm=perm, offs=np.array(offs), clim=clim, args=args,
                  wflat=wflat, wr=wr))
    return G


def standardize(fr, gidx):
    """Raw frames [n, C, nlat, nlon] -> standardized anomalies [n, D] in region-major order."""
    tl, clim = G["tl"], G["clim"]
    X = fr.reshape(len(gidx), -1)
    mu, inv = clim.mean_sd(tl.doy[gidx], tl.hour[gidx])
    z = np.nan_to_num((np.where(np.isfinite(X), X, mu) - mu) * inv)
    return np.ascontiguousarray(z[:, G["perm"]])


def region_stats(z):
    """For region-major z [n, D]: Q [n, R] squared norms, S [n, R, C] channel sums, and
    W [n, R, C] area-weighted channel means (all float64)."""
    R, offs, nchan = G["R"], G["offs"], G["nchan"]
    n = len(z)
    Q = np.empty((n, R))
    S = np.empty((n, R, nchan))
    W = np.empty((n, R, nchan))
    for r in range(R):
        zr = z[:, offs[r]:offs[r + 1]].astype("f8")
        Q[:, r] = np.einsum("ij,ij->i", zr, zr)
        zc = zr.reshape(n, nchan, -1)
        S[:, r] = zc.sum(axis=2)
        W[:, r] = zc @ G["wr"][r]
    return Q, S, W


def _pool_worker(job):
    gidx, pos = job
    rdr = C.FrameReader(G["tl"], G["channels"])
    mm = np.memmap(G["pool_path"], dtype="f4", mode="r+", shape=(G["P"], G["D"]))
    for i in range(0, len(gidx), G["args"].chunk):
        g = gidx[i:i + G["args"].chunk]
        mm[pos[i:i + G["args"].chunk]] = standardize(rdr.read(g), g)
    mm.flush()
    rdr.close()
    return rdr.bytes_read


def _pool_gram_worker(r):
    a = G["pool_r"][r]
    GR = np.memmap(G["gr_path"], dtype="f4", mode="r+", shape=(G["R"], G["P"], G["P"]))
    GR[r] = a @ a.T
    GR.flush()
    return r


def _stream_worker(job):
    gidx, pos = job                       # contiguous time indices and their stream positions
    a, R, P, nchan = G["args"], G["R"], G["P"], G["nchan"]
    offs, pool_r = G["offs"], G["pool_r"]
    Gm = np.memmap(G["g_path"], dtype="f4", mode="r+", shape=(G["T"], R, P))
    Qm = np.memmap(G["q_path"], dtype="f8", mode="r+", shape=(G["T"], R))
    Am = np.memmap(G["a_path"], dtype="f8", mode="r+", shape=(G["T"], R))
    Sm = np.memmap(G["s_path"], dtype="f8", mode="r+", shape=(G["T"], R, nchan))
    Wm = np.memmap(G["w_path"], dtype="f8", mode="r+", shape=(G["T"], R, nchan))
    rdr = C.FrameReader(G["tl"], G["channels"])
    prev = None
    g0 = int(gidx[0])
    if g0 > 0:                            # the frame before the block, for the adjacency term
        prev = standardize(rdr.read(np.array([g0 - 1])), np.array([g0 - 1]))[0]
    for i in range(0, len(gidx), a.chunk):
        g, p = gidx[i:i + a.chunk], pos[i:i + a.chunk]
        z = standardize(rdr.read(g), g)
        Q, S, W = region_stats(z)
        zprev = np.vstack([prev[None] if prev is not None else np.zeros((1, z.shape[1]), "f4"), z[:-1]])
        Aj = np.empty((len(g), R))
        blk = np.empty((len(g), R, P), "f4")
        for r in range(R):
            zr = z[:, offs[r]:offs[r + 1]]
            blk[:, r] = zr @ pool_r[r].T
            Aj[:, r] = np.einsum("ij,ij->i", zr.astype("f8"), zprev[:, offs[r]:offs[r + 1]].astype("f8"))
        Gm[p], Qm[p], Am[p], Sm[p], Wm[p] = blk, Q, Aj, S, W
        prev = z[-1]
    for m in (Gm, Qm, Am, Sm, Wm):
        m.flush()
    rdr.close()
    return rdr.bytes_read


def blocks_of(gidx, nblocks):
    return [b for b in np.array_split(np.arange(len(gidx)), max(1, nblocks)) if len(b)]


def phase_gram(args):
    t_start = time.time()
    setup_gram(args)
    tl, R, nchan = G["tl"], G["R"], G["nchan"]
    D = nchan * G["ncell"]
    out = args.out
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    # ---- reference pool: P frames drawn without replacement from the pool years
    cand = tl.indices_for_years(*args.pool_years)
    if len(cand) == 0:
        raise SystemExit(f"no frames in pool years {args.pool_years}")
    P = min(args.pool, len(cand))
    pool_g = np.sort(rng.choice(cand, size=P, replace=False))
    # ---- stream: calibration and test years, contiguous
    stream_g = tl.indices_for_years(args.calib_years[0], args.test_years[1])
    if len(stream_g) == 0:
        raise SystemExit("no frames in calibration/test years")
    if np.any(np.diff(stream_g) != 1):
        raise SystemExit("stream years are not contiguous on the time axis")
    if np.intersect1d(pool_g, stream_g).size:
        C.log("WARNING: pool years overlap the stream years")
    T = len(stream_g)
    G.update(D=D, P=P, T=T)
    C.log(f"grid {len(G['lat'])}x{len(G['lon'])}, {nchan} channels, {R} regions, D={D:,}; "
          f"pool {P} frames from {args.pool_years}; stream {T} frames {args.calib_years[0]}-{args.test_years[1]}")
    # ---- read and standardize the pool
    G["pool_path"] = os.path.join(out, "pool_z.f32")
    np.memmap(G["pool_path"], dtype="f4", mode="w+", shape=(P, D)).flush()
    t0 = time.time()
    jobs = [(pool_g[b], b) for b in blocks_of(pool_g, args.workers)]
    with mp.get_context("fork").Pool(args.workers) as pool:
        nb = sum(pool.map(_pool_worker, jobs))
    C.log(f"pool read and standardized: {nb/1e9:.1f} GB in {time.time()-t0:.0f}s")
    pz = np.array(np.memmap(G["pool_path"], dtype="f4", mode="r", shape=(P, D)))
    offs = G["offs"]
    G["pool_r"] = [np.ascontiguousarray(pz[:, offs[r]:offs[r + 1]]) for r in range(R)]
    QR, SR, WR = region_stats(pz)
    del pz
    # ---- pool-pool inner products, one region per task
    G["gr_path"] = os.path.join(out, "gram_pool.f32")
    np.memmap(G["gr_path"], dtype="f4", mode="w+", shape=(R, P, P)).flush()
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool:
        pool.map(_pool_gram_worker, range(R))
    C.log(f"pool Gram matrices in {time.time()-t0:.0f}s")
    # ---- stream
    for k, shape, dt in [("g", (T, R, P), "f4"), ("q", (T, R), "f8"), ("a", (T, R), "f8"),
                         ("s", (T, R, nchan), "f8"), ("w", (T, R, nchan), "f8")]:
        G[f"{k}_path"] = os.path.join(out, f"stream_{k}.{'f32' if dt == 'f4' else 'f64'}")
        np.memmap(G[f"{k}_path"], dtype=dt, mode="w+", shape=shape).flush()
    t0 = time.time()
    jobs = [(stream_g[b], b) for b in blocks_of(stream_g, args.workers * args.blocks_per_worker)]
    with mp.get_context("fork").Pool(args.workers) as pool:
        nb = sum(pool.map(_stream_worker, jobs))
    dt_stream = time.time() - t0
    C.log(f"stream: {T} frames, {nb/1e9:.1f} GB read and reduced in {dt_stream:.0f}s")
    # ---- metadata
    wflat = G["wflat"]
    regs = []
    for r, reg in enumerate(G["regions"]):
        regs.append({"id": r, "lat": reg["lat"], "lon": reg["lon"], "cells": int(len(reg["cells"])),
                     "values": int(offs[r + 1] - offs[r]), "area_fraction": float(wflat[reg["cells"]].sum())})
    np.savez(os.path.join(out, "pool_stats.npz"), QR=QR, SR=SR, WR=WR, gidx=pool_g, year=tl.year[pool_g])
    np.savez(os.path.join(out, "stream_meta.npz"), gidx=stream_g, year=tl.year[stream_g],
             doy=tl.doy[stream_g], hour=tl.hour[stream_g], hours=tl.hours[stream_g])
    C.save_json({"T": T, "P": P, "R": R, "C": nchan, "D": D,
                 "channels": [lab for lab, _ in G["channels"]],
                 "output_interval_hours": tl.step_hours(),
                 "pool_years": args.pool_years, "calib_years": args.calib_years,
                 "test_years": args.test_years, "clim": os.path.abspath(args.clim),
                 "regions": regs, "seed": args.seed,
                 "seconds_total": time.time() - t_start, "seconds_stream": dt_stream,
                 "GB_read_stream": nb / 1e9}, os.path.join(out, "gram_meta.json"))
    os.remove(G["pool_path"])
    C.log(f"gram phase done in {time.time()-t_start:.0f}s; arrays in {out}")


# ==========================================================================
# Phase 2: evaluate
# ==========================================================================
class Store:
    def __init__(self, out, in_memory=True):
        m = C.load_json(os.path.join(out, "gram_meta.json"))
        self.meta = m
        T, P, R, Cc = m["T"], m["P"], m["R"], m["C"]
        self.T, self.P, self.R, self.C = T, P, R, Cc
        ld = (lambda a: np.array(a)) if in_memory else (lambda a: a)
        self.G = ld(np.memmap(os.path.join(out, "stream_g.f32"), dtype="f4", mode="r", shape=(T, R, P)))
        self.Q = ld(np.memmap(os.path.join(out, "stream_q.f64"), dtype="f8", mode="r", shape=(T, R)))
        self.A = ld(np.memmap(os.path.join(out, "stream_a.f64"), dtype="f8", mode="r", shape=(T, R)))
        self.S = ld(np.memmap(os.path.join(out, "stream_s.f64"), dtype="f8", mode="r", shape=(T, R, Cc)))
        self.W = ld(np.memmap(os.path.join(out, "stream_w.f64"), dtype="f8", mode="r", shape=(T, R, Cc)))
        self.GR = ld(np.memmap(os.path.join(out, "gram_pool.f32"), dtype="f4", mode="r", shape=(R, P, P)))
        ps = np.load(os.path.join(out, "pool_stats.npz"))
        self.QR, self.SR, self.WR = ps["QR"], ps["SR"], ps["WR"]
        sm = np.load(os.path.join(out, "stream_meta.npz"))
        self.year = sm["year"]
        self.dt_h = float(m["output_interval_hours"])
        self.nval = np.array([g["values"] for g in m["regions"]], "f8")          # values per region
        self.ncell = np.array([g["cells"] for g in m["regions"]], "f8")          # cells per region
        self.area = np.array([g["area_fraction"] for g in m["regions"]])     # sums to 1
        self.Ssum = self.S.sum(axis=2)
        self.SRsum = self.SR.sum(axis=2)
        self.ncell_total = self.ncell.sum()
        # region centres for growing shift sets
        self.rlat = np.array([np.mean(g["lat"]) for g in m["regions"]])
        self.rlon = np.array([np.mean(g["lon"]) for g in m["regions"]])

    def positions(self, y0, y1):
        return np.nonzero((self.year >= y0) & (self.year <= y1))[0]


def grow_set(st, centre, n):
    """The n regions nearest (by centre distance) to the region containing centre=(lat, lon)."""
    clat, clon = centre
    inside = [r for r, g in enumerate(st.meta["regions"])
              if g["lat"][0] <= clat < g["lat"][1] and g["lon"][0] <= (clon % 360) < g["lon"][1]]
    r0 = inside[0] if inside else int(np.argmin(C.great_circle_km(clat, clon, st.rlat, st.rlon)))
    d = C.great_circle_km(st.rlat[r0], st.rlon[r0], st.rlat, st.rlon)
    order = np.lexsort((np.arange(st.R), d))
    mask = np.zeros(st.R, bool)
    mask[order[:n]] = True
    return mask, r0


class Terms:
    """Distances for a set of updates, before any shift, and their shift coefficients.

    ta: [n, K] stream positions of the first frame of each update (b = ta + 1);
    y1, y2: [n, K, m] pool indices.  Arrays are float64 with trailing axis R (regions)."""

    def __init__(self, st, ta, y1, y2):
        tb = ta + 1
        R = np.arange(st.R)
        self.st = st
        Qa, Qb = st.Q[ta], st.Q[tb]                                           # [n, K, R]
        self.d_ab = Qa + Qb - 2.0 * st.A[tb]
        QR1, QR2 = st.QR[y1], st.QR[y2]                                       # [n, K, m, R]
        self.d_yy = QR1 + QR2 - 2.0 * st.GR[R, y1[..., None], y2[..., None]].astype("f8")
        self.d_ay = Qa[:, :, None] + QR2 - 2.0 * st.G[ta[..., None, None], R, y2[..., None]].astype("f8")
        self.d_by = Qb[:, :, None] + QR1 - 2.0 * st.G[tb[..., None, None], R, y1[..., None]].astype("f8")
        self.c_ay = st.Ssum[ta][:, :, None] - st.SRsum[y2]                   # sum(x) - sum(y), per region
        self.c_by = st.Ssum[tb][:, :, None] - st.SRsum[y1]
        # area-weighted channel means per region [n, K, (m,) R, C]
        ma, mb = st.W[ta], st.W[tb]
        m1, m2 = st.WR[y1], st.WR[y2]
        self.rm_ab = ((ma - mb) ** 2).sum(-1)
        self.rm_yy = ((m1 - m2) ** 2).sum(-1)
        self.rm_ay = ((ma[:, :, None] - m2) ** 2).sum(-1)
        self.rm_by = ((mb[:, :, None] - m1) ** 2).sum(-1)
        self.rmc_ay = (ma[:, :, None] - m2).sum(-1)
        self.rmc_by = (mb[:, :, None] - m1).sum(-1)
        aw = st.area[:, None]                                                 # area-weighted global means
        ga, gb = (ma * aw).sum(2), (mb * aw).sum(2)                           # [n, K, C]
        g1, g2 = (m1 * aw).sum(-2), (m2 * aw).sum(-2)                         # [n, K, m, C]
        self.gm_ab = ((ga - gb) ** 2).sum(-1)
        self.gm_yy = ((g1 - g2) ** 2).sum(-1)
        self.gm_ay = ((ga[:, :, None] - g2) ** 2).sum(-1)
        self.gm_by = ((gb[:, :, None] - g1) ** 2).sum(-1)
        self.gmc_ay = (ga[:, :, None] - g2).sum(-1)
        self.gmc_by = (gb[:, :, None] - g1).sum(-1)

    def h(self, det, sigma2, mask=None, s=0.0):
        """KCUSUM increments [n, K, U] for detector det with an optional shift."""
        st = self.st
        Cc = st.C
        if det in ("global_full", "regional_full"):
            d_ay, d_by = self.d_ay, self.d_by
            if mask is not None and s != 0.0:
                add = mask * (s * s * st.nval)                                # [R]
                d_ay = d_ay + mask * (2.0 * s * self.c_ay) + add
                d_by = d_by + mask * (2.0 * s * self.c_by) + add
            d_ab, d_yy = self.d_ab, self.d_yy
            if det == "global_full":
                d_ab, d_yy = d_ab.sum(-1, keepdims=True), d_yy.sum(-1, keepdims=True)
                d_ay, d_by = d_ay.sum(-1, keepdims=True), d_by.sum(-1, keepdims=True)
        elif det == "regional_means":
            d_ab, d_yy, d_ay, d_by = self.rm_ab, self.rm_yy, self.rm_ay, self.rm_by
            if mask is not None and s != 0.0:
                d_ay = d_ay + mask * (2.0 * s * self.rmc_ay + Cc * s * s)
                d_by = d_by + mask * (2.0 * s * self.rmc_by + Cc * s * s)
        elif det == "global_means":
            d_ab, d_yy = self.gm_ab[..., None], self.gm_yy[..., None]
            d_ay, d_by = self.gm_ay[..., None], self.gm_by[..., None]
            if mask is not None and s != 0.0:
                e = s * float((mask * st.area).sum())                         # area fraction changed
                d_ay = d_ay + 2.0 * e * self.gmc_ay[..., None] + Cc * e * e
                d_by = d_by + 2.0 * e * self.gmc_by[..., None] + Cc * e * e
        else:
            raise ValueError(det)
        two = 2.0 * sigma2
        k = lambda d: np.exp(-np.maximum(d, 0.0) / two)
        return k(d_ab) + k(d_yy).mean(2) - k(d_ay).mean(2) - k(d_by).mean(2)


def bandwidths(st, rng, npairs=20000):
    """Median squared distance between pool frames, per detector unit."""
    i = rng.integers(0, st.P, npairs)
    j = rng.integers(0, st.P, npairs)
    keep = i != j
    i, j = i[keep], j[keep]
    R = np.arange(st.R)
    d = st.QR[i] + st.QR[j] - 2.0 * st.GR[R, i[:, None], j[:, None]].astype("f8")      # [n, R]
    rm = ((st.WR[i] - st.WR[j]) ** 2).sum(-1)
    aw = st.area[:, None]
    gm = (((st.WR[i] * aw).sum(1) - (st.WR[j] * aw).sum(1)) ** 2).sum(-1)
    return {"global_full": np.array([np.median(d.sum(1))]),
            "regional_full": np.median(d, axis=0),
            "global_means": np.array([np.median(gm)]),
            "regional_means": np.median(rm, axis=0)}


def draws(rng, shape, P):
    y1 = rng.integers(0, P, shape)
    y2 = rng.integers(0, P - 1, shape)
    y2 = y2 + (y2 >= y1)                       # distinct pair
    return y1, y2


def cusum_restart(g, H):
    """Continuous run with restart.  g [n, K, U] normalized increments minus kappa.
    Returns alarms per replay."""
    n, K, U = g.shape
    Z = np.zeros((n, U))
    alarms = np.zeros(n)
    for k in range(K):
        Z = np.maximum(0.0, Z + g[:, k])
        hit = Z.max(1) > H
        alarms += hit
        Z[hit] = 0.0
    return alarms


def cusum_zero_state(g, H):
    """First alarm from Z = 0.  Returns (update index or -1, alarming unit)."""
    n, K, U = g.shape
    Z = np.zeros((n, U))
    first = np.full(n, -1)
    unit = np.full(n, -1)
    live = np.ones(n, bool)
    for k in range(K):
        Z = np.maximum(0.0, Z + g[:, k])
        zmax = Z.max(1)
        hit = live & (zmax > H)
        if hit.any():
            first[hit] = k
            unit[hit] = Z[hit].argmax(1)
            live &= ~hit
            if not live.any():
                break
    return first, unit


def calibrate_threshold(g, per_year_target, years):
    """Bisection on H so that alarms per year on the calibration run match the target."""
    lo, hi = 1e-3, 1e4
    target = per_year_target * years
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        if cusum_restart(g, mid).mean() > target:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1.01:
            break
    return float(hi)                 # the smallest tested H that meets the target


def phase_evaluate(args):
    t_start = time.time()
    st = Store(args.out, in_memory=not args.memmap)
    rng = np.random.default_rng(args.seed + 1)
    m = st.meta
    upd_days = 2.0 * st.dt_h / 24.0                     # days per KCUSUM update (two frames)
    sig = bandwidths(st, rng)
    C.log("median-heuristic sigma^2: " + "; ".join(
        f"{d}: {np.median(sig[d]):.4g}" for d in DETECTORS))
    res = {"config": {k: v for k, v in vars(args).items() if k != "func"},
           "data": {k: m[k] for k in ("T", "P", "R", "C", "D", "pool_years", "calib_years", "test_years",
                                      "output_interval_hours")},
           "sigma2_median": {d: float(np.median(sig[d])) for d in DETECTORS},
           "detectors": {}, "rows": []}
    # ---------------- calibration years: continuous replays
    cal = st.positions(*m["calib_years"])
    cal = cal[cal + 1 < st.T]
    ta_cal = cal[:len(cal) - (len(cal) % 2)][0::2]
    ta_cal = ta_cal[ta_cal + 1 <= cal[-1]]
    ncal_years = len(ta_cal) * upd_days / 365.0
    ta_c = np.broadcast_to(ta_cal, (args.calib_replays, len(ta_cal)))
    y1, y2 = draws(rng, ta_c.shape + (args.ref_pairs,), st.P)
    terms_cal = Terms(st, np.ascontiguousarray(ta_c), y1, y2)
    # ---------------- test years: zero-state start times and continuous null run
    test = st.positions(*m["test_years"])
    K = int(round(args.horizon_days / upd_days))
    first_ok, last_ok = test[0], test[-1] - 2 * K
    if last_ok <= first_ok:
        raise SystemExit("test years too short for the horizon")
    starts = first_ok + 2 * rng.integers(0, (last_ok - first_ok) // 2, args.cases)
    ta_z = starts[:, None] + 2 * np.arange(K)[None]
    y1z, y2z = draws(rng, ta_z.shape + (args.ref_pairs,), st.P)
    terms_z = Terms(st, ta_z, y1z, y2z)
    tst = test[:len(test) - (len(test) % 2)][0::2]
    tst = tst[tst + 1 <= test[-1]]
    ta_t = np.broadcast_to(tst, (args.calib_replays, len(tst)))
    y1t, y2t = draws(rng, ta_t.shape + (args.ref_pairs,), st.P)
    terms_t = Terms(st, np.ascontiguousarray(ta_t), y1t, y2t)
    ntest_years = len(tst) * upd_days / 365.0
    C.log(f"calibration: {len(ta_cal)} updates ({ncal_years:.1f} years) x {args.calib_replays} replays; "
          f"test: {args.cases} start times, horizon {K} updates ({args.horizon_days} days)")
    shift_sets = []
    for ci, centre in enumerate(args.centres):
        for n in args.regions_changed:
            mask, r0 = grow_set(st, centre, n)
            shift_sets.append((ci, centre, n, mask, float(st.area[mask].sum())))
    for det in DETECTORS:
        t0 = time.time()
        s2 = sig[det]
        h_cal = terms_cal.h(det, s2)
        mu0, sd0 = h_cal.mean(axis=(0, 1)), h_cal.std(axis=(0, 1))
        sd0 = np.where(sd0 > 0, sd0, 1.0)
        norm = lambda h: (h - mu0) / sd0 - args.kappa
        H = calibrate_threshold(norm(h_cal), args.false_alarms_per_year, ncal_years)
        cal_rate = cusum_restart(norm(h_cal), H).mean() / ncal_years
        test_rate = cusum_restart(norm(terms_t.h(det, s2)), H).mean() / ntest_years
        first0, _ = cusum_zero_state(norm(terms_z.h(det, s2)), H)
        p_false = float((first0 >= 0).mean())
        d = {"label": LABELS[det], "units": int(len(s2)), "H": H,
             "null_increment_mean_median": float(np.median(mu0)), "null_increment_sd_median": float(np.median(sd0)),
             "false_alarms_per_year_calibration": float(cal_rate),
             "false_alarms_per_year_test_no_shift": float(test_rate),
             "p_alarm_within_horizon_no_shift": p_false}
        res["detectors"][det] = d
        C.log(f"{det}: H={H:.2f}; false alarms/yr calibration {cal_rate:.2f}, test {test_rate:.2f}; "
              f"P(alarm within {args.horizon_days} d, no shift) = {p_false:.2f}")
        for ci, centre, n, mask, area in shift_sets:
            for s in args.shifts:
                first, unit = cusum_zero_state(norm(terms_z.h(det, s2, mask=mask.astype("f8"), s=s)), H)
                det_ok = first >= 0
                delay = np.where(det_ok, (first + 1) * upd_days, np.inf)
                med = float(np.quantile(delay, 0.5, method="nearest"))
                q1, q3 = (float(np.quantile(delay, q, method="nearest")) for q in (0.25, 0.75))
                row = {"detector": det, "centre": list(centre), "regions_changed": n, "area_fraction": area,
                       "value_fraction": float(st.nval[mask].sum() / st.nval.sum()), "shift_sd": s,
                       "p_detect": float(det_ok.mean()), "p_false_no_shift": p_false,
                       "median_delay_days": med if np.isfinite(med) else None,
                       "q25_delay_days": q1 if np.isfinite(q1) else None,
                       "q75_delay_days": q3 if np.isfinite(q3) else None}
                if det.startswith("regional") and det_ok.any():
                    row["localized_fraction"] = float(mask[unit[det_ok]].mean())
                res["rows"].append(row)
        C.log(f"{det}: {len(shift_sets) * len(args.shifts)} shift settings in {time.time()-t0:.0f}s")
    res["min_detectable_shift"] = min_detectable(res["rows"], args)
    res["seconds"] = time.time() - t_start
    C.save_json(res, os.path.join(args.out, "inject_results.json"))
    with open(os.path.join(args.out, "inject_table.csv"), "w", newline="") as f:
        cols = ["detector", "centre", "regions_changed", "area_fraction", "value_fraction", "shift_sd",
                "p_detect", "p_false_no_shift", "median_delay_days", "q25_delay_days", "q75_delay_days",
                "localized_fraction"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in res["rows"]:
            w.writerow({k: r.get(k) for k in cols})
    figures(res, args)
    C.log(f"evaluate done in {time.time()-t_start:.0f}s: {os.path.join(args.out, 'inject_results.json')}")


def min_detectable(rows, args):
    """Smallest shift whose median delay is at most --delay-target-days (log-linear interpolation).
    None if no tested shift reaches it."""
    out = []
    keys = sorted({(r["detector"], tuple(r["centre"]), r["regions_changed"]) for r in rows})
    for det, centre, n in keys:
        rr = sorted([r for r in rows if r["detector"] == det and tuple(r["centre"]) == centre
                     and r["regions_changed"] == n], key=lambda r: r["shift_sd"])
        s = np.array([r["shift_sd"] for r in rr])
        dl = np.array([r["median_delay_days"] if r["median_delay_days"] is not None else np.inf for r in rr])
        ok = dl <= args.delay_target_days
        val = None
        if ok.any():
            i = int(np.argmax(ok))
            if i == 0:
                val = float(s[0])
            else:
                a, b = dl[i - 1], dl[i]
                if np.isfinite(a) and a != b:
                    t = (a - args.delay_target_days) / (a - b)
                    val = float(np.exp(np.log(s[i - 1]) + t * (np.log(s[i]) - np.log(s[i - 1]))))
                else:
                    val = float(s[i])
        out.append({"detector": det, "centre": list(centre), "regions_changed": n,
                    "area_fraction": rr[0]["area_fraction"], "value_fraction": rr[0]["value_fraction"],
                    "min_shift_sd": val,
                    "at_or_below_smallest_tested": bool(ok.any() and int(np.argmax(ok)) == 0)})
    return out


def figures(res, args):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker
    except Exception as e:  # pragma: no cover
        C.log(f"figures skipped: {e}")
        return
    colors = {"global_full": "#1f77b4", "regional_full": "#d62728", "global_means": "#7fb2e5",
              "regional_means": "#f4a582"}
    styles = {"global_full": "-", "regional_full": "-", "global_means": "--", "regional_means": "--"}
    mds = res["min_detectable_shift"]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for det in DETECTORS:
        ns = sorted({r["regions_changed"] for r in mds})
        xs, ys = [], []
        for n in ns:
            v = [r["min_shift_sd"] for r in mds if r["detector"] == det and r["regions_changed"] == n]
            a = [r["value_fraction"] for r in mds if r["detector"] == det and r["regions_changed"] == n]
            v = [x if x is not None else np.nan for x in v]
            if np.all(np.isnan(v)):
                continue
            xs.append(np.mean(a))
            ys.append(np.nanmedian(v))
        if xs:
            ax.plot(xs, ys, styles[det], marker="o", ms=3, color=colors[det], label=LABELS[det])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Fraction of the frame changed")
    ax.set_ylabel(f"Shift detected within\n{args.delay_target_days:g} days (median, SD)")
    ax.legend(fontsize=6, frameon=False)
    ax.grid(alpha=0.3, which="both", lw=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig_inject_mds.pdf"))
    plt.close(fig)
    rows = res["rows"]
    ns = sorted({r["regions_changed"] for r in rows})
    pick = [n for n in (1, 9, 72) if n in ns] or ns[:3]
    fig, axs = plt.subplots(1, len(pick), figsize=(7.0, 2.3), sharex=True, sharey=True)
    axs = np.atleast_1d(axs)
    for ax, n in zip(axs, pick):
        for det in DETECTORS:
            ss = sorted({r["shift_sd"] for r in rows})
            med = []
            for s in ss:
                v = [r["median_delay_days"] for r in rows if r["detector"] == det and r["regions_changed"] == n
                     and r["shift_sd"] == s]
                v = [x if x is not None else np.nan for x in v]
                med.append(np.nanmedian(v) if not np.all(np.isnan(v)) else np.nan)
            ax.plot(ss, med, styles[det], marker="o", ms=3, color=colors[det], label=LABELS[det])
        ax.set_xscale("log")
        ticks = [t for t in (0.05, 0.1, 0.2, 0.5, 1.0) if min(args.shifts) <= t <= max(args.shifts)]
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f"{n} region{'s' if n > 1 else ''} changed", fontsize=8)
        ax.set_xlabel("Shift (SD)")
        ax.axhline(args.horizon_days, color="0.6", lw=0.6, ls=":")
        ax.grid(alpha=0.3, lw=0.4)
    axs[0].set_ylabel("Median delay (days)")
    axs[-1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig_inject_delay.pdf"))
    plt.close(fig)


# ==========================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="phase", required=True)
    g = sub.add_parser("gram", help="read frames once and store per-region inner products")
    g.add_argument("--index", required=True)
    g.add_argument("--clim", required=True, help="climatology.npz written by characterize.py pass 1")
    g.add_argument("--out", required=True)
    g.add_argument("--var-map")
    g.add_argument("--layers", type=int, nargs="+", default=[1, 4, 7])
    g.add_argument("--region-deg", type=float, default=30.0)
    g.add_argument("--pool-years", type=int, nargs=2, default=[2001, 2005])
    g.add_argument("--calib-years", type=int, nargs=2, default=[2006, 2010])
    g.add_argument("--test-years", type=int, nargs=2, default=[2011, 2020])
    g.add_argument("--pool", type=int, default=1460, help="reference-pool frames")
    g.add_argument("--workers", type=int, default=64)
    g.add_argument("--blocks-per-worker", type=int, default=2)
    g.add_argument("--chunk", type=int, default=40)
    g.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("evaluate", help="calibrate and replay detectors from the stored arrays")
    e.add_argument("--out", required=True)
    e.add_argument("--centres", type=float, nargs=2, action="append",
                   help="lat lon of the centre region of a shift set (repeatable)")
    e.add_argument("--regions-changed", type=int, nargs="+", default=[1, 2, 4, 9, 18, 36, 72])
    e.add_argument("--shifts", type=float, nargs="+", default=[0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0])
    e.add_argument("--cases", type=int, default=200, help="start times in the test years")
    e.add_argument("--horizon-days", type=float, default=180.0)
    e.add_argument("--delay-target-days", type=float, default=30.0)
    e.add_argument("--false-alarms-per-year", type=float, default=1.0)
    e.add_argument("--kappa", type=float, default=0.25)
    e.add_argument("--ref-pairs", type=int, default=1, help="reference pairs per update (1 = published)")
    e.add_argument("--calib-replays", type=int, default=8)
    e.add_argument("--memmap", action="store_true", help="do not load the stream arrays into memory")
    e.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.phase == "gram":
        phase_gram(args)
    else:
        if not args.centres:
            args.centres = [[15.0, 225.0], [45.0, 315.0], [-45.0, 75.0], [75.0, 105.0]]
        args.centres = [tuple(c) for c in args.centres]
        phase_evaluate(args)


if __name__ == "__main__":
    main()
