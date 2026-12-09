#!/usr/bin/env python3
"""Detection of injected regional shifts on EAMv3 frames: KCUSUM (four configurations) and
baselines, with a fixed or a rolling reference, at several false-alarm operating points.

Detectors
  KCUSUM (Flynn and Yoo update, calibrated drift and threshold; as in inject_eval.py)
    global_full     one statistic on the whole frame (842,400 values)
    regional_full   one statistic per region on its values; alarm when any region alarms
    global_means    one statistic on the 13 area-weighted global channel means
    regional_means  one statistic per region on its 13 area-weighted channel means
  Baselines, on daily means (one observation per day)
    mcusum_global, mcusum_regional
        multivariate CUSUM of Crosier on the 13 channel means of the globe or of each region,
        whitened by the reference mean and covariance and prewhitened by a lag-1 filter
    ocd_regional
        ocd (Chen, Wang and Samworth) on the 72 x 13 regional channel means, standardized by the
        reference mean and SD and prewhitened; each of its three statistics (diagonal, dense and
        sparse off-diagonal) receives one third of the false-alarm budget

Reference modes (where reference frames, means and covariances come from)
  fixed:Y0-Y1   frames of the years Y0 to Y1 (inject_eval.py used 2001-2005)
  rolling:W     frames of the W years that end `gap` days before the update; with gap equal
                to the detection horizon, no reference frame can carry an injected shift
Operating points
  thresholds are set on calibration years, restarting after each alarm, for each target
  number of false alarms per year (default 1, 0.2 and 0.1: one per year, per 5 years and
  per 10 years); test years report the achieved false-alarm rate, the probability of a
  false alarm within the horizon from a random start, and the detection delay.

Phase "gram" reads every needed frame once and stores per region: inner products of each
stream frame with each pool frame (pool: one 00 UTC frame every `pool-stride-days` days of
the pool years), squared norms, channel sums, area-weighted channel means, adjacent and
lagged inner products.  Phase "evaluate" reads no frames.

Shift kinds (--shift-kinds)
  mean     every value of the changed regions moves by +s standard deviations (the default)
  dipole   within each changed region, values in the western half of its longitudes move by +s and
           values in the eastern half by -s, in every channel.  Each latitude row has as many cells
           in each half, so every area-weighted channel mean is unchanged: detectors that work on
           channel means (KCUSUM on means, MCUSUM, ocd) cannot see this shift at all, by construction.
           It models a displacement inside a region (a band or front moving east or west) that leaves
           the regional averages as they were.  Needs phase "proj" (one more pass over the frames).

Usage (see slurm/07_detect_gram.sh, slurm/08_detect_eval.sh and slurm/34_detect_dipole.sh):
  python detect_eval.py gram --index IDX --clim CLIM --out DIR
  python detect_eval.py proj --index IDX --clim CLIM --out DIR      (after gram; for dipole shifts)
  python detect_eval.py evaluate --out DIR [--shift-kinds mean dipole]
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import time
import zlib

import numpy as np

import common as C

G = {}

KC = ["global_full", "regional_full", "global_means", "regional_means"]
BASE = ["mcusum_global", "mcusum_regional", "ocd_regional"]
LABELS = {"global_full": "KCUSUM, global, full frame", "regional_full": "KCUSUM, regional, full values",
          "global_means": "KCUSUM, global, channel means", "regional_means": "KCUSUM, regional, channel means",
          "mcusum_global": "MCUSUM, global channel means", "mcusum_regional": "MCUSUM, regional channel means",
          "ocd_regional": "ocd, regional channel means"}
HOUR = 3600.0


# ==========================================================================
# Phase 1: gram
# ==========================================================================
def setup(args):
    index = C.load_json(args.index)
    all_vars = sorted({v for f in index["files"] if "vars" in f for v in f["vars"]})
    override = C.load_json(args.var_map) if args.var_map else None
    channels = C.resolve_channels(all_vars, layers=args.layers, override=override)
    tl = C.Timeline(index, [v for _, v in channels])
    lat, lon, gw, _ = C.find_grid(index, channels[0][1])
    nlat, nlon = len(lat), len(lon)
    ncell, nchan = nlat * nlon, len(channels)
    clim = C.FittedClimatology.load(args.clim)
    if clim.a.shape[2] != nchan * ncell:
        raise SystemExit("climatology does not match the frame")
    regions = C.make_regions(lat, lon, args.region_deg)
    wflat = C.area_weights(lat, nlon, gw).ravel()
    cols, offs, wr = [], [0], []
    for reg in regions:
        cells = np.sort(reg["cells"])
        cols.append(np.concatenate([c * ncell + cells for c in range(nchan)]))
        offs.append(offs[-1] + len(cols[-1]))
        wr.append(wflat[cells] / wflat[cells].sum())
    G.update(dict(index=index, channels=channels, tl=tl, lat=lat, lon=lon, nchan=nchan, ncell=ncell,
                  regions=regions, R=len(regions), perm=np.concatenate(cols), offs=np.array(offs),
                  clim=clim, args=args, wflat=wflat, wr=wr))


def standardize(fr, gidx):
    tl, clim = G["tl"], G["clim"]
    X = fr.reshape(len(gidx), -1)
    mu, inv = clim.mean_sd(tl.doy[gidx], tl.hour[gidx])
    z = np.nan_to_num((np.where(np.isfinite(X), X, mu) - mu) * inv)
    return np.ascontiguousarray(z[:, G["perm"]])


def region_stats(z):
    R, offs, nchan = G["R"], G["offs"], G["nchan"]
    n = len(z)
    Q, S, W = np.empty((n, R)), np.empty((n, R, nchan)), np.empty((n, R, nchan))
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
    ch = G["args"].chunk
    for i in range(0, len(gidx), ch):
        g = gidx[i:i + ch]
        mm[pos[i:i + ch]] = standardize(rdr.read(g), g)
    mm.flush()
    rdr.close()
    return rdr.bytes_read


def _pool_gram_worker(r):
    a = G["pool_r"][r]
    GR = np.memmap(G["gr_path"], dtype="f4", mode="r+", shape=(G["R"], G["P"], G["P"]))
    GR[r] = a @ a.T
    GR.flush()
    return r


def _means_worker(job):
    """Area-weighted channel means only (frames outside the stream)."""
    gidx, mpos = job
    rdr = C.FrameReader(G["tl"], G["channels"])
    Wm = np.memmap(G["wm_path"], dtype="f8", mode="r+", shape=(G["TM"], G["R"], G["nchan"]))
    ch = G["args"].chunk
    for i in range(0, len(gidx), ch):
        g = gidx[i:i + ch]
        _, _, W = region_stats(standardize(rdr.read(g), g))
        Wm[mpos[i:i + ch]] = W
    Wm.flush()
    rdr.close()
    return rdr.bytes_read


def _stream_worker(job):
    gidx, pos, mpos = job
    a, R, P, nchan, L = G["args"], G["R"], G["P"], G["nchan"], G["L"]
    offs, pool_r = G["offs"], G["pool_r"]
    T = G["T"]
    Gm = np.memmap(G["g_path"], dtype="f4", mode="r+", shape=(T, R, P))
    Qm = np.memmap(G["q_path"], dtype="f8", mode="r+", shape=(T, R))
    Am = np.memmap(G["a_path"], dtype="f8", mode="r+", shape=(T, R))
    Sm = np.memmap(G["s_path"], dtype="f8", mode="r+", shape=(T, R, nchan))
    Wm = np.memmap(G["wm_path"], dtype="f8", mode="r+", shape=(G["TM"], R, nchan))
    Lm = np.memmap(G["lag_path"], dtype="f4", mode="r+", shape=(T, R, L)) if L else None
    rdr = C.FrameReader(G["tl"], G["channels"])
    g0 = int(gidx[0])
    nb = max(L, 1)
    back = np.arange(max(0, g0 - nb), g0)
    hist = list(standardize(rdr.read(back), back)) if len(back) else []      # previous frames, oldest first
    for i in range(0, len(gidx), a.chunk):
        g, p, mp_ = gidx[i:i + a.chunk], pos[i:i + a.chunk], mpos[i:i + a.chunk]
        z = standardize(rdr.read(g), g)
        Q, S, W = region_stats(z)
        n = len(g)
        blk = np.empty((n, R, P), "f4")
        Aj = np.zeros((n, R))
        lag = np.zeros((n, R, L), "f4") if L else None
        nh = len(hist)
        seq = np.concatenate([np.array(hist).reshape(nh, -1), z]) if nh else z      # [nh + n, D]
        for r in range(R):
            sl = slice(offs[r], offs[r + 1])
            zr = z[:, sl]
            blk[:, r] = zr @ pool_r[r].T
            sr = seq[:, sl].astype("f8")
            zr8 = zr.astype("f8")
            for l in range(1, max(L, 1) + 1):
                k0 = max(0, l - nh)                       # frames with a predecessor at lag l
                if k0 >= n:
                    continue
                prod = np.einsum("ij,ij->i", zr8[k0:], sr[nh + k0 - l:nh + n - l])
                if l == 1:
                    Aj[k0:, r] = prod
                if L:
                    lag[k0:, r, l - 1] = prod
        hist = (hist + list(z))[-nb:]
        Gm[p], Qm[p], Am[p], Sm[p], Wm[mp_] = blk, Q, Aj, S, W
        if L:
            Lm[p] = lag
    for m in (Gm, Qm, Am, Sm, Wm) + ((Lm,) if L else ()):
        m.flush()
    rdr.close()
    return rdr.bytes_read


def blocks_of(n, nblocks):
    return [b for b in np.array_split(np.arange(n), max(1, nblocks)) if len(b)]


def dipole_patterns():
    """Per region, in the region's column order (channel-major, cells sorted): +1 for cells in the
    western half of the region's longitude columns, -1 in the eastern half, 0 for a middle column
    when the count is odd.  Returns the list of float32 vectors and the largest |area-weighted mean|."""
    nlon, nchan, wr = len(G["lon"]), G["nchan"], G["wr"]
    pats, worst = [], 0.0
    for r, reg in enumerate(G["regions"]):
        cells = np.sort(reg["cells"])
        col = cells % nlon
        ucol = np.unique(col)
        lon_of = np.mod(np.asarray(G["lon"], "f8")[ucol], 360.0)
        order = ucol[np.argsort(lon_of)]
        half = len(order) // 2
        sign = np.zeros(nlon, "f4")
        sign[order[:half]] = 1.0
        sign[order[len(order) - half:]] = -1.0
        pc = sign[col]
        worst = max(worst, abs(float(pc @ wr[r])))
        pats.append(np.tile(pc, nchan).astype("f4"))
    return pats, worst


def _proj_worker(job):
    gidx, pos, which = job
    rdr = C.FrameReader(G["tl"], G["channels"])
    n_out = G["T"] if which == "stream" else G["P"]
    mm = np.memmap(G[f"proj_{which}_path"], dtype="f8", mode="r+", shape=(n_out, G["R"]))
    offs, pats, ch = G["offs"], G["pats"], G["args"].chunk
    for i in range(0, len(gidx), ch):
        g = gidx[i:i + ch]
        z = standardize(rdr.read(g), g)
        out = np.empty((len(g), G["R"]))
        for r in range(G["R"]):
            out[:, r] = z[:, offs[r]:offs[r + 1]].astype("f8") @ pats[r]
        mm[pos[i:i + ch]] = out
    mm.flush()
    rdr.close()
    return rdr.bytes_read


def phase_proj(args):
    """Projections of every stream and pool frame of an existing gram store on the dipole patterns."""
    t_start = time.time()
    setup(args)
    out = args.out
    pool_g = np.load(os.path.join(out, "pool_stats.npz"))["gidx"]
    stream_g = np.load(os.path.join(out, "stream_meta.npz"))["gidx"]
    meta = C.load_json(os.path.join(out, "gram_meta.json"))
    if meta["R"] != G["R"] or meta["D"] != G["nchan"] * G["ncell"]:
        raise SystemExit("the gram store was made with other regions or channels; use the same options")
    pats, worst = dipole_patterns()
    C.log(f"dipole patterns for {G['R']} regions; largest |area-weighted mean| of a pattern {worst:.2e}")
    if worst > 1e-5:
        raise SystemExit("a pattern changes an area-weighted mean; regions need an even number of columns")
    G.update(pats=pats, T=len(stream_g), P=len(pool_g))
    for which, g in (("stream", stream_g), ("pool", pool_g)):
        G[f"proj_{which}_path"] = os.path.join(out, f"proj_dipole_{which}.f64")
        np.memmap(G[f"proj_{which}_path"], dtype="f8", mode="w+", shape=(len(g), G["R"])).flush()
    t0 = time.time()
    jobs = [(pool_g[b], b, "pool") for b in blocks_of(len(pool_g), args.workers)]
    jobs += [(stream_g[b], b, "stream") for b in blocks_of(len(stream_g), args.workers * args.blocks_per_worker)]
    with mp.get_context("fork").Pool(args.workers) as pool:
        nb = sum(pool.map(_proj_worker, jobs))
    np.save(os.path.join(out, "proj_dipole_norm2.npy"), np.array([float(p @ p) for p in pats]))
    C.log(f"proj: {len(stream_g)} stream and {len(pool_g)} pool frames, {nb/1e9:.1f} GB in {time.time()-t0:.0f}s; "
          f"phase done in {time.time()-t_start:.0f}s")


def phase_gram(args):
    t_start = time.time()
    setup(args)
    tl, R, nchan = G["tl"], G["R"], G["nchan"]
    D = nchan * G["ncell"]
    out = args.out
    os.makedirs(out, exist_ok=True)
    # pool: one 00 UTC frame every stride days of the pool years
    cand = tl.indices_for_years(*args.pool_years)
    cand = cand[tl.hour[cand] == 0]
    day = np.floor(tl.hours[cand] / 24.0).astype(np.int64)
    pool_g = cand[(day - day[0]) % args.pool_stride_days == 0]
    P = len(pool_g)
    stream_g = tl.indices_for_years(*args.stream_years)
    means_g = tl.indices_for_years(*args.means_years)
    for name, g in (("stream", stream_g), ("means", means_g)):
        if len(g) == 0 or np.any(np.diff(g) != 1):
            raise SystemExit(f"{name} years are empty or not contiguous")
    if stream_g[0] < means_g[0] or stream_g[-1] > means_g[-1]:
        raise SystemExit("means years must contain the stream years")
    T, TM, L = len(stream_g), len(means_g), args.lags
    G.update(D=D, P=P, T=T, TM=TM, L=L)
    C.log(f"{R} regions, D={D:,}; pool {P} frames ({args.pool_years}, every {args.pool_stride_days} d at 00 UTC); "
          f"stream {T} frames {args.stream_years}; means {TM} frames {args.means_years}; lags {L}")
    G["pool_path"] = os.path.join(out, "pool_z.f32")
    np.memmap(G["pool_path"], dtype="f4", mode="w+", shape=(P, D)).flush()
    t0 = time.time()
    jobs = [(pool_g[b], b) for b in blocks_of(P, args.workers)]
    with mp.get_context("fork").Pool(args.workers) as pool:
        nb = sum(pool.map(_pool_worker, jobs))
    C.log(f"pool: {nb/1e9:.1f} GB in {time.time()-t0:.0f}s")
    pz = np.array(np.memmap(G["pool_path"], dtype="f4", mode="r", shape=(P, D)))
    offs = G["offs"]
    G["pool_r"] = [np.ascontiguousarray(pz[:, offs[r]:offs[r + 1]]) for r in range(R)]
    QR, SR, WR = region_stats(pz)
    del pz
    G["gr_path"] = os.path.join(out, "gram_pool.f32")
    np.memmap(G["gr_path"], dtype="f4", mode="w+", shape=(R, P, P)).flush()
    with mp.get_context("fork").Pool(args.workers) as pool:
        pool.map(_pool_gram_worker, range(R))
    arrays = [("g", (T, R, P), "f4"), ("q", (T, R), "f8"), ("a", (T, R), "f8"), ("s", (T, R, nchan), "f8")]
    if L:
        arrays.append(("lag", (T, R, L), "f4"))
    for k, shape, dt in arrays:
        G[f"{k}_path"] = os.path.join(out, f"stream_{k}.{'f32' if dt == 'f4' else 'f64'}")
        np.memmap(G[f"{k}_path"], dtype=dt, mode="w+", shape=shape).flush()
    G["wm_path"] = os.path.join(out, "means_w.f64")
    np.memmap(G["wm_path"], dtype="f8", mode="w+", shape=(TM, R, nchan)).flush()
    off = int(stream_g[0] - means_g[0])
    t0 = time.time()
    jobs = [(stream_g[b], b, b + off) for b in blocks_of(T, args.workers * args.blocks_per_worker)]
    with mp.get_context("fork").Pool(args.workers) as pool:
        nb = sum(pool.map(_stream_worker, jobs))
    C.log(f"stream: {T} frames, {nb/1e9:.1f} GB in {time.time()-t0:.0f}s")
    extra = np.concatenate([np.arange(0, off), np.arange(off + T, TM)]).astype(np.int64)
    if len(extra):
        jobs = [(means_g[extra[b]], extra[b]) for b in blocks_of(len(extra), args.workers)]
        with mp.get_context("fork").Pool(args.workers) as pool:
            nb = sum(pool.map(_means_worker, jobs))
        C.log(f"means outside the stream: {len(extra)} frames, {nb/1e9:.1f} GB")
    wflat = G["wflat"]
    regs = [{"id": r, "lat": reg["lat"], "lon": reg["lon"], "cells": int(len(reg["cells"])),
             "values": int(offs[r + 1] - offs[r]), "area_fraction": float(wflat[reg["cells"]].sum())}
            for r, reg in enumerate(G["regions"])]
    np.savez(os.path.join(out, "pool_stats.npz"), QR=QR, SR=SR, WR=WR, gidx=pool_g, hours=tl.hours[pool_g],
             year=tl.year[pool_g])
    np.savez(os.path.join(out, "stream_meta.npz"), gidx=stream_g, year=tl.year[stream_g], hours=tl.hours[stream_g],
             month=tl.month[stream_g])
    np.savez(os.path.join(out, "means_meta.npz"), gidx=means_g, year=tl.year[means_g], hours=tl.hours[means_g],
             month=tl.month[means_g])
    C.save_json({"T": T, "TM": TM, "P": P, "R": R, "C": nchan, "D": D, "L": L,
                 "channels": [lab for lab, _ in G["channels"]], "output_interval_hours": tl.step_hours(),
                 "pool_years": args.pool_years, "pool_stride_days": args.pool_stride_days,
                 "stream_years": args.stream_years, "means_years": args.means_years,
                 "clim": os.path.abspath(args.clim), "regions": regs,
                 "seconds_total": time.time() - t_start}, os.path.join(out, "gram_meta.json"))
    os.remove(G["pool_path"])
    C.log(f"gram phase done in {time.time()-t_start:.0f}s")


# ==========================================================================
# Phase 2: evaluate
# ==========================================================================
class Store:
    def __init__(self, out, in_memory=True):
        m = C.load_json(os.path.join(out, "gram_meta.json"))
        self.meta = m
        T, P, R, Cc, TM = m["T"], m["P"], m["R"], m["C"], m["TM"]
        self.T, self.P, self.R, self.C, self.TM = T, P, R, Cc, TM
        ld = (lambda a: np.array(a)) if in_memory else (lambda a: a)
        f = lambda n: os.path.join(out, n)
        self.G = ld(np.memmap(f("stream_g.f32"), dtype="f4", mode="r", shape=(T, R, P)))
        self.Q = np.array(np.memmap(f("stream_q.f64"), dtype="f8", mode="r", shape=(T, R)))
        self.A = np.array(np.memmap(f("stream_a.f64"), dtype="f8", mode="r", shape=(T, R)))
        self.S = np.array(np.memmap(f("stream_s.f64"), dtype="f8", mode="r", shape=(T, R, Cc)))
        self.GR = ld(np.memmap(f("gram_pool.f32"), dtype="f4", mode="r", shape=(R, P, P)))
        self.WM = np.array(np.memmap(f("means_w.f64"), dtype="f8", mode="r", shape=(TM, R, Cc)))
        ps = np.load(f("pool_stats.npz"))
        self.QR, self.SR, self.WR = ps["QR"], ps["SR"], ps["WR"]
        self.ph, self.pyear = ps["hours"], ps["year"]
        sm = np.load(f("stream_meta.npz"))
        self.sh, self.year, self.month = sm["hours"], sm["year"], sm["month"]
        mm = np.load(f("means_meta.npz"))
        self.mh, self.myear = mm["hours"], mm["year"]
        self.moff = int(np.searchsorted(self.mh, self.sh[0]))
        self.W = self.WM[self.moff:self.moff + T]
        self.dt_h = float(m["output_interval_hours"])
        self.nval = np.array([g["values"] for g in m["regions"]], "f8")
        self.area = np.array([g["area_fraction"] for g in m["regions"]])
        self.Ssum = self.S.sum(axis=2)
        self.SRsum = self.SR.sum(axis=2)
        pf = f("proj_dipole_stream.f64")
        if os.path.exists(pf):
            self.PS = np.array(np.memmap(pf, dtype="f8", mode="r", shape=(T, R)))
            self.PP = np.array(np.memmap(f("proj_dipole_pool.f64"), dtype="f8", mode="r", shape=(P, R)))
            self.pnorm2 = np.load(f("proj_dipole_norm2.npy"))
        else:
            self.PS = None
        self.rlat = np.array([np.mean(g["lat"]) for g in m["regions"]])
        self.rlon = np.array([np.mean(g["lon"]) for g in m["regions"]])
        # daily means for the baselines (days with all four frames)
        day = np.floor(self.mh / 24.0).astype(np.int64)
        d0 = day[0]
        di = day - d0
        nd = int(di[-1]) + 1
        cnt = np.bincount(di, minlength=nd)
        X = np.zeros((nd, R, Cc))
        np.add.at(X, di, self.WM)
        good = cnt > 0
        X[good] /= cnt[good, None, None]
        self.dday = np.arange(nd) + d0                      # day number (hours / 24)
        self.dX = X                                          # [days, R, C] regional channel means
        self.dGX = np.einsum("drc,r->dc", X, self.area)      # global channel means
        self.dyear = self.myear[np.searchsorted(day, self.dday)]

    def positions(self, y0, y1):
        return np.nonzero((self.year >= y0) & (self.year <= y1))[0]

    def days(self, y0, y1):
        return np.nonzero((self.dyear >= y0) & (self.dyear <= y1))[0]


def parse_mode(s):
    kind, val = s.split(":")
    if kind == "fixed":
        y0, y1 = (int(v) for v in val.split("-"))
        return {"name": s, "kind": "fixed", "years": (y0, y1)}
    return {"name": s, "kind": "rolling", "W": float(val)}


def pool_window(st, mode, t_hours, gap_days):
    """Pool index range [lo, hi) of the reference frames for updates at times t_hours."""
    t_hours = np.asarray(t_hours, "f8")
    if mode["kind"] == "fixed":
        sel = np.nonzero((st.pyear >= mode["years"][0]) & (st.pyear <= mode["years"][1]))[0]
        return np.full(t_hours.shape, sel[0]), np.full(t_hours.shape, sel[-1] + 1)
    hi = np.searchsorted(st.ph, t_hours - gap_days * 24.0, side="right")
    lo = np.searchsorted(st.ph, t_hours - (gap_days + 365.0 * mode["W"]) * 24.0, side="left")
    return lo, hi


def draws(rng, lo, hi, m):
    """y1, y2 [..., m] uniform in [lo, hi), distinct."""
    lo = np.asarray(lo)[..., None]
    hi = np.asarray(hi)[..., None]
    span = hi - lo
    if np.any(span < 2):
        raise SystemExit("a reference window holds fewer than two pool frames; lower the stride or widen W")
    shape = np.broadcast(lo, np.empty(lo.shape[:-1] + (m,))).shape
    y1 = lo + np.floor(rng.random(shape) * span).astype(np.int64)
    y2 = lo + np.floor(rng.random(shape) * (span - 1)).astype(np.int64)
    y2 = y2 + (y2 >= y1)
    return y1, y2


def grow_set(st, centre, n):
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
    """KCUSUM distances for updates ta [n, K] (b = ta + 1) with pool draws y1, y2 [n, K, m]."""

    def __init__(self, st, ta, y1, y2):
        tb = ta + 1
        R = np.arange(st.R)
        self.st = st
        Qa, Qb = st.Q[ta], st.Q[tb]
        self.d_ab = Qa + Qb - 2.0 * st.A[tb]
        QR1, QR2 = st.QR[y1], st.QR[y2]
        self.d_yy = QR1 + QR2 - 2.0 * st.GR[R, y1[..., None], y2[..., None]].astype("f8")
        self.d_ay = Qa[:, :, None] + QR2 - 2.0 * st.G[ta[..., None, None], R, y2[..., None]].astype("f8")
        self.d_by = Qb[:, :, None] + QR1 - 2.0 * st.G[tb[..., None, None], R, y1[..., None]].astype("f8")
        self.c_ay = st.Ssum[ta][:, :, None] - st.SRsum[y2]
        self.c_by = st.Ssum[tb][:, :, None] - st.SRsum[y1]
        if st.PS is not None:
            self.p_ay = st.PS[ta][:, :, None] - st.PP[y2]
            self.p_by = st.PS[tb][:, :, None] - st.PP[y1]
        ma, mb = st.W[ta], st.W[tb]
        m1, m2 = st.WR[y1], st.WR[y2]
        self.rm_ab = ((ma - mb) ** 2).sum(-1)
        self.rm_yy = ((m1 - m2) ** 2).sum(-1)
        self.rm_ay = ((ma[:, :, None] - m2) ** 2).sum(-1)
        self.rm_by = ((mb[:, :, None] - m1) ** 2).sum(-1)
        self.rmc_ay = (ma[:, :, None] - m2).sum(-1)
        self.rmc_by = (mb[:, :, None] - m1).sum(-1)
        aw = st.area[:, None]
        ga, gb = (ma * aw).sum(2), (mb * aw).sum(2)
        g1, g2 = (m1 * aw).sum(-2), (m2 * aw).sum(-2)
        self.gm_ab = ((ga - gb) ** 2).sum(-1)
        self.gm_yy = ((g1 - g2) ** 2).sum(-1)
        self.gm_ay = ((ga[:, :, None] - g2) ** 2).sum(-1)
        self.gm_by = ((gb[:, :, None] - g1) ** 2).sum(-1)
        self.gmc_ay = (ga[:, :, None] - g2).sum(-1)
        self.gmc_by = (gb[:, :, None] - g1).sum(-1)

    def h(self, det, sigma2, mask=None, s=0.0, kind="mean"):
        st, Cc = self.st, self.st.C
        if kind == "dipole" and not det.endswith("_full"):
            mask, s = None, 0.0                       # channel means do not change: the shift is invisible
        if det in ("global_full", "regional_full"):
            d_ay, d_by = self.d_ay, self.d_by
            if mask is not None and s != 0.0:
                if kind == "dipole":                  # ||a + s p - y||^2 = d_ay + 2 s <a - y, p> + s^2 ||p||^2
                    add = mask * (s * s * st.pnorm2)
                    d_ay = d_ay + mask * (2.0 * s * self.p_ay) + add
                    d_by = d_by + mask * (2.0 * s * self.p_by) + add
                else:
                    add = mask * (s * s * st.nval)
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
        else:
            d_ab, d_yy = self.gm_ab[..., None], self.gm_yy[..., None]
            d_ay, d_by = self.gm_ay[..., None], self.gm_by[..., None]
            if mask is not None and s != 0.0:
                e = s * float((mask * st.area).sum())
                d_ay = d_ay + 2.0 * e * self.gmc_ay[..., None] + Cc * e * e
                d_by = d_by + 2.0 * e * self.gmc_by[..., None] + Cc * e * e
        two = 2.0 * sigma2
        k = lambda d: np.exp(-np.maximum(d, 0.0) / two)
        return k(d_ab) + k(d_yy).mean(2) - k(d_ay).mean(2) - k(d_by).mean(2)


def bandwidths(st, rng, before_year, npairs=20000):
    cand = np.nonzero(st.pyear < before_year)[0]
    i, j = rng.choice(cand, npairs), rng.choice(cand, npairs)
    keep = i != j
    i, j = i[keep], j[keep]
    R = np.arange(st.R)
    d = st.QR[i] + st.QR[j] - 2.0 * st.GR[R, i[:, None], j[:, None]].astype("f8")
    rm = ((st.WR[i] - st.WR[j]) ** 2).sum(-1)
    aw = st.area[:, None]
    gm = (((st.WR[i] * aw).sum(1) - (st.WR[j] * aw).sum(1)) ** 2).sum(-1)
    return {"global_full": np.array([np.median(d.sum(1))]), "regional_full": np.median(d, axis=0),
            "global_means": np.array([np.median(gm)]), "regional_means": np.median(rm, axis=0)}


# -------------------------------------------------------------------- CUSUM bookkeeping
def restart_run(g, H, log=False):
    """g [n, K, U]: per-step increments of Z = max(0, Z + g).  Returns alarms per replay and,
    if log, a list of (replay, step, unit)."""
    n, K, U = g.shape
    Z = np.zeros((n, U))
    alarms = np.zeros(n)
    events = []
    for k in range(K):
        Z = np.maximum(0.0, Z + g[:, k])
        hit = Z.max(1) > H
        if hit.any():
            alarms += hit
            if log:
                for i in np.nonzero(hit)[0]:
                    events.append((int(i), k, int(Z[i].argmax())))
            Z[hit] = 0.0
    return (alarms, events) if log else alarms


def first_crossing_paths(stat_paths, Hs):
    """stat_paths [n, K] (statistic, zero state, no restart); returns first index > H for each H."""
    out = []
    for H in Hs:
        above = stat_paths > H
        first = np.where(above.any(1), above.argmax(1), -1)
        out.append(first)
    return out


def bisect_rate(rate_fn, target, lo=1e-3, hi=1e5, iters=40):
    """Smallest threshold (to 1%) whose false-alarm rate is at most target; rate_fn decreasing in H."""
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        if rate_fn(mid) > target:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1.01:
            break
    return float(hi)


# -------------------------------------------------------------------- KCUSUM evaluation
def kcusum_mode(st, mode, args, sig, shift_sets):
    rng = np.random.default_rng([args.seed, zlib.crc32(mode["name"].encode())])
    upd_days = 2.0 * st.dt_h / 24.0
    calib = args.fixed_calib_years if mode["kind"] == "fixed" else args.calib_years
    res = {"mode": mode["name"], "calib_years": calib, "detectors": {}, "rows": []}

    def updates(positions):
        p = positions[positions + 1 < st.T]
        return p[:len(p) - (len(p) % 2)][0::2]

    ta_cal = updates(st.positions(*calib))
    ncal = len(ta_cal) * upd_days / 365.0
    ta_c = np.ascontiguousarray(np.broadcast_to(ta_cal, (args.calib_replays, len(ta_cal))))
    lo, hi = pool_window(st, mode, st.sh[ta_c], args.gap_days)
    y1, y2 = draws(rng, lo, hi, args.ref_pairs)
    T_cal = Terms(st, ta_c, y1, y2)
    test = st.positions(*args.test_years)
    ta_tst = updates(test)
    ntest = len(ta_tst) * upd_days / 365.0
    ta_t = np.ascontiguousarray(np.broadcast_to(ta_tst, (args.calib_replays, len(ta_tst))))
    lo, hi = pool_window(st, mode, st.sh[ta_t], args.gap_days)
    y1, y2 = draws(rng, lo, hi, args.ref_pairs)
    T_tst = Terms(st, ta_t, y1, y2)
    K = int(round(args.horizon_days / upd_days))
    first_ok, last_ok = test[0], test[-1] - 2 * K
    starts = first_ok + 2 * rng.integers(0, (last_ok - first_ok) // 2, args.cases)
    ta_z = starts[:, None] + 2 * np.arange(K)[None]
    lo, hi = pool_window(st, mode, st.sh[ta_z], args.gap_days)
    y1, y2 = draws(rng, lo, hi, args.ref_pairs)
    T_z = Terms(st, ta_z, y1, y2)
    for det in KC:
        s2 = sig[det]
        h = T_cal.h(det, s2)
        mu0, sd0 = h.mean(axis=(0, 1)), h.std(axis=(0, 1))
        sd0 = np.where(sd0 > 0, sd0, 1.0)
        norm = lambda x: (x - mu0) / sd0 - args.kappa
        g_cal = norm(h)
        g_tst = norm(T_tst.h(det, s2))
        g_z0 = norm(T_z.h(det, s2))
        d = {"label": LABELS[det], "units": int(len(s2)), "ops": []}
        for target in args.targets:
            H = bisect_rate(lambda x: restart_run(g_cal, x).mean() / ncal, target)
            cal_rate = restart_run(g_cal, H).mean() / ncal
            al, ev = restart_run(g_tst, H, log=True)
            test_rate = al.mean() / ntest
            first0 = zero_state_first(g_z0, H)[0]
            op = {"target_per_year": target, "H": H, "calibration_rate": float(cal_rate),
                  "test_rate": float(test_rate), "p_false_within_horizon": float((first0 >= 0).mean()),
                  "test_alarm_months": month_hist(st, ta_t, ev), "test_alarm_years": year_hist(st, ta_t, ev),
                  "test_alarm_units": unit_hist(ev, len(s2)),
                  "test_alarms": [[i, float(st.sh[ta_t[i, k] + 1]), u] for i, k, u in ev]}
            d["ops"].append(op)
        res["detectors"][det] = d
        # detection: increments computed once per setting, thresholds applied per operating point
        for kind in args.shift_kinds:
            if kind == "dipole" and st.PS is None:
                raise SystemExit("dipole shifts need the projections: run phase proj first")
            blind = kind == "dipole" and not det.endswith("_full")
            gz0 = norm(T_z.h(det, s2)) if blind else None
            for ci, centre, n, mask, area in shift_sets:
                for s in args.shifts:
                    gz = gz0 if blind else norm(T_z.h(det, s2, mask=mask.astype("f8"), s=s, kind=kind))
                    for op in d["ops"]:
                        first, unit = zero_state_first(gz, op["H"])
                        row = detection_row(det, mode, op, centre, n, area, s, first, unit, mask,
                                            upd_days, det.startswith("regional"))
                        row["shift_kind"] = kind
                        res["rows"].append(row)
    return res


def zero_state_first(g, H):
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


def detection_row(det, mode, op, centre, n, area, s, first, unit, mask, step_days, regional):
    ok = first >= 0
    delay = np.where(ok, (first + 1) * step_days, np.inf)
    q = lambda p: float(np.quantile(delay, p, method="nearest"))
    med, q1, q3 = q(0.5), q(0.25), q(0.75)
    row = {"detector": det, "mode": mode["name"], "target_per_year": op["target_per_year"],
           "centre": list(centre), "regions_changed": n, "area_fraction": area, "shift_sd": s,
           "p_detect": float(ok.mean()), "p_false_no_shift": op["p_false_within_horizon"],
           "test_rate": op["test_rate"],
           "median_delay_days": med if np.isfinite(med) else None,
           "q25_delay_days": q1 if np.isfinite(q1) else None,
           "q75_delay_days": q3 if np.isfinite(q3) else None}
    if regional and ok.any():
        row["localized_fraction"] = float(mask[unit[ok]].mean())
    return row


def month_hist(st, ta, events):
    h = np.zeros(12, int)
    for i, k, u in events:
        h[st.month[ta[i, k]] - 1] += 1
    return h.tolist()


def year_hist(st, ta, events):
    h = {}
    for i, k, u in events:
        y = int(st.year[ta[i, k]])
        h[y] = h.get(y, 0) + 1
    return h


def unit_hist(events, U):
    h = np.zeros(U, int)
    for i, k, u in events:
        h[u] += 1
    return h.tolist()


# -------------------------------------------------------------------- baselines on daily means
def ref_stats_days(X, dday, mode, days_t, gap_days, pyears):
    """Mean and covariance per unit of daily means X [nd, U, C] in each update's reference window.
    Returns mu [len(days_t), U, C], cov [len(days_t), U, C, C]."""
    nd, U, Cc = X.shape
    cs = np.concatenate([np.zeros((1, U, Cc)), np.cumsum(X, 0)])
    cq = np.concatenate([np.zeros((1, U, Cc, Cc)), np.cumsum(X[:, :, :, None] * X[:, :, None, :], 0)])
    if mode["kind"] == "fixed":
        sel = np.nonzero((pyears >= mode["years"][0]) & (pyears <= mode["years"][1]))[0]
        lo = np.full(len(days_t), sel[0])
        hi = np.full(len(days_t), sel[-1] + 1)
    else:
        hi = np.searchsorted(dday, dday[days_t] - gap_days, side="right")
        lo = np.searchsorted(dday, dday[days_t] - gap_days - 365.0 * mode["W"], side="left")
    n = (hi - lo)[:, None, None]
    mu = (cs[hi] - cs[lo]) / n
    cov = (cq[hi] - cq[lo]) / n[..., None] - mu[:, :, :, None] * mu[:, :, None, :]
    return mu, cov


def whitener(cov, shrink=0.1):
    d = np.diagonal(cov, axis1=-2, axis2=-1)
    cs = (1 - shrink) * cov + shrink * (d[..., :, None] * np.eye(cov.shape[-1]))
    Lc = np.linalg.cholesky(cs + 1e-12 * np.eye(cov.shape[-1]))
    return np.linalg.inv(Lc)


class DailyBase:
    """Whitened, prewhitened daily series for a set of units, for one reference mode."""

    def __init__(self, st, X, mode, days, args, full_cov):
        self.st, self.mode, self.days = st, mode, days
        mu, cov = ref_stats_days(X, st.dday, mode, days, args.gap_days, st.dyear)
        if full_cov:
            self.Winv = whitener(cov)                                  # [nd, U, C, C]
        else:
            sd = np.sqrt(np.maximum(np.diagonal(cov, axis1=-2, axis2=-1), 1e-12))
            self.Winv = None
            self.sd = sd
        self.mu = mu
        self.X = X[days]

    def transform(self, Xd, shift=None):
        """Xd [nd, U, C] (or with leading case axis) -> whitened series."""
        Y = Xd - self.mu
        if shift is not None:
            Y = Y + shift
        if self.Winv is not None:
            return np.einsum("...ucd,...ud->...uc", self.Winv, Y)
        return Y / self.sd


def ar1(Z, phi):
    """Prewhitening along axis -3 (days): (z_t - phi z_{t-1}) / sqrt(1 - phi^2)."""
    out = np.empty_like(Z)
    out[..., 0, :, :] = Z[..., 0, :, :]
    out[..., 1:, :, :] = (Z[..., 1:, :, :] - phi * Z[..., :-1, :, :]) / np.sqrt(1 - phi ** 2)
    return out


def estimate_phi(Z):
    a, b = Z[1:], Z[:-1]
    phi = (a * b).sum(0) / np.maximum((b * b).sum(0), 1e-12)
    return np.clip(phi, -0.98, 0.98)


def mcusum_paths(E, k):
    """Crosier MCUSUM.  E [..., nd, U, C] -> Y [..., nd, U]."""
    sh = E.shape
    S = np.zeros(sh[:-3] + sh[-2:])
    Y = np.empty(sh[:-1])
    for t in range(sh[-3]):
        V = S + E[..., t, :, :]
        Cn = np.sqrt((V * V).sum(-1))
        f = np.where(Cn > k, 1.0 - k / np.maximum(Cn, 1e-12), 0.0)
        S = V * f[..., None]
        Y[..., t, :] = np.sqrt((S * S).sum(-1))
    return Y


def mcusum_restart_rate(E, k, H, years, log=False):
    nd = E.shape[0]
    S = np.zeros(E.shape[1:])
    n_al = 0
    ev = []
    for t in range(nd):
        V = S + E[t]
        Cn = np.sqrt((V * V).sum(-1))
        f = np.where(Cn > k, 1.0 - k / np.maximum(Cn, 1e-12), 0.0)
        S = V * f[..., None]
        Y = np.sqrt((S * S).sum(-1))
        if Y.max() > H:
            n_al += 1
            if log:
                ev.append((t, int(Y.argmax())))
            S[:] = 0.0
    return (n_al / years, ev) if log else n_al / years


def baseline_mcusum(st, mode, args, shift_sets, which):
    regional = which == "mcusum_regional"
    X = st.dX if regional else st.dGX[:, None, :]
    calib = args.fixed_calib_years if mode["kind"] == "fixed" else args.calib_years
    cal_days = st.days(*calib)
    tst_days = st.days(*args.test_years)
    dbc = DailyBase(st, X, mode, cal_days, args, True)
    Zc = dbc.transform(dbc.X)
    phi = estimate_phi(Zc)
    Ec = ar1(Zc, phi)
    ncal = len(cal_days) / 365.0
    dbt = DailyBase(st, X, mode, tst_days, args, True)
    Et = ar1(dbt.transform(dbt.X), phi)
    ntest = len(tst_days) / 365.0
    K = int(args.horizon_days)
    rng = np.random.default_rng([args.seed, 3])
    starts = rng.integers(0, len(tst_days) - K, args.cases)
    idx = starts[:, None] + np.arange(K)[None]                        # [cases, K] positions in tst
    res = {"label": LABELS[which], "units": int(X.shape[1]), "ops": []}
    rows = []
    Y0 = mcusum_paths(Et[idx], args.mcusum_k).max(-1)                 # [cases, K]
    for target in args.targets:
        H = bisect_rate(lambda h: mcusum_restart_rate(Ec, args.mcusum_k, h, ncal), target)
        rate_t, ev = mcusum_restart_rate(Et, args.mcusum_k, H, ntest, log=True)
        first0 = first_crossing_paths(Y0, [H])[0]
        months = np.zeros(12, int)
        for t, u in ev:
            months[int(st.month[min(np.searchsorted(st.sh, st.dday[tst_days[t]] * 24.0), st.T - 1)]) - 1] += 1
        res["ops"].append({"target_per_year": target, "H": H,
                           "calibration_rate": float(mcusum_restart_rate(Ec, args.mcusum_k, H, ncal)),
                           "test_rate": float(rate_t), "p_false_within_horizon": float((first0 >= 0).mean()),
                           "test_alarm_months": months.tolist(),
                           "test_alarms": [[0, float((st.dday[tst_days[t]] + 1) * 24.0), u] for t, u in ev]})
    Winv_c = dbt.Winv[idx]                                            # [cases, K, U, C, C]
    for ci, centre, n, mask, area in shift_sets:
        for s in args.shifts_baseline:
            if regional:
                sv = np.zeros(X.shape[1:])
                sv[mask] = s
            else:
                sv = np.full(X.shape[1:], s * float((mask * st.area).sum()))
            Xs = dbt.X[idx] - dbt.mu[idx] + sv                        # shift present from the start day
            Zs = np.einsum("nkucd,nkud->nkuc", Winv_c, Xs)
            Es = ar1(Zs, phi)
            Ys = mcusum_paths(Es, args.mcusum_k)                      # [cases, K, U]
            Ymax = Ys.max(-1)
            for op in res["ops"]:
                above = Ymax > op["H"]
                first = np.where(above.any(1), above.argmax(1), -1)
                unit = np.where(first >= 0, Ys[np.arange(len(first)), np.maximum(first, 0)].argmax(-1), -1)
                rows.append(detection_row(which, mode, op, centre, n, area, s, first, unit,
                                          mask if regional else np.ones(1, bool), 1.0, regional))
    return res, rows


# ---- ocd (Chen, Wang and Samworth), one observation per day
def ocd_scales(p, beta):
    L = int(np.floor(np.log2(p)))
    B = [beta / np.sqrt(2 ** l * np.log2(2 * p)) for l in range(L + 1)]
    B0 = beta / np.sqrt(2 ** (L + 1) * np.log2(2 * p))
    return np.array(B + [-b for b in B]), np.array([B0, -B0])


def ocd_paths(E, beta, stop=None, restart=None, log=False):
    """ocd statistics.  E [nd, p] -> [nd, 3]: S_diag, S_off with a = 0 (dense) and S_off with
    a = sqrt(8 log(p-1)) (sparse).
    stop [3]: the path ends at the first step where any statistic exceeds stop; the remaining
    rows are NaN (they compare False with every threshold).
    restart [3]: an alarm is raised whenever any statistic exceeds its threshold, and the whole
    state is then reset to zero, as if the procedure were started afresh; returns the number of
    alarms (and, with log, the (step, coordinate) of each alarm) instead of the path.

    State: D[b, j], the sum of coordinate j over the tail of (j, b), for every scale (diagonal
    statistic); A[b, i, j], the sum of coordinate i over the tail of (j, b), for the scales in B
    only, with the diagonal kept at zero.  dense[b, j] = sum_i A^2 / max(t, 1); sparse[b, j] is
    the same sum over the i with A^2 >= a^2 t, computed only for the columns whose largest entry
    passes (rare without a change).  Fewer passes over A than a direct implementation."""
    nd, p = E.shape
    Bs, B0 = ocd_scales(p, beta)
    allb = np.concatenate([Bs, B0]).astype("f4")
    nb, nB = len(allb), len(Bs)
    A = np.zeros((nB, p, p), "f4")
    D = np.zeros((nb, p), "f4")
    t = np.zeros((nb, p), "f4")
    a2 = np.float32(8.0 * np.log(max(p - 1, 2)))
    sq = np.empty((nB, p, p), "f4")
    out = np.full((nd, 3), np.nan)
    ar = np.arange(p)
    alarms, events = 0, []
    b2 = allb[:, None] ** 2 / 2.0
    for n in range(nd):
        x = E[n].astype("f4")
        t += 1.0
        D += x[None, :]
        A += x[None, :, None]
        A[:, ar, ar] = 0.0
        llr = allb[:, None] * D - b2 * t
        reset = llr <= 0
        if reset.any():
            bi, ji = np.nonzero(reset)
            D[bi, ji] = 0.0
            t[reset] = 0.0
            llr[reset] = 0.0
            k = bi < nB
            if k.any():
                A[bi[k], :, ji[k]] = 0.0
        tB = t[:nB]
        tt = np.maximum(tB, 1.0)
        np.square(A, out=sq)
        dense = sq.sum(1) / tt
        big = sq.max(1) >= a2 * tB
        sparse = np.zeros_like(dense)
        if big.any():
            bi, ji = np.nonzero(big)
            col = sq[bi, :, ji]
            thr = (a2 * tB[bi, ji])[:, None]
            sparse[bi, ji] = np.where(col >= thr, col, 0.0).sum(1) / tt[bi, ji]
        out[n] = (llr.max(), dense.max(), sparse.max())
        if stop is not None and (out[n] > stop).any():
            break
        if restart is not None and (out[n] > restart).any():
            if log:
                sidx = int(np.argmax(out[n] / np.maximum(restart, 1e-12)))
                j = int((llr.max(0), dense.max(0), sparse.max(0))[sidx].argmax())
                events.append((n, j))
            alarms += 1
            A[:] = 0.0
            D[:] = 0.0
            t[:] = 0.0
    if restart is not None:
        return (alarms, events) if log else alarms
    return out


def _ocd_job(job):
    E, beta = job[:2]
    stop = job[2] if len(job) > 2 else None
    restart = job[3] if len(job) > 3 else None
    log = job[4] if len(job) > 4 else False
    return ocd_paths(E, beta, stop, restart, log)


def ocd_thresholds(base, spread, c):
    return base + c * spread


def ocd_calibrate(pool, Ec, beta, base, spread, targets, ncal, grid):
    """Thresholds H = base + c * spread (one common multiplier c for the three statistics), with
    exact restart after every alarm.  Two rounds on a log grid of c, run in parallel: a coarse
    round over two decades, then a fine round inside the bracket of each target.  For each
    target, the smallest c on the grid whose calibration rate is at most the target."""
    def rates(cs):
        al = pool.map(_ocd_job, [(Ec, beta, None, ocd_thresholds(base, spread, c)) for c in cs],
                      chunksize=1)
        return np.array(al, float) / ncal
    cs = np.geomspace(0.3, 30.0, grid)
    rs = rates(cs)
    fine = []
    for tg in targets:
        ok = np.nonzero(rs <= tg)[0]
        hi = cs[ok[0]] if len(ok) else cs[-1] * 10.0
        lo = cs[ok[0] - 1] if len(ok) and ok[0] > 0 else hi / 10.0
        fine.append(np.geomspace(lo, hi, max(2, grid // len(targets) + 2))[1:-1])
    cf = np.concatenate(fine)
    rf = rates(cf)
    cs, rs = np.concatenate([cs, cf]), np.concatenate([rs, rf])
    order = np.argsort(cs)
    cs, rs = cs[order], rs[order]
    out = []
    for tg in targets:
        ok = np.nonzero(rs <= tg)[0]
        c = cs[ok[0]] if len(ok) else cs[-1]
        out.append((float(c), float(rs[ok[0]] if len(ok) else rs[-1])))
    return out


def baseline_ocd(st, mode, args, shift_sets, workers):
    X = st.dX
    _, R, Cc = X.shape
    calib = args.fixed_calib_years if mode["kind"] == "fixed" else args.calib_years
    cal_days, tst_days = st.days(*calib), st.days(*args.test_years)
    dbc = DailyBase(st, X, mode, cal_days, args, False)
    Zc = dbc.transform(dbc.X)
    phi = estimate_phi(Zc)
    Ec = ar1(Zc, phi).reshape(len(cal_days), R * Cc)
    dbt = DailyBase(st, X, mode, tst_days, args, False)
    Et = ar1(dbt.transform(dbt.X), phi).reshape(len(tst_days), R * Cc)
    ncal, ntest = len(cal_days) / 365.0, len(tst_days) / 365.0
    beta = args.ocd_beta
    K = int(args.horizon_days)
    rng = np.random.default_rng([args.seed, 4])
    ncase = min(args.cases, args.ocd_cases)
    starts = rng.integers(0, len(tst_days) - K, ncase)
    idx = starts[:, None] + np.arange(K)[None]
    jobs = [(Ec, beta)] + [(Et[i], beta) for i in idx]
    with mp.get_context("fork").Pool(workers) as pool:
        paths = pool.map(_ocd_job, jobs, chunksize=1)
        Pc, null_paths = paths[0], paths[1:]
        # put the three statistics on a common footing: threshold = median + c * (99th percentile
        # - median) on the calibration path from the zero state.  The sparse statistic is zero
        # whenever no coordinate passes a^2 = 8 log(p - 1), and its smallest non-zero value is
        # a^2, so a^2 is its spread when its 99th percentile is zero.
        p = Ec.shape[1]
        base = np.nanmedian(Pc, axis=0)
        q99 = np.nanquantile(Pc, 0.99, axis=0)
        a2 = 8.0 * np.log(max(p - 1, 2))
        spread = q99 - base
        spread[2] = max(spread[2], a2)
        spread = np.maximum(spread, 1e-9 * np.maximum(np.abs(base), 1.0))
        cal = ocd_calibrate(pool, Ec, beta, base, spread, args.targets, ncal, args.ocd_grid)
        test_out = pool.map(_ocd_job, [(Et, beta, None, ocd_thresholds(base, spread, c), True)
                                       for c, _ in cal], chunksize=1)
    res = {"label": LABELS["ocd_regional"], "units": R, "ops": [], "base": base.tolist(),
           "spread": spread.tolist(),
           "note": "an alarm when any of the three statistics exceeds its threshold, then a full "
                   "restart; thresholds = median + c * (99th percentile - median) of each statistic "
                   "(spread a^2 for the sparse statistic), one c per operating point"}
    for tg, (c, cal_rate), (na, ev) in zip(args.targets, cal, test_out):
        Hv = ocd_thresholds(base, spread, c)
        first0 = np.array([first_any(P_, Hv) for P_ in null_paths])
        res["ops"].append({"target_per_year": tg, "H": Hv.tolist(), "multiplier": c,
                           "calibration_rate": cal_rate, "test_rate": float(na) / ntest,
                           "p_false_within_horizon": float((first0 >= 0).mean()),
                           "test_alarms": [[0, float((st.dday[tst_days[n]] + 1) * 24.0), int(j // Cc)]
                                           for n, j in ev]})
    rows = []
    cases = []
    for ci, centre, n, mask, area in shift_sets:
        for s in args.shifts_baseline:
            sv = np.zeros((R, Cc))
            sv[mask] = s
            Zs = (dbt.X[idx] - dbt.mu[idx] + sv) / dbt.sd[idx]
            Es = ar1(Zs, phi).reshape(ncase, K, R * Cc)
            cases.append(((centre, n, mask, area, s), Es))
    # the strictest operating point has the largest threshold on every statistic, so once it has
    # fired every operating point has fired and the rest of the replay is not needed
    stop = np.max([op["H"] for op in res["ops"]], axis=0)
    jobs = [(Es[i], beta, stop) for _, Es in cases for i in range(ncase)]
    with mp.get_context("fork").Pool(workers) as pool:
        out = pool.map(_ocd_job, jobs, chunksize=max(1, len(jobs) // (4 * workers)))
    for k, ((centre, n, mask, area, s), _) in enumerate(cases):
        P_ = out[k * ncase:(k + 1) * ncase]
        for op in res["ops"]:
            Hv = np.array(op["H"])
            first = np.array([first_any(q, Hv) for q in P_])
            rows.append(detection_row("ocd_regional", mode, op, centre, n, area, s, first,
                                      np.full(len(first), -1), mask, 1.0, False))
    return res, rows


def first_any(paths, Hv):
    above = (paths > Hv[None]).any(1)
    return int(above.argmax()) if above.any() else -1


# -------------------------------------------------------------------- driver
def min_detectable(rows, delay_target):
    out = {}
    keyf = lambda r: (r["detector"], r["mode"], r["target_per_year"], r["regions_changed"], tuple(r["centre"]))
    groups = {}
    for r in rows:
        groups.setdefault(keyf(r), []).append(r)
    for (det, mode, tg, n, centre), rs in groups.items():
        ok = [r["shift_sd"] for r in rs if r["median_delay_days"] is not None and r["median_delay_days"] <= delay_target]
        out.setdefault(f"{det}|{mode}|{tg}|{n}", []).append(min(ok) if ok else None)
    return {k: {"per_centre": v, "median": (float(np.median([x for x in v if x is not None]))
                                            if any(x is not None for x in v) else None)} for k, v in out.items()}


def phase_evaluate(args):
    t_start = time.time()
    st = Store(args.out, in_memory=not args.memmap)
    rng = np.random.default_rng(args.seed)
    modes = [parse_mode(m) for m in args.modes]
    sig = bandwidths(st, rng, args.test_years[0])
    shift_sets = []
    for ci, centre in enumerate(args.centres):
        for n in args.regions_changed:
            mask, r0 = grow_set(st, centre, n)
            shift_sets.append((ci, centre, n, mask, float(st.area[mask].sum())))
    base_sets = [x for x in shift_sets if x[2] in args.baseline_regions]
    res = {"config": {k: v for k, v in vars(args).items() if k != "func"},
           "sigma2_median": {d: float(np.median(sig[d])) for d in KC}, "modes": {}, "rows": []}
    for mode in modes:
        res["modes"][mode["name"]] = {}
        if not args.no_kcusum:
            t0 = time.time()
            r = kcusum_mode(st, mode, args, sig, shift_sets)
            res["modes"][mode["name"]]["kcusum"] = r["detectors"]
            res["rows"] += r["rows"]
            C.log(f"{mode['name']}: KCUSUM done in {time.time()-t0:.0f}s; test false alarms/yr at "
                  f"target {args.targets[0]}: " +
                  ", ".join(f"{d} {r['detectors'][d]['ops'][0]['test_rate']:.2f}" for d in KC))
        if "mcusum" in args.baselines:
            for which in ("mcusum_global", "mcusum_regional"):
                t0 = time.time()
                b, rows = baseline_mcusum(st, mode, args, base_sets, which)
                res["modes"][mode["name"]][which] = b
                res["rows"] += rows
                C.log(f"{mode['name']}: {which} in {time.time()-t0:.0f}s; test rate at target {args.targets[0]}: {b['ops'][0]['test_rate']:.2f}")
        if "ocd" in args.baselines:
            t0 = time.time()
            b, rows = baseline_ocd(st, mode, args, base_sets, args.workers)
            res["modes"][mode["name"]]["ocd_regional"] = b
            res["rows"] += rows
            C.log(f"{mode['name']}: ocd in {time.time()-t0:.0f}s; test rate at target {args.targets[0]}: {b['ops'][0]['test_rate']:.2f}")
    res["min_detectable_shift"] = min_detectable(res["rows"], args.delay_target_days)
    res["seconds"] = time.time() - t_start
    sfx = f"_{args.tag}" if args.tag else ""
    C.save_json(res, os.path.join(args.out, f"detect_results{sfx}.json"))
    cols = ["detector", "mode", "target_per_year", "test_rate", "centre", "regions_changed", "area_fraction",
            "shift_kind", "shift_sd", "p_detect", "p_false_no_shift", "median_delay_days", "q25_delay_days", "q75_delay_days",
            "localized_fraction"]
    with open(os.path.join(args.out, f"detect_table{sfx}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in res["rows"]:
            w.writerow({k: r.get(k) for k in cols})
    summary(res, args)
    C.log(f"evaluate done in {time.time()-t_start:.0f}s")


def summary(res, args):
    lines = ["mode,detector,target_per_year,calibration_rate,test_rate,p_false_within_horizon"]
    for mode, dets in res["modes"].items():
        for d, v in dets.items():
            if d == "kcusum":
                for kd, kv in v.items():
                    for op in kv["ops"]:
                        lines.append(f"{mode},{kd},{op['target_per_year']},{op['calibration_rate']:.3f},"
                                     f"{op['test_rate']:.3f},{op['p_false_within_horizon']:.3f}")
            else:
                for op in v["ops"]:
                    lines.append(f"{mode},{d},{op['target_per_year']},{op.get('calibration_rate', float('nan')):.3f},"
                                 f"{op['test_rate']:.3f},{op['p_false_within_horizon']:.3f}")
    sfx = f"_{args.tag}" if args.tag else ""
    with open(os.path.join(args.out, f"false_alarm_summary{sfx}.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="phase", required=True)
    g = sub.add_parser("gram")
    g.add_argument("--index", required=True)
    g.add_argument("--clim", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--var-map")
    g.add_argument("--layers", type=int, nargs="+", default=[1, 4, 7])
    g.add_argument("--region-deg", type=float, default=30.0)
    g.add_argument("--pool-years", type=int, nargs=2, default=[1995, 2020])
    g.add_argument("--pool-stride-days", type=int, default=2)
    g.add_argument("--stream-years", type=int, nargs=2, default=[2001, 2020])
    g.add_argument("--means-years", type=int, nargs=2, default=[1995, 2020])
    g.add_argument("--lags", type=int, default=0, help="lagged inner products per frame (for windowed baselines)")
    g.add_argument("--workers", type=int, default=32)
    g.add_argument("--blocks-per-worker", type=int, default=4)
    g.add_argument("--chunk", type=int, default=8)
    pr = sub.add_parser("proj", help="dipole-pattern projections of the frames of an existing gram store")
    pr.add_argument("--index", required=True)
    pr.add_argument("--clim", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--var-map")
    pr.add_argument("--layers", type=int, nargs="+", default=[1, 4, 7])
    pr.add_argument("--region-deg", type=float, default=30.0)
    pr.add_argument("--workers", type=int, default=32)
    pr.add_argument("--blocks-per-worker", type=int, default=4)
    pr.add_argument("--chunk", type=int, default=8)
    e = sub.add_parser("evaluate")
    e.add_argument("--out", required=True)
    e.add_argument("--modes", nargs="+", default=["fixed:2001-2005", "rolling:1", "rolling:2", "rolling:3", "rolling:5"])
    e.add_argument("--gap-days", type=float, default=180.0)
    e.add_argument("--targets", type=float, nargs="+", default=[1.0, 0.2, 0.1])
    e.add_argument("--calib-years", type=int, nargs=2, default=[2001, 2010])
    e.add_argument("--fixed-calib-years", type=int, nargs=2, default=[2006, 2010])
    e.add_argument("--test-years", type=int, nargs=2, default=[2011, 2020])
    e.add_argument("--centres", type=json.loads, default=[[15.0, 225.0], [45.0, 315.0], [-45.0, 75.0], [75.0, 105.0]])
    e.add_argument("--regions-changed", type=int, nargs="+", default=[1, 2, 4, 9, 18, 36, 72])
    e.add_argument("--baseline-regions", type=int, nargs="+", default=[1, 9, 72])
    e.add_argument("--shifts", type=float, nargs="+", default=[0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0])
    e.add_argument("--shifts-baseline", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.5, 1.0])
    e.add_argument("--shift-kinds", nargs="+", default=["mean"], choices=["mean", "dipole"])
    e.add_argument("--cases", type=int, default=200)
    e.add_argument("--ocd-cases", type=int, default=50)
    e.add_argument("--horizon-days", type=float, default=180.0)
    e.add_argument("--delay-target-days", type=float, default=30.0)
    e.add_argument("--kappa", type=float, default=0.25)
    e.add_argument("--ref-pairs", type=int, default=1)
    e.add_argument("--calib-replays", type=int, default=32)
    e.add_argument("--baselines", nargs="*", default=["mcusum", "ocd"])
    e.add_argument("--no-kcusum", action="store_true", help="baselines only (for a separate baseline job)")
    e.add_argument("--tag", default="", help="suffix for the output files, e.g. ocd -> detect_results_ocd.json")
    e.add_argument("--mcusum-k", type=float, default=0.5)
    e.add_argument("--ocd-beta", type=float, default=1.0)
    e.add_argument("--ocd-grid", type=int, default=40,
                   help="threshold multipliers per calibration round (two rounds, run in parallel)")
    e.add_argument("--workers", type=int, default=32)
    e.add_argument("--memmap", action="store_true")
    e.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.phase == "gram":
        phase_gram(args)
    elif args.phase == "proj":
        phase_proj(args)
    else:
        phase_evaluate(args)


if __name__ == "__main__":
    main()
