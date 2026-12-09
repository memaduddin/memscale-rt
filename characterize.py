#!/usr/bin/env python3
"""Steps 1-4: characterize global EAMv3 frames for change-point detection.

Pass 1  climatology   seasonal and diurnal mean and SD per value, fitted by
                      harmonic regression on the reference years.
Pass 2  statistics    one streaming pass over the analysis years: standardized
                      anomalies, regional and global mean series, autocorrelation
                      at chosen lags (raw and anomaly) on an area-weighted sample
                      of cells, correlation against distance on sampled cell
                      pairs, data-quality counts, Nino 3.4 from surface
                      temperature, and a strided sample of anomaly frames.
Pass 3  in memory     EOFs (principal components) globally and per region with
                      held-out reconstruction error; kernel diagnostics on real
                      frames (distances, bandwidth 1 against the median
                      heuristic, MMD of an injected regional shift against the
                      null); trends; ENSO episodes and regional correlations.
Pass 4  reduce        project every frame on its region's EOFs and save the
                      reduced stream [T, R, k] for detector experiments.

All numbers land in results.json; figures.py turns them into PDFs.
Run with --passes 1 2 3 4 (default) or resume a subset.
"""
import argparse
import multiprocessing as mp
import os
import time

import numpy as np
from scipy import sparse

import common as C

G = {}  # read-only state shared with forked workers


# --------------------------------------------------------------------------
def chunks(a, n):
    for i in range(0, len(a), n):
        yield a[i:i + n]


def split_blocks(gidx, nblocks):
    nblocks = max(1, min(nblocks, len(gidx)))
    return [b for b in np.array_split(gidx, nblocks) if len(b)]


def setup(args):
    index = C.load_json(args.index)
    all_vars = sorted({v for f in index["files"] if "vars" in f for v in f["vars"]})
    override = C.load_json(args.var_map) if args.var_map else None
    channels = C.resolve_channels(all_vars, layers=args.layers, override=override)
    tl = C.Timeline(index, [v for _, v in channels])
    ts_var = C.find_scalar(all_vars, "TS")
    has_ts = bool(ts_var) and tl.attach(index, ts_var)
    lat, lon, gw, ginfo = C.find_grid(index, channels[0][1])
    C.log(f"grid: {ginfo.get('source')}")
    if "CONSTRUCTED" in ginfo.get("source", ""):
        C.log(f"grid orientation: {ginfo}")
    nlat, nlon = len(lat), len(lon)
    ncell = nlat * nlon
    nchan = len(channels)
    w2 = C.area_weights(lat, nlon, gw)
    wflat = w2.ravel()
    regions = C.make_regions(lat, lon, args.region_deg)
    R = len(regions)
    rows, cols, vals = [], [], []
    for r, reg in enumerate(regions):
        ww = wflat[reg["cells"]]
        rows.append(reg["cells"])
        cols.append(np.full(len(reg["cells"]), r))
        vals.append(ww / ww.sum())
    Mreg = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(ncell, R))
    y0, y1 = int(tl.year.min()), int(tl.year.max())
    ref = args.ref_years or [y0, min(y1, y0 + 29)]
    years = args.years or [y0, y1]
    test = args.test_years or [max(years[0], years[1] - 9), years[1]]
    if not (test[0] > ref[1] or test[1] < ref[0]):
        C.log(f"WARNING: held-out years {test} overlap reference years {ref}; "
              "held-out errors will be optimistic. Set --ref-years/--test-years.")
    rng = np.random.default_rng(args.seed)
    p = wflat / wflat.sum()
    cells_s = np.sort(rng.choice(ncell, size=min(args.cell_sample, ncell), replace=False, p=p))
    # cell pairs: half local (small index offsets), half anywhere
    P = args.pair_sample
    a = rng.choice(ncell, size=P, p=p)
    ai, aj = np.divmod(a, nlon)
    half = P // 2
    di = rng.integers(-max(1, nlat // 18), max(1, nlat // 18) + 1, size=half)
    dj = rng.integers(-max(1, nlon // 18), max(1, nlon // 18) + 1, size=half)
    bi = np.clip(ai[:half] + di, 0, nlat - 1)
    bj = np.mod(aj[:half] + dj, nlon)
    b_local = bi * nlon + bj
    b_far = rng.choice(ncell, size=P - half, p=p)
    b = np.concatenate([b_local, b_far])
    keep = a != b
    a, b = a[keep], b[keep]
    la, lo = np.repeat(lat, nlon), np.tile(lon, nlat)
    pair_km = C.great_circle_km(la[a], lo[a], la[b], lo[b])
    box = C.nino34_box(lat, lon) if has_ts else None
    G.update(dict(index=index, channels=channels, tl=tl, ts_var=ts_var if has_ts else None, ginfo=ginfo,
                  lat=lat, lon=lon, nlat=nlat, nlon=nlon, ncell=ncell, nchan=nchan,
                  D=nchan * ncell, w2=w2, wflat=wflat, regions=regions, R=R, Mreg=Mreg,
                  ref=ref, years=years, test=test, cells_s=cells_s, pa=a, pb=b,
                  pair_km=pair_km, box=box, args=args,
                  slices=C.channel_slices(nchan, ncell)))
    C.log(f"grid {nlat}x{nlon}, {nchan} channels, D={nchan*ncell:,}, {R} regions, "
          f"{tl.n} time steps {y0}-{y1}; reference {ref}, analysis {years}, held-out {test}; "
          f"TS for Nino 3.4: {G['ts_var']}")


def quality_counts(fr):
    """fr [n, C, nlat, nlon] raw.  Returns [C, 2]: NaN count, out-of-range count."""
    out = np.zeros((G["nchan"], 2), dtype="i8")
    for c, (lab, _) in enumerate(G["channels"]):
        x = fr[:, c]
        out[c, 0] = int(np.isnan(x).sum())
        lo, hi = C.PLAUSIBLE.get(C.field_of(lab), (-np.inf, np.inf))
        with np.errstate(invalid="ignore"):
            out[c, 1] = int(((x < lo) | (x > hi)).sum())
    return out


# --------------------------------------------------------------------------
# Pass 1
# --------------------------------------------------------------------------
def _pass1_worker(args):
    block, step = args
    a = G["args"]
    clim = C.HarmonicClimatology(G["hours"], a.nharm, G["D"], G["offset"], step=step,
                                 a=G.get("mean_coef"))
    rdr = C.FrameReader(G["tl"], G["channels"])
    qc = np.zeros((G["nchan"], 2), dtype="i8")
    for ch in chunks(block, a.chunk):
        fr = rdr.read(ch)
        if step == "mean":
            qc += quality_counts(fr)
        clim.add(fr.reshape(len(ch), -1), G["tl"].doy[ch], G["tl"].hour[ch])
    rdr.close()
    return clim, qc, rdr.bytes_read, rdr.read_seconds


def pass1(out):
    """Climatology on the reference years: (a) mean, (b) variance of residuals."""
    tl, a = G["tl"], G["args"]
    gidx = tl.indices_for_years(*G["ref"])
    rdr = C.FrameReader(tl, G["channels"])
    first = rdr.read(gidx[:1]).reshape(-1)
    rdr.close()
    G["offset"] = np.where(np.isfinite(first), first, 0.0).astype("f4")
    G["hours"] = sorted(set(tl.hour.tolist()))
    blocks = split_blocks(gidx, min(a.workers, a.pass1_blocks))
    info = {}
    for step in ("mean", "var"):
        t0 = time.time()
        with mp.get_context("fork").Pool(min(a.workers, len(blocks))) as pool:
            res = pool.map(_pass1_worker, [(b, step) for b in blocks])
        acc, qc, nb = res[0][0], res[0][1].copy(), res[0][2]
        for r in res[1:]:
            acc.merge(r[0])
            qc += r[1]
            nb += r[2]
        dt = time.time() - t0
        if step == "mean":
            G["mean_coef"] = acc.coefficients()
            info["nan_and_out_of_range_reference"] = {lab: qc[c].tolist() for c, (lab, _) in enumerate(G["channels"])}
        else:
            mean_r2 = acc.r2sum / max(acc.n, 1)
            fitted = C.FittedClimatology(G["hours"], a.nharm, G["offset"], G["mean_coef"],
                                         acc.coefficients(), G["slices"], mean_r2, a.var_floor_frac)
            fitted.save(os.path.join(out, "climatology.npz"))
        info[f"seconds_{step}"] = dt
        info[f"GB_read_{step}"] = nb / 1e9
        C.log(f"pass 1 ({step}): {len(gidx)} frames, {nb/1e9:.1f} GB in {dt:.0f}s "
              f"({nb/1e9/dt:.2f} GB/s aggregate)")
    info["frames"] = len(gidx)
    return info


# --------------------------------------------------------------------------
# Pass 2
# --------------------------------------------------------------------------
def _pass2_worker(block):
    a = G["args"]
    tl, clim = G["tl"], G["clim"]
    n_ch, ncell, R = G["nchan"], G["ncell"], G["R"]
    cs, pa, pb = G["cells_s"], G["pa"], G["pb"]
    lags = np.array(a.lags)
    maxlag = int(lags.max())
    Ns, P = len(cs), len(pa)
    rdr = C.FrameReader(tl, G["channels"])
    ts_rdr = C.FrameReader(tl, [("TS", G["ts_var"])]) if G["ts_var"] else None
    nb = len(block)
    reg_raw = np.empty((nb, R, n_ch), "f4")
    reg_anom = np.empty((nb, R, n_ch), "f4")
    glob_raw = np.empty((nb, n_ch), "f4")
    glob_anom = np.empty((nb, n_ch), "f4")
    nino = np.full(nb, np.nan, "f4")
    st = {k: np.zeros((n_ch, Ns)) for k in ("x1", "x2", "r1", "r2", "z1", "z2")}
    lagx = np.zeros((len(lags), n_ch, Ns))
    lagz = np.zeros((len(lags), n_ch, Ns))
    lagxa, lagxb = np.zeros_like(lagx), np.zeros_like(lagx)   # sums of leading and lagged values
    lagza, lagzb = np.zeros_like(lagz), np.zeros_like(lagz)
    off_s = clim.offset.reshape(n_ch, ncell)[:, cs].astype("f8")  # centring for raw values
    lagn = np.zeros(len(lags), "i8")
    pr = {k: np.zeros((n_ch, P)) for k in ("a", "b", "aa", "bb", "ab")}
    qc = np.zeros((n_ch, 2), "i8")
    tail_x = np.zeros((0, n_ch, Ns), "f4")
    tail_z = np.zeros((0, n_ch, Ns), "f4")
    smm = np.memmap(G["samples_path"], dtype="f4", mode="r+", shape=(G["n_samples"], G["D"]))
    srow = G["sample_row"]
    if G["box"] is not None:
        bw = G["w2"][G["box"][0], G["box"][1]]
        bw = bw / bw.sum()
    pos = 0
    for ch in chunks(block, a.chunk):
        n = len(ch)
        fr = rdr.read(ch)
        qc += quality_counts(fr)
        X = fr.reshape(n, -1)
        mu, inv = clim.mean_sd(tl.doy[ch], tl.hour[ch])
        bad = ~np.isfinite(X)
        Xf = np.where(bad, mu, X)
        resid = Xf - mu
        z = resid * inv
        X3, Z3, R3 = Xf.reshape(n, n_ch, ncell), z.reshape(n, n_ch, ncell), resid.reshape(n, n_ch, ncell)
        reg_raw[pos:pos + n] = (G["Mreg"].T @ X3.reshape(n * n_ch, ncell).T).T.reshape(n, n_ch, R).transpose(0, 2, 1)
        reg_anom[pos:pos + n] = (G["Mreg"].T @ Z3.reshape(n * n_ch, ncell).T).T.reshape(n, n_ch, R).transpose(0, 2, 1)
        glob_raw[pos:pos + n] = X3 @ G["wflat"]
        glob_anom[pos:pos + n] = Z3 @ G["wflat"]
        xs = X3[:, :, cs].astype("f8") - off_s
        zs, rs = Z3[:, :, cs].astype("f8"), R3[:, :, cs].astype("f8")
        st["x1"] += xs.sum(0); st["x2"] += (xs * xs).sum(0)
        st["r1"] += rs.sum(0); st["r2"] += (rs * rs).sum(0)
        st["z1"] += zs.sum(0); st["z2"] += (zs * zs).sum(0)
        fx = np.concatenate([tail_x, xs.astype("f4")])
        fz = np.concatenate([tail_z, zs.astype("f4")])
        h = len(tail_x)
        for i, L in enumerate(lags):
            s0 = max(h, L)
            if s0 >= h + n:
                continue
            xa, xb = fx[s0:h + n].astype("f8"), fx[s0 - L:h + n - L].astype("f8")
            za_, zb_ = fz[s0:h + n].astype("f8"), fz[s0 - L:h + n - L].astype("f8")
            lagx[i] += (xa * xb).sum(0); lagxa[i] += xa.sum(0); lagxb[i] += xb.sum(0)
            lagz[i] += (za_ * zb_).sum(0); lagza[i] += za_.sum(0); lagzb[i] += zb_.sum(0)
            lagn[i] += h + n - s0
        tail_x, tail_z = fx[-maxlag:], fz[-maxlag:]
        za, zb = Z3[:, :, pa].astype("f8"), Z3[:, :, pb].astype("f8")
        pr["a"] += za.sum(0); pr["b"] += zb.sum(0)
        pr["aa"] += (za * za).sum(0); pr["bb"] += (zb * zb).sum(0); pr["ab"] += (za * zb).sum(0)
        rows = srow[ch]
        m = rows >= 0
        if m.any():
            smm[rows[m]] = z[m]
        if ts_rdr is not None and G["box"] is not None:
            tsb = ts_rdr.read(ch, box=G["box"])[:, 0]
            nino[pos:pos + n] = np.nansum(tsb * bw, axis=(1, 2))
        pos += n
    smm.flush()
    del smm
    rdr.close()
    if ts_rdr:
        ts_rdr.close()
    return dict(block=block, reg_raw=reg_raw, reg_anom=reg_anom, glob_raw=glob_raw,
                glob_anom=glob_anom, nino=nino, st=st, lagx=lagx, lagz=lagz, lagn=lagn,
                lagxa=lagxa, lagxb=lagxb, lagza=lagza, lagzb=lagzb,
                pr=pr, qc=qc, nbytes=rdr.bytes_read, rsec=rdr.read_seconds,
                n=nb)


def pass2(out):
    tl, a = G["tl"], G["args"]
    G["clim"] = C.FittedClimatology.load(os.path.join(out, "climatology.npz"))
    gidx = tl.indices_for_years(*G["years"])
    sel = gidx[::a.sample_stride]
    G["n_samples"] = len(sel)
    G["sample_row"] = np.full(tl.n, -1, "i8")
    G["sample_row"][sel] = np.arange(len(sel))
    G["samples_path"] = os.path.join(a.scratch or out, "samples.f32")
    np.memmap(G["samples_path"], dtype="f4", mode="w+", shape=(len(sel), G["D"])).flush()
    np.save(os.path.join(out, "samples_gidx.npy"), sel)
    blocks = split_blocks(gidx, a.workers * a.blocks_per_worker)
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        res = pool.map(_pass2_worker, blocks)
    dt = time.time() - t0
    n_ch, R = G["nchan"], G["R"]
    T = len(gidx)
    pos_of = np.full(tl.n, -1, "i8")
    pos_of[gidx] = np.arange(T)
    series = {k: np.empty(shape, "f4") for k, shape in [
        ("regional_raw", (T, R, n_ch)), ("regional_anom", (T, R, n_ch)),
        ("global_raw", (T, n_ch)), ("global_anom", (T, n_ch)), ("nino34_raw", (T,))]}
    acc = {k: 0 for k in ("lagx", "lagz", "lagn", "lagxa", "lagxb", "lagza", "lagzb", "qc", "nbytes", "rsec")}
    st = {k: 0 for k in res[0]["st"]}
    pr = {k: 0 for k in res[0]["pr"]}
    for r in res:
        p = pos_of[r["block"]]
        series["regional_raw"][p] = r["reg_raw"]
        series["regional_anom"][p] = r["reg_anom"]
        series["global_raw"][p] = r["glob_raw"]
        series["global_anom"][p] = r["glob_anom"]
        series["nino34_raw"][p] = r["nino"]
        for k in acc:
            acc[k] = acc[k] + r[k]
        for k in st:
            st[k] = st[k] + r["st"][k]
        for k in pr:
            pr[k] = pr[k] + r["pr"][k]
    np.savez(os.path.join(out, "series.npz"), gidx=gidx, hours=tl.hours[gidx], year=tl.year[gidx],
             month=tl.month[gidx], doy=tl.doy[gidx], hour=tl.hour[gidx], **series)
    N = float(T)
    out_stats = {"st": st, "pr": pr, "lagx": acc["lagx"], "lagz": acc["lagz"], "lagn": acc["lagn"], "N": N}
    np.savez(os.path.join(out, "pass2_accumulators.npz"),
             **{f"st_{k}": v for k, v in st.items()}, **{f"pr_{k}": v for k, v in pr.items()},
             lagx=acc["lagx"], lagz=acc["lagz"], lagn=acc["lagn"], N=N, lags=np.array(a.lags),
             lagxa=acc["lagxa"], lagxb=acc["lagxb"], lagza=acc["lagza"], lagzb=acc["lagzb"],
             cells_s=G["cells_s"], pa=G["pa"], pb=G["pb"], pair_km=G["pair_km"])
    C.log(f"pass 2: {T} frames, {acc['nbytes']/1e9:.1f} GB in {dt:.0f}s "
          f"({acc['nbytes']/1e9/dt:.2f} GB/s aggregate); {len(sel)} sampled frames")
    return {"frames": T, "GB_read": acc["nbytes"] / 1e9, "seconds": dt,
            "sampled_frames": int(len(sel)), "sample_stride": a.sample_stride,
            "nan_and_out_of_range_all_years": {lab: acc["qc"][c].tolist()
                                               for c, (lab, _) in enumerate(G["channels"])}}


# --------------------------------------------------------------------------
# Pass 3 helpers
# --------------------------------------------------------------------------
def acf_fft(x, maxlag):
    x = np.asarray(x, "f8") - np.nanmean(x)
    x = np.nan_to_num(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:maxlag + 1]
    return ac / ac[0] if ac[0] > 0 else ac


def efold(ac, dt_hours):
    below = np.nonzero(ac < 1.0 / np.e)[0]
    return float(below[0] * dt_hours) if below.size else None


def mmd2_from_d2(Dxx, Dyy, Dxy, s2):
    Kxx, Kyy, Kxy = np.exp(-Dxx / (2 * s2)), np.exp(-Dyy / (2 * s2)), np.exp(-Dxy / (2 * s2))
    m, n = Kxx.shape[0], Kyy.shape[0]
    return ((Kxx.sum() - np.trace(Kxx)) / (m * (m - 1)) + (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1))
            - 2 * Kxy.mean())


def d2mat(A, B):
    A, B = A.astype("f8"), B.astype("f8")
    return np.clip((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T, 0, None)


def ols_trend(y, t):
    """Slope with standard error inflated for lag-1 autocorrelation of residuals."""
    t = np.asarray(t, "f8")
    y = np.asarray(y, "f8")
    A = np.stack([np.ones_like(t), t - t.mean()], 1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    r1 = np.corrcoef(res[:-1], res[1:])[0, 1] if len(res) > 3 else 0.0
    neff = len(y) * (1 - r1) / (1 + r1) if r1 < 1 else 2
    s2 = (res @ res) / max(1, len(y) - 2)
    se = np.sqrt(s2 / ((t - t.mean()) ** 2).sum()) * np.sqrt(len(y) / max(neff, 2))
    return float(coef[1]), float(se), float(r1)


# --------------------------------------------------------------------------
# Pass 3
# --------------------------------------------------------------------------
def pass3(out, results):
    a = G["args"]
    tl = G["tl"]
    n_ch, ncell, R, D = G["nchan"], G["ncell"], G["R"], G["D"]
    labels = [lab for lab, _ in G["channels"]]
    dt_h = tl.step_hours()
    rng = np.random.default_rng(a.seed + 1)
    S = np.load(os.path.join(out, "series.npz"))
    acc = np.load(os.path.join(out, "pass2_accumulators.npz"))
    sel = np.load(os.path.join(out, "samples_gidx.npy"))
    samples = np.memmap(os.path.join(a.scratch or out, "samples.f32"), dtype="f4", mode="r",
                        shape=(len(sel), D))
    syear = tl.year[sel]
    tr = np.nonzero((syear >= G["ref"][0]) & (syear <= G["ref"][1]))[0]
    te = np.nonzero((syear >= G["test"][0]) & (syear <= G["test"][1]))[0]
    if a.pca_max_samples and len(tr) > a.pca_max_samples:
        tr = np.sort(rng.choice(tr, a.pca_max_samples, replace=False))
    C.log(f"pass 3: {len(tr)} training and {len(te)} held-out sampled frames")
    sqrtw = np.tile(np.sqrt(G["wflat"] * ncell), n_ch).astype("f4")  # mean weight 1
    Atr_all = np.nan_to_num(np.asarray(samples[tr]))   # standardized anomalies, training
    Ate_all = np.nan_to_num(np.asarray(samples[te]))   # held-out
    # sanity check: standardized anomalies should have SD near 1 and few huge values
    chk = {}
    for c_, (lab, _) in enumerate(G["channels"]):
        zt = Ate_all[:, c_ * ncell:(c_ + 1) * ncell]
        chk[lab] = {"sd": float(zt.std()), "max_abs": float(np.abs(zt).max()),
                    "fraction_abs_gt_10": float((np.abs(zt) > 10).mean())}
        if not (0.5 < chk[lab]["sd"] < 2.0):          # a scaling error: fail under --strict-check
            C.log(f"WARNING standardization {lab}: {chk[lab]}")
            G["check_failed"] = True
        elif chk[lab]["fraction_abs_gt_10"] > 1e-3:    # heavy tails are real data, not an error
            C.log(f"NOTE heavy tails {lab}: {chk[lab]}")
    results["standardization_check_heldout"] = chk

    # ---- 1. variance explained by the climatology; autocorrelation --------
    N = float(acc["N"])
    var_x = acc["st_x2"] / N - (acc["st_x1"] / N) ** 2
    var_r = acc["st_r2"] / N - (acc["st_r1"] / N) ** 2
    frac_clim = 1 - var_r / np.where(var_x > 0, var_x, np.nan)
    lags = acc["lags"]
    mz = acc["st_z1"] / N
    vz = acc["st_z2"] / N - mz ** 2
    mx = acc["st_x1"] / N
    acf_cells = {}
    for i, L in enumerate(lags):
        nl = max(acc["lagn"][i], 1)
        cz = (acc["lagz"][i] / nl - acc["lagza"][i] * acc["lagzb"][i] / nl ** 2) / np.where(vz > 0, vz, np.nan)
        cx = (acc["lagx"][i] / nl - acc["lagxa"][i] * acc["lagxb"][i] / nl ** 2) / np.where(var_x > 0, var_x, np.nan)
        acf_cells[int(L)] = {"anomaly_median": np.nanmedian(cz, axis=1),
                             "anomaly_q10_q90": np.nanpercentile(cz, [10, 90], axis=1).T,
                             "raw_median": np.nanmedian(cx, axis=1)}
    maxlag = int(min(len(S["global_anom"]) // 4, 1460 * 2))
    reg_acf_lag = {}
    for L in (1, 4, 28, 120, 1460):
        if L > maxlag:
            continue
        vals = np.array([[acf_fft(S["regional_anom"][:, r, c], L)[L] for c in range(n_ch)]
                         for r in range(R)])
        reg_acf_lag[L] = np.nanmedian(vals, axis=0)
    glob_acf = np.array([acf_fft(S["global_anom"][:, c], maxlag) for c in range(n_ch)])
    reg_efold = np.array([[efold(acf_fft(S["regional_anom"][:, r, c], min(maxlag, 2000)), dt_h) or np.nan
                           for c in range(n_ch)] for r in range(R)])
    results["temporal"] = {
        "output_interval_hours": dt_h,
        "fraction_of_raw_variance_explained_by_seasonal_and_diurnal_climatology_median_by_channel":
            dict(zip(labels, np.nanmedian(frac_clim, axis=1))),
        "cell_autocorrelation_by_lag_hours": {
            f"{int(L*dt_h)}h": {"anomaly_median": dict(zip(labels, v["anomaly_median"])),
                                 "raw_median": dict(zip(labels, v["raw_median"]))}
            for L, v in acf_cells.items()},
        "regional_mean_anomaly_autocorrelation_median_over_regions": {
            f"{int(L*dt_h)}h": dict(zip(labels, v)) for L, v in reg_acf_lag.items()},
        "regional_mean_anomaly_efolding_hours_median": dict(zip(labels, np.nanmedian(reg_efold, axis=0))),
    }
    np.savez(os.path.join(out, "acf.npz"), lags=lags, dt_h=dt_h, glob_acf=glob_acf,
             cell_anom=np.array([acf_cells[int(L)]["anomaly_median"] for L in lags]),
             cell_raw=np.array([acf_cells[int(L)]["raw_median"] for L in lags]),
             cell_anom_q=np.array([acf_cells[int(L)]["anomaly_q10_q90"] for L in lags]),
             reg_efold=reg_efold)

    # ---- 2. spatial correlation against distance ---------------------------
    pa_n = N
    ma, mb = acc["pr_a"] / pa_n, acc["pr_b"] / pa_n
    va, vb = acc["pr_aa"] / pa_n - ma ** 2, acc["pr_bb"] / pa_n - mb ** 2
    corr = (acc["pr_ab"] / pa_n - ma * mb) / np.sqrt(np.clip(va * vb, 1e-30, None))
    km = acc["pair_km"]
    edges = np.concatenate([np.arange(0, 3000, 100), np.arange(3000, 20001, 500)])
    mids = 0.5 * (edges[1:] + edges[:-1])
    binned = np.full((n_ch, len(mids)), np.nan)
    for i in range(len(mids)):
        m = (km >= edges[i]) & (km < edges[i + 1])
        if m.sum() >= 20:
            binned[:, i] = np.nanmean(corr[:, m], axis=1)
    efold_km = []
    for c in range(n_ch):
        below = np.nonzero(binned[c] < 1 / np.e)[0]
        efold_km.append(float(mids[below[0]]) if below.size else None)
    first_bin = np.nonzero(np.isfinite(binned[0]))[0]
    results["spatial"] = {"anomaly_decorrelation_length_km_by_channel": dict(zip(labels, efold_km)),
                          "correlation_in_first_distance_bin": dict(zip(labels, binned[:, first_bin[0]] if first_bin.size else [None] * n_ch)),
                          "first_bin_km": [float(edges[first_bin[0]]), float(edges[first_bin[0] + 1])] if first_bin.size else None}
    np.savez(os.path.join(out, "spatial.npz"), mids=mids, binned=binned, labels=labels)

    # ---- 3. EOFs: global and per region, with held-out error --------------
    ks = [k for k in (1, 2, 3, 5, 8, 10, 16, 20, 32, 50, 100, 200) if k <= a.global_kmax]
    ks_r = [k for k in ks if k <= a.kmax]
    eof = {}
    if a.global_eof and len(tr) > 3:
        A = Atr_all * sqrtw
        gmean = A.mean(0)
        A -= gmean
        w, comps = C.pca_topk(A, a.global_kmax)
        tot = w.sum()
        Bt = (Ate_all * sqrtw - gmean).astype("f8")
        totb = (Bt * Bt).sum()
        proj = Bt @ comps.T.astype("f8")
        held = {k: float(1 - (proj[:, :k] ** 2).sum() / totb) for k in ks if k <= comps.shape[0]}
        cum = np.cumsum(w) / tot
        eof["global"] = {"explained_cumulative_first_200": cum[:200],
                         "k_for_90_95_99": [int(np.searchsorted(cum, q) + 1) for q in (0.9, 0.95, 0.99)],
                         "heldout_unexplained_fraction_by_k": held}
        del A, Bt, proj
    kmax = a.kmax
    reg_comps, reg_means, reg_cols = [], [], []
    k9, k95, k99, held_r, held_by_year = [], [], [], [], []
    te_years = syear[te]
    uyears = np.unique(te_years)
    for r, reg in enumerate(G["regions"]):
        cols = np.concatenate([c * ncell + reg["cells"] for c in range(n_ch)])
        A = Atr_all[:, cols] * sqrtw[cols]
        mrow = A.mean(0)
        A -= mrow
        w, comps = C.pca_topk(A, kmax)
        cum = np.cumsum(w) / w.sum()
        k9.append(int(np.searchsorted(cum, 0.9) + 1))
        k95.append(int(np.searchsorted(cum, 0.95) + 1))
        k99.append(int(np.searchsorted(cum, 0.99) + 1))
        Bt = (Ate_all[:, cols] * sqrtw[cols] - mrow).astype("f8")
        pj = Bt @ comps.T.astype("f8")
        tb = (Bt * Bt).sum()
        held_r.append([1 - (pj[:, :k] ** 2).sum() / tb if k <= comps.shape[0] else np.nan for k in ks_r])
        k8 = min(8, comps.shape[0])
        held_by_year.append([1 - (pj[te_years == y, :k8] ** 2).sum() / max((Bt[te_years == y] ** 2).sum(), 1e-30)
                             for y in uyears])
        pad = np.zeros((kmax, len(cols)), "f4")
        pad[:comps.shape[0]] = comps
        reg_comps.append(pad)
        reg_means.append(mrow.astype("f4"))
        reg_cols.append(cols)
    held_r = np.array(held_r)
    eof["regional"] = {
        "k_for_90_95_99_median_over_regions": [float(np.median(k9)), float(np.median(k95)), float(np.median(k99))],
        "k_for_90_95_99_max_over_regions": [int(max(k9)), int(max(k95)), int(max(k99))],
        "heldout_unexplained_fraction_median_by_k": dict(zip(ks_r, np.nanmedian(held_r, 0))),
        "heldout_unexplained_fraction_worst_region_by_k": dict(zip(ks_r, np.nanmax(held_r, 0))),
        "heldout_unexplained_fraction_k8_by_year_median_over_regions":
            dict(zip(uyears.tolist(), np.nanmedian(np.array(held_by_year), 0)))}
    results["eof"] = eof
    np.savez(os.path.join(out, "eofs.npz"), kmax=kmax, ks=np.array(ks_r), held_r=held_r,
             k90=np.array(k9), k95=np.array(k95), k99=np.array(k99),
             comps=np.concatenate([c.ravel() for c in reg_comps]),
             means=np.concatenate(reg_means),
             cols=np.concatenate(reg_cols), lens=np.array([len(c) for c in reg_cols]),
             sqrtw=sqrtw,
             global_cum=np.asarray(eof.get("global", {}).get("explained_cumulative_first_200", [])))

    # ---- 4. kernel diagnostics on real frames ------------------------------
    tgt = target_region()
    cols = reg_cols[tgt]
    comps8 = reg_comps[tgt][:8].astype("f8")
    mrow = reg_means[tgt].astype("f8")
    regcells = G["regions"][tgt]["cells"]
    Zte = Ate_all                                           # standardized anomalies

    def reps(Z):
        """Frame representations compared in the paper (no area weighting)."""
        Zr = Z[:, cols].astype("f8")
        return {"full_frame": Z,
                "region_frame": Zr,
                "region_channel_means": np.stack([Z[:, c * ncell + regcells].mean(1) for c in range(n_ch)], 1),
                "region_8_pcs": ((Zr * sqrtw[cols]) - mrow) @ comps8.T}

    # distances between frames at least 30 days apart
    nte = len(te)
    gap = int(round(30 * 24 / (dt_h * a.sample_stride)))
    i1 = rng.integers(0, nte, size=4000)
    i2 = rng.integers(0, nte, size=4000)
    keep = np.abs(i1 - i2) >= max(gap, 1)
    i1, i2 = i1[keep][:1500], i2[keep][:1500]
    kern = {}
    R1, R2 = reps(Zte[i1]), reps(Zte[i2])
    for name in R1:
        d2 = C.sqdist_pairs(R1[name], R2[name])
        med = float(np.median(d2))
        kern[name] = {"dimension": int(R1[name].shape[1]),
                      "median_sq_distance": med,
                      "sq_distance_q05_q95": np.percentile(d2, [5, 95]),
                      "fraction_kernel_exactly_zero_bandwidth1": float(np.mean(np.exp(-d2 / 2.0) == 0.0)),
                      "median_kernel_bandwidth1": float(np.median(np.exp(-d2 / 2.0))),
                      "median_heuristic_sigma2": med}
    # injected regional shift: MMD of shift against null, both bandwidths
    shift_cols_full = cols  # all channels of the target region
    n_s = min(a.mmd_n, nte // 2)
    mmd = {name: {"bw1": {}, "median": {}} for name in R1}
    delta = 1.0 / 16.0
    for size in a.shift_sizes:
        tmp = {name: {"bw1": [[], []], "median": [[], []]} for name in R1}
        for rep in range(a.mmd_reps):
            perm = rng.permutation(nte)
            X, Y = Zte[perm[:n_s]], Zte[perm[n_s:2 * n_s]]
            Ys = Y.copy()
            Ys[:, shift_cols_full] += size
            RX, RYn, RYs = reps(X), reps(Y), reps(Ys)
            for name in RX:
                Dxx, Dyy0, Dxy0 = d2mat(RX[name], RX[name]), d2mat(RYn[name], RYn[name]), d2mat(RX[name], RYn[name])
                Dyy1, Dxy1 = d2mat(RYs[name], RYs[name]), d2mat(RX[name], RYs[name])
                for bwname, s2 in (("bw1", 1.0), ("median", kern[name]["median_heuristic_sigma2"])):
                    tmp[name][bwname][0].append(mmd2_from_d2(Dxx, Dyy0, Dxy0, s2))
                    tmp[name][bwname][1].append(mmd2_from_d2(Dxx, Dyy1, Dxy1, s2))
        for name in R1:
            for bwname in ("bw1", "median"):
                null, sh = np.array(tmp[name][bwname][0]), np.array(tmp[name][bwname][1])
                sd = null.std(ddof=1) if len(null) > 1 else np.nan
                mmd[name][bwname][str(size)] = {
                    "null_mean": float(null.mean()), "null_sd": float(sd),
                    "shift_mean": float(sh.mean()),
                    "signal_to_null_sd": float((sh.mean() - null.mean()) / sd) if sd and sd > 0 else None,
                    "shift_mmd2_exceeds_published_drift_1_16": bool(sh.mean() > delta)}
    results["kernel"] = {"target_region": region_desc(tgt), "pairs": int(len(i1)),
                         "representations": kern,
                         "injected_shift_in_target_region": mmd,
                         "note": "shift = +size standard deviations added to every channel and cell "
                                 "of the target region; MMD^2 unbiased, n per sample = %d, reps = %d"
                                 % (n_s, a.mmd_reps)}

    # ---- 5. trends ----------------------------------------------------------
    yrs = S["year"]
    uy = np.unique(yrs)
    full_years = [y for y in uy if (yrs == y).sum() >= 0.9 * np.median([(yrs == q).sum() for q in uy])]
    ann = np.array([S["global_raw"][yrs == y].mean(0) for y in full_years])
    trends = {}
    for c, lab in enumerate(labels):
        s, se, r1 = ols_trend(ann[:, c], np.array(full_years))
        trends[lab] = {"per_decade": 10 * s, "se_per_decade": 10 * se, "lag1_residual_corr": r1}
    results["trend_global_mean_physical_units"] = trends

    # ---- 6. Nino 3.4 and ENSO response in the frame -------------------------
    if np.isfinite(S["nino34_raw"]).any():
        months = S["year"] * 12 + (S["month"] - 1)
        um = np.unique(months)
        mon = np.array([np.nanmean(S["nino34_raw"][months == m]) for m in um])
        moy = um % 12
        refm = (um // 12 >= G["ref"][0]) & (um // 12 <= G["ref"][1])
        clim_m = np.array([np.nanmean(mon[refm & (moy == k)]) for k in range(12)])
        anom = mon - clim_m[moy]
        # remove linear trend before defining episodes (relative index)
        tt = np.arange(len(anom))
        anom_dt = anom - np.polyval(np.polyfit(tt, anom, 1), tt)
        oni = np.convolve(anom_dt, np.ones(3) / 3, mode="same")
        episodes = []
        for sign, name in ((1, "El Nino"), (-1, "La Nina")):
            on = sign * oni >= 0.5
            i = 0
            while i < len(on):
                if on[i]:
                    j = i
                    while j < len(on) and on[j]:
                        j += 1
                    if j - i >= 5:
                        episodes.append({"type": name, "start": f"{um[i]//12}-{um[i]%12+1:02d}",
                                         "end": f"{um[j-1]//12}-{um[j-1]%12+1:02d}",
                                         "peak": float(sign * np.max(sign * oni[i:j]))})
                    i = j
                else:
                    i += 1
        # correlation of the index with monthly regional anomalies of each channel
        reg_m = np.array([S["regional_anom"][months == m].mean(0) for m in um])  # [M, R, C]
        cc = np.full((R, n_ch), np.nan)
        for r in range(R):
            for c in range(n_ch):
                y = reg_m[:, r, c]
                if np.std(y) > 0:
                    cc[r, c] = np.corrcoef(oni, y)[0, 1]
        order = np.argsort(-np.abs(np.nan_to_num(cc)).ravel())[:10]
        results["enso"] = {
            "index": "Nino 3.4 area mean of %s, monthly anomaly vs reference years, detrended, 3-month mean" % G["ts_var"],
            "n_el_nino": sum(e["type"] == "El Nino" for e in episodes),
            "n_la_nina": sum(e["type"] == "La Nina" for e in episodes),
            "episodes": episodes,
            "strongest_frame_correlations": [{"region": region_desc(int(k // n_ch)),
                                              "channel": labels[int(k % n_ch)],
                                              "corr": float(cc.ravel()[k])} for k in order]}
        np.savez(os.path.join(out, "enso.npz"), months=um, oni=oni, corr=cc)
    else:
        results["enso"] = {"index": None, "note": "no surface-temperature variable found"}
    del samples, Atr_all, Ate_all


def target_region():
    """Tile containing the Nino 3.4 box centre (0N, 210E); else tile 0."""
    for r, reg in enumerate(G["regions"]):
        if reg["lat"][0] <= 0.0 < reg["lat"][1] and reg["lon"][0] <= 210.0 < reg["lon"][1]:
            return r
    return 0


def region_desc(r):
    reg = G["regions"][r]
    return {"id": r, "lat": reg["lat"], "lon": reg["lon"], "cells": int(len(reg["cells"]))}


# --------------------------------------------------------------------------
# Pass 4
# --------------------------------------------------------------------------
def _pass4_worker(block):
    a = G["args"]
    tl, clim = G["tl"], G["clim"]
    rdr = C.FrameReader(tl, G["channels"])
    E = G["eofs"]
    mm = np.memmap(G["reduced_path"], dtype="f4", mode="r+", shape=(G["T4"], G["R"], E["kmax"]))
    pos_of = G["pos_of4"]
    for ch in chunks(block, a.chunk):
        fr = rdr.read(ch)
        X = fr.reshape(len(ch), -1)
        mu, inv = clim.mean_sd(tl.doy[ch], tl.hour[ch])
        z = np.nan_to_num((np.where(np.isfinite(X), X, mu) - mu) * inv)
        out = np.empty((len(ch), G["R"], E["kmax"]), "f4")
        for r in range(G["R"]):
            zr = z[:, E["cols"][r]] * E["sqrtw"][E["cols"][r]] - E["means"][r]
            out[:, r] = zr @ E["comps"][r].T
        mm[pos_of[ch]] = out
    mm.flush()
    rdr.close()
    return rdr.bytes_read


def pass4(out):
    a = G["args"]
    tl = G["tl"]
    G["clim"] = C.FittedClimatology.load(os.path.join(out, "climatology.npz"))
    z = np.load(os.path.join(out, "eofs.npz"))
    kmax = int(z["kmax"])
    lens = z["lens"]
    offs = np.concatenate([[0], np.cumsum(lens)])
    comps, cols, means = [], [], []
    for r in range(len(lens)):
        cols.append(z["cols"][offs[r]:offs[r + 1]])
        means.append(z["means"][offs[r]:offs[r + 1]])
        comps.append(z["comps"][offs[r] * kmax:offs[r + 1] * kmax].reshape(kmax, lens[r]))
    G["eofs"] = {"kmax": kmax, "cols": cols, "means": means, "comps": comps, "sqrtw": z["sqrtw"]}
    gidx = tl.indices_for_years(*G["years"])
    G["T4"] = len(gidx)
    G["pos_of4"] = np.full(tl.n, -1, "i8")
    G["pos_of4"][gidx] = np.arange(len(gidx))
    G["reduced_path"] = os.path.join(out, "reduced.f32")
    np.memmap(G["reduced_path"], dtype="f4", mode="w+", shape=(len(gidx), G["R"], kmax)).flush()
    t0 = time.time()
    blocks = split_blocks(gidx, a.workers * a.blocks_per_worker)
    with mp.get_context("fork").Pool(a.workers) as pool:
        nb = sum(pool.map(_pass4_worker, blocks))
    dt = time.time() - t0
    C.save_json({"shape": [len(gidx), G["R"], kmax], "dtype": "float32", "order": "time, region, pc",
                 "gidx_file": "series.npz (gidx)",
                 "regions": [region_desc(r) for r in range(G["R"])]},
                os.path.join(out, "reduced_meta.json"))
    C.log(f"pass 4: reduced stream {len(gidx)}x{G['R']}x{kmax} written in {dt:.0f}s")
    return {"seconds": dt, "GB_read": nb / 1e9, "shape": [len(gidx), G["R"], kmax]}


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True, help="index.json from inventory.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", help="directory for the large sample file (use $SCRATCH)")
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 4, 7])
    ap.add_argument("--var-map")
    ap.add_argument("--ref-years", type=int, nargs=2, help="default: first 30 years")
    ap.add_argument("--years", type=int, nargs=2, help="analysis years, default: all")
    ap.add_argument("--test-years", type=int, nargs=2, help="held-out years, default: last 10")
    ap.add_argument("--nharm", type=int, default=3)
    ap.add_argument("--var-floor-frac", type=float, default=0.1,
                    help="variance floor per value, as a fraction of its mean squared residual")
    ap.add_argument("--region-deg", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--pass1-blocks", type=int, default=16)
    ap.add_argument("--blocks-per-worker", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=40, help="frames per read")
    ap.add_argument("--sample-stride", type=int, default=8, help="keep every n-th frame for pass 3")
    ap.add_argument("--cell-sample", type=int, default=4000)
    ap.add_argument("--pair-sample", type=int, default=20000)
    ap.add_argument("--lags", type=int, nargs="+", default=[1, 2, 4, 8, 28, 56, 120])
    ap.add_argument("--kmax", type=int, default=32, help="regional EOFs kept")
    ap.add_argument("--global-eof", type=int, default=1)
    ap.add_argument("--global-kmax", type=int, default=200)
    ap.add_argument("--pca-max-samples", type=int, default=4000)
    ap.add_argument("--mmd-n", type=int, default=200)
    ap.add_argument("--mmd-reps", type=int, default=20)
    ap.add_argument("--shift-sizes", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--passes", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--strict-check", action="store_true",
                    help="exit with code 3 if standardized anomalies are not near unit scale")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.scratch:
        os.makedirs(args.scratch, exist_ok=True)
    t0 = time.time()
    setup(args)
    rpath = os.path.join(args.out, "results.json")
    results = C.load_json(rpath) if os.path.exists(rpath) else {}
    tl = G["tl"]
    results["config"] = {k: v for k, v in vars(args).items()}
    results["frame"] = {"channels": [lab for lab, _ in G["channels"]], "variables": [v for _, v in G["channels"]],
                        "nlat": G["nlat"], "nlon": G["nlon"], "values": G["D"],
                        "MB_float32": G["D"] * 4 / 1e6,
                        "output_interval_hours": tl.step_hours(),
                        "frames_per_year_median": float(np.median(np.bincount(tl.year - tl.year.min())[np.bincount(tl.year - tl.year.min()) > 0])),
                        "years": [int(tl.year.min()), int(tl.year.max())],
                        "reference_years": G["ref"], "analysis_years": G["years"], "heldout_years": G["test"],
                        "regions": G["R"], "region_deg": args.region_deg, "grid_source": G["ginfo"]}
    results["frame"]["GB_per_year"] = results["frame"]["MB_float32"] * results["frame"]["frames_per_year_median"] / 1e3
    if 1 in args.passes:
        results["pass1"] = pass1(args.out)
        C.save_json(results, rpath)
    if 2 in args.passes:
        results["pass2"] = pass2(args.out)
        C.save_json(results, rpath)
    if 3 in args.passes:
        pass3(args.out, results)
        C.save_json(results, rpath)
    if 4 in args.passes:
        results["pass4"] = pass4(args.out)
        C.save_json(results, rpath)
    results["wall_seconds_last_run"] = time.time() - t0
    C.save_json(results, rpath)
    C.log(f"done in {time.time()-t0:.0f}s; results in {rpath}")
    if args.strict_check and G.get("check_failed"):
        C.log("standardization check FAILED (--strict-check): exit code 3 stops dependent jobs")
        raise SystemExit(3)


if __name__ == "__main__":
    main()
