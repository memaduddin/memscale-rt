#!/usr/bin/env python3
"""Magnitude and location of negative moisture values in the EAMv3 AI-training data.

For each specific_total_water_<layer> variable (default layers 1, 4 and 7) over all files
of the inventory it reports, in kg/kg:
  counts below 0, -1e-8, -1e-6, -1e-5, -1e-4 and -1e-3, and above 0.06
  the minimum, with its date and grid location
  the 20 most negative values with date and location
  a histogram of negative values in decades of magnitude
  counts below -1e-6 by year, by calendar month and by 10-degree latitude band
Output: <out>/moisture_check.json and a short text summary on stdout.
"""
import argparse
import heapq
import json
import multiprocessing as mp
import os

import cftime
import netCDF4
import numpy as np

import common as C

THRESH = [0.0, -1e-8, -1e-6, -1e-5, -1e-4, -1e-3]
HIST_EDGES = -np.logspace(-12, -1, 12)[::-1]      # -0.1 ... -1e-12
G = {}


def per_file(fi):
    f = G["files"][fi]
    out = {}
    with netCDF4.Dataset(f["path"]) as ds:
        ds.set_auto_mask(False)
        dates = cftime.num2date(np.asarray(f["time_hours"]), C.COMMON_TIME_UNITS, calendar=f.get("calendar", "noleap"))
        years = np.array([d.year for d in dates])
        months = np.array([d.month for d in dates])
        for var in G["vars"]:
            if var not in ds.variables:
                continue
            x = np.asarray(ds.variables[var][:], dtype="f8")              # (t, lat, lon)
            fill = getattr(ds.variables[var], "_FillValue", None)
            if fill is not None:
                x[x == fill] = np.nan
            r = {"n": int(np.isfinite(x).sum()),
                 "below": [int((x < t).sum()) for t in THRESH],
                 "above_0.06": int((x > 0.06).sum()),
                 "hist": np.histogram(x[x < 0], bins=np.append(HIST_EDGES, 0.0))[0].tolist(),
                 "by_year": {}, "by_month": {}, "by_lat10": np.zeros(18, "i8")}
            neg = x < -1e-6
            for y in np.unique(years):
                r["by_year"][int(y)] = int(neg[years == y].sum())
            for m in np.unique(months):
                r["by_month"][int(m)] = int(neg[months == m].sum())
            band = np.clip(((G["lat"] + 90.0) // 10).astype(int), 0, 17)
            per_lat = neg.sum(axis=(0, 2))
            np.add.at(r["by_lat10"], band, per_lat)
            r["by_lat10"] = r["by_lat10"].tolist()
            k = min(20, x.size)
            flat = np.argpartition(np.nan_to_num(x, nan=np.inf).ravel(), k - 1)[:k]
            top = []
            for i in flat:
                t, a, b = np.unravel_index(i, x.shape)
                top.append((float(x[t, a, b]), str(dates[t]), float(G["lat"][a]), float(G["lon"][b])))
            r["top"] = top
            out[var] = r
    return out


def merge(acc, part):
    for var, r in part.items():
        a = acc.setdefault(var, {"n": 0, "below": [0] * len(THRESH), "above_0.06": 0,
                                 "hist": [0] * len(HIST_EDGES), "by_year": {}, "by_month": {},
                                 "by_lat10": [0] * 18, "top": []})
        a["n"] += r["n"]
        a["below"] = [u + v for u, v in zip(a["below"], r["below"])]
        a["above_0.06"] += r["above_0.06"]
        a["hist"] = [u + v for u, v in zip(a["hist"], r["hist"])]
        for key in ("by_year", "by_month"):
            for k, v in r[key].items():
                a[key][k] = a[key].get(k, 0) + v
        a["by_lat10"] = [u + v for u, v in zip(a["by_lat10"], r["by_lat10"])]
        a["top"] = heapq.nsmallest(20, a["top"] + r["top"], key=lambda z: z[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 4, 7])
    ap.add_argument("--stem", default="specific_total_water")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    index = C.load_json(args.index)
    files = [f for f in index["files"] if "time_hours" in f]
    var_names = [f"{args.stem}_{k}" for k in args.layers]
    lat, lon, _, _ = C.find_grid(index, var_names[0])
    G.update(files=files, vars=var_names, lat=np.asarray(lat), lon=np.asarray(lon))
    acc = {}
    with mp.Pool(args.workers) as pool:
        for k, part in enumerate(pool.imap_unordered(per_file, range(len(files)), chunksize=1)):
            merge(acc, part)
            if (k + 1) % 50 == 0:
                C.log(f"{k + 1}/{len(files)} files")
    res = {"thresholds_kg_per_kg": THRESH, "hist_edges_kg_per_kg": HIST_EDGES.tolist() + [0.0], "variables": acc}
    os.makedirs(args.out, exist_ok=True)
    C.save_json(res, os.path.join(args.out, "moisture_check.json"))
    for var, a in acc.items():
        mn = a["top"][0] if a["top"] else None
        frac = a["below"][2] / max(a["n"], 1)
        print(f"{var}: n={a['n']:,}; <0: {a['below'][0]:,}; <-1e-6: {a['below'][2]:,} ({100 * frac:.4f}%); "
              f"<-1e-5: {a['below'][3]:,}; <-1e-4: {a['below'][4]:,}; <-1e-3: {a['below'][5]:,}; >0.06: {a['above_0.06']:,}")
        if mn:
            print(f"   minimum {mn[0]:.4e} kg/kg ({mn[0] * 1e3:.4f} g/kg) at {mn[1]}, lat {mn[2]:.2f}, lon {mn[3]:.2f}")


if __name__ == "__main__":
    main()
