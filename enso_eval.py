#!/usr/bin/env python3
"""ENSO onset analysis for the detection replay (tasks #19-#22).

Reads the test-year alarms that detect_eval.py logs (KCUSUM, MCUSUM and ocd, every reference
mode and operating point, no injected shift) and asks whether the detectors alarm near the
onsets of El Nino and La Nina events in the test years.

For each detector, mode and operating point:
  hit         at least one alarm in [onset - pre, onset + post]
  delay       first alarm in the window minus the first day of the onset month (may be negative)
  localized   the unit of that alarm is a region overlapping the Nino 3.4 box (5S-5N, 170W-120W);
              regional detectors only
  chance      the hit fraction for windows of the same length placed at random positions that
              overlap no onset window (the fraction expected from the background alarm rate)
  background  alarms per year outside every onset window

Onset tables (month of onset = centre month of the first of at least five consecutive
overlapping three-month seasons at or beyond +-0.5 C):
  dataset   the simulation's own Nino 3.4 index (primary ground truth)
  oni_v5    NOAA CPC Oceanic Nino Index, ERSST v5
  roni_v5   NOAA CPC Relative Oceanic Nino Index, ERSST v5 (tropical-mean SST removed)

Usage:
  python enso_eval.py --detect "$RUN/detect" [--table dataset] [--pre-days 60] [--post-days 180]
Writes enso_results.json and enso_table.csv to the detect directory.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

ONSETS = {
    "dataset": {"el_nino": ["2015-04", "2018-10"],
                "la_nina": ["2011-08", "2016-08", "2017-10", "2020-08"]},
    "oni_v5": {"el_nino": ["2014-10", "2018-09", "2019-11"],
               "la_nina": ["2011-08", "2016-08", "2017-10", "2020-08"]},
    "roni_v5": {"el_nino": ["2015-03", "2018-10"],
                "la_nina": ["2011-08", "2016-06", "2017-08", "2020-05"]},
}
NINO34 = (-5.0, 5.0, 190.0, 240.0)          # lat0, lat1, lon0, lon1 (degrees east)
CUM_NOLEAP = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def month_hours(ym, calendar):
    """Hours since 1900-01-01 00:00 of the first day of month 'YYYY-MM' (the common time axis)."""
    y, m = (int(v) for v in ym.split("-"))
    if calendar in ("noleap", "365_day"):
        return float(((y - 1900) * 365 + CUM_NOLEAP[m - 1]) * 24)
    import cftime
    return float(cftime.date2num(cftime.datetime(y, m, 1, calendar=calendar),
                                 "hours since 1900-01-01 00:00:00", calendar=calendar))


def nino_units(regions):
    lat0, lat1, lon0, lon1 = NINO34
    out = set()
    for r, g in enumerate(regions):
        la, lo = g["lat"], g["lon"]
        if la[0] < lat1 and la[1] > lat0 and lo[0] < lon1 and lo[1] > lon0:
            out.add(r)
    return out


def iter_ops(res):
    """Yield (detector, mode, op) for every logged operating point."""
    for mode, dets in res["modes"].items():
        for name, d in dets.items():
            if name == "kcusum":
                for kd, kv in d.items():
                    for op in kv["ops"]:
                        yield kd, mode, op
            else:
                for op in d["ops"]:
                    yield name, mode, op


def analyse(alarms, n_replays, windows, test_lo, test_hi, local_units, regional, rng, n_chance=2000):
    """alarms: list of [replay, hours, unit].  windows: list of (kind, start, lo, hi) in hours."""
    al = np.array(alarms, float).reshape(-1, 3)
    per = [al[al[:, 0] == i] for i in range(n_replays)]
    events = []
    for kind, start, lo, hi in windows:
        hits, delays, local = [], [], []
        for a in per:
            inw = a[(a[:, 1] >= lo) & (a[:, 1] <= hi)]
            hits.append(len(inw) > 0)
            if len(inw):
                j = int(inw[:, 1].argmin())
                delays.append((inw[j, 1] - start) / 24.0)
                if regional:
                    local.append(int(inw[j, 2]) in local_units)
        events.append({"kind": kind, "onset_hours": start, "hit_fraction": float(np.mean(hits)),
                       "median_delay_days": float(np.median(delays)) if delays else None,
                       "localized_fraction": float(np.mean(local)) if local else None})
    # chance: windows of the same length at random positions that overlap no onset window
    length = windows[0][3] - windows[0][2] if windows else 0.0
    starts = rng.uniform(test_lo, test_hi - length, 20 * n_chance)
    clear = np.ones(len(starts), bool)
    for _, _, lo, hi in windows:
        clear &= (starts + length < lo) | (starts > hi)
    starts = starts[clear][:n_chance]
    chance = []
    for a in per:
        t = np.sort(a[:, 1])
        if len(t) == 0:
            chance.append(0.0)
            continue
        k = np.searchsorted(t, starts, side="left")
        chance.append(np.mean((k < len(t)) & (t[np.minimum(k, len(t) - 1)] <= starts + length)))
    # background rate outside all windows
    years_out = (test_hi - test_lo - sum(hi - lo for _, _, lo, hi in windows)) / (24.0 * 365.0)
    outside = []
    for a in per:
        m = np.ones(len(a), bool)
        for _, _, lo, hi in windows:
            m &= (a[:, 1] < lo) | (a[:, 1] > hi)
        outside.append(m.sum() / years_out)
    return events, float(np.mean(chance)) if chance else None, float(np.mean(outside))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detect", required=True, help="directory with detect_results*.json and gram_meta.json")
    ap.add_argument("--table", default="dataset", choices=sorted(ONSETS))
    ap.add_argument("--pre-days", type=float, default=60.0)
    ap.add_argument("--post-days", type=float, default=180.0)
    ap.add_argument("--calendar", default="noleap")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--onsets", type=json.loads, default=None,
                    help='custom table, e.g. \'{"el_nino": ["1978-04"], "la_nina": []}\' (for tests)')
    args = ap.parse_args()
    if args.onsets is not None:
        ONSETS["custom"] = args.onsets
        args.table = "custom"
    meta = json.load(open(os.path.join(args.detect, "gram_meta.json")))
    local_units = nino_units(meta["regions"])
    rng = np.random.default_rng(args.seed)
    rows, out = [], {"table": args.table, "onsets": ONSETS[args.table], "pre_days": args.pre_days,
                     "post_days": args.post_days, "nino34_units": sorted(local_units), "results": []}
    for path in sorted(glob.glob(os.path.join(args.detect, "detect_results*.json"))):
        res = json.load(open(path))
        ty = res["config"]["test_years"]
        test_lo, test_hi = month_hours(f"{ty[0]}-01", args.calendar), month_hours(f"{ty[1] + 1}-01", args.calendar)
        windows = []
        for kind, months in ONSETS[args.table].items():
            for ym in months:
                s = month_hours(ym, args.calendar)
                if test_lo <= s < test_hi:
                    windows.append((kind, s, s - 24.0 * args.pre_days, s + 24.0 * args.post_days))
        n_rep = int(res["config"].get("calib_replays", 1))
        for det, mode, op in iter_ops(res):
            if "test_alarms" not in op:
                continue
            reps = n_rep if det in ("global_full", "regional_full", "global_means", "regional_means") else 1
            regional = det.startswith("regional") or det in ("mcusum_regional", "ocd_regional")
            ev, chance, bg = analyse(op["test_alarms"], reps, windows, test_lo, test_hi, local_units,
                                     regional, rng)
            rec = {"detector": det, "mode": mode, "target_per_year": op["target_per_year"],
                   "test_rate": op["test_rate"], "background_rate": bg, "chance_hit": chance, "events": ev}
            out["results"].append(rec)
            for kind in ONSETS[args.table]:
                e = [x for x in ev if x["kind"] == kind]
                if not e:
                    continue
                dl = [x["median_delay_days"] for x in e if x["median_delay_days"] is not None]
                lf = [x["localized_fraction"] for x in e if x["localized_fraction"] is not None]
                rows.append({"detector": det, "mode": mode, "target_per_year": op["target_per_year"],
                             "kind": kind, "events": len(e),
                             "hit_fraction": np.mean([x["hit_fraction"] for x in e]),
                             "chance_hit": chance, "median_delay_days": np.median(dl) if dl else None,
                             "localized_fraction": np.mean(lf) if lf else None,
                             "background_rate": bg, "test_rate": op["test_rate"]})
    with open(os.path.join(args.detect, f"enso_results_{args.table}.json"), "w") as f:
        json.dump(out, f, indent=1)
    cols = ["detector", "mode", "target_per_year", "kind", "events", "hit_fraction", "chance_hit",
            "median_delay_days", "localized_fraction", "background_rate", "test_rate"]
    with open(os.path.join(args.detect, f"enso_table_{args.table}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"{len(rows)} rows -> enso_table_{args.table}.csv")


if __name__ == "__main__":
    main()
