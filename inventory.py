#!/usr/bin/env python3
"""Step 0: inventory of the EAMv3 AI-training dataset (headers only, minutes).

Answers the data questions the paper depends on:
output frequency, number of layers and their pressure ranges, exact variable
names, grid type and weights, separate grid files, calendar, years covered,
gaps, storage layout (compression, chunking), and a first read-latency probe.

Outputs (in --out):
  index.json       full file index with time axes (input to the other scripts)
  inventory.json   machine-readable summary
  inventory.txt    the same summary for people
"""
import argparse
import os
import re
import time
from collections import Counter, defaultdict

import numpy as np
import netCDF4

import common as C


def layer_pressures(ds, names):
    ak = {int(m.group(1)): float(np.asarray(ds.variables[n][...]).ravel()[0])
          for n in names for m in [re.match(r"^ak_(\d+)$", n)] if m}
    bk = {int(m.group(1)): float(np.asarray(ds.variables[n][...]).ravel()[0])
          for n in names for m in [re.match(r"^bk_(\d+)$", n)] if m}
    if not ak:  # try attributes
        for a in ds.ncattrs():
            m = re.match(r"^ak_(\d+)$", a)
            if m:
                ak[int(m.group(1))] = float(getattr(ds, a))
            m = re.match(r"^bk_(\d+)$", a)
            if m:
                bk[int(m.group(1))] = float(getattr(ds, a))
    if not ak or not bk:
        return None
    idx = sorted(set(ak) & set(bk))
    a = np.array([ak[i] for i in idx])
    b = np.array([bk[i] for i in idx])
    p0 = float(np.asarray(ds.variables["P0"][...])) if "P0" in names else 100000.0
    # The E3SM page writes p = ak*P0 + bk*PS.  If ak already looks like Pa
    # (values far above 1), treat it as p = ak + bk*PS and say so.
    convention = "ak*P0 + bk*PS" if np.nanmax(np.abs(a)) < 2.0 else "ak + bk*PS (ak in Pa)"
    out = {"interfaces": idx, "ak": a, "bk": b, "P0": p0, "convention": convention}
    for ps_hpa in (1000.0, 850.0):
        ps = ps_hpa * 100.0
        p = (a * p0 if convention.startswith("ak*") else a) + b * ps
        out[f"interface_hPa_at_PS{int(ps_hpa)}"] = p / 100.0
        out[f"layers_hPa_at_PS{int(ps_hpa)}"] = [[float(min(p[i], p[i + 1]) / 100.0),
                                                  float(max(p[i], p[i + 1]) / 100.0)]
                                                 for i in range(len(p) - 1)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="dataset directory on CFS")
    ap.add_argument("--pattern", default="**/*.nc")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 4, 7])
    ap.add_argument("--var-map", help="JSON file {label: variable} to override discovery")
    ap.add_argument("--max-files", type=int)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    C.log(f"scanning {args.root}")
    index = C.build_index(args.root, args.pattern, args.max_files)
    C.save_json(index, os.path.join(args.out, "index.json"))
    files = [f for f in index["files"] if "error" not in f]
    errors = [f for f in index["files"] if "error" in f]
    C.log(f"{len(files)} readable files, {len(errors)} unreadable, {time.time()-t0:.1f}s")
    if not files:
        raise SystemExit("no readable NetCDF files found")

    all_vars = sorted({v for f in files for v in f["vars"]})
    stems = defaultdict(list)
    scalars = []
    for v in all_vars:
        m = re.match(r"^(.+)_(\d+)$", v)
        if m:
            stems[m.group(1)].append(int(m.group(2)))
        else:
            scalars.append(v)
    timeless = [f["path"] for f in files if not f.get("time_name")]

    override = C.load_json(args.var_map) if args.var_map else None
    discovery_error = None
    try:
        channels = C.resolve_channels(all_vars, layers=args.layers, override=override)
    except KeyError as e:          # keep going: the report itself shows the real names
        discovery_error = str(e)
        channels = None
        C.log(f"CHANNEL DISCOVERY FAILED: {e}")
    ts_var = C.find_scalar(all_vars, "TS")
    if channels:
        tl = C.Timeline(index, [v for _, v in channels])
        hours, years, hod, cal = tl.hours, tl.year, tl.hour, tl.calendar
    else:                          # time axis from all files instead
        hrs = sorted({h for f in files for h in f.get("time_hours", [])})
        hours = np.array(hrs, "f8")
        cal = next((f.get("calendar") for f in files if f.get("calendar")), "noleap")
        dts = C.cftime.num2date(hours, C.COMMON_TIME_UNITS, calendar=cal) if len(hours) else []
        years = np.array([d.year for d in dts], "i4")
        hod = np.array([d.hour for d in dts], "i4")
    step = float(np.median(np.diff(hours))) if len(hours) > 1 else float("nan")
    diffs = np.diff(hours)
    diff_counts = Counter(np.round(diffs, 3).tolist())
    per_year = Counter(years.tolist())

    # grid and storage details from the first file holding a field variable
    probe_var = channels[0][1] if channels else next(
        (v for f in files for v in f["vars"] if re.match(r"^.+_\d+$", v) and not re.match(r"^(ak|bk)_", v)), None)
    first = next((f for f in files if (probe_var is None or probe_var in f["vars"]) and f.get("time_hours")),
                 next(f for f in files if probe_var is None or probe_var in f["vars"]))
    # raw header of that file, written before anything else can fail
    with netCDF4.Dataset(first["path"]) as ds, open(os.path.join(args.out, "inventory_header.txt"), "w") as hf:
        hf.write(f"file: {first['path']}\n")
        hf.write(f"first 10 files: {[f['path'] for f in files[:10]]}\n")
        hf.write(f"dimensions: { {d: len(ds.dimensions[d]) for d in ds.dimensions} }\n")
        hf.write("variables (name, dims, shape, dtype, units, long_name):\n")
        for n, v in ds.variables.items():
            hf.write(f"  {n} {v.dimensions} {v.shape} {v.dtype} {getattr(v, 'units', '')} | {getattr(v, 'long_name', '')}\n")
        hf.write("global attributes:\n")
        for a in ds.ncattrs():
            hf.write(f"  {a}: {str(getattr(ds, a))[:300]}\n")
    lat, lon, gw_grid, ginfo = C.find_grid(index, probe_var)
    gx, _ = np.polynomial.legendre.leggauss(len(lat))
    gauss = np.degrees(np.arcsin(gx))
    is_gauss = bool(np.allclose(np.sort(lat), np.sort(gauss), atol=1e-3))
    with netCDF4.Dataset(first["path"]) as ds:
        names = list(ds.variables)
        v0 = ds.variables[probe_var] if probe_var else None
        lab_vars = channels or ([(probe_var, probe_var)] if probe_var else [])
        storage = {"dtype": str(v0.dtype), "dims": list(v0.dimensions), "shape": list(v0.shape),
                   "filters": v0.filters(), "chunking": v0.chunking()} if v0 is not None else {}
        storage["units"] = {lab: getattr(ds.variables[v], "units", None) for lab, v in lab_vars if v in names}
        storage["long_names"] = {lab: getattr(ds.variables[v], "long_name", None) for lab, v in lab_vars if v in names}
        storage["all_variables_with_units_first_file"] = {
            n: [getattr(ds.variables[n], "units", None), getattr(ds.variables[n], "long_name", None)]
            for n in names[:400]}
        gattrs = {a: str(getattr(ds, a))[:300] for a in ds.ncattrs()}
        vert = layer_pressures(ds, names)
        has_gw = "gw" in names

    nlat, nlon = len(lat), len(lon)
    nchan = len(channels) if channels else 13
    bytes_per_frame = nchan * nlat * nlon * 4

    # first read probe (cold-ish): one frame, then a block of 40 frames
    probe = {}
    if channels:
        rdr = C.FrameReader(tl, channels)
        for label, gidx in [("one_frame", np.array([tl.n // 2])),
                            ("block_40", np.arange(tl.n // 3, min(tl.n, tl.n // 3 + 40)))]:
            t1 = time.perf_counter()
            arr = rdr.read(gidx)
            dt = time.perf_counter() - t1
            probe[label] = {"frames": len(gidx), "seconds": dt, "MB": arr.nbytes / 1e6,
                            "MB_per_s": arr.nbytes / 1e6 / dt,
                            "nan_fraction": float(np.isnan(arr).mean())}
        rdr.close()

    archive = None
    ac = os.path.join(args.root, "archive_contents")
    if os.path.exists(ac):
        with open(ac) as f:
            lines = f.read().splitlines()
        archive = {"lines": len(lines), "head": lines[:20]}

    summary = {
        "root": args.root,
        "n_files": len(files), "n_unreadable": len(errors),
        "unreadable": [e["path"] for e in errors][:20],
        "total_size_TB": sum(f["size_bytes"] for f in files) / 1e12,
        "files_without_time_axis (statistics or grid files)": timeless,
        "per_layer_variable_stems": {k: sorted(v) for k, v in sorted(stems.items())},
        "n_layers_by_stem": {k: len(v) for k, v in sorted(stems.items())},
        "other_variables": scalars,
        "channels": channels, "channel_discovery_error": discovery_error, "surface_temperature_variable": ts_var,
        "calendar": cal,
        "first_time": str(C.cftime.num2date(hours[0], C.COMMON_TIME_UNITS, cal)) if len(hours) else None,
        "last_time": str(C.cftime.num2date(hours[-1], C.COMMON_TIME_UNITS, cal)) if len(hours) else None,
        "n_time_steps": int(len(hours)),
        "output_interval_hours_median": step,
        "interval_histogram_hours": {str(k): v for k, v in sorted(diff_counts.items())},
        "gaps_longer_than_median": int((diffs > 1.5 * step).sum()),
        "frames_per_year": {str(k): v for k, v in sorted(per_year.items())},
        "hours_of_day_present": sorted(set(hod.tolist())),
        "grid": {"nlat": nlat, "nlon": nlon, "lat_first_last": [lat[0], lat[-1]],
                 "lon_first_last": [lon[0], lon[-1]], "gaussian_latitudes": is_gauss,
                 "has_gw_weights": has_gw, "how_found": ginfo},
        "vertical": vert,
        "storage_first_channel": storage,
        "global_attributes_first_file": gattrs,
        "frame": {"channels": nchan, "values": nchan * nlat * nlon,
                  "bytes_float32": bytes_per_frame,
                  "frames_per_year_median": float(np.median(list(per_year.values()))),
                  "GB_per_year": bytes_per_frame * float(np.median(list(per_year.values()))) / 1e9},
        "read_probe": probe,
        "archive_contents": archive,
        "scan_seconds": time.time() - t0,
    }
    C.save_json(summary, os.path.join(args.out, "inventory.json"))

    with open(os.path.join(args.out, "inventory.txt"), "w") as f:
        def w(s=""):
            f.write(s + "\n")
            print(s)
        w("EAMv3 dataset inventory")
        w(f"  files: {len(files)} readable, {len(errors)} unreadable; {summary['total_size_TB']:.3f} TB")
        if discovery_error:
            w(f"  CHANNEL DISCOVERY FAILED: {discovery_error}")
            w("  (send this file; the variable list below lets me write the --var-map file)")
        w(f"  time: {summary['first_time']} to {summary['last_time']}, {len(hours)} steps, calendar {cal}")
        w(f"  output interval (median): {step} h; intervals seen: {summary['interval_histogram_hours']}")
        w(f"  hours of day: {summary['hours_of_day_present']}; gaps: {summary['gaps_longer_than_median']}")
        w(f"  grid: {nlat} x {nlon}, Gaussian latitudes: {is_gauss}, gw present: {has_gw}")
        w(f"  grid source: {ginfo}")
        w(f"  latitude first/last: {lat[0]:.3f} / {lat[-1]:.3f}; longitude first/last: {lon[0]:.3f} / {lon[-1]:.3f}")
        w(f"  per-layer stems: {summary['n_layers_by_stem']}")
        w(f"  other variables: {scalars[:40]}")
        w(f"  channels used: {channels}")
        w(f"  surface temperature variable (for Nino 3.4): {ts_var}")
        if vert:
            w(f"  vertical convention: {vert['convention']}; P0 = {vert['P0']}")
            for i, rng in enumerate(vert["layers_hPa_at_PS1000"]):
                w(f"    layer {i}: {rng[0]:8.2f} to {rng[1]:8.2f} hPa (PS = 1000 hPa)")
        else:
            w("  vertical: no ak_*/bk_* found")
        w(f"  frame: {summary['frame']}")
        w(f"  storage: dtype {storage.get('dtype')}, filters {storage.get('filters')}, chunking {storage.get('chunking')}")
        w(f"  units: {storage['units']}")
        w(f"  read probe: {probe}")
        w(f"  files without a time axis (statistics or grid files): {timeless[:20]}")
        w(f"  archive_contents: {'present' if archive else 'not found'}")
        w(f"  frames per year: {summary['frames_per_year']}")
        w("  all variables (first file): units, long name")
        for n, (u, ln) in storage["all_variables_with_units_first_file"].items():
            w(f"    {n}: {u}; {ln}")
    if discovery_error:
        C.log("inventory written, but channel discovery failed (exit code 2 stops dependent jobs)")
        raise SystemExit(2)
    C.log("inventory done")


if __name__ == "__main__":
    main()
