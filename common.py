"""Shared utilities for the EAMv3 frame-characterization and benchmark scripts.

Everything here is plain NumPy plus netCDF4/cftime, so it runs with the NERSC
Python module and no extra build steps.

Key objects
-----------
* build_index(root)        -> headers and time axes of every NetCDF file
* resolve_channels(...)    -> the 13 channels of the frame, mapped to variable names
* Timeline                 -> one global, sorted time axis across all files
* FrameReader              -> reads blocks of frames [n, C, nlat, nlon] by global index
* HarmonicClimatology      -> streaming fit of the seasonal and diurnal cycle
* make_regions(...)        -> latitude-longitude tiles used as detector partitions
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import time
from collections import OrderedDict

import numpy as np

try:  # netCDF4 and cftime are needed for anything that touches the data files
    import netCDF4
    import cftime
except ImportError:  # pragma: no cover - the benchmarks can run without them
    netCDF4 = None
    cftime = None

COMMON_TIME_UNITS = "hours since 1900-01-01 00:00:00"

# Moisture (specific total water) cannot be negative.  The EAMv3 AI-training files contain small
# negative values introduced by their preprocessing (regridding and spectral filtering); every
# reader sets them to zero, for reference and incoming frames alike.  EAMV3_CLIP_NONNEG=0 keeps
# the raw values (moisture_check.py reads the files directly and always sees them).
NONNEG_LABEL_PREFIXES = ("Q_",)
CLIP_NONNEG = os.environ.get("EAMV3_CLIP_NONNEG", "1") != "0"


def is_nonneg_label(label: str) -> bool:
    return any(label.startswith(p) for p in NONNEG_LABEL_PREFIXES)

# Patterns for per-layer variables.  The E3SM documentation states that each
# three-dimensional variable is split into per-layer variables such as T_0,
# T_1, ...; the exact names of the moisture and wind variables are not stated,
# so several common spellings are accepted.  Override with --var-map if needed.
LAYER_PATTERNS = OrderedDict([
    ("T", r"^(T|air_temperature|ta)_(\d+)$"),
    ("U", r"^(U|eastward_wind|ua|u)_(\d+)$"),
    ("V", r"^(V|northward_wind|va|v)_(\d+)$"),
    ("Q", r"^(specific_total_water|Q|QV|TOTAL_WATER|total_water|q|hus)_(\d+)$"),
])
SCALAR_PATTERNS = OrderedDict([
    ("PS", r"^(PS|PRESsfc|surface_pressure|ps)$"),
    ("TS", r"^(TS|surface_temperature|SST|sst|ts|tos)$"),
])
LAT_NAMES = ("lat", "latitude", "grid_yt", "y", "nav_lat", "lats", "xlat", "lat_0", "gaussian_lat")
LON_NAMES = ("lon", "longitude", "grid_xt", "x", "nav_lon", "lons", "xlong", "lon_0", "gaussian_lon")
TIME_NAMES = ("time", "Time", "t")

# Physically plausible ranges used only for the data-quality count.
PLAUSIBLE = {"T": (150.0, 350.0), "U": (-200.0, 200.0), "V": (-200.0, 200.0),
             "Q": (-1e-6, 0.06), "PS": (40000.0, 110000.0), "TS": (180.0, 350.0)}


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class _NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)


def save_json(obj, path: str) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, cls=_NpEncoder)


def load_json(path: str):
    with open(path) as f:
        return json.load(f)


def great_circle_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (inputs in degrees, broadcastable)."""
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    c = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl)
    return r * np.arccos(np.clip(c, -1.0, 1.0))


# --------------------------------------------------------------------------
# File index
# --------------------------------------------------------------------------
def _find_name(names, candidates):
    """Case-insensitive match of the first candidate present in names."""
    low = {str(n).lower(): n for n in names}
    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]
    return None


def find_grid(index: dict, field_var: str):
    """Latitude, longitude and Gaussian weights for the field's grid.

    Tries, in order: (1) coordinate variables in the data file; (2) variables
    named after the field's last two dimensions; (3) a grid file (a file with
    no time axis, or with 'grid' in its name); (4) a constructed Gaussian grid
    (Legendre roots), oriented with LANDFRAC if present: Antarctica (land) must
    sit at the southern edge, and Africa at 10E-40E on the equator must be land.
    Returns (lat, lon, gw or None, info dict describing what was done).
    """
    files = [f for f in index["files"] if "vars" in f]
    # data files only: a time axis and the field stored as a 2-D (or more) array.
    # Statistics files (one number per variable, no dimensions) are skipped.
    cands = [f for f in files if field_var in f["vars"] and f.get("time_hours")] + \
            [f for f in files if field_var in f["vars"] and not f.get("time_hours")]
    first = None
    for f in cands:
        with netCDF4.Dataset(f["path"]) as ds:
            if ds.variables[field_var].ndim >= 2:
                first = f
                break
    if first is None:
        raise SystemExit(f"no file stores {field_var} as a 2-D field; send me logs/inventory_header.txt")
    info = {"field_file": first["path"]}
    with netCDF4.Dataset(first["path"]) as ds:
        names = list(ds.variables)
        fv = ds.variables[field_var]
        ydim, xdim = fv.dimensions[-2:]
        ny, nx = fv.shape[-2:]
        info.update(field_dims=list(fv.dimensions), field_shape=list(fv.shape))
        gw = np.asarray(ds.variables["gw"][:], "f8") if "gw" in names else None
        latn = _find_name(names, LAT_NAMES) or (ydim if ydim in names else None)
        lonn = _find_name(names, LON_NAMES) or (xdim if xdim in names else None)
        if latn and lonn and ds.variables[latn].size >= ny and ds.variables[lonn].size >= nx:
            lat = np.asarray(ds.variables[latn][:], "f8").reshape(-1)
            lon = np.asarray(ds.variables[lonn][:], "f8").reshape(-1)
            if lat.size == ny * nx:          # 2-D coordinates
                lat, lon = lat.reshape(ny, nx)[:, 0], lon.reshape(ny, nx)[0, :]
            if lat.size == ny and lon.size == nx:
                info["source"] = f"coordinate variables {latn}, {lonn} in the data file"
                return lat, lon, gw, info
        landfrac = None
        lf = _find_name(names, ("LANDFRAC", "land_fraction", "landfrac"))
        if lf:
            v = ds.variables[lf]
            arr = v[0] if v.ndim == 3 else v[:]
            landfrac = np.asarray(arr, "f8")
    for f in files:                          # (3) separate grid file
        if f.get("time_name") and "grid" not in os.path.basename(f["path"]).lower():
            continue
        try:
            with netCDF4.Dataset(f["path"]) as g:
                gn = list(g.variables)
                la, lo = _find_name(gn, LAT_NAMES), _find_name(gn, LON_NAMES)
                if la and lo:
                    lat = np.asarray(g.variables[la][:], "f8").reshape(-1)
                    lon = np.asarray(g.variables[lo][:], "f8").reshape(-1)
                    if lat.size == ny * nx:
                        lat, lon = lat.reshape(ny, nx)[:, 0], lon.reshape(ny, nx)[0, :]
                    if lat.size == ny and lon.size == nx:
                        gwf = np.asarray(g.variables["gw"][:], "f8") if "gw" in gn else gw
                        info["source"] = f"grid file {f['path']} ({la}, {lo})"
                        return lat, lon, gwf, info
        except OSError:
            continue
    # (4) construct a Gaussian grid
    x, w = np.polynomial.legendre.leggauss(ny)
    lat = np.degrees(np.arcsin(x))           # south to north
    lon = np.arange(nx) * 360.0 / nx
    info["source"] = "CONSTRUCTED Gaussian grid (no coordinate variables found)"
    if landfrac is not None and landfrac.shape == (ny, nx):
        k = max(1, ny // 30)
        south_first = landfrac[:k].mean() >= landfrac[-k:].mean()
        if not south_first:
            lat = lat[::-1]
        rows = np.nonzero(np.abs(lat) <= 5)[0]
        afr = np.arange(10, 40)
        land0 = landfrac[np.ix_(rows, (afr * nx // 360) % nx)].mean()          # grid starts at 0E
        land180 = landfrac[np.ix_(rows, ((afr + 180) * nx // 360) % nx)].mean()  # grid starts at 180W
        if land180 > land0 + 0.2:
            lon = lon - 180.0
        info.update(orientation_check="LANDFRAC", first_rows_land=float(landfrac[:k].mean()),
                    last_rows_land=float(landfrac[-k:].mean()), latitude_order="south to north" if south_first else "north to south",
                    africa_land_if_start_0E=float(land0), africa_land_if_start_180W=float(land180),
                    longitude_start=float(lon[0]),
                    confident=bool(abs(landfrac[:k].mean() - landfrac[-k:].mean()) > 0.3 and abs(land0 - land180) > 0.2))
    else:
        info.update(orientation_check="none (no LANDFRAC); assumed south to north, starting at 0E", confident=False)
    return lat, lon, w, info


def build_index(root: str, pattern: str = "**/*.nc", max_files: int | None = None):
    """Scan NetCDF headers and time axes.  Reads no field data."""
    if netCDF4 is None:
        raise RuntimeError("netCDF4 is required (module load python; pip install netCDF4)")
    paths = sorted(glob.glob(os.path.join(root, pattern), recursive=True))
    if max_files:
        paths = paths[:max_files]
    files = []
    for p in paths:
        try:
            ds = netCDF4.Dataset(p)
        except Exception as e:  # unreadable file: record and continue
            files.append({"path": p, "error": str(e)})
            continue
        try:
            names = list(ds.variables.keys())
            tname = _find_name(names, TIME_NAMES)
            entry = {"path": p, "size_bytes": os.path.getsize(p),
                     "vars": names, "dims": {d: len(ds.dimensions[d]) for d in ds.dimensions},
                     "time_name": tname}
            if tname is not None and ds.variables[tname].size > 0:
                tv = ds.variables[tname]
                units = getattr(tv, "units", None)
                cal = getattr(tv, "calendar", "standard")
                raw = np.asarray(tv[:], dtype="f8")
                dates = cftime.num2date(raw, units, calendar=cal)
                common = cftime.date2num(dates, COMMON_TIME_UNITS, calendar=cal)
                entry.update({"time_units": units, "calendar": cal,
                              "time_hours": np.asarray(common, dtype="f8").round(6).tolist(),
                              "first": str(dates[0]), "last": str(dates[-1])})
            files.append(entry)
        finally:
            ds.close()
    return {"root": root, "pattern": pattern, "nfiles": len(files), "files": files}


def resolve_channels(var_names, layers=(1, 4, 7), fields=("T", "U", "V", "Q"),
                     include_ps=True, override: dict | None = None):
    """Return [(label, var_name)] for the frame channels, field-major order.

    Default: T, U, V and moisture on layers 1, 4 and 7, plus surface pressure,
    which is the 13-channel frame described in the paper (Section IV-A).
    """
    if override:
        return [(k, v) for k, v in override.items()]
    names = set(var_names)
    found = {}
    for n in names:
        for f, pat in LAYER_PATTERNS.items():
            m = re.match(pat, n)
            if m:
                found.setdefault(f, {})[int(m.group(2))] = n
    out = []
    for f in fields:
        for lay in layers:
            v = found.get(f, {}).get(lay)
            if v is None:
                raise KeyError(f"No variable found for field {f} layer {lay}. "
                               f"Candidates for {f}: {sorted(found.get(f, {}).values())}. "
                               "Use --var-map to give the names explicitly.")
            out.append((f"{f}_{lay}", v))
    if include_ps:
        ps = find_scalar(var_names, "PS")
        if ps is None:
            raise KeyError("No surface-pressure variable found; use --var-map.")
        out.append(("PS", ps))
    return out


def find_scalar(var_names, key):
    for n in var_names:
        if re.match(SCALAR_PATTERNS[key], n):
            return n
    return None


def field_of(label: str) -> str:
    return label.split("_")[0]


# --------------------------------------------------------------------------
# Global timeline across files
# --------------------------------------------------------------------------
class Timeline:
    """Sorted global time axis and, for each variable, where each time lives."""

    def __init__(self, index: dict, var_names):
        self.var_names = list(var_names)
        loc = {v: {} for v in self.var_names}
        cal = None
        for fi, f in enumerate(index["files"]):
            if "time_hours" not in f:
                continue
            cal = cal or f.get("calendar", "standard")
            for v in self.var_names:
                if v in f["vars"]:
                    for li, th in enumerate(f["time_hours"]):
                        loc[v].setdefault(th, (fi, li))
        self.calendar = cal or "noleap"
        common = set(loc[self.var_names[0]].keys())
        for v in self.var_names[1:]:
            common &= set(loc[v].keys())
        if not common:
            raise RuntimeError("No time step is shared by all requested variables.")
        self.hours = np.array(sorted(common), dtype="f8")
        self.loc = loc
        self.paths = [f["path"] for f in index["files"]]
        dates = cftime.num2date(self.hours, COMMON_TIME_UNITS, calendar=self.calendar)
        self.year = np.array([d.year for d in dates], dtype="i4")
        self.month = np.array([d.month for d in dates], dtype="i4")
        self.doy = np.array([d.dayofyr for d in dates], dtype="i4")
        self.hour = np.array([d.hour for d in dates], dtype="i4")
        self.n = len(self.hours)

    def attach(self, index: dict, var: str) -> bool:
        """Locate an extra variable (for example TS) on the existing time axis.
        Returns False if it is missing for any time step."""
        loc = {}
        for fi, f in enumerate(index["files"]):
            if "time_hours" in f and var in f["vars"]:
                for li, th in enumerate(f["time_hours"]):
                    loc.setdefault(th, (fi, li))
        if not all(h in loc for h in self.hours):
            return False
        self.loc[var] = loc
        return True

    def step_hours(self) -> float:
        return float(np.median(np.diff(self.hours))) if self.n > 1 else float("nan")

    def indices_for_years(self, y0: int, y1: int) -> np.ndarray:
        return np.nonzero((self.year >= y0) & (self.year <= y1))[0]

    def file_runs(self, var: str, gidx: np.ndarray):
        """Group global indices into (file_idx, [local indices], [positions])."""
        runs = OrderedDict()
        for pos, g in enumerate(gidx):
            fi, li = self.loc[var][self.hours[g]]
            runs.setdefault(fi, ([], []))
            runs[fi][0].append(li)
            runs[fi][1].append(pos)
        return runs


class FrameReader:
    """Read blocks of frames as float32 arrays [n, C, nlat, nlon], NaN for fill."""

    def __init__(self, timeline: Timeline, channels, cache_size: int = 8):
        self.tl = timeline
        self.channels = channels  # [(label, var)]
        self._cache = OrderedDict()
        self.cache_size = cache_size
        self.bytes_read = 0
        self.read_seconds = 0.0

    def _ds(self, fi):
        if fi in self._cache:
            self._cache.move_to_end(fi)
            return self._cache[fi]
        ds = netCDF4.Dataset(self.tl.paths[fi])
        ds.set_auto_mask(False)
        self._cache[fi] = ds
        if len(self._cache) > self.cache_size:
            _, old = self._cache.popitem(last=False)
            old.close()
        return ds

    def close(self):
        for ds in self._cache.values():
            ds.close()
        self._cache.clear()

    def grid(self, index):
        lat, lon, gw, _ = find_grid(index, self.channels[0][1])
        return lat, lon, gw

    def read(self, gidx: np.ndarray, box=None) -> np.ndarray:
        """Frames at global indices gidx.  box=(lat_slice, lon_slice) reads a sub-area."""
        gidx = np.asarray(gidx)
        t0 = time.perf_counter()
        out = None
        for c, (label, var) in enumerate(self.channels):
            clip = CLIP_NONNEG and is_nonneg_label(label)
            for fi, (lis, poss) in self.tl.file_runs(var, gidx).items():
                v = self._ds(fi).variables[var]
                lis = np.asarray(lis)
                if np.all(np.diff(lis) == 1):
                    sl = slice(int(lis[0]), int(lis[-1]) + 1)
                    arr = v[sl] if box is None else v[sl, box[0], box[1]]
                else:
                    arr = np.stack([v[int(i)] if box is None else v[int(i), box[0], box[1]]
                                    for i in lis])
                arr = np.asarray(arr, dtype="f4")
                fill = getattr(v, "_FillValue", None)
                if fill is None:
                    fill = getattr(v, "missing_value", None)
                if fill is not None:
                    arr[arr == np.float32(fill)] = np.nan
                arr[np.abs(arr) > 1e19] = np.nan
                if clip:
                    np.maximum(arr, 0.0, out=arr)          # NaN (fill) stays NaN
                if out is None:
                    out = np.empty((len(gidx), len(self.channels)) + arr.shape[1:], dtype="f4")
                out[np.asarray(poss), c] = arr
        self.bytes_read += out.nbytes
        self.read_seconds += time.perf_counter() - t0
        return out


def read_scalar_series(timeline: Timeline, var: str, gidx, box) -> np.ndarray:
    """Area block of one variable (for example TS over the Nino 3.4 box).
    The variable must share the timeline's time steps."""
    rdr = FrameReader(timeline, [("X", var)])
    try:
        return rdr.read(np.asarray(gidx), box=box)[:, 0]
    finally:
        rdr.close()


# --------------------------------------------------------------------------
# Geometry: area weights and regions
# --------------------------------------------------------------------------
def area_weights(lat, nlon, gw=None):
    """2-D cell weights summing to 1 (Gaussian weights if the file has gw)."""
    w = np.asarray(gw, dtype="f8") if gw is not None else np.cos(np.radians(lat))
    w = np.clip(w, 0, None)
    w2 = np.repeat(w[:, None], nlon, axis=1)
    return w2 / w2.sum()


def make_regions(lat, lon, region_deg: float = 30.0):
    """Latitude-longitude tiles.  Returns list of dicts with flat cell indices."""
    nlat, nlon = len(lat), len(lon)
    lon360 = np.mod(lon, 360.0)
    lat_edges = np.arange(-90.0, 90.0 + 1e-9, region_deg)
    lon_edges = np.arange(0.0, 360.0 + 1e-9, region_deg)
    li = np.clip(np.searchsorted(lat_edges, lat, side="right") - 1, 0, len(lat_edges) - 2)
    lj = np.clip(np.searchsorted(lon_edges, lon360, side="right") - 1, 0, len(lon_edges) - 2)
    regions = []
    for a in range(len(lat_edges) - 1):
        rows = np.nonzero(li == a)[0]
        if rows.size == 0:
            continue
        for b in range(len(lon_edges) - 1):
            cols = np.nonzero(lj == b)[0]
            if cols.size == 0:
                continue
            flat = (rows[:, None] * nlon + cols[None, :]).ravel()
            regions.append({"id": len(regions),
                            "lat": [float(lat_edges[a]), float(lat_edges[a + 1])],
                            "lon": [float(lon_edges[b]), float(lon_edges[b + 1])],
                            "cells": flat})
    return regions


def nino34_box(lat, lon):
    """Index slices for 5S-5N, 170W-120W (190E-240E)."""
    lon360 = np.mod(lon, 360.0)
    rows = np.nonzero((lat >= -5.0) & (lat <= 5.0))[0]
    cols = np.nonzero((lon360 >= 190.0) & (lon360 <= 240.0))[0]
    if rows.size == 0 or cols.size == 0:
        return None
    return slice(int(rows.min()), int(rows.max()) + 1), slice(int(cols.min()), int(cols.max()) + 1)


# --------------------------------------------------------------------------
# Seasonal and diurnal climatology by harmonic regression (single pass)
# --------------------------------------------------------------------------
def harmonic_design(doy, hour, nharm: int, ndays: float = 365.0):
    ang = 2.0 * np.pi * ((np.asarray(doy, "f8") - 1.0) + np.asarray(hour, "f8") / 24.0) / ndays
    cols = [np.ones_like(ang)]
    for k in range(1, nharm + 1):
        cols += [np.cos(k * ang), np.sin(k * ang)]
    return np.stack(cols, axis=1)


class HarmonicClimatology:
    """Seasonal and diurnal climatology in two steps (one fit per output hour):

    step "mean":  E[x | t] = X(t) a_s           (harmonic regression)
    step "var":   E[r^2 | t] = X(t) b_s,  r = x - X(t) a_s   (residuals of step 1)

    Fitting the variance to residuals, rather than as E[x^2] - E[x]^2, avoids
    the cancellation that makes the variance tiny or negative where the
    seasonal cycle is large and day-to-day variability small.  The fitted
    variance is floored per value at floor_frac times that value's mean
    squared residual, so no value can be inflated by more than
    1/sqrt(floor_frac) (about 3.2 for the default 0.1).
    """

    def __init__(self, hours, nharm: int, D: int, offset: np.ndarray, step: str = "mean", a=None):
        self.hours = [int(h) for h in hours]
        self.nharm = nharm
        p = 1 + 2 * nharm
        self.D = D
        self.offset = offset.astype("f4")
        self.step = step
        self.a = a                         # mean coefficients (needed for step "var")
        self.XtX = np.zeros((len(self.hours), p, p))
        self.XtY = np.zeros((len(self.hours), p, D))
        self.r2sum = np.zeros(D)
        self.nan_count = np.zeros(D, dtype="i8")
        self.n = 0

    def add(self, frames: np.ndarray, doy, hour):
        """frames: [n, D] float32 raw values."""
        Y = frames.astype("f8") - self.offset
        bad = ~np.isfinite(Y)
        X = harmonic_design(doy, hour, self.nharm)
        hour = np.asarray(hour)
        for s, h in enumerate(self.hours):
            m = hour == h
            if not m.any():
                continue
            Xs, Ys = X[m], Y[m]
            if self.step == "var":
                Ys = Ys - Xs @ self.a[s].astype("f8")      # residuals
                Ys = Ys * Ys
            Ys[bad[m]] = 0.0
            self.XtX[s] += Xs.T @ Xs
            self.XtY[s] += Xs.T @ Ys
            if self.step == "var":
                self.r2sum += Ys.sum(axis=0)
        if bad.any():
            self.nan_count += bad.sum(axis=0)
        self.n += len(frames)

    def merge(self, other: "HarmonicClimatology"):
        self.XtX += other.XtX
        self.XtY += other.XtY
        self.r2sum += other.r2sum
        self.nan_count += other.nan_count
        self.n += other.n

    def coefficients(self):
        S, p, D = self.XtY.shape
        c = np.empty((S, p, D), dtype="f4")
        for s in range(S):
            c[s] = np.linalg.solve(self.XtX[s] + 1e-9 * np.eye(p), self.XtY[s])
        return c


class FittedClimatology:
    def __init__(self, hours, nharm, offset, a, b, channel_slices, mean_r2, floor_frac=0.1):
        self.hours = list(hours)
        self.nharm = nharm
        self.offset = offset
        self.a = a                    # mean coefficients [S, p, D]
        self.b = b                    # residual-variance coefficients [S, p, D]
        self.channel_slices = channel_slices
        self.mean_r2 = np.asarray(mean_r2, "f4")
        self.floor_frac = floor_frac
        # absolute floor, per channel, for values that never vary (avoids dividing by zero
        # without touching channels whose natural scale is tiny, such as upper-level moisture)
        self.var_floor = (floor_frac * self.mean_r2).astype("f4")
        for sl in channel_slices:
            m = self.mean_r2[sl]
            pos = m[m > 0]
            tiny = float(np.median(pos)) * 1e-6 if pos.size else 1e-30
            np.maximum(self.var_floor[sl], tiny, out=self.var_floor[sl])

    def mean_sd(self, doy, hour):
        """Return mu [n, D] and 1/sd [n, D] (float32) for the given times."""
        doy = np.atleast_1d(doy)
        hour = np.atleast_1d(hour)
        X = harmonic_design(doy, hour, self.nharm).astype("f4")
        n, D = len(doy), self.a.shape[2]
        mu = np.empty((n, D), dtype="f4")
        inv = np.empty((n, D), dtype="f4")
        for s, h in enumerate(self.hours):
            m = hour == h
            if not m.any():
                continue
            mu[m] = X[m] @ self.a[s] + self.offset
            var = X[m] @ self.b[s]
            np.maximum(var, self.var_floor, out=var)
            inv[m] = 1.0 / np.sqrt(var)
        return mu, inv

    def save(self, path):
        np.savez(path, hours=np.array(self.hours), nharm=self.nharm, offset=self.offset,
                 a=self.a, b=self.b, mean_r2=self.mean_r2, floor_frac=self.floor_frac,
                 slices=np.array([[s.start, s.stop] for s in self.channel_slices]))

    @staticmethod
    def load(path):
        z = np.load(path)
        sl = [slice(int(a), int(b)) for a, b in z["slices"]]
        return FittedClimatology(list(z["hours"]), int(z["nharm"]), z["offset"], z["a"], z["b"],
                                 sl, z["mean_r2"], float(z["floor_frac"]))


def channel_slices(nchan: int, ncell: int):
    return [slice(c * ncell, (c + 1) * ncell) for c in range(nchan)]


# --------------------------------------------------------------------------
# Kernel helpers
# --------------------------------------------------------------------------
def sqdist_pairs(A: np.ndarray, B: np.ndarray, block: int = 128) -> np.ndarray:
    """Row-wise squared distances between matched rows of A and B (float64),
    computed in blocks so that very wide frames do not need large copies."""
    out = np.empty(len(A))
    for i in range(0, len(A), block):
        d = A[i:i + block].astype("f8") - B[i:i + block].astype("f8")
        out[i:i + block] = np.einsum("ij,ij->i", d, d)
    return out


def mmd2_unbiased(X: np.ndarray, Y: np.ndarray, sigma2: float) -> float:
    """Unbiased squared MMD with k(x,y)=exp(-||x-y||^2 / (2 sigma2))."""
    X = X.astype("f8")
    Y = Y.astype("f8")

    def gram(P, Q):
        d = (P * P).sum(1)[:, None] + (Q * Q).sum(1)[None, :] - 2.0 * P @ Q.T
        return np.exp(-np.clip(d, 0, None) / (2.0 * sigma2))

    m, n = len(X), len(Y)
    Kxx, Kyy, Kxy = gram(X, X), gram(Y, Y), gram(X, Y)
    return float((Kxx.sum() - np.trace(Kxx)) / (m * (m - 1))
                 + (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1))
                 - 2.0 * Kxy.mean())


def pca_topk(A: np.ndarray, kmax: int):
    """PCA of the rows of A (already centred).  Returns (all eigenvalues sorted
    descending, components [k, D]).  Uses the smaller Gram matrix."""
    A = A.astype("f8", copy=False)
    n, D = A.shape
    if n <= D:
        G = A @ A.T
        w, U = np.linalg.eigh(G)
        order = np.argsort(w)[::-1]
        w, U = np.clip(w[order], 0, None), U[:, order]
        k = min(kmax, int((w > w[0] * 1e-12).sum()))
        comps = (U[:, :k].T @ A) / np.sqrt(w[:k])[:, None]
    else:
        C = A.T @ A
        w, V = np.linalg.eigh(C)
        order = np.argsort(w)[::-1]
        w, V = np.clip(w[order], 0, None), V[:, order]
        k = min(kmax, D)
        comps = V[:, :k].T
    return w, comps.astype("f4")
