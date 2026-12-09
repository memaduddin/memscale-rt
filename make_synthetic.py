#!/usr/bin/env python3
"""Write synthetic NetCDF files that mimic the EAMv3 AI-training layout.

Purpose: dry-run every script before touching the 1.0 TB dataset, and check
that the analysis recovers properties planted on purpose (seasonal and diurnal
cycles, 6-hourly persistence, spatial correlation, a warming trend, an
ENSO-like signal, and a few fill values).  The numbers are NOT climate data.

Layout follows the E3SM documentation: per-layer variables (T_0, T_1, ...),
surface pressure, and ak_*/bk_* coefficients with p = ak*P0 + bk*PS.
"""
import argparse
import os

import numpy as np
import netCDF4

FIELDS = {  # name -> (mean per layer top..bottom, anomaly SD)
    "T": (np.linspace(215.0, 288.0, 8), 2.5),
    "U": (np.linspace(25.0, 3.0, 8), 6.0),
    "V": (np.zeros(8), 5.0),
    "specific_total_water": (np.geomspace(3e-6, 1e-2, 8), None),
}


def gaussian_lats(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return np.degrees(np.arcsin(x)), w


def smooth_ar1(rng, nt, shape, phi, coarse=6):
    """AR(1) in time, spatially smooth by upsampling a coarse grid."""
    cy, cx = shape[0] // coarse + 1, shape[1] // coarse + 1
    e = rng.standard_normal((nt, cy, cx)).astype("f4")
    x = np.empty_like(e)
    x[0] = e[0]
    s = np.sqrt(1 - phi * phi)
    for t in range(1, nt):
        x[t] = phi * x[t - 1] + s * e[t]
    up = np.repeat(np.repeat(x, coarse, axis=1), coarse, axis=2)[:, :shape[0], :shape[1]]
    return up


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--years", type=int, nargs=2, default=[1970, 1975])
    ap.add_argument("--nlat", type=int, default=36)
    ap.add_argument("--nlon", type=int, default=72)
    ap.add_argument("--layout", choices=["yearly", "pervar"], default="yearly")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    lat, gw = gaussian_lats(args.nlat)
    lon = np.arange(args.nlon) * 360.0 / args.nlon
    years = list(range(args.years[0], args.years[1] + 1))
    spy = 1460
    nt = spy * len(years)
    tdays = np.arange(nt) * 0.25                     # days since 1970-01-01, noleap
    doy = (np.floor(tdays) % 365) + 1
    hour = (np.arange(nt) % 4) * 6
    yr_index = np.repeat(np.arange(len(years)), spy)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    seas = np.cos(2 * np.pi * (doy - 200) / 365.0)[:, None, None] * np.sign(LAT)[None]
    diur = np.cos(2 * np.pi * (hour[:, None, None] / 24.0 + LON[None] / 360.0))

    # ENSO-like slow index and its footprint
    enso = np.zeros(nt, "f4")
    phi_e = 0.9995
    for t in range(1, nt):
        enso[t] = phi_e * enso[t - 1] + np.sqrt(1 - phi_e ** 2) * rng.standard_normal()
    lon360 = np.mod(LON, 360)
    box = (np.abs(LAT) <= 5) & (lon360 >= 190) & (lon360 <= 240)
    pac = np.exp(-(LAT / 12.0) ** 2) * ((lon360 > 150) & (lon360 < 270))

    ak = np.concatenate([[0.0], np.linspace(500, 6000, 4), np.linspace(4000, 0, 4)])
    bk = np.concatenate([[0.0], np.zeros(4), np.linspace(0.2, 1.0, 4)])

    def create(path, yi):
        sl = slice(yi * spy, (yi + 1) * spy)
        ds = netCDF4.Dataset(path, "w")
        ds.createDimension("time", None)
        ds.createDimension("lat", args.nlat)
        ds.createDimension("lon", args.nlon)
        t = ds.createVariable("time", "f8", ("time",))
        t.units = "days since 1970-01-01 00:00:00"
        t.calendar = "noleap"
        t[:] = tdays[sl]
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        ds.createVariable("gw", "f8", ("lat",))[:] = gw
        for i in range(9):
            ds.createVariable(f"ak_{i}", "f8")[:] = ak[i]
            ds.createVariable(f"bk_{i}", "f8")[:] = bk[i]
        ds.title = "SYNTHETIC test data mimicking the EAMv3 AI-training layout"
        return ds

    def put(name, fld):
        """Write one variable (all years) into the year files."""
        for yi, y in enumerate(years):
            if args.layout == "yearly":
                ds = netCDF4.Dataset(os.path.join(args.out, f"eamv3_synth_{y}.nc"), "a")
            else:
                d = os.path.join(args.out, name)
                os.makedirs(d, exist_ok=True)
                ds = create(os.path.join(d, f"{name}_{y}.nc"), yi)
            v = ds.createVariable(name, "f4", ("time", "lat", "lon"), fill_value=np.float32(1e20))
            v.set_auto_mask(False)
            v[:] = fld[yi * spy:(yi + 1) * spy]
            ds.close()

    if args.layout == "yearly":
        for yi, y in enumerate(years):
            create(os.path.join(args.out, f"eamv3_synth_{y}.nc"), yi).close()

    for f, (means, sd) in FIELDS.items():
        for k in range(8):
            base = means[k] * (1 - 0.15 * (np.abs(LAT) / 90.0)) if f == "T" else means[k]
            anom = smooth_ar1(rng, nt, LAT.shape, phi=0.92)
            if f == "specific_total_water":
                fld = base * np.cos(np.radians(LAT))[None] ** 2 * (1 + 0.3 * seas + 0.25 * anom)
                fld = np.clip(fld, 0, None)
            else:
                fld = base + 0.6 * sd * 3 * seas + 0.3 * sd * diur + sd * anom
                if f == "T":
                    fld = fld + 0.03 * yr_index[:, None, None]   # 0.3 K per decade
                if f == "U" and k == 7:
                    fld = fld - 2.0 * enso[:, None, None] * pac[None]
            fld = fld.astype("f4")
            if f == "specific_total_water" and k == 7:
                fld[100:110, 2, 3:6] = 1e20          # planted fill values
            put(f"{f}_{k}", fld)
            del fld, anom
    ps = 98000 - 1500 * (np.abs(LAT) / 90.0)[None] + 600 * seas + 800 * smooth_ar1(rng, nt, LAT.shape, 0.95)
    put("PS", ps.astype("f4"))
    del ps
    ts = 300 - 40 * (np.abs(LAT) / 90.0)[None] + 8 * seas + 1.0 * smooth_ar1(rng, nt, LAT.shape, 0.99)
    ts = ts + 0.03 * yr_index[:, None, None] + 1.0 * enso[:, None, None] * box[None]
    put("TS", ts.astype("f4"))
    print(f"wrote {len(years)} years, layout={args.layout}, grid {args.nlat}x{args.nlon} to {args.out}")


if __name__ == "__main__":
    main()
