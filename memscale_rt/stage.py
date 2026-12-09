"""Stage EAMv3 frames once into flat float32 files (the flash or memory tier).

  stream.f32  frames of the stream years, raw values, channel-major (T, D)
  pool.f32    the reference pool frames, raw values (P, D)
  meta.json   grid, calendar of every row, climatology path

With MPI, rank r writes rows r, r+size, ... into the shared files.
"""
import json
import os

import numpy as np


def stage(cfg, comm, years, outdir):
    from .sources import EAMv3Source
    src = EAMv3Source(cfg.index, cfg.clim, years[0], cfg.pool_years, pool=cfg.pool, seed=cfg.seed)
    gs = src.tl.indices_for_years(*years)
    gp = src.pool_g
    D = src.D
    paths = {k: os.path.join(outdir, f"{k}.f32") for k in ("stream", "pool")}
    if comm.rank == 0:
        os.makedirs(outdir, exist_ok=True)
        for k, n in (("stream", len(gs)), ("pool", len(gp))):
            with open(paths[k], "wb") as f:
                f.truncate(int(n) * D * 4)
        meta = {"nlat": src.nlat, "nlon": src.nlon, "nchan": src.nchan,
                "lat": src.lat.tolist(), "lon": src.lon.tolist(),
                "channels": [c[0] for c in src.channels],
                "stream_years": list(years), "pool_years": list(cfg.pool_years),
                "stream_frames": int(len(gs)), "pool_frames": int(len(gp)),
                "stream_doy": src.tl.doy[gs].tolist(), "stream_hour": src.tl.hour[gs].tolist(),
                "pool_doy": src.tl.doy[gp].tolist(), "pool_hour": src.tl.hour[gp].tolist(),
                "standardized": False, "clim": os.path.abspath(cfg.clim), "index": os.path.abspath(cfg.index),
                "clipped_nonneg": bool(__import__("common").CLIP_NONNEG)}
        with open(os.path.join(outdir, "meta.json"), "w") as f:
            json.dump(meta, f)
    comm.barrier()
    rdr = src._reader()
    nbytes = 0
    t0 = comm.wtime()
    for k, g in (("stream", gs), ("pool", gp)):
        mm = np.memmap(paths[k], dtype="f4", mode="r+", shape=(len(g), D))
        rows = np.arange(comm.rank, len(g), comm.size)
        for c0 in range(0, len(rows), 8):
            r = rows[c0:c0 + 8]
            mm[r] = rdr.read(g[r]).reshape(len(r), D)
            nbytes += len(r) * D * 4
        mm.flush()
        del mm
    src.close()
    tot = comm.allreduce_sum(np.array([nbytes, comm.wtime() - t0]))
    comm.barrier()
    if comm.rank == 0:
        print(f"[memscale_rt] staged {len(gs)} stream + {len(gp)} pool frames "
              f"({tot[0] / 1e9:.2f} GB) into {outdir}", flush=True)
