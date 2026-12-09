"""Frame sources.

Every source delivers flat float32 frames of D = C * nlat * nlon values in
channel-major order, for an ensemble member e and an output instant j, and the
calendar position (day of year, hour) of that frame.  All ranks can compute the
calendar without communication.

  SyntheticSource  anomaly-like fields with spatial and temporal correlation and
                   optional injected regional shifts; test mode, no data needed
  EAMv3Source      EAMv3 AI-training NetCDF files read directly (the archive tier)
  StagedSource     frames staged once into a flat float32 file by `memscale_rt stage`,
                   read from scratch (flash tier) or preloaded into reader memory
                   (memory tier)

Ensemble members are emulated by offsetting each member's start in the record
(member e starts e * member_offset_days later), so members carry different weather.
"""
import json
import os

import numpy as np

FRAMES_PER_DAY = 4


class Source:
    standardized = False      # True if frames are already standardized anomalies
    clim = None               # FittedClimatology for raw sources

    def get(self, member, instant):
        raise NotImplementedError

    def calendar(self, member, instant):
        raise NotImplementedError

    def pool_size(self):
        raise NotImplementedError

    def get_pool(self, i):
        raise NotImplementedError

    def pool_calendar(self, i):
        raise NotImplementedError

    def close(self):
        pass


# --------------------------------------------------------------------------
def _interp_matrix(n, step, periodic):
    """(n, nc) weights of linear interpolation from coarse nodes spaced `step` cells apart.
    The node positions are offset by step/3 so that coarse nodes do not line up with tiles."""
    off = step / 3.0
    nc = int(np.ceil(n / step)) + (0 if periodic else 2)
    W = np.zeros((n, nc), "f4")
    for i in range(n):
        x = (i + off) / step
        a = int(np.floor(x))
        f = x - a
        if periodic:
            W[i, a % nc] += 1 - f
            W[i, (a + 1) % nc] += f
        else:
            W[i, a] += 1 - f
            W[i, a + 1] += f
    return W


class SyntheticSource(Source):
    """Standardized anomalies: smooth AR(1) fields plus small independent noise.

    inject: list of dicts {"member": int or None (all), "start": instant,
            "lat": [lo, hi], "lon": [lo, hi], "shift": SD} adding `shift` to every
            value in the box from `start` on.
    """
    standardized = True

    def __init__(self, nlat=36, nlon=72, nchan=13, phi=0.9, coarse=4, noise=0.3,
                 seed=0, member_offset_days=37, pool=256, inject=None, start_year=2000):
        from .layout import synthetic_grid
        self.nlat, self.nlon, self.nchan = nlat, nlon, nchan
        self.lat, self.lon = synthetic_grid(nlat, nlon)
        self.D = nchan * nlat * nlon
        self.phi, self.coarse, self.noise, self.seed = phi, coarse, noise, seed
        self.offset = member_offset_days * FRAMES_PER_DAY
        self.start = (start_year - 2000) * 1460          # calibration and test years differ
        self.P = pool
        self.inject = inject or []
        from collections import OrderedDict
        self._cache = OrderedDict()
        self._L = int(np.ceil(np.log(1e-4) / np.log(phi))) if 0 < phi < 1 else 1
        w = phi ** np.arange(self._L)
        self._w = (w / np.sqrt((w ** 2).sum())).astype("f4")
        lat2 = np.repeat(self.lat[:, None], nlon, 1)
        lon2 = np.repeat(self.lon[None, :], nlat, 0)
        self._masks = []
        for spec in self.inject:
            lo, hi = spec["lon"][0] % 360.0, spec["lon"][1] % 360.0
            inlon = (lon2 >= lo) & (lon2 < hi) if lo < hi else (lon2 >= lo) | (lon2 < hi)
            m = (lat2 >= spec["lat"][0]) & (lat2 < spec["lat"][1]) & inlon
            self._masks.append(np.tile(m.ravel(), nchan))
        self._scale = np.sqrt(1.0 - noise ** 2)
        self._wlat = _interp_matrix(nlat, coarse, periodic=False)
        self._wlon = _interp_matrix(nlon, coarse, periodic=True)
        var = (self._wlat ** 2).sum(1)[:, None] * (self._wlon ** 2).sum(1)[None, :]
        self._norm = (1.0 / np.sqrt(var)).astype("f4")[None]
        self._cache_max = max(4 * self._L, int(5e8 // (4 * np.prod(self._coarse_shape()))))

    def _coarse_shape(self):
        return (self.nchan, self._wlat.shape[1], self._wlon.shape[1])

    def _innov(self, key):
        return np.random.default_rng([self.seed, *key]).standard_normal(self._coarse_shape()).astype("f4")

    def _field(self, coarse_field, key):
        """Bilinear interpolation of the coarse field (periodic in longitude), rescaled to unit
        variance per cell, plus independent noise."""
        up = np.einsum("ia,cab,jb->cij", self._wlat, coarse_field, self._wlon, optimize=True) * self._norm
        e = np.random.default_rng([self.seed, 7, *key]).standard_normal(up.shape).astype("f4")
        return (self._scale * up + self.noise * e).astype("f4").reshape(-1)

    def _innov_t(self, t):
        v = self._cache.get(t)
        if v is None:
            v = self._innov((1, t + 100000))
            self._cache[t] = v
            if len(self._cache) > self._cache_max:
                self._cache.popitem(last=False)
        return v

    def get(self, member, instant):
        """A pure function of (member, instant): the coarse field is a truncated moving sum
        c_t = sum_l w_l innov(t - l) with w_l proportional to phi^l (an AR(1) process to
        within phi^L), so a resumed run sees exactly the frames of an uninterrupted one."""
        t = self.start + instant + member * self.offset
        c = np.tensordot(self._w, np.stack([self._innov_t(t - l) for l in range(self._L)]), axes=1)
        x = self._field(c, (1, t))
        for spec, mask in zip(self.inject, self._masks):
            if (spec.get("member") is None or spec["member"] == member) and instant >= spec["start"]:
                x = x + np.float32(spec["shift"]) * mask
        return x

    def calendar(self, member, instant):
        t = self.start + instant + member * self.offset
        return 1 + (t // FRAMES_PER_DAY) % 365, 6 * (t % FRAMES_PER_DAY)

    def pool_size(self):
        return self.P

    def get_pool(self, i):
        return self._field(self._innov((2, i)), (2, i))

    def pool_calendar(self, i):
        return 1 + (i * 3) % 365, 6 * (i % FRAMES_PER_DAY)


# --------------------------------------------------------------------------
def _load_eamv3(index_path, layers=(1, 4, 7), var_map=None):
    import common as C
    index = C.load_json(index_path)
    all_vars = sorted({v for f in index["files"] if "vars" in f for v in f["vars"]})
    override = C.load_json(var_map) if var_map else None
    channels = C.resolve_channels(all_vars, layers=list(layers), override=override)
    tl = C.Timeline(index, [v for _, v in channels])
    lat, lon, gw, _ = C.find_grid(index, channels[0][1])
    return C, index, channels, tl, lat, lon


class EAMv3Source(Source):
    """Reads frames from the EAMv3 NetCDF files (archive tier)."""

    def __init__(self, index_path, clim_path, stream_start_year, pool_years, pool=1460,
                 member_offset_days=365, seed=0, layers=(1, 4, 7), var_map=None):
        C, self.index, self.channels, self.tl, self.lat, self.lon = _load_eamv3(index_path, layers, var_map)
        self.C = C
        self.nlat, self.nlon, self.nchan = len(self.lat), len(self.lon), len(self.channels)
        self.D = self.nchan * self.nlat * self.nlon
        self.clim = C.FittedClimatology.load(clim_path)
        self.start = int(self.tl.indices_for_years(stream_start_year, stream_start_year)[0])
        self.offset = member_offset_days * FRAMES_PER_DAY
        cand = self.tl.indices_for_years(*pool_years)
        rng = np.random.default_rng(seed)
        self.pool_g = np.sort(rng.choice(cand, size=min(pool, len(cand)), replace=False))
        self._rdr = None

    def _reader(self):
        if self._rdr is None:
            self._rdr = self.C.FrameReader(self.tl, self.channels)
        return self._rdr

    def _g(self, member, instant):
        return (self.start + member * self.offset + instant) % self.tl.n

    def get(self, member, instant):
        g = self._g(member, instant)
        return self._reader().read(np.array([g]))[0].reshape(-1)

    def calendar(self, member, instant):
        g = self._g(member, instant)
        return int(self.tl.doy[g]), int(self.tl.hour[g])

    def pool_size(self):
        return len(self.pool_g)

    def get_pool(self, i):
        return self._reader().read(np.array([self.pool_g[i]]))[0].reshape(-1)

    def pool_calendar(self, i):
        g = self.pool_g[i]
        return int(self.tl.doy[g]), int(self.tl.hour[g])

    def close(self):
        if self._rdr is not None:
            self._rdr.close()


# --------------------------------------------------------------------------
class StagedSource(Source):
    """Frames staged by `memscale_rt stage`: stream.f32 and pool.f32 plus meta.json.

    tier "scratch": every read goes to the file (flash tier when the file is on $SCRATCH)
    tier "memory":  the reader preloads the frames it will serve into its own memory
    """

    def __init__(self, staged_dir, clim_path=None, tier="memory", member_offset_days=365,
                 members=1, readers_members=None):
        with open(os.path.join(staged_dir, "meta.json")) as f:
            self.meta = json.load(f)
        m = self.meta
        self.nlat, self.nlon, self.nchan = m["nlat"], m["nlon"], m["nchan"]
        self.lat, self.lon = np.array(m["lat"]), np.array(m["lon"])
        self.D = self.nchan * self.nlat * self.nlon
        self.n = m["stream_frames"]
        self.np_ = m["pool_frames"]
        self.doy, self.hour = np.array(m["stream_doy"]), np.array(m["stream_hour"])
        self.pdoy, self.phour = np.array(m["pool_doy"]), np.array(m["pool_hour"])
        self.standardized = bool(m.get("standardized", False))
        # moisture channels staged without clipping are clipped on read (see common.CLIP_NONNEG)
        self._clip = []
        if not m.get("clipped_nonneg", False) and not self.standardized:
            import common as C
            if C.CLIP_NONNEG:
                npix = self.nlat * self.nlon
                self._clip = [slice(c * npix, (c + 1) * npix)
                              for c, lab in enumerate(m.get("channels", [])) if C.is_nonneg_label(lab)]
        if not self.standardized:
            import common as C
            self.clim = C.FittedClimatology.load(clim_path or m["clim"])
        self.offset = member_offset_days * FRAMES_PER_DAY
        self.tier = tier
        self._stream = np.memmap(os.path.join(staged_dir, "stream.f32"), dtype="f4", mode="r",
                                 shape=(self.n, self.D))
        self._pool = np.memmap(os.path.join(staged_dir, "pool.f32"), dtype="f4", mode="r",
                               shape=(self.np_, self.D))
        self._mem = None
        self.dropped_cache = False
        if tier == "scratch" and hasattr(os, "posix_fadvise"):
            # measure the file system, not this node's page cache
            fd = os.open(os.path.join(staged_dir, "stream.f32"), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                self.dropped_cache = True
            finally:
                os.close(fd)

    def preload(self, rows=None):
        """Memory tier: copy the stream rows this reader will serve into its own DRAM."""
        if self.tier != "memory":
            return 0
        rows = np.arange(self.n) if rows is None else np.unique(np.asarray(rows) % self.n)
        self._rows = rows
        self._mem = np.empty((len(rows), self.D), "f4")
        for c0 in range(0, len(rows), 64):                       # sequential reads in chunks
            self._mem[c0:c0 + 64] = self._stream[rows[c0:c0 + 64]]
        for sl in self._clip:
            np.maximum(self._mem[:, sl], 0.0, out=self._mem[:, sl])
        return self._mem.nbytes

    def _clipped(self, x):
        for sl in self._clip:
            np.maximum(x[sl], 0.0, out=x[sl])
        return x

    def _row(self, member, instant):
        return (member * self.offset + instant) % self.n

    def rows_for(self, members, ninstants):
        parts = [(e * self.offset + np.arange(ninstants)) % self.n for e in members]
        return np.concatenate(parts) if parts else np.empty(0, np.int64)

    def get(self, member, instant):
        r = self._row(member, instant)
        if self._mem is not None:
            i = np.searchsorted(self._rows, r)
            if i < len(self._rows) and self._rows[i] == r:
                return self._mem[i]
        return self._clipped(np.array(self._stream[r]))

    def calendar(self, member, instant):
        r = self._row(member, instant)
        return int(self.doy[r]), int(self.hour[r])

    def pool_size(self):
        return self.np_

    def get_pool(self, i):
        return self._clipped(np.array(self._pool[i]))

    def pool_calendar(self, i):
        return int(self.pdoy[i]), int(self.phour[i])


def make_source(cfg):
    if cfg.source == "synthetic":
        return SyntheticSource(nlat=cfg.nlat, nlon=cfg.nlon, nchan=cfg.nchan, seed=cfg.seed,
                               member_offset_days=cfg.member_offset_days, pool=cfg.pool,
                               inject=cfg.inject, phi=cfg.synthetic_phi, start_year=cfg.stream_start_year)
    if cfg.source == "eamv3":
        return EAMv3Source(cfg.index, cfg.clim, cfg.stream_start_year, cfg.pool_years, pool=cfg.pool,
                           member_offset_days=cfg.member_offset_days, seed=cfg.seed)
    if cfg.source == "staged":
        return StagedSource(cfg.staged, clim_path=cfg.clim, tier=cfg.tier,
                            member_offset_days=cfg.member_offset_days)
    raise ValueError(cfg.source)
