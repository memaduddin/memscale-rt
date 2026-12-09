"""The regions owned by one rank: reference stores, climatology slices and KCUSUM
state, all resident in memory (DRAM with NumPy, or GPU HBM with CuPy).

Padded layout.  A block of Rl regions is stored as arrays of shape
(Rl, C, Nmax): region k, channel c, cell i (cells padded with zeros to the largest
region).  Zero padding contributes nothing to distances or weighted means as long
as every frame and every reference frame is padded the same way.

Detectors (one KCUSUM per "unit"):
  regional_full    unit = region, distance over its values (core + halo)
  regional_means   unit = region, distance between its 13 area-weighted channel means
  global_full      unit = whole frame, distance over core values only (each value once);
                   partial sums from every rank are combined by an allreduce
  global_means     unit = whole frame, 13 area-weighted global channel means (allreduce)

KCUSUM update (Flynn and Yoo) with frames a, b (two newest) and m reference pairs:
  h = k(a,b) + mean k(y1,y2) - mean k(a,y2) - mean k(b,y1),  k(d) = exp(-d / (2 sigma^2))
  g = (h - mu0) / sd0 - kappa,   Z = max(0, Z + g),   alarm when max over units of Z > H
mu0, sd0 and H are calibrated on held-out years (see calibrate.py); sigma^2 is the
median squared distance between reference frames (median heuristic).
"""
import numpy as np

DETECTORS = ("regional_full", "regional_means", "global_full", "global_means")


def harmonic_design(doy, hour, nharm, ndays=365.0):
    ang = 2.0 * np.pi * ((np.asarray(doy, "f8") - 1.0) + np.asarray(hour, "f8") / 24.0) / ndays
    cols = [np.ones_like(ang)]
    for k in range(1, nharm + 1):
        cols += [np.cos(k * ang), np.sin(k * ang)]
    return np.stack(cols, axis=1)


def get_xp(device):
    if device == "gpu":
        import cupy
        return cupy
    return np


def to_host(xp, a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def sync(xp):
    if xp is not np:
        xp.cuda.Device().synchronize()


class RegionBlock:
    def __init__(self, layout, rids, xp, clim=None, members=1, detectors=DETECTORS):
        self.xp = xp
        self.layout = layout
        self.rids = np.asarray(rids, dtype=np.int64)
        self.detectors = tuple(detectors)
        regs = [layout.regions[r] for r in rids]
        C = layout.nchan
        self.C = C
        self.Rl = len(regs)
        self.ncell = np.array([len(g.cells) for g in regs])
        self.Nmax = int(self.ncell.max())
        self.idx = np.concatenate([g.idx for g in regs])          # flat-frame indices, concatenated
        self.Vo = len(self.idx)
        pos = []
        for k, g in enumerate(regs):
            n = len(g.cells)
            base = k * C * self.Nmax
            pos.append((base + np.arange(C)[:, None] * self.Nmax + np.arange(n)[None, :]).ravel())
        self.pad_pos = xp.asarray(np.concatenate(pos))
        core = np.zeros((self.Rl, self.Nmax), "f4")
        w = np.zeros((self.Rl, self.Nmax), "f4")
        wg = np.zeros((self.Rl, self.Nmax), "f4")
        for k, g in enumerate(regs):
            n = len(g.cells)
            core[k, :n] = g.core_cells
            w[k, :n] = g.w
            wg[k, :n] = layout.cell_area[g.cells] * g.core_cells
        self.core = xp.asarray(core)[:, None, :]                   # (Rl, 1, Nmax)
        # without halos every held value is a core value: the global sums reuse the regional ones
        self.all_core = all(bool(np.all(g.core_cells)) for g in regs)
        self.w = xp.asarray(w)
        self.wg = xp.asarray(wg)
        self.area = np.array([g.area for g in regs])
        # climatology slices (raw sources only)
        self.clim = None
        if clim is not None:
            self.clim = {
                "hours": list(clim.hours), "nharm": int(clim.nharm),
                "a": xp.asarray(np.ascontiguousarray(clim.a[:, :, self.idx]).astype("f4")),
                "b": xp.asarray(np.ascontiguousarray(clim.b[:, :, self.idx]).astype("f4")),
                "offset": xp.asarray(np.asarray(clim.offset)[self.idx].astype("f4")),
                "floor": xp.asarray(np.asarray(clim.var_floor)[self.idx].astype("f4")),
            }
        self.members = members
        self.prev = xp.zeros((members, self.Rl, C, self.Nmax), "f4")
        self.ref = None
        self.refm = None
        self.P = 0
        self.Z = {d: xp.zeros((members, self.Rl)) for d in self.detectors if d.startswith("regional")}

    # ------------------------------------------------------------------
    def nbytes(self):
        tot = 0
        for a in (self.ref, getattr(self, "refm", None), self.prev, self.core, self.w, self.wg):
            if a is not None:
                tot += a.nbytes
        if self.clim:
            tot += sum(self.clim[k].nbytes for k in ("a", "b", "offset", "floor"))
        return int(tot)

    def standardize(self, x, doys, hours):
        """x: (n, Vo) raw values (host or device).  Returns (n, Vo) float32 anomalies on device."""
        xp = self.xp
        x = xp.asarray(x, dtype="f4")
        if self.clim is None:
            return xp.nan_to_num(x)
        cl = self.clim
        X = xp.asarray(harmonic_design(doys, hours, cl["nharm"]).astype("f4"))
        out = xp.empty_like(x)
        hours = np.asarray(hours)
        for s, h in enumerate(cl["hours"]):
            sel = np.nonzero(hours == h)[0]
            if sel.size == 0:
                continue
            sel = xp.asarray(sel)
            Xs = X[sel]
            mu = Xs @ cl["a"][s] + cl["offset"]
            var = xp.maximum(Xs @ cl["b"][s], cl["floor"])
            xs = x[sel]
            z = (xs - mu) / xp.sqrt(var)
            out[sel] = xp.where(xp.isfinite(xs), z, 0.0)
        return out

    def pad(self, z):
        """(n, Vo) -> (n, Rl, C, Nmax)."""
        xp = self.xp
        n = z.shape[0]
        out = xp.zeros((n, self.Rl * self.C * self.Nmax), "f4")
        out[:, self.pad_pos] = z
        return out.reshape(n, self.Rl, self.C, self.Nmax)

    def means(self, zp):
        """Area-weighted channel means of padded frames (..., Rl, C, Nmax) -> (..., Rl, C)."""
        return (zp * self.w[:, None, :]).sum(-1)

    def global_mean_partial(self, zp):
        """This block's share of the area-weighted global channel means: (..., C)."""
        return (zp * self.wg[:, None, :]).sum(-1).sum(-2)

    # ------------------------------------------------------------------
    def alloc_store(self, P):
        xp = self.xp
        self.P = P
        self.ref = xp.zeros((self.Rl, P, self.C, self.Nmax), "f4")
        self.refm = xp.zeros((self.Rl, P, self.C), "f4")

    def add_pool(self, i0, zpool):
        """Fill reference frames i0 .. i0+n-1 from standardized (n, Vo) values.
        Returns this block's partial global channel means for those frames, (n, C)."""
        xp = self.xp
        zp = self.pad(zpool)                                        # (n, Rl, C, Nmax)
        n = zp.shape[0]
        self.ref[:, i0:i0 + n] = xp.moveaxis(zp, 0, 1)
        self.refm[:, i0:i0 + n] = xp.moveaxis(self.means(zp), 0, 1)
        return self.global_mean_partial(zp)

    def pool_pair_distances(self, i, j):
        """Squared distances between reference frames i and j (index arrays of length n):
        regional full (n, Rl), regional means (n, Rl), and this block's share of the
        global-full distance over core values (n,)."""
        xp = self.xp
        i, j = xp.asarray(i), xp.asarray(j)
        d2 = (self.ref[:, i] - self.ref[:, j]) ** 2                # (Rl, n, C, Nmax)
        full = d2.sum((-1, -2)).T
        core = (d2 * self.core[:, None]).sum((-1, -2)).sum(0)
        means = ((self.refm[:, i] - self.refm[:, j]) ** 2).sum(-1).T
        return full, means, core

    # ------------------------------------------------------------------
    def update_terms(self, a, b, y1, y2):
        """Distances for one KCUSUM update of every member.

        a, b:   (E, Rl, C, Nmax) padded anomalies of each member's two frames
        y1, y2: (E, m) reference indices (identical on every rank)
        Returns, on the device:
          "rf", "rm": tuples (d_ab (E,Rl), d_yy (E,Rl,m), d_ay (E,Rl,m), d_by (E,Rl,m))
          "gp":       this block's partial sums for the global detectors, (E, 1+3m+2C):
                      [d_ab, d_yy(m), d_ay(m), d_by(m)] over core values, then the partial
                      area-weighted global channel means of a and of b."""
        xp = self.xp
        y1, y2 = xp.asarray(y1), xp.asarray(y2)
        r1 = xp.moveaxis(self.ref[:, y1], 0, 1)                     # (E, Rl, m, C, Nmax)
        r2 = xp.moveaxis(self.ref[:, y2], 0, 1)
        core = self.core                                            # (Rl, 1, Nmax)
        out = {}
        want_full = "regional_full" in self.detectors or "global_full" in self.detectors
        if want_full:
            def sums(d, c):
                full = d.sum((-1, -2))
                return full, (full if self.all_core else (d * c).sum((-1, -2)))
            dab, dab_c = sums((a - b) ** 2, core)
            dyy, dyy_c = sums((r1 - r2) ** 2, core[:, None])
            day, day_c = sums((a[:, :, None] - r2) ** 2, core[:, None])
            dby, dby_c = sums((b[:, :, None] - r1) ** 2, core[:, None])
            out["rf"] = (dab, dyy, day, dby)
            gfull = xp.concatenate([dab_c.sum(1)[:, None], dyy_c.sum(1), day_c.sum(1), dby_c.sum(1)], axis=1)
        else:
            E, m = y1.shape
            gfull = xp.zeros((a.shape[0], 1 + 3 * m), "f4")
        am, bm = self.means(a), self.means(b)                       # (E, Rl, C)
        if "regional_means" in self.detectors:
            m1 = xp.moveaxis(self.refm[:, y1], 0, 1)                # (E, Rl, m, C)
            m2 = xp.moveaxis(self.refm[:, y2], 0, 1)
            out["rm"] = (((am - bm) ** 2).sum(-1), ((m1 - m2) ** 2).sum(-1),
                         ((am[:, :, None] - m2) ** 2).sum(-1), ((bm[:, :, None] - m1) ** 2).sum(-1))
        out["gp"] = xp.concatenate([gfull.astype("f8"), self.global_mean_partial(a).astype("f8"),
                                    self.global_mean_partial(b).astype("f8")], axis=1)
        return out


def kernel_h(xp, dab, dyy, day, dby, sigma2):
    """KCUSUM increment from squared distances (computed in float64).
    dab (E, U); dyy, day, dby (E, U, m); sigma2 (U,) or a scalar."""
    two = 2.0 * xp.asarray(sigma2, dtype="f8")
    tm = two[..., None] if two.ndim else two
    k1 = xp.exp(-xp.maximum(xp.asarray(dab, dtype="f8"), 0.0) / two)
    km = lambda d: xp.exp(-xp.maximum(xp.asarray(d, dtype="f8"), 0.0) / tm).mean(-1)
    return k1 + km(dyy) - km(day) - km(dby)


def draws(seed, members, k, P, m):
    """Reference indices for update k: (E, m) arrays y1, y2 with y1 != y2 elementwise.
    They depend only on (seed, member, k), so every rank and every layout draws the same."""
    y1 = np.empty((len(members), m), np.int64)
    y2 = np.empty((len(members), m), np.int64)
    for i, e in enumerate(members):
        rng = np.random.default_rng([seed, 11, int(e), int(k)])
        a = rng.integers(0, P, m)
        b = rng.integers(0, P - 1, m)
        y1[i], y2[i] = a, b + (b >= a)
    return y1, y2
