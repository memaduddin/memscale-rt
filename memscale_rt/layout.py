"""Regions, halos and the assignment of regions to ranks.

A frame is C channels on an nlat x nlon latitude-longitude grid, stored
channel-major: value index = c * ncell + (i * nlon + j).  The frame is cut into
latitude-longitude tiles of `region_deg` degrees.  A region is a tile plus an
optional halo of `halo` grid cells on every side (longitude wraps, latitude is
clipped at the poles), so a change straddling a tile border is seen whole by at
least one region.  Each region has:

  idx    indices of its values in the flat frame, channel-major, cells sorted
  core   mask of the values that belong to the tile itself (not the halo)
  w      area weights of its cells, normalized to sum to 1 (for channel means)
  area   share of the globe covered by its core cells

Regions are assigned to ranks by greedy longest-processing-time balancing on
their value counts, so ranks receive nearly equal work.
"""
from dataclasses import dataclass, field
from typing import List

import numpy as np


@dataclass
class Region:
    id: int
    lat: tuple
    lon: tuple
    cells: np.ndarray        # flat cell indices (sorted), core plus halo
    core_cells: np.ndarray   # boolean mask over `cells`
    idx: np.ndarray = field(default=None)
    core: np.ndarray = field(default=None)
    w: np.ndarray = field(default=None)
    area: float = 0.0

    @property
    def nvalues(self):
        return len(self.idx)


@dataclass
class Layout:
    nlat: int
    nlon: int
    nchan: int
    regions: List[Region]
    cell_area: np.ndarray    # flat, sums to 1

    @property
    def ncell(self):
        return self.nlat * self.nlon

    @property
    def D(self):
        return self.nchan * self.ncell

    @property
    def R(self):
        return len(self.regions)


def area_weights(lat, nlon):
    w = np.clip(np.cos(np.radians(np.asarray(lat, "f8"))), 0, None)
    w2 = np.repeat(w[:, None], nlon, axis=1)
    return (w2 / w2.sum()).ravel()


def build_layout(lat, lon, nchan, region_deg=30.0, halo=0):
    lat = np.asarray(lat, "f8")
    lon = np.mod(np.asarray(lon, "f8"), 360.0)
    nlat, nlon = len(lat), len(lon)
    cell_area = area_weights(lat, nlon)
    lat_edges = np.arange(-90.0, 90.0 + 1e-9, region_deg)
    lon_edges = np.arange(0.0, 360.0 + 1e-9, region_deg)
    li = np.clip(np.searchsorted(lat_edges, lat, side="right") - 1, 0, len(lat_edges) - 2)
    lj = np.clip(np.searchsorted(lon_edges, lon, side="right") - 1, 0, len(lon_edges) - 2)
    regions = []
    ncell = nlat * nlon
    for a in range(len(lat_edges) - 1):
        rows = np.nonzero(li == a)[0]
        if rows.size == 0:
            continue
        for b in range(len(lon_edges) - 1):
            cols = np.nonzero(lj == b)[0]
            if cols.size == 0:
                continue
            r0, r1 = max(0, rows.min() - halo), min(nlat - 1, rows.max() + halo)
            hrows = np.arange(r0, r1 + 1)
            hcols = np.mod(np.arange(cols.min() - halo, cols.max() + halo + 1), nlon)
            hcols = np.unique(hcols)
            cells = np.sort((hrows[:, None] * nlon + hcols[None, :]).ravel())
            core_set = (rows[:, None] * nlon + cols[None, :]).ravel()
            core_cells = np.isin(cells, core_set)
            reg = Region(id=len(regions), lat=(float(lat_edges[a]), float(lat_edges[a + 1])),
                         lon=(float(lon_edges[b]), float(lon_edges[b + 1])), cells=cells,
                         core_cells=core_cells)
            reg.idx = np.concatenate([c * ncell + cells for c in range(nchan)]).astype(np.int64)
            reg.core = np.tile(core_cells, nchan)
            wc = cell_area[cells]
            reg.w = (wc / wc.sum()).astype("f8")
            reg.area = float(cell_area[cells[core_cells]].sum())
            regions.append(reg)
    return Layout(nlat=nlat, nlon=nlon, nchan=nchan, regions=regions, cell_area=cell_area)


def assign_regions(layout: Layout, nparts: int):
    """Greedy LPT: list of region-id lists, one per part, balanced on value counts."""
    nparts = max(1, min(nparts, layout.R))
    order = sorted(range(layout.R), key=lambda r: -layout.regions[r].nvalues)
    load = np.zeros(nparts)
    parts = [[] for _ in range(nparts)]
    for r in order:
        p = int(np.argmin(load))
        parts[p].append(r)
        load[p] += layout.regions[r].nvalues
    return [sorted(p) for p in parts]


def synthetic_grid(nlat, nlon):
    """Equally spaced cell-centre latitudes and longitudes."""
    lat = -90.0 + (np.arange(nlat) + 0.5) * 180.0 / nlat
    lon = (np.arange(nlon) + 0.5) * 360.0 / nlon
    return lat, lon
