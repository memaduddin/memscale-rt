"""Run configuration (one dataclass shared by every command)."""
import argparse
import json
from dataclasses import asdict, dataclass, field
from typing import List, Optional


@dataclass
class RunConfig:
    # data
    source: str = "synthetic"            # synthetic | eamv3 | staged
    index: Optional[str] = None          # inventory index.json (eamv3)
    clim: Optional[str] = None           # climatology.npz from characterize.py (raw sources)
    staged: Optional[str] = None         # directory written by `stage`
    tier: str = "memory"                 # staged frames: memory (preloaded) | scratch (read per frame)
    stream_start_year: int = 2011
    pool_years: List[int] = field(default_factory=lambda: [2001, 2005])
    pool: int = 1460                     # reference frames per region store
    nlat: int = 36                       # synthetic grid
    nlon: int = 72
    nchan: int = 13
    synthetic_phi: float = 0.9
    inject: list = field(default_factory=list)
    # ensemble and pacing
    members: int = 1                     # E streams processed together
    member_offset_days: int = 365
    readers: int = 1                     # reader ranks (members are spread over readers)
    sypd: float = 1.0                    # simulated years per day of the emulated model
    frames_per_year: int = 1460
    paced: bool = True                   # False: throughput mode (frames always available)
    instants: int = 200                  # output instants to process (after warmup)
    warmup: int = 4
    lag_bound: Optional[float] = None    # L in seconds; default tau
    # partitioning
    region_deg: float = 30.0
    halo: int = 0                        # halo cells around each tile
    virtual_ranks: int = 1               # region blocks per process (virtual mode when > 1)
    virtual_ranks_per_node: int = 4      # for the communication model in virtual mode
    # detector
    detectors: List[str] = field(default_factory=lambda: ["regional_full", "regional_means",
                                                          "global_full", "global_means"])
    ref_pairs: int = 1
    kappa: float = 0.25
    params: Optional[str] = None         # calibrated parameters (npz) from `calibrate`
    false_alarms_per_year: float = 1.0   # calibration target (with restart)
    timing_only: bool = False            # run without calibrated parameters (no alarms; timing is unchanged)
    pool_batch: int = 32                 # reference frames moved per exchange while building stores
    sigma_pairs: int = 400               # pool pairs for the median heuristic
    # execution
    device: str = "cpu"                  # cpu | gpu
    seed: int = 0
    out: str = "msrt_out"
    tag: str = "run"
    checkpoint_every: int = 0            # instants between checkpoints (0 = off)
    resume: Optional[str] = None         # checkpoint directory to resume from
    fail_at: int = -1                    # simulate a crash after this instant (testing)
    profile_barriers: bool = False       # barrier before the exchange: separates waiting from transfer

    def tau(self):
        return 86400.0 / (self.sypd * self.frames_per_year)

    def to_json(self):
        return json.dumps(asdict(self), indent=1, default=str)


def add_args(ap: argparse.ArgumentParser):
    d = RunConfig()
    for name, val in asdict(d).items():
        flag = "--" + name.replace("_", "-")
        if isinstance(val, bool):
            ap.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes", "on"), default=val,
                            metavar="BOOL")
        elif isinstance(val, list):
            if name == "inject":
                ap.add_argument(flag, type=json.loads, default=val,
                                help='JSON list, e.g. \'[{"start":40,"lat":[0,30],"lon":[210,240],"shift":1.0}]\'')
            elif name == "pool_years":
                ap.add_argument(flag, type=int, nargs=2, default=val)
            else:
                ap.add_argument(flag, nargs="+", default=val)
        elif val is None:
            ap.add_argument(flag, default=None, type=float if name == "lag_bound" else str)
        else:
            ap.add_argument(flag, type=type(val), default=val)
    return ap


def from_args(ns) -> RunConfig:
    d = RunConfig()
    kw = {k: getattr(ns, k) for k in asdict(d) if hasattr(ns, k)}
    return RunConfig(**kw)
