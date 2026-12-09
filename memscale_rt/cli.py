"""Command line:  python -m memscale_rt <command> [options]

  selftest   correctness and recovery tests on synthetic data (no data, no MPI needed)
  calibrate  build stores, median-heuristic bandwidths, record increments, fit mu0/sd0/H
  run        monitor the stream; writes lag.csv, metrics.json, alarms.json, ztrace.npy
  stage      copy EAMv3 stream and pool frames into flat files (flash or memory tier)
  report     collect runs into runs.csv and draw the knee, scaling, stage and lag figures
  spark      the same monitoring run executed by Apache Spark (barrier stage), for comparison

MPI is used when the process was started by mpiexec/srun with more than one rank
(or with --mpi 1); otherwise everything runs in one process, and --virtual-ranks V
emulates V partitions inside it.
"""
import argparse
import os
import sys

from .config import add_args, from_args


def _mpi_wanted(ns):
    if ns.mpi is not None:
        return ns.mpi
    for v in ("PMI_SIZE", "OMPI_COMM_WORLD_SIZE", "PMIX_SIZE", "MPI_LOCALNRANKS", "SLURM_NTASKS"):
        try:
            if int(os.environ.get(v, "1")) > 1:
                return True
        except ValueError:
            pass
    return False


def main(argv=None):
    ap = argparse.ArgumentParser(prog="memscale_rt", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "calibrate", "stage"):
        p = add_args(sub.add_parser(name))
        p.add_argument("--mpi", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
        if name == "stage":
            p.add_argument("--years", type=int, nargs=2, required=True)
            p.add_argument("--dest", required=True)
    p = add_args(sub.add_parser("spark"))
    p.add_argument("--spark-master", default="local[*]", help="local[N] or spark://host:7077")
    p.add_argument("--partitions", type=int, required=True, help="Spark tasks (one per partition)")
    p.add_argument("--driver-memory", default="64g")
    p = sub.add_parser("report")
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--target-sypd", type=float, default=None)
    p = sub.add_parser("selftest")
    p.add_argument("--out", default="msrt_selftest")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    ns = ap.parse_args(argv)

    if ns.cmd == "report":
        from .report import report
        return report(ns.runs, ns.out, ns.target_sypd)
    if ns.cmd == "selftest":
        from .selftest import selftest
        return selftest(ns.out, quick=ns.quick, device=ns.device)

    if ns.cmd == "spark":
        from .spark_baseline import spark_main
        spark_main(from_args(ns), ns.spark_master, ns.partitions, ns.driver_memory)
        return 0
    from .comm import make_comm
    cfg = from_args(ns)
    comm = make_comm(_mpi_wanted(ns))
    if ns.cmd == "stage":
        from .stage import stage
        stage(cfg, comm, ns.years, ns.dest)
    elif ns.cmd == "calibrate":
        from .runtime import cmd_calibrate
        cmd_calibrate(cfg, comm)
    else:
        from .runtime import cmd_run
        cmd_run(cfg, comm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
