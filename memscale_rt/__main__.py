import sys
import traceback

from .cli import main


def _abort_others():
    """An exception on one MPI rank would leave the others waiting in a collective until the job's
    time limit; abort the whole job instead (only if MPI is already initialized)."""
    mpi = sys.modules.get("mpi4py.MPI")
    if mpi is not None and mpi.Is_initialized() and not mpi.Is_finalized() and mpi.COMM_WORLD.Get_size() > 1:
        sys.stderr.flush()
        mpi.COMM_WORLD.Abort(1)


try:
    rc = main()
except SystemExit as e:
    if e.code not in (0, None):
        _abort_others()
    raise
except BaseException:
    mpi = sys.modules.get("mpi4py.MPI")
    if mpi is not None and mpi.Is_initialized() and not mpi.Is_finalized() and mpi.COMM_WORLD.Get_size() > 1:
        traceback.print_exc()          # printed here because Abort ends the process before Python would
        _abort_others()
    raise
sys.exit(rc)
