"""Communication layer: one process (or virtual ranks inside it), or MPI.

The runtime only uses these collectives:
  alltoallv   readers send each owner the slices of its regions (frame distribution)
  allreduce   max (alarm decision, stage timings) and sum (global-detector partials)
  bcast, gather, barrier
Arrays passed to collectives are small host NumPy arrays, except alltoallv buffers.
"""
import time

import numpy as np


class LocalComm:
    """A single process.  Virtual ranks (several region blocks in this process) share it."""
    rank = 0
    size = 1
    is_mpi = False

    def wtime(self):
        return time.perf_counter()

    def barrier(self):
        pass

    def bcast(self, obj, root=0):
        return obj

    def gather(self, obj, root=0):
        return [obj]

    def allgather(self, obj):
        return [obj]

    def allreduce_max(self, a):
        return np.asarray(a, dtype="f8")

    def allreduce_sum(self, a):
        return np.asarray(a, dtype="f8")

    def alltoallv(self, sendbuf, scounts, rcounts):
        return sendbuf

    def abort(self, code=1):
        raise SystemExit(code)


class MPIComm(LocalComm):
    is_mpi = True

    def __init__(self):
        from mpi4py import MPI
        self.MPI = MPI
        self.c = MPI.COMM_WORLD
        self.rank = self.c.Get_rank()
        self.size = self.c.Get_size()
        name = MPI.Get_processor_name()
        names = self.c.allgather(name)
        self.node_of = {r: n for r, n in enumerate(names)}
        self.nnodes = len(set(names))
        self.local_rank = sum(1 for r in range(self.rank) if names[r] == name)

    def wtime(self):
        return self.MPI.Wtime()

    def barrier(self):
        self.c.Barrier()

    def bcast(self, obj, root=0):
        return self.c.bcast(obj, root=root)

    def gather(self, obj, root=0):
        return self.c.gather(obj, root=root)

    def allgather(self, obj):
        return self.c.allgather(obj)

    def allreduce_max(self, a):
        a = np.ascontiguousarray(a, dtype="f8")
        out = np.empty_like(a)
        self.c.Allreduce(a, out, op=self.MPI.MAX)
        return out

    def allreduce_sum(self, a):
        a = np.ascontiguousarray(a, dtype="f8")
        out = np.empty_like(a)
        self.c.Allreduce(a, out, op=self.MPI.SUM)
        return out

    def alltoallv(self, sendbuf, scounts, rcounts):
        scounts = np.asarray(scounts, dtype=np.int64)
        rcounts = np.asarray(rcounts, dtype=np.int64)
        sdispl = np.concatenate([[0], np.cumsum(scounts)[:-1]])
        rdispl = np.concatenate([[0], np.cumsum(rcounts)[:-1]])
        recv = np.empty(int(rcounts.sum()), dtype="f4")
        send = np.ascontiguousarray(sendbuf, dtype="f4")
        self.c.Alltoallv([send, (scounts, sdispl), self.MPI.FLOAT],
                         [recv, (rcounts, rdispl), self.MPI.FLOAT])
        return recv

    def abort(self, code=1):
        self.c.Abort(code)


def make_comm(use_mpi):
    if use_mpi:
        return MPIComm()
    return LocalComm()


class CommModel:
    """Communication-time model for virtual mode (seconds).  Stated as an estimate:
    latency alpha per message and bandwidth beta, intra- or inter-node."""

    def __init__(self, ranks, ranks_per_node, alpha_intra=2e-6, alpha_inter=5e-6,
                 bw_intra=20e9, bw_inter=20e9):
        self.V = ranks
        self.rpn = max(1, ranks_per_node)
        self.nodes = int(np.ceil(ranks / self.rpn))
        self.a = alpha_inter if self.nodes > 1 else alpha_intra
        self.bw = bw_inter if self.nodes > 1 else bw_intra

    def alltoallv(self, bytes_from_busiest_reader):
        return self.a * self.V + bytes_from_busiest_reader / self.bw

    def allreduce(self, nbytes):
        steps = max(1, int(np.ceil(np.log2(max(2, self.V)))))
        return 2 * steps * (self.a + nbytes / self.bw)
