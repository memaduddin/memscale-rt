#!/bin/bash
#SBATCH -J msrt_selftest
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH -n 4
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 00:20:00
#SBATCH -o logs/%x_%j.out
# memscale_rt self-tests on synthetic data: formula, execution modes (incl. 3 MPI ranks),
# detection and localization, failure and resume, real-time verdict.  About 2 minutes.
# Four cores of a CPU node in the shared QOS: about 0.03 node per hour.
set -eo pipefail
source slurm/env.sh
source slurm/msrt_env.sh
srun --kill-on-bad-exit=1 -n 1 python -c "from mpi4py import MPI; print(MPI.Get_library_version().splitlines()[0])"
$MS selftest --out "$MSRT/selftest"
$MS plan
