#!/bin/bash
#SBATCH -J gpu_check
#SBATCH -A ACCOUNT_EDIT_ME_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus 1
#SBATCH -t 00:05:00
#SBATCH -o logs/%x_%j.out
# Two-minute check that CuPy finds its CUDA libraries on a GPU node (it failed in job 24 with
# "libcublas.so.12: cannot open shared object file"). Charge: a quarter node for a few minutes.
set -eo pipefail
source slurm/env.sh
source slurm/msrt_env.sh
python - <<'PY'
import cupy as cp
a = cp.random.rand(1024, 1024, dtype=cp.float32)
print("devices", cp.cuda.runtime.getDeviceCount(), "| matmul sum", float((a @ a).sum()))
print("GPU CHECK OK")
PY
