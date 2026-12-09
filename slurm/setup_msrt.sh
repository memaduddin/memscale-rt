#!/bin/bash
# Run once on a login node, after setup_env.sh:  bash slurm/setup_msrt.sh
# mpi4py must be built against Cray MPICH (NERSC: "Do NOT conda/pip install mpi4py at NERSC").
set -e
module load conda PrgEnv-gnu cray-mpich cudatoolkit
ENV_DIR=$(conda env list | awk '$1=="memscale-cpd"{print $NF}')
if [ -z "$ENV_DIR" ]; then echo "run bash slurm/setup_env.sh first"; exit 1; fi
MPICC="cc -shared" "$ENV_DIR/bin/pip" install --force-reinstall --no-cache-dir --no-binary=mpi4py mpi4py
"$ENV_DIR/bin/pip" install cupy-cuda12x
"$ENV_DIR/bin/python" -c "import mpi4py; print('mpi4py', mpi4py.__version__)"
"$ENV_DIR/bin/python" -c "import cupy; print('cupy', cupy.__version__)" || echo "CuPy did not import (it is only used on GPU nodes)"
echo "next: sbatch slurm/20_msrt_selftest.sh"
