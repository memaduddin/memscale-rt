#!/bin/bash
# Run once on a login node:  bash slurm/setup_env.sh   (takes a few minutes)
set -e
module load conda
conda create -y -n memscale-cpd -c conda-forge python=3.11 numpy scipy pandas matplotlib netcdf4 cftime psutil
ENV_DIR=$(conda env list | awk '$1=="memscale-cpd"{print $NF}')
"$ENV_DIR/bin/python" -c "import numpy, scipy, pandas, matplotlib, netCDF4, cftime, psutil; print('environment OK:', netCDF4.__version__)"
