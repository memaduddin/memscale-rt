#!/bin/bash
#SBATCH -J memscale_node_storage
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 01:30:00
#SBATCH -o logs/%x_%j.out
# Node bandwidth, then memory against all-flash scratch against CFS for E3SM-sized frames.
set -eo pipefail
source slurm/env.sh
export OMP_NUM_THREADS=1
python node_probe.py --out "$RUN/node.json"
BENCH=$SCRATCH/memscale_bench
mkdir -p "$BENCH"
lfs setstripe -c 8 "$BENCH" || true      # stripe the frame store over 8 OSTs (NERSC advice for large files)
python storage_bench.py --tiers dram shm scratch netcdf --scratch-dir "$BENCH" \
  --index "$RUN/inventory/index.json" --nframes 2000 --reads 4000 --threads 1 4 16 64 \
  --kcusum-steps 1000 --out "$RUN/storage"
