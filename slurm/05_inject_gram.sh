#!/bin/bash
#SBATCH -J eamv3_inject_gram
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH -c 128
#SBATCH --mem=200G
#SBATCH -t 00:40:00
#SBATCH -o logs/%x_%j.out
# Global versus regional KCUSUM, phase 1: read 2001-2020 frames once and store per-region
# inner products with a 1,460-frame reference pool (about 10 GB on scratch).
# Half a node in the shared QOS: charged as 0.5 node per hour of run time.
# Needs the climatology from 02_characterize_full.sh ($RUN/char_full/climatology.npz).
set -eo pipefail
source slurm/env.sh
export OMP_NUM_THREADS=1
python inject_eval.py gram --index "$RUN/inventory/index.json" --clim "$RUN/char_full/climatology.npz" \
  --out "$RUN/inject" --pool-years 2001 2005 --calib-years 2006 2010 --test-years 2011 2020 \
  --pool 1460 --workers 32
