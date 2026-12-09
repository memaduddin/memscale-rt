#!/bin/bash
#SBATCH -J detect_gram
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH -c 128
#SBATCH --mem=230G
#SBATCH -t 01:30:00
#SBATCH -o logs/%x_%j.out
# Detection replay, phase 1 (replaces 05 for the rolling-reference experiment): reads every
# needed frame once and stores, per 30-degree region, inner products of each 2001-2020 frame
# with a reference pool (one 00 UTC frame every 2 days, 1995-2020), adjacent and 48 lagged inner
# products, channel sums, and area-weighted channel means for 1995-2020 (about 48 GB on scratch).
# Half a CPU node in the shared QOS: 0.5 node per hour (at most 0.75 node-hours).
set -eo pipefail
source slurm/env.sh
export OMP_NUM_THREADS=1
mkdir -p "$RUN/detect"; lfs setstripe -c 8 "$RUN/detect" 2>/dev/null || true
python detect_eval.py gram --index "$RUN/inventory/index.json" --clim "$RUN/char_full/climatology.npz" \
  --out "$RUN/detect" --pool-years 1995 2020 --pool-stride-days 2 --stream-years 2001 2020 \
  --means-years 1995 2020 --lags 48 --workers 48
