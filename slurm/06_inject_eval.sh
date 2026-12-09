#!/bin/bash
#SBATCH -J eamv3_inject_eval
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out
# Global versus regional KCUSUM, phase 2: calibrate each detector to 1 false alarm per year on
# 2006-2010, then inject shifts into 2011-2020 (4 centre regions x 7 region counts x 8 shift sizes,
# 200 start times each).  Reads no frames.  One eighth of a node: charged 0.125 node per hour.
set -eo pipefail
source slurm/env.sh
export OMP_NUM_THREADS=8
python inject_eval.py evaluate --out "$RUN/inject" --cases 200 --horizon-days 180 \
  --delay-target-days 30 --false-alarms-per-year 1 --kappa 0.25 --ref-pairs 1
