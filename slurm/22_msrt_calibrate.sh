#!/bin/bash
#SBATCH -J msrt_calibrate
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH -n 16
#SBATCH -c 4
#SBATCH --mem=96G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x_%j.out
# Calibrate the four detectors (30-degree regions) on 2006-2010 read from the archive:
# five members, member e = calendar year 2006+e, one year each (the same years as inject_eval).
# Writes $MSRT/cal30/params.npz (sigma^2, mu0, sd0 per unit; H for 1 false alarm per year).
# A quarter of a CPU node in the shared QOS: 0.25 node per hour.
set -eo pipefail
source slurm/env.sh
source slurm/msrt_env.sh
srun --kill-on-bad-exit=1 -n 16 $MS calibrate --source eamv3 $EAM --stream-start-year 2006 --members 5 --member-offset-days 365 \
  --instants 1460 --warmup 0 --readers 5 --paced false --out "$MSRT" --tag cal30
