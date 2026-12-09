#!/bin/bash
#SBATCH -J detect_ocd
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 03:00:00
#SBATCH -o logs/%x_%j.out
# Detection replay, phase 2b: the multiscale detector of Chen, Wang and Samworth (OCD) on the
# 936 regional channel means, for the same reference modes and operating points as 08.  Exact
# restart after every alarm; thresholds calibrated on a parallel grid of 2 x 40 multipliers.
# Reads only the daily means (memmap).  Writes detect_results_ocd.json, detect_table_ocd.csv and
# false_alarm_summary_ocd.csv to $RUN/detect.  Needs 07; runs alongside 08.
# A full CPU node (both sockets): the recursion is memory-bandwidth bound, so the whole node
# finishes about twice as fast as half a node, for the same charge.  Expected 1-2 h
# (at most 3 node-hours).
set -eo pipefail
source slurm/env.sh
export OMP_NUM_THREADS=1
python detect_eval.py evaluate --out "$RUN/detect" --workers 120 --memmap --no-kcusum \
    --baselines ocd --tag ocd
