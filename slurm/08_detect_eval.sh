#!/bin/bash
#SBATCH -J detect_eval
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH -c 128
#SBATCH --mem=230G
#SBATCH -t 02:30:00
#SBATCH -o logs/%x_%j.out
# Detection replay, phase 2a: KCUSUM (four configurations) and the MCUSUM baseline, for the
# fixed 2001-2005 reference and rolling references of 1, 2, 3 and 5 years (gap 180 days), at
# 1, 0.2 and 0.1 false alarms per year.  Writes detect_results.json, detect_table.csv and
# false_alarm_summary.csv to $RUN/detect.  Needs 07_detect_gram.sh; runs alongside 09.
# Half a CPU node in the shared QOS: 0.5 node per hour; expected under 1 h (at most 1.25 node-hours).
set -eo pipefail
source slurm/env.sh
export OMP_NUM_THREADS=1
python detect_eval.py evaluate --out "$RUN/detect" --workers 60 --baselines mcusum
