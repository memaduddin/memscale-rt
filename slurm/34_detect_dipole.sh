#!/bin/bash
#SBATCH -J detect_dipole
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 03:00:00
#SBATCH -o logs/%x_%j.out
# Detection replay with a shift that regional averages cannot see (the "dipole" shift):
# inside each changed region, the western half of its longitudes moves by +s standard deviations
# and the eastern half by -s, in every channel, so every area-weighted channel mean stays the same.
# 1) proj: one more pass over the 2001-2020 stream and the reference pool, storing each frame's
#    projection on the pattern of each region (adds about 5 MB to $RUN/detect)
# 2) evaluate: KCUSUM on full values and on means, fixed and 1-year rolling reference, same targets,
#    centres and region counts as job 08; writes detect_results_dipole.json, detect_table_dipole.csv
#    and false_alarm_summary_dipole.csv.  MCUSUM and ocd work on channel means, so the shift leaves
#    their statistics unchanged by construction; they are not rerun.
# Needs the gram store of job 07.  Expected 1-1.5 h on a full node (at most 3 node-hours).
set -eo pipefail
source slurm/env.sh
export OMP_NUM_THREADS=1
python detect_eval.py proj --index "$RUN/inventory/index.json" --clim "$RUN/char_full/climatology.npz" \
  --out "$RUN/detect" --workers 48
python detect_eval.py evaluate --out "$RUN/detect" --workers 60 --baselines --shift-kinds dipole \
  --modes fixed:2001-2005 rolling:1 --tag dipole
