#!/bin/bash
#SBATCH -J moisture_check
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH -n 1
#SBATCH -c 64
#SBATCH --mem=96G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x_%j.out
# Negative moisture values in specific_total_water_1, _4 and _7 over 1970-2020: counts below
# several thresholds, the minimum with date and location, the 20 most negative values, and
# counts by year, month and latitude band.  Reads 3 variables of every file (about 58 GB).
# A quarter of a CPU node in the shared QOS: 0.25 node per hour.
set -eo pipefail
source slurm/env.sh
export OMP_NUM_THREADS=1
python moisture_check.py --index "$RUN/inventory/index.json" --out "$RUN/moisture" --workers 32
