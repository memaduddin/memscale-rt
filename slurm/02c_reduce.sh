#!/bin/bash
#SBATCH -J eamv3_reduce
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out
# Pass 4: project every frame on its region's EOFs -> reduced.f32 (input to detector experiments).
set -eo pipefail
source slurm/env.sh
OUT=$RUN/char_full
export OMP_NUM_THREADS=1
python characterize.py --index $RUN/inventory/index.json --out $OUT --scratch $OUT \
  --ref-years 1970 1999 --test-years 2011 2020 --passes 4 --workers 64
