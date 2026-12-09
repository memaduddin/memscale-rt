#!/bin/bash
#SBATCH -J eamv3_char_full
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 01:15:00
#SBATCH -o logs/%x_%j.out
# Full characterization, passes 1-3, 1970-2020.  Reference 1970-1999, held-out 2011-2020.
# Pass 4 (reduced stream for detector experiments) is a separate job: 02c_reduce.sh.
set -eo pipefail
source slurm/env.sh
OUT=$RUN/char_full
ARGS="--index $RUN/inventory/index.json --out $OUT --scratch $OUT --ref-years 1970 1999 --test-years 2011 2020"
export OMP_NUM_THREADS=1          # passes 1-2 are I/O bound: many processes, one BLAS thread each
python characterize.py $ARGS --passes 1 2 --workers 64
export OMP_NUM_THREADS=128        # pass 3 is linear algebra in one process
python characterize.py $ARGS --passes 3
python figures.py --dir "$OUT"
