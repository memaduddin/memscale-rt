#!/bin/bash
#SBATCH -J eamv3_char_debug
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out
# Trial on 5 years before the full job. Exits with code 3 if the standardized
# anomalies are not near unit scale, so a full run chained with afterok never starts.
set -eo pipefail
source slurm/env.sh
export OMP_NUM_THREADS=2
status=0
python characterize.py --index "$RUN/inventory/index.json" --out "$RUN/char_debug" --scratch "$RUN/char_debug" \
  --years 1970 1974 --ref-years 1970 1972 --test-years 1973 1974 \
  --workers 32 --mmd-reps 5 --pca-max-samples 1000 --strict-check || status=$?
python figures.py --dir "$RUN/char_debug" || true
grep -E "pass|WARNING|done in|FAILED" logs/eamv3_char_debug_${SLURM_JOB_ID}.out | grep -v "^|" || true
exit $status
