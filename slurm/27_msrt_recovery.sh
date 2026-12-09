#!/bin/bash
#SBATCH -J msrt_recovery
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH -n 16
#SBATCH -c 4
#SBATCH --mem=96G
#SBATCH -t 00:40:00
#SBATCH -o logs/%x_%j.out
# Fault tolerance: checkpoint overhead, and a failure after instant 731 followed by a resume
# that must reproduce the uninterrupted run (same alarms).  A quarter node: 0.25 node per hour.
set -eo pipefail
source slurm/env.sh
source slurm/msrt_env.sh
run() { srun --kill-on-bad-exit=1 -n 16 $MS run $STG --tier memory --params "$PARAMS" --members 4 --readers 4 --paced false \
          --instants 1460 --warmup 0 --out "$MSRT" "$@"; }
run --tag recovery_nockpt
run --checkpoint-every 100 --tag recovery_ckpt
run --checkpoint-every 100 --fail-at 731 --tag recovery_fail || echo "simulated failure (exit $?), resuming"
run --checkpoint-every 100 --resume "$MSRT/recovery_fail/ckpt" --tag recovery_fail
python - <<PY
import json
k = lambda a: (a["member"], a["instant"], a["detector"], a["region"])
a = sorted(map(k, json.load(open("$MSRT/recovery_nockpt/alarms.json"))))
b = sorted(map(k, json.load(open("$MSRT/recovery_fail/alarms.json"))))
print("resumed run reproduces the uninterrupted run:", a == b, len(a), len(b))
PY
