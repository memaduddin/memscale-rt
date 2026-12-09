#!/bin/bash
#SBATCH -J msrt_gpu1
#SBATCH -A ACCOUNT_EDIT_ME_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -n 4
#SBATCH -c 4
#SBATCH --gpus 1
#SBATCH -t 00:40:00
#SBATCH -o logs/%x_%j.out
# Test mode on ONE A100 (shared QOS: charged 0.25 GPU node per hour; 40 min = 0.17 node-hours max).
# 1) self-tests on the GPU   2) real-time knee: service time vs members E (memory tier)
# 3) paced runs at half and twice the measured knee   4) detection of an injected shift on 2011
# Needs 21_msrt_stage.sh and 22_msrt_calibrate.sh to have finished.
set -eo pipefail
source slurm/env.sh
source slurm/msrt_env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
$MS selftest --device gpu --quick --out "$MSRT/selftest_gpu"
GPU1="$STG --tier memory --device gpu --params $PARAMS --out $MSRT"
for E in 1 4 16 64; do
  $MS run $GPU1 --members $E --paced false --instants 400 --warmup 8 --tag knee_gpu1_mem_E$E
done
srun --kill-on-bad-exit=1 -n 4 -c 4 -G 1 --gpu-bind=none $MS run $GPU1 --members 16 --readers 4 --paced false --instants 400 \
  --warmup 8 --tag knee_gpu1x4_mem_E16 || echo "four ranks on one shared GPU failed; continuing"
S=$(python -c "import json;print(json.load(open('$MSRT/knee_gpu1_mem_E16/metrics.json'))['latency']['sustainable_sypd_mean'])")
for f in 0.5 2.0; do
  $MS run $GPU1 --members 16 --paced true --sypd $(python -c "print($S*$f)") --instants 200 --warmup 8 \
    --tag paced_gpu1_E16_x$f
done
$MS run $GPU1 --members 4 --paced false --instants 1460 --warmup 0 \
  --inject '[{"start":400,"lat":[0,30],"lon":[210,240],"shift":0.5}]' --tag detect_gpu1_pacific05
