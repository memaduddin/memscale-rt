#!/bin/bash
#SBATCH -J msrt_gpu_nodes
#SBATCH -A ACCOUNT_EDIT_ME_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --ntasks-per-node 4
#SBATCH -c 32
#SBATCH --gpus-per-task 1
#SBATCH -t 00:28:00
#SBATCH -o logs/%x_%j.out
# Capacity against node count on GPU nodes: 4 ranks per node, one A100 each, memory tier,
# 15-degree regions (288: they divide evenly over 4, 8, 16 and 32 ranks, so no rank is idle).
# Submit once per node count:
#   sbatch -N 1 slurm/24_msrt_gpu_nodes.sh;  sbatch -N 2 ...;  sbatch -N 4 ...;  sbatch -N 8 ...
# At each node count N:
#   cap_gpu_E{E}_N{N}   unpaced service time and sustainable SYPD for E = 16, 64, 256 and 16N members
#                       (E = 64 at every N is the strong-scaling series; E = 16N is the weak-scaling series)
#   paced_gpu_E64_x0.5_N{N}, paced_gpu_E64_x2.0_N{N}   paced runs at half and twice the measured rate
# Charge: nodes x wall hours (debug QOS, factor 1); the 28-min limit caps it at 0.47 node-hours per node.
# Needs 21_msrt_stage.sh.
set -eo pipefail
source slurm/env.sh
source slurm/msrt_env.sh
N=$SLURM_JOB_NUM_NODES
P=$((4 * N))
run() { srun --kill-on-bad-exit=1 -n $P -c 32 --cpu-bind=cores --gpus-per-task 1 $MS run $STG --tier memory --device gpu \
          --region-deg 15 --timing-only true --readers $P --warmup 8 --out "$MSRT" "$@"; }
for E in $(printf "%s\n" 16 64 256 $((16 * N)) | sort -n | uniq); do
  NI=200; [ "$E" -ge 256 ] && NI=100
  run --members $E --paced false --instants $NI --tag cap_gpu_E${E}_N$N
done
S=$(python -c "import json;print(json.load(open('$MSRT/cap_gpu_E64_N$N/metrics.json'))['latency']['sustainable_sypd_mean'])")
for f in 0.5 2.0; do
  run --members 64 --paced true --sypd $(python -c "print($S*$f)") --instants 200 --tag paced_gpu_E64_x${f}_N$N
done
