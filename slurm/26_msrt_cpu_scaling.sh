#!/bin/bash
#SBATCH -J msrt_cpu_scaling
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --ntasks-per-node 72
#SBATCH -c 2
#SBATCH -t 00:28:00
#SBATCH -o logs/%x_%j.out
# Capacity against node count on CPU nodes: 72 ranks per node, 16 readers per node, memory tier,
# 15-degree regions (288: 4, 2 and 1 per rank on 1, 2 and 4 nodes, so the load is even).
# Submit once per node count:  sbatch -N 1 ...;  -N 2;  -N 4.
#   cap_cpu_E{E}_N{N}   E = 16, 64 and 8N members (E = 64 is the strong-scaling series; E = 8N weak)
#   paced_cpu_E64_x0.5_N{N}, paced_cpu_E64_x2.0_N{N}
set -eo pipefail
source slurm/env.sh
source slurm/msrt_env.sh
N=$SLURM_JOB_NUM_NODES
P=$((72 * N))
run() { srun --kill-on-bad-exit=1 -n $P -c 2 --cpu-bind=cores $MS run $STG --tier memory --region-deg 15 --timing-only true \
          --readers $((16 * N)) --warmup 8 --out "$MSRT" "$@"; }
for E in $(printf "%s\n" 16 64 $((8 * N)) | sort -n | uniq); do
  run --members $E --paced false --instants 200 --tag cap_cpu_E${E}_N$N
done
S=$(python -c "import json;print(json.load(open('$MSRT/cap_cpu_E64_N$N/metrics.json'))['latency']['sustainable_sypd_mean'])")
for f in 0.5 2.0; do
  run --members 64 --paced true --sypd $(python -c "print($S*$f)") --instants 200 --tag paced_cpu_E64_x${f}_N$N
done
