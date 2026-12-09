#!/bin/bash
#SBATCH -J gpu_ranks
#SBATCH -A ACCOUNT_EDIT_ME_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:20:00
#SBATCH -o logs/%x_%j.out
# More reader processes on a GPU node.  In job 24 a GPU node ran 4 processes (one per A100), and
# 70% of the time per snapshot went to packing on the host by those 4 readers; the GPUs computed
# for about 1 ms.  Here RPN processes per node share the 4 GPUs (RPN/4 per GPU), so RPN readers pack.
#   sbatch -N 1 slurm/33_gpu_ranks.sh            (18 processes per node, the default)
#   sbatch -N 1 --export=ALL,RPN=16 slurm/33_gpu_ranks.sh
# 18 per node divides the 288 regions evenly on 1, 2, 4 and 8 nodes (16, 8, 4 and 2 regions per
# process); 16 would leave 4.5 and 2.25 regions per process on 4 and 8 nodes.
# Writes cap_gpu{RPN}r_E{64,256}_N{N} and paced_gpu{RPN}r_E64_x{0.5,2.0}_N{N} (warm-up now unpaced).
# Charge: nodes x wall hours; about 0.15-0.3 node-hours per node.
set -eo pipefail
source slurm/env.sh
source slurm/msrt_env.sh
N=$SLURM_JOB_NUM_NODES
RPN=${RPN:-18}
P=$((RPN * N))
C=$(( (128 / RPN) / 2 * 2 ))      # logical CPUs per process, whole cores
run() { srun --kill-on-bad-exit=1 -n $P -c $C --cpu-bind=cores --gpus-per-node 4 --gpu-bind=none $MS run $STG \
          --tier memory --device gpu --region-deg 15 --timing-only true --readers $P --warmup 8 --out "$MSRT" "$@"; }
for E in 64 256; do
  NI=200; [ "$E" -ge 256 ] && NI=100
  run --members $E --paced false --instants $NI --tag cap_gpu${RPN}r_E${E}_N$N
done
S=$(python -c "import json;print(json.load(open('$MSRT/cap_gpu${RPN}r_E64_N$N/metrics.json'))['latency']['sustainable_sypd_mean'])")
echo "S* with $RPN processes per node, 64 simulations: $S SYPD"
for f in 0.5 2.0; do
  run --members 64 --paced true --sypd $(python -c "print($S*$f)") --instants 200 --tag paced_gpu${RPN}r_E64_x${f}_N$N
done
