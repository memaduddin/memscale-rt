#!/bin/bash
#SBATCH -J rep_gpu
#SBATCH -A ACCOUNT_EDIT_ME_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 8
#SBATCH -t 00:25:00
#SBATCH -o logs/%x_%j.out
# Repeats 2 and 3 of the GPU capacity runs (18 processes per node, as in job 33), so each point of
# the capacity figure rests on three runs.  One 8-node job; each run uses the first n nodes of it:
#   cap_gpu18r_E64_N{n}_r{r} and cap_gpu18r_E256_N{n}_r{r}, n = 1, 2, 4, 8, r = 2, 3
# Repeat 1 is job 33's cap_gpu18r_E{64,256}_N{n}.  Unpaced, timing only, same settings as job 33.
# Charge: 8 nodes x the elapsed time; about 12-15 minutes, so about 2 GPU node-hours.
set -eo pipefail
source slurm/env.sh
source slurm/msrt_env.sh
RPN=18
C=$(( (128 / RPN) / 2 * 2 ))      # logical CPUs per process, whole cores (6), as in job 33
for r in 2 3; do
  for n in 1 2 4 8; do
    P=$((RPN * n))
    for E in 64 256; do
      NI=200; [ "$E" -ge 256 ] && NI=100
      srun --kill-on-bad-exit=1 -N $n -n $P -c $C --cpu-bind=cores --gpus-per-node 4 --gpu-bind=none \
        $MS run $STG --tier memory --device gpu --region-deg 15 --timing-only true --readers $P --warmup 8 \
        --out "$MSRT" --members $E --paced false --instants $NI --tag cap_gpu${RPN}r_E${E}_N${n}_r${r}
    done
  done
done
python - "$MSRT" <<'PY'
import json, os, sys
m = sys.argv[1]
S = lambda t: json.load(open(os.path.join(m, t, "metrics.json")))["latency"]["sustainable_sypd_mean"]
for E in (64, 256):
    for n in (1, 2, 4, 8):
        runs = [f"cap_gpu18r_E{E}_N{n}"] + [f"cap_gpu18r_E{E}_N{n}_r{r}" for r in (2, 3)]
        print(f"GPU E={E} N={n}: S* =", [round(S(t)) if os.path.exists(os.path.join(m, t, "metrics.json")) else None for t in runs])
PY
