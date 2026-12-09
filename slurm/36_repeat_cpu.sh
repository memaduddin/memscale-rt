#!/bin/bash
#SBATCH -J rep_cpu
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 4
#SBATCH --ntasks-per-node 72
#SBATCH -c 2
#SBATCH -t 00:20:00
#SBATCH -o logs/%x_%j.out
# Repeats 2 and 3 of the CPU capacity runs at 64 simulations (same settings as job 26: 72 processes
# and 16 readers per node, memory tier, 15-degree regions).  One 4-node job; each run uses the
# first n nodes of it:  cap_cpu_E64_N{n}_r{r}, n = 1, 2, 4, r = 2, 3.
# Repeat 1 is job 26's cap_cpu_E64_N{n}.
# Charge: 4 nodes x the elapsed time; about 6-10 minutes, so under 0.7 CPU node-hours.
set -eo pipefail
source slurm/env.sh
source slurm/msrt_env.sh
for r in 2 3; do
  for n in 1 2 4; do
    srun --kill-on-bad-exit=1 -N $n -n $((72 * n)) -c 2 --cpu-bind=cores $MS run $STG --tier memory --region-deg 15 \
      --timing-only true --readers $((16 * n)) --warmup 8 --out "$MSRT" \
      --members 64 --paced false --instants 200 --tag cap_cpu_E64_N${n}_r${r}
  done
done
python - "$MSRT" <<'PY'
import json, os, sys
m = sys.argv[1]
S = lambda t: json.load(open(os.path.join(m, t, "metrics.json")))["latency"]["sustainable_sypd_mean"]
for n in (1, 2, 4):
    runs = [f"cap_cpu_E64_N{n}"] + [f"cap_cpu_E64_N{n}_r{r}" for r in (2, 3)]
    print(f"CPU E=64 N={n}: S* =", [round(S(t)) if os.path.exists(os.path.join(m, t, "metrics.json")) else None for t in runs])
PY
