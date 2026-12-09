#!/bin/bash
#SBATCH -J live_detect
#SBATCH -A ACCOUNT_EDIT_ME_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus 1
#SBATCH -t 00:25:00
#SBATCH -o logs/%x_%j.out
# Live detection on one A100, 2011 stream, 4 simulations, 30-degree regions, calibration from job 22.
# Replaces the detection part of job 23, whose injected shift was silently ignored on real data
# (fixed since).  Three runs over the same year:
#   detect_gpu1_noshift     no shift: the false alarms the live detector raises on its own
#   detect_gpu1_pacific10   +1.0 SD from instant 400 in 0-30N, 210-240E (region 43)
#   detect_gpu1_pacific05   +0.5 SD, same box
# Charge: a quarter of a GPU node for about 15 minutes (about 0.06 node-hours).
set -eo pipefail
source slurm/env.sh
source slurm/msrt_env.sh
GPU1="$STG --tier memory --device gpu --params $PARAMS --out $MSRT --members 4 --paced false --instants 1460 --warmup 0"
$MS run $GPU1 --tag detect_gpu1_noshift
for s in 1.0 0.5; do
  t=$(echo $s | tr -d .)
  $MS run $GPU1 --inject "[{\"start\":400,\"lat\":[0,30],\"lon\":[210,240],\"shift\":$s}]" --tag detect_gpu1_pacific$t
done
python - "$MSRT" <<'PY'
import json, os, sys
for tag in ("detect_gpu1_noshift", "detect_gpu1_pacific10", "detect_gpu1_pacific05"):
    a = json.load(open(os.path.join(sys.argv[1], tag, "alarms.json")))
    first = {}
    for x in sorted(a, key=lambda x: x["instant"]):
        if x["detector"].startswith("regional") and x["instant"] >= 400:
            first.setdefault((x["member"], x["detector"]), x)
    print(tag, "| alarms:", len(a), "| first regional alarm after instant 400 (member, detector, days, region):",
          [(e, d, (x["instant"] - 400) / 4, x["region"]) for (e, d), x in sorted(first.items())])
PY
