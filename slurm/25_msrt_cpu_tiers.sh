#!/bin/bash
#SBATCH -J msrt_cpu_tiers
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --ntasks-per-node 72
#SBATCH -c 2
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out
# Storage-tier substitution on one CPU node (72 ranks, 16 readers, 15-degree regions): the same monitoring run fed
# from the NetCDF archive, from the staged file on $SCRATCH (page cache dropped first), and
# from reader memory.  Barriers separate waiting for readers from the exchange itself.
# Charge: at most 0.5 node-hours.
set -eo pipefail
source slurm/env.sh
source slurm/msrt_env.sh
run() { srun --kill-on-bad-exit=1 -n 72 -c 2 --cpu-bind=cores $MS run --timing-only true --region-deg 15 --readers 16 --paced false --warmup 4 \
          --profile-barriers true --out "$MSRT" "$@"; }
for E in 16 4; do
  run --source eamv3 $EAM --stream-start-year 2011 --member-offset-days 37 --members $E --instants 120 --tag tier_archive_E$E
  run $STG --tier scratch --members $E --instants 300 --tag tier_scratch_E$E
  run $STG --tier memory --members $E --instants 300 --tag tier_memory_E$E
done
