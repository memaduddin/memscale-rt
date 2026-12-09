#!/bin/bash
#SBATCH -J msrt_stage
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH -n 16
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 00:45:00
#SBATCH -o logs/%x_%j.out
# Stage the 2011-2012 stream (2,920 frames) and the 1,460-frame reference pool (2001-2005)
# into flat float32 files on $SCRATCH (about 14.8 GB).  These feed the flash and memory tiers.
# A quarter of a CPU node in the shared QOS: 0.25 node per hour.
set -eo pipefail
source slurm/env.sh
source slurm/msrt_env.sh
mkdir -p "$STAGED"
lfs setstripe -c 8 "$STAGED" 2>/dev/null || true
srun --kill-on-bad-exit=1 -n 16 $MS stage --source eamv3 $EAM --years 2011 2012 --dest "$STAGED"
du -sh "$STAGED"
