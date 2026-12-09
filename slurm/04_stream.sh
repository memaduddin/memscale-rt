#!/bin/bash
#SBATCH -J memscale_stream
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 04:00:00
#SBATCH -o logs/%x_%j.out
# Real-time measurements on one node: (1) the model predicts the single-node limit,
# (2) stream_bench runs bracket that limit, (3) the model is compared with measurement.
set -eo pipefail
source slurm/env.sh
export OMP_NUM_THREADS=1
W=$RUN/workload
mkdir -p "$W"
python workload_model.py --node "$RUN/node.json" --storage "$RUN/storage/storage.json" --out "$W" \
  --emit-sweep "$W/sweep.sh" --bench "python $BUNDLE/stream_bench.py" --sweep-sypd 100 1000
cd "$RUN"
bash "$W/sweep.sh" 2>&1 | tee "$W/sweep.log"
# real data: regional detector reading EAMv3 frames from CFS with the real climatology and EOFs
C=$RUN/char_full
for E in 1 8 32; do
  python "$BUNDLE/stream_bench.py" --detector regional --source netcdf --index "$RUN/inventory/index.json" \
    --clim "$C/climatology.npz" --eofs "$C/eofs.npz" --members $E --procs $E --sypd 100 --instants 200 \
    --out stream_sweep --tag real_regional_S100_E$E
done
cd "$BUNDLE"
python workload_model.py --node "$RUN/node.json" --storage "$RUN/storage/storage.json" \
  --stream-dir "$RUN/stream_sweep" --compare "$RUN/stream_sweep" --out "$W"
