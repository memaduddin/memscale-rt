#!/bin/bash
#SBATCH -J eamv3_inventory
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out
# Step 0 (minutes): headers, time axes, layers, variable names, read probe.
set -eo pipefail
source slurm/env.sh
status=0
python inventory.py --root "$DATA" --out "$RUN/inventory" || status=$?
cp "$RUN/inventory/inventory.txt" "$RUN/inventory/inventory.json" "$RUN/inventory/inventory_header.txt" logs/ 2>/dev/null || true
echo "inventory exit status: $status   (report copied to logs/inventory.txt)"
exit $status
