#!/bin/bash
#SBATCH -J spark_cpu
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 00:28:00
#SBATCH -o logs/%x_%j.out
# Spark baseline (MemScale's Spark design) on the same workload as 26_msrt_cpu_scaling.sh:
# 72 tasks per node, 15-degree regions, 64 simulations, staged snapshots in memory, timing-only.
# One Spark job per KCUSUM update; partition state kept in node memory (/dev/shm).
# Submit once per node count:  sbatch -N 1 slurm/30_spark_cpu.sh;  -N 2;  -N 4.
#   1 node:  Spark local mode (local[72]).
#   2+ nodes: a Spark standalone cluster started inside the job (master on the first node,
#             one worker with 72 cores per node).
# Writes $MSRT/spark_cpu_E64_N{N}/metrics.json in the runtime's format.
# Needs 21_msrt_stage.sh and setup_spark.sh.  Charge: at most 0.47 node-hours per node.
set -eo pipefail
source slurm/env.sh
source slurm/msrt_env.sh
source slurm/spark_env.sh
N=$SLURM_JOB_NUM_NODES
P=$((72 * N))
ARGS="$STG --region-deg 15 --timing-only true --paced false --warmup 8 --instants 200 --members 64 \
      --out $MSRT --tag spark_cpu_E64_N$N"
if [ "$N" -eq 1 ]; then
  python -m memscale_rt spark --spark-master "local[$P]" --partitions $P --driver-memory 64g $ARGS
else
  MASTER=$(hostname)
  "$SPARK_HOME/bin/spark-class" org.apache.spark.deploy.master.Master --host "$MASTER" --port 7077 \
      --webui-port 8080 > "$SPARK_LOG_DIR/master.log" 2>&1 &
  MPID=$!
  sleep 20
  srun --overlap -N $N --ntasks-per-node 1 -c 256 bash -c "mkdir -p $SPARK_LOCAL_DIRS; exec \
      $SPARK_HOME/bin/spark-class org.apache.spark.deploy.worker.Worker spark://$MASTER:7077 \
      --cores 72 --memory 64g --work-dir $SPARK_WORKER_DIR" > "$SPARK_LOG_DIR/workers.log" 2>&1 &
  WPID=$!
  sleep 45
  python -m memscale_rt spark --spark-master "spark://$MASTER:7077" --partitions $P --driver-memory 64g $ARGS || true
  kill $WPID $MPID 2>/dev/null || true
fi
python - "$MSRT/spark_cpu_E64_N$N/metrics.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
print("Spark S* (SYPD):", round(m["latency"]["sustainable_sypd_mean"], 2), "| stages:", m["latency"]["stage_mean_s"],
      "| state rebuilds:", m["spark"].get("state_rebuilds"))
PY
