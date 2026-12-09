#!/bin/bash
#SBATCH -J rep_spark
#SBATCH -A ACCOUNT_EDIT_ME
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 00:29:00
#SBATCH -o logs/%x_%j.out
# Repeats 2 and 3 of the Spark capacity run (same settings as job 30).  Submit once per node count:
#   sbatch -N 1 slurm/37_repeat_spark.sh;  sbatch -N 2 ...;  sbatch -N 4 ...
# Writes spark_cpu_E64_N{N}_r2 and spark_cpu_E64_N{N}_r3.  Repeat 1 is job 30's spark_cpu_E64_N{N}.
#   1 node:  Spark local mode (local[72]).
#   2+ nodes: one Spark standalone cluster started inside the job and used for both repeats.
# Charge: about 15 minutes per node (1 node) or 12 minutes per node (2 and 4 nodes).
set -eo pipefail
source slurm/env.sh
source slurm/msrt_env.sh
source slurm/spark_env.sh
N=$SLURM_JOB_NUM_NODES
P=$((72 * N))
args() { echo "$STG --region-deg 15 --timing-only true --paced false --warmup 8 --instants 200 --members 64 \
      --out $MSRT --tag spark_cpu_E64_N${N}_r$1"; }
if [ "$N" -eq 1 ]; then
  for r in 2 3; do
    python -m memscale_rt spark --spark-master "local[$P]" --partitions $P --driver-memory 64g $(args $r)
  done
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
  for r in 2 3; do
    python -m memscale_rt spark --spark-master "spark://$MASTER:7077" --partitions $P --driver-memory 64g $(args $r) || true
  done
  kill $WPID $MPID 2>/dev/null || true
fi
python - "$MSRT" "$N" <<'PY'
import json, os, sys
m, n = sys.argv[1], sys.argv[2]
S = lambda t: json.load(open(os.path.join(m, t, "metrics.json")))["latency"]["sustainable_sypd_mean"]
runs = [f"spark_cpu_E64_N{n}"] + [f"spark_cpu_E64_N{n}_r{r}" for r in (2, 3)]
print(f"Spark E=64 N={n}: S* =", [round(S(t), 1) if os.path.exists(os.path.join(m, t, "metrics.json")) else None for t in runs])
PY
