# Sourced by 30_spark_cpu.sh after env.sh and msrt_env.sh.
export JAVA_HOME="$ENV_DIR"
export SPARK_HOME=$(python -c 'import os, pyspark; print(os.path.dirname(pyspark.__file__))')
export PYSPARK_PYTHON=$(which python)
export PYSPARK_DRIVER_PYTHON=$(which python)
export SPARK_LOCAL_DIRS=${TMPDIR:-/tmp}/spark_$SLURM_JOB_ID
export SPARK_WORKER_DIR=$SCRATCH/spark_work_$SLURM_JOB_ID
export SPARK_LOG_DIR=$BUNDLE/logs/spark_$SLURM_JOB_ID
export PYTHONPATH=$BUNDLE${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$SPARK_LOCAL_DIRS" "$SPARK_WORKER_DIR" "$SPARK_LOG_DIR"
