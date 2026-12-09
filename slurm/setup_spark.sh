#!/bin/bash
# Run once on a login node, after setup_env.sh:  bash slurm/setup_spark.sh
# Installs Java 17 (conda-forge) and PySpark 4.0 into the memscale-cpd environment, so the
# Spark baseline needs no system Spark or Java module.
set -e
module load conda
ENV_DIR=$(conda env list | awk '$1=="memscale-cpd"{print $NF}')
if [ -z "$ENV_DIR" ]; then echo "run bash slurm/setup_env.sh first"; exit 1; fi
conda install -y -p "$ENV_DIR" -c conda-forge "openjdk=17"
"$ENV_DIR/bin/pip" install "pyspark==4.0.1"
export JAVA_HOME="$ENV_DIR"
"$ENV_DIR/bin/java" -version
"$ENV_DIR/bin/python" -c "import pyspark; print('pyspark', pyspark.__version__)"
echo "next: sbatch slurm/30_spark_cpu.sh  (after 21_msrt_stage.sh)"
