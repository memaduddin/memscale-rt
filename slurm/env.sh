# Sourced by every job script.  Edit the two lines marked EDIT if needed.
module load conda
# Put the memscale-cpd environment first on PATH (works in batch jobs without "conda activate")
ENV_DIR=$(conda env list | awk '$1=="memscale-cpd"{print $NF}')
if [ -z "$ENV_DIR" ]; then echo "conda environment memscale-cpd not found: run bash slurm/setup_env.sh"; exit 1; fi
export PATH="$ENV_DIR/bin:$PATH"
export BUNDLE=${SLURM_SUBMIT_DIR:-$PWD}                                     # submit jobs from the bundle root
export DATA=/global/cfs/cdirs/m4492/gsharing/e3sm-v3-amip-180x360-gaussian  # EDIT if you copied the data elsewhere
export RUN=$SCRATCH/eamv3_cpd                                               # EDIT: where outputs go
export PYTHONUNBUFFERED=1
mkdir -p "$RUN" "$BUNDLE/logs"
cd "$BUNDLE"
echo "python: $(which python)"
