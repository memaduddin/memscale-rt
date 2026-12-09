# Sourced after env.sh by the memscale_rt jobs (20-27).
module load cudatoolkit 2>/dev/null || true   # CuPy needs the CUDA runtime on GPU nodes; harmless elsewhere
export MPICH_GPU_SUPPORT_ENABLED=0            # frames move through host memory; mpi4py is built without GPU support
export OMP_NUM_THREADS=1
export MSRT=$RUN/msrt                          # all runtime outputs (one directory per run tag)
export STAGED=$RUN/msrt_stage                  # staged frames on $SCRATCH (flash tier)
export PARAMS=$MSRT/cal30/params.npz           # 30-degree calibration written by 22_msrt_calibrate.sh
EAM="--index $RUN/inventory/index.json --clim $RUN/char_full/climatology.npz --pool-years 2001 2005 --pool 1460"
STG="--source staged --staged $STAGED $EAM --member-offset-days 37"
MS="python -m memscale_rt"
mkdir -p "$MSRT"
