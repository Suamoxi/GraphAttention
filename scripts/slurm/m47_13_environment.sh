# Source only from an M47.13 Slurm allocation.
IMAGE=${M47_10_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${M47_10_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
BIND=(-B /home:/home -B /scratch:/scratch)
for mount in /archivenfs /archive2; do
    if [[ -d "$mount" ]]; then BIND+=(-B "$mount:$mount"); fi
done
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
export SINGULARITYENV_OMP_NUM_THREADS="$OMP_NUM_THREADS" SINGULARITYENV_OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" SINGULARITYENV_MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONDONTWRITEBYTECODE=1 SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR="$M47_13_CAMPAIGN/triton_cache"
export XDG_CACHE_HOME="$M47_13_CAMPAIGN/cache"
export MPLCONFIGDIR="$M47_13_CAMPAIGN/mpl"
export TMPDIR="$M47_13_CAMPAIGN/tmp_${SLURM_JOB_ID}"
mkdir -p "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TMPDIR"
