#!/bin/bash
#SBATCH --job-name=m49_scale
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0-9%2
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.err
set -euo pipefail
REPO=${M49_REPO:-/scratch/coop/theret/GraphAttention}
IMAGE=${M49_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${M49_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
RUNS=/scratch/coop/theret/GraphAttention_runs
ROOT="$RUNS/m49_scalability/benchmarks/${SLURM_ARRAY_JOB_ID:?}"
I=${SLURM_ARRAY_TASK_ID:?}
MODELS=(dinat full dinat full dinat full dinat full dinat dinat)
SIDES=(32 32 40 40 48 48 64 64 96 128)
[[ "$I" =~ ^[0-9]$ ]] || exit 2
MODEL=${MODELS[$I]}
SIDE=${SIDES[$I]}
BACKEND=torch_sparse_triton
[[ "$MODEL" != full ]] || BACKEND=sdpa
cd "$REPO"
[[ "$(git symbolic-ref --short HEAD)" == main && -z "$(git status --porcelain)" ]] || { echo "Use clean main"; exit 2; }
[[ "$(git rev-parse HEAD)" == "${M49_SCALE_SHA:?freeze launch SHA}" ]] || { echo "Revision changed"; exit 2; }
mkdir -p "$ROOT/cache/$I/triton" "$ROOT/cache/$I/inductor" "$ROOT/cache/$I/xdg"
BIND=(-B /home -B /scratch -B /gpfs-calypso/scratch:/gpfs-calypso/scratch)
ARGS=(--nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" --env OMP_NUM_THREADS=4 --env OPENBLAS_NUM_THREADS=4 --env "TRITON_CACHE_DIR=$ROOT/cache/$I/triton" --env "TORCHINDUCTOR_CACHE_DIR=$ROOT/cache/$I/inductor" --env "XDG_CACHE_HOME=$ROOT/cache/$I/xdg")
# Real GPU execution; retain unsuccessful point JSON instead of inventing timings.
singularity exec "${ARGS[@]}" "$IMAGE" "$PYTHON" -m scripts.benchmark_m49_scaling \
    --periodic --model "$MODEL" --backend "$BACKEND" --side "$SIDE" --batch 1 \
    --warmup 5 --repeats 10 --output "$ROOT/${MODEL}_${SIDE}.json"
