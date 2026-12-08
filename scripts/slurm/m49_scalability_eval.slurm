#!/bin/bash
#SBATCH --job-name=m49_scale_eval
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0-3%2
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.err
set -euo pipefail
REPO=${M49_REPO:-/scratch/coop/theret/GraphAttention}
IMAGE=${M49_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${M49_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
RUNS=/scratch/coop/theret/GraphAttention_runs
FULL="$RUNS/m49_periodic_full/training/m49_pfull_rope_fp32_h128_l10_h4_seed42_blocked50"
SPARSE="$RUNS/m49/training/m49_dinat_periodic_relative_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
ROOT="$RUNS/m49_scalability/evaluation"
I=${SLURM_ARRAY_TASK_ID:?}
case "$I" in
    0) RUN="$FULL"; EPOCH=10 ;;
    1) RUN="$FULL"; EPOCH=20 ;;
    2) RUN="$FULL"; EPOCH=40 ;;
    3) RUN="$SPARSE"; EPOCH=300 ;;
    4) RUN="$FULL"; EPOCH=100 ;;
    5) RUN="$FULL"; EPOCH=150 ;;
    6) RUN="$FULL"; EPOCH=250 ;;
    *) exit 2 ;;
esac
cd "$REPO"
[[ "$(git symbolic-ref --short HEAD)" == main && -z "$(git status --porcelain)" ]] || { echo "Use clean main"; exit 2; }
[[ "$(git rev-parse HEAD)" == "${M49_SCALE_SHA:?freeze launch SHA}" ]] || { echo "Revision changed"; exit 2; }
printf -v TAG '%04d' "$EPOCH"
DEST="$RUN/generations/m49_validation_epoch_${TAG}_heun50_seed5678"
test -s "$RUN/epoch_${TAG}.pt"
mkdir -p "$ROOT/locks" "$ROOT/cache/${SLURM_JOB_ID}/triton" "$ROOT/cache/${SLURM_JOB_ID}/inductor" "$ROOT/cache/${SLURM_JOB_ID}/xdg"
exec 9>"$ROOT/locks/${RUN##*/}_${TAG}.lock"
flock -n 9 || { echo "Evaluation already locked"; exit 2; }
if [[ -s "$DEST/physical_metrics.json" ]]; then
    echo "Existing metrics retained: $DEST/physical_metrics.json"
    exit 0
fi
CACHE="$ROOT/cache/${SLURM_JOB_ID}"
BIND=(-B /home -B /scratch -B /gpfs-calypso/scratch:/gpfs-calypso/scratch)
# B=8 matches the archived M49 E300 Full RoPE and sparse Heun-50 evaluations.
singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" \
    --env OMP_NUM_THREADS=4 --env OPENBLAS_NUM_THREADS=4 \
    --env "TRITON_CACHE_DIR=$CACHE/triton" --env "TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor" \
    --env "XDG_CACHE_HOME=$CACHE/xdg" "$IMAGE" "$PYTHON" -u -m scripts.evaluate_m49_generation \
    --run-dir "$RUN" --epoch "$EPOCH" --steps 50 --batch-size 8 --boundary
