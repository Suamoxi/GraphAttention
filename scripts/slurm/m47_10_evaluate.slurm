#!/usr/bin/env bash
#SBATCH --job-name=m47_10_eval
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.err
set -euo pipefail
REPO=${M47_10_REPO:-/scratch/coop/theret/GraphAttention}
IMAGE=${M47_10_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${M47_10_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
ROOT=${M47_10_ROOT:-/scratch/coop/theret/GraphAttention_runs/m47_10_relative_periodic}
DATA=${M47_10_ARCHIVE_ROOT:-/archivenfs/phlusim/HIT_DNS_COMP}
REFS=${M47_10_REFS:-/scratch/coop/theret/GraphAttention_runs/m47_physical_conditions/case_references}
EPOCH=${1:?Missing epoch}
SCOPE=${2:?Missing scope}
SHA=${3:?Missing submitted revision}
case "$SCOPE" in
    anchor) CASES=("Re54/Ma0.2");;
    all|a3_progress) CASES=("Re54/Ma0.2" "Re54/Ma0.05" "Re54/Ma0.3" "Re94/Ma0.05" "Re94/Ma0.2" "Re94/Ma0.3");;
    *) exit 2;;
esac
ARMS=(a1 a2 a3)
N=${#CASES[@]}
CASE=${CASES[$((SLURM_ARRAY_TASK_ID % N))]}
if [ "$SCOPE" = a3_progress ]; then
    EPOCHS=(100 150 200)
    EPOCH=${EPOCHS[$((SLURM_ARRAY_TASK_ID / N))]}
    ARM=a3
    OUT="$ROOT/evaluations/job_$SLURM_ARRAY_JOB_ID/e$(printf '%04d' "$EPOCH")/$ARM/${CASE//\//_}"
else
    ARM=${ARMS[$((SLURM_ARRAY_TASK_ID / N))]}
    OUT="$ROOT/evaluations/job_$SLURM_ARRAY_JOB_ID/$ARM/${CASE//\//_}"
fi
TRAIN="$ROOT/$ARM/train_s42"
cd "$REPO"
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "$SHA"
test -s "$TRAIN/$(printf 'epoch_%04d.pt' "$EPOCH")"
mkdir -p "$(dirname "$OUT")"
export TRITON_CACHE_DIR="$ROOT/evaluations/triton_cache"
mkdir -p "$TRITON_CACHE_DIR"
BIND=(-B /home:/home -B /scratch:/scratch)
for mount in /archivenfs /archive2; do
    if [ -d "$mount" ]; then BIND+=(-B "$mount:$mount"); fi
done
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" "$IMAGE" "$PYTHON" -m pytest -q \
    tests/unit/test_m47_10_evaluation.py tests/unit/test_m47_9b_boundary_metrics.py \
    tests/unit/test_m47_10_variants.py
ARGS=()
if [ "${M47_10_STORE_FIELDS:-1}" = 1 ]; then ARGS+=(--store-fields); fi
singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" "$IMAGE" "$PYTHON" -u -m scripts.m47_10_evaluate \
    --arm "$ARM" --case "$CASE" --epoch "$EPOCH" --train-dir "$TRAIN" \
    --output-dir "$OUT" --repo "$REPO" --archive-root "$DATA" --reference-dir "$REFS" \
    --samples 4 --steps 50 "${ARGS[@]}"
test -s "$OUT/result.json"
