#!/usr/bin/env bash
#SBATCH --job-name=m47_12_eval
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-11%3
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.err
set -euo pipefail
REPO=${M47_10_REPO:-/scratch/coop/theret/GraphAttention}
IMAGE=${M47_10_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${M47_10_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
TRAIN=${M47_12_TRAIN_DIR:-/scratch/coop/theret/GraphAttention_runs/m47_10_relative_periodic/a3/train_s42}
ROOT=${M47_12_ROOT:-/scratch/coop/theret/GraphAttention_runs/m47_12}
RUN_ID=${1:?Partition run ID required}
[[ "$RUN_ID" =~ ^[0-9]+$ ]]
PART="$ROOT/partition_scratch/job_$RUN_ID"
INDEX=$SLURM_ARRAY_TASK_ID
CASES=(Re54/Ma0.2 Re54/Ma0.05 Re54/Ma0.3 Re94/Ma0.05 Re94/Ma0.2 Re94/Ma0.3)
CASE=${CASES[$((INDEX%6))]}
MODE=full
ARGS=()
if ((INDEX>=6)); then
    MODE=patch
    ARGS+=(--partition-dir "$PART")
fi
OUT="$PART/evaluations/job_$SLURM_ARRAY_JOB_ID/$MODE/${CASE//\//_}"
cd "$REPO"
test -z "$(git status --porcelain)"
test -s "$PART/epoch_0100.pt"
test -s "$TRAIN/epoch_0100.pt"
mkdir -p "$ROOT/triton_cache"
export TRITON_CACHE_DIR="$ROOT/triton_cache"
BIND=(-B /home:/home -B /scratch:/scratch)
for mount in /archivenfs /archive2; do
    if [ -d "$mount" ]; then BIND+=(-B "$mount:$mount"); fi
done
singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" "$IMAGE" "$PYTHON" \
    -u -m scripts.m47_10_evaluate --arm a3 --case "$CASE" --epoch 100 \
    --repo "$REPO" --train-dir "$TRAIN" \
    --archive-root "${M47_10_ARCHIVE_ROOT:-/archivenfs/phlusim/HIT_DNS_COMP}" \
    --reference-dir "${M47_10_REFS:-/scratch/coop/theret/GraphAttention_runs/m47_physical_conditions/case_references}" \
    --samples 4 --steps 50 --output-dir "$OUT" --store-fields "${ARGS[@]}"
