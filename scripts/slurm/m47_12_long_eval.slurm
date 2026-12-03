#!/usr/bin/env bash
#SBATCH --job-name=m47_12_long_eval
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
TRAIN=${M47_12_TRAIN_DIR:-/scratch/coop/theret/GraphAttention_runs/m47_10_relative_periodic/a3/train_s42}
ROOT=/scratch/coop/theret/GraphAttention_runs/m47_12
CAMPAIGN=${M47_LONG_DIR:?Missing campaign directory}
PART="$ROOT/partition_scratch/job_${M47_LONG_P1_ID:?Missing P1 ID}"
cd "$REPO"
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "${M47_LONG_SHA:?Missing submitted revision}"
BIND=(-B /home:/home -B /scratch:/scratch)
for mount in /archivenfs /archive2; do
    if [ -d "$mount" ]; then BIND+=(-B "$mount:$mount"); fi
done
ARGS=(--repo "$REPO" --train-dir "$TRAIN" --partition-dir "$PART" --campaign-dir "$CAMPAIGN"
      --archive-root "${M47_10_ARCHIVE_ROOT:-/archivenfs/phlusim/HIT_DNS_COMP}"
      --reference-dir "${M47_10_REFS:-/scratch/coop/theret/GraphAttention_runs/m47_physical_conditions/case_references}")

mkdir -p "$ROOT/triton_cache"
export TRITON_CACHE_DIR="$ROOT/triton_cache"
singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" "$IMAGE" "$PYTHON" -u -m scripts.m47_12_long_campaign "${ARGS[@]}" --phase eval --task-index "$SLURM_ARRAY_TASK_ID"
