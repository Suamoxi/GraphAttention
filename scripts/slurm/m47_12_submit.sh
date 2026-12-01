#!/usr/bin/env bash
# Independent runtime probe + partition continuation -> matched generation -> ZIP.
set -euo pipefail
REPO=${M47_10_REPO:-/scratch/coop/theret/GraphAttention}
TRAIN=${M47_12_TRAIN_DIR:-/scratch/coop/theret/GraphAttention_runs/m47_10_relative_periodic/a3/train_s42}
ROOT=${M47_12_ROOT:-/scratch/coop/theret/GraphAttention_runs/m47_12}
cd "$REPO"
test "$(git branch --show-current)" = main
test -z "$(git status --porcelain)"
test -s "$TRAIN/epoch_0100.pt"
test -s "$TRAIN/epoch_0120.pt"
test -s "$TRAIN/run_signature.json"
export M47_10_REPO="$REPO" M47_12_TRAIN_DIR="$TRAIN" M47_12_ROOT="$ROOT"
export M47_12_EPOCH=100
mkdir -p "$ROOT/submissions"
exec 9>"$ROOT/submissions/submit.lock"
flock -n 9 || { echo "Concurrent M47.12 submission" >&2; exit 2; }
pending=$(squeue -h -u "$USER" -n m47_12_runtime,m47_12_partition,m47_12_eval -o '%i %j %T')
if [ -n "$pending" ]; then
    printf 'Existing M47.12 jobs; refusing duplicate submission:\n%s\n' "$pending" >&2
    exit 2
fi
submit_id() {
    local id
    id=$(sbatch --parsable "$@") || return 1
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]]
    printf '%s\n' "$id"
}
RUNTIME=$(submit_id scripts/slurm/m47_12_runtime_benchmark.slurm)
echo "Runtime benchmark: $RUNTIME"
TRAIN_ID=$(submit_id scripts/slurm/m47_12_partition_train.slurm)
echo "Partition continuation: $TRAIN_ID"
EVAL=$(submit_id --dependency="afterok:$TRAIN_ID" --kill-on-invalid-dep=yes \
    scripts/slurm/m47_12_partition_eval.slurm "$TRAIN_ID")
echo "Matched full-mesh generation array: $EVAL"
COLLECT=$(submit_id --dependency="afterany:$RUNTIME:$TRAIN_ID:$EVAL" \
    scripts/slurm/m47_12_collect.slurm "$RUNTIME" "$TRAIN_ID" "$EVAL")
echo "Collection job: $COLLECT"
printf 'revision=%s\nrepo=%s\nruntime=%s\npartition=%s\nevaluation=%s\ncollector=%s\n' \
    "$(git rev-parse HEAD)" "$REPO" "$RUNTIME" "$TRAIN_ID" "$EVAL" "$COLLECT" \
    > "$ROOT/submissions/job_$TRAIN_ID.txt"
echo "ZIP directory: $ROOT/analysis_bundles/"
