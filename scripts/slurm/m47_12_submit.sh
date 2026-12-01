#!/usr/bin/env bash
# Optional runtime probe + two scratch-training stages -> matched generation -> ZIP.
set -euo pipefail
MODE=${1:-both}
[[ "$MODE" == both || "$MODE" == partition ]] || { echo "Use both or partition" >&2; exit 2; }
REPO=${M47_10_REPO:-/scratch/coop/theret/GraphAttention}
TRAIN=${M47_12_TRAIN_DIR:-/scratch/coop/theret/GraphAttention_runs/m47_10_relative_periodic/a3/train_s42}
ROOT=${M47_12_ROOT:-/scratch/coop/theret/GraphAttention_runs/m47_12}
cd "$REPO"
test "$(git branch --show-current)" = main
test -z "$(git status --porcelain)"
test -s "$TRAIN/epoch_0100.pt"
test -s "$TRAIN/epoch_0050.pt"
test -s "$TRAIN/run_signature.json"
export M47_10_REPO="$REPO" M47_12_TRAIN_DIR="$TRAIN" M47_12_ROOT="$ROOT"
export M47_12_EPOCH=100
mkdir -p "$ROOT/submissions"
exec 9>"$ROOT/submissions/submit.lock"
flock -n 9 || { echo "Concurrent M47.12 submission" >&2; exit 2; }
JOB_NAMES=m47_12_partition,m47_12_eval
if [[ "$MODE" == both ]]; then
    JOB_NAMES="$JOB_NAMES,m47_12_runtime"
fi
pending=$(squeue -h -u "$USER" -n "$JOB_NAMES" -o '%i %j %T')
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
RUNTIME=none
DEPS=()
if [[ "$MODE" == both ]]; then
    RUNTIME=$(submit_id scripts/slurm/m47_12_runtime_benchmark.slurm)
    DEPS+=("$RUNTIME")
    echo "Runtime benchmark: $RUNTIME"
fi
TRAIN_ID=$(submit_id scripts/slurm/m47_12_partition_train.slurm 50)
echo "Scratch partition E0->E50: $TRAIN_ID"
SECOND=$(submit_id --dependency="afterok:$TRAIN_ID" --kill-on-invalid-dep=yes \
    scripts/slurm/m47_12_partition_train.slurm 100 "$TRAIN_ID")
echo "Scratch partition E50->E100: $SECOND"
EVAL=$(submit_id --dependency="afterok:$SECOND" --kill-on-invalid-dep=yes \
    scripts/slurm/m47_12_partition_eval.slurm "$TRAIN_ID")
echo "Matched full-mesh generation array: $EVAL"
DEPS+=("$TRAIN_ID" "$SECOND" "$EVAL")
dependency=$(IFS=:; echo "${DEPS[*]}")
COLLECT=$(submit_id --dependency="afterany:$dependency" \
    scripts/slurm/m47_12_collect.slurm "$RUNTIME" "$TRAIN_ID" "$EVAL" --training-resume-jobs "$SECOND")
echo "Collection job: $COLLECT"
printf 'revision=%s\nrepo=%s\nruntime=%s\npartition=%s\npartition_e100=%s\nevaluation=%s\ncollector=%s\n' \
    "$(git rev-parse HEAD)" "$REPO" "$RUNTIME" "$TRAIN_ID" "$SECOND" "$EVAL" "$COLLECT" \
    > "$ROOT/submissions/job_$TRAIN_ID.txt"
echo "ZIP directory: $ROOT/analysis_bundles/"
