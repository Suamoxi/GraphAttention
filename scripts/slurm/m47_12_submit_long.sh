#!/usr/bin/env bash
# Resume the qualified P1 and A3 checkpoints, never overwrite milestones.
set -euo pipefail
MODE=${1:-all}
case "$MODE" in all|benchmark|train) ;; *) echo "Use all, benchmark or train" >&2; exit 2;; esac
export M47_10_REPO=${M47_10_REPO:-/scratch/coop/theret/GraphAttention}
export M47_10_ROOT=/scratch/coop/theret/GraphAttention_runs/m47_10_relative_periodic
export M47_12_ROOT=/scratch/coop/theret/GraphAttention_runs/m47_12
export M47_12_TRAIN_DIR="$M47_10_ROOT/a3/train_s42"
export M47_LONG_P1_ID=${2:-526110}
[[ "$M47_LONG_P1_ID" =~ ^[0-9]+$ ]]
PART="$M47_12_ROOT/partition_scratch/job_$M47_LONG_P1_ID"
cd "$M47_10_REPO"
test "$(git branch --show-current)" = main
test -z "$(git status --porcelain)"
export M47_LONG_SHA=$(git rev-parse HEAD)
for f in "$M47_12_TRAIN_DIR/epoch_0200.pt" "$M47_12_TRAIN_DIR/last.pt" "$PART/epoch_0100.pt" "$PART/last.pt" "$PART/partition_manifest.json" "$PART/parity.json"; do
    test -s "$f" || { echo "Missing required artifact $f" >&2; exit 2; }
done
mkdir -p "$M47_12_ROOT/long_campaigns" "$M47_12_ROOT/analysis_bundles"
exec 9>"$M47_12_ROOT/long_campaigns/submit.lock"
flock -n 9 || { echo "Another long campaign submission is active" >&2; exit 2; }
pending=$(squeue -h -u "$USER" -n m47_10_a3,m47_10_mesh,m47_10_gpu,m47_12_partition,m47_12_eval,m47_12_long_cpu,m47_12_long_plan,m47_12_long_eval,m47_12_long_collect,m47_12_p1_bench,m47_12_bench_collect -o '%i %j %T')
if [ -n "$pending" ]; then
    printf 'Existing M47 jobs; refusing duplicate or concurrent continuation:\n%s\n' "$pending" >&2
    exit 2
fi
export M47_LONG_DIR=$(mktemp -d "$M47_12_ROOT/long_campaigns/run_XXXXXX")
SUB="$M47_LONG_DIR/submission.txt"
printf 'revision=%s\nrepo=%s\np1_run=%s\nmode=%s\ncampaign=%s\n' "$M47_LONG_SHA" "$M47_10_REPO" "$M47_LONG_P1_ID" "$MODE" "$M47_LONG_DIR" > "$SUB"
submit_id() {
    local id
    id=$(sbatch --parsable "$@") || return 1
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]] || return 2
    printf '%s\n' "$id"
}
record() { printf '%s=%s\n' "$1" "$2" | tee -a "$SUB"; }
BENCH=none
JOBS=()
if [ "$MODE" != train ]; then
    BENCH=$(submit_id scripts/slurm/m47_12_p1_checkpoint_benchmark.slurm "$M47_LONG_P1_ID")
    record benchmark "$BENCH"
    BC=$(submit_id --dependency="afterany:$BENCH" --job-name=m47_12_bench_collect scripts/slurm/m47_12_long_cpu.slurm benchmark_collect --benchmark-id "$BENCH" --job-ids "$BENCH")
    record benchmark_collector "$BC"
    JOBS+=("$BENCH")
fi
if [ "$MODE" = benchmark ]; then
    echo "ZIP directory: $M47_12_ROOT/analysis_bundles/"
    exit 0
fi
export M47_10_REVIEWED_RESUME=1
FULL_DEP=()
PATCH_DEP=()
# Requalify the current clean shared source revision for A3. Old reports
# remain available in the preflight archive.
if [ ! -s "$M47_12_TRAIN_DIR/epoch_0300.pt" ]; then
    archive="$M47_10_ROOT/preflight_archive/$(date -u +%Y%m%dT%H%M%SZ)_a3_300"
    mkdir -p "$archive"
    for f in mesh gpu ready; do
        if [ -f "$M47_10_ROOT/preflight/$f.json" ]; then
            cp -p "$M47_10_ROOT/preflight/$f.json" "$archive/"
        fi
    done
    mesh=$(submit_id scripts/slurm/m47_10_mesh_preflight.slurm)
    record a3_mesh "$mesh"
    gpu=$(submit_id --dependency="afterok:$mesh" --kill-on-invalid-dep=yes scripts/slurm/m47_10_gpu_preflight.slurm)
    record a3_gpu "$gpu"
    JOBS+=("$mesh" "$gpu")
    FULL_DEP=("$gpu")
    for epoch in 250 300; do
        if [ -s "$M47_12_TRAIN_DIR/$(printf 'epoch_%04d.pt' "$epoch")" ]; then
            echo "A3 E$epoch already present; skipping."
            continue
        fi
        id=$(submit_id --dependency="afterok:${FULL_DEP[0]}" --kill-on-invalid-dep=yes scripts/slurm/m47_10_train_a3.slurm "$epoch")
        record "a3_e$epoch" "$id"
        JOBS+=("$id")
        FULL_DEP=("$id")
    done
fi
for epoch in 150 200 250 300; do
    if [ -s "$PART/$(printf 'epoch_%04d.pt' "$epoch")" ]; then
        echo "P1 E$epoch already present; skipping."
        continue
    fi
    ARGS=()
    if ((${#PATCH_DEP[@]})); then ARGS+=(--dependency="afterok:${PATCH_DEP[0]}" --kill-on-invalid-dep=yes); fi
    id=$(submit_id "${ARGS[@]}" scripts/slurm/m47_12_partition_train.slurm "$epoch" "$M47_LONG_P1_ID")
    record "p1_e$epoch" "$id"
    JOBS+=("$id")
    PATCH_DEP=("$id")
done
DEPS=("${FULL_DEP[@]}" "${PATCH_DEP[@]}")
ARGS=()
if ((${#DEPS[@]})); then
    dep=$(IFS=:; echo "${DEPS[*]}")
    ARGS+=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes)
fi
plan=$(submit_id "${ARGS[@]}" --job-name=m47_12_long_plan scripts/slurm/m47_12_long_cpu.slurm plan)
record plan "$plan"
JOBS+=("$plan")
eval=$(submit_id --dependency="afterok:$plan" --kill-on-invalid-dep=yes --array="0-47%${M47_10_EVAL_CONCURRENT:-3}" scripts/slurm/m47_12_long_eval.slurm)
record evaluation "$eval"
JOBS+=("$eval")
dep=$(IFS=:; echo "${JOBS[*]}")
collector=$(submit_id --dependency="afterany:$dep" --job-name=m47_12_long_collect scripts/slurm/m47_12_long_cpu.slurm collect --benchmark-id "$BENCH" --job-ids "${JOBS[@]}")
record collector "$collector"
printf 'Campaign: %s\nZIP directory: %s/analysis_bundles/\n' "$M47_LONG_DIR" "$M47_12_ROOT"
echo "If training is interrupted, wait until this chain is terminal and re-run with train; completed immutable milestones are skipped."
