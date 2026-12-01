#!/usr/bin/env bash
# Submit matched fixed-epoch validation; anchor first, all six when requested.
set -euo pipefail
REPO=${M47_10_REPO:-/scratch/coop/theret/GraphAttention}
ROOT=${M47_10_ROOT:-/scratch/coop/theret/GraphAttention_runs/m47_10_relative_periodic}
EPOCH=${1:-60}
SCOPE=${2:-anchor}
case "$SCOPE" in
    anchor|all)
        case "$EPOCH" in 60|100) ;; *) echo "Epoch must be 60 or 100" >&2; exit 2;; esac
        ARMS=(a1 a2 a3)
        EPOCHS=("$EPOCH")
        if [ "$SCOPE" = anchor ]; then LAST=2; else LAST=17; fi
        ;;
    a3_progress)
        [ "$EPOCH" = 200 ] || { echo "Use: m47_10_submit_eval.sh 200 a3_progress" >&2; exit 2; }
        ARMS=(a3)
        EPOCHS=(100 150 200)
        LAST=17
        ;;
    *) echo "Scope must be anchor, all or a3_progress" >&2; exit 2;;
esac
cd "$REPO"
test "$(git branch --show-current)" = main
test -z "$(git status --porcelain)"
SHA=$(git rev-parse HEAD)
for arm in "${ARMS[@]}"; do
    for epoch in "${EPOCHS[@]}"; do
        test -s "$ROOT/$arm/train_s42/$(printf 'epoch_%04d.pt' "$epoch")" || {
            echo "Missing immutable $arm epoch $epoch checkpoint" >&2; exit 2;
        }
    done
done
export M47_10_REPO="$REPO" M47_10_ROOT="$ROOT"
mkdir -p "$ROOT/evaluations"
ID=$(sbatch --parsable --array="0-$LAST%${M47_10_EVAL_CONCURRENT:-3}" \
    scripts/slurm/m47_10_evaluate.slurm "$EPOCH" "$SCOPE" "$SHA")
ID=${ID%%;*}
[[ "$ID" =~ ^[0-9]+$ ]]
OUT="$ROOT/evaluations/job_$ID"
mkdir -p "$OUT"
printf '{"job_id":"%s","epoch":%s,"scope":"%s","submitted_revision":"%s"}\n' \
    "$ID" "$EPOCH" "$SCOPE" "$SHA" > "$OUT/submission.json"
printf 'Evaluation array: %s\nOutput: %s\n' "$ID" "$OUT"
COLLECT=$(sbatch --parsable --dependency="afterany:$ID" scripts/slurm/m47_collect_analysis.slurm m47_10 "$ID") || {
    echo "Evaluation submitted; submit collection separately with: sbatch --dependency=afterany:$ID scripts/slurm/m47_collect_analysis.slurm m47_10 $ID" >&2
    exit 1
}
COLLECT=${COLLECT%%;*}
printf 'Collection job: %s (after any evaluation outcome)\nZIP directory: %s/analysis_bundles/\n' "$COLLECT" "$ROOT"
