#!/bin/bash
# Submit only from a clean dedicated CEDAR checkout. All outputs live on scratch.
set -euo pipefail
cd "$(dirname "$0")/../.."
test "$(git branch --show-current)" = m49-cedar-resolution
test -z "$(git status --porcelain)"
export CEDAR_RES_REPO=$(pwd -P)
export CEDAR_RES_SHA=$(git rev-parse HEAD)
MANIFEST=$(realpath "${1:?Usage: submit_cedar_a9_mixed.sh DATASET_MANIFEST [VERIFICATION_DIR]}")
echo "49d479e33c13c1ee22cdbff279a1b58cac800ce47fa4eb97bd2038f1012fc4cb  $MANIFEST" | sha256sum -c -
ROOT=/scratch/coop/theret/GraphAttention_runs/m49_scalability/cedar_resolution
if [[ $# -ge 2 ]]; then
    EVIDENCE=$(realpath "$2")
else
    mapfile -t MATCHES < <(grep -l '^verification=535331$' "$ROOT"/qualification_*/jobs.txt || true)
    if [[ ${#MATCHES[@]} != 1 ]]; then
        echo "Supply the original verification directory for job 535331 as argument 2" >&2
        exit 2
    fi
    EVIDENCE=$(dirname "${MATCHES[0]}")
fi
OUT=$(mktemp -d "$ROOT/mixed_a9_$(date +%Y%m%d_%H%M%S)_XXXXXX")
mkdir -p "$OUT/logs" "$OUT/evidence"
for f in preflight.json a9_original_tests.txt a9_backend.json a9_partition_n64.json a9_partition_n128.json; do
    cp "$EVIDENCE/$f" "$OUT/evidence/$f"
done
printf '%s\n' "$CEDAR_RES_SHA" > "$OUT/revision.txt"
printf '%s\n' "$MANIFEST" > "$OUT/dataset_manifest_path.txt"
printf '%s\n' "$EVIDENCE" > "$OUT/verification_path.txt"
echo "CAMPAIGN_DIR=$OUT"
P=$(sbatch --parsable --output="$OUT/logs/%x_%j.out" --error="$OUT/logs/%x_%j.err" \
    scripts/slurm/cedar_resolution_preflight.slurm "$MANIFEST" "$OUT")
P="${P%%;*}"
echo "preflight=$P" | tee "$OUT/jobs.txt"
Q=$(sbatch --parsable --dependency="afterok:$P" --output="$OUT/logs/%x_%j.out" --error="$OUT/logs/%x_%j.err" \
    scripts/slurm/cedar_a9_mixed_qualify.slurm "$MANIFEST" "$OUT")
Q="${Q%%;*}"
echo "qualification=$Q" | tee -a "$OUT/jobs.txt"
PREV=$Q
for EPOCH in 100 200 300 400 500; do
    J=$(sbatch --parsable --dependency="afterok:$PREV" --output="$OUT/logs/%x_e${EPOCH}_%A_%a.out" \
        --error="$OUT/logs/%x_e${EPOCH}_%A_%a.err" scripts/slurm/cedar_a9_mixed_train.slurm \
        "$MANIFEST" "$OUT" "$EPOCH")
    PREV="${J%%;*}"
    echo "train_e$EPOCH=$PREV" | tee -a "$OUT/jobs.txt"
done
G=$(sbatch --parsable --dependency="afterok:$PREV" --output="$OUT/logs/%x_%A_%a.out" --error="$OUT/logs/%x_%A_%a.err" \
    scripts/slurm/cedar_a9_mixed_generate.slurm "$MANIFEST" "$OUT")
G="${G%%;*}"
echo "generation=$G" | tee -a "$OUT/jobs.txt"
echo "CAMPAIGN_DIR=$OUT"
