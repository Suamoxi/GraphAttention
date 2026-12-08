#!/bin/bash
# Login-only orchestration; no Python or data reading beyond manifest hash.
set -euo pipefail
cd "$(dirname "$0")/../.."
test "$(git branch --show-current)" = m49-cedar-resolution
test -z "$(git status --porcelain)"
export CEDAR_RES_REPO=$(pwd -P)
export CEDAR_RES_SHA=$(git rev-parse HEAD)
MANIFEST=$(realpath "${1:?Usage: submit_cedar_resolution_qualification.sh DATASET_MANIFEST}")
echo "49d479e33c13c1ee22cdbff279a1b58cac800ce47fa4eb97bd2038f1012fc4cb  $MANIFEST" | sha256sum -c -
ROOT=/scratch/coop/theret/GraphAttention_runs/m49_scalability/cedar_resolution
mkdir -p "$ROOT"
OUT=$(mktemp -d "$ROOT/qualification_$(date +%Y%m%d_%H%M%S)_XXXXXX")
mkdir -p "$OUT/logs"
printf '%s\n' "$CEDAR_RES_SHA" > "$OUT/revision.txt"
printf '%s\n' "$MANIFEST" > "$OUT/dataset_manifest_path.txt"
P=$(sbatch --parsable --output="$OUT/logs/%x_%j.out" --error="$OUT/logs/%x_%j.err" \
    scripts/slurm/cedar_resolution_preflight.slurm "$MANIFEST" "$OUT")
P="${P%%;*}"
echo "preflight=$P" | tee "$OUT/jobs.txt"
Q=$(sbatch --parsable --dependency="afterok:$P" --output="$OUT/logs/%x_%A_%a.out" \
    --error="$OUT/logs/%x_%A_%a.err" scripts/slurm/cedar_resolution_qualify.slurm "$MANIFEST" "$OUT")
Q="${Q%%;*}"
echo "qualification=$Q" | tee -a "$OUT/jobs.txt"
echo "QUAL_DIR=$OUT"
