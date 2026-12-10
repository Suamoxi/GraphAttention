#!/bin/bash
# Login-only orchestration. No training or checkpoint modification.
set -euo pipefail
cd "$(dirname "$0")/../.."
test "$(git branch --show-current)" = m49-cedar-resolution
test -z "$(git status --porcelain)"
SOURCE_SHA=22cdfbe9510de669873c132acc92b3c2d73c02cf
export CEDAR_RES_REPO=$(pwd -P)
export CEDAR_RES_SHA=$(git rev-parse HEAD)
# Only new diagnostic files may differ from the qualified training revision.
while IFS= read -r p; do
    case "$p" in
      scripts/cedar_a9_trajectory.py|scripts/cedar_a9_trajectory_metrics.py|scripts/slurm/cedar_a9_trajectory.slurm|scripts/slurm/cedar_a9_trajectory_preflight.slurm|scripts/slurm/submit_cedar_a9_trajectory.sh|scripts/collect_cedar_a9_trajectory.sh|tests/unit/test_cedar_a9_trajectory.py) ;;
      *) echo "Unexpected source revision change: $p" >&2; exit 2 ;;
    esac
done < <(git diff --name-only "$SOURCE_SHA" HEAD)
BASE=/scratch/coop/theret/GraphAttention_runs/m49_scalability/cedar_resolution
CAMPAIGN=$(realpath "${1:-$BASE/mixed_a9_20261209_150404_7GhbCq}")
test "$(cat "$CAMPAIGN/revision.txt")" = "$SOURCE_SHA"
MANIFEST=$(realpath "$(cat "$CAMPAIGN/dataset_manifest_path.txt")")
echo "49d479e33c13c1ee22cdbff279a1b58cac800ce47fa4eb97bd2038f1012fc4cb  $MANIFEST" | sha256sum -c -
OUT=$(mktemp -d "$BASE/a9_trajectory_$(date +%Y%m%d_%H%M%S)_XXXXXX")
mkdir -p "$OUT/logs"
printf '%s\n' "$CEDAR_RES_SHA" > "$OUT/revision.txt"
printf '%s\n' "$CAMPAIGN" > "$OUT/source_campaign.txt"
printf '%s\n' "$MANIFEST" > "$OUT/dataset_manifest_path.txt"
P=$(sbatch --parsable --output="$OUT/logs/%x_%j.out" --error="$OUT/logs/%x_%j.err" \
    scripts/slurm/cedar_a9_trajectory_preflight.slurm "$MANIFEST" "$OUT")
P="${P%%;*}"
echo "preflight=$P" | tee "$OUT/jobs.txt"
Q=$(sbatch --parsable --dependency="afterok:$P" --output="$OUT/logs/%x_%A_%a.out" \
    --error="$OUT/logs/%x_%A_%a.err" scripts/slurm/cedar_a9_trajectory.slurm "$MANIFEST" "$OUT" "$CAMPAIGN")
Q="${Q%%;*}"
echo "trajectory=$Q" | tee -a "$OUT/jobs.txt"
echo "DIAG_DIR=$OUT"
