#!/bin/bash
# Single-arm qualification -> training -> generations. No A8 jobs.
set -euo pipefail
cd "$(dirname "$0")/../.."
test "$(git branch --show-current)" = dinat-modernization
test -z "$(git status --porcelain)"
export DINAT_MODERN_REPO=$(pwd -P)
export DINAT_A9_SHA=$(git rev-parse HEAD)
export DINAT_MODERN_EPOCHS=250
export DINAT_MODERN_RESUME=0
ROOT="${DINAT_MODERN_ROOT:-/scratch/coop/theret/GraphAttention_runs/dinat_modernization}"
RUN="$ROOT/training/dinat_modern_a9_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
test ! -e "$RUN" || { echo "Existing A9 run; do not overwrite" >&2; exit 2; }
mkdir -p "$ROOT/qualification"
# Persist job IDs in scratch, outside the checkout.
INFO=$(mktemp "$ROOT/qualification/a9_submit_$(date +%Y%m%d_%H%M%S)_XXXXXX.txt")
echo "revision=$DINAT_A9_SHA" | tee "$INFO"
M=$(sbatch --parsable --array=9 scripts/slurm/dinat_modern_memory.slurm)
M="${M%%;*}"
echo "qualification=$M" | tee -a "$INFO"
export DINAT_MODERN_MEMORY_JOB="$M"
T=$(sbatch --parsable --array=9 --dependency="afterok:$M" scripts/slurm/dinat_modern_train.slurm)
T="${T%%;*}"
echo "training_250=$T" | tee -a "$INFO"
export DINAT_MODERN_EPOCHS=500
export DINAT_MODERN_RESUME=1
T2=$(sbatch --parsable --array=9 --dependency="afterok:$T" scripts/slurm/dinat_modern_train.slurm)
T2="${T2%%;*}"
echo "training_500=$T2" | tee -a "$INFO"
E=$(sbatch --parsable --dependency="afterok:$T2" scripts/slurm/dinat_modern_a9_generations.slurm)
E="${E%%;*}"
echo "generation=$E" | tee -a "$INFO"
echo "RUN=$RUN"
echo "JOB_IDS=$INFO"
