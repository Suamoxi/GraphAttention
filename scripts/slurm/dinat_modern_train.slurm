#!/bin/bash
#SBATCH --job-name=dinat_modern_train
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --array=0-7%1
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.err
set -euo pipefail

REPO=${DINAT_MODERN_REPO:-/scratch/coop/theret/GraphAttention_modern}
ROOT=${DINAT_MODERN_ROOT:-/scratch/coop/theret/GraphAttention_runs/dinat_modernization}
REF=${DINAT_MODERN_REFERENCE_RUN:-/scratch/coop/theret/GraphAttention_runs/m49/training/m49_dinat_periodic_relative_fp32_h128_l10_h4_b8_a2_seed42_blocked50}
IMAGE=${DINAT_MODERN_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${DINAT_MODERN_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
EPOCHS=${DINAT_MODERN_EPOCHS:-25}
RESUME=${DINAT_MODERN_RESUME:-0}
[[ "$RESUME" =~ ^[01]$ ]]
IDX=${SLURM_ARRAY_TASK_ID:?Submit with sbatch --array=0-7 or --array=9}
MEMORY_JOB=${DINAT_MODERN_MEMORY_JOB:?Specify the completed memory qualification array job ID}
[[ "$IDX" =~ ^[0-79]$ && "$MEMORY_JOB" =~ ^[0-9]+$ ]]
[[ "$EPOCHS" =~ ^[1-9][0-9]{0,3}$ ]] && (( EPOCHS <= 1000 ))
cd "$REPO"
test "$(git branch --show-current)" = dinat-modernization
test -z "$(git status --porcelain)"
if [[ "$IDX" == 9 ]]; then
    test "$(git rev-parse HEAD)" = "${DINAT_A9_SHA:?freeze A9 revision}"
fi
test -f .git
test -e "$IMAGE"
test -x "$PYTHON"
REPORT="$ROOT/qualification/memory_${MEMORY_JOB}_a${IDX}.json"
test -s "$REPORT" || { echo "Missing qualification: $REPORT" >&2; exit 2; }
ARM="a$IDX"
RUN_NAME="dinat_modern_${ARM}_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
TRAIN_ROOT="$ROOT/training"
RUN="$TRAIN_ROOT/$RUN_NAME"
mkdir -p "$TRAIN_ROOT"
exec 9>"$TRAIN_ROOT/$RUN_NAME.lock"
flock -n 9 || { echo "Run already has a writer"; exit 2; }
RESUME_ARGS=()
if [[ "$RESUME" == 1 ]]; then
    [[ "$IDX" == 9 ]]
    test -s "$RUN/last.pt"
    RESUME_ARGS=(--resume)
else
    test ! -e "$RUN" || { echo "Existing run: $RUN. Refusing overwrite" >&2; exit 2; }
fi
source "$REPO/scripts/slurm/dinat_modern_container.sh"
dinat_modern_verify_container_git
printf 'arm=%s sha=%s run=%s qualification=%s\n' "$ARM" "$(git rev-parse HEAD)" "$RUN" "$REPORT"
singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" --env OMP_NUM_THREADS=4 \
    "$IMAGE" "$PYTHON" -u -m scripts.dinat_modern_campaign train \
    --arm "$ARM" --reference-run "$REF" --qualification-report "$REPORT" \
    --output-root "$TRAIN_ROOT" --epochs "$EPOCHS" "${RESUME_ARGS[@]}"
test -s "$RUN/$(printf 'epoch_%04d.pt' "$EPOCHS")"
for name in last.pt best.pt history.csv summary.json resolved_config.yaml standardizers.pt dataset_split_manifest.json; do
    test -s "$RUN/$name"
done
printf 'completed_arm=%s checkpoint=%s\n' "$ARM" "$RUN/last.pt"
