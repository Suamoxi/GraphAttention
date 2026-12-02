#!/bin/bash
#SBATCH --job-name=dinat_modern_eval
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-6%1
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.err
set -euo pipefail

REPO=${DINAT_MODERN_REPO:-/scratch/coop/theret/GraphAttention_modern}
ROOT=${DINAT_MODERN_ROOT:-/scratch/coop/theret/GraphAttention_runs/dinat_modernization}
IMAGE=${DINAT_MODERN_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${DINAT_MODERN_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
EPOCH=${DINAT_MODERN_EVAL_EPOCH:-25}
STEPS=${DINAT_MODERN_EVAL_STEPS:-50}
IDX=${SLURM_ARRAY_TASK_ID:?Submit with sbatch --array=0-6}
test "$IDX" -ge 0 && test "$IDX" -le 6
case "$STEPS" in 50|100|200) ;; *) echo "Unsupported steps"; exit 2;; esac
[[ "$EPOCH" =~ ^[1-9][0-9]{0,3}$ ]] && (( EPOCH <= 1000 ))
cd "$REPO"
test "$(git branch --show-current)" = dinat-modernization
test -z "$(git status --porcelain)"
test -f .git
RUN="$ROOT/training/dinat_modern_a${IDX}_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
test -s "$RUN/$(printf 'epoch_%04d.pt' "$EPOCH")"
BIND=(-B /scratch:/scratch)
for mount in /archivenfs /archive2 /home; do
    if test -d "$mount"; then BIND+=(-B "$mount:$mount"); fi
done
printf 'arm=a%s epoch=%s sha=%s\n' "$IDX" "$EPOCH" "$(git rev-parse HEAD)"
singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" \
    "$IMAGE" "$PYTHON" -u -m scripts.evaluate_m49_generation \
    --run-dir "$RUN" --epoch "$EPOCH" --steps "$STEPS" --boundary
