#!/bin/bash
#SBATCH --job-name=dinat_modern_fm_time
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-8%2
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.err
set -euo pipefail

REPO=${DINAT_MODERN_REPO:-/scratch/coop/theret/GraphAttention_modern}
ROOT=${DINAT_MODERN_ROOT:-/scratch/coop/theret/GraphAttention_runs/dinat_modernization}
IMAGE=${DINAT_MODERN_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${DINAT_MODERN_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
IDX=${SLURM_ARRAY_TASK_ID:?Submit array 0-8 with global limit 2}
[[ "$IDX" =~ ^[0-8]$ ]]
ARMS=(0 2 7)
EPOCHS=(400 450 475)
ARM=${ARMS[$((IDX/3))]}
EPOCH=${EPOCHS[$((IDX%3))]}
RUN="$ROOT/training/dinat_modern_a${ARM}_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
DEST="$RUN/generations/$(printf 'm49_validation_epoch_%04d_heun50_seed5678' "$EPOCH")"

cd "$REPO"
test "$(git branch --show-current)" = dinat-modernization
test -z "$(git status --porcelain)"
test -f .git
test -s "$RUN/$(printf 'epoch_%04d.pt' "$EPOCH")"
for f in generated_validation.pt physical_metrics.json summary.json; do
    test -s "$DEST/$f"
done
test ! -e "$DEST/fm_time_audit.json"
test ! -e "$DEST/fm_time_audit.npz"

source "$REPO/scripts/slurm/dinat_modern_container.sh"
dinat_modern_verify_container_git
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
printf 'arm=a%s epoch=%s sha=%s\n' "$ARM" "$EPOCH" "$(git rev-parse HEAD)"

run_python() {
    singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" \
        "$IMAGE" "$PYTHON" -u -m scripts.dinat_modern_fm_time_audit "$@"
}
run_python --self-test
run_python --run-dir "$RUN" --epoch "$EPOCH"
