#!/bin/bash
#SBATCH --job-name=dinat_modern_prior
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.err
set -euo pipefail

REPO=${DINAT_MODERN_REPO:-/scratch/coop/theret/GraphAttention_modern}
ROOT=${DINAT_MODERN_ROOT:-/scratch/coop/theret/GraphAttention_runs/dinat_modernization}
IMAGE=${DINAT_MODERN_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${DINAT_MODERN_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
PROFILE="$ROOT/qualification/momentum_prior_repartition_v1.json"
MODE=${1:?Use fit or generate}
case "$MODE" in
    fit)
        test -z "${SLURM_ARRAY_TASK_ID:-}"
        ARM=7
        GPU_ARGS=()
        ;;
    generate)
        IDX=${SLURM_ARRAY_TASK_ID:?Submit --array=0-5%2}
        [[ "$IDX" =~ ^[0-5]$ ]]
        ARMS=(2 7)
        EPOCHS=(400 450 475)
        ARM=${ARMS[$((IDX/3))]}
        EPOCH=${EPOCHS[$((IDX%3))]}
        GPU_ARGS=(--nv)
        ;;
    *) echo "Use fit or generate" >&2; exit 2 ;;
esac
RUN="$ROOT/training/dinat_modern_a${ARM}_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50"

cd "$REPO"
test "$(git branch --show-current)" = dinat-modernization
test -z "$(git status --porcelain)"
test -f .git
test -s "$RUN/standardizers.pt"
test -s "$RUN/dataset_split_manifest.json"

source "$REPO/scripts/slurm/dinat_modern_container.sh"
dinat_modern_verify_container_git
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

run_python() {
    singularity exec "${GPU_ARGS[@]}" "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" \
        "$IMAGE" "$PYTHON" -u -m scripts.dinat_modern_prior_repartition "$@"
}
run_python self-test
if [[ "$MODE" == fit ]]; then
    test ! -e "$PROFILE"
    run_python fit --run-dir "$RUN" --profile "$PROFILE"
else
    test -s "$PROFILE"
    test -s "$RUN/$(printf 'epoch_%04d.pt' "$EPOCH")"
    printf 'arm=a%s epoch=%s sha=%s\n' "$ARM" "$EPOCH" "$(git rev-parse HEAD)"
    run_python generate --run-dir "$RUN" --epoch "$EPOCH" --profile "$PROFILE"
fi
