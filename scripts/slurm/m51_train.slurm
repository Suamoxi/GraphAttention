#!/bin/bash
#SBATCH --job-name=m51_train
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-1%2
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.err
set -euo pipefail
REPO=${M49_REPO:-/scratch/coop/theret/GraphAttention}
IMAGE=${M49_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${M49_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
M49=${M49_ROOT:-/scratch/coop/theret/GraphAttention_runs/m49}
ROOT=${M51_ROOT:-/scratch/coop/theret/GraphAttention_runs/m51}
CONTROL="$M49/training/m49_dinat_periodic_relative_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
AUDIT=${M51_GLOBAL_AUDIT:-$M49/global_integrals/524717/audit.json}
INDEX=${SLURM_ARRAY_TASK_ID:-0}
[[ "$INDEX" =~ ^[01]$ ]] || exit 2
VARIANTS=(a b)
NAMES=(m51_a_mean_fluctuation_periodic_h128_l10_h4_b8_a2_seed42_blocked50 m51_b_trigonometric_periodic_h128_l10_h4_b8_a2_seed42_blocked50)
VARIANT=${VARIANTS[$INDEX]}
NAME=${NAMES[$INDEX]}
MODE=${M51_MODE:-start}
EXTRA=()
case "$MODE" in
    start) test ! -e "$ROOT/training/$NAME" || { echo "Run already exists; explicitly resume"; exit 2; };;
    resume) test -s "$ROOT/training/$NAME/last.pt"; EXTRA+=(--resume);;
    *) echo "Invalid M51_MODE"; exit 2;;
esac
cd "$REPO"
[[ "$(git symbolic-ref --short HEAD)" == main && -z "$(git status --porcelain)" ]] || { echo "Use clean main"; exit 2; }
mkdir -p "$ROOT/training"
exec 9>"$ROOT/training/$NAME.lock"
flock -n 9 || { echo "Run locked"; exit 2; }
BIND=(-B /home -B /scratch -B /gpfs-calypso/scratch:/gpfs-calypso/scratch)
test "$(singularity exec "${BIND[@]}" "$IMAGE" git -C "$REPO" rev-parse HEAD)" = "$(git rev-parse HEAD)"
run() { singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" --env OMP_NUM_THREADS=4 --env OPENBLAS_NUM_THREADS=4 "$IMAGE" "$PYTHON" "$@"; }
run -m pytest -q tests/unit/test_m50_projection.py tests/unit/test_m51_flow_matching.py tests/unit/test_flow_matching_generation.py
run -u -m scripts.train_m51 --control-run "$CONTROL" --root "$ROOT" --variant "$VARIANT" --max-epochs "${M51_MAX_EPOCHS:-500}" --audit "$AUDIT" "${EXTRA[@]}"
