#!/bin/bash
#SBATCH --job-name=m51_eval
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-5%2
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.err
set -euo pipefail
REPO=${M49_REPO:-/scratch/coop/theret/GraphAttention}
IMAGE=${M49_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${M49_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
ROOT=${M51_ROOT:-/scratch/coop/theret/GraphAttention_runs/m51}
INDEX=${SLURM_ARRAY_TASK_ID:-0}
[[ "$INDEX" =~ ^[0-5]$ ]] || exit 2
NAMES=(m51_a_mean_fluctuation_periodic_h128_l10_h4_b8_a2_seed42_blocked50 m51_b_trigonometric_periodic_h128_l10_h4_b8_a2_seed42_blocked50)
EPOCHS=(100 250 500)
RUN="$ROOT/training/${NAMES[$((INDEX/3))]}"
EPOCH=${M51_EVAL_EPOCH:-${EPOCHS[$((INDEX%3))]}}
cd "$REPO"
test -z "$(git status --porcelain)" || { echo "Dirty checkout"; exit 2; }
BIND=(-B /home -B /scratch -B /gpfs-calypso/scratch:/gpfs-calypso/scratch)
test "$(singularity exec "${BIND[@]}" "$IMAGE" git -C "$REPO" rev-parse HEAD)" = "$(git rev-parse HEAD)"
run() { singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" --env OMP_NUM_THREADS=4 --env OPENBLAS_NUM_THREADS=4 "$IMAGE" "$PYTHON" "$@"; }
run -m pytest -q tests/unit/test_m51_flow_matching.py
run -u -m scripts.evaluate_m51 --run-dir "$RUN" --epoch "$EPOCH"
if [[ "$EPOCH" == 500 || "${M51_V_AUDIT:-0}" == 1 ]]; then
    OUT="$ROOT/prescribed_velocity/job_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_$INDEX/audit.json"
    run -u -m scripts.m50_prescribed_velocity --run-dir "$RUN" --epoch "$EPOCH" --output "$OUT"
fi
