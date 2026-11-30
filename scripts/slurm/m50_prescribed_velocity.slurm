#!/bin/bash
#SBATCH --job-name=m50_prescribed_v
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-3%2
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.err
set -euo pipefail
REPO=${M49_REPO:-/scratch/coop/theret/GraphAttention}
IMAGE=${M49_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${M49_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
ROOT=${M49_ROOT:-/scratch/coop/theret/GraphAttention_runs/m49}
BASE=m49_dinat_dit_fp32_h128_l10_h4_b8_a2_seed42_blocked50
PERIODIC=m49_dinat_periodic_relative_fp32_h128_l10_h4_b8_a2_seed42_blocked50
FULL=m49_full_dit_fp32_h128_l10_h4_b8_a2_seed42_blocked50
INDEX=${SLURM_ARRAY_TASK_ID:-0}
[[ "$INDEX" =~ ^[0-3]$ ]] || { echo "Invalid audit array index"; exit 2; }
RUNS=("$BASE" "$PERIODIC" "$PERIODIC" "$FULL")
EPOCHS=(1000 500 1000 100)
RUN="$ROOT/training/${M50_V_RUN_NAME:-${RUNS[$INDEX]}}"
EPOCH=${M50_V_EPOCH:-${EPOCHS[$INDEX]}}
OUT="${M50_V_ROOT:-/scratch/coop/theret/GraphAttention_runs/m50/prescribed_velocity}/job_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_$INDEX/audit.json"
cd "$REPO"
test -z "$(git status --porcelain)" || { echo "Dirty checkout"; exit 2; }
BIND=(-B /home -B /scratch -B /gpfs-calypso/scratch:/gpfs-calypso/scratch)
test "$(singularity exec "${BIND[@]}" "$IMAGE" git -C "$REPO" rev-parse HEAD)" = "$(git rev-parse HEAD)"
run() {
    singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" \
        --env OMP_NUM_THREADS=4 --env OPENBLAS_NUM_THREADS=4 "$IMAGE" "$PYTHON" "$@"
}
run -m pytest -q tests/unit/test_m50_prescribed_velocity.py tests/unit/test_m50_covariance_trajectory.py
echo "Git=$(git rev-parse HEAD) run=$RUN epoch=$EPOCH output=$OUT"
run -u -m scripts.m50_prescribed_velocity --run-dir "$RUN" --epoch "$EPOCH" \
    --split "${M50_V_SPLIT:-both}" --seed "${M50_V_SEED:-5678}" --output "$OUT"
test -s "$OUT"
