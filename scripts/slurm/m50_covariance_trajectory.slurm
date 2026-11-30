#!/bin/bash
#SBATCH --job-name=m50_cov_path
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
ROOT=${M49_ROOT:-/scratch/coop/theret/GraphAttention_runs/m49}
BASE=m49_dinat_dit_fp32_h128_l10_h4_b8_a2_seed42_blocked50
PERIODIC=m49_dinat_periodic_relative_fp32_h128_l10_h4_b8_a2_seed42_blocked50
INDEX=${SLURM_ARRAY_TASK_ID:-0}
[[ "$INDEX" =~ ^[0-5]$ ]] || { echo "Invalid trajectory array index"; exit 2; }
EPOCHS=(250 500 1000 250 500 1000)
RUNS=("$BASE" "$BASE" "$BASE" "$PERIODIC" "$PERIODIC" "$PERIODIC")
RUN=${M50_TRAJECTORY_RUN:-$ROOT/training/${RUNS[$INDEX]}}
EPOCH=${M50_TRAJECTORY_EPOCH:-${EPOCHS[$INDEX]}}
TAG=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_$INDEX
OUT=${M50_TRAJECTORY_ROOT:-/scratch/coop/theret/GraphAttention_runs/m50/trajectory}/job_$TAG
cd "$REPO"
test -z "$(git status --porcelain)" || { echo "Dirty checkout"; exit 2; }
test ! -e "$OUT" || { echo "Refusing existing output: $OUT"; exit 2; }
BIND=(-B /home -B /scratch -B /gpfs-calypso/scratch:/gpfs-calypso/scratch)
test "$(singularity exec "${BIND[@]}" "$IMAGE" git -C "$REPO" rev-parse HEAD)" = "$(git rev-parse HEAD)"
singularity exec "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" \
    "$IMAGE" "$PYTHON" -m pytest -q tests/unit/test_m50_covariance_trajectory.py tests/unit/test_flow_matching_generation.py
echo "Git=$(git rev-parse HEAD) run=$RUN epoch=$EPOCH output=$OUT"
singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" \
    --env OMP_NUM_THREADS=4 "$IMAGE" "$PYTHON" -u -m scripts.m50_covariance_trajectory \
    --run-dir "$RUN" --epoch "$EPOCH" --tag "$TAG" --output-dir "$OUT"
test -s "$OUT/trajectory.json"
echo "COMPLETE $OUT/trajectory.json"
