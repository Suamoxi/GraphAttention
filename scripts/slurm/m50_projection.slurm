#!/bin/bash
#SBATCH --job-name=m50_projection
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-1%2
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.err
set -euo pipefail
REPO=${M49_REPO:-/scratch/coop/theret/GraphAttention}
IMAGE=${M49_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${M49_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
ROOT=${M49_ROOT:-/scratch/coop/theret/GraphAttention_runs/m49}
AUDIT=${M51_GLOBAL_AUDIT:-$ROOT/global_integrals/524717/audit.json}
RUN="$ROOT/training/m49_dinat_periodic_relative_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
INDEX=${SLURM_ARRAY_TASK_ID:-0}
[[ "$INDEX" =~ ^[01]$ ]] || exit 2
EPOCHS=(500 1000)
TAG=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_$INDEX
OUT="${M50_P_ROOT:-/scratch/coop/theret/GraphAttention_runs/m50/projection}/job_$TAG"
cd "$REPO"
test -z "$(git status --porcelain)" || { echo "Dirty checkout"; exit 2; }
test -s "$AUDIT"
BIND=(-B /home -B /scratch -B /gpfs-calypso/scratch:/gpfs-calypso/scratch)
test "$(singularity exec "${BIND[@]}" "$IMAGE" git -C "$REPO" rev-parse HEAD)" = "$(git rev-parse HEAD)"
run() { singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" --env OMP_NUM_THREADS=4 --env OPENBLAS_NUM_THREADS=4 "$IMAGE" "$PYTHON" "$@"; }
run -m pytest -q tests/unit/test_m50_projection.py
run -u -m scripts.m50_projection --run-dir "$RUN" --epoch "${EPOCHS[$INDEX]}" --audit "$AUDIT" --tag "$TAG" --output "$OUT"
test -s "$OUT/comparison.json"
