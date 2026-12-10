#!/bin/bash
#SBATCH --job-name=cedar_a9_traj
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-11%2
set -euo pipefail
CUDA=1
source "${CEDAR_RES_REPO:?}/scripts/slurm/cedar_resolution_runtime.sh" "$1" "$2"
CAMPAIGN=$(realpath "$3")
ARMS=(r1 r2 r3 r3)
SIDES=(32 64 128)
IDX=$SLURM_ARRAY_TASK_ID
ARM=${ARMS[$((IDX/3))]}
SIDE=${SIDES[$((IDX%3))]}
EPOCH=500
if (( IDX>=9 )); then EPOCH=450; fi
mkdir -p "$OUT/locks"
flock -n "$OUT/locks/${ARM}_e${EPOCH}_n${SIDE}.lock" \
    singularity exec "${ARGS[@]}" "$IMAGE" "$PYTHON" -u -m scripts.cedar_a9_trajectory \
    --manifest "$MANIFEST" --out "$OUT" --campaign "$CAMPAIGN" \
    --arm "$ARM" --side "$SIDE" --epoch "$EPOCH"
