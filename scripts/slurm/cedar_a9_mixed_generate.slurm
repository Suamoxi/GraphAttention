#!/bin/bash
#SBATCH --job-name=cedar_a9_mix_gen
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-89%2
set -euo pipefail
CUDA=1
source "${CEDAR_RES_REPO:?}/scripts/slurm/cedar_resolution_runtime.sh" "$1" "$2"
ARMS=(r1 r2 r3)
SIDES=(32 64 128)
IDX=$SLURM_ARRAY_TASK_ID
ARM=${ARMS[$((IDX/30))]}
SIDE=${SIDES[$((IDX/10%3))]}
EPOCH=$((50*(IDX%10+1)))
mkdir -p "$OUT/locks"
flock -n "$OUT/locks/${ARM}_n${SIDE}_e${EPOCH}.lock" \
    singularity exec "${ARGS[@]}" "$IMAGE" "$PYTHON" -u -m scripts.train_cedar_a9_mixed evaluate \
    --manifest "$MANIFEST" --out "$OUT" --arm "$ARM" --resolution "$SIDE" --epoch "$EPOCH"
