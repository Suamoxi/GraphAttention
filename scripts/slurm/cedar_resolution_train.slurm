#!/bin/bash
#SBATCH --job-name=cedar_res_train
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
set -euo pipefail
CUDA=1
source "${CEDAR_RES_REPO:?}/scripts/slurm/cedar_resolution_runtime.sh" "$1" "$2"
singularity exec "${ARGS[@]}" "$IMAGE" "$PYTHON" -u -m scripts.cedar_resolution train \
    --manifest "$MANIFEST" --out "$OUT" --side "$3" --epochs "$4" --accumulation "$5"
