#!/bin/bash
#SBATCH --job-name=cedar_res_qual
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=0-2%1
set -euo pipefail
CUDA=1
source "${CEDAR_RES_REPO:?}/scripts/slurm/cedar_resolution_runtime.sh" "$@"
SIDES=(32 64 128)
SIDE=${SIDES[$SLURM_ARRAY_TASK_ID]}
singularity exec "${ARGS[@]}" "$IMAGE" "$PYTHON" -u -m scripts.cedar_resolution qualify \
    --manifest "$MANIFEST" --out "$OUT" --side "$SIDE"
