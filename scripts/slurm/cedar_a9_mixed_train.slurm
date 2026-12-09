#!/bin/bash
#SBATCH --job-name=cedar_a9_mix_train
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=0-2%2
set -euo pipefail
CUDA=1
source "${CEDAR_RES_REPO:?}/scripts/slurm/cedar_resolution_runtime.sh" "$1" "$2"
ARMS=(r1 r2 r3)
ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}
TARGET=${3:?target completed epochs}
mkdir -p "$OUT/locks"
flock -n "$OUT/locks/$ARM.lock" singularity exec "${ARGS[@]}" "$IMAGE" "$PYTHON" \
    -u -m scripts.train_cedar_a9_mixed train --manifest "$MANIFEST" --out "$OUT" --arm "$ARM" --epoch "$TARGET"
