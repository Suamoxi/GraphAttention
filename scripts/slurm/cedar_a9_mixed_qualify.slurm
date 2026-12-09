#!/bin/bash
#SBATCH --job-name=cedar_a9_mix_qual
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
set -euo pipefail
CUDA=1
source "${CEDAR_RES_REPO:?}/scripts/slurm/cedar_resolution_runtime.sh" "$@"
singularity exec "${ARGS[@]}" "$IMAGE" "$PYTHON" -m pytest -q -p no:cacheprovider tests/unit/test_cedar_a9_mixed.py
singularity exec "${ARGS[@]}" "$IMAGE" "$PYTHON" -u -m scripts.train_cedar_a9_mixed qualify \
    --manifest "$MANIFEST" --out "$OUT"
