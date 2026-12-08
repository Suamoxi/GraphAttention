#!/bin/bash
#SBATCH --job-name=cedar_res_pre
#SBATCH --partition=grace
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
set -euo pipefail
source "${CEDAR_RES_REPO:?}/scripts/slurm/cedar_resolution_runtime.sh" "$@"
singularity exec "${ARGS[@]}" "$IMAGE" "$PYTHON" -m pytest -q -p no:cacheprovider tests/unit/test_cedar_resolution.py
singularity exec "${ARGS[@]}" "$IMAGE" "$PYTHON" -u -m scripts.cedar_resolution preflight \
    --manifest "$MANIFEST" --out "$OUT"
