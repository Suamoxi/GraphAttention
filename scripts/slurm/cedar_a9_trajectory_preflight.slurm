#!/bin/bash
#SBATCH --job-name=cedar_a9_traj_pre
#SBATCH --partition=grace
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
set -euo pipefail
source "${CEDAR_RES_REPO:?}/scripts/slurm/cedar_resolution_runtime.sh" "$1" "$2"
singularity exec "${ARGS[@]}" "$IMAGE" "$PYTHON" -m pytest -q -p no:cacheprovider \
    tests/unit/test_cedar_a9_trajectory.py
