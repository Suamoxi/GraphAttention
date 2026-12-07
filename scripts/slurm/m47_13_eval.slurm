#!/usr/bin/env bash
#SBATCH --job-name=m47_13_eval
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
set -euo pipefail
cd "$M47_13_REPO"
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "$M47_13_SHA"
source scripts/slurm/m47_13_environment.sh
singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$M47_13_REPO/src:$M47_13_REPO" \
    "$IMAGE" "$PYTHON" -u -m scripts.m47_13_campaign \
    --phase "$M47_13_PHASE" --campaign "$M47_13_CAMPAIGN" --task-index "$SLURM_ARRAY_TASK_ID"
