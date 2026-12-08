#!/bin/bash
#SBATCH --job-name=dinat_modern_a9_eval
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-9%1
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.err
set -euo pipefail
REPO="${DINAT_MODERN_REPO:-/scratch/coop/theret/GraphAttention_modern}"
cd "$REPO"
test "$(git rev-parse HEAD)" = "${DINAT_A9_SHA:?freeze A9 revision}"
export DINAT_MODERN_EVAL_EPOCH=$((50 * (SLURM_ARRAY_TASK_ID + 1)))
export DINAT_MODERN_EVAL_STEPS=50
# The existing evaluator interprets task index as architecture ID.
export SLURM_ARRAY_TASK_ID=9
bash scripts/slurm/dinat_modern_eval.slurm
