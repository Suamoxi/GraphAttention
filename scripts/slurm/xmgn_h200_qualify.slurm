#!/bin/bash
#SBATCH --job-name=xmgn_h200_qualify
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%j.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%j.err
set -euo pipefail

REPO=${XMGN_REPO:-/scratch/coop/theret/GraphAttention_xmgn}
source "$REPO/scripts/slurm/xmgn_runtime.sh"
export XMGN_HIDDEN_DIM=200 XMGN_MODE=start XMGN_MAX_EPOCHS=1
: "${XMGN_VARIANT:?Set XMGN_VARIANT}" "${XMGN_RUN_NAME:?Set XMGN_RUN_NAME}"
# Train epoch 1 with the exact production path. The continuation restores
# this checkpoint, optimizer, noise RNG and data-loader RNG.
bash "$REPO/scripts/slurm/xmgn_m49_train.slurm"
"${RUN[@]}" -u -m scripts.qualify_xmgn_h200 \
    --run-dir "$ROOT/training/$XMGN_RUN_NAME" --variant "$XMGN_VARIANT"
