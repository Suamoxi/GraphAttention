#!/bin/bash
#SBATCH --job-name=xmgn_eval
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%j.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%j.err
set -euo pipefail

REPO=${XMGN_REPO:-/scratch/coop/theret/GraphAttention_xmgn}
source "$REPO/scripts/slurm/xmgn_runtime.sh"
VARIANT=${XMGN_VARIANT:-xmgn}
RUN_NAME=${XMGN_RUN_NAME:-m49_${VARIANT}_periodic_fp32_h128_l10_b1_a16_ac_seed42_250e_v1}
RUN_DIR="$ROOT/training/$RUN_NAME"
BATCH=${XMGN_EVAL_BATCH_SIZE:-8}
test -s "$RUN_DIR/summary.json"
exec 9>"$ROOT/training/${RUN_NAME}.eval.lock"
flock -n 9 || { echo "Evaluation already running" >&2; exit 2; }
echo "RUN_DIR=$RUN_DIR batch=$BATCH"
nvidia-smi
"${RUN[@]}" -m pytest -q tests/unit/test_m49_evaluation_checkpoint.py
read -r -a EPOCH_LIST <<< "${XMGN_EVAL_EPOCHS:-50 100 150 200 250}"
((${#EPOCH_LIST[@]} > 0)) || { echo "Empty evaluation epoch list" >&2; exit 2; }
for epoch in "${EPOCH_LIST[@]}"; do
    [[ "$epoch" =~ ^[1-9][0-9]{0,3}$ ]] && ((epoch <= 1000 && epoch % 25 == 0)) || {
        echo "Invalid evaluation milestone: $epoch" >&2; exit 2;
    }
    tag=$(printf '%04d' "$epoch")
    ckpt="$RUN_DIR/epoch_${tag}.pt"
    test -s "$ckpt" || { echo "Missing milestone $ckpt" >&2; exit 2; }
    echo "=== Evaluation epoch $epoch ==="
    # The canonical evaluator validates checkpoint, split, artifact metadata,
    # and sampling protocol before computing physical metrics.
    "${RUN[@]}" -u -m scripts.evaluate_m49_generation \
        --run-dir "$RUN_DIR" --epoch "$epoch" --steps 50 --batch-size "$BATCH" --boundary
done
