#!/bin/bash
#SBATCH --job-name=xmgn_m49
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%j.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%j.err
set -euo pipefail

REPO=${XMGN_REPO:-/scratch/coop/theret/GraphAttention_xmgn}
source "$REPO/scripts/slurm/xmgn_runtime.sh"
VARIANT=${XMGN_VARIANT:-xmgn}
EPOCHS=${XMGN_MAX_EPOCHS:-1}
MODE=${XMGN_MODE:-start}
WIDTH=${XMGN_HIDDEN_DIM:-128}
[[ "$WIDTH" =~ ^[1-9][0-9]{0,3}$ ]] || { echo "Invalid hidden dimension" >&2; exit 2; }
SPLIT=${M49_SPLIT_MANIFEST:-$REPO/configs/splits/m49_hit_les_forced_blocked50.json}
RUN_NAME=${XMGN_RUN_NAME:-m49_${VARIANT}_periodic_fp32_h${WIDTH}_l10_b1_a16_ac_seed42}
RUN_DIR="$ROOT/training/$RUN_NAME"
echo "VARIANT=$VARIANT MODE=$MODE RUN_DIR=$RUN_DIR cumulative_epochs=$EPOCHS"
nvidia-smi
case "$VARIANT" in
  mgn) MODEL_ARGS=(geometry=local model=x_meshgraphnet model.multiscale=false) ;;
  xmgn) MODEL_ARGS=(geometry=x_meshgraphnet model=x_meshgraphnet model.multiscale=true) ;;
  *) echo "Use XMGN_VARIANT=mgn or xmgn"; exit 2 ;;
esac
mkdir -p "$ROOT/training"
exec 9>"$ROOT/training/${RUN_NAME}.lock"
flock -n 9 || { echo "Run already locked"; exit 2; }
 
if [[ "$VARIANT" == xmgn ]]; then
    "${RUN[@]}" -c "import scipy; print('scipy', scipy.__version__)"
fi
"${RUN[@]}" -m pytest -q -rs tests/unit/test_x_meshgraphnet.py tests/unit/test_m49_evaluation_checkpoint.py
case "$MODE" in
  start)
    test ! -e "$RUN_DIR" || { echo "Run exists; choose resume"; exit 2; }
    "${RUN[@]}" -u -m scripts.train_generative \
      data=hit_3d_avbp 'data.snapshot_pattern=solut_hit_*.h5' \
      +data.periodic_endpoint_policy=periodic_quotient \
      "${MODEL_ARGS[@]}" task=hit_flow_matching optimizer=adamw +generative=hit_3d_flow_matching \
      seed=42 run_name="$RUN_NAME" task.time_embedding_scale=1000.0 \
      model.hidden_dim="$WIDTH" model.num_layers=10 model.condition_embed_dim=128 \
      model.activation_checkpointing=true generative.split_manifest_file="$SPLIT" \
      generative.output_root="$ROOT/training" generative.batch_size=1 \
      generative.gradient_accumulation_steps=16 generative.num_workers=4 generative.device=cuda \
      generative.max_epochs="$EPOCHS" generative.checkpoint_every=25 \
      generative.strict_resume=true generative.evaluate_test=false
    ;;
  resume)
    test -s "$RUN_DIR/last.pt" && test -s "$RUN_DIR/resolved_config.yaml"
    "${RUN[@]}" - "$RUN_DIR/resolved_config.yaml" "$WIDTH" "$VARIANT" <<'PY'
import sys
from omegaconf import OmegaConf

model = OmegaConf.load(sys.argv[1]).model
if int(model.hidden_dim) != int(sys.argv[2]) or bool(model.multiscale) != (sys.argv[3] == "xmgn"):
    raise SystemExit("Resume width or multiscale variant differs from submitted run")
PY
    "${RUN[@]}" -u -m scripts.train_generative \
      --config-path "$RUN_DIR" --config-name resolved_config \
      run_name="$RUN_NAME" generative.output_root="$ROOT/training" \
      generative.resume=true generative.max_epochs="$EPOCHS" \
      generative.strict_resume=true generative.evaluate_test=false
    ;;
  *) echo "Use XMGN_MODE=start or resume"; exit 2 ;;
esac
