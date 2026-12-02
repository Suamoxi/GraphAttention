#!/bin/bash
#SBATCH --job-name=dinat_modern_train
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --array=0-6%1
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.err
set -euo pipefail

REPO=${DINAT_MODERN_REPO:-/scratch/coop/theret/GraphAttention_modern}
ROOT=${DINAT_MODERN_ROOT:-/scratch/coop/theret/GraphAttention_runs/dinat_modernization}
IMAGE=${DINAT_MODERN_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${DINAT_MODERN_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
SPLIT=${DINAT_MODERN_SPLIT:-$REPO/configs/splits/m49_hit_les_forced_blocked50.json}
EPOCHS=${DINAT_MODERN_EPOCHS:-25}
IDX=${SLURM_ARRAY_TASK_ID:?Submit with sbatch --array=0-6}
test "$IDX" -ge 0 && test "$IDX" -le 6
[[ "$EPOCHS" =~ ^[1-9][0-9]{0,3}$ ]] && (( EPOCHS <= 1000 ))
cd "$REPO"
test "$(git branch --show-current)" = dinat-modernization
test -z "$(git status --porcelain)"
test -f .git
test -s "$SPLIT"
test -e "$IMAGE"
test -x "$PYTHON"
case "$IDX" in
  0) OPTIONS=(model.qk_norm=false model.rope_fraction=0 model.relative_bias_mode=displacement model.ffn_type=gelu) ;;
  1) OPTIONS=(model.qk_norm=true  model.rope_fraction=0 model.relative_bias_mode=displacement model.ffn_type=gelu) ;;
  2) OPTIONS=(model.qk_norm=false model.rope_fraction=0.5 model.relative_bias_mode=displacement model.ffn_type=gelu) ;;
  3) OPTIONS=(model.qk_norm=true  model.rope_fraction=0.5 model.relative_bias_mode=displacement model.ffn_type=gelu) ;;
  4) OPTIONS=(model.qk_norm=true  model.rope_fraction=0.5 model.relative_bias_mode=distance model.ffn_type=gelu) ;;
  5) OPTIONS=(model.qk_norm=true  model.rope_fraction=0 model.relative_bias_mode=fourier model.ffn_type=gelu) ;;
  6) OPTIONS=(model.qk_norm=true  model.rope_fraction=0.5 model.relative_bias_mode=distance model.ffn_type=swiglu) ;;
esac
ARM="a$IDX"
RUN_NAME="dinat_modern_${ARM}_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
TRAIN_ROOT="$ROOT/training"
RUN="$TRAIN_ROOT/$RUN_NAME"
mkdir -p "$TRAIN_ROOT"
exec 9>"$TRAIN_ROOT/$RUN_NAME.lock"
flock -n 9 || { echo "Run already has a writer"; exit 2; }
test ! -e "$RUN" || { echo "Existing run: $RUN. Refusing overwrite/resume"; exit 2; }
BIND=(-B /scratch:/scratch)
for mount in /archivenfs /archive2 /home; do
    if test -d "$mount"; then BIND+=(-B "$mount:$mount"); fi
done
printf 'arm=%s sha=%s run=%s\n' "$ARM" "$(git rev-parse HEAD)" "$RUN"
singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" \
    "$IMAGE" "$PYTHON" -u -m scripts.train_generative \
    data=hit_3d_avbp 'data.snapshot_pattern=solut_hit_*.h5' \
    +data.periodic_endpoint_policy=periodic_quotient \
    geometry=dinat_exact2 model=dinat_modern \
    model.sparse_attention_backend=torch_sparse_triton \
    model.include_self_attention=false \
    "${OPTIONS[@]}" \
    task=hit_flow_matching optimizer=adamw +generative=hit_3d_flow_matching \
    seed=42 run_name="$RUN_NAME" task.time_embedding_scale=1000.0 \
    model.hidden_dim=128 model.num_heads=4 model.num_layers=10 \
    model.mlp_ratio=4 model.condition_embed_dim=128 \
    model.dropout=0.0 model.qkv_bias=true model.out_proj_bias=false \
    model.activation_checkpointing=false \
    generative.split_manifest_file="$SPLIT" \
    generative.output_root="$TRAIN_ROOT" \
    generative.batch_size=8 generative.gradient_accumulation_steps=2 \
    generative.num_workers=4 generative.device=cuda \
    generative.max_epochs="$EPOCHS" generative.resume=false \
    generative.strict_resume=true generative.checkpoint_every=25 \
    generative.evaluate_test=false
for name in last.pt best.pt history.csv summary.json resolved_config.yaml standardizers.pt dataset_split_manifest.json; do
    test -s "$RUN/$name"
done
printf 'completed_arm=%s checkpoint=%s\n' "$ARM" "$RUN/last.pt"
