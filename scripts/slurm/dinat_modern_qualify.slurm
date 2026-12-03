#!/bin/bash
#SBATCH --job-name=dinat_modern_qualify
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%j.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%j.err
set -euo pipefail

REPO=${DINAT_MODERN_REPO:-/scratch/coop/theret/GraphAttention_modern}
ROOT=${DINAT_MODERN_ROOT:-/scratch/coop/theret/GraphAttention_runs/dinat_modernization}
IMAGE=${DINAT_MODERN_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${DINAT_MODERN_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
cd "$REPO"
test "$(git branch --show-current)" = dinat-modernization
test -z "$(git status --porcelain)"
test -f .git
test -e "$IMAGE"
test -x "$PYTHON"
mkdir -p "$ROOT/qualification"
REPORT="$ROOT/qualification/slurm_${SLURM_JOB_ID}.txt"
exec > >(tee -a "$REPORT") 2>&1
printf 'git_sha=%s\n' "$(git rev-parse HEAD)"
printf 'git_common_dir=%s\n' "$(git rev-parse --git-common-dir)"
printf 'container=%s python=%s\n' "$IMAGE" "$PYTHON"
nvidia-smi
source "$REPO/scripts/slurm/dinat_modern_container.sh"
dinat_modern_verify_container_git
# Hydra composition probe requires no data load and creates no training artifacts.
singularity exec "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" \
    "$IMAGE" "$PYTHON" -m scripts.train_generative --cfg job \
    data=hit_3d_avbp 'data.snapshot_pattern=solut_hit_*.h5' \
    +data.periodic_endpoint_policy=periodic_quotient \
    geometry=dinat_exact2 model=dinat_modern task=hit_flow_matching optimizer=adamw \
    +generative=hit_3d_flow_matching model.sparse_attention_backend=torch_sparse_triton \
    model.hidden_dim=128 model.num_heads=4 model.num_layers=10 \
    generative.batch_size=8 generative.gradient_accumulation_steps=2 \
    > "$ROOT/qualification/hydra_${SLURM_JOB_ID}.yaml"
# Exercise explicit A7 Hydra composition independently of the default arm.
singularity exec "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" \
    "$IMAGE" "$PYTHON" -m scripts.train_generative --cfg job \
    data=hit_3d_avbp 'data.snapshot_pattern=solut_hit_*.h5' \
    +data.periodic_endpoint_policy=periodic_quotient \
    geometry=dinat_exact2 model=dinat_modern task=hit_flow_matching optimizer=adamw \
    +generative=hit_3d_flow_matching model.sparse_attention_backend=torch_sparse_triton \
    model.hidden_dim=128 model.num_heads=4 model.num_layers=10 \
    model.qk_norm=false model.rope_fraction=0.5 model.relative_bias_mode=displacement \
    model.ffn_type=gelu model.rope_direction_scheme=tetrahedral \
    'model.rope_periodic_mode_scales=[[2,3],[2,4],[3,4],[2,4]]' \
    generative.batch_size=8 generative.gradient_accumulation_steps=2 \
    > "$ROOT/qualification/hydra_a7_${SLURM_JOB_ID}.yaml"
# This does not mutate prior M49 experiments.
singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" \
    "$IMAGE" "$PYTHON" -m pytest -v -ra \
    tests/unit/test_dinat_modern.py \
    tests/unit/test_dinat_tetrahedral.py \
    tests/unit/test_dinat_dit.py \
    tests/unit/test_m49_relative_only.py \
    tests/unit/test_m49_hop_schedule.py \
    tests/unit/test_sparse_transformer.py \
    tests/unit/test_m49_dinat_amp.py
echo 'DINAT_MODERN_QUALIFICATION_PASSED'
