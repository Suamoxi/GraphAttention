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
BIND=(-B /scratch:/scratch)
for mount in /archivenfs /archive2 /home; do
    if test -d "$mount"; then BIND+=(-B "$mount:$mount"); fi
done
# Hydra composition probe requires no data load and creates no training artifacts.
singularity exec "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" \
    "$IMAGE" "$PYTHON" -m scripts.train_generative --cfg job \
    model=dinat_modern +generative=hit_3d_flow_matching \
    > "$ROOT/qualification/hydra_${SLURM_JOB_ID}.yaml"
# This does not mutate prior M49 experiments.
singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" \
    "$IMAGE" "$PYTHON" -m pytest -q -ra \
    tests/unit/test_dinat_modern.py \
    tests/unit/test_dinat_dit.py \
    tests/unit/test_m49_relative_only.py \
    tests/unit/test_m49_hop_schedule.py \
    tests/unit/test_sparse_transformer.py \
    tests/unit/test_m49_dinat_amp.py
echo 'DINAT_MODERN_QUALIFICATION_PASSED'
