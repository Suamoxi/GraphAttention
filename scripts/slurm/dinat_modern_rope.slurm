#!/bin/bash
#SBATCH --job-name=dinat_modern_rope
#SBATCH --partition=grace
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%j.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%j.err
set -euo pipefail

REPO=${DINAT_MODERN_REPO:-/scratch/coop/theret/GraphAttention_modern}
ROOT=${DINAT_MODERN_ROOT:-/scratch/coop/theret/GraphAttention_runs/dinat_modernization}
REF=${DINAT_MODERN_REFERENCE_RUN:-/scratch/coop/theret/GraphAttention_runs/m49/training/m49_dinat_periodic_relative_fp32_h128_l10_h4_b8_a2_seed42_blocked50}
IMAGE=${DINAT_MODERN_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${DINAT_MODERN_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
cd "$REPO"
test "$(git branch --show-current)" = dinat-modernization
test -z "$(git status --porcelain)"
test -s "$REF/resolved_config.yaml"
test -s "$REF/dataset_split_manifest.json"
test -e "$IMAGE"
test -x "$PYTHON"
mkdir -p "$ROOT/rope"
REPORT="$ROOT/rope/periodic_mesh_scales_${SLURM_JOB_ID}.json"
printf 'git_sha=%s\nreference=%s\n' "$(git rev-parse HEAD)" "$REF"
BIND=(-B /scratch:/scratch)
for mount in /archivenfs /archive2 /home; do
    if test -d "$mount"; then BIND+=(-B "$mount:$mount"); fi
done
singularity exec "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" --env OMP_NUM_THREADS=4 --env MKL_NUM_THREADS=4 \
    "$IMAGE" "$PYTHON" -u -m scripts.dinat_modern_rope_statistics \
    --reference-run "$REF" --output "$REPORT"
test -s "$REPORT"
printf 'ROPE_MESH_REPORT=%s\n' "$REPORT"
