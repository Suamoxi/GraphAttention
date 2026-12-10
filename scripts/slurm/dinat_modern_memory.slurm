#!/bin/bash
#SBATCH --job-name=dinat_modern_memory
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-7%1
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.err
set -euo pipefail

REPO=${DINAT_MODERN_REPO:-/scratch/coop/theret/GraphAttention_modern}
ROOT=${DINAT_MODERN_ROOT:-/scratch/coop/theret/GraphAttention_runs/dinat_modernization}
REF=${DINAT_MODERN_REFERENCE_RUN:-/scratch/coop/theret/GraphAttention_runs/m49/training/m49_dinat_periodic_relative_fp32_h128_l10_h4_b8_a2_seed42_blocked50}
IMAGE=${DINAT_MODERN_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${DINAT_MODERN_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
IDX=${SLURM_ARRAY_TASK_ID:?Submit as an array}
[[ "$IDX" =~ ^[0-79]$ ]]
cd "$REPO"
test "$(git branch --show-current)" = dinat-modernization
test -z "$(git status --porcelain)"
if [[ "$IDX" == 9 ]]; then
    test "$(git rev-parse HEAD)" = "${DINAT_A9_SHA:?freeze A9 revision}"
fi
test -e "$IMAGE"
test -x "$PYTHON"
mkdir -p "$ROOT/qualification"
REPORT="$ROOT/qualification/memory_${SLURM_ARRAY_JOB_ID}_a${IDX}.json"
printf 'arm=a%s git_sha=%s report=%s\n' "$IDX" "$(git rev-parse HEAD)" "$REPORT"
nvidia-smi
source "$REPO/scripts/slurm/dinat_modern_container.sh"
dinat_modern_verify_container_git
if [[ "$IDX" == 9 ]]; then
    # Set the arithmetic contract in the very process running pytest.
    singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" \
        --env "PYTHONDONTWRITEBYTECODE=1" "$IMAGE" "$PYTHON" -c '
from graph_attention.utils.precision import enable_strict_fp32
import pytest
print("A9 arithmetic:", enable_strict_fp32(), flush=True)
raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider",
    "tests/unit/test_strict_fp32_policy.py", "tests/unit/test_dinat_a9.py",
    "tests/unit/test_triton_sparse_backward.py"]))
'
fi
singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" --env OMP_NUM_THREADS=4 \
    "$IMAGE" "$PYTHON" -u -m scripts.dinat_modern_campaign benchmark \
    --arm "a$IDX" --reference-run "$REF" --output "$REPORT"
test -s "$REPORT"
