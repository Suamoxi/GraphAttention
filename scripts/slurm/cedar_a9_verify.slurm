#!/bin/bash
#SBATCH --job-name=cedar_a9_verify
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=0-2%1
set -euo pipefail
CUDA=1
source "${CEDAR_RES_REPO:?}/scripts/slurm/cedar_resolution_runtime.sh" "$@"
SIDES=(32 64 128)
SIDE=${SIDES[$SLURM_ARRAY_TASK_ID]}
OLD_DEFAULT=0
OLD_STRICT=0
if [[ "$SIDE" == 32 ]]; then
    # Rerun the original test suite independently in both arithmetic modes.
    singularity exec "${ARGS[@]}" "$IMAGE" "$PYTHON" -m pytest -q -p no:cacheprovider \
        tests/unit/test_dinat_a9.py > "$OUT/logs/a9_original_default.txt" 2>&1 || OLD_DEFAULT=$?
    singularity exec "${ARGS[@]}" "$IMAGE" "$PYTHON" -c '
import torch,pytest
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
raise SystemExit(pytest.main(["-q","-p","no:cacheprovider","tests/unit/test_dinat_a9.py","tests/unit/test_triton_sparse_backward.py"]))
' > "$OUT/logs/a9_original_strict_and_kernel_tests.txt" 2>&1 || OLD_STRICT=$?
    printf 'default_exit=%s\nstrict_and_kernel_exit=%s\n' "$OLD_DEFAULT" "$OLD_STRICT" > "$OUT/a9_original_tests.txt"
fi
singularity exec "${ARGS[@]}" "$IMAGE" "$PYTHON" -u -m scripts.verify_cedar_a9 \
    --manifest "$MANIFEST" --out "$OUT" --side "$SIDE"
test "$OLD_DEFAULT" = 0 && test "$OLD_STRICT" = 0
