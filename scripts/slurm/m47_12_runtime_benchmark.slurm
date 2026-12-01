#!/usr/bin/env bash
#SBATCH --job-name=m47_12_runtime
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%j.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%j.err
set -euo pipefail
REPO=${M47_10_REPO:-/scratch/coop/theret/GraphAttention}
IMAGE=${M47_10_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${M47_10_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
TRAIN=${M47_12_TRAIN_DIR:-/scratch/coop/theret/GraphAttention_runs/m47_10_relative_periodic/a3/train_s42}
DATA=${M47_10_ARCHIVE_ROOT:-/archivenfs/phlusim/HIT_DNS_COMP}
REFS=${M47_10_REFS:-/scratch/coop/theret/GraphAttention_runs/m47_physical_conditions/case_references}
ROOT=${M47_12_ROOT:-/scratch/coop/theret/GraphAttention_runs/m47_12}
EPOCH=${M47_12_EPOCH:-100}
OUT="$ROOT/runtime/job_$SLURM_JOB_ID"
cd "$REPO"
test -z "$(git status --porcelain)"
SHA=$(git rev-parse HEAD)
test -s "$TRAIN/$(printf 'epoch_%04d.pt' "$EPOCH")"
mkdir -p "$ROOT/runtime" "$ROOT/triton_cache"
mkdir "$OUT"
export TRITON_CACHE_DIR="$ROOT/triton_cache"
BIND=(-B /home:/home -B /scratch:/scratch)
for mount in /archivenfs /archive2; do
    if [ -d "$mount" ]; then BIND+=(-B "$mount:$mount"); fi
done
run_gpu() {
    singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" "$IMAGE" "$PYTHON" "$@"
}
ARGS=(--output-dir "$OUT" --repo "$REPO" --archive-root "$DATA" --reference-dir "$REFS" --train-dir "$TRAIN" --epoch "$EPOCH")
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
run_gpu -m pytest -q tests/unit/test_m47_11_runtime.py tests/unit/test_m47_12_runtime.py
for mode in baseline fp32_small_off fp32_selective bf16_all bf16_selective bf16_no_checkpoint baseline_repeat; do
    test "$(git rev-parse HEAD)" = "$SHA"
    if ! run_gpu -u -m scripts.benchmark_m47_12 --mode "$mode" "${ARGS[@]}" >"$OUT/$mode.log" 2>&1; then
        echo "Mode $mode failed; inspect $OUT/$mode.log" >&2
        if [ "$mode" = baseline ]; then exit 1; fi
    fi
done
singularity exec "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" "$IMAGE" "$PYTHON" -u -m scripts.benchmark_m47_12 --mode compare "${ARGS[@]}"
if ! run_gpu -u -m scripts.benchmark_m47_12 --mode profile "${ARGS[@]}" >"$OUT/profile.log" 2>&1; then
    echo "Profiler failed; inspect $OUT/profile.log" >&2
fi
echo "M47.12-R results: $OUT"
