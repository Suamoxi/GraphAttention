#!/usr/bin/env bash
#SBATCH --job-name=m47_11_runtime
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
TRAIN=${M47_11_TRAIN_DIR:-/scratch/coop/theret/GraphAttention_runs/m47_10_relative_periodic/a3/train_s42}
DATA=${M47_10_ARCHIVE_ROOT:-/archivenfs/phlusim/HIT_DNS_COMP}
REFS=${M47_10_REFS:-/scratch/coop/theret/GraphAttention_runs/m47_physical_conditions/case_references}
EPOCH=${M47_11_EPOCH:-60}
ROOT=${M47_11_ROOT:-/scratch/coop/theret/GraphAttention_runs/m47_11_runtime}
OUT="$ROOT/job_$SLURM_JOB_ID"
cd "$REPO"
test -z "$(git status --porcelain)" || { echo "Dirty checkout" >&2; exit 2; }
SHA=$(git rev-parse HEAD)
test -s "$TRAIN/$(printf 'epoch_%04d.pt' "$EPOCH")"
mkdir -p "$ROOT"
mkdir "$OUT"
# Keep compilation caches on scratch and share them across fresh processes.
export TRITON_CACHE_DIR="$ROOT/triton_cache"
mkdir -p "$TRITON_CACHE_DIR"
BIND=(-B /home:/home -B /scratch:/scratch)
for mount in /archivenfs /archive2; do
    if [ -d "$mount" ]; then BIND+=(-B "$mount:$mount"); fi
done
# Keep the production default thread settings, rather than tuning them here.
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
singularity exec --nv "${BIND[@]}" "$IMAGE" "$PYTHON" -m pytest -q \
    tests/unit/test_m47_11_runtime.py
for mode in baseline device cached baseline_no_checkpoint cached_no_checkpoint baseline_repeat; do
    test "$(git rev-parse HEAD)" = "$SHA"
    if ! singularity exec --nv "${BIND[@]}" "$IMAGE" "$PYTHON" -u -m scripts.benchmark_m47_11 \
        --mode "$mode" --output-dir "$OUT" --repo "$REPO" --archive-root "$DATA" \
        --reference-dir "$REFS" --train-dir "$TRAIN" --epoch "$EPOCH" \
        >"$OUT/$mode.log" 2>&1; then
        echo "Mode $mode failed; inspect $OUT/$mode.log" >&2
        if [ "$mode" = baseline ]; then exit 1; fi
    fi
done
test "$(git rev-parse HEAD)" = "$SHA"
singularity exec "${BIND[@]}" "$IMAGE" "$PYTHON" -u -m scripts.benchmark_m47_11 \
    --mode compare --output-dir "$OUT"
echo "[M47.11] reports: $OUT"
