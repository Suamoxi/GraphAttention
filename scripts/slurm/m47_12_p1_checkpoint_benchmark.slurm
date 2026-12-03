#!/usr/bin/env bash
#SBATCH --job-name=m47_12_p1_bench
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
ROOT=${M47_12_ROOT:-/scratch/coop/theret/GraphAttention_runs/m47_12}
PART="$ROOT/partition_scratch/job_${1:?P1 run ID required}"
OUT="$ROOT/checkpoint_benchmark/job_$SLURM_JOB_ID"
cd "$REPO"
test -z "$(git status --porcelain)"
if [ -n "${M47_LONG_SHA:-}" ]; then
    test "$(git rev-parse HEAD)" = "$M47_LONG_SHA" || { echo "Submitted M47 revision changed" >&2; exit 2; }
fi
test -s "$PART/epoch_0100.pt"
mkdir -p "$ROOT/checkpoint_benchmark" "$ROOT/triton_cache"
mkdir "$OUT"
export TRITON_CACHE_DIR="$ROOT/triton_cache"
BIND=(-B /home:/home -B /scratch:/scratch)
for mount in /archivenfs /archive2; do
    if [ -d "$mount" ]; then BIND+=(-B "$mount:$mount"); fi
done
run_gpu() {
    singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" "$IMAGE" "$PYTHON" "$@"
}
ARGS=(--repo "$REPO" --train-dir "$TRAIN" --partition-dir "$PART" --output-dir "$OUT"
      --archive-root "${M47_10_ARCHIVE_ROOT:-/archivenfs/phlusim/HIT_DNS_COMP}"
      --reference-dir "${M47_10_REFS:-/scratch/coop/theret/GraphAttention_runs/m47_physical_conditions/case_references}")
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
for mode in baseline no_checkpoint baseline_repeat; do
    if ! run_gpu -u -m scripts.benchmark_m47_12_p1 "${ARGS[@]}" --mode "$mode" >"$OUT/$mode.log" 2>&1; then
        echo "Mode $mode failed: $OUT/$mode.log" >&2
        if [ "$mode" = baseline ]; then exit 1; fi
    fi
done
run_gpu -u -m scripts.benchmark_m47_12_p1 "${ARGS[@]}" --mode compare
echo "P1 benchmark: $OUT"
