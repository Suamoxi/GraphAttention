#!/usr/bin/env bash
#SBATCH --job-name=m47_12_partition
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%j.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%j.err
set -euo pipefail
REPO=${M47_10_REPO:-/scratch/coop/theret/GraphAttention}
IMAGE=${M47_10_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${M47_10_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
TRAIN=${M47_12_TRAIN_DIR:-/scratch/coop/theret/GraphAttention_runs/m47_10_relative_periodic/a3/train_s42}
ROOT=${M47_12_ROOT:-/scratch/coop/theret/GraphAttention_runs/m47_12}
TARGET=${1:?Stage target required}
case "$TARGET" in 50|100|150|200|250|300) ;; *) exit 2;; esac
if (( TARGET > 100 )); then
    test -n "${2:-}" || { echo "Extended stage requires existing P1 run ID" >&2; exit 2; }
fi
RUN_ID=${2:-$SLURM_JOB_ID}
[[ "$RUN_ID" =~ ^[0-9]+$ ]]
OUT="$ROOT/partition_scratch/job_$RUN_ID"
cd "$REPO"
test -z "$(git status --porcelain)"
if [ -n "${M47_LONG_SHA:-}" ]; then
    test "$(git rev-parse HEAD)" = "$M47_LONG_SHA" || { echo "Submitted M47 revision changed" >&2; exit 2; }
fi
test -s "$TRAIN/epoch_0100.pt"
test -s "$TRAIN/epoch_0050.pt"
mkdir -p "$ROOT/partition_scratch" "$ROOT/triton_cache"
exec 9>"$ROOT/partition_scratch/job_$RUN_ID.lock"
flock -n 9 || { echo "Partition run is locked" >&2; exit 2; }
export TRITON_CACHE_DIR="$ROOT/triton_cache"
BIND=(-B /home:/home -B /scratch:/scratch)
for mount in /archivenfs /archive2; do
    if [ -d "$mount" ]; then BIND+=(-B "$mount:$mount"); fi
done
run_gpu() {
    singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" "$IMAGE" "$PYTHON" "$@"
}
ARGS=()
if [ "$RUN_ID" != "$SLURM_JOB_ID" ]; then
    test -s "$OUT/last.pt"
    ARGS+=(--resume)
fi
run_gpu -m pytest -q tests/unit/test_m47_12_partition.py
run_gpu -u -m scripts.m47_12_partition --repo "$REPO" --train-dir "$TRAIN" \
    --archive-root "${M47_10_ARCHIVE_ROOT:-/archivenfs/phlusim/HIT_DNS_COMP}" \
    --reference-dir "${M47_10_REFS:-/scratch/coop/theret/GraphAttention_runs/m47_physical_conditions/case_references}" \
    --target-epoch "$TARGET" --output-dir "$OUT" "${ARGS[@]}"
test -s "$OUT/$(printf 'epoch_%04d.pt' "$TARGET")"
echo "M47.12-P training: $OUT"
