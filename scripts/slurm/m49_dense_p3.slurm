#!/bin/bash
#SBATCH --job-name=m49_dense_p3
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%j.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%j.err
set -euo pipefail

REPO=${M49_REPO:-/scratch/coop/theret/GraphAttention}
IMAGE=${M49_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${M49_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
RUNS=/scratch/coop/theret/GraphAttention_runs
RUN="$RUNS/m49_periodic_full/training/m49_pfull_rope_fp32_h128_l10_h4_seed42_blocked50"
ROOT="$RUNS/dinat_modernization"
SPARSE="$ROOT/training/dinat_modern_a9_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50/generations/dinat_prior_repartition_epoch_0400_heun50_seed5678"
PROFILE="$ROOT/qualification/momentum_prior_repartition_v1.json"
EPOCH=300
DEST="$RUN/generations/m49_dense_p3_epoch_0300_heun50_seed5678"
cd "$REPO"
test "$(git branch --show-current)" = main
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "${M49_DENSE_P3_SHA:?freeze main revision before submission}"
test -s "$PROFILE"
test -s "$RUN/epoch_0300.pt"
for file in summary.json physical_metrics.json generated_validation.pt; do
    test -s "$RUN/generations/m49_validation_epoch_0300_heun50_seed5678/$file"
done
for file in prior_trajectory.json prior_trajectory.npz physical_metrics.json generated_validation.pt; do
    test -s "$SPARSE/$file"
done
test ! -e "$DEST" || { echo "Existing output: $DEST" >&2; exit 2; }
CACHE="$RUNS/m49_periodic_full/compiler_cache/dense_p3_$SLURM_JOB_ID"
mkdir -p "$CACHE/triton" "$CACHE/inductor" "$CACHE/xdg" "$RUNS/m49_periodic_full/qualification"
exec 9>"$RUNS/m49_periodic_full/qualification/dense_p3_0300.lock"
flock -n 9 || { echo "Dense P3 inference already locked" >&2; exit 2; }
BIND=(-B /home -B /scratch -B /gpfs-calypso/scratch:/gpfs-calypso/scratch)
test "$(singularity exec "${BIND[@]}" "$IMAGE" git -C "$REPO" rev-parse HEAD)" = "$M49_DENSE_P3_SHA"
run() {
    singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" \
        --env OMP_NUM_THREADS=4 --env OPENBLAS_NUM_THREADS=4 \
        --env PYTHONDONTWRITEBYTECODE=1 --env "TRITON_CACHE_DIR=$CACHE/triton" \
        --env "TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor" --env "XDG_CACHE_HOME=$CACHE/xdg" \
        "$IMAGE" "$PYTHON" -u "$@"
}
printf 'main_sha=%s\njob_id=%s\nrun=%s\nsparse_control=%s\n' \
    "$M49_DENSE_P3_SHA" "$SLURM_JOB_ID" "$RUN" "$SPARSE" \
    > "$RUNS/m49_periodic_full/qualification/dense_p3_${SLURM_JOB_ID}.txt"
run -m scripts.m49_dense_p3 --self-test
run -m scripts.m49_dense_p3 --run-dir "$RUN" --profile "$PROFILE" --sparse-p3 "$SPARSE" --epoch "$EPOCH"
test -s "$DEST/physical_metrics.json"
test -s "$DEST/prior_trajectory.npz"
printf 'Dense P3 results: %s\n' "$DEST"
