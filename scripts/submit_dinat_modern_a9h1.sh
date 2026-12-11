#!/bin/bash
# A9-H1 on the frozen periodic HIT split; original Gaussian training,
# matched P0/P3 generation. Sequential stages keep concurrency <=2.
set -euo pipefail

REPO=${DINAT_MODERN_REPO:-/scratch/coop/theret/GraphAttention_modern}
ROOT=${DINAT_MODERN_ROOT:-/scratch/coop/theret/GraphAttention_runs/dinat_modernization}
REF="$ROOT/training/dinat_modern_a9_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
RUN="$ROOT/training/dinat_modern_a9h1_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
PROFILE="$ROOT/qualification/momentum_prior_repartition_v1.json"
cd "$REPO"
test "$(git branch --show-current)" = dinat-modernization
test -z "$(git status --porcelain)"
test -f .git
test -s "$PROFILE"
test ! -e "$RUN" || { echo "Existing A9-H1 run: $RUN" >&2; exit 2; }
mkdir -p "$ROOT/qualification"
exec 9>"$ROOT/qualification/.a9h1_submit.lock"
flock -n 9 || { echo "Another A9-H1 submission is in progress" >&2; exit 2; }
queue=$(squeue -h -u "${USER:-$(id -un)}" -o '%i|%j|%T|%R')
if printf '%s\n' "$queue" | grep -Eq '\|(dinat_modern_|cedar_a9|.*[Aa]9)'; then
    printf '%s\n' "$queue" >&2
    echo "Existing modernization/A9 jobs. Finish them before launching A9-H1." >&2
    exit 2
fi
for file in epoch_0500.pt summary.json history.csv resolved_config.yaml standardizers.pt dataset_split_manifest.json; do
    test -s "$REF/$file"
done
for epoch in 350 400 450 500; do
    tag=$(printf 'epoch_%04d' "$epoch")
    test -s "$REF/$tag.pt"
    base="$REF/generations/m49_validation_${tag}_heun50_seed5678"
    for file in summary.json physical_metrics.json generated_validation.pt; do
        test -s "$base/$file"
    done
    dest="$REF/generations/dinat_prior_repartition_${tag}_heun50_seed5678"
    test ! -e "$dest" || { echo "Existing A9 P3 output: $dest" >&2; exit 2; }
done
export DINAT_PRIOR_STUDY_SHA=$(git rev-parse HEAD)
LAUNCHER=scripts/slurm/dinat_modern_prior_study.slurm
INFO=$(mktemp "$ROOT/qualification/a9h1_submission_$(date +%Y%m%d_%H%M%S)_XXXXXX.txt")
printf 'sha=%s\n' "$DINAT_PRIOR_STUDY_SHA" > "$INFO"

submit() {
    local label=$1 job
    shift
    job=$(sbatch --parsable --gres=gpu:1 "$@") || { echo "Submission failed: $label" >&2; return 2; }
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]] || { echo "Invalid job ID for $label: $job" >&2; return 2; }
    printf '%s=%s\n' "$label" "$job" >> "$INFO"
    printf '%s: %s\n' "$label" "$job" >&2
    printf '%s\n' "$job"
}

P3=$(submit a9_p3 --job-name=dinat_modern_a9_p3 --array=0-3%2 "$LAUNCHER" a9_p3)
Q=$(submit qualification --dependency=afterany:"$P3" \
    --job-name=dinat_modern_a9h1_memory --time=01:00:00 --array=0 "$LAUNCHER" a9h1_qualify)
export DINAT_PRIOR_STUDY_MEMORY_JOB="$Q"
T=$(submit training_250 --dependency=afterok:"$Q" \
    --job-name=dinat_modern_a9h1_train250 --time=12:00:00 --array=0 "$LAUNCHER" a9h1_train250)
T2=$(submit training_500 --dependency=afterok:"$T" \
    --job-name=dinat_modern_a9h1_train500 --time=12:00:00 --array=0 "$LAUNCHER" a9h1_train500)
E=$(submit generation_p0 --dependency=afterok:"$T2" \
    --job-name=dinat_modern_a9h1_eval --array=0-9%2 "$LAUNCHER" a9h1_eval)
EP3=$(submit generation_p3 --dependency=afterok:"$E" \
    --job-name=dinat_modern_a9h1_p3 --array=0-3%2 "$LAUNCHER" a9h1_p3)
printf 'Frozen revision: %s\nRun: %s\nSubmission record: %s\n' "$DINAT_PRIOR_STUDY_SHA" "$RUN" "$INFO"
