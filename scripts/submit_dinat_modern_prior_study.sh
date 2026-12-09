#!/bin/bash
# Submit the entire new campaign once, with a global cap of two tasks.
# All outputs are on scratch. No jobs or existing files are cancelled/deleted.
set -euo pipefail

REPO=${DINAT_MODERN_REPO:-/scratch/coop/theret/GraphAttention_modern}
ROOT=${DINAT_MODERN_ROOT:-/scratch/coop/theret/GraphAttention_runs/dinat_modernization}
TRAIN_ROOT="$ROOT/training"
cd "$REPO"
test "$(git branch --show-current)" = dinat-modernization
test -z "$(git status --porcelain)"
test -f .git
test -s "$ROOT/qualification/momentum_prior_repartition_v1.json"
test -d /scratch/coop/theret/GraphAttention_runs
queue=$(squeue -h -u "${USER:-$(id -un)}" -o '%i|%j|%T|%R')
if printf '%s\n' "$queue" | grep -Eq '\|dinat_modern_'; then
    printf '%s\n' "$queue" >&2
    echo "Existing modernization jobs; finish or explicitly cancel obsolete jobs first." >&2
    exit 2
fi
for variant in p4 h1; do
    run="$TRAIN_ROOT/dinat_modern_${variant}_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
    test ! -e "$run" || { echo "Existing run: $run" >&2; exit 2; }
done
for arm in a2 a7; do
    run="$TRAIN_ROOT/dinat_modern_${arm}_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
    for epoch in 400 450 475; do
        ckpt=$(printf 'epoch_%04d' "$epoch")
        test -s "$run/$ckpt.pt"
        test -s "$run/generations/m49_validation_${ckpt}_heun50_seed5678/physical_metrics.json"
        test -s "$run/generations/m49_validation_${ckpt}_heun50_seed5678/generated_validation.pt"
        for variant in p1 p2; do
            test ! -e "$run/generations/dinat_prior_${variant}_${ckpt}_heun50_seed5678"
        done
    done
done
mkdir -p "$ROOT/qualification"
export DINAT_PRIOR_STUDY_SHA=$(git rev-parse HEAD)
LAUNCHER=scripts/slurm/dinat_modern_prior_study.slurm
# One stage at a time: an array limit is global to this staged campaign,
# not a user-wide scheduler limit for independently submitted jobs.
INFER=$(sbatch --parsable --job-name=dinat_modern_prior_ablation --array=0-11%2 "$LAUNCHER" inference)
INFER=${INFER%%;*}
echo "P1/P2 inference: $INFER"
MEMORY=$(sbatch --parsable --dependency=afterany:"$INFER" --job-name=dinat_modern_prior_memory \
    --time=01:00:00 --array=0-1%2 "$LAUNCHER" qualify)
MEMORY=${MEMORY%%;*}
echo "P4/H1 qualification: $MEMORY"
export DINAT_PRIOR_STUDY_MEMORY_JOB="$MEMORY"
TRAIN=$(sbatch --parsable --dependency=afterok:"$MEMORY" --job-name=dinat_modern_prior_train \
    --time=12:00:00 --array=0-1%2 "$LAUNCHER" train)
TRAIN=${TRAIN%%;*}
echo "P4/H1 training: $TRAIN"
EVAL=$(sbatch --parsable --dependency=afterok:"$TRAIN" --job-name=dinat_modern_prior_eval \
    --array=0-19%2 "$LAUNCHER" eval)
EVAL=${EVAL%%;*}
echo "P4/H1 generation: $EVAL"
echo "Frozen Git revision: $DINAT_PRIOR_STUDY_SHA"
STAMP=$(date +%Y%m%d_%H%M%S)
OUT="$ROOT/qualification/prior_study_submission_${STAMP}_${INFER}.txt"
printf 'sha=%s\ninference=%s\nmemory=%s\ntraining=%s\nevaluation=%s\n' \
    "$DINAT_PRIOR_STUDY_SHA" "$INFER" "$MEMORY" "$TRAIN" "$EVAL" > "$OUT"
echo "Submission record: $OUT"
