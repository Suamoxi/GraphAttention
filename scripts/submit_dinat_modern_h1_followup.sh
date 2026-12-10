#!/bin/bash
# H1 inference-only follow-up: one stage at a time, max two tasks.
# All outputs are on scratch. No existing results or jobs are removed.
set -euo pipefail

REPO=${DINAT_MODERN_REPO:-/scratch/coop/theret/GraphAttention_modern}
ROOT=${DINAT_MODERN_ROOT:-/scratch/coop/theret/GraphAttention_runs/dinat_modernization}
RUN="$ROOT/training/dinat_modern_h1_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
PROFILE="$ROOT/qualification/momentum_prior_repartition_v1.json"
GLOBAL_PROFILE="$ROOT/qualification/h1_global_momentum_v1.json"
cd "$REPO"
test "$(git branch --show-current)" = dinat-modernization
test -z "$(git status --porcelain)"
test -f .git
test -s "$PROFILE"
test ! -e "$GLOBAL_PROFILE"
mkdir -p "$ROOT/qualification"
exec 9>"$ROOT/qualification/.h1_followup_submit.lock"
flock -n 9 || { echo "Another H1 submission is in progress" >&2; exit 2; }
queue=$(squeue -h -u "${USER:-$(id -un)}" -o '%i|%j|%T|%R')
if printf '%s\n' "$queue" | grep -Eq '\|(dinat_modern_|cedar_a9|.*[Aa]9)'; then
    printf '%s\n' "$queue" >&2
    echo "Existing modernization/A9 jobs. Finish them before launching this campaign." >&2
    exit 2
fi
# Ensure the full frozen experiment exists, and refuse partial/old outputs.
VARIANTS=(p1 p2 sweep_slow_dmid sweep_smid_dlow sweep_smid_dmid sweep_smid_dhigh sweep_shigh_dmid g1 g2)
for epoch in 350 400 450 500; do
    tag=$(printf 'epoch_%04d' "$epoch")
    test -s "$RUN/$tag.pt"
    base="$RUN/generations/m49_validation_${tag}_heun50_seed5678"
    p3="$RUN/generations/dinat_prior_repartition_${tag}_heun50_seed5678"
    for dir in "$base" "$p3"; do
        for file in summary.json physical_metrics.json generated_validation.pt; do
            test -s "$dir/$file"
        done
    done
    test -s "$p3/prior_trajectory.json"
    test -s "$p3/prior_trajectory.npz"
    test ! -e "$base/fm_time_audit.json"
    test ! -e "$base/fm_time_audit.npz"
    for variant in "${VARIANTS[@]}"; do
        dest="$RUN/generations/dinat_prior_${variant}_${tag}_heun50_seed5678"
        test ! -e "$dest" || { echo "Existing output: $dest" >&2; exit 2; }
    done
done

export DINAT_PRIOR_STUDY_SHA=$(git rev-parse HEAD)
LAUNCHER=scripts/slurm/dinat_modern_prior_study.slurm
STAMP=$(date +%Y%m%d_%H%M%S)
OUT="$ROOT/qualification/h1_followup_submission_${STAMP}_$$.txt"
printf 'sha=%s\n' "$DINAT_PRIOR_STUDY_SHA" > "$OUT"

# The studies are independent: afterany serializes them without discarding
# later diagnostics if one inference/audit task fails. G1 and G2 require
# a successful training-only mean fit. No subsequent training is queued.
submit() {
    local label=$1 job
    shift
    job=$(sbatch --parsable "$@") || { echo "Submission failed: $label" >&2; return 2; }
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]] || { echo "Invalid job ID for $label: $job" >&2; return 2; }
    printf '%s=%s\n' "$label" "$job" >> "$OUT"
    printf '%s: %s\n' "$label" "$job" >&2
    printf '%s\n' "$job"
}
FACTORIAL=$(submit factorial --gres=gpu:1 --job-name=dinat_modern_h1_factorial \
    --array=0-7%2 "$LAUNCHER" h1_factorial)
AUDIT=$(submit audit --gres=gpu:1 --dependency=afterany:"$FACTORIAL" \
    --job-name=dinat_modern_h1_audit --array=0-3%2 "$LAUNCHER" h1_audit)
SWEEP=$(submit sweep --gres=gpu:1 --dependency=afterany:"$AUDIT" \
    --job-name=dinat_modern_h1_sweep --array=0-19%2 "$LAUNCHER" h1_sweep)
FIT=$(submit global_fit --gres=gpu:0 --dependency=afterany:"$SWEEP" \
    --job-name=dinat_modern_h1_global_fit --time=01:00:00 --array=0 "$LAUNCHER" h1_global_fit)
G1=$(submit global_terminal --gres=gpu:0 --dependency=afterok:"$FIT" \
    --job-name=dinat_modern_h1_g1 --time=01:00:00 --array=0-3%2 "$LAUNCHER" h1_g1)
G2=$(submit global_drift --gres=gpu:1 --dependency="afterok:$FIT,afterany:$G1" \
    --job-name=dinat_modern_h1_g2 --array=0-3%2 "$LAUNCHER" h1_g2)
printf 'Frozen revision: %s\nSubmission record: %s\n' "$DINAT_PRIOR_STUDY_SHA" "$OUT"
