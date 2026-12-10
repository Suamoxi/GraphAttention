#!/usr/bin/env bash
# Two 250-epoch training phases and two evaluation phases per backbone.
# --extend-250: continue the earlier completed 250e_v1 runs instead.
set -euo pipefail

MODE=fresh
if [[ $# == 1 && "$1" == --extend-250 ]]; then
    MODE=extend250
elif [[ $# != 0 ]]; then
    echo "Usage: $0 [--extend-250]" >&2; exit 2
fi
export XMGN_REPO=${XMGN_REPO:-/scratch/coop/theret/GraphAttention_xmgn}
export XMGN_ROOT=${XMGN_ROOT:-/scratch/coop/theret/GraphAttention_runs/xmgn}
cd "$XMGN_REPO"
[[ "$(git symbolic-ref --short HEAD)" == x-meshgraphnet ]] || { echo "Wrong branch" >&2; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo "Dirty checkout" >&2; exit 2; }
export XMGN_EXPECTED_SHA=$(git rev-parse HEAD)
export XMGN_EVAL_BATCH_SIZE=8

# Do not create a competing chain for an already active campaign.
queue=$(squeue -h -u "${USER:-$(id -un)}" -o '%j')
if grep -qiE '(^|[_-])(xmgn|mgn)([_-]|$)' <<< "$queue"; then
    echo "Existing X-MGN/MGN jobs are pending or running; finish those first." >&2
    exit 2
fi
SUFFIX=500e_v1
if [[ "$MODE" == extend250 ]]; then SUFFIX=250e_v1; fi
CAMPAIGN="$XMGN_ROOT/campaigns/m49_xmgn_500e_${MODE}_v1"
name_for() {
    printf 'm49_%s_periodic_fp32_h128_l10_b1_a16_ac_seed42_%s' "$1" "$SUFFIX"
}
# Check both arms before submitting anything.
for variant in mgn xmgn; do
    name=$(name_for "$variant")
    dir="$XMGN_ROOT/training/$name"
    if [[ "$MODE" == fresh ]]; then
        [[ ! -e "$dir" ]] || { echo "Run already exists: $dir" >&2; exit 2; }
        old="$XMGN_ROOT/training/m49_${variant}_periodic_fp32_h128_l10_b1_a16_ac_seed42_250e_v1"
        [[ ! -e "$old" ]] || { echo "Existing 250e run: use --extend-250 after completion" >&2; exit 2; }
    else
        for f in last.pt epoch_0250.pt summary.json resolved_config.yaml dataset_split_manifest.json; do
            test -s "$dir/$f" || { echo "Missing completed 250e artifact: $dir/$f" >&2; exit 2; }
        done
        [[ ! -e "$dir/epoch_0500.pt" ]] || { echo "500e milestone already exists: $dir" >&2; exit 2; }
    fi
done
mkdir -p "$XMGN_ROOT/campaigns"
mkdir "$CAMPAIGN" || {
    echo "Campaign already submitted or partially submitted; inspect $CAMPAIGN/jobs.tsv" >&2; exit 2;
}
printf 'variant\tstage\tjob_id\tdependency\trun_name\n' > "$CAMPAIGN/jobs.tsv"
printf 'git_sha=%s\nrepo=%s\nmode=%s\nsubmitted=%s\n' \
    "$XMGN_EXPECTED_SHA" "$XMGN_REPO" "$MODE" "$(date -Is)" > "$CAMPAIGN/provenance.txt"
submit() {
    local result
    result=$(sbatch --parsable "$@") || return
    result=${result%%;*}
    [[ "$result" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch output: $result" >&2; return 2; }
    printf '%s' "$result"
}
record() {
    printf '%s\t%s\t%s\t%s\t%s\n' "$XMGN_VARIANT" "$1" "$2" "$3" "$XMGN_RUN_NAME" | tee -a "$CAMPAIGN/jobs.tsv"
}
for variant in mgn xmgn; do
    export XMGN_VARIANT="$variant"
    export XMGN_RUN_NAME=$(name_for "$variant")
    run="$XMGN_ROOT/training/$XMGN_RUN_NAME"
    dep=()
    previous=-
    if [[ "$MODE" == fresh ]]; then
        export XMGN_MODE=start XMGN_MAX_EPOCHS=250
        first=$(submit --job-name="xmgn_${variant}_train250" scripts/slurm/xmgn_m49_train.slurm)
        record train250 "$first" -
        previous="afterok:$first"
        dep=(--dependency="$previous" --kill-on-invalid-dep=yes)
    fi
    export XMGN_MODE=resume XMGN_MAX_EPOCHS=500
    second=$(submit --job-name="xmgn_${variant}_train500" "${dep[@]}" scripts/slurm/xmgn_m49_train.slurm)
    record train500 "$second" "$previous"

    # Existing successful 250e evaluations need not run again.
    needs_early=0
    for epoch in 50 100 150 200 250; do
        tag=$(printf '%04d' "$epoch")
        [[ -s "$run/generations/m49_validation_epoch_${tag}_heun50_seed5678/physical_metrics.json" ]] || needs_early=1
    done
    previous="afterok:$second"
    if ((needs_early)); then
        export XMGN_EVAL_EPOCHS="50 100 150 200 250"
        early=$(submit --job-name="xmgn_${variant}_eval250" --dependency="$previous" \
            --kill-on-invalid-dep=yes scripts/slurm/xmgn_m49_eval.slurm)
        record eval250 "$early" "$previous"
        previous="afterok:$early"
    fi
    export XMGN_EVAL_EPOCHS="300 350 400 450 500"
    late=$(submit --job-name="xmgn_${variant}_eval500" --dependency="$previous" \
        --kill-on-invalid-dep=yes scripts/slurm/xmgn_m49_eval.slurm)
    record eval500 "$late" "$previous"
done
printf 'Campaign manifest: %s/jobs.tsv\n' "$CAMPAIGN"
