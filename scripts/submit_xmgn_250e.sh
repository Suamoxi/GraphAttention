#!/usr/bin/env bash
# Submit two independent training -> evaluation chains. No GPU on login node.
set -euo pipefail
export XMGN_REPO=${XMGN_REPO:-/scratch/coop/theret/GraphAttention_xmgn}
export XMGN_ROOT=${XMGN_ROOT:-/scratch/coop/theret/GraphAttention_runs/xmgn}
cd "$XMGN_REPO"
[[ "$(git symbolic-ref --short HEAD)" == x-meshgraphnet ]] || { echo "Wrong branch" >&2; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo "Dirty checkout" >&2; exit 2; }
export XMGN_EXPECTED_SHA=$(git rev-parse HEAD)
export XMGN_MODE=start
export XMGN_MAX_EPOCHS=250
export XMGN_EVAL_BATCH_SIZE=8
CAMPAIGN="$XMGN_ROOT/campaigns/m49_xmgn_250e_v1"
name_for() {
    printf 'm49_%s_periodic_fp32_h128_l10_b1_a16_ac_seed42_250e_v1' "$1"
}
mkdir -p "$XMGN_ROOT/campaigns"
for variant in mgn xmgn; do
    run_name=$(name_for "$variant")
    [[ ! -e "$XMGN_ROOT/training/$run_name" ]] || {
        echo "Run already exists: $run_name; use explicit resume, not this launcher" >&2; exit 2;
    }
done
mkdir "$CAMPAIGN" || {
    echo "Campaign already submitted or partially submitted; inspect $CAMPAIGN/jobs.tsv" >&2; exit 2;
}
printf 'variant\tstage\tjob_id\tdependency\trun_name\n' > "$CAMPAIGN/jobs.tsv"
printf 'git_sha=%s\nrepo=%s\nsubmitted=%s\n' "$XMGN_EXPECTED_SHA" "$XMGN_REPO" "$(date -Is)" \
    > "$CAMPAIGN/provenance.txt"
submit() {
    local result
    result=$(sbatch --parsable "$@") || return
    result=${result%%;*}
    [[ "$result" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch output: $result" >&2; return 2; }
    printf '%s' "$result"
}
for variant in mgn xmgn; do
    export XMGN_VARIANT="$variant"
    export XMGN_RUN_NAME=$(name_for "$variant")
    train=$(submit --job-name="xmgn_${variant}_train" scripts/slurm/xmgn_m49_train.slurm)
    printf '%s\ttrain\t%s\t-\t%s\n' "$variant" "$train" "$XMGN_RUN_NAME" | tee -a "$CAMPAIGN/jobs.tsv"
    eval_job=$(submit --job-name="xmgn_${variant}_eval" \
        --dependency="afterok:$train" --kill-on-invalid-dep=yes scripts/slurm/xmgn_m49_eval.slurm)
    printf '%s\teval\t%s\tafterok:%s\t%s\n' "$variant" "$eval_job" "$train" "$XMGN_RUN_NAME" | tee -a "$CAMPAIGN/jobs.tsv"
done
printf 'Campaign manifest: %s/jobs.tsv\n' "$CAMPAIGN"
