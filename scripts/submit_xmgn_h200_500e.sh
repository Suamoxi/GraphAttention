#!/usr/bin/env bash
# Parameter-matched MGN/X-MGN. Two independent chains; one allocation
# per backbone can run at a time. Submit from the login node.
set -euo pipefail
export XMGN_REPO=${XMGN_REPO:-/scratch/coop/theret/GraphAttention_xmgn}
export XMGN_ROOT=${XMGN_ROOT:-/scratch/coop/theret/GraphAttention_runs/xmgn}
cd "$XMGN_REPO"
[[ "$(git symbolic-ref --short HEAD)" == x-meshgraphnet ]] || { echo "Wrong branch" >&2; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo "Dirty checkout" >&2; exit 2; }
export XMGN_EXPECTED_SHA=$(git rev-parse HEAD)
export XMGN_HIDDEN_DIM=200 XMGN_EVAL_BATCH_SIZE=8
queue=$(squeue -h -u "${USER:-$(id -un)}" -o '%j')
if grep -qiE '(^|[_-])(xmgn|mgn)([_-]|$)' <<< "$queue"; then
    echo "Existing X-MGN/MGN jobs are pending or running; finish those first." >&2
    exit 2
fi
CAMPAIGN="$XMGN_ROOT/campaigns/m49_xmgn_h200_500e_v1"
name_for() {
    printf 'm49_%s_periodic_fp32_h200_l10_b1_a16_ac_seed42_500e_v1' "$1"
}
for variant in mgn xmgn; do
    name=$(name_for "$variant")
    [[ ! -e "$XMGN_ROOT/training/$name" ]] || {
        echo "Run already exists: $name" >&2; exit 2;
    }
done
mkdir -p "$XMGN_ROOT/campaigns"
mkdir "$CAMPAIGN" || {
    echo "Campaign already submitted or partially submitted; inspect $CAMPAIGN/jobs.tsv" >&2; exit 2;
}
printf 'variant\tstage\tjob_id\tdependency\trun_name\n' > "$CAMPAIGN/jobs.tsv"
printf 'git_sha=%s\nrepo=%s\nsubmitted=%s\nhidden_dim=200\n' \
    "$XMGN_EXPECTED_SHA" "$XMGN_REPO" "$(date -Is)" > "$CAMPAIGN/provenance.txt"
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
    export XMGN_MODE=start XMGN_MAX_EPOCHS=1
    prior=$(submit --job-name="xmgn_${variant}_h200_qualify" scripts/slurm/xmgn_h200_qualify.slurm)
    record qualify "$prior" -
    export XMGN_MODE=resume
    for target in 100 200 300 400 500; do
        export XMGN_MAX_EPOCHS="$target"
        dep="afterok:$prior"
        job=$(submit --job-name="xmgn_${variant}_h200_train$target" \
            --dependency="$dep" --kill-on-invalid-dep=yes scripts/slurm/xmgn_m49_train.slurm)
        record "train$target" "$job" "$dep"
        prior="$job"
    done
    for target in 250 500; do
        if [[ "$target" == 250 ]]; then
            export XMGN_EVAL_EPOCHS="50 100 150 200 250"
        else
            export XMGN_EVAL_EPOCHS="300 350 400 450 500"
        fi
        dep="afterok:$prior"
        job=$(submit --job-name="xmgn_${variant}_h200_eval$target" \
            --dependency="$dep" --kill-on-invalid-dep=yes scripts/slurm/xmgn_m49_eval.slurm)
        record "eval$target" "$job" "$dep"
        prior="$job"
    done
done
printf 'Campaign manifest: %s/jobs.tsv\n' "$CAMPAIGN"
