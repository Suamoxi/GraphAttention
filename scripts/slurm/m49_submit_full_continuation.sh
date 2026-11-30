#!/bin/bash
# Submit sequential cumulative Full DiT targets, using the existing run.
set -euo pipefail
REPO=${M49_REPO:-/scratch/coop/theret/GraphAttention}
cd "$REPO"
[[ "$(git symbolic-ref --short HEAD)" == main && -z "$(git status --porcelain)" ]] || {
    echo "Use a clean main checkout"; exit 2;
}
if [[ $# == 0 ]]; then
    set -- 125 150 175 200 225 250
fi
PREVIOUS=0
for TARGET in "$@"; do
    [[ "$TARGET" =~ ^[1-9][0-9]{0,3}$ ]] && (( TARGET > PREVIOUS && TARGET <= 1000 )) || {
        echo "Targets must be increasing cumulative epochs in [1,1000]"; exit 2;
    }
    if (( PREVIOUS > 0 && TARGET-PREVIOUS > 25 )); then
        echo "Stages must be at most 25 epochs apart"; exit 2
    fi
    PREVIOUS=$TARGET
done
ACTIVE=$(squeue -h -u "$USER" -n m49_full_resume,m49_full_train -o "%i %j %T")
if [[ -n "$ACTIVE" ]]; then
    printf 'Existing Full DiT training jobs; inspect before resubmitting:\n%s\n' "$ACTIVE"
    exit 2
fi
export M49_REPO="$REPO" M49_CONTINUE_MIGRATED=1 M49_ACCEPT_REVIEWED_MISSING_GIT=1
PREVIOUS_JOB=
for TARGET in "$@"; do
    DEP=()
    if [[ -n "$PREVIOUS_JOB" ]]; then
        DEP=(--dependency="afterok:$PREVIOUS_JOB" --kill-on-invalid-dep=yes)
    fi
    JOB=$(M49_MAX_EPOCHS="$TARGET" sbatch --parsable "${DEP[@]}" scripts/slurm/m49_full_resume.slurm)
    PREVIOUS_JOB=${JOB%%;*}
    printf 'Cumulative target %s -> job %s\n' "$TARGET" "$PREVIOUS_JOB"
done
