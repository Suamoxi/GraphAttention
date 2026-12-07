#!/usr/bin/env bash
set -euo pipefail
export M47_13_PHASE="${1:-trajectory}"
case "$M47_13_PHASE" in
    trajectory|diversity) ARRAY=0-23 ;;
    intervention) ARRAY=0-5 ;;
    *) echo "Use trajectory, diversity or intervention" >&2; exit 2 ;;
esac
export M47_13_REPO="$(git rev-parse --show-toplevel)"
cd "$M47_13_REPO"
test "$(git branch --show-current)" = main
test -z "$(git status --porcelain)"
export M47_13_SHA="$(git rev-parse HEAD)"
ROOT=/scratch/coop/theret/GraphAttention_runs
A3="$ROOT/m47_10_relative_periodic/a3/train_s42"
P1="$ROOT/m47_12/partition_scratch/job_526110"
for f in "$A3/epoch_0200.pt" "$A3/epoch_0250.pt" "$A3/epoch_0300.pt" \
         "$A3/epoch_0050.pt" "$A3/epoch_0100.pt" \
         "$P1/epoch_0250.pt" "$P1/epoch_0300.pt"; do
    test -s "$f" || { echo "Missing $f" >&2; exit 1; }
done
mkdir -p "$ROOT/m47_13/campaigns"
exec 9>"$ROOT/m47_13/submit.lock"
flock -n 9 || exit 1
pending=$(squeue -h -u "$USER" -n m47_13_eval,m47_13_preflight,m47_13_collect -o '%i %j %T')
if [[ -n "$pending" ]]; then
    printf 'Existing M47.13 jobs; refusing duplicate or concurrent phases:\n%s\n' "$pending" >&2
    exit 1
fi
export M47_13_CAMPAIGN=$(mktemp -d "$ROOT/m47_13/campaigns/m47_13_${M47_13_PHASE}_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
mkdir "$M47_13_CAMPAIGN/slurm"
SUB="$M47_13_CAMPAIGN/submission.txt"
printf 'revision=%s\nrepo=%s\ncampaign=%s\nphase=%s\narray=%s%%2\n' \
    "$M47_13_SHA" "$M47_13_REPO" "$M47_13_CAMPAIGN" "$M47_13_PHASE" "$ARRAY" > "$SUB"
submit() { local id; id=$(sbatch --parsable "$@"); printf '%s\n' "${id%%;*}"; }
pre=$(submit --job-name=m47_13_preflight --output="$M47_13_CAMPAIGN/slurm/preflight_%j.out" --error="$M47_13_CAMPAIGN/slurm/preflight_%j.err" scripts/slurm/m47_13_cpu.slurm preflight)
echo "preflight=$pre" | tee -a "$SUB"
eval=$(submit --dependency="afterok:$pre" --kill-on-invalid-dep=yes --array="$ARRAY%2" \
    --output="$M47_13_CAMPAIGN/slurm/eval_%A_%a.out" --error="$M47_13_CAMPAIGN/slurm/eval_%A_%a.err" scripts/slurm/m47_13_eval.slurm)
echo "evaluation=$eval" | tee -a "$SUB"
collect=$(submit --job-name=m47_13_collect --dependency="afterany:$pre:$eval" \
    --output="$M47_13_CAMPAIGN/slurm/collect_%j.out" --error="$M47_13_CAMPAIGN/slurm/collect_%j.err" scripts/slurm/m47_13_cpu.slurm collect "$pre" "$eval")
echo "collector=$collect" | tee -a "$SUB"
echo "UPLOAD: $ROOT/m47_13/analysis_bundles/$(basename "$M47_13_CAMPAIGN")_${M47_13_PHASE}.zip"
