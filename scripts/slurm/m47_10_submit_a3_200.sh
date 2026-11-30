#!/usr/bin/env bash
# Continue A3 only: 100 -> 150 -> 200. Each GPU allocation <=12 hours.
# Submit fresh exact-revision preflights, retain immutable milestones, then collect.
set -euo pipefail
REPO=${M47_10_REPO:-/scratch/coop/theret/GraphAttention}
ROOT=${M47_10_ROOT:-/scratch/coop/theret/GraphAttention_runs/m47_10_relative_periodic}
TRAIN="$ROOT/a3/train_s42"
cd "$REPO"
test "$(git branch --show-current)" = main
test -z "$(git status --porcelain)"
for name in run_signature.json last.pt best.pt epoch_0100.pt standardizers.pt; do
    test -s "$TRAIN/$name" || { echo "Missing $TRAIN/$name" >&2; exit 2; }
done
if [ -s "$TRAIN/epoch_0200.pt" ]; then
    echo "Epoch 200 already exists. Collect: sbatch scripts/slurm/m47_collect_analysis.slurm m47_10"
    exit 0
fi
flock -n "$ROOT/a3/train.lock" true || {
    echo "A3 training lock is active; refusing concurrent continuation" >&2; exit 2;
}
# Avoid duplicate chains while previous jobs (including queued jobs) exist.
pending=$(squeue -h -u "$USER" -n m47_10_mesh,m47_10_gpu,m47_10_a3 -o '%i %j %T')
if [ -n "$pending" ]; then
    printf 'Existing M47.10 training/preflight jobs; wait or inspect before resubmission:\n%s\n' "$pending" >&2
    exit 2
fi
if [ -d "$ROOT/preflight" ]; then
    archive="$ROOT/preflight_archive/$(date -u +%Y%m%dT%H%M%SZ)_a3_200"
    mkdir -p "$ROOT/preflight_archive"
    mkdir "$archive"
    for report in mesh gpu ready; do
        if [ -f "$ROOT/preflight/$report.json" ]; then
            cp -p "$ROOT/preflight/$report.json" "$archive/"
        fi
    done
fi
export M47_10_REVIEWED_RESUME=1
submit_id() {
    local id
    id=$(sbatch --parsable "$@") || { echo "Failed submission: $*" >&2; return 1; }
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]] || { echo "Unexpected Slurm ID: $id" >&2; return 2; }
    printf '%s\n' "$id"
}
mesh=$(submit_id scripts/slurm/m47_10_mesh_preflight.slurm)
echo "CPU mesh preflight: $mesh"
gpu=$(submit_id --dependency="afterok:$mesh" --kill-on-invalid-dep=yes scripts/slurm/m47_10_gpu_preflight.slurm)
echo "GPU preflight: $gpu"
jobs=("$mesh" "$gpu")
dep="$gpu"
if [ ! -s "$TRAIN/epoch_0150.pt" ]; then
    first=$(submit_id --dependency="afterok:$dep" --kill-on-invalid-dep=yes scripts/slurm/m47_10_train_a3.slurm 150)
    echo "A3 to 150: $first"
    jobs+=("$first")
    dep="$first"
else
    echo "Epoch 150 exists; skipping first stage."
fi
second=$(submit_id --dependency="afterok:$dep" --kill-on-invalid-dep=yes scripts/slurm/m47_10_train_a3.slurm 200)
echo "A3 to 200: $second"
jobs+=("$second")
dependencies=$(IFS=:; echo "${jobs[*]}")
collect=$(submit_id --dependency="afterany:$dependencies" scripts/slurm/m47_collect_analysis.slurm m47_10 --training-jobs "${jobs[@]}")
echo "Collection job: $collect"
printf 'Training/preflight IDs: %s\nRevision: %s\nZIP directory: %s/analysis_bundles/\n' "${jobs[*]}" "$(git rev-parse HEAD)" "$ROOT"
echo "If a stage times out, inspect the logs; resubmit this launcher once its jobs are terminal."
