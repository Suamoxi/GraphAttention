#!/usr/bin/env bash
# Explicitly resume the existing three M47.10 arms on a clean main checkout.
# Refresh exact-revision preflight reports; archive prior evidence first.
set -euo pipefail
REPO=${M47_10_REPO:-/scratch/coop/theret/GraphAttention}
ROOT=${M47_10_ROOT:-/scratch/coop/theret/GraphAttention_runs/m47_10_relative_periodic}
cd "$REPO"
test "$(git branch --show-current)" = main
test -z "$(git status --porcelain)"
for arm in a1 a2 a3; do
    test -s "$ROOT/$arm/train_s42/last.pt"
    test -s "$ROOT/$arm/train_s42/run_signature.json"
    if ! flock -n "$ROOT/$arm/train.lock" true; then
        echo "Active $arm training lock; refusing resubmission" >&2
        exit 2
    fi
done
if [ -d "$ROOT/preflight" ]; then
    archive="$ROOT/preflight_archive/$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir -p "$ROOT/preflight_archive"
    mkdir "$archive"
    for report in mesh gpu ready; do
        if [ -f "$ROOT/preflight/$report.json" ]; then
            cp -p "$ROOT/preflight/$report.json" "$archive/"
        fi
    done
fi
export M47_10_REVIEWED_RESUME=1
exec bash scripts/slurm/m47_10_submit_all.sh
