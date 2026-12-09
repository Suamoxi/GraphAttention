#!/bin/bash
# Lightweight diagnostics only; fields, checkpoints and caches stay on scratch.
set -euo pipefail
BASE=$(realpath /scratch/coop/theret/GraphAttention_runs/m49_scalability/cedar_resolution)
OUT=$(realpath "${1:?Usage: collect_cedar_a9_mixed.sh CAMPAIGN_DIR}")
[[ "$OUT" == "$BASE"/mixed_a9_* ]] || exit 2
test -s "$OUT/jobs.txt"
JOBS=$(cut -d= -f2 "$OUT/jobs.txt" | paste -sd, -)
sacct -j "$JOBS" -P --format=JobID,JobName,State,Elapsed,ExitCode,AllocTRES > "$OUT/job_accounting.txt"
DEST=$(mktemp -d "$BASE/mixed_report_$(date +%Y%m%d_%H%M%S)_XXXXXX")
# Copy a snapshot of text artifacts so actively appended Slurm logs do not
# make tar fail with "file changed as we read it". Exclude temporary files.
(
    cd "$OUT"
    find . -type f \( -name '*.json' -o -name '*.csv' -o -name '*.yaml' -o -name '*.txt' -o -name '*.out' -o -name '*.err' \) \
        -not -path './cache/*' -not -path './locks/*' -print0 |
    while IFS= read -r -d '' p; do
        mkdir -p "$DEST/$(dirname "$p")"
        if ! cp -- "$p" "$DEST/$p"; then
            printf 'Skipped concurrently replaced file: %s\n' "$p" >&2
        fi
    done
)
(
    cd "$OUT"
    find training -type f -name 'epoch_*.pt' -printf '%p %s bytes\n' | sort
) > "$DEST/checkpoint_inventory.txt" 2>/dev/null || true
(cd "$BASE" && zip -qr -6 "${DEST##*/}.zip" "${DEST##*/}")
unzip -tq "$DEST.zip"
echo "UPLOAD: $DEST.zip"
