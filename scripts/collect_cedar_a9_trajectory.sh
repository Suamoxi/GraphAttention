#!/bin/bash
# Collect only analysis receipts and text statistics, not feature arrays/caches.
set -euo pipefail
BASE=$(realpath /scratch/coop/theret/GraphAttention_runs/m49_scalability/cedar_resolution)
OUT=$(realpath "${1:?Usage: collect_cedar_a9_trajectory.sh DIAG_DIR}")
[[ "$OUT" == "$BASE"/a9_trajectory_* ]] || exit 2
test -s "$OUT/jobs.txt"
JOBS=$(cut -d= -f2 "$OUT/jobs.txt" | paste -sd, -)
sacct -j "$JOBS" -P --format=JobID,JobName,State,Elapsed,ExitCode,AllocTRES > "$OUT/job_accounting.txt"
DEST=$(mktemp -d "$BASE/trajectory_report_$(date +%Y%m%d_%H%M%S)_XXXXXX")
(
    cd "$OUT"
    find . -type f \( -name '*.json' -o -name '*.txt' -o -name '*.out' -o -name '*.err' \) \
        -not -path './cache/*' -not -path './locks/*' -print0 |
    while IFS= read -r -d '' p; do
        mkdir -p "$DEST/$(dirname "$p")"
        if ! cp -- "$p" "$DEST/$p"; then
            printf 'Skipped concurrently replaced file: %s\n' "$p" >&2
        fi
    done
)
(cd "$BASE" && zip -qr -6 "${DEST##*/}.zip" "${DEST##*/}")
unzip -tq "$DEST.zip"
echo "UPLOAD: $DEST.zip"
