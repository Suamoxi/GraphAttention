#!/bin/bash
set -euo pipefail
BASE=$(realpath /scratch/coop/theret/GraphAttention_runs/m49_scalability/cedar_resolution)
OUT=$(realpath "${1:?Usage: collect_cedar_resolution.sh QUAL_DIR}")
[[ "$OUT" == "$BASE"/qualification_* ]] || exit 2
test -s "$OUT/jobs.txt"
JOBS=$(cut -d= -f2 "$OUT/jobs.txt" | paste -sd, -)
sacct -j "$JOBS" -P --format=JobID,JobName,State,Elapsed,ExitCode,AllocTRES > "$OUT/job_accounting.txt"
DEST=$(mktemp -d "$BASE/report_$(date +%Y%m%d_%H%M%S)_XXXXXX")
cp -a "$OUT/logs" "$DEST/"
cp "$OUT/"*.txt "$DEST/"
for f in "$OUT/"*.json; do
    [[ -f "$f" ]] || continue
    cp "$f" "$DEST/"
done
(cd "$BASE" && zip -qr -6 "${DEST##*/}.zip" "${DEST##*/}")
unzip -tq "$DEST.zip"
echo "UPLOAD: $DEST.zip"
