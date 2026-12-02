#!/usr/bin/env bash
# Read-only modernization diagnostics, using native Linux zip/unzip.
set -euo pipefail
REPO=${DINAT_MODERN_REPO:-/scratch/coop/theret/GraphAttention_modern}
ROOT=${DINAT_MODERN_ROOT:-/scratch/coop/theret/GraphAttention_runs/dinat_modernization}
LOGROOT=${DINAT_MODERN_LOGROOT:-/scratch/coop/theret/GraphAttention_runs}
SINCE=${DINAT_MODERN_SINCE:-2026-12-01}
for cmd in zip unzip; do
    command -v "$cmd" >/dev/null || { echo "Missing required Linux command: $cmd" >&2; exit 1; }
done
test -d "$REPO"
test -d "$LOGROOT"
mkdir -p "$ROOT/analysis"
ROOT=$(cd "$ROOT" && pwd -P)
LOGROOT=$(cd "$LOGROOT" && pwd -P)
STAMP=$(date +%Y%m%d_%H%M%S)
META=$(mktemp -d "$ROOT/analysis/.collect_${STAMP}_XXXXXX")
trap 'rm -rf -- "$META"' EXIT
OUT="$ROOT/analysis/dinat_modern_analysis_${STAMP}_${META##*_}.zip"
TMPZIP="$META/analysis.zip"
P="$META/provenance"
mkdir -p "$P"
USER_NAME=${USER:-$(id -un)}
capture() {
    local output=$1 rc=0
    shift
    "$@" > "$output" 2>&1 || rc=$?
    printf '\nexit_code=%s\n' "$rc" >> "$output"
}
capture "$P/git_head.txt" git -C "$REPO" rev-parse HEAD
capture "$P/git_status.txt" git -C "$REPO" status --short --branch
capture "$P/git_log.txt" git -C "$REPO" log -12 --oneline
capture "$P/squeue.txt" squeue -u "$USER_NAME"
capture "$P/sacct.txt" sacct -S "$SINCE" -u "$USER_NAME" -P -o 'JobID,JobName%80,State,ExitCode,Elapsed,MaxRSS,AllocTRES'
printf '%s\n' 'Read-only snapshot. Active jobs may have incomplete artifacts.' 'Only selected result types up to 50 MiB per file are archived. Checkpoints, raw fields and large files remain on scratch.' > "$P/collection_note.txt"
cd "$ROOT"
DIRS=()
for d in qualification rope training; do
    [[ ! -d "$d" ]] || DIRS+=("$d")
done
: > "$P/result_files.txt"
: > "$P/excluded_files.txt"
if ((${#DIRS[@]})); then
    find "${DIRS[@]}" -type f -size -52428801c \
        \( -name '*.txt' -o -name '*.json' -o -name '*.json.gz' -o -name '*.csv' -o -name '*.csv.gz' \
        -o -name '*.tsv' -o -name '*.yaml' -o -name '*.yml' -o -name '*.out' -o -name '*.err' \
        -o -name '*.log' -o -name '*.xml' -o -name '*.png' -o -name '*.pdf' -o -name '*.npz' \) \
        -print | LC_ALL=C sort > "$P/result_files.txt"
    find "${DIRS[@]}" -type f -print | LC_ALL=C sort | LC_ALL=C comm -23 - "$P/result_files.txt" > "$P/excluded_files.txt"
fi
while IFS= read -r f; do
    stat --printf='%n\t%s\t%y\n' -- "$f"
done < "$P/result_files.txt" > "$P/result_inventory.tsv"
cd "$LOGROOT"
find . -maxdepth 1 -type f -name 'dinat_modern_*' \( -name '*.out' -o -name '*.err' \) \
    -size -52428801c -printf '%f\n' | LC_ALL=C sort > "$P/slurm_files.txt"
find . -maxdepth 1 -type f -name 'dinat_modern_*' \( -name '*.out' -o -name '*.err' \) \
    -size +52428800c -printf 'slurm/%f\n' >> "$P/excluded_files.txt"
# Archive files in place; only the small provenance directory is staged.
(cd "$META" && zip -q -6 -r "$TMPZIP" provenance)
if [[ -s "$P/result_files.txt" ]]; then
    (cd "$ROOT" && zip -q -6 "$TMPZIP" -@ < "$P/result_files.txt")
fi
if [[ -s "$P/slurm_files.txt" ]]; then
    # Top-level Slurm logs have unique campaign-specific names.
    (cd "$LOGROOT" && zip -q -6 "$TMPZIP" -@ < "$P/slurm_files.txt")
fi
unzip -tq "$TMPZIP"
test ! -e "$OUT"
mv -- "$TMPZIP" "$OUT"
ls -lh "$OUT"
printf 'Archive: %s\n' "$OUT"
