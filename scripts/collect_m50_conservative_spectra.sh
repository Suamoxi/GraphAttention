#!/bin/bash
# Submit on Grace with --gres=gpu:0, optionally afterany:<audit_job>.
set -euo pipefail
SCRATCH=${SCRATCH:-/scratch/coop/theret}
JOB=${M50_SPECTRA_JOB:?Set M50_SPECTRA_JOB to the spectral audit job ID}
[[ "$JOB" =~ ^[0-9]+$ ]] || { echo "Invalid job ID"; exit 2; }
cd "$SCRATCH"
STAMP=$(date +%Y%m%d_%H%M%S)
OUT="$SCRATCH/m50_conservative_spectra_${JOB}_$STAMP.zip"
test ! -e "$OUT"
DIR="GraphAttention_runs/m50/conservative_spectra/job_$JOB"
META=$(mktemp -d "m50_spectra_metadata_${JOB}_XXXXXX")
trap 'rm -rf -- "$META"' EXIT
{
    date
    sacct -j "$JOB" -X -P --format=JobID,JobName,State,ExitCode,Elapsed,AllocTRES || true
    squeue -u "$USER" || true
} > "$META/status.txt" 2>&1
{
    for f in "GraphAttention_runs/m50_cons_spectra_$JOB.out" "GraphAttention_runs/m50_cons_spectra_$JOB.err" "$DIR/expected.txt"; do
        if [[ -f "$f" ]]; then printf 'present\t%s\n' "$f"; else printf 'missing\t%s\n' "$f"; fi
    done
    if [[ -s "$DIR/expected.txt" ]]; then
        while IFS= read -r f; do
            if [[ -s "$DIR/$f" ]]; then printf 'present\t%s\n' "$DIR/$f"; else printf 'missing\t%s\n' "$DIR/$f"; fi
        done < "$DIR/expected.txt"
    else
        printf 'missing\t%s\n' "$DIR/index.json"
    fi
} > "$META/expected.tsv"
awk -F'\t' '$1=="present" {print $2}' "$META/expected.tsv" > "$META/files.txt"
printf '%s\n' "$META/status.txt" "$META/expected.tsv" "$META/files.txt" >> "$META/files.txt"
zip -q -6 "$OUT" -@ < "$META/files.txt"
unzip -tq "$OUT"
ls -lh "$OUT"
printf 'Archive: %s\n' "$OUT"
