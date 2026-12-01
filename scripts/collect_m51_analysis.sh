#!/usr/bin/env bash
# M50-P/M51 campaign-specific collection; no generated tensors or checkpoints.
set -euo pipefail
shopt -s nullglob
SCRATCH=${SCRATCH:-/scratch/coop/theret}
cd "$SCRATCH"
RUNS=GraphAttention_runs
STAMP=$(date +%Y%m%d_%H%M%S)
OUT="$PWD/m50p_m51_analysis_$STAMP.zip"
[[ ! -e "$OUT" ]] || exit 2
META=$(mktemp -d "m50p_m51_metadata_${STAMP}_XXXXXX")
trap 'rm -rf -- "$META"' EXIT
CONTROL="$RUNS/m49/training/m49_dinat_periodic_relative_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
AUDIT="$RUNS/m49/global_integrals/524717/audit.json"
DIRS=()
for d in "$RUNS/m50/projection" "$RUNS/m51" "$CONTROL"/generations/m50_projection_*; do
    [[ -d "$d" ]] && DIRS+=("$d")
done
{
    date
    git -C GraphAttention rev-parse HEAD || true
    git -C GraphAttention status --short --branch || true
    squeue -u "${USER:-$(id -un)}" || true
    sacct -u "${USER:-$(id -un)}" -S 2026-12-01 -X -P --format=JobID,JobName%80,State,ExitCode,Elapsed,Timelimit,AllocTRES%80 | awk -F'|' 'NR==1 || $2 ~ /^(m50_projection|m51|m50p_m51)/' || true
    if ((${#DIRS[@]})); then
        find "${DIRS[@]}" -type f \( -name '*.pt' -o -name '*.h5' \) -printf '%p\t%s bytes\t%TY-%Tm-%Td %TH:%TM:%TS\n' | sort
    fi
} > "$META/status.txt" 2>&1
{
    for epoch in 0500 1000; do
        found=0
        for f in "$RUNS"/m50/projection/job_*/comparison.json; do
            if grep -Eq '"epoch": *(500|1000)' "$f" && grep -Eq '"epoch": *'"$((10#$epoch))"',' "$f"; then
                printf 'AVAILABLE M50-P E%s %s\n' "$epoch" "$f"; found=1
            fi
        done
        (( found )) || printf 'MISSING M50-P E%s comparison.json\n' "$epoch"
    done
    for name in m51_a_mean_fluctuation_periodic_h128_l10_h4_b8_a2_seed42_blocked50 m51_b_trigonometric_periodic_h128_l10_h4_b8_a2_seed42_blocked50; do
        for f in resolved_config.yaml dataset_split_manifest.json history.csv summary.json; do
            path="$RUNS/m51/training/$name/$f"
            if [[ -s "$path" ]]; then echo "AVAILABLE $path"; else echo "MISSING $path"; fi
        done
        for epoch in 0100 0250 0500; do
            path="$RUNS/m51/training/$name/generations/m51_validation_epoch_${epoch}_heun50_seed5678/physical_metrics.json"
            if [[ -s "$path" ]]; then echo "AVAILABLE $path"; else echo "MISSING $path"; fi
        done
    done
    if [[ -s "$AUDIT" ]]; then echo "AVAILABLE $AUDIT"; else echo "MISSING $AUDIT"; fi
} > "$META/expected.txt"
{
    if ((${#DIRS[@]})); then
        find "${DIRS[@]}" -type d \( -name tensorboard -o -name wandb -o -name .git -o -name __pycache__ \) -prune -o \
            -type f \( -name '*.json' -o -name '*.json.gz' -o -name '*.yaml' -o -name '*.csv' -o -name '*.txt' -o -name '*.out' -o -name '*.err' -o -name '*.log' -o -name '*.xml' \) -print
    fi
    for epoch in 0100 0250 0500 1000; do
        d="$CONTROL/generations/m49_validation_epoch_${epoch}_heun50_seed5678"
        [[ ! -d "$d" ]] || find "$d" -maxdepth 1 -type f \( -name '*.json' -o -name '*.yaml' \) -print
    done
    for f in "$AUDIT" "$CONTROL/resolved_config.yaml" "$CONTROL/dataset_split_manifest.json" "$CONTROL/history.csv" "$CONTROL/summary.json"; do
        [[ ! -f "$f" ]] || printf '%s\n' "$f"
    done
    find "$RUNS" -maxdepth 1 -type f \( -name 'm50_projection*' -o -name 'm51*' -o -name 'm50p_m51*' \) \( -name '*.out' -o -name '*.err' -o -name '*.log' \) -print
} | LC_ALL=C sort -u > "$META/files.txt"
while IFS= read -r f; do stat --printf='%n\t%s\t%y\n' -- "$f"; done < "$META/files.txt" > "$META/inventory.tsv"
{ cat "$META/files.txt"; printf '%s\n' "$META/status.txt" "$META/expected.txt" "$META/files.txt" "$META/inventory.tsv"; } | zip -q -6 "$OUT" -@
unzip -tq "$OUT"
ls -lh "$OUT"
printf 'UPLOAD: %s\n' "$OUT"
