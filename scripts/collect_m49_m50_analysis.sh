#!/usr/bin/env bash
# Collect M49/M50 diagnostics and continuation metadata from scratch.
set -euo pipefail
shopt -s nullglob
SCRATCH=${SCRATCH:-/scratch/coop/theret}
SINCE=${SINCE:-2026-11-01}
cd "$SCRATCH"
RUNS=GraphAttention_runs
REPO=GraphAttention
test -d "$RUNS" || { echo "Missing $SCRATCH/$RUNS" >&2; exit 1; }
STAMP=$(date +%Y%m%d_%H%M%S)
OUT="$PWD/m49_m50_analysis_$STAMP.zip"
[[ ! -e "$OUT" ]] || { echo "Archive already exists: $OUT" >&2; exit 1; }
META=$(mktemp -d "m49_m50_metadata_${STAMP}_XXXXXX")
trap 'rm -rf -- "$META"' EXIT
DIRS=()
for d in "$RUNS"/m49* "$RUNS"/m50*; do
    [[ -d "$d" ]] && DIRS+=("$d")
done
{
    echo '=== DATE ==='; date
    echo '=== REPOSITORY ==='
    git -C "$REPO" rev-parse HEAD || true
    git -C "$REPO" status --short --branch || true
    git -C "$REPO" worktree list || true
    echo '=== ACTIVE JOBS ==='
    squeue -u "${USER:-$(id -un)}" || true
    echo '=== M49/M50 ACCOUNTING ==='
    sacct -u "${USER:-$(id -un)}" -S "$SINCE" -X -P \
        --format=JobID,JobName%80,State,ExitCode,Elapsed,Timelimit,AllocTRES%80,Start,End \
        | awk -F'|' 'NR==1 || tolower($2) ~ /^m(49|50)/' || true
    echo '=== EXPERIMENT DIRECTORIES ==='
    printf '%s\n' "${DIRS[@]}"
    echo '=== CHECKPOINT AND FIELD INVENTORY (NOT ARCHIVED) ==='
    if ((${#DIRS[@]})); then
        find "${DIRS[@]}" -type f \
            \( -name '*.pt' -o -name '*.pth' -o -name '*.ckpt' -o -name '*.h5' -o -name '*.hdf5' \) \
            -printf '%p\t%s bytes\t%TY-%Tm-%Td %TH:%TM:%TS\n' | sort
    fi
} > "$META/status.txt" 2>&1
{
    if ((${#DIRS[@]})); then
        find "${DIRS[@]}" -type d \
            \( -name tensorboard -o -name wandb -o -name .git -o -name __pycache__ \) -prune -o \
            -type f \( -name '*.json' -o -name '*.json.gz' -o -name '*.yaml' \
            -o -name '*.yml' -o -name '*.csv' -o -name '*.csv.gz' -o -name '*.tsv' \
            -o -name '*.txt' -o -name '*.out' -o -name '*.err' -o -name '*.log' -o -name '*.xml' \) -print
    fi
    for d in "$RUNS" "$REPO" GraphAttention_m49* GraphAttention_m50*; do
        [[ -d "$d" ]] || continue
        find "$d" -maxdepth 1 -type f \( -iname 'm49*' -o -iname 'm50*' \) \
            \( -name '*.json' -o -name '*.json.gz' -o -name '*.yaml' -o -name '*.yml' \
            -o -name '*.csv' -o -name '*.csv.gz' -o -name '*.tsv' -o -name '*.txt' \
            -o -name '*.out' -o -name '*.err' -o -name '*.log' -o -name '*.xml' \) -print
    done
} | LC_ALL=C sort -u > "$META/files.txt"
while IFS= read -r f; do
    stat --printf='%n\t%s\t%y\n' -- "$f"
done < "$META/files.txt" > "$META/inventory.tsv"
{
    cat "$META/files.txt"
    printf '%s\n' "$META/status.txt" "$META/files.txt" "$META/inventory.tsv"
} | zip -q -6 "$OUT" -@
unzip -tq "$OUT"
printf '\nCollected %s result/log files.\n' "$(wc -l < "$META/files.txt")"
ls -lh "$OUT"
printf 'Archive: %s\n' "$OUT"
