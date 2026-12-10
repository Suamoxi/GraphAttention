#!/usr/bin/env bash
# Collect X-MGN/MGN experiment evidence on the login node, without a GPU.
set -euo pipefail

SCRATCH=$(realpath -m "${SCRATCH:-/scratch/coop/theret}")
REPO=$(realpath -m "${XMGN_REPO:-$SCRATCH/GraphAttention_xmgn}")
ROOT=$(realpath -m "${XMGN_ROOT:-$SCRATCH/GraphAttention_runs/xmgn}")
LOG_DIR=$(realpath -m "${XMGN_LOG_DIR:-$SCRATCH/GraphAttention_runs}")
OUT_DIR=$(realpath -m "${XMGN_ARCHIVE_DIR:-$SCRATCH}")
SINCE=${SINCE:-2026-12-07}
MAX_MIB=${XMGN_MAX_FILE_MIB:-512}
FIELDS=${XMGN_INCLUDE_FIELDS:-1}
[[ "$MAX_MIB" =~ ^[1-9][0-9]{0,5}$ && "$FIELDS" =~ ^[01]$ ]] || {
    echo "Invalid XMGN_MAX_FILE_MIB or XMGN_INCLUDE_FIELDS" >&2; exit 2;
}
MAX_BYTES=$((MAX_MIB * 1024 * 1024))
case "$OUT_DIR/" in "$ROOT/"*) echo "Archive directory must be outside run root" >&2; exit 2;; esac
for cmd in zip unzip; do command -v "$cmd" >/dev/null || { echo "Missing $cmd" >&2; exit 2; }; done

mkdir -p "$OUT_DIR"
STAMP=$(date +%Y%m%d_%H%M%S)
STAGE=$(mktemp -d "$OUT_DIR/.xmgn_collect_${STAMP}_XXXXXX")
trap 'rm -rf -- "$STAGE"' EXIT
BUNDLE="$STAGE/bundle"
META="$BUNDLE/metadata"
mkdir -p "$META" "$BUNDLE/runs" "$BUNDLE/slurm"
ARCHIVE="$OUT_DIR/xmgn_analysis_${STAMP}_${STAGE##*_}.zip"
[[ ! -e "$ARCHIVE" ]] || { echo "Archive already exists: $ARCHIVE" >&2; exit 2; }
OWNER=${USER:-$(id -un)}

{
    date -Is
    printf 'repository=%s\nrun_root=%s\nlog_directory=%s\nsince=%s\nmax_file_mib=%s\ninclude_fields=%s\n' \
        "$REPO" "$ROOT" "$LOG_DIR" "$SINCE" "$MAX_MIB" "$FIELDS"
    printf '\n=== Repository (collection-time state) ===\n'
    git -C "$REPO" rev-parse HEAD || true
    git -C "$REPO" status --short --branch || true
    git -C "$REPO" log -5 --oneline || true
    git -C "$REPO" worktree list || true
    printf '\n=== Expected pilot directories ===\n'
    for variant in mgn xmgn; do
        run="$ROOT/training/m49_${variant}_periodic_fp32_h128_l10_b1_a16_ac_seed42"
        if [[ -d "$run" ]]; then
            printf 'present: %s\n' "$run"
            for name in resolved_config.yaml dataset_split_manifest.json standardizers.pt \
                        history.csv summary.json last.pt best.pt; do
                [[ -s "$run/$name" ]] || printf 'missing or empty: %s/%s\n' "$run" "$name"
            done
        else
            printf 'not created: %s\n' "$run"
        fi
    done
    printf '\nA running job can have incomplete files or missing final summaries.\n'
    printf 'Checkpoints and raw simulation data are inventoried, not copied.\n'
} > "$META/status.txt" 2>&1

# Preserve errors separately. Keep relevant allocation and step records (MaxRSS
# is generally populated on steps rather than on the parent allocation).
if squeue -u "$OWNER" -o '%i|%j|%T|%M|%l|%R' \
        > "$STAGE/queue.txt" 2> "$META/squeue.err"; then
    awk -F'|' 'NR==1 || tolower($2) ~ /(^|[_-])(xmgn|mgn)([_-]|$)/' \
        "$STAGE/queue.txt" > "$META/squeue.txt"
else
    echo "squeue unavailable or failed" > "$META/squeue.txt"
fi
if sacct -u "$OWNER" -S "$SINCE" -P \
        --format=JobIDRaw,JobName%80,State,ExitCode,Elapsed,Timelimit,AllocTRES%100,MaxRSS,ReqMem,Start,End,NodeList%80 \
        > "$STAGE/accounting.txt" 2> "$META/sacct.err"; then
    awk -F'|' '
        NR==1 {print; next}
        {id=$1; sub(/\..*$/, "", id); ids[NR]=id; rows[NR]=$0
         if (tolower($2) ~ /(^|[_-])(xmgn|mgn)([_-]|$)/) wanted[id]=1}
        END {for(i=2;i<=NR;i++) if(wanted[ids[i]]) print rows[i]}
    ' "$STAGE/accounting.txt" > "$META/sacct.tsv"
else
    echo "sacct unavailable or failed" > "$META/sacct.tsv"
fi

printf 'source\tbytes\tmtime\tdisposition\n' > "$META/inventory.tsv"
: > "$META/copy_warnings.txt"
COPIED=0
SKIPPED=0
copy_one() {
    local src=$1 dest=$2 decision=$3 size mtime after
    if ! size=$(stat -c '%s' -- "$src" 2>> "$META/copy_warnings.txt"); then
        printf '%s\t-\t-\tvanished\n' "$src" >> "$META/inventory.tsv"
        SKIPPED=$((SKIPPED+1)); return
    fi
    mtime=$(stat -c '%y' -- "$src" 2>> "$META/copy_warnings.txt" || echo unknown)
    if [[ "$decision" == include ]] && ((size > MAX_BYTES)); then decision=size_limit; fi
    if [[ "$decision" == include ]]; then
        mkdir -p "$(dirname "$dest")"
        if cp --reflink=auto -p -- "$src" "$dest" 2>> "$META/copy_warnings.txt"; then
            decision=copied
            after=$(stat -c '%s %y' -- "$src" 2>/dev/null || echo vanished)
            if [[ "$after" != "$size $mtime" ]]; then
                decision=copied_live
                printf 'Changed during collection: %s\n' "$src" >> "$META/copy_warnings.txt"
            fi
            COPIED=$((COPIED+1))
        else
            rm -f -- "$dest"
            decision=copy_failed
        fi
    fi
    if [[ "$decision" != copied && "$decision" != copied_live ]]; then SKIPPED=$((SKIPPED+1)); fi
    printf '%s\t%s\t%s\t%s\n' "$src" "$size" "$mtime" "$decision" >> "$META/inventory.tsv"
}

# Stable staged copies allow the ZIP to be made even while jobs are writing.
if [[ -d "$ROOT" ]]; then
    find "$ROOT" -type f -print0 > "$STAGE/run_files" 2>> "$META/copy_warnings.txt" || true
    while IFS= read -r -d '' f; do
        case "${f##*/}" in
            standardizers.pt) decision=include;;
            generated_*.pt)
                if [[ "$FIELDS" == 1 ]]; then decision=include; else decision=fields_disabled; fi;;
            *.pt|*.pth|*.ckpt|*.h5|*.hdf5|*.safetensors) decision=large_binary_inventory_only;;
            *.json|*.json.gz|*.jsonl|*.yaml|*.yml|*.csv|*.csv.gz|*.tsv|*.txt|*.log|*.out|*.err|*.xml|*.png|*.jpg|*.jpeg|*.svg|*.pdf|*.npz|*.npy|events.out.tfevents.*)
                decision=include;;
            *) decision=not_selected;;
        esac
        copy_one "$f" "$BUNDLE/runs/${f#"$ROOT"/}" "$decision"
    done < "$STAGE/run_files"
fi

# Both default pilots use the same job name xmgn_m49; their job IDs differ.
# Include logs even if preflight failed before the run directory was created.
if [[ -d "$LOG_DIR" ]]; then
    find "$LOG_DIR" -maxdepth 1 -type f \
        \( -iname '*xmgn*.out' -o -iname '*xmgn*.err' -o -iname '*mgn*.out' -o -iname '*mgn*.err' \) \
        -print0 > "$STAGE/log_files" 2>> "$META/copy_warnings.txt" || true
    while IFS= read -r -d '' f; do
        copy_one "$f" "$BUNDLE/slurm/${f##*/}" include
    done < "$STAGE/log_files"
fi

printf '\ncopied=%s\nnot_copied=%s\n' "$COPIED" "$SKIPPED" >> "$META/status.txt"
# Write to the staging directory and publish only a verified archive.
(cd "$BUNDLE" && zip -q -6 -r "$STAGE/analysis.zip" .)
unzip -tq "$STAGE/analysis.zip"
mv -- "$STAGE/analysis.zip" "$ARCHIVE"
printf '\nCollected %s files; %s inventoried but not copied.\n' "$COPIED" "$SKIPPED"
ls -lh "$ARCHIVE"
printf 'Archive: %s\n' "$ARCHIVE"
