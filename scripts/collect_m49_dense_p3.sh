#!/bin/bash
# Read-only collection for the four-curve Dense/Sparse P0/P3 comparison.
set -euo pipefail
RUNS=/scratch/coop/theret/GraphAttention_runs
REPO=${M49_REPO:-/scratch/coop/theret/GraphAttention}
DENSE=m49_periodic_full/training/m49_pfull_rope_fp32_h128_l10_h4_seed42_blocked50
SPARSE=dinat_modernization/training/dinat_modern_a9_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50
D0="$DENSE/generations/m49_validation_epoch_0300_heun50_seed5678"
D3="$DENSE/generations/m49_dense_p3_epoch_0300_heun50_seed5678"
S0="$SPARSE/generations/m49_validation_epoch_0400_heun50_seed5678"
S3="$SPARSE/generations/dinat_prior_repartition_epoch_0400_heun50_seed5678"
ROOT="$RUNS/m49_periodic_full/analysis"
mkdir -p "$ROOT"
STAMP=$(date +%Y%m%d_%H%M%S)
TMP=$(mktemp -d "$ROOT/.dense_p3_${STAMP}_XXXXXX")
trap 'rm -rf -- "$TMP"' EXIT
OUT="$ROOT/dense_sparse_p3_analysis_${STAMP}_${TMP##*_}.zip"
mkdir -p "$TMP/provenance"
git -C "$REPO" rev-parse HEAD > "$TMP/provenance/main_sha.txt"
git -C "$REPO" status --short --branch > "$TMP/provenance/git_status.txt"
squeue -u "${USER:-$(id -un)}" > "$TMP/provenance/squeue.txt" 2>&1 || true
sacct -S 2026-12-11 -u "${USER:-$(id -un)}" -P \
    -o JobID,JobName%80,State,ExitCode,Elapsed,MaxRSS,AllocTRES > "$TMP/provenance/sacct.txt" 2>&1 || true
printf '%s\n' 'Checkpoint and generated field tensors remain on scratch. Missing results are recorded below.' > "$TMP/provenance/collection_note.txt"
cd "$RUNS"
: > "$TMP/provenance/files.txt"
: > "$TMP/provenance/missing.txt"
for path in "$DENSE/history.csv" "$DENSE/summary.json" "$DENSE/resolved_config.yaml" "$DENSE/dataset_split_manifest.json" \
    "$SPARSE/history.csv" "$SPARSE/summary.json" "$SPARSE/resolved_config.yaml" "$SPARSE/dataset_split_manifest.json" \
    dinat_modernization/qualification/momentum_prior_repartition_v1.json; do
    if [[ -s "$path" ]]; then echo "$path" >> "$TMP/provenance/files.txt"; else echo "$path" >> "$TMP/provenance/missing.txt"; fi
done
for dir in "$D0" "$D3" "$S0" "$S3"; do
    if [[ ! -s "$dir/physical_metrics.json" ]]; then
        echo "$dir/physical_metrics.json" >> "$TMP/provenance/missing.txt"
    fi
    if [[ -d "$dir" ]]; then
        find "$dir" -maxdepth 1 -type f -size -52428801c \
            \( -name '*.json' -o -name '*.npz' -o -name '*.yaml' \) \
            -print >> "$TMP/provenance/files.txt"
    fi
done
if [[ -d m49_periodic_full/qualification ]]; then
    find m49_periodic_full/qualification -maxdepth 1 -type f -name 'dense_p3_*.txt' -print >> "$TMP/provenance/files.txt"
fi
find . -maxdepth 1 -type f -name 'm49_dense_p3_*' \( -name '*.out' -o -name '*.err' \) -printf '%f\n' >> "$TMP/provenance/files.txt"
sort -u -o "$TMP/provenance/files.txt" "$TMP/provenance/files.txt"
(cd "$TMP" && zip -q -6 "$TMP/archive.zip" -r provenance)
if [[ -s "$TMP/provenance/files.txt" ]]; then
    zip -q -6 "$TMP/archive.zip" -@ < "$TMP/provenance/files.txt"
fi
unzip -tq "$TMP/archive.zip"
test ! -e "$OUT"
mv -- "$TMP/archive.zip" "$OUT"
ls -lh "$OUT"
echo "Archive: $OUT"
