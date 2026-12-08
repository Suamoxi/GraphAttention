#!/usr/bin/env bash
# Collect only metrics, manifests, configurations, job accounting and benchmark
# JSON. Raw generated fields, checkpoints and compiler caches are excluded.
set -euo pipefail
S=/scratch/coop/theret
R="$S/GraphAttention_runs"
ROOT="$R/m49_scalability"
B=${1:?Usage: bash scripts/collect_m49_scalability.sh BENCH_ARRAY_JOB_ID [EVAL_ARRAY_JOB_ID]}
E=${2:-}
[[ "$B" =~ ^[0-9]+$ && ( -z "$E" || "$E" =~ ^[0-9]+$ ) ]] || exit 2
mkdir -p "$ROOT"
OUT=$(mktemp -d "$ROOT/results_$(date +%Y%m%d_%H%M%S)_XXXXXX")
mkdir -p "$OUT/benchmarks"
{
    date -Is
    git -C "$S/GraphAttention" rev-parse HEAD
    git -C "$S/GraphAttention" status --short --branch
    echo "=== Job accounting ==="
    JOBS="$B"
    [[ -z "$E" ]] || JOBS="$JOBS,$E"
    sacct -j "$JOBS" -X -P --format=JobID,JobName%40,State,ExitCode,Elapsed,AllocTRES,Start,End || true
    echo "=== Benchmark files ==="
    ls -lh "$ROOT/benchmarks/$B"/*.json || true
} >"$OUT/status.txt" 2>&1
for f in "$ROOT/benchmarks/$B"/*.json; do
    [[ -s "$f" ]] || continue
    cp -p "$f" "$OUT/benchmarks/"
done
# Include job logs for failure classification, not just successful timings.
mkdir -p "$OUT/logs"
for j in "$B" "$E"; do
    [[ -n "$j" ]] || continue
    for f in "$R"/m49_scale_"${j}"_*.out "$R"/m49_scale_"${j}"_*.err \
             "$R"/m49_scale_eval_"${j}"_*.out "$R"/m49_scale_eval_"${j}"_*.err; do
        [[ -f "$f" ]] || continue
        cp -p "$f" "$OUT/logs/"
    done
done
# The last 4 runs are sufficient for the total kinetic-energy comparison.
runs=(
 "$R/m49/training/m49_dinat_periodic_relative_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
 "$R/m49_periodic_full/training/m49_pfull_rope_fp32_h128_l10_h4_seed42_blocked50"
)
# Discover A2/A7 under known run root rather than assuming a worktree name.
while IFS= read -r d; do runs+=("$d"); done < <(
    find "$R" -maxdepth 4 -type d \
      \( -name 'dinat_modern_a2_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50' \
      -o -name 'dinat_modern_a7_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50' \) | sort
)
for d in "${runs[@]}"; do
    [[ -d "$d" ]] || { echo "Missing run: $d" >>"$OUT/status.txt"; continue; }
    dst="$OUT/training/${d##*/}"
    mkdir -p "$dst"
    for f in history.csv resolved_config.yaml dataset_split_manifest.json; do
        [[ ! -s "$d/$f" ]] || cp -p "$d/$f" "$dst/"
    done
    for f in "$d"/generations/m49_validation_epoch_*_heun50_seed5678/physical_metrics.json; do
        [[ -s "$f" ]] || continue
        gen="${f%/physical_metrics.json}"
        target="$dst/generations/${gen##*/}"
        mkdir -p "$target"
        cp -p "$f" "$target/"
        for name in generation_config.yaml summary.json; do
            [[ ! -s "$gen/$name" ]] || cp -p "$gen/$name" "$target/"
        done
    done
done
# Include the small source audit files, if available.
for d in "$ROOT"/resolution_source_*/; do
    [[ -d "$d" ]] || continue
    cp -a "$d" "$OUT/"
done
(cd "$ROOT" && zip -qr -6 "${OUT##*/}.zip" "${OUT##*/}")
unzip -tq "$OUT.zip"
echo "UPLOAD: $OUT.zip"
