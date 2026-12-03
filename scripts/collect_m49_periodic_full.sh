#!/bin/bash
#SBATCH --job-name=m49_pfull_collect
#SBATCH --partition=grace
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%j.out
set -euo pipefail
ROOT=/scratch/coop/theret
cd "$ROOT"
JOB=${M49_PFULL_JOB:?missing array job ID}
PHASE=${M49_PFULL_PHASE:-benchmark}
[[ "$JOB" =~ ^[0-9]+$ ]] || exit 2
DIR=GraphAttention_runs/m49_periodic_full
STAGES=${M49_PFULL_STAGE_JOBS:-}
for STAGE in $STAGES; do
    [[ "$STAGE" =~ ^[0-9]+$ ]] || exit 2
done
TMP=$(mktemp -d "$ROOT/m49_pfull_collect_XXXXXX")
trap 'rm -rf -- "$TMP"' EXIT
META=${TMP##*/}
{
    date -Is
    for STAGE in $STAGES "$JOB"; do
        sacct -j "$STAGE" -P --format=JobID,JobName,State,ExitCode,Elapsed,AllocTRES || true
    done
    squeue -u "$USER" || true
} > "$TMP/status.txt"
: > "$TMP/expected.tsv"
: > "$TMP/files.txt"
add() {
    if [[ -f "$1" ]]; then
        printf 'present\t%s\n' "$1" >> "$TMP/expected.tsv"
        printf '%s\n' "$1" >> "$TMP/files.txt"
    else
        printf 'missing\t%s\n' "$1" >> "$TMP/expected.tsv"
    fi
}
V=(bias_flex bias_tiled rope hybrid)
for I in ${M49_PFULL_INDICES:-0 1 2}; do
    [[ "$I" =~ ^[0123]$ ]] || exit 2
    add "GraphAttention_runs/m49_pfull_${JOB}_$I.out"
    add "GraphAttention_runs/m49_pfull_${JOB}_$I.err"
    for STAGE in $STAGES; do
        [[ "$STAGE" == "$JOB" ]] && continue
        add "GraphAttention_runs/m49_pfull_${STAGE}_$I.out"
        add "GraphAttention_runs/m49_pfull_${STAGE}_$I.err"
    done
    if [[ -n "${M49_PFULL_BENCHMARK_JOB:-}" && "$PHASE" != benchmark ]]; then
        [[ "$M49_PFULL_BENCHMARK_JOB" =~ ^[0-9]+$ ]] || exit 2
        add "$DIR/benchmarks/job_${M49_PFULL_BENCHMARK_JOB}_$I.json"
    fi
    if [[ "$PHASE" == benchmark ]]; then
        add "$DIR/benchmarks/job_${JOB}_$I.json"
    else
        LAYERS=10
        if [[ "${V[$I]}" == hybrid ]]; then LAYERS=9; fi
        NAME=m49_pfull_${V[$I]}_fp32_h128_l${LAYERS}_h4_seed42_blocked50
        RUN="$DIR/training/$NAME"
        for f in resolved_config.yaml dataset_split_manifest.json history.csv summary.json; do
            add "$RUN/$f"
        done
        if [[ "$PHASE" == eval ]]; then
            printf -v E '%04d' "${M49_PFULL_EPOCH:?missing eval epoch}"
            DEST="$RUN/generations/m49_validation_epoch_${E}_heun50_seed5678"
            for f in physical_metrics.json generation_config.yaml summary.json; do add "$DEST/$f"; done
        fi
    fi
done
printf '%s\n' "$META/status.txt" "$META/expected.tsv" "$META/files.txt" >> "$TMP/files.txt"
OUT="$ROOT/m49_periodic_full_${PHASE}_${JOB}_$(date +%Y%m%d_%H%M%S).zip"
zip -q -6 "$OUT" -@ < "$TMP/files.txt"
unzip -tq "$OUT"
ls -lh "$OUT"
