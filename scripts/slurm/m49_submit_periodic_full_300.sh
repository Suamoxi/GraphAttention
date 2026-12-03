#!/bin/bash
# Continue the two qualified periodic Full DiT arms to cumulative epoch 300.
set -euo pipefail
REPO=${M49_REPO:-/scratch/coop/theret/GraphAttention}
ROOT=/scratch/coop/theret/GraphAttention_runs/m49_periodic_full
cd "$REPO"
[[ "$(git symbolic-ref --short HEAD)" == main && -z "$(git status --porcelain)" ]] || {
    echo "Use a clean main checkout"; exit 2;
}
export M49_REPO="$REPO"
EVALUATE=${M49_PFULL_EVAL_AT_END:-1}
[[ "$EVALUATE" == 0 || "$EVALUATE" == 1 ]] || exit 2
ACTIVE=$(squeue -h -u "$USER" -n m49_pfull -o "%i %j %T")
if [[ -n "$ACTIVE" ]]; then
    printf 'Existing periodic Full DiT/hybrid jobs; inspect before submitting:\n%s\n' "$ACTIVE"
    exit 2
fi

V=(bias_flex rope)
IDX=(0 2)
BENCH=(527274 527207)
START=()
RUN=()
# Preflight both arms before submitting either. History.csv uses zero-based epochs.
for j in 0 1; do
    i=${IDX[$j]}
    benchmark="$ROOT/benchmarks/job_${BENCH[$j]}_$i.json"
    [[ -s "$benchmark" ]] || { echo "Missing benchmark: $benchmark"; exit 2; }
    run="$ROOT/training/m49_pfull_${V[$j]}_fp32_h128_l10_h4_seed42_blocked50"
    RUN[$j]=$run
    completed=0
    if [[ -e "$run" ]]; then
        for f in last.pt best.pt history.csv resolved_config.yaml dataset_split_manifest.json; do
            [[ -s "$run/$f" ]] || { echo "Incomplete run: $run/$f"; exit 2; }
        done
        completed=$(awk -F, '
            NR == 1 { if ($1 != "epoch") exit 2; next }
            NF { if ($1 !~ /^[0-9]+$/ || $1 != count) exit 2; count++ }
            END { if (!count) exit 2; print count }
        ' "$run/history.csv")
        [[ "$completed" =~ ^[1-9][0-9]*$ ]] || exit 2
        (( completed <= 300 )) || { echo "Existing run exceeds E300: $run"; exit 2; }
    fi
    START[$j]=$completed
    printf '%s: completed E%s, target E300, benchmark %s_%s\n' "${V[$j]}" "$completed" "${BENCH[$j]}" "$i"
done

for j in 0 1; do
    i=${IDX[$j]}
    completed=${START[$j]}
    run=${RUN[$j]}
    export M49_PFULL_INDICES="$i"
    export M49_PFULL_BENCHMARK_JOB="${BENCH[$j]}"
    export M49_PFULL_PHASE=train
    PREVIOUS=
    JOBS=()
    target=$(( (completed/25+1)*25 ))
    while (( target <= 300 )); do
        export M49_PFULL_MAX_EPOCHS="$target"
        export M49_PFULL_RESUME=1
        if (( completed == 0 )) && [[ -z "$PREVIOUS" ]]; then
            export M49_PFULL_RESUME=0
        fi
        DEP=()
        if [[ -n "$PREVIOUS" ]]; then
            DEP=(--dependency="afterok:$PREVIOUS" --kill-on-invalid-dep=yes)
        fi
        J=$(sbatch --parsable --gres=gpu:1 --array="$i" --time=12:00:00             "${DEP[@]}" scripts/slurm/m49_periodic_full.slurm)
        PREVIOUS=${J%%;*}
        JOBS+=("$PREVIOUS")
        printf '%s cumulative E%s -> %s\n' "${V[$j]}" "$target" "$PREVIOUS"
        target=$((target+25))
    done

    export M49_PFULL_STAGE_JOBS="${JOBS[*]}"
    DEST="$run/generations/m49_validation_epoch_0300_heun50_seed5678"
    if [[ "$EVALUATE" == 1 ]]; then
        if [[ -s "$DEST/physical_metrics.json" && -z "$PREVIOUS" ]]; then
            echo "Existing E300 metrics: $DEST/physical_metrics.json"
        else
            export M49_PFULL_PHASE=eval M49_PFULL_EPOCH=300 M49_PFULL_EVAL_BATCH=8
            DEP=()
            if [[ -n "$PREVIOUS" ]]; then
                DEP=(--dependency="afterok:$PREVIOUS" --kill-on-invalid-dep=yes)
            fi
            J=$(sbatch --parsable --gres=gpu:1 --array="$i" --time=04:00:00                 "${DEP[@]}" scripts/slurm/m49_periodic_full.slurm)
            PREVIOUS=${J%%;*}
            printf '%s E300 validation -> %s\n' "${V[$j]}" "$PREVIOUS"
        fi
    fi

    if [[ -z "$PREVIOUS" ]]; then
        echo "No additional jobs needed for ${V[$j]}"
        continue
    fi
    export M49_PFULL_JOB="$PREVIOUS"
    DEP_IDS=("${JOBS[@]}")
    if [[ "$M49_PFULL_PHASE" == eval ]]; then DEP_IDS+=("$PREVIOUS"); fi
    DEP_LIST=$(IFS=:; echo "${DEP_IDS[*]}")
    C=$(sbatch --parsable --gres=gpu:0 --dependency="afterany:$DEP_LIST"         scripts/collect_m49_periodic_full.sh)
    printf 'Collection: %s\nArchive: /scratch/coop/theret/m49_periodic_full_%s_%s_*.zip\n'         "$C" "$M49_PFULL_PHASE" "$M49_PFULL_JOB"
done
