#!/bin/bash
#SBATCH --job-name=dinat_modern_prior_study
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.err
set -euo pipefail

REPO=${DINAT_MODERN_REPO:-/scratch/coop/theret/GraphAttention_modern}
ROOT=${DINAT_MODERN_ROOT:-/scratch/coop/theret/GraphAttention_runs/dinat_modernization}
IMAGE=${DINAT_MODERN_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${DINAT_MODERN_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
TRAIN_ROOT="$ROOT/training"
REF="$TRAIN_ROOT/dinat_modern_a7_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
PROFILE="$ROOT/qualification/momentum_prior_repartition_v1.json"
GLOBAL_PROFILE="$ROOT/qualification/h1_global_momentum_v1.json"
MODE=${1:?Specify a prior study execution stage}
IDX=${SLURM_ARRAY_TASK_ID:?Submit via the prior study launcher}
[[ "$IDX" =~ ^[0-9]+$ ]]
EXPECTED=${DINAT_PRIOR_STUDY_SHA:?Freeze the campaign revision}
cd "$REPO"
test "$(git branch --show-current)" = dinat-modernization
test "$(git rev-parse HEAD)" = "$EXPECTED"
test -z "$(git status --porcelain)"
test -f .git
test -s "$PROFILE"
source "$REPO/scripts/slurm/dinat_modern_container.sh"
dinat_modern_verify_container_git
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

GPU_ARGS=(--nv)
if [[ "$MODE" == h1_global_fit || "$MODE" == h1_g1 ]]; then
    GPU_ARGS=()
fi
run_python() {
    singularity exec "${GPU_ARGS[@]}" "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" \
        --env PYTHONDONTWRITEBYTECODE=1 "$IMAGE" "$PYTHON" -u "$@"
}
run_name() {
    printf 'dinat_modern_%s_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50' "$1"
}

case "$MODE" in
    a9_p3|a9h1_p3)
        ((IDX>=0 && IDX<4))
        EPOCHS=(350 400 450 500)
        EPOCH=${EPOCHS[$IDX]}
        ARM=${MODE%_p3}
        RUN="$TRAIN_ROOT/$(run_name "$ARM")"
        echo "$ARM + P3 epoch=$EPOCH sha=$EXPECTED"
        run_python -m scripts.dinat_modern_prior_repartition self-test
        run_python -m scripts.dinat_modern_prior_repartition generate \
            --run-dir "$RUN" --profile "$PROFILE" --epoch "$EPOCH" --variant p3
        ;;
    a9h1_qualify|a9h1_train250|a9h1_train500)
        ((IDX==0))
        REF="$TRAIN_ROOT/$(run_name a9)"
        RUN="$TRAIN_ROOT/$(run_name a9h1)"
        if [[ "$MODE" == a9h1_qualify ]]; then
            REPORT="$ROOT/qualification/prior_study_memory_${SLURM_ARRAY_JOB_ID}_a9h1.json"
            COMMAND=benchmark
            ARGS=()
            run_python -c '
from graph_attention.utils.precision import enable_strict_fp32
import pytest
print("A9-H1 arithmetic:", enable_strict_fp32(), flush=True)
raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider",
    "tests/unit/test_strict_fp32_policy.py", "tests/unit/test_dinat_a9.py",
    "tests/unit/test_triton_sparse_backward.py"]))
'
        else
            JOB=${DINAT_PRIOR_STUDY_MEMORY_JOB:?Specify the A9-H1 qualification array}
            [[ "$JOB" =~ ^[0-9]+$ ]]
            REPORT="$ROOT/qualification/prior_study_memory_${JOB}_a9h1.json"
            test -s "$REPORT"
            mkdir -p "$TRAIN_ROOT"
            exec 9>"$RUN.lock"
            flock -n 9 || { echo "Run already has a writer" >&2; exit 2; }
            COMMAND=train
            if [[ "$MODE" == a9h1_train250 ]]; then
                test ! -e "$RUN" || { echo "Existing run, refusing overwrite: $RUN" >&2; exit 2; }
                EPOCH=250
                ARGS=(--epochs "$EPOCH")
            else
                test -s "$RUN/epoch_0250.pt"
                EPOCH=500
                ARGS=(--epochs "$EPOCH" --resume)
            fi
        fi
        echo "$MODE sha=$EXPECTED report=$REPORT"
        run_python -m scripts.dinat_modern_prior_training "$COMMAND" \
            --variant a9h1 --reference-run "$REF" --profile "$PROFILE" \
            --output-root "$TRAIN_ROOT" --report "$REPORT" "${ARGS[@]}"
        if [[ "$COMMAND" == train ]]; then
            test -s "$RUN/$(printf 'epoch_%04d.pt' "$EPOCH")"
            for name in last.pt best.pt summary.json history.csv resolved_config.yaml standardizers.pt dataset_split_manifest.json; do
                test -s "$RUN/$name"
            done
        else
            test -s "$REPORT"
        fi
        ;;
    a9h1_eval)
        ((IDX>=0 && IDX<10))
        EPOCH=$(((IDX+1)*50))
        RUN="$TRAIN_ROOT/$(run_name a9h1)"
        test -s "$RUN/$(printf 'epoch_%04d.pt' "$EPOCH")"
        echo "A9-H1 original Gaussian epoch=$EPOCH sha=$EXPECTED"
        run_python -m scripts.evaluate_m49_generation --run-dir "$RUN" --epoch "$EPOCH" --steps 50 --boundary
        ;;
    h1_factorial|h1_sweep)
        EPOCHS=(350 400 450 500)
        if [[ "$MODE" == h1_factorial ]]; then
            VARIANTS=(p1 p2)
        else
            VARIANTS=(sweep_slow_dmid sweep_smid_dlow sweep_smid_dmid sweep_smid_dhigh sweep_shigh_dmid)
        fi
        ((IDX>=0 && IDX<4*${#VARIANTS[@]}))
        VARIANT=${VARIANTS[$((IDX/4))]}
        EPOCH=${EPOCHS[$((IDX%4))]}
        RUN="$TRAIN_ROOT/$(run_name h1)"
        test -s "$RUN/$(printf 'epoch_%04d.pt' "$EPOCH")"
        echo "$MODE $VARIANT epoch=$EPOCH sha=$EXPECTED"
        run_python -m scripts.dinat_modern_prior_repartition self-test
        run_python -m scripts.dinat_modern_prior_repartition generate \
            --run-dir "$RUN" --profile "$PROFILE" --epoch "$EPOCH" --variant "$VARIANT"
        ;;
    h1_audit)
        ((IDX>=0 && IDX<4))
        EPOCHS=(350 400 450 500)
        EPOCH=${EPOCHS[$IDX]}
        RUN="$TRAIN_ROOT/$(run_name h1)"
        echo "H1 original FM trajectory epoch=$EPOCH sha=$EXPECTED"
        run_python -m scripts.dinat_modern_fm_time_audit --self-test
        run_python -m scripts.dinat_modern_fm_time_audit --run-dir "$RUN" --epoch "$EPOCH"
        ;;
    h1_global_fit)
        ((IDX==0))
        RUN="$TRAIN_ROOT/$(run_name h1)"
        test ! -e "$GLOBAL_PROFILE"
        run_python -m scripts.dinat_modern_global_momentum self-test
        run_python -m scripts.dinat_modern_global_momentum fit \
            --run-dir "$RUN" --global-profile "$GLOBAL_PROFILE"
        test -s "$GLOBAL_PROFILE"
        ;;
    h1_g1|h1_g2)
        ((IDX>=0 && IDX<4))
        EPOCHS=(350 400 450 500)
        EPOCH=${EPOCHS[$IDX]}
        RUN="$TRAIN_ROOT/$(run_name h1)"
        test -s "$GLOBAL_PROFILE"
        echo "$MODE epoch=$EPOCH sha=$EXPECTED"
        run_python -m scripts.dinat_modern_global_momentum self-test
        if [[ "$MODE" == h1_g1 ]]; then
            run_python -m scripts.dinat_modern_global_momentum terminal \
                --run-dir "$RUN" --profile "$PROFILE" --global-profile "$GLOBAL_PROFILE" --epoch "$EPOCH"
        else
            run_python -m scripts.dinat_modern_prior_repartition self-test
            run_python -m scripts.dinat_modern_prior_repartition generate \
                --run-dir "$RUN" --profile "$PROFILE" --global-profile "$GLOBAL_PROFILE" --epoch "$EPOCH" --variant g2
        fi
        ;;
    h1_p3)
        ((IDX>=0 && IDX<4))
        EPOCHS=(350 400 450 500)
        EPOCH=${EPOCHS[$IDX]}
        RUN="$TRAIN_ROOT/$(run_name h1)"
        test -s "$RUN/$(printf 'epoch_%04d.pt' "$EPOCH")"
        echo "H1 + P3 epoch=$EPOCH sha=$EXPECTED"
        run_python -m scripts.dinat_modern_prior_repartition self-test
        run_python -m scripts.dinat_modern_prior_repartition generate \
            --run-dir "$RUN" --profile "$PROFILE" --epoch "$EPOCH" --variant p3
        ;;
    inference)
        ((IDX>=0 && IDX<12))
        VARIANTS=(p1 p2)
        ARMS=(a2 a7)
        EPOCHS=(400 450 475)
        VARIANT=${VARIANTS[$((IDX/6))]}
        ARM=${ARMS[$(((IDX%6)/3))]}
        EPOCH=${EPOCHS[$((IDX%3))]}
        RUN="$TRAIN_ROOT/$(run_name "$ARM")"
        echo "$VARIANT $ARM epoch=$EPOCH sha=$EXPECTED"
        run_python -m scripts.dinat_modern_prior_repartition self-test
        run_python -m scripts.dinat_modern_prior_repartition generate \
            --run-dir "$RUN" --profile "$PROFILE" --epoch "$EPOCH" --variant "$VARIANT"
        ;;
    qualify|train)
        ((IDX>=0 && IDX<2))
        VARIANTS=(p4 h1)
        VARIANT=${VARIANTS[$IDX]}
        RUN="$TRAIN_ROOT/$(run_name "$VARIANT")"
        if [[ "$MODE" == qualify ]]; then
            REPORT="$ROOT/qualification/prior_study_memory_${SLURM_ARRAY_JOB_ID}_${VARIANT}.json"
            COMMAND=benchmark
        else
            JOB=${DINAT_PRIOR_STUDY_MEMORY_JOB:?Specify the completed qualification array}
            [[ "$JOB" =~ ^[0-9]+$ ]]
            REPORT="$ROOT/qualification/prior_study_memory_${JOB}_${VARIANT}.json"
            test -s "$REPORT"
            mkdir -p "$TRAIN_ROOT"
            exec 9>"$RUN.lock"
            flock -n 9 || { echo "Run already has a writer" >&2; exit 2; }
            test ! -e "$RUN" || { echo "Existing run, refusing overwrite: $RUN" >&2; exit 2; }
            COMMAND=train
        fi
        echo "$MODE $VARIANT sha=$EXPECTED report=$REPORT"
        run_python -m scripts.dinat_modern_prior_training "$COMMAND" \
            --variant "$VARIANT" --reference-run "$REF" --profile "$PROFILE" \
            --output-root "$TRAIN_ROOT" --report "$REPORT"
        if [[ "$MODE" == train ]]; then
            for name in last.pt best.pt epoch_0500.pt summary.json history.csv resolved_config.yaml standardizers.pt dataset_split_manifest.json; do
                test -s "$RUN/$name"
            done
        fi
        ;;
    eval)
        ((IDX>=0 && IDX<20))
        VARIANTS=(p4 h1)
        VARIANT=${VARIANTS[$((IDX/10))]}
        EPOCH=$(((IDX%10+1)*50))
        RUN="$TRAIN_ROOT/$(run_name "$VARIANT")"
        test -s "$RUN/$(printf 'epoch_%04d.pt' "$EPOCH")"
        echo "$VARIANT epoch=$EPOCH sha=$EXPECTED"
        run_python -m scripts.evaluate_m49_generation --run-dir "$RUN" --epoch "$EPOCH" --steps 50 --boundary
        ;;
    *) echo "Invalid stage $MODE" >&2; exit 2 ;;
esac
