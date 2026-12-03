#!/bin/bash
#SBATCH --job-name=m49_pfull
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-2%3
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.err
set -euo pipefail
REPO=${M49_REPO:-/scratch/coop/theret/GraphAttention}
IMAGE=${M49_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${M49_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
RUNS=/scratch/coop/theret/GraphAttention_runs
ROOT="$RUNS/m49_periodic_full"
CONTROL="$RUNS/m49/training/m49_dinat_periodic_relative_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
I=${SLURM_ARRAY_TASK_ID:?submit as array 0,1,2 or 3 for hybrid}
[[ "$I" =~ ^[0123]$ ]] || exit 2
V=(bias_flex bias_tiled rope hybrid)
VARIANT=${V[$I]}
LAYERS=10
if [[ "$VARIANT" == hybrid ]]; then LAYERS=9; fi
NAME=m49_pfull_${VARIANT}_fp32_h128_l${LAYERS}_h4_seed42_blocked50
PHASE=${M49_PFULL_PHASE:-benchmark}
cd "$REPO"
[[ "$(git symbolic-ref --short HEAD)" == main && -z "$(git status --porcelain)" ]] || { echo "Use clean main"; exit 2; }
BIND=(-B /home -B /scratch -B /gpfs-calypso/scratch:/gpfs-calypso/scratch)
test "$(singularity exec "${BIND[@]}" "$IMAGE" git -C "$REPO" rev-parse HEAD)" = "$(git rev-parse HEAD)"
CACHE_ARGS=()
if [[ "$VARIANT" == bias_flex || "$VARIANT" == hybrid ]]; then
    CACHE="$ROOT/compiler_cache/job_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_$I"
    mkdir -p "$CACHE/inductor" "$CACHE/triton"
    CACHE_ARGS=(--env "TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor" --env "TRITON_CACHE_DIR=$CACHE/triton")
fi
run() { singularity exec --nv "${BIND[@]}" "${CACHE_ARGS[@]}" --env "PYTHONPATH=$REPO/src:$REPO" --env OMP_NUM_THREADS=4 --env OPENBLAS_NUM_THREADS=4 "$IMAGE" "$PYTHON" "$@"; }
run -c 'import sys,torch; print("Python",sys.version,"PyTorch",torch.__version__,"CUDA",torch.version.cuda,flush=True)'
if [[ "$PHASE" == benchmark ]]; then
    run -m pytest -q tests/unit/test_m49_periodic_full_dit.py -k 'not flex_cuda'
    if [[ "$VARIANT" == bias_flex || "$VARIANT" == hybrid ]]; then
        run -m pytest -q -rA tests/unit/test_m49_periodic_full_dit.py -k flex_cuda
    fi
    if [[ "$VARIANT" == hybrid ]]; then
        run -m pytest -q -rA tests/unit/test_m49_hybrid_dinat.py tests/unit/test_m49_hop_schedule.py
    fi
    run -u -m scripts.m49_periodic_full --control "$CONTROL" --root "$ROOT" --variant "$VARIANT" \
        --output "$ROOT/benchmarks/job_${SLURM_ARRAY_JOB_ID}_$I.json"
elif [[ "$PHASE" == train ]]; then
    BENCH="$ROOT/benchmarks/job_${M49_PFULL_BENCHMARK_JOB:?missing benchmark job}_$I.json"
    EXTRA=()
    if [[ "${M49_PFULL_RESUME:-0}" == 1 ]]; then EXTRA+=(--resume); fi
    mkdir -p "$ROOT/training"
    exec 9>"$ROOT/training/$NAME.lock"
    flock -n 9 || { echo "Run locked"; exit 2; }
    run -u -m scripts.m49_periodic_full --control "$CONTROL" --root "$ROOT" --variant "$VARIANT" \
        --benchmark "$BENCH" --max-epochs "${M49_PFULL_MAX_EPOCHS:-25}" "${EXTRA[@]}"
elif [[ "$PHASE" == eval ]]; then
    EPOCH=${M49_PFULL_EPOCH:?missing immutable evaluation epoch}
    run -u -m scripts.evaluate_m49_generation --run-dir "$ROOT/training/$NAME" --epoch "$EPOCH" \
        --steps 50 --batch-size "${M49_PFULL_EVAL_BATCH:-2}" --boundary
else
    echo "Expected benchmark, train or eval"; exit 2
fi
