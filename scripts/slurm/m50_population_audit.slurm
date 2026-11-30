#!/bin/bash
#SBATCH --job-name=m50_pop_audit
#SBATCH --partition=grace
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%j.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%j.err

set -euo pipefail
REPO=${M49_REPO:-/scratch/coop/theret/GraphAttention}
IMAGE=${M49_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${M49_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
ROOT=${M49_ROOT:-/scratch/coop/theret/GraphAttention_runs/m49}
OUT=${M50_OUT_ROOT:-/scratch/coop/theret/GraphAttention_runs/m50/statistical_audit}/job_${SLURM_JOB_ID}
PHASE=${M50_PHASE:-all}
cd "$REPO"
test -z "$(git status --porcelain)" || { echo "Dirty checkout"; exit 2; }
test ! -e "$OUT" || { echo "Refusing existing output: $OUT"; exit 2; }
BIND=(-B /home -B /scratch -B /gpfs-calypso/scratch:/gpfs-calypso/scratch)
ARGS=(--root "$ROOT" --output-dir "$OUT" --phase "$PHASE")
if [[ "${M50_INCLUDE_TEST:-0}" == 1 ]]; then ARGS+=(--include-test); fi
if [[ -n "${M50_RUN_NAME:-}" ]]; then ARGS+=(--run-name "$M50_RUN_NAME"); fi
run() {
    singularity exec "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" --env OMP_NUM_THREADS=4 \
        "$IMAGE" "$PYTHON" "$@"
}
echo "Git=$(git rev-parse HEAD) phase=$PHASE output=$OUT"
run -m pytest -q tests/unit/test_m50_population_audit.py
run -u -m scripts.m50_population_audit "${ARGS[@]}"
test -s "$OUT/index.json"
echo "COMPLETE $OUT/index.json"
