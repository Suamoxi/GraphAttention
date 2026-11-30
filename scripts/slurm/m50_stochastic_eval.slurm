#!/bin/bash
#SBATCH --job-name=m50_sde
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-5%2
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.err
set -euo pipefail
REPO=${M49_REPO:-/scratch/coop/theret/GraphAttention}
IMAGE=${M49_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${M49_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
ROOT=${M49_ROOT:-/scratch/coop/theret/GraphAttention_runs/m49}
BASE=m49_dinat_dit_fp32_h128_l10_h4_b8_a2_seed42_blocked50
PERIODIC=m49_dinat_periodic_relative_fp32_h128_l10_h4_b8_a2_seed42_blocked50
INDEX=${SLURM_ARRAY_TASK_ID:-0}
[[ "$INDEX" =~ ^[0-5]$ ]] || { echo "Invalid SDE array index"; exit 2; }
RUNS=("$BASE" "$BASE" "$BASE" "$PERIODIC" "$PERIODIC" "$PERIODIC")
KAPPAS=(0.1 0.5 1.0 0.1 0.5 1.0)
RUN="$ROOT/training/${M50_SDE_RUN_NAME:-${RUNS[$INDEX]}}"
KAPPA=${M50_SDE_KAPPA:-${KAPPAS[$INDEX]}}
STEPS=${M50_SDE_STEPS:-50}
EPOCH=1000
cd "$REPO"
test -z "$(git status --porcelain)" || { echo "Dirty checkout"; exit 2; }
BIND=(-B /home -B /scratch -B /gpfs-calypso/scratch:/gpfs-calypso/scratch)
test "$(singularity exec "${BIND[@]}" "$IMAGE" git -C "$REPO" rev-parse HEAD)" = "$(git rev-parse HEAD)"
run() {
    singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" --env OMP_NUM_THREADS=4 \
        "$IMAGE" "$PYTHON" "$@"
}
echo "Git=$(git rev-parse HEAD) run=$RUN epoch=$EPOCH kappa=$KAPPA steps=$STEPS"
run -m pytest -q tests/unit/test_flow_matching_generation.py tests/unit/test_m50_population_audit.py
run -u -m scripts.evaluate_m49_generation --run-dir "$RUN" --epoch "$EPOCH" \
    --steps "$STEPS" --kappa "$KAPPA" --batch-size 8 --boundary
