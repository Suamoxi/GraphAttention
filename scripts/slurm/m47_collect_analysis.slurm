#!/usr/bin/env bash
#SBATCH --job-name=m47_collect
#SBATCH --partition=grace
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%j.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%j.err
# CPU-only collection; no Python execution on the login node.
set -euo pipefail
REPO=${M47_10_REPO:-/scratch/coop/theret/GraphAttention}
IMAGE=${M47_10_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${M47_10_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
MODE=${1:?Usage: m47_collect_analysis.slurm m47_10 [ARRAY_JOB_ID] or m47_11 JOB_ID}
shift
case "$MODE" in
    m47_10) MODULE=scripts.collect_m47_10_analysis;;
    m47_11) MODULE=scripts.collect_m47_11_analysis;;
    *) echo "Unknown collection mode: $MODE" >&2; exit 2;;
esac
cd "$REPO"
BIND=(-B /home:/home -B /scratch:/scratch)
for mount in /archivenfs /archive2; do
    if [ -d "$mount" ]; then BIND+=(-B "$mount:$mount"); fi
done
singularity exec "${BIND[@]}" "$IMAGE" "$PYTHON" -u -m "$MODULE" "$@"
