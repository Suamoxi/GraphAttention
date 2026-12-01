#!/usr/bin/env bash
#SBATCH --job-name=m47_12_collect
#SBATCH --partition=grace
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%j.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%j.err
set -euo pipefail
REPO=${M47_10_REPO:-/scratch/coop/theret/GraphAttention}
IMAGE=${M47_10_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${M47_10_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
cd "$REPO"
IDS=()
for arg in "$@"; do
    if [[ "$arg" =~ ^[0-9]+$ ]]; then IDS+=("$arg"); fi
done
if (("${#IDS[@]}">0)); then
    joined=$(IFS=,; echo "${IDS[*]}")
    if accounting=$(sacct -j "$joined" --format=JobID,JobName,State,ExitCode,Elapsed,Timelimit,NodeList,MaxRSS --parsable2 2>&1); then
        export SINGULARITYENV_M47_HOST_SACCT="$accounting"
    else
        echo "Host sacct unavailable: $accounting" >&2
    fi
fi
singularity exec -B /home:/home -B /scratch:/scratch \
    --env "PYTHONPATH=$REPO/src:$REPO" "$IMAGE" "$PYTHON" -u -m scripts.collect_m47_12_analysis "$@"
