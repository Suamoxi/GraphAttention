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
# sacct is supplied by the Slurm host, not necessarily by Singularity.
# The explicit training-job flag and positional job ID are numeric.
ACCOUNT_IDS=()
if [ "$MODE" = m47_10 ]; then
    if [[ "${1:-}" =~ ^[0-9]+$ ]]; then ACCOUNT_IDS+=("$1"); fi
    reading_training=0
    for arg in "$@"; do
        case "$arg" in
            --training-jobs) reading_training=1;;
            --*) reading_training=0;;
            *) if [ "$reading_training" = 1 ] && [[ "$arg" =~ ^[0-9]+$ ]]; then ACCOUNT_IDS+=("$arg"); fi;;
        esac
    done
fi
if [ "${#ACCOUNT_IDS[@]}" -gt 0 ]; then
    ids=$(IFS=,; echo "${ACCOUNT_IDS[*]}")
    if accounting=$(sacct -j "$ids" --format=JobID,JobName,State,ExitCode,Elapsed,Timelimit,NodeList,MaxRSS --parsable2 2>&1); then
        export SINGULARITYENV_M47_HOST_SACCT="$accounting"
    else
        echo "Host sacct unavailable: $accounting" >&2
    fi
fi
BIND=(-B /home:/home -B /scratch:/scratch)
for mount in /archivenfs /archive2; do
    if [ -d "$mount" ]; then BIND+=(-B "$mount:$mount"); fi
done
singularity exec "${BIND[@]}" "$IMAGE" "$PYTHON" -u -m "$MODULE" "$@"
