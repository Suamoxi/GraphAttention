#!/usr/bin/env bash
#SBATCH --job-name=m47_12_long_cpu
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
TRAIN=${M47_12_TRAIN_DIR:-/scratch/coop/theret/GraphAttention_runs/m47_10_relative_periodic/a3/train_s42}
ROOT=/scratch/coop/theret/GraphAttention_runs/m47_12
CAMPAIGN=${M47_LONG_DIR:?Missing campaign directory}
PART="$ROOT/partition_scratch/job_${M47_LONG_P1_ID:?Missing P1 ID}"
cd "$REPO"
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "${M47_LONG_SHA:?Missing submitted revision}"
BIND=(-B /home:/home -B /scratch:/scratch)
for mount in /archivenfs /archive2; do
    if [ -d "$mount" ]; then BIND+=(-B "$mount:$mount"); fi
done
ARGS=(--repo "$REPO" --train-dir "$TRAIN" --partition-dir "$PART" --campaign-dir "$CAMPAIGN"
      --archive-root "${M47_10_ARCHIVE_ROOT:-/archivenfs/phlusim/HIT_DNS_COMP}"
      --reference-dir "${M47_10_REFS:-/scratch/coop/theret/GraphAttention_runs/m47_physical_conditions/case_references}")

PHASE=${1:?phase required}
shift
if [ "$PHASE" = plan ]; then
    singularity exec "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" "$IMAGE" "$PYTHON" -m pytest -q tests/unit/test_m47_12_long_campaign.py
else
    IDS=()
    for arg in "$@"; do
        if [[ "$arg" =~ ^[0-9]+$ ]]; then IDS+=("$arg"); fi
    done
    if ((${#IDS[@]})); then
        ids=$(IFS=,; echo "${IDS[*]}")
        if account=$(sacct -j "$ids" --format=JobID,JobName,State,ExitCode,Elapsed,Timelimit,NodeList --parsable2 2>&1); then
            export SINGULARITYENV_M47_HOST_SACCT="$account"
        fi
    fi
fi
singularity exec "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" "$IMAGE" "$PYTHON" -u -m scripts.m47_12_long_campaign "${ARGS[@]}" --phase "$PHASE" "$@"
