#!/usr/bin/env bash
#SBATCH --job-name=m47_13_cpu
#SBATCH --partition=grace
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
set -euo pipefail
cd "$M47_13_REPO"
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "$M47_13_SHA"
source scripts/slurm/m47_13_environment.sh
RUN=(singularity exec "${BIND[@]}" --env "PYTHONPATH=$M47_13_REPO/src:$M47_13_REPO" "$IMAGE" "$PYTHON")
case "$1" in
    preflight)
        "${RUN[@]}" -m pytest -q -p no:cacheprovider \
            tests/unit/test_m47_13.py tests/unit/test_m50_covariance_trajectory.py \
            tests/unit/test_flow_matching_generation.py
        ;;
    collect)
        sacct -j "$2,$3" -P --format=JobID,JobName,State,ExitCode,Elapsed,Timelimit,NodeList > "$M47_13_CAMPAIGN/accounting.txt" || true
        "${RUN[@]}" -u -m scripts.m47_13_campaign --phase "$M47_13_PHASE" \
            --campaign "$M47_13_CAMPAIGN" --collect
        ;;
    *) exit 2 ;;
esac
