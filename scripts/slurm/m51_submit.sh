#!/bin/bash
# Submit one scientific phase and collect all completed/failed artifacts.
set -euo pipefail
REPO=${M49_REPO:-/scratch/coop/theret/GraphAttention}
cd "$REPO"
[[ "$(git symbolic-ref --short HEAD)" == main && -z "$(git status --porcelain)" ]] || { echo "Use clean main"; exit 2; }
export M49_REPO="$REPO"
case "${1:-}" in
    projection)
        P=$(sbatch --parsable --gres=gpu:1 scripts/slurm/m50_projection.slurm); P=${P%%;*}
        C=$(sbatch --parsable --gres=gpu:0 --dependency="afterany:$P" scripts/slurm/m51_collect.slurm)
        printf 'M50-P array: %s\nCollection: %s\n' "$P" "$C"
        ;;
    train)
        [[ "${M51_MODE:-start}" == start && "${M51_MAX_EPOCHS:-500}" == 500 ]] || {
            echo "Initial staged campaign targets 500 epochs; use explicit resume/evaluation launchers later"; exit 2; }
        if [[ -n "$(squeue -h -u "$USER" -n m50_projection,m51_train,m51_eval)" ]]; then
            echo "Existing projection/training/evaluation jobs; inspect before submitting"; exit 2
        fi
        A=$(sbatch --parsable --gres=gpu:1 --array=0 scripts/slurm/m51_train.slurm); A=${A%%;*}
        B=$(sbatch --parsable --gres=gpu:1 --array=1 scripts/slurm/m51_train.slurm); B=${B%%;*}
        EA=$(sbatch --parsable --gres=gpu:1 --array=0-2%1 --dependency="afterok:$A" --kill-on-invalid-dep=yes scripts/slurm/m51_eval.slurm); EA=${EA%%;*}
        EB=$(sbatch --parsable --gres=gpu:1 --array=3-5%1 --dependency="afterok:$B" --kill-on-invalid-dep=yes scripts/slurm/m51_eval.slurm); EB=${EB%%;*}
        C=$(sbatch --parsable --gres=gpu:0 --dependency="afterany:$A:$B:$EA:$EB" scripts/slurm/m51_collect.slurm)
        printf 'M51-A train: %s eval: %s\nM51-B train: %s eval: %s\nCollection: %s\n' "$A" "$EA" "$B" "$EB" "$C"
        ;;
    *) echo "Usage: $0 projection|train"; exit 2;;
esac
