#!/bin/bash
#SBATCH --job-name=m50_cons_spectra
#SBATCH --partition=grace
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%j.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%j.err
set -euo pipefail
REPO=${M49_REPO:-/scratch/coop/theret/GraphAttention}
CODE=${M50_SPECTRA_CODE:-$REPO}
REV=${M50_SPECTRA_REVISION:-$(git -C "$REPO" rev-parse HEAD)}
IMAGE=${M49_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${M49_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
ROOT=${M50_RUNS_ROOT:-/scratch/coop/theret/GraphAttention_runs}
OUT="$ROOT/m50/conservative_spectra/job_$SLURM_JOB_ID"
test -z "$(git -C "$REPO" status --porcelain)" || { echo "Dirty checkout"; exit 2; }
# A staged audit is allowed while existing jobs read an older clean checkout.
# Verify the staged source and tests against the recorded revision.
for f in scripts/m50_conservative_spectra.py tests/unit/test_m50_conservative_spectra.py scripts/slurm/m50_conservative_spectra.slurm scripts/collect_m50_conservative_spectra.sh; do
    git -C "$REPO" show "$REV:$f" | cmp - "$CODE/$f"
done
test ! -e "$OUT"
BIND=(-B /home -B /scratch -B /gpfs-calypso/scratch:/gpfs-calypso/scratch)
test "$(singularity exec "${BIND[@]}" "$IMAGE" git -C "$REPO" rev-parse HEAD)" = "$(git -C "$REPO" rev-parse HEAD)"
cd "$CODE"
run() {
    singularity exec "${BIND[@]}" --env "PYTHONPATH=$CODE:$REPO/src:$REPO" \
        --env OMP_NUM_THREADS=4 --env OPENBLAS_NUM_THREADS=4 "$IMAGE" "$PYTHON" "$@"
}
echo "Audit revision=$REV helper checkout=$(git -C "$REPO" rev-parse HEAD) output=$OUT"
run -m pytest -q "$CODE/tests/unit/test_m50_conservative_spectra.py"
run -u -m scripts.m50_conservative_spectra --root "$ROOT" --repo "$REPO" \
    --audit-revision "$REV" --output-dir "$OUT"
test -s "$OUT/index.json"
echo "COMPLETE $OUT/index.json"
