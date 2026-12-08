#!/bin/bash
# Called only from the allocated job scripts.
set -euo pipefail
REPO="${CEDAR_RES_REPO:-/scratch/coop/theret/GraphAttention_cedar}"
IMAGE="${CEDAR_RES_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}"
PYTHON="${CEDAR_RES_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}"
cd "$REPO"
test "$(git branch --show-current)" = m49-cedar-resolution
test "$(git rev-parse HEAD)" = "${CEDAR_RES_SHA:?freeze launch revision}"
test -z "$(git status --porcelain)"
MANIFEST=$(realpath "$1")
OUT=$(realpath "$2")
CACHE="$OUT/cache/${SLURM_JOB_ID:?compute node required}"
mkdir -p "$CACHE/triton" "$CACHE/inductor" "$CACHE/xdg" "$CACHE/tmp"
BIND=(-B /scratch:/scratch)
for mount in /gpfs-calypso/scratch /archivenfs /archive2 /home; do
    if test -d "$mount"; then BIND+=(-B "$mount:$mount"); fi
done
ARGS=("${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" --env OMP_NUM_THREADS=4 \
      --env OPENBLAS_NUM_THREADS=4 --env PYTHONDONTWRITEBYTECODE=1 \
      --env "TRITON_CACHE_DIR=$CACHE/triton" --env "TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor" \
      --env "XDG_CACHE_HOME=$CACHE/xdg" --env "TMPDIR=$CACHE/tmp")
if [[ "${CUDA:-0}" == 1 ]]; then ARGS=(--nv "${ARGS[@]}"); fi
singularity exec "${ARGS[@]}" "$IMAGE" bash -c '
    set -euo pipefail
    cd "$1"
    test "$(git rev-parse HEAD)" = "$2"
    test "$(git branch --show-current)" = m49-cedar-resolution
    test -z "$(git status --porcelain)"
' bash "$REPO" "$CEDAR_RES_SHA"
