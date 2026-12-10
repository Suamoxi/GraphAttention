#!/usr/bin/env bash
# Source from X-MGN training/evaluation jobs. Require identified, clean Git
# provenance inside the same container and canonical checkout as the runner.
set -euo pipefail

REPO=${XMGN_REPO:-/scratch/coop/theret/GraphAttention_xmgn}
IMAGE=${M49_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${M49_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
ROOT=${XMGN_ROOT:-/scratch/coop/theret/GraphAttention_runs/xmgn}
cd "$REPO"
HOST_SHA=$(git rev-parse HEAD)
HOST_BRANCH=$(git symbolic-ref --short HEAD)
[[ "$HOST_BRANCH" == x-meshgraphnet ]] || { echo "Wrong branch: $HOST_BRANCH" >&2; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo "Dirty checkout" >&2; exit 2; }
[[ "$HOST_SHA" == "${XMGN_EXPECTED_SHA:-$HOST_SHA}" ]] || {
    echo "Submitted revision differs from checkout: $HOST_SHA" >&2; exit 2;
}

# On Grace /scratch is an alias of /gpfs-calypso/scratch. Linked worktree
# .git files refer to the canonical path of the primary checkout's Git
# metadata. Mount both paths rather than synthesizing provenance.
BIND=(-B /home -B /scratch)
if [[ -d /gpfs-calypso/scratch ]]; then
    BIND+=(-B /gpfs-calypso/scratch:/gpfs-calypso/scratch)
fi
RUN=(singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" "$IMAGE" "$PYTHON")
echo "HOST_SHA=$HOST_SHA HOST_BRANCH=$HOST_BRANCH"
echo "HOST_GIT_DIR=$(git rev-parse --absolute-git-dir)"
echo "HOST_GIT_COMMON_DIR=$(git rev-parse --path-format=absolute --git-common-dir)"
"${RUN[@]}" - "$REPO" "$HOST_SHA" "$HOST_BRANCH" <<'PY'
import json
import sys
from pathlib import Path
from graph_attention.utils.provenance import collect_runtime_provenance

provenance = collect_runtime_provenance(Path(sys.argv[1]).resolve())
expected = {"sha": sys.argv[2], "branch": sys.argv[3], "dirty": False}
print("CONTAINER_PROVENANCE=" + json.dumps(provenance), flush=True)
if provenance["git"] != expected:
    raise SystemExit("Container Git provenance mismatch; refusing to run")
if not provenance["runtime"]["cuda_available"]:
    raise SystemExit("CUDA is unavailable inside the allocation")
PY
