#!/usr/bin/env bash
# Shared Singularity setup for the modernization worktree on Grace.
# Git worktrees can reference shared metadata through the canonical GPFS path,
# even when the checkout was opened via the /scratch alias.
# Source after setting REPO and IMAGE.
BIND=(-B /scratch:/scratch)
for mount in /gpfs-calypso/scratch /archivenfs /archive2 /home; do
    if test -d "$mount"; then
        BIND+=(-B "$mount:$mount")
    fi
done

dinat_modern_verify_container_git() {
    local expected_sha expected_branch host_status
    expected_sha=$(git -C "$REPO" rev-parse HEAD)
    expected_branch=$(git -C "$REPO" rev-parse --abbrev-ref HEAD)
    host_status=$(git -C "$REPO" status --porcelain)
    if [[ "$expected_branch" != dinat-modernization || -n "$host_status" ]]; then
        echo "Expected a clean host dinat-modernization worktree" >&2
        return 2
    fi
    printf 'host_git_sha=%s host_git_branch=%s\n' "$expected_sha" "$expected_branch"
    printf 'host_git_common_dir=%s\n' "$(git -C "$REPO" rev-parse --git-common-dir)"
    printf 'singularity_bind_args:'
    printf ' %q' "${BIND[@]}"
    printf '\n'
    singularity exec "${BIND[@]}" "$IMAGE" bash -c '
        set -euo pipefail
        cd "$1"
        physical_repo=$(pwd -P)
        printf "container_repo=%s\n" "$physical_repo"
        printf "container_git_common_dir=%s\n" "$(git -C "$physical_repo" rev-parse --git-common-dir)"
        sha=$(git -C "$physical_repo" rev-parse HEAD)
        branch=$(git -C "$physical_repo" rev-parse --abbrev-ref HEAD)
        status=$(git -C "$physical_repo" status --porcelain)
        printf "container_git_sha=%s container_git_branch=%s\n" "$sha" "$branch"
        if [[ "$sha" != "$2" || "$branch" != "$3" || -n "$status" ]]; then
            printf "Container Git provenance mismatch; status=%s\n" "$status" >&2
            exit 2
        fi
        echo DINAT_MODERN_CONTAINER_GIT_OK
    ' bash "$REPO" "$expected_sha" "$expected_branch"
}
