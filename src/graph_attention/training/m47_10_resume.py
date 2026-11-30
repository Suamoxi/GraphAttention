"""Narrow, opt-in M47.10 continuation of the three November 2026 runs.

The immutable training manifest and checkpoint signature remain authoritative.
The frozen scientific training dependency scope must match reviewed code.
Unrelated campaign files may change without invalidating the checkpoint.
This is not a claim of cross-revision bitwise numerical equivalence.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from typing import Mapping, Any

ORIGINAL_REVISIONS = {
    "a1": "5f7e4d8716c24fac15a204335cb781f8cb21c4ef",
    "a2": "5f7e4d8716c24fac15a204335cb781f8cb21c4ef",
    "a3": "5d430f2b781af8ac406f6d9ef307475e6f934bc1",
}
# Reviewed historical delta: the A3 allocator initialization fix, unrelated
# M49 analysis/evaluation/launchers and generic train_generative resume
# bookkeeping (the three helpers imported by M43-B are unchanged).
REVIEWED_BASE = "31e9a5aad4384cb16a3d87b58e5cbc19193b9509"
# The complete scientific delta through this revision was reviewed: M47
# changes are the original reviewed continuation, inference-only source
# support, and 100->150->200 orchestration. The intervening M49/M50
# commits do not change the A3 training objective/model or its helpers.
REVIEWED_TRAINING_REVISION = "7f512bb1745de25d5f5010a4ff0e58212fae720e"

# Conservative shared-library scope: a changed/new src file or a change
# to an actual M47 recipe, selection rule or training dependency requires
# review. Unrelated launchers, analyses, tests and documentation do not.
TRAINING_PATHS = (
    "src",
    "pyproject.toml", "setup.py", "setup.cfg",
    "configs/model/dinat_dit.yaml",
    "configs/m46_stationary_selection_reviewed_legacy.json",
    "scripts/__init__.py",
    "scripts/train_m43_b_multires.py",
    "scripts/generative_checkpoint_io.py",
    "scripts/m47_qualified_setup.py",
    "scripts/m47_reference_conditioning.py",
    "scripts/m46_stationarity_selection.py",
)
# These two exact blobs only relocate the original three shared checkpoint
# helpers. The old runner re-exports them for its existing callers.
REVIEWED_TRAINING_BLOBS = {
    "scripts/train_m43_b_multires.py": "c2a1675a80192b51077413326de918d9359f15a0",
    "scripts/generative_checkpoint_io.py": "efc1b3515a17386dff71dea114d845a3b8c7a8dc",
}
RESUME_GUARD_PATH = "src/graph_attention/training/m47_10_resume.py"
PREFLIGHT_PATHS = TRAINING_PATHS + ("scripts/m47_10_preflight.py",)



def digest(content: Mapping[str, Any]) -> str:
    payload = json.dumps(dict(content), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def verified_content(signature: Mapping[str, Any]) -> dict:
    content = signature.get("content")
    if not isinstance(content, dict) or digest(content) != signature.get("sha256"):
        raise RuntimeError("invalid M47.10 manifest SHA256")
    return content


def require_same_manifest(stored: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict:
    original = verified_content(stored)
    proposed = verified_content(candidate)
    if {**proposed, "revision": original.get("revision")} != original:
        raise RuntimeError("M47.10 manifest differs beyond revision; refusing continuation/evaluation")
    return original


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True,
    ).strip()


def scoped_code_sha256(repo: Path, revision: str, paths: tuple[str, ...]) -> str:
    """Hash tracked path names, modes and Git object IDs for the code scope.

    The caller must enforce a clean working tree at execution. This is
    intentionally broader than an exact dynamic Python import graph.
    """
    tree = subprocess.check_output(
        ["git", "-C", str(repo), "ls-tree", "-r", "-z", revision, "--", *paths],
    )
    if not tree:
        raise RuntimeError("empty M47.10 code fingerprint scope")
    return hashlib.sha256(tree).hexdigest()


def preflight_code_sha256(repo: Path, revision: str) -> str:
    if _git(repo, "rev-parse", "HEAD") != revision or _git(repo, "status", "--porcelain"):
        raise RuntimeError("M47.10 preflight requires the identified clean checkout")
    return scoped_code_sha256(repo, revision, PREFLIGHT_PATHS)


def changed_training_paths(repo: Path, current: str) -> list[str]:
    return sorted(_git(repo, "diff", "--name-only", "--no-renames",
                       REVIEWED_TRAINING_REVISION, current, "--", *TRAINING_PATHS).splitlines())


def reviewed_revision_delta(repo: Path, original: str, current: str) -> dict:
    if original not in ORIGINAL_REVISIONS.values():
        raise RuntimeError("unknown original M47.10 revision")
    if _git(repo, "rev-parse", "HEAD") != current or _git(repo, "status", "--porcelain"):
        raise RuntimeError("M47.10 requires the identified clean checkout")
    for ancestor, descendant in ((original, REVIEWED_BASE), (REVIEWED_BASE, REVIEWED_TRAINING_REVISION),
                                 (REVIEWED_TRAINING_REVISION, current)):
        if subprocess.run(
            ["git", "-C", str(repo), "merge-base", "--is-ancestor", ancestor, descendant],
            check=False,
        ).returncode != 0:
            raise RuntimeError("M47.10 revision is outside the reviewed ancestry")
    historical = sorted(_git(repo, "diff", "--name-only", "--no-renames",
                             original, REVIEWED_BASE).splitlines())
    recent = sorted(_git(repo, "diff", "--name-only", "--no-renames",
                         REVIEWED_BASE, current).splitlines())
    changed = changed_training_paths(repo, current)
    unexpected = set(changed) - {RESUME_GUARD_PATH}
    # Allow exactly the reviewed relocation, not arbitrary future edits.
    for path, blob in REVIEWED_TRAINING_BLOBS.items():
        try:
            actual = _git(repo, "rev-parse", f"{current}:{path}")
        except subprocess.CalledProcessError:
            unexpected.add(path)
            continue
        if actual == blob:
            unexpected.discard(path)
        else:
            unexpected.add(path)
    if unexpected:
        raise RuntimeError("unreviewed paths in M47.10 training dependencies: " + ", ".join(sorted(unexpected)))
    return {
        "original_revision": original,
        "execution_revision": current,
        "reviewed_baseline_revision": REVIEWED_BASE,
        "historical_changed_paths": historical,
        "continuation_changed_paths": recent,
        "reviewed_training_revision": REVIEWED_TRAINING_REVISION,
        "changed_training_dependency_paths": changed,
        "training_dependency_code_sha256": scoped_code_sha256(repo, current, TRAINING_PATHS),
        "unrelated_repository_changes_allowed": True,
        "numerical_equivalence_asserted": False,
    }


def reconcile_reviewed_resume(stored: Mapping[str, Any], candidate: Mapping[str, Any],
                              *, variant: str, repo: Path) -> tuple[dict, dict]:
    original = require_same_manifest(stored, candidate)
    campaign = original.get("m47_physical_conditions", {}).get("m47_10_campaign", {})
    if (variant not in ORIGINAL_REVISIONS or campaign.get("variant") != variant
            or original.get("revision") != ORIGINAL_REVISIONS[variant]):
        raise RuntimeError("unexpected M47.10 arm/original revision")
    audit = reviewed_revision_delta(repo, original["revision"], candidate["content"]["revision"])
    return dict(stored), {
        **audit, "variant": variant,
        "original_signature_sha256": stored["sha256"],
        "scientific_manifest_except_revision_unchanged": True,
    }
