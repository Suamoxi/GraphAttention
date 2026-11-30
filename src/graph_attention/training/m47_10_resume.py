"""Narrow, opt-in M47.10 continuation of the three November 2026 runs.

The immutable training manifest and checkpoint signature remain authoritative.
Only the explicitly reviewed historical revisions and infrastructure-only
changes from the reviewed main baseline are accepted. This is not a
claim of cross-revision bitwise numerical equivalence.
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
APPROVED_PATHS = frozenset({
    "src/graph_attention/training/m47_10_resume.py",
    "scripts/train_m43_b_multires.py",
    "scripts/slurm/m47_10_train_common.sh",
    "scripts/slurm/m47_10_train_a3.slurm",
    "scripts/slurm/m47_10_submit_a3_200.sh",
    "docs/M47_10_A3_LONG_TRAINING.md",
    "scripts/slurm/m47_10_mesh_preflight.slurm",
    "scripts/slurm/m47_10_submit_resume.sh",
    "scripts/m47_10_evaluate.py",
    "scripts/m47_10_compare.py",
    "scripts/m47_10_metrics.py",
    "scripts/m47_9b_boundary_metrics.py",
    "scripts/slurm/m47_10_evaluate.slurm",
    "scripts/slurm/m47_10_compare.slurm",
    "tests/unit/test_m47_10_resume.py",
    "tests/unit/test_m47_10_evaluation.py",
    "docs/M47_10_RELATIVE_UNIQUE_PERIODIC_CAMPAIGN.md",
    "docs/M47_10_CONTINUATION_AND_EVALUATION.md",
    # Reviewed M49/M50 analysis and inference-only changes through bc0c882,
    # and M47.11 benchmark-only code. Flow Matching training is unchanged.
    "docs/M50_AMPLITUDE_DIAGNOSTICS.md",
    "docs/NUMERICAL_CONVENTIONS.md",
    "docs/TRACEABILITY.md",
    "configs/generate_generative.yaml",
    "scripts/generate_generative.py",
    "scripts/evaluate_m49_generation.py",
    "scripts/m50_covariance_trajectory.py",
    "scripts/m50_population_audit.py",
    "scripts/slurm/m49_full_eval.slurm",
    "scripts/slurm/m50_covariance_trajectory.slurm",
    "scripts/slurm/m50_population_audit.slurm",
    "scripts/slurm/m50_stochastic_eval.slurm",
    "tests/unit/test_m49_evaluation_checkpoint.py",
    "tests/unit/test_m50_covariance_trajectory.py",
    "tests/unit/test_m50_population_audit.py",
    "tests/unit/test_flow_matching_generation.py",
    "src/graph_attention/tasks/flow_matching.py",
    "scripts/benchmark_m47_11.py",
    "scripts/slurm/m47_11_runtime_benchmark.slurm",
    "tests/unit/test_m47_11_runtime.py",
    "docs/M47_11_RUNTIME_BENCHMARK.md",
    "scripts/collect_m47_11_analysis.py",
    "scripts/m47_10_contract.py",
    "scripts/collect_m47_10_analysis.py",
    "scripts/slurm/m47_10_submit_eval.sh",
    "scripts/slurm/m47_collect_analysis.slurm",
    "tests/unit/test_m47_10_collection.py",
    "docs/M47_10_EVALUATION.md",
    "AGENTS.md",  # analysis collection workflow documentation only
})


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


def reviewed_revision_delta(repo: Path, original: str, current: str) -> dict:
    if original not in ORIGINAL_REVISIONS.values():
        raise RuntimeError("unknown original M47.10 revision")
    if _git(repo, "rev-parse", "HEAD") != current or _git(repo, "status", "--porcelain"):
        raise RuntimeError("M47.10 requires the identified clean checkout")
    for ancestor, descendant in ((original, REVIEWED_BASE), (REVIEWED_BASE, current)):
        if subprocess.run(
            ["git", "-C", str(repo), "merge-base", "--is-ancestor", ancestor, descendant],
            check=False,
        ).returncode != 0:
            raise RuntimeError("M47.10 revision is outside the reviewed ancestry")
    historical = sorted(_git(repo, "diff", "--name-only", "--no-renames",
                             original, REVIEWED_BASE).splitlines())
    recent = sorted(_git(repo, "diff", "--name-only", "--no-renames",
                         REVIEWED_BASE, current).splitlines())
    unexpected = set(recent) - APPROVED_PATHS
    # The sampler-only delta was reviewed at this exact blob, not a
    # blanket permission for future Flow Matching training edits.
    flow = "src/graph_attention/tasks/flow_matching.py"
    if flow in recent and _git(repo, "rev-parse", f"{current}:{flow}") not in {
        _git(repo, "rev-parse", "bc0c88259061e5eec9d0d16ef174fb18ba8c3a0d:" + flow),
        "59d1751a77f39dc164dab601082953efd747df4a",  # reviewed explicit ODE source, inference-only
    }:
        unexpected.add(flow)
    if unexpected:
        raise RuntimeError("unreviewed paths after M47.10 baseline: " + ", ".join(sorted(unexpected)))
    return {
        "original_revision": original,
        "execution_revision": current,
        "reviewed_baseline_revision": REVIEWED_BASE,
        "historical_changed_paths": historical,
        "continuation_changed_paths": recent,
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
