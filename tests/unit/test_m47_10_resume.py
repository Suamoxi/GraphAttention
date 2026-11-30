"""Fail-closed manifest and reviewed-revision tests without CUDA."""
from copy import deepcopy
from pathlib import Path
import subprocess

import pytest

from graph_attention.training import m47_10_resume as resume


def signed(content):
    return {"content": content, "sha256": resume.digest(content)}


def test_only_revision_may_change():
    old = signed({"revision": resume.ORIGINAL_REVISIONS["a1"], "seed": 42})
    new = signed({**old["content"], "revision": resume.REVIEWED_BASE})
    assert resume.require_same_manifest(old, new) == old["content"]
    with pytest.raises(RuntimeError, match="beyond revision"):
        resume.require_same_manifest(old, signed({**new["content"], "seed": 43}))
    invalid = deepcopy(new)
    invalid["content"]["seed"] = 17
    with pytest.raises(RuntimeError, match="SHA256"):
        resume.require_same_manifest(old, invalid)


def test_wrong_arm_and_unreviewed_paths_fail(monkeypatch, tmp_path):
    old = signed({
        "revision": resume.ORIGINAL_REVISIONS["a1"],
        "m47_physical_conditions": {"m47_10_campaign": {"variant": "a1"}},
    })
    new = signed({**old["content"], "revision": resume.REVIEWED_BASE})
    with pytest.raises(RuntimeError, match="arm/original"):
        resume.reconcile_reviewed_resume(old, new, variant="a2", repo=tmp_path)
    def fake_git(repo, *args):
        if args == ("rev-parse", "HEAD"):
            return resume.REVIEWED_BASE
        if args == ("status", "--porcelain"):
            return ""
        if args[-2:] == (resume.REVIEWED_BASE, resume.REVIEWED_BASE):
            return "src/graph_attention/models/dinat_dit.py"
        return ""
    monkeypatch.setattr(resume, "_git", fake_git)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0))
    with pytest.raises(RuntimeError, match="unreviewed paths"):
        resume.reconcile_reviewed_resume(old, new, variant="a1", repo=tmp_path)


def test_reviewed_resume_retains_original_signature(monkeypatch, tmp_path):
    old = signed({
        "revision": resume.ORIGINAL_REVISIONS["a3"],
        "m47_physical_conditions": {"m47_10_campaign": {"variant": "a3"}},
    })
    new = signed({**old["content"], "revision": resume.REVIEWED_BASE})
    monkeypatch.setattr(resume, "reviewed_revision_delta", lambda *a: {"execution_revision": resume.REVIEWED_BASE})
    authoritative, audit = resume.reconcile_reviewed_resume(old, new, variant="a3", repo=tmp_path)
    assert authoritative == old and audit["original_signature_sha256"] == old["sha256"]
    assert audit["scientific_manifest_except_revision_unchanged"]
