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
        if args[:2] == ("rev-parse", "HEAD"):
            return resume.REVIEWED_TRAINING_REVISION
        if args[0] == "rev-parse" and ":" in args[-1]:
            return resume.REVIEWED_TRAINING_BLOBS.get(args[-1].split(":", 1)[1], "")
        if args[0] == "diff" and "--" in args:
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


def test_scoped_fingerprint_ignores_unrelated_campaign_files(tmp_path):
    import subprocess
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], text=True).strip()
    git("init", "-q")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "test")
    model = tmp_path / "src" / "model.py"
    model.parent.mkdir()
    model.write_text("value = 1\n")
    (tmp_path / "scripts").mkdir()
    other = tmp_path / "scripts" / "m50_analysis.py"
    other.write_text("x = 1\n")
    git("add", ".")
    git("commit", "-qm", "base")
    initial = git("rev-parse", "HEAD")
    fingerprint = resume.scoped_code_sha256(tmp_path, initial, ("src",))
    other.write_text("x = 2\n")
    git("commit", "-qam", "unrelated")
    assert resume.scoped_code_sha256(tmp_path, git("rev-parse", "HEAD"), ("src",)) == fingerprint
    model.write_text("value = 2\n")
    git("commit", "-qam", "scientific change")
    assert resume.scoped_code_sha256(tmp_path, git("rev-parse", "HEAD"), ("src",)) != fingerprint


def test_resume_ignores_unrelated_paths_but_rejects_modified_shared_helper(monkeypatch, tmp_path):
    current = resume.REVIEWED_TRAINING_REVISION
    blobs = dict(resume.REVIEWED_TRAINING_BLOBS)
    def fake_git(repo, *args):
        if args == ("rev-parse", "HEAD"):
            return current
        if args == ("status", "--porcelain"):
            return ""
        if args[0] == "rev-parse" and ":" in args[-1]:
            return blobs[args[-1].split(":", 1)[1]]
        if args[0] == "diff" and "--" in args:
            return "\n".join(resume.REVIEWED_TRAINING_BLOBS)
        return "scripts/m50_prescribed_velocity.py\ndocs/REPRODUCIBILITY.md"
    monkeypatch.setattr(resume, "_git", fake_git)
    monkeypatch.setattr(resume, "scoped_code_sha256", lambda *a: "test")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0))
    audit = resume.reviewed_revision_delta(tmp_path, resume.ORIGINAL_REVISIONS["a3"], current)
    assert audit["unrelated_repository_changes_allowed"]
    blobs["scripts/generative_checkpoint_io.py"] = "changed"
    with pytest.raises(RuntimeError, match="unreviewed paths.*generative_checkpoint_io"):
        resume.reviewed_revision_delta(tmp_path, resume.ORIGINAL_REVISIONS["a3"], current)
