import pytest
from scripts.resume_m49_full import LEGACY, RUN_NAME, validate_migration


def provenance(sha, dirty=False):
    return {"git": {"sha": sha, "dirty": dirty}}


def test_migration_is_explicit_and_single_target():
    manifest = {"runtime_provenance": provenance(LEGACY)}
    ckpt = {"model_class": "FullDiTGraphTransformer", "epoch": 40,
            "runtime_provenance": provenance(LEGACY)}
    target = provenance("new")
    record = validate_migration(manifest, ckpt, target, RUN_NAME)
    assert record["completed_epochs_at_migration"] == 41
    ckpt.update(runtime_provenance=target, revision_migration=record)
    assert validate_migration(manifest, ckpt, target, RUN_NAME) == record
    with pytest.raises(RuntimeError):
        validate_migration(manifest, ckpt, provenance("another"), RUN_NAME)
    with pytest.raises(RuntimeError):
        validate_migration(manifest, ckpt, target, "unrelated")


def test_missing_provenance_requires_explicit_review():
    from scripts.resume_m49_full import MISSING_GIT, REVIEWED_SHA256
    manifest = {"runtime_provenance": {"git": MISSING_GIT.copy()}}
    ckpt = {"model_class": "FullDiTGraphTransformer", "epoch": 40,
            "runtime_provenance": {"git": MISSING_GIT.copy()}}
    target = provenance("new")
    with pytest.raises(RuntimeError):
        validate_migration(manifest, ckpt, target, RUN_NAME)
    evidence = {"artifact_sha256": REVIEWED_SHA256.copy(), "legacy_worktree_sha": LEGACY,
                "historical_execution_revision_verified": False}
    record = validate_migration(manifest, ckpt, target, RUN_NAME, legacy_evidence=evidence)
    assert record["from_sha"] is None
    assert record["expected_legacy_sha"] == LEGACY
    assert record["source_checkpoint_git"] == MISSING_GIT
    ckpt.update(runtime_provenance=target, revision_migration=record)
    assert validate_migration(manifest, ckpt, target, RUN_NAME, legacy_evidence=evidence) == record
    with pytest.raises(RuntimeError):
        validate_migration(manifest, ckpt, provenance("another"), RUN_NAME, legacy_evidence=evidence)


def test_reviewed_continuation_retains_original_migration_and_checks_history():
    manifest = {"runtime_provenance": provenance(LEGACY)}
    ckpt = {"model_class": "FullDiTGraphTransformer", "epoch": 40,
            "runtime_provenance": provenance(LEGACY)}
    first = provenance("qualified")
    with pytest.raises(RuntimeError):
        validate_migration(manifest, ckpt, first, RUN_NAME, continuation=True)
    record = validate_migration(manifest, ckpt, first, RUN_NAME)
    ckpt.update(epoch=119, runtime_provenance=first, revision_migration=record)
    second = provenance("main")
    assert validate_migration(manifest, ckpt, second, RUN_NAME, continuation=True) == record
    ckpt.update(epoch=124, runtime_provenance=second)
    with pytest.raises(RuntimeError):
        validate_migration(manifest, ckpt, second, RUN_NAME, continuation=True)
    ckpt["resume_revision_history"] = [
        {"from_sha": "qualified", "to_sha": "main", "completed_epochs": 120}]
    assert validate_migration(manifest, ckpt, provenance("next"), RUN_NAME,
                              continuation=True) == record
    ckpt["resume_revision_history"][0]["completed_epochs"] = 125
    with pytest.raises(RuntimeError):
        validate_migration(manifest, ckpt, second, RUN_NAME, continuation=True)


def test_freeze_current_preserves_numbered_checkpoint(tmp_path):
    import torch
    from scripts.resume_m49_full import freeze_current
    ckpt = {"epoch": 119, "global_step": 6000, "weight": torch.tensor([1.])}
    torch.save(ckpt, tmp_path/"last.pt")
    p = freeze_current(tmp_path, ckpt)
    assert p.name == "epoch_0120.pt"
    assert freeze_current(tmp_path, ckpt) == p
    newer = dict(ckpt, weight=torch.tensor([2.]))
    torch.save(newer, tmp_path/"last.pt")
    assert torch.equal(torch.load(p, weights_only=True)["weight"], ckpt["weight"])
    with pytest.raises(RuntimeError, match="differs"):
        freeze_current(tmp_path, newer)
    torch.save(ckpt, tmp_path/"epoch_0125.pt")
    with pytest.raises(RuntimeError, match="ahead"):
        freeze_current(tmp_path, ckpt)
