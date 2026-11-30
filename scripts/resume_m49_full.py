"""Explicit migration of the original M49 Full DiT run; caller holds run lock."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch
from omegaconf import OmegaConf

LEGACY = "d5af49b464815b01cb6f60d242f1ac5696b3e7cc"
QUALIFIED = "0a9f5b349573c2fa6c2a7ee83be240d0b690e173"
# Reviewed diff from the qualified migration target: new periodic/DiNAT
# branches do not activate for the frozen endpoint-inclusive Full DiT.
REVIEWED_CONTINUATION = "afd0bf1b64563e65390ac9244ca601cc112802a0"
SCIENCE_PATHS = ("src", "cases", "configs/data", "configs/geometry",
                 "configs/model", "configs/task", "configs/optimizer",
                 "configs/generative", "configs/splits", "configs/config.yaml")
RUN_NAME = "m49_full_dit_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
REASON = "M49 epoch-boundary persistent-worker shuffle RNG restoration"
MISSING_GIT = {"sha": None, "branch": None, "dirty": None}
# Reviewed copies from Drive: original 41-epoch checkpoint/config/manifest.
REVIEWED_SHA256 = {
    "last.pt": "3f520882a1c5c73a7194167af8b551f986cab2d4065c5b10428f0dd5e6a4a538",
    "dataset_split_manifest.json": "42413ebfbd6be08950b8d18f71b66b387c253081bf8bfb7ed44dadae61c250c0",
    "resolved_config.yaml": "5ff15ac2d69e41b087543826c78a43f86ea70e2cf820e224898507e3e3803331",
}


def verify_missing_git_evidence(run, cfg, repo, ckpt, *, accepted):
    if not accepted:
        raise RuntimeError("legacy Git provenance missing; explicitly authorize reviewed migration")
    legacy = Path(str(cfg.data.case_file)).resolve().parents[1]
    if legacy == repo or legacy.name != "GraphAttention_m49_full_blocked":
        raise RuntimeError("unexpected original Full DiT worktree")
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=legacy, text=True).strip()
    if git("rev-parse", "HEAD") != LEGACY or git("status", "--porcelain"):
        raise RuntimeError("legacy worktree is not clean and pinned to the expected revision")
    if Path(str(cfg.generative.split_manifest_file)).resolve() != (
            legacy / "configs/splits/m49_hit_les_forced_blocked50.json"):
        raise RuntimeError("saved split does not point at the original worktree")
    source = run if ckpt["runtime_provenance"]["git"] == MISSING_GIT else run/"pre_rng_migration"
    for name, expected in REVIEWED_SHA256.items():
        artifact = source/name if name == "last.pt" else run/name
        with artifact.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise RuntimeError(f"unreviewed legacy artifact: {name}; SHA256 {digest}")
    return {
        "kind": "reviewed_artifact_hashes_and_current_clean_legacy_worktree",
        "legacy_worktree": str(legacy),
        "legacy_worktree_sha": LEGACY,
        "artifact_sha256": REVIEWED_SHA256.copy(),
        "historical_execution_revision_verified": False,
    }


def validate_migration(manifest, checkpoint, runtime, run_name, *, legacy_evidence=None,
                       continuation=False):
    original = manifest["runtime_provenance"]["git"]
    source = checkpoint["runtime_provenance"]["git"]
    target = runtime["git"]
    if run_name != RUN_NAME or checkpoint["model_class"] != "FullDiTGraphTransformer":
        raise RuntimeError("migration is restricted to the original M49 Full DiT run")
    original_missing = original == MISSING_GIT
    if original_missing:
        if (not isinstance(legacy_evidence, dict)
                or legacy_evidence.get("artifact_sha256") != REVIEWED_SHA256
                or legacy_evidence.get("legacy_worktree_sha") != LEGACY
                or legacy_evidence.get("historical_execution_revision_verified") is not False):
            raise RuntimeError("missing reviewed legacy provenance evidence")
    elif original["sha"] != LEGACY or original["dirty"] is not False:
        raise RuntimeError("unexpected source manifest revision")
    if not target["sha"] or target["dirty"] is not False:
        raise RuntimeError("migration requires a clean, identified target revision")
    source_is_legacy = (
        source == MISSING_GIT if original_missing else
        source["sha"] == LEGACY and source["dirty"] is False
    )
    if source_is_legacy and "revision_migration" not in checkpoint and not continuation:
        record = {"from_sha": None if original_missing else LEGACY, "to_sha": target["sha"],
                  "completed_epochs_at_migration": int(checkpoint["epoch"]) + 1,
                  "reason": REASON}
        if original_missing:
            record.update(expected_legacy_sha=LEGACY, source_checkpoint_git=source,
                          source_manifest_git=original, legacy_revision_evidence=legacy_evidence)
        return record
    record = checkpoint.get("revision_migration")
    valid_record = (source.get("sha") and source["dirty"] is False
                    and isinstance(record, dict)
                    and record.get("from_sha") == (None if original_missing else LEGACY)
                    and bool(record.get("to_sha")) and record.get("reason") == REASON
                    and (not original_missing or record.get("legacy_revision_evidence") == legacy_evidence))
    if valid_record and not continuation and source["sha"] == target["sha"] == record["to_sha"]:
        return record
    if valid_record and continuation:
        # Keep the original migration record immutable. A subsequent revision
        # must be reachable through the recorded continuation boundaries.
        completed = int(checkpoint["epoch"]) + 1
        previous = record["to_sha"]
        boundary = int(record["completed_epochs_at_migration"])
        if not 0 < boundary <= completed:
            raise RuntimeError("invalid original migration epoch")
        for change in checkpoint.get("resume_revision_history", []):
            epoch = int(change["completed_epochs"])
            if (change["from_sha"] != previous or not change["to_sha"]
                    or change["to_sha"] == previous or not boundary <= epoch < completed):
                raise RuntimeError("invalid migrated Full DiT revision history")
            previous, boundary = change["to_sha"], epoch
        if previous == source["sha"]:
            return record
    raise RuntimeError("checkpoint revision is not the authorized migration source or target")


def verify_code(repo, ref="HEAD"):
    # Initial migration retains its original qualification gate.
    subprocess.run(["git", "merge-base", "--is-ancestor", QUALIFIED, ref],
                   cwd=repo, check=True)
    subprocess.run(["git", "diff", "--quiet", QUALIFIED, ref, "--", *SCIENCE_PATHS],
                   cwd=repo, check=True)


def verify_continuation(repo, record, checkpoint, runtime, cfg, manifest):
    """Allow later main only for the already-reviewed, frozen Full DiT run."""
    source = checkpoint["runtime_provenance"]["git"]["sha"]
    target = runtime["git"]["sha"]
    for sha in (record["to_sha"], source, target):
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise RuntimeError("continuation requires full Git SHAs")
    verify_code(repo, record["to_sha"])
    for ancestor, descendant in ((record["to_sha"], source), (source, target),
                                 (REVIEWED_CONTINUATION, target)):
        subprocess.run(["git", "merge-base", "--is-ancestor", ancestor, descendant],
                       cwd=repo, check=True)
    # Do not silently resume after additional, unreviewed changes to scientific
    # sources/configurations. No detached checkout is needed.
    # M47-specific revision bookkeeping is not imported by the Full DiT
    # runner. All other shared sources remain under the reviewed science gate.
    subprocess.run(["git", "diff", "--quiet", REVIEWED_CONTINUATION, target,
                    "--", *SCIENCE_PATHS,
                    ":(exclude)src/graph_attention/training/m47_10_resume.py"],
                   cwd=repo, check=True)
    # The original scaler/checkpoint I/O functions are now re-exported from
    # a shared module outside src. Qualify exactly the reviewed relocation.
    helper = subprocess.check_output(
        ["git", "rev-parse", f"{target}:scripts/generative_checkpoint_io.py"],
        cwd=repo, text=True,
    ).strip()
    if helper != "efc1b3515a17386dff71dea114d845a3b8c7a8dc":
        raise RuntimeError("unreviewed shared checkpoint I/O implementation")
    if (str(cfg.model._target_).rsplit(".", 1)[-1] != "FullDiTGraphTransformer"
            or str(cfg.data.get("periodic_endpoint_policy", "keep")) != "keep"
            or int(cfg.generative.batch_size) != 8
            or int(cfg.generative.gradient_accumulation_steps) != 2
            or int(cfg.generative.checkpoint_every) != 25
            or tuple(len(manifest[k]) for k in ("train_ids", "validation_ids", "test_ids"))
                != (800, 180, 181)):
        raise RuntimeError("unexpected frozen Full DiT training contract")
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", source, target, "--", *SCIENCE_PATHS,
         "scripts/train_generative.py"], cwd=repo, text=True).splitlines()
    print(json.dumps({"continuation_from": source, "continuation_to": target,
                      "reviewed_scientific_revision": REVIEWED_CONTINUATION,
                      "changed_training_paths": changed,
                      "cross_revision_numerical_equivalence_asserted": False}), flush=True)


def freeze_current(run, checkpoint):
    """Caller owns the same exclusive run lock as training; never overwrite."""
    from scripts.check_m49_restart import exact_tree
    completed = int(checkpoint["epoch"]) + 1
    for path in run.glob("epoch_*.pt"):
        match = re.fullmatch(r"epoch_(\d+)\.pt", path.name)
        if match and int(match.group(1)) > completed:
            raise RuntimeError(f"numbered checkpoint ahead of last.pt: {path}")
    milestone = run / f"epoch_{completed:04d}.pt"
    if milestone.exists():
        existing = torch.load(milestone, map_location="cpu", weights_only=True)
        if not exact_tree(existing, checkpoint):
            raise RuntimeError("current numbered milestone differs from last.pt")
    else:
        with tempfile.TemporaryDirectory(prefix=".continuation_freeze_", dir=run) as temp:
            candidate = Path(temp)/milestone.name
            shutil.copyfile(run/"last.pt", candidate)
            os.link(candidate, milestone)
    return milestone


def main():
    from scripts.train_generative import run_generative_training
    from graph_attention.utils.provenance import collect_runtime_provenance
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--max-epochs", type=int, required=True)
    parser.add_argument("--accept-reviewed-missing-git", action="store_true")
    parser.add_argument("--continue-migrated", action="store_true",
                        help="Continue an already migrated checkpoint on reviewed main")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    repo = Path(__file__).resolve().parents[1]
    if not args.continue_migrated:
        verify_code(repo)
    cfg = OmegaConf.load(run / "resolved_config.yaml")
    if Path(str(cfg.generative.output_root)).resolve() / str(cfg.run_name) != run:
        raise RuntimeError("saved config points at a different run")
    if not cfg.generative.strict_resume or cfg.generative.evaluate_test:
        raise RuntimeError("require strict resume and no test evaluation")
    manifest = json.loads((run / "dataset_split_manifest.json").read_text())
    ckpt = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    runtime = collect_runtime_provenance(repo)
    for key in ("runtime", "hardware"):
        if manifest["runtime_provenance"][key] != runtime[key] or ckpt["runtime_provenance"][key] != runtime[key]:
            raise RuntimeError(f"migration {key} differs from source")
    evidence = None
    if manifest["runtime_provenance"]["git"] == MISSING_GIT:
        evidence = verify_missing_git_evidence(
            run, cfg, repo, ckpt, accepted=args.accept_reviewed_missing_git,
        )
    if args.continue_migrated and not isinstance(ckpt.get("revision_migration"), dict):
        raise RuntimeError("continuation requires an already completed reviewed migration")
    record = validate_migration(manifest, ckpt, runtime, run.name, legacy_evidence=evidence,
                                continuation=args.continue_migrated)
    completed = int(ckpt["epoch"]) + 1
    if args.continue_migrated:
        verify_continuation(repo, record, ckpt, runtime, cfg, manifest)
        if not 1 <= args.max_epochs <= 1000 or args.max_epochs - completed > 25:
            raise ValueError("continuation stages must add at most 25 epochs, with cumulative target <=1000")
    elif not completed < args.max_epochs <= 1000:
        raise ValueError(f"require {completed} < max_epochs <= 1000")
    if int(ckpt["global_step"]) != completed * 50 or len(ckpt["history"]) != completed:
        raise RuntimeError("checkpoint epoch/update/history inconsistency")
    best = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    if int(best["epoch"]) >= completed:
        raise RuntimeError("best.pt is ahead of last.pt")
    backup = run / "pre_rng_migration"
    if "revision_migration" not in ckpt:
        if not backup.exists():
            with tempfile.TemporaryDirectory(prefix=".migration_", dir=run) as temp:
                staged = Path(temp) / "backup"
                staged.mkdir()
                for name in ("last.pt", "best.pt", "history.csv", "resolved_config.yaml",
                             "dataset_split_manifest.json", "standardizers.pt"):
                    shutil.copy2(run / name, staged / name)
                (staged / "migration.json").write_text(json.dumps(record, indent=2) + "\n")
                staged.rename(backup)
        elif json.loads((backup / "migration.json").read_text()) != record:
            raise RuntimeError("existing migration backup describes a different migration")
    elif not backup.is_dir():
        raise RuntimeError("missing pre-migration recovery backup")
    if args.continue_migrated:
        if json.loads((backup/"migration.json").read_text()) != record:
            raise RuntimeError("original migration record differs from preserved evidence")
        if not all(key in ckpt for key in ("training_generator_state", "train_loader_generator_state",
                                           "optimizer_state_dict", "model_state_dict")):
            raise RuntimeError("incomplete checkpoint; refusing continuation")
        milestone = freeze_current(run, ckpt)
        report = {"run": str(run), "source_epoch": completed, "target_epoch": args.max_epochs,
                  "source_global_step": int(ckpt["global_step"]), "frozen_checkpoint": str(milestone),
                  "source_git": ckpt["runtime_provenance"]["git"], "target_git": runtime["git"],
                  "revision_migration": record, "status": "started"}
        from scripts.check_m49_restart import write
        if args.report is not None:
            write(args.report, report)
        print(json.dumps(report, indent=2), flush=True)
        if completed >= args.max_epochs:
            if args.report is not None:
                write(args.report, dict(report, status="already_reached", completed_epochs=completed))
            return
    del ckpt, best
    cfg.generative.resume = True
    cfg.generative.max_epochs = args.max_epochs
    print(json.dumps(record, indent=2), flush=True)
    run_generative_training(cfg, m49_resume_migration=True, m49_legacy_evidence=evidence,
                            m49_resume_continuation=args.continue_migrated)
    if args.continue_migrated:
        final = torch.load(run/"last.pt", map_location="cpu", weights_only=True)
        done = int(final["epoch"]) + 1
        if done != args.max_epochs or int(final["global_step"]) != done*50:
            raise RuntimeError("stage did not reach the requested cumulative epoch")
        if args.report is not None:
            write(args.report, dict(report, status="completed", completed_epochs=done,
                                    global_step=int(final["global_step"]),
                                    resume_revision_history=final.get("resume_revision_history", [])))


if __name__ == "__main__":
    main()
