"""M43 Experiment B: one unchanged M37 model across six 65^3/129^3 HIT cases.

Modes:
  inspect = read-only archive/reference inventory, NO GPU/training
  smoke   = strict M3 references, train-only scaler on a SMALL train subset,
            one checkpointed M37 mixed-case AdamW update, validation by case
  train   = full train-only scaler, case-stratified chronological split,
            checkpointed M37 mixed-resolution Flow Matching with resume

M47 optionally injects global Mach/Reynolds conditions through the existing
adaLN-Zero path. Conditional SR and SGS prediction remain separate tasks.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
from pathlib import Path
import shutil
import socket
import subprocess
import time
from typing import Any, Mapping

import torch
from omegaconf import OmegaConf

from graph_attention.data.multicase_avbp import (
    AVBPMultiCaseHITDataset, DEFAULT_M43_CASES,
)
from graph_attention.data.multicase_split import (
    balanced_case_interleave, temporal_case_split,
)
from graph_attention.data.splits import SplitManifest
from graph_attention.tasks import FlowMatchingTask
from graph_attention.training import fit_train_standardizers
from graph_attention.training.data_pipeline import (
    GraphTaskCollator, task_batch_to_device,
)
from graph_attention.training.model_factory import instantiate_controlled_model
from graph_attention.geometry.relative import periodic_length_from_mesh_metadata
from graph_attention.training.m43_logging_resume import reconcile_resume_signature
from graph_attention.training.m43_tensorboard import (
    M43TensorBoardMonitor, completed_optimizer_steps,
)
from scripts.m47_reference_conditioning import CONDITION_NAMES
from scripts.m47_qualified_setup import (
    eligible_sample_ids, validate_dataset_paths, verify_generated_references,
)
from scripts.generative_checkpoint_io import (
    _atomic_torch_save,
    _load_standardizers,
    _validate_generative_standardizers,
)

FIELDS = ("rho", "rhou", "rhov", "rhow", "rhoE")
M37_RECIPE = {"hidden_dim": 128, "num_heads": 4, "num_layers": 10}


def revision() -> str | None:
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                            text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def file_sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024**2), b""):
            sha.update(block)
    return sha.hexdigest()


def inspect_inventory(
    dataset: AVBPMultiCaseHITDataset,
    *,
    reference_dir: Path | None,
) -> dict[str, Any]:
    cases = []
    for entry in dataset.inventory:
        record = dict(entry)
        if reference_dir is not None:
            record["reference_dir"] = str(reference_dir)
        cases.append(record)
    return {
        "status": "inspection_complete",
        "root": str(dataset.root),
        "cases": cases,
        "samples": len(dataset),
        "reference_policy": (
            "Explicit M3.3 per-case YAML required for smoke/train, with "
            "physical values audited from source case_info.json and run.params. "
            "Directory labels and HDF5 snapshots are NOT reference-scale sources."
        ),
        "temporal_policy": (
            "Sorted solution filenames approximate chronological ordering. "
            "Their spacing in physical eddy turnover times is not yet audited."
        ),
    }


def _case_ids_by_case(dataset: AVBPMultiCaseHITDataset) -> dict[str, tuple[str, ...]]:
    return {
        case.case_id: tuple(dataset.sample_ids[i] for i in dataset.indices_by_case[case.case_id])
        for case in dataset.cases
    }


def _subsample(ids: tuple[str, ...], maximum: int) -> tuple[str, ...]:
    if maximum < 1:
        raise ValueError("smoke subset maximum must be positive")
    if len(ids) <= maximum:
        return ids
    # Select throughout each temporal interval, without sampling from
    # excluded gaps or validation/test periods.
    return tuple(ids[(i + 1) * len(ids) // (maximum + 1)] for i in range(maximum))


def _smoke_split(
    complete: SplitManifest,
    dataset: AVBPMultiCaseHITDataset,
    *,
    train_per_case: int = 1,
    validation_per_case: int = 1,
) -> SplitManifest:
    sections: dict[str, tuple[str, ...]] = {}
    for name, ids in (
        ("train", complete.train_ids),
        ("validation", complete.validation_ids),
        ("test", complete.test_ids),
    ):
        limit = train_per_case if name == "train" else validation_per_case
        selected = []
        for case in dataset.cases:
            items = tuple(s for s in ids if dataset.case_by_sample_id[s] == case.case_id)
            selected.extend(_subsample(items, limit))
        sections[name] = tuple(selected)
    return SplitManifest(
        train_ids=sections["train"],
        validation_ids=sections["validation"],
        test_ids=sections["test"],
    )


def _indices_by_case(
    sample_ids: tuple[str, ...],
    dataset: AVBPMultiCaseHITDataset,
) -> dict[str, tuple[int, ...]]:
    index = {sample_id: i for i, sample_id in enumerate(dataset.sample_ids)}
    partition = set(sample_ids)
    return {
        case.case_id: tuple(i for i in dataset.indices_by_case[case.case_id]
                            if dataset.sample_ids[i] in partition)
        for case in dataset.cases
    }


def _references_signature(dataset: AVBPMultiCaseHITDataset) -> dict[str, dict[str, Any]]:
    signature = {}
    schemes = set()
    for case in dataset.cases:
        definition = dataset.case_definitions[case.case_id]
        schemes.add(definition.reference_scales.scheme)
        references = definition.reference_scales
        for name in ("rho_ref", "U_ref", "L_ref"):
            scale = references[name]
            if (scale.value <= 0 or scale.inference_available is not True
                or scale.provenance is None or not scale.provenance.strip()):
                raise ValueError(
                    f"{case.case_id}: invalid or unavailable declared {name}"
                )
        signature[case.case_id] = {
            "file": str(definition.source_path),
            "sha256": file_sha256(definition.source_path),
            "scheme": references.scheme,
            "references": {
                name: {
                    "value": references[name].value,
                    "definition": references[name].definition,
                    "units": references[name].units,
                    "provenance": references[name].provenance,
                } for name in ("rho_ref", "U_ref", "L_ref")
            },
        }
    if len(schemes) != 1:
        raise ValueError(
            "M43-B requires one coherent physical reference scheme across all cases"
        )
    return signature


def build_recipe(*, checkpointing: bool = True) -> Any:
    cfg = OmegaConf.load(
        str(Path(__file__).resolve().parents[1] / "configs/model/dinat_dit.yaml")
    )
    for key, value in M37_RECIPE.items():
        cfg[key] = value
    cfg.mlp_ratio = 4
    cfg.condition_embed_dim = 128
    cfg.sparse_attention_backend = "torch_sparse"
    cfg.include_self_attention = False
    cfg.activation_checkpointing = bool(checkpointing)
    return cfg


def _one_batch(
    dataset: AVBPMultiCaseHITDataset,
    index: int,
    *,
    collator: GraphTaskCollator,
    standardizers: Any,
    device: torch.device,
):
    sample = dataset[index]
    host = collator([sample])
    cuda_batch = task_batch_to_device(host, device=device, dtype=torch.float32)
    prepared = standardizers.transform(cuda_batch)
    return prepared


def _forward(
    model: torch.nn.Module, problem, *, single_graph_forward: bool = False,
) -> torch.Tensor:
    """Native single-graph opt-in; packed Triton training uses segmented adaLN."""

    if single_graph_forward and (
        problem.num_graphs != 1
        or problem.conditioning.shape[0] != 1
        or problem.batch_index.ndim != 1
        or problem.batch_index.shape[0] != problem.inputs.shape[0]
        or not bool((problem.batch_index == 0).all())
    ):
        raise ValueError("single_graph_forward requires exactly one packed physical graph")
    kwargs = {}
    length = periodic_length_from_mesh_metadata(
        getattr(getattr(problem, "source", None), "mesh_metadata", ())
    )
    if length is not None:
        kwargs["periodic_length"] = length
    if (not single_graph_forward
            and getattr(model, "sparse_attention_backend", None) == "torch_sparse_triton"):
        # Reuse contiguous physical-graph offsets. B=1 avoids a GPU sync.
        if problem.num_graphs == 1:
            sizes = (problem.inputs.shape[0],)
        else:
            sizes = tuple(int(n) for n in (problem.ptr[1:] - problem.ptr[:-1]).tolist())
        kwargs["graph_sizes"] = sizes

    return model(
        problem.inputs,
        coords=problem.coords,
        edge_index=problem.edge_index,
        batch_index=None if single_graph_forward else problem.batch_index,
        conditioning=problem.conditioning,
        attention_edge_indices=problem.attention_edge_indices,
        **kwargs,
    )


def _append(collector: dict[str, list[float]], category: str, loss: float) -> None:
    collector.setdefault(category, []).append(loss)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _summarize_times(collector: Mapping[str, list[float]]) -> dict[str, Any]:
    return {
        key: {"mean_seconds": sum(values) / len(values), "physical_samples": len(values)}
        for key, values in collector.items() if values
    }


def _summarize_losses(collector: Mapping[str, list[float]]) -> dict[str, Any]:
    result = {}
    for name, values in collector.items():
        if not values:
            continue
        result[name] = {
            "mse": sum(values) / len(values), "physical_samples": len(values)
        }
    return result


def evaluate(
    dataset: AVBPMultiCaseHITDataset,
    indices: tuple[int, ...],
    *,
    model: torch.nn.Module,
    task: FlowMatchingTask,
    standardizers: Any,
    collator: GraphTaskCollator,
    device: torch.device,
    single_graph_forward: bool = False,
) -> dict[str, Any]:
    model.eval()
    by_case: dict[str, list[float]] = {}
    by_resolution: dict[str, list[float]] = {}
    losses = []
    with torch.inference_mode():
        for index in indices:
            prepared = _one_batch(
                dataset, index, collator=collator,
                standardizers=standardizers, device=device,
            )
            problem = task.make_validation_problem(prepared)
            aggregate = task.training_loss(_forward(
                model, problem, single_graph_forward=single_graph_forward,
            ), problem)
            if aggregate.sample_count != 1:
                raise RuntimeError("evaluation microbatch must be one physical sample")
            scalar = float(aggregate.mean.detach().cpu())
            if not (0 <= scalar < float("inf")):
                raise FloatingPointError("non-finite validation velocity MSE")
            case = dataset.case_by_sample_id[dataset.sample_ids[index]]
            resolution = str(dataset.resolution_by_sample_id[dataset.sample_ids[index]])
            _append(by_case, case, scalar)
            _append(by_resolution, resolution, scalar)
            losses.append(scalar)
            del prepared, problem, aggregate
    if not losses:
        raise ValueError("evaluation split is empty")
    return {
        "mean": sum(losses) / len(losses),
        "samples": len(losses),
        "by_case": _summarize_losses(by_case),
        "by_resolution": _summarize_losses(by_resolution),
    }


def train_epoch(
    dataset: AVBPMultiCaseHITDataset,
    selected: dict[str, tuple[int, ...]],
    *,
    epoch: int, seed: int, accumulation: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    task: FlowMatchingTask,
    standardizers: Any,
    collator: GraphTaskCollator,
    device: torch.device,
    generator: torch.Generator,
    max_steps: int | None = None,
    tensorboard: M43TensorBoardMonitor | None = None,
    optimizer_step_offset: int = 0,
    single_graph_forward: bool = False,
) -> dict[str, Any]:
    order = balanced_case_interleave(selected, seed=seed, epoch=epoch)
    model.train()
    losses: list[float] = []
    by_case: dict[str, list[float]] = {}
    by_resolution: dict[str, list[float]] = {}
    forward_by_resolution: dict[str, list[float]] = {}
    backward_by_resolution: dict[str, list[float]] = {}
    step_wall_seconds: list[float] = []
    step_count = 0
    started = time.perf_counter()
    for start in range(0, len(order), accumulation):
        _synchronize(device)
        step_started = time.perf_counter()
        step_indices = order[start:start+accumulation]
        step_losses: list[float] = []
        step_case_losses: dict[str, float] = {}
        step_resolution_losses: dict[str, list[float]] = {}
        step_forward_by_resolution: dict[str, list[float]] = {}
        step_backward_by_resolution: dict[str, list[float]] = {}
        optimizer.zero_grad(set_to_none=True)
        try:
            for index in step_indices:
                prepared = _one_batch(
                    dataset, index, collator=collator,
                    standardizers=standardizers, device=device,
                )
                problem = task.make_training_problem(
                    prepared, generator=generator,
                )
                _synchronize(device)
                forward_started = time.perf_counter()
                aggregate = task.training_loss(
                    _forward(model, problem, single_graph_forward=single_graph_forward),
                    problem,
                )
                _synchronize(device)
                forward_seconds = time.perf_counter() - forward_started
                if aggregate.sample_count != 1:
                    raise RuntimeError("microbatch must contain one physical sample")
                scalar = float(aggregate.mean.detach().cpu())
                if not (0 <= scalar < float("inf")):
                    raise FloatingPointError("non-finite Flow Matching velocity MSE")
                # Exact M6 equal-physical-sample objective:
                # sum per-sample gradients then divide by number of samples
                # actually used in the optimizer step (including short last).
                _synchronize(device)
                backward_started = time.perf_counter()
                aggregate.loss_sum.backward()
                _synchronize(device)
                backward_seconds = time.perf_counter() - backward_started
                losses.append(scalar)
                sample_id = dataset.sample_ids[index]
                resolution = str(dataset.resolution_by_sample_id[sample_id])
                _append(by_case, dataset.case_by_sample_id[sample_id], scalar)
                _append(by_resolution, resolution, scalar)
                _append(forward_by_resolution, resolution, forward_seconds)
                _append(backward_by_resolution, resolution, backward_seconds)
                if tensorboard is not None:
                    step_losses.append(scalar)
                    step_case_losses[dataset.case_by_sample_id[sample_id]] = scalar
                    _append(step_resolution_losses, resolution, scalar)
                    _append(step_forward_by_resolution, resolution, forward_seconds)
                    _append(step_backward_by_resolution, resolution, backward_seconds)
                del aggregate, problem, prepared

            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(1.0 / len(step_indices))
            optimizer.step()
            _synchronize(device)
        except Exception:
            optimizer.zero_grad(set_to_none=True)
            raise
        step_wall_seconds.append(time.perf_counter() - step_started)
        step_count += 1
        if tensorboard is not None:
            tensorboard.log_step(
                epoch=epoch,
                global_step=optimizer_step_offset + step_count,
                step_mean_velocity_mse=sum(step_losses) / len(step_losses),
                running_epoch_velocity_mse=sum(losses) / len(losses),
                samples_per_step=len(step_indices),
                elapsed_seconds=step_wall_seconds[-1],
                per_case_loss=step_case_losses,
                per_resolution_loss={
                    key: sum(values) / len(values)
                    for key, values in step_resolution_losses.items()
                },
                forward_per_resolution_seconds={
                    key: sum(values) for key, values in step_forward_by_resolution.items()
                },
                backward_per_resolution_seconds={
                    key: sum(values) for key, values in step_backward_by_resolution.items()
                },
                optimizer=optimizer,
                model=model,
                device=device,
            )
        elapsed = time.perf_counter() - started
        print(
            f"[M43-B] epoch={epoch} optimizer_step={step_count} "
            f"samples={len(losses)} last_batch_size={len(step_indices)} "
            f"mean_train_velocity_mse={sum(losses)/len(losses):.8e} "
            f"epoch_wall_s={elapsed:.1f}",
            flush=True,
        )
        if max_steps is not None and step_count >= max_steps:
            break
    if not losses:
        raise ValueError("epoch trained on no physical samples")
    return {
        "mean": sum(losses) / len(losses),
        "samples": len(losses),
        "optimizer_steps": step_count,
        "wall_seconds": time.perf_counter() - started,
        "by_case": _summarize_losses(by_case),
        "by_resolution": _summarize_losses(by_resolution),
        "forward_by_resolution": _summarize_times(forward_by_resolution),
        "backward_by_resolution": _summarize_times(backward_by_resolution),
        "mean_optimizer_step_seconds": sum(step_wall_seconds) / step_count,
        "physical_samples_per_second": len(losses) / (time.perf_counter() - started),
    }


def load_training_checkpoint(
    path: Path, *,
    signature_sha256: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    generator: torch.Generator,
) -> dict[str, Any]:
    """Restore all mutable optimizer-step state, rejecting a mismatched run."""

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("signature_sha256") != signature_sha256:
        raise RuntimeError("checkpoint signature differs from manifest")
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    generator.set_state(checkpoint["training_generator_state"])
    return checkpoint


def _manifest_signature(
    dataset: AVBPMultiCaseHITDataset,
    split: SplitManifest,
    references: dict,
    *,
    mode: str, seed: int, embargo: int, accumulation: int,
    signature_extras: dict[str, Any] | None = None,
) -> dict[str, Any]:
    content = {
        "mode": mode, "revision": revision(),
        "root": str(dataset.root),
        "samples": [
            {
                "id": spec.sample_id,
                "path": str(spec.snapshot_file),
                "snapshot_size": Path(spec.snapshot_file).stat().st_size,
                "snapshot_mtime_ns": Path(spec.snapshot_file).stat().st_mtime_ns,
                "mesh": str(spec.mesh_file),
                "mesh_size": Path(spec.mesh_file).stat().st_size,
                "mesh_mtime_ns": Path(spec.mesh_file).stat().st_mtime_ns,
                "case_id": spec.case_id,
            } for spec in dataset.sample_specs
        ],
        "train_ids": list(split.train_ids),
        "validation_ids": list(split.validation_ids),
        "test_ids": list(split.test_ids),
        "references": references,
        "seed": seed, "temporal_embargo": embargo,
        "accumulation": accumulation, "model": M37_RECIPE,
        "checkpointing": True,
        "physical_nondimensionalization": True,
        "time_embedding_scale": 1000.0,
    }
    if signature_extras is not None:
        content["m47_physical_conditions"] = signature_extras
    serialized = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return {
        "sha256": hashlib.sha256(serialized.encode()).hexdigest(),
        "content": content,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.mode not in {"inspect", "smoke", "train"}:
        raise ValueError("mode must be inspect, smoke or train")
    condition_mode = getattr(args, "conditioning_mode", "none")
    if condition_mode not in CONDITION_NAMES:
        raise ValueError(f"unsupported M47 conditioning mode: {condition_mode!r}")
    campaign_variant = getattr(args, "campaign_variant", None)
    checkpoint_every = int(getattr(args, "checkpoint_every", 0))
    if campaign_variant is not None:
        if (campaign_variant not in ("a1", "a2", "a3")
                or condition_mode != "mach_re"
                or args.mode != "train"
                or checkpoint_every != 10):
            raise ValueError("M47.10 requires train, mach_re, A1/A2/A3 and checkpoint_every=10")
    elif checkpoint_every != 0:
        raise ValueError("periodic checkpoint milestones are reserved for M47.10")
    qualified_path = getattr(args, "qualified_manifest", None)
    provenance = None
    selected_ids = None
    if qualified_path is not None:
        if (getattr(args, "source_inventory", None) is None
            or getattr(args, "selection_policy", None) is None
            or getattr(args, "reference_audit", None) is None):
            raise ValueError("M47 requires full inventory, selection policy and physical reference audit")
        qualified_path = Path(qualified_path).expanduser().resolve(strict=True)
        source_inventory = Path(args.source_inventory).expanduser().resolve(strict=True)
        selection_policy = Path(args.selection_policy).expanduser().resolve(strict=True)
        reference_audit = Path(args.reference_audit).expanduser().resolve(strict=True)
        selected_ids, provenance = eligible_sample_ids(
            qualified_path, source_inventory, selection_policy)
    elif condition_mode != "none":
        raise ValueError("physics conditioning requires a qualified stationary manifest")
    root = Path(args.root).expanduser()
    reference_dir = (
        None if args.reference_dir is None
        else Path(args.reference_dir).expanduser().resolve()
    )
    if provenance is not None:
        if reference_dir is None:
            raise ValueError("M47 requires derived case references")
        provenance.update(verify_generated_references(reference_dir, reference_audit))
        provenance["condition_mode"] = condition_mode
        provenance["conditioning_parameters"] = list(CONDITION_NAMES[condition_mode])
    dataset = AVBPMultiCaseHITDataset(
        root=root,
        cases=DEFAULT_M43_CASES,
        reference_dir=reference_dir,
        require_references=args.mode != "inspect",
        expected_snapshots_per_case=100,
        selected_sample_ids=selected_ids,
    )
    if qualified_path is not None:
        validate_dataset_paths(dataset, qualified_path)
    recipe = build_recipe()
    normalization_dataset = dataset
    if campaign_variant is not None:
        if qualified_path is None or provenance is None:
            raise ValueError("M47.10 requires the frozen qualified six-case sample inventory")
        from graph_attention.data.m47_variants import M47VariantDataset
        # Fit the SAME unique-physical-node train-only channel scaler for
        # A1/A2/A3; stored duplicate faces must not silently change moments.
        source_dataset = dataset
        normalization_dataset = M47VariantDataset(source_dataset, variant="a2")
        dataset = M47VariantDataset(source_dataset, variant=campaign_variant)
        recipe.use_absolute_coordinate_embedding = False
        recipe.sparse_attention_backend = "torch_sparse_triton"
        provenance = {
            **provenance,
            "m47_10_campaign": {
                "variant": campaign_variant,
                "absolute_coordinate_embedding": False,
                "periodic_endpoint_policy": (
                    "keep" if campaign_variant == "a1" else "drop_max"
                ),
                "periodic_wrap_graph": campaign_variant == "a3",
                "gaussian_source": "iid_unit_gaussian_on_model_nodes",
                "train_scaler_node_policy": "unique_nodes_for_all_arms",
                "checkpoint_every": checkpoint_every,
                "effective_model_config": OmegaConf.to_container(recipe, resolve=True),
            },
        }
    destination = Path(args.run_dir).expanduser().resolve()
    if args.mode == "inspect":
        # Archive inspection needs no physical scaling or GPU and is safe
        # before cases have fully audited reference definitions.
        report = inspect_inventory(dataset, reference_dir=reference_dir)
        destination.mkdir(parents=True, exist_ok=True)
        atomic_json(destination / "inventory.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return report

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        raise RuntimeError("M43-B pilot is single-process; DDP unsupported")
    if not torch.cuda.is_available():
        raise RuntimeError("M43-B training/smoke requires a CUDA GPU")
    if args.mode == "smoke" and args.resume:
        raise ValueError("smoke mode cannot resume a scientific run")
    if args.mode == "train" and args.max_epochs < 1:
        raise ValueError("max_epochs must be positive")
    if args.accumulation != len(dataset.cases):
        raise ValueError(
            "M43-B equal-case optimizer windows require accumulation=6 "
            "(one sample per case, alternating 65^3/129^3)"
        )
    if args.mode == "train" and args.smoke_steps is not None:
        raise ValueError("smoke_steps must not be passed to scientific train mode")
    refs = _references_signature(dataset)
    split_plan = temporal_case_split(
        _case_ids_by_case(dataset),
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        temporal_embargo=args.temporal_embargo,
    )
    split = (
        _smoke_split(split_plan.manifest, dataset)
        if args.mode == "smoke" else split_plan.manifest
    )
    signature = _manifest_signature(
        dataset, split, refs, mode=args.mode,
        seed=args.seed, embargo=args.temporal_embargo,
        accumulation=args.accumulation,
        signature_extras=provenance,
    )
    if destination.exists() and not args.resume:
        raise FileExistsError(
            f"output directory already exists: {destination}; "
            "choose a new run directory or use --resume for train"
        )
    reviewed_resume_audit = None
    reviewed_resume = getattr(args, "allow_m47_10_reviewed_resume", False)
    if reviewed_resume and (not args.resume or campaign_variant is None
                            or args.allow_logging_only_resume or args.lr != 1.0e-4):
        raise ValueError("reviewed resume requires M47.10 --resume, original lr and no legacy migration")
    if args.resume:
        stored = json.loads((destination / "run_signature.json").read_text())
        if reviewed_resume:
            from graph_attention.training.m47_10_resume import reconcile_reviewed_resume
            signature, reviewed_resume_audit = reconcile_reviewed_resume(
                stored, signature, variant=campaign_variant,
                repo=Path(__file__).resolve().parents[1],
            )
            logging_resume_audit = None
        else:
            signature, logging_resume_audit = reconcile_resume_signature(
                stored, signature,
                allow_logging_only_revision=args.allow_logging_only_resume,
                repo_root=Path(__file__).resolve().parents[1],
            )
        if logging_resume_audit is not None:
            atomic_json(destination / "logging_only_resume_audit.json",
                        logging_resume_audit)
            print(
                "[M43-B] Explicit logging-only resume accepted; "
                "original checkpoint and run manifest signature retained",
                flush=True,
            )
    else:
        destination.mkdir(parents=True, exist_ok=False)
        atomic_json(destination / "run_signature.json", signature)
        if qualified_path is not None:
            for src, name in (
                (qualified_path, "qualified_manifest.json"),
                (source_inventory, "full_source_inventory.json"),
                (selection_policy, "stationarity_policy.json"),
                (reference_audit, "physical_reference_audit.json"),
            ):
                shutil.copy2(src, destination / name)
        atomic_json(destination / "inventory.json", inspect_inventory(
            dataset, reference_dir=reference_dir,
        ))
        atomic_json(destination / "split.json", {
            "train_ids": list(split.train_ids),
            "validation_ids": list(split.validation_ids),
            "test_ids": list(split.test_ids),
            "excluded_ids": list(split_plan.excluded_ids),
            "case_intervals": split_plan.by_case,
            "split_policy": "per-case chronological with index embargo",
            "temporal_embargo": args.temporal_embargo,
            "warning": (
                "File index gap does not establish physical temporal decorrelation; "
                "audit snapshot time versus large-eddy turnover time separately."
            ),
        })
        for case in dataset.cases:
            definition = dataset.case_definitions[case.case_id]
            shutil.copy2(
                definition.source_path,
                destination / ("ref_" + case.case_id.replace("/", "_") + ".yaml"),
            )

    index_by_id = {sid: i for i, sid in enumerate(dataset.sample_ids)}
    train_indices = tuple(index_by_id[sid] for sid in split.train_ids)
    validation_indices = tuple(index_by_id[sid] for sid in split.validation_ids)
    test_indices = tuple(index_by_id[sid] for sid in split.test_ids)
    task = FlowMatchingTask(
        state_fields=FIELDS,
        conditioning_parameters=CONDITION_NAMES[condition_mode],
        physical_nondimensionalization=True,
        validation_seed=1234,
        time_embedding_scale=1000.0,
    )
    standardizers_path = destination / "standardizers.pt"
    if args.resume:
        standardizers = _load_standardizers(standardizers_path)
        if tuple(standardizers.train_sample_ids) != split.train_ids:
            raise RuntimeError("saved scaler trained on wrong split")
        if not standardizers.physical_nondimensionalization:
            raise RuntimeError("saved scaler does not implement M3.3 preprocessing")
    else:
        print(f"[M43-B] Fitting train-only sample-balanced scaler "
              f"on {len(train_indices)} snapshots", flush=True)
        started = time.perf_counter()
        standardizers = fit_train_standardizers(
            task, (normalization_dataset[i] for i in train_indices),
            dataset.field_catalog, split,
        )
        _validate_generative_standardizers(standardizers)
        _atomic_torch_save({
            "weighting": standardizers.weighting,
            "physical_nondimensionalization": standardizers.physical_nondimensionalization,
            "train_sample_ids": standardizers.train_sample_ids,
            "inputs": {
                "channel_names": standardizers.inputs.channel_names,
                "mean": standardizers.inputs.mean,
                "scale": standardizers.inputs.scale,
            },
            "targets": {
                "channel_names": standardizers.targets.channel_names,
                "mean": standardizers.targets.mean,
                "scale": standardizers.targets.scale,
            },
        }, standardizers_path)
        print(f"[M43-B] Train-only scaling fit in "
              f"{time.perf_counter()-started:.2f} s", flush=True)
    _validate_generative_standardizers(standardizers)
    print("[M43-B] shared dimensionless channel mean: "
          + str(standardizers.inputs.mean.tolist()), flush=True)
    print("[M43-B] shared dimensionless channel std: "
          + str(standardizers.inputs.scale.tolist()), flush=True)

    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    collator = GraphTaskCollator(
        task, dataset.field_catalog,
        {"attention_edge_indices": {"dilated": "exact_two_hop"}},
    )
    probe = collator([dataset[validation_indices[0]]])
    model_probe = task.make_validation_problem(standardizers.transform(probe))
    model, initialization = instantiate_controlled_model(
        recipe, model_probe, seed=args.seed,
    )
    model = model.to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    device_standardizers = standardizers.to(device=device, dtype=torch.float32)
    generator = torch.Generator(device=device).manual_seed(args.seed + 1000)

    best_loss = float("inf")
    start_epoch = 0
    history: list[dict[str, Any]] = []
    m47_resume_history = []
    execution_revision = revision() if campaign_variant is not None else None
    if args.resume:
        checkpoint = load_training_checkpoint(
            destination / "last.pt", signature_sha256=signature["sha256"],
            model=model, optimizer=optimizer, generator=generator,
        )
        start_epoch = int(checkpoint["epoch"]) + 1
        if campaign_variant is not None:
            min_completed = int(getattr(args, "min_completed_epochs", 0))
            if not min_completed <= start_epoch <= args.max_epochs:
                raise RuntimeError(
                    f"M47.10 resume has {start_epoch} completed epochs; "
                    f"required interval is [{min_completed}, {args.max_epochs}]"
                )
        best_loss = float(checkpoint["best_validation_velocity_mse"])
        history = list(checkpoint["history"])
        if not (destination / "best.pt").exists():
            raise FileNotFoundError("resume requires saved best.pt")
        if checkpoint_every:
            # Reconcile an interruption after last.pt but before its milestone.
            for completed in range(checkpoint_every, start_epoch + 1, checkpoint_every):
                milestone = destination / f"epoch_{completed:04d}.pt"
                if not milestone.exists():
                    if completed != start_epoch:
                        raise FileNotFoundError(
                            f"missing completed checkpoint milestone {milestone}"
                        )
                    _atomic_torch_save(checkpoint, milestone)
        if campaign_variant is not None:
            m47_resume_history = list(checkpoint.get("m47_10_resume_history", []))
            previous_execution = checkpoint.get("m47_10_execution_revision", signature["content"]["revision"])
            if previous_execution != execution_revision and reviewed_resume_audit is None:
                raise RuntimeError("M47.10 execution revision changed without reviewed resume")
            if reviewed_resume_audit is not None:
                m47_resume_history.append({
                    **reviewed_resume_audit,
                    "previous_checkpoint_execution_revision": previous_execution,
                    "completed_epochs": start_epoch,
                })
                atomic_json(destination / "m47_10_resume_audit.json",
                            {"resume_history": m47_resume_history})
        print(f"[M43-B] Resuming from epoch {start_epoch}", flush=True)

    by_case = _indices_by_case(split.train_ids, dataset)
    torch.cuda.reset_peak_memory_stats(device)
    num_epochs = 1 if args.mode == "smoke" else args.max_epochs
    monitor = (
        None if args.disable_tensorboard
        else M43TensorBoardMonitor(destination, resume=args.resume, history=history)
    )
    with (monitor if monitor is not None else nullcontext()) as active_monitor:
        for epoch in range(start_epoch, num_epochs):
            print(f"[M43-B] start epoch {epoch}, mode={args.mode}, "
                  f"resolution_order={[c.side for c in dataset.cases]}", flush=True)
            started = time.perf_counter()
            train_stats = train_epoch(
                dataset, by_case,
                epoch=epoch, seed=args.seed, accumulation=args.accumulation,
                model=model, optimizer=optimizer, task=task,
                standardizers=device_standardizers,
                collator=collator, device=device, generator=generator,
                max_steps=1 if args.mode == "smoke" else None,
                tensorboard=active_monitor,
                optimizer_step_offset=completed_optimizer_steps(history),
            )
            validation = evaluate(
                dataset, validation_indices, model=model, task=task,
                standardizers=device_standardizers,
                collator=collator, device=device,
            )
            row = {
                "epoch": epoch,
                "train": train_stats,
                "validation": validation,
                "epoch_wall_seconds": time.perf_counter() - started,
            }
            history.append(row)
            atomic_json(destination / "history.json", {"epochs": history})
            with (destination / "history.csv").open("w", newline="") as stream:
                columns = [
                    "epoch", "train_velocity_mse", "validation_velocity_mse",
                    "train_samples", "optimizer_steps", "epoch_wall_seconds",
                    "validation_65_mse", "validation_129_mse",
                ]
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                for recorded in history:
                    groups = recorded["validation"]["by_resolution"]
                    writer.writerow({
                        "epoch": recorded["epoch"],
                        "train_velocity_mse": recorded["train"]["mean"],
                        "validation_velocity_mse": recorded["validation"]["mean"],
                        "train_samples": recorded["train"]["samples"],
                        "optimizer_steps": recorded["train"]["optimizer_steps"],
                        "epoch_wall_seconds": recorded["epoch_wall_seconds"],
                        "validation_65_mse": groups.get("65", {}).get("mse"),
                        "validation_129_mse": groups.get("129", {}).get("mse"),
                    })
            is_best = validation["mean"] < best_loss
            if is_best:
                best_loss = validation["mean"]
            checkpoint = {
                "epoch": epoch, "model_class": type(model).__name__,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "training_generator_state": generator.get_state(),
                "initialization": initialization,
                "signature_sha256": signature["sha256"],
                "best_validation_velocity_mse": best_loss,
                "history": history,
                "train_only_scaler_file": "standardizers.pt",
                "activation_checkpointing": True,
            }
            if campaign_variant is not None:
                checkpoint["m47_10_execution_revision"] = execution_revision
                checkpoint["m47_10_resume_history"] = m47_resume_history
            _atomic_torch_save(checkpoint, destination / "last.pt")
            if checkpoint_every and (epoch + 1) % checkpoint_every == 0:
                milestone = destination / f"epoch_{epoch + 1:04d}.pt"
                if milestone.exists():
                    raise FileExistsError(f"refusing to overwrite milestone {milestone}")
                _atomic_torch_save(checkpoint, milestone)
            if is_best:
                _atomic_torch_save(checkpoint, destination / "best.pt")
            print(
                f"[M43-B] epoch {epoch} train={train_stats['mean']:.6e} "
                f"validation={validation['mean']:.6e} "
                f"per_resolution={validation['by_resolution']} "
                f"elapsed_s={row['epoch_wall_seconds']:.1f}", flush=True,
            )
            if active_monitor is not None:
                active_monitor.log_epoch(row, completed_optimizer_steps(history))
    checkpoint_recovery_verified = False
    if args.mode == "smoke":
        # Exercise the same model/optimizer/generator recovery path used on resume.
        weights_before = {
            name: value.detach().cpu().clone() for name, value in model.state_dict().items()
        }
        generator_before = generator.get_state().clone()
        load_training_checkpoint(
            destination / "last.pt", signature_sha256=signature["sha256"],
            model=model, optimizer=optimizer, generator=generator,
        )
        if any(
            not torch.equal(value.detach().cpu(), weights_before[name])
            for name, value in model.state_dict().items()
        ) or not torch.equal(generator.get_state(), generator_before):
            raise RuntimeError("smoke checkpoint restore changed model or RNG state")
        checkpoint_recovery_verified = True
    # Leave the M47.10 test split sealed for an independent final benchmark.
    # The historical M43/M47 output behavior is intentionally unchanged.
    best = torch.load(
        destination / "best.pt", map_location="cpu", weights_only=True,
    )
    model.load_state_dict(best["model_state_dict"])
    test_stats = None
    if campaign_variant is None:
        test_stats = evaluate(
            dataset, test_indices, model=model, task=task,
            standardizers=device_standardizers, collator=collator,
            device=device,
        )
    summary = {
        "status": "smoke_passed" if args.mode == "smoke" else "train_complete",
        "mode": args.mode,
        "conditioning_mode": condition_mode,
        "conditioning_parameters": list(CONDITION_NAMES[condition_mode]),
        "qualified_stationarity_manifest": bool(qualified_path),
        "m47_training_hyperparameters": (
            {"seed": args.seed, "learning_rate": args.lr, "planned_epochs": args.max_epochs}
            if provenance is not None else None
        ),
        "host": socket.gethostname(),
        "code_revision": revision(),
        "signature_sha256": signature["sha256"],
        "num_physical_samples": len(dataset),
        "train_samples": len(train_indices),
        "validation_samples": len(validation_indices),
        "test_samples": len(test_indices),
        "excluded_samples": len(split_plan.excluded_ids),
        "checkpointed_m37": True,
        "m47_10_campaign_variant": campaign_variant,
        "m47_10_saved_milestones": (
            [f"epoch_{e:04d}.pt" for e in range(checkpoint_every, args.max_epochs + 1, checkpoint_every)]
            if checkpoint_every else []
        ),
        "m47_10_evaluated_test": campaign_variant is None,
        "checkpoint_recovery_verified": checkpoint_recovery_verified,
        "optimizer_accumulation": args.accumulation,
        "training_performance_final_epoch": {
            "forward_by_resolution": history[-1]["train"]["forward_by_resolution"],
            "backward_by_resolution": history[-1]["train"]["backward_by_resolution"],
            "mean_optimizer_step_seconds": history[-1]["train"][
                "mean_optimizer_step_seconds"
            ],
            "physical_samples_per_second": history[-1]["train"][
                "physical_samples_per_second"
            ],
        },
        "physical_nondimensionalization": True,
        "scaler": (
            "train_only_sample_balanced_M6_unique_nodes"
            if campaign_variant is not None else "train_only_sample_balanced_M6"
        ),
        "best_epoch": int(best["epoch"]),
        "best_validation_velocity_mse": float(
            best["best_validation_velocity_mse"]
        ),
        "test_at_best_validation": test_stats,
        "per_case_validation_at_best": history[int(best["epoch"])]["validation"]["by_case"],
        "per_resolution_validation_at_best": history[int(best["epoch"])]["validation"]["by_resolution"],
        "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        "gpu_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
        "history": history,
        "scientific_caveats": [
            "Resolution is confounded with Reynolds number (Re54 vs Re94).",
            "Temporal index gap does not establish physical decorrelation.",
            (
                "A3 uses verified Cartesian periodic wrapping, not an AVBP "
                "SOLUTBOUND topology mapping."
                if campaign_variant == "a3" else
                "AVBP periodic SOLUTBOUND mapping not yet added to graph topology."
            ),
            "One optimizer sees both resolutions; this is not conditional SR.",
            "Smoke mode uses limited training-split statistics and is diagnostic only.",
        ],
    }
    atomic_json(destination / "summary.json", summary)
    print(json.dumps({
        "status": summary["status"],
        "run_dir": str(destination),
        "best_epoch": summary["best_epoch"],
        "best_validation": summary["best_validation_velocity_mse"],
        "test": summary["test_at_best_validation"],
        "gpu_peak_allocated_gib": summary["gpu_peak_allocated_gib"],
    }, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("inspect", "smoke", "train"),
                        default="inspect")
    parser.add_argument("--root", type=Path,
                        default=Path("/archivenfs/phlusim/HIT_DNS_COMP"))
    parser.add_argument("--reference-dir", type=Path, default=None)
    parser.add_argument("--qualified-manifest", type=Path, default=None)
    parser.add_argument("--source-inventory", type=Path, default=None)
    parser.add_argument("--selection-policy", type=Path, default=None)
    parser.add_argument("--reference-audit", type=Path, default=None)
    parser.add_argument("--conditioning-mode", choices=tuple(CONDITION_NAMES), default="none")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--temporal-embargo", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--max-epochs", type=int, default=2)
    parser.add_argument("--campaign-variant", choices=("a1", "a2", "a3"), default=None)
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--min-completed-epochs", type=int, default=0,
                        help="Require a minimum existing completed epoch count for M47.10 staged resume")
    parser.add_argument("--allow-m47-10-reviewed-resume", action="store_true",
                        help="Explicit narrow migration of the three reviewed M47.10 runs")
    parser.add_argument(
        "--allow-logging-only-resume", action="store_true",
        help=("Explicitly permit the reviewed TensorBoard-only code revision "
              "delta from the ff85188 M43-B pilot, never a scientific change"),
    )
    parser.add_argument(
        "--disable-tensorboard", action="store_true",
        help="Disable TensorBoard event recording without changing training",
    )
    parser.add_argument("--smoke-steps", type=int, default=None)
    args = parser.parse_args()
    if args.min_completed_epochs < 0 or args.min_completed_epochs > args.max_epochs:
        parser.error("minimum completed epoch count must be between zero and max epochs")
    if args.min_completed_epochs and (not args.resume or args.campaign_variant != "a3"):
        parser.error("minimum completed epoch count requires A3 resume")
    if args.mode == "smoke" and args.smoke_steps not in (None, 1):
        raise ValueError("smoke runs exactly one optimizer step")
    run(args)


if __name__ == "__main__":
    main()
