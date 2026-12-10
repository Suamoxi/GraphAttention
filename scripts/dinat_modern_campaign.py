"""Matched modernization arms on the frozen M49 periodic HIT control.

Reuses the M49 real-mesh optimizer benchmark and production training runner.
The wavelength set comes from periodic_mesh_scales_526456.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from graph_attention.training.data_pipeline import GraphTaskCollator
from graph_attention.utils.provenance import collect_runtime_provenance
from graph_attention.utils.precision import STRICT_FP32, enable_strict_fp32, require_strict_fp32
from scripts.benchmark_m49_depth import trial, choose_trial
from scripts.evaluate_m49_generation import write
from scripts.train_generative import (
    _load_standardizers, _task_adapter, run_generative_training,
)

WAVELENGTHS = (0.13884009181744894, 0.2267249205292772, 0.2776801836348979)
ARMS = {
    "a0": (False, 0., "displacement", "gelu"),
    "a1": (True, 0., "displacement", "gelu"),
    "a2": (False, .5, "displacement", "gelu"),
    "a3": (True, .5, "displacement", "gelu"),
    "a4": (True, .5, "distance", "gelu"),
    "a5": (True, 0., "fourier", "gelu"),
    "a6": (True, .5, "distance", "swiglu"),
    "a7": (False, .5, "displacement", "gelu"),
    "a9": (False, 1., "none", "gelu"),
}
TETRAHEDRAL_SCALES = ((2, 3), (2, 4), (3, 4), (2, 4))
BATCH, ACCUMULATION = 8, 2


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference(path):
    path = path.resolve()
    cfg = OmegaConf.load(path / "resolved_config.yaml")
    manifest = json.loads((path / "dataset_split_manifest.json").read_text())
    if (len(manifest["train_ids"]) != 800 or len(manifest["validation_ids"]) != 180
            or cfg.data.get("periodic_endpoint_policy") != "periodic_quotient"
            or cfg.model.get("use_absolute_coordinate_embedding", True)
            or cfg.model.sparse_attention_backend != "torch_sparse_triton"
            or cfg.model.hidden_dim != 128 or cfg.model.num_heads != 4
            or cfg.model.num_layers != 10 or cfg.model.mlp_ratio != 4
            or cfg.model.condition_embed_dim != 128
            or tuple(cfg.model.get("attention_hop_schedule", (1, 2))) != (1, 2)
            or cfg.model.get("include_self_attention", False)
            or cfg.model.get("include_local_self_attention", False)
            or cfg.model.activation_checkpointing
            or int(cfg.seed) != 42
            or int(cfg.generative.batch_size) != BATCH
            or int(cfg.generative.gradient_accumulation_steps) != ACCUMULATION
            or float(cfg.task.time_embedding_scale) != 1000.
            or float(cfg.optimizer.lr) != 1e-4
            or float(cfg.optimizer.weight_decay) != 0.):
        raise ValueError("expected the frozen M49 periodic relative-only reference")
    scaler = _load_standardizers(path / "standardizers.pt")
    if tuple(scaler.train_sample_ids) != tuple(manifest["train_ids"]):
        raise ValueError("reference scaling does not match training membership")
    fingerprints = {name: digest(path / name) for name in (
        "resolved_config.yaml", "dataset_split_manifest.json", "standardizers.pt",
    )}
    return cfg, manifest, scaler, fingerprints


def model_config(cfg, arm):
    qk, rope, bias, ffn = ARMS[arm]
    model = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    model.qk_norm = qk
    model.rope_fraction = rope
    model.positional_wavelengths = list(WAVELENGTHS)
    model.relative_bias_mode = bias
    model.ffn_type = ffn
    if arm == "a7":
        model.rope_direction_scheme = "tetrahedral"
        model.rope_periodic_mode_scales = [list(row) for row in TETRAHEDRAL_SCALES]
    if arm == "a9":
        model.rope_direction_scheme = "mixed_a2_extended"
        model.rope_periodic_mode_scales = None
    return model


def runtime():
    value = collect_runtime_provenance()
    if (value["git"]["branch"] != "dinat-modernization"
            or value["git"]["dirty"] is not False or not value["git"]["sha"]):
        raise ValueError(f"use a clean dinat-modernization worktree; observed Git provenance: {value['git']!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA qualification required")
    return value


def benchmark(args):
    if args.arm == "a9":
        enable_strict_fp32()
    source, manifest, scaler, fingerprints = reference(args.reference_run)
    provenance = runtime()
    total = torch.cuda.get_device_properties("cuda").total_memory / 1024**3
    model = model_config(source, args.arm)
    report = dict(
        protocol="dinat_modern_m49_periodic_memory_v1",
        status="running", arm=args.arm, provenance=provenance,
        reference_run=str(args.reference_run.resolve()),
        reference_sha256=fingerprints,
        model=OmegaConf.to_container(model, resolve=True),
        wavelength_source=("unit-box tetrahedral mode scales, matched to "
                           "periodic_mesh_scales_526456.json"
                           if args.arm == "a7" else
                           "A2 eight-pair bank plus distinct mixed modes from the same wavelengths"
                           if args.arm == "a9" else "periodic_mesh_scales_526456.json"),
        effective_batch=BATCH*ACCUMULATION, gpu_total_gib=total,
        memory_gate=dict(allocated_fraction=.85, reserved_fraction=.90),
        train_ids=manifest["train_ids"][:BATCH*ACCUMULATION],
        matmul_precision=torch.get_float32_matmul_precision(),
        allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        allow_tf32_cudnn=torch.backends.cudnn.allow_tf32,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    write(args.output, report)
    try:
        dataset = instantiate(source.data)
        if tuple(dataset.sample_ids) != tuple(manifest["sample_ids"]):
            raise ValueError("dataset inventory differs from the frozen reference")
        lookup = {sid: index for index, sid in enumerate(dataset.sample_ids)}
        samples = [dataset[lookup[sid]] for sid in report["train_ids"]]
        task = instantiate(source.task)
        collator = GraphTaskCollator(task, dataset.field_catalog, source.geometry)
        first = collator(samples[:1])
        edges = {"local": first.edge_index.shape[1], **{
            k: v.shape[1] for k, v in first.attention_edge_indices.items()
        }}
        if first.inputs.shape != (32768, 5) or edges != {
            "local": 196608, "dilated": 589824,
        }:
            raise ValueError("unexpected periodic training geometry")
        report.update(nodes_per_graph=32768, edges_per_graph=edges)
        del first
        row = trial(
            batch_size=BATCH, checkpointing=False, samples=samples,
            collator=collator, task=task, standardizers=scaler, source=source,
            model_cfg=model, device=torch.device("cuda"), adapter=_task_adapter(task),
        )
        report["trial"] = row
        if args.arm == "a9":
            report["fp32_math_policy"] = require_strict_fp32()
        report["status"] = "ok" if choose_trial([row], total) is not None else "unsafe"
        write(args.output, report)
        print(f"Report={args.output} status={report['status']}", flush=True)
    except Exception as exc:
        report.update(status="failed", error=repr(exc))
        write(args.output, report)
        raise
    if report["status"] != "ok":
        raise RuntimeError("fixed M49 microbatch not qualified; review report")


def train(args):
    resume = getattr(args, "resume", False)
    if args.arm == "a9":
        enable_strict_fp32()
    elif resume:
        raise ValueError("this staged continuation is restricted to A9")
    source, _, _, fingerprints = reference(args.reference_run)
    provenance = runtime()
    model = model_config(source, args.arm)
    report = json.loads(args.qualification_report.read_text())
    total = torch.cuda.get_device_properties("cuda").total_memory / 1024**3
    if (report.get("protocol") != "dinat_modern_m49_periodic_memory_v1"
            or report.get("status") != "ok" or report.get("arm") != args.arm
            or report.get("reference_run") != str(args.reference_run.resolve())
            or report.get("reference_sha256") != fingerprints
            or report.get("model") != OmegaConf.to_container(model, resolve=True)
            or report.get("provenance") != provenance
            or abs(report["gpu_total_gib"] - total) > 1e-6
            or report["trial"]["microbatch"] != BATCH
            or report["trial"]["accumulation"] != ACCUMULATION
            or report["trial"]["activation_checkpointing"]
            or choose_trial([report["trial"]], total) is None):
        raise ValueError("missing or incompatible current-revision full-size qualification")
    if args.arm == "a9" and (
            report.get("fp32_math_policy") != STRICT_FP32
            or any(report.get(k) != v for k, v in STRICT_FP32.items())):
        raise ValueError("A9 requires the TF32-disabled memory qualification")
    source.model = model
    source.run_name = f"dinat_modern_{args.arm}_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
    source.generative.output_root = str(args.output_root.resolve())
    source.generative.max_epochs = args.epochs
    source.generative.resume = resume
    if args.arm == "a9":
        source.generative.strict_fp32 = True
    source.generative.strict_resume = True
    source.generative.checkpoint_every = 25
    source.generative.evaluate_test = False
    # Freeze actual reference membership and train-only normalization, not
    # a new fit or an independently reconstructed list of override arguments.
    source.generative.split_manifest_file = str(
        args.reference_run.resolve() / "dataset_split_manifest.json")
    source.generative.frozen_standardizers_file = str(
        args.reference_run.resolve() / "standardizers.pt")
    source.generative.frozen_standardizers_sha256 = fingerprints["standardizers.pt"]
    if resume:
        run = args.output_root.resolve() / source.run_name
        checkpoint = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
        completed = int(checkpoint["epoch"]) + 1
        if (checkpoint.get("fp32_math_policy") != STRICT_FP32
                or checkpoint["runtime_provenance"] != provenance
                or not 0 < completed < args.epochs
                or len(checkpoint["history"]) != completed
                or checkpoint["global_step"] != completed * 50):
            raise ValueError("A9 continuation requires a matching strict-FP32 epoch checkpoint")
        del checkpoint
    run_generative_training(source)
    if args.arm == "a9":
        require_strict_fp32()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("benchmark", "train"):
        p = sub.add_parser(command)
        p.add_argument("--arm", choices=tuple(ARMS), required=True)
        p.add_argument("--reference-run", type=Path, required=True)
        if command == "benchmark":
            p.add_argument("--output", type=Path, required=True)
        else:
            p.add_argument("--qualification-report", type=Path, required=True)
            p.add_argument("--output-root", type=Path, required=True)
            p.add_argument("--epochs", type=int, default=25)
            p.add_argument("--resume", action="store_true", help="Continue the same qualified A9 run")
    args = parser.parse_args()
    if args.command == "benchmark":
        benchmark(args)
    else:
        if not 1 <= args.epochs <= 1000 or args.epochs % 25:
            parser.error("epochs must be a positive multiple of 25, up to 1000")
        train(args)


if __name__ == "__main__":
    main()
