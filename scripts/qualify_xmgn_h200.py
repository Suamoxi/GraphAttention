"""Qualify the real H200 one-epoch checkpoint and full-size inference workload.

The pilot is epoch 1 of the actual campaign, not an independent training run.
No checkpoint, scaler, dataset or model weights are modified here.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from graph_attention.training.data_pipeline import (
    GraphTaskCollator, dataset_sample_ids, task_batch_to_device,
)
from graph_attention.training.model_factory import instantiate_controlled_model
from graph_attention.utils.provenance import collect_runtime_provenance
from scripts.generative_checkpoint_io import _load_standardizers, _validate_generative_standardizers

PARAMETERS = 3_006_605
MAX_EPOCH_SECONDS = 360.0  # 100 epochs <= 10 h, leaving 2 h for overhead.
MAX_GPU_FRACTION = 0.85


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=("mgn", "xmgn"), required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    output = run / "h200_qualification.json"
    if output.exists():
        raise FileExistsError(output)
    report = {
        "status": "started",
        "variant": args.variant,
        "run": str(run),
        "provenance": collect_runtime_provenance(),
        "max_epoch_seconds": MAX_EPOCH_SECONDS,
        "max_gpu_fraction": MAX_GPU_FRACTION,
        "inference_batch_size": 8,
        "inference_steps": 2,
    }
    try:
        cfg = OmegaConf.load(run / "resolved_config.yaml")
        summary = json.loads((run / "summary.json").read_text())
        manifest = json.loads((run / "dataset_split_manifest.json").read_text())
        with (run / "history.csv").open(newline="") as stream:
            history = list(csv.DictReader(stream))
        require(len(history) == 1 and int(history[0]["epoch"]) == 0,
                "Qualification requires exactly one completed epoch")
        require(cfg.model.hidden_dim == 200 and cfg.model.num_layers == 10
                and cfg.model.activation_checkpointing
                and cfg.model.multiscale == (args.variant == "xmgn"),
                "Unexpected H200 model configuration")
        require(cfg.generative.batch_size == 1
                and cfg.generative.gradient_accumulation_steps == 16
                and cfg.generative.checkpoint_every == 25
                and cfg.data.periodic_endpoint_policy == "periodic_quotient"
                and cfg.seed == 42 and float(cfg.optimizer.lr) == 1e-4,
                "Unexpected training protocol")
        require(summary["model_parameters"] == PARAMETERS
                and summary["probe_nodes"] == 32768
                and summary["dtype"] == "float32"
                and summary["num_train_samples"] == 800
                and summary["num_validation_samples"] == 180,
                "Unexpected parameter count, mesh, precision or split")
        require(summary["runtime_provenance"]["git"] == report["provenance"]["git"]
                and manifest["runtime_provenance"]["git"] == report["provenance"]["git"]
                and bool(report["provenance"]["git"]["sha"])
                and report["provenance"]["git"]["dirty"] is False,
                "Pilot provenance differs from clean qualification checkout")
        epoch_seconds = float(history[0]["epoch_compute_seconds"])
        require(all(math.isfinite(float(history[0][key])) for key in
                    ("train_flow_velocity_mse", "validation_flow_velocity_mse")),
                "Pilot loss is nonfinite")
        total_gib = torch.cuda.get_device_properties(0).total_memory / 1024**3
        report.update(
            parameters=PARAMETERS,
            epoch_compute_seconds=epoch_seconds,
            estimated_100_epoch_hours=100 * epoch_seconds / 3600,
            train_peak_allocated_gib=summary["fit_peak_allocated_gib"],
            train_peak_reserved_gib=summary["fit_peak_reserved_gib"],
            gpu_total_gib=total_gib,
            pilot_history=history[0],
        )
        require(math.isfinite(epoch_seconds) and 0 < epoch_seconds <= MAX_EPOCH_SECONDS,
                "100-epoch allocation exceeds conservative timing budget")
        require(0 < summary["fit_peak_reserved_gib"] <= MAX_GPU_FRACTION * total_gib,
                "Insufficient training GPU memory headroom")

        dataset = instantiate(cfg.data)
        task = instantiate(cfg.task)
        scalers = _load_standardizers(run / "standardizers.pt")
        _validate_generative_standardizers(scalers)
        require(tuple(scalers.train_sample_ids) == tuple(manifest["train_ids"]),
                "Standardizers do not match frozen training split")
        lookup = {sid: i for i, sid in enumerate(dataset_sample_ids(dataset))}
        ids = manifest["validation_ids"][:8]
        collator = GraphTaskCollator(task, dataset.field_catalog, cfg.geometry)
        host = collator([dataset[lookup[sid]] for sid in ids])
        require(tuple(host.source.sample_ids) == tuple(ids)
                and host.num_graphs == 8 and host.inputs.shape == (8 * 32768, 5),
                "Inference preflight must use eight complete 32^3 validation graphs")
        probe = task.make_model_probe(task.make_validation_problem(scalers.transform(host)))
        model, _ = instantiate_controlled_model(cfg.model, probe, seed=int(cfg.seed))
        require(sum(p.numel() for p in model.parameters()) == PARAMETERS,
                "Unexpected instantiated parameter count")
        checkpoint = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
        require(checkpoint["epoch"] == 0 and checkpoint["global_step"] == 50,
                "Pilot checkpoint epoch/update mismatch")
        require(checkpoint["runtime_provenance"]["git"] == report["provenance"]["git"],
                "Checkpoint provenance mismatch")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        del checkpoint, probe
        device = torch.device("cuda")
        model = model.to(device=device, dtype=torch.float32).eval()
        batch = task_batch_to_device(host, device=device, dtype=torch.float32)
        scaled = scalers.to(device=device, dtype=torch.float32).transform(batch)
        edges = batch.attention_edge_indices["xmgn"] if args.variant == "xmgn" else batch.edge_index
        report["inference_directed_edges"] = int(edges.shape[1])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        with torch.inference_mode():
            result = task.sample_standardized(
                model, scaled, steps=2, solver="heun", sampling_seed=5678,
                sampling_keys=tuple(f"gen_{i:06d}" for i in range(8)),
            )
        torch.cuda.synchronize()
        report.update(
            inference_seconds=perf_counter() - start,
            inference_peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
            inference_peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
            inference_finite=bool(torch.isfinite(result).all()),
        )
        require(result.shape == scaled.inputs.shape and report["inference_finite"],
                "Inference produced nonfinite values or unexpected shape")
        require(report["inference_peak_reserved_gib"] <= MAX_GPU_FRACTION * total_gib,
                "Insufficient inference GPU memory headroom")
        report["status"] = "passed"
    except Exception as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(output)
        print(json.dumps(report, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
