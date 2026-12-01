"""M50-V: signed covariance-rate errors on prescribed training/validation paths.

Read frozen M49 checkpoints and scalers. No optimization, ODE generation,
test fields, endpoint reconstruction or modification of old reports.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from graph_attention.evaluation.spectra_3d import infer_cartesian_grid_3d
from graph_attention.tasks import FlowMatchingTask
from graph_attention.tasks.m51_flow_matching import MeanFluctuationFlowMatchingTask, TrigonometricFlowMatchingTask
from graph_attention.tasks.flow_matching import _deterministic_sampling_source, _model_velocity
from graph_attention.training.data_pipeline import (
    GraphTaskCollator, dataset_sample_ids, make_loader, task_batch_to_device,
)
from graph_attention.training.model_factory import instantiate_controlled_model
from graph_attention.utils.provenance import collect_runtime_provenance
from scripts.audit_m49_global_integrals import check_split, sha256
from scripts.evaluate_m49_generation import validate_checkpoint, write
from scripts.generate_generative import _load_standardizers, _validate_generative_standardizers
from scripts.m49_one_point_pdfs import CHANNELS
from scripts.m50_covariance_trajectory import (
    STEPS, OBSERVE, BANDS, spectral_layout, transform, bilinear, observed, aggregate,
)
from scripts.m50_population_audit import canonical_indices


def paired_diagnostics(state, predicted, target, layout):
    """Same-state signed rate error; residual power is not a marginal error."""
    q, learned = observed(state, predicted, layout)
    _, exact_pair = observed(state, target, layout)
    delta = {key: learned[key] - exact_pair[key] for key in learned}
    error = tuple(a-b for a,b in zip(predicted, target, strict=True))
    power = bilinear(error, error, layout)
    # Parseval includes the zero mode. Equal weight across standardized channels.
    mse = (power["within_snapshot_variance"] + power["zero_mode_second_moment"]).mean(axis=1)
    return (q, learned), (q, exact_pair), (q, delta), power, mse


def reduce_records(records):
    result = {
        label: aggregate([r[i] for r in records])
        for i, label in enumerate(("predicted", "paired_target", "signed_error"))
    }
    residual = {}
    for key in records[0][3]:
        x = np.concatenate([r[3][key] for r in records])
        residual[key] = dict(mean=x.mean(axis=0).tolist(), std=x.std(axis=0).tolist())
    mse = np.concatenate([r[4] for r in records])
    result["velocity_residual_power"] = residual
    result["velocity_mse_unique_standardized"] = dict(mean=float(mse.mean()),
                                                        std=float(mse.std()))
    # Preserve chronological per-realization paired errors for block inference;
    # nodewise regression errors include irreducible conditional target noise.
    result["per_sample_signed_rate_error"] = {
        key: np.concatenate([r[2][1][key] for r in records]).tolist()
        for key in records[0][2][1]
    }
    result["per_sample_velocity_mse"] = mse.tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=5678)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--split", choices=("both", "train", "validation"), default="both")
    args = parser.parse_args()
    if not 1 <= args.epoch <= 1000 or args.seed < 0 or args.batch_size < 1:
        parser.error("invalid epoch, seed or batch size")
    run, out = args.run_dir.resolve(), args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    repo = Path(__file__).resolve().parents[1]
    source = OmegaConf.load(run/"resolved_config.yaml")
    manifest = json.loads((run/"dataset_split_manifest.json").read_text())
    split = json.loads((repo/"configs/splits/m49_hit_les_forced_blocked50.json").read_text())
    check_split(manifest, split)
    if manifest.get("excluded_ids") != split.get("excluded_ids"):
        # The frozen training manifest may order excluded IDs by inventory.
        if set(manifest.get("excluded_ids", [])) != set(split.get("excluded_ids", [])):
            raise ValueError("excluded split membership differs")
    checkpoint_path = run/f"epoch_{args.epoch:04d}.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_class, policy = validate_checkpoint(checkpoint, source, args.epoch)
    task = instantiate(source.task)
    variant = type(task) in (MeanFluctuationFlowMatchingTask,TrigonometricFlowMatchingTask)
    if (type(task) is not FlowMatchingTask and not variant) or not task.physical_nondimensionalization:
        raise ValueError("expected qualified physically nondimensionalized M49/M51 task")
    dataset = instantiate(source.data)
    lookup = {sid:i for i,sid in enumerate(dataset_sample_ids(dataset))}
    standardizers = _load_standardizers(run/"standardizers.pt")
    _validate_generative_standardizers(standardizers)
    if tuple(standardizers.train_sample_ids) != tuple(manifest["train_ids"]):
        raise ValueError("training scaler membership mismatch")
    channels = tuple(standardizers.inputs.channel_names)
    scales = standardizers.inputs.scale.detach().cpu().double().numpy().reshape(-1)
    if (tuple(c.split(".")[0] for c in channels) != CHANNELS or scales.shape != (5,)
            or np.any(scales <= 0) or not np.isfinite(scales).all()
            or not standardizers.physical_nondimensionalization):
        raise ValueError("invalid frozen conservative scales")
    first = dataset[lookup[manifest["train_ids"][0]]]
    grid = infer_cartesian_grid_3d(first.mesh.coords.cpu().numpy(),
                                  periodic_endpoint_mode="drop_max" if policy == "keep" else "none")
    n = first.mesh.num_nodes
    expected = 33**3 if policy == "keep" else 32**3
    if n != expected or grid.shape != (32,32,32) or int(np.prod(grid.source_shape)) != n:
        raise ValueError("unexpected frozen mesh")
    order = canonical_indices(grid)
    layout = spectral_layout(grid.shape, grid.spacing)
    collator = GraphTaskCollator(task, dataset.field_catalog, source.geometry)
    probe_host = collator([first])
    coords = probe_host.coords.clone()
    probe = task.make_model_probe(task.make_validation_problem(standardizers.transform(probe_host)))
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for M49 prescribed-path audit")
    model, _ = instantiate_controlled_model(source.model, probe, seed=int(source.seed))
    model = model.to(device=device, dtype=torch.float32)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    checkpoint_git = checkpoint.get("runtime_provenance", {}).get("git")
    del checkpoint, probe, probe_host, first
    model.eval()
    standardizers = standardizers.to(device=device, dtype=torch.float32)
    order_device = torch.as_tensor(order, dtype=torch.long, device=device)
    labels = ("train", "validation") if args.split == "both" else (args.split,)
    reports = {}
    with torch.inference_mode():
        for label in labels:
            ids = tuple(manifest[f"{label}_ids"])
            loader = make_loader(dataset, [lookup[sid] for sid in ids],
                                 batch_size=args.batch_size, num_workers=4,
                                 collator=collator, shuffle=False, seed=int(source.seed))
            records = {step: [] for step in OBSERVE}
            seen = []
            for host in loader:
                batch_ids = tuple(host.source.sample_ids)
                b = len(batch_ids)
                if (tuple((host.ptr[1:] - host.ptr[:-1]).tolist()) != (n,)*b
                        or not torch.equal(host.coords.reshape(b,n,-1), coords.unsqueeze(0).expand(b,-1,-1))):
                    raise ValueError("native mesh/node order changed")
                batch = standardizers.transform(task_batch_to_device(host, device=device, dtype=torch.float32))
                if batch.input_channels != channels:
                    raise ValueError("unexpected ordered channels")
                # Draw independently of targets. Same native source at each time
                # and checkpoint within a topology; topology comparisons unpaired.
                keys = tuple(f"m50_prescribed/{sid}" for sid in batch_ids)
                x0 = _deterministic_sampling_source(batch, args.seed, keys)
                x1 = batch.inputs
                target_v = x1 - x0
                def unique(x):
                    return x.reshape(b,n,5).index_select(1,order_device).reshape(b,*grid.shape,5).cpu().numpy()
                target = transform(unique(target_v), layout, scales) if not variant else None
                for step in OBSERVE:
                    t = step/STEPS
                    times = torch.full((b,), t, dtype=x0.dtype, device=device)
                    if variant:
                        # The observed mean is a supervised diagnostic condition,
                        # never used for validation population generation.
                        from scripts.train_generative import _forward_model
                        problem = task.prescribed_problem(batch,times,x0)
                        xt = problem.inputs
                        velocity = task.effective_velocity(_forward_model(model,problem),problem)
                        target = transform(unique(problem.targets),layout,scales)
                    else:
                        xt = (1-t)*x0 + t*x1
                        velocity = _model_velocity(model,batch,xt,times,
                                                   time_embedding_scale=task.time_embedding_scale)
                    state = transform(unique(xt), layout, scales)
                    pred = transform(unique(velocity), layout, scales)
                    records[step].append(paired_diagnostics(state, pred, target, layout))
                seen.extend(batch_ids)
                if len(seen) % (args.batch_size*10) == 0 or len(seen) == len(ids):
                    print(f"{label} {len(seen)}/{len(ids)}", flush=True)
            if tuple(seen) != ids:
                raise ValueError("prescribed audit did not cover frozen split in order")
            reports[label] = dict(sample_ids=ids, count=len(ids),
                                  times={str(step/STEPS): reduce_records(records[step])
                                         for step in OBSERVE})
    out.parent.mkdir(parents=True, exist_ok=True)
    write(out, dict(
        protocol="m50_prescribed_velocity_v1", run=run.name, epoch=args.epoch,
        model_class=model_class, endpoint_policy=policy, native_nodes=n,
        checkpoint_sha256=sha256(checkpoint_path), checkpoint_git=checkpoint_git,
        scaler_sha256=sha256(run/"standardizers.pt"),
        manifest_sha256=sha256(run/"dataset_split_manifest.json"),
        config_sha256=sha256(run/"resolved_config.yaml"),
        provenance=collect_runtime_provenance(repo), seed=args.seed, batch_size=args.batch_size,
        observation_steps=list(OBSERVE), time_denominator=STEPS, grid_shape=grid.shape,
        bands=BANDS, channel_names=channels, training_scales=scales.tolist(),
        momentum_components=("total","solenoidal","dilatational"),
        state_space="standardized conservative fields",
        momentum_space="nondimensional momentum fluctuations, not physical velocity TKE",
        momentum_nyquist_convention="exclude all even-grid Nyquist planes; report excluded power",
        path=task.training_summary_metadata()["path"],
        task_summary=task.training_summary_metadata(),
        mean_conditioning_note=("observed target global means are permitted only on prescribed diagnostic path"
                               if type(task) is MeanFluctuationFlowMatchingTask else None),
        comparison="predicted and pair-target rates on same prescribed states; signed population errors",
        interpretation="velocity MSE contains irreducible pair-target noise; no ODE integration or test fields",
        populations=reports,
    ))
    print(f"COMPLETE {out}", flush=True)


if __name__ == "__main__":
    main()
