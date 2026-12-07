"""Evaluate a single M47.10 arm/case at an immutable milestone on frozen validation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from graph_attention.evaluation.spectra_3d import infer_cartesian_grid_3d
from graph_attention.tasks import FlowMatchingTask
from graph_attention.training.data_pipeline import GraphTaskCollator, task_batch_to_device
from graph_attention.training.model_factory import instantiate_controlled_model
from scripts.m47_10_contract import contract
from scripts.m47_10_metrics import canonical_field, paired_source, diagnose, aggregate, pdf_comparison
from scripts.m47_reference_conditioning import CONDITION_NAMES
from scripts.train_m43_b_multires import FIELDS, atomic_json, file_sha256, revision

PROTOCOL = "m47_10_matched_validation_v1"
SEED = 20261116
CASES = ("Re54/Ma0.2", "Re54/Ma0.05", "Re54/Ma0.3", "Re94/Ma0.05", "Re94/Ma0.2", "Re94/Ma0.3")


def scaler_digest(scalers):
    h = hashlib.sha256()
    for scaler in (scalers.inputs, scalers.targets):
        h.update(json.dumps(list(scaler.channel_names)).encode())
        for t in (scaler.mean, scaler.scale):
            a = t.detach().cpu().contiguous().numpy()
            h.update(str(a.dtype).encode())
            h.update(a.tobytes())
    return h.hexdigest()


@torch.no_grad()
def run(args):
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    status = {"status": "incomplete", "protocol": PROTOCOL, "arm": args.arm,
              "case": args.case, "epoch": args.epoch, "revision": revision()}
    atomic_json(out/"status.json", status)
    stage = "contract"
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("evaluation requires CUDA")
        device = torch.device("cuda:0")
        origin, dataset, split, recipe, scalers = contract(args, variant=args.arm)
        source = dataset.source
        partition_dir = getattr(args, "partition_dir", None)
        partition_signature = None
        checkpoint = args.train_dir/f"epoch_{args.epoch:04d}.pt"
        checkpoint_signature = origin["sha256"]
        if partition_dir is not None:
            if args.arm != "a3":
                raise ValueError("M47.12 partition evaluation requires A3 topology")
            from graph_attention.training.m47_10_resume import verified_content
            partition_signature = json.loads((partition_dir/"partition_manifest.json").read_text())
            manifest = verified_content(partition_signature)
            protocol = manifest.get("protocol")
            if protocol == "m47_12_partition_scratch_v2":
                valid = (manifest["reference_signature_sha256"] == origin["sha256"]
                         and manifest["start_epoch"] == 0 and manifest["target_epoch"] == 100
                         and manifest["core"] == 64 and manifest["halo"] == 15
                         and args.epoch in (50, 100, 150, 200, 250, 300))
                # Historical E50/E100 references are immutable. Later
                # stages retain that same P1 signature and compare RNG
                # to the matching full-mesh milestone once it exists.
                for anchor_epoch in ((50,) if args.epoch == 50 else (50, 100)):
                    anchor_path = args.train_dir/f"epoch_{anchor_epoch:04d}.pt"
                    alignment = json.loads((partition_dir/f"rng_alignment_{anchor_epoch:04d}.json").read_text())
                    reference = manifest["reference_checkpoints"][str(anchor_epoch)]
                    valid = (valid and reference["checkpoint_sha256"] == file_sha256(anchor_path)
                             and alignment["matched"] is True
                             and alignment["expected_full_mesh"] == alignment["actual_partition"]
                             == reference["training_rng_sha256"])
                if args.epoch > 100:
                    audit = json.loads((partition_dir/f"continuation_{args.epoch:04d}.json").read_text())
                    valid = (valid and audit["original_manifest_preserved"] is True
                             and audit["partition_signature_sha256"] == partition_signature["sha256"]
                             and audit["target_epoch"] == args.epoch and audit["activation_checkpointing"] is True)
                    control = torch.load(args.train_dir/f"epoch_{args.epoch:04d}.pt",
                                         map_location="cpu", weights_only=True)
                    valid = (valid and control["signature_sha256"] == origin["sha256"]
                             and int(control["epoch"])+1 == args.epoch
                             and len(control["history"]) == args.epoch)
                    expected_rng = hashlib.sha256(control["training_generator_state"].detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                    del control
                else:
                    expected_rng = manifest["reference_checkpoints"][str(args.epoch)]["training_rng_sha256"]
            elif protocol == "m47_12_partition_v1":
                valid = (manifest["parent_signature_sha256"] == origin["sha256"]
                         and manifest["parent_checkpoint_sha256"] == file_sha256(args.train_dir/"epoch_0100.pt")
                         and 100 < args.epoch <= manifest["target_epoch"])
            else:
                valid = False
            if (not valid or manifest["standardizers_sha256"] != file_sha256(args.train_dir/"standardizers.pt")):
                raise RuntimeError("partition checkpoint reference/scaler/RNG contract mismatch")
            checkpoint = partition_dir/f"epoch_{args.epoch:04d}.pt"
            checkpoint_signature = partition_signature["sha256"]
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (saved["signature_sha256"] != checkpoint_signature
                or int(saved["epoch"]) != args.epoch-1 or len(saved["history"]) != args.epoch):
            raise RuntimeError("checkpoint does not match immutable requested milestone")
        if partition_signature is not None and partition_signature["content"]["protocol"]=="m47_12_partition_scratch_v2":
            rng_digest=hashlib.sha256(saved["training_generator_state"].detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            if (rng_digest!=expected_rng
                    or saved.get("initialization")!=manifest["initialization"]):
                raise RuntimeError("partition checkpoint RNG or initialization metadata mismatch")
        ids = [sid for sid in split.validation_ids if dataset.case_by_sample_id[sid] == args.case]
        if len(ids) != 5:
            raise RuntimeError("require the original five validation snapshots")
        index = {sid: i for i, sid in enumerate(dataset.sample_ids)}
        task = FlowMatchingTask(state_fields=FIELDS, conditioning_parameters=CONDITION_NAMES["mach_re"],
                                physical_nondimensionalization=True, validation_seed=1234,
                                time_embedding_scale=1000.0)
        collator = GraphTaskCollator(task, dataset.field_catalog,
                                    {"attention_edge_indices": {"dilated": "exact_two_hop"}})
        stage = "validation_references"
        uref = float(dataset.case_definitions[args.case].reference_scales["U_ref"].value)
        anchor_raw = source[index[ids[0]]]
        common_grid = infer_cartesian_grid_3d(anchor_raw.mesh.coords.numpy(), periodic_endpoint_mode="drop_max")
        probe = getattr(args, "ensemble_probe", None)
        extra_ids = []
        if probe is not None:
            if args.arm != "a3":
                raise ValueError("M47.13 requires unique periodic A3 geometry")
            probe.setup(common_grid, dataset.case_definitions[args.case])
            extra_ids = probe.training_ids(dataset, split, args.case)
        reference_rows, reference_pdfs = [], []
        for sid in ids + extra_ids:
            raw = source[index[sid]]
            if raw.mesh is not anchor_raw.mesh:
                if not torch.equal(raw.mesh.coords, anchor_raw.mesh.coords):
                    raise RuntimeError("validation mesh coordinates changed within case")
            host = task.pack_and_prepare([raw], source.field_catalog)
            if tuple(c.split(".")[0] for c in host.input_channels) != FIELDS:
                raise RuntimeError("conservative field order mismatch")
            q = canonical_field(host.inputs.detach().cpu().numpy(), common_grid)
            row, pdf = diagnose(q, common_grid, common_grid, uref=uref, key="DNS/"+sid)
            if not row["velocity_diagnostics_available"] or row["unique_admissibility"]["density_or_internal_energy_invalid_fraction"] != 0:
                raise RuntimeError("inadmissible validation DNS reference")
            if sid in ids:
                reference_rows.append(row)
                reference_pdfs.append(pdf)
            if probe is not None:
                probe.reference("validation" if sid in ids else "training_thinned",
                                sid, q, common_grid, row, pdf)
            del q, host, raw
        stage = "model_and_mesh"
        anchor = dataset[index[ids[0]]]
        mode = "drop_max" if args.arm == "a1" else "none"
        grid = infer_cartesian_grid_3d(anchor.mesh.coords.numpy(), periodic_endpoint_mode=mode)
        if grid.shape != common_grid.shape or not np.allclose(grid.spacing, common_grid.spacing, rtol=1e-5, atol=1e-12):
            raise RuntimeError("model grid and common DNS grid differ")
        actual_coords = canonical_field(anchor.mesh.coords.numpy(), grid)
        raw_coords = canonical_field(anchor_raw.mesh.coords.numpy(), common_grid)
        core = actual_coords[:-1, :-1, :-1] if mode == "drop_max" else actual_coords
        if not np.array_equal(core, raw_coords[:-1, :-1, :-1]):
            raise RuntimeError("model unique nodes do not match physical reference coordinates")
        del actual_coords, raw_coords, core, anchor_raw
        host = collator([anchor])
        model, _ = instantiate_controlled_model(recipe, task.make_validation_problem(scalers.transform(host)), seed=42)
        model.load_state_dict(saved["model_state_dict"], strict=True)
        model = model.to(device=device, dtype=torch.float32).eval()
        metadata = {**status, "training_revision": origin["content"]["revision"],
                    "training_signature_sha256": origin["sha256"],
                    "evaluated_checkpoint_signature_sha256": checkpoint_signature,
                    "training_support": "partitioned" if partition_signature is not None else "full_mesh",
                    "partition_protocol": partition_signature["content"]["protocol"] if partition_signature is not None else None,
                    "checkpoint_execution_revision": saved.get("m47_10_execution_revision", origin["content"]["revision"]),
                    "checkpoint_sha256": file_sha256(checkpoint),
                    "checkpoint": str(checkpoint),
                    "training_validation_mse": saved["history"][-1]["validation"]["mean"],
                    "standardizers_values_sha256": scaler_digest(scalers),
                    "reference_sample_ids": ids, "seed": SEED, "steps": args.steps,
                    "sampling_protocol": "canonical Cartesian iid Gaussian core; independent A1 extra nodes; Heun",
                    "source_shape": list(grid.source_shape), "unique_shape": list(grid.shape),
                    "spacing_m": list(common_grid.spacing), "U_ref_m_per_s": uref,
                    "sample_count": args.samples, "numpy_version": np.__version__,
                    "torch_version": str(torch.__version__), "gpu": torch.cuda.get_device_name(device),
                    "reference_hashes": origin["content"]["m47_physical_conditions"]["reference_hashes"],
                    "qualified_manifest_sha256": origin["content"]["m47_physical_conditions"]["qualified_manifest_sha256"]}
        del saved
        scalers = scalers.to(device=device, dtype=torch.float32)
        prepared = scalers.transform(task_batch_to_device(host, device=device, dtype=torch.float32))
        if tuple(prepared.conditioning_names) != tuple(CONDITION_NAMES["mach_re"]):
            raise RuntimeError("unexpected physical conditioning")
        del host, anchor
        if probe is not None:
            probe.bind(grid, scalers, prepared, task, model, out)
        generated_rows, generated_pdfs = [], []
        started = time.perf_counter()
        stage = "generation"
        if args.store_fields:
            (out/"fields").mkdir()
        for j in range(args.samples):
            key = f"M47.10/{args.case}/replicate_{j:04d}"
            x0, digest = paired_source(grid, seed=SEED, key=key)
            initial = torch.from_numpy(x0).to(device=device)
            del x0
            try:
                kwargs = dict(steps=args.steps, method="flow_ode", solver="heun",
                    sampling_seed=SEED, sampling_keys=(key,), initial_source=initial,
                    final_denoise=False, sampling_eps=0.0)
                result = (task.sample_standardized(model, prepared, **kwargs)
                          if probe is None else probe.sample(key, **kwargs))
            except ValueError as exc:
                if str(exc) != "flow-matching sampler produced NaN or Inf values":
                    raise
                # Preserve a failed draw without replacing it by a successful draw.
                row = {"key": key, "source_core_sha256": digest, "sampling_failed": str(exc),
                       "spectral": None, "tke_m2_s2": None, "interior_divcurl": None,
                       "face_jumps_velocity": None, "face_jumps_conservative": None,
                       "unique_admissibility": {"density_or_internal_energy_invalid_fraction": None},
                       "stored_admissibility": {"density_or_internal_energy_invalid_fraction": None},
                       "velocity_diagnostics_available": False}
                pdf = {}
            else:
                q = scalers.inputs.inverse(result, prepared.input_channels).detach().cpu().numpy()
                full = canonical_field(q, grid)
                if args.store_fields:
                    np.save(out/"fields"/f"replicate_{j:04d}.npy", full, allow_pickle=False)
                row, pdf = diagnose(full, grid, common_grid, uref=uref, key=key)
                row["source_core_sha256"] = digest
                if probe is not None:
                    probe.endpoint(key, full, grid, row, pdf)
                del q, full, result
            del initial
            if probe is not None and row.get("sampling_failed"):
                probe.failed(key, row)
            generated_rows.append(row)
            generated_pdfs.append(pdf)
            atomic_json(out/f"replicate_{j:04d}.json", row)
            print(f"[M47.10] {args.arm} {args.case} epoch={args.epoch} replicate={j+1}/{args.samples} "
                  f"velocity_valid={row['velocity_diagnostics_available']}", flush=True)
        result = {**metadata, "status": "complete",
                  "reference": aggregate(reference_rows), "generated": aggregate(generated_rows),
                  "reference_per_snapshot": reference_rows, "generated_per_snapshot": generated_rows,
                  "pdf": pdf_comparison(reference_pdfs, generated_pdfs),
                  "generation_wall_seconds": time.perf_counter()-started,
                  "fields_saved": args.store_fields,
                  "field_convention": "canonical Cartesian [Nx,Ny,Nz,5], convectively nondimensional conservative state; A1 includes stored duplicates",
                  "limitations": ["Validation only, four independent draws by default; no held-out regime claim.",
                                  "Velocity metrics require finite positive unique-grid density; invalid internal energy is separately reported.",
                                  "Spectra use raw periodic FFT within minimum Nyquist sphere; no projection or periodification.",
                                  "PDFs use deterministic 8192-node subsamples per realization, fixed DNS-standardized bins and tail counts."]}
        if probe is not None:
            probe.finish(result, reference_pdfs)
        atomic_json(out/"result.json", result)
        atomic_json(out/"status.json", {**status, "status": "complete"})
    except Exception as exc:
        atomic_json(out/"status.json", {**status, "status": "failed", "stage": stage,
                                      "error": repr(exc), "traceback": traceback.format_exc()})
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("a1", "a2", "a3"), required=True)
    p.add_argument("--case", choices=CASES, required=True)
    p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--partition-dir", type=Path, help="Explicit M47.12 partition run with its own signed manifest")
    p.add_argument("--train-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--archive-root", type=Path, default=Path("/archivenfs/phlusim/HIT_DNS_COMP"))
    p.add_argument("--reference-dir", type=Path, default=Path("/scratch/coop/theret/GraphAttention_runs/m47_physical_conditions/case_references"))
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--store-fields", action="store_true")
    args = p.parse_args()
    if args.epoch < 1 or args.samples < 1 or args.steps < 1:
        p.error("positive sample and step counts required")
    run(args)


if __name__ == "__main__":
    main()
