"""M47.11 disposable A3 real-data optimizer-step runtime ablation."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import resource
import socket
import statistics
import time
import traceback

import torch
from omegaconf import OmegaConf

from graph_attention.data.m47_variants import M47VariantDataset
from graph_attention.data.multicase_split import balanced_case_interleave
from graph_attention.tasks import FlowMatchingTask
from graph_attention.training.data_pipeline import GraphTaskCollator, task_batch_to_device
from graph_attention.training.m47_10_resume import require_same_manifest, verified_content
from graph_attention.training.model_factory import instantiate_controlled_model
from scripts.m47_10_preflight import dataset_and_split, identity
from scripts.m47_reference_conditioning import CONDITION_NAMES
from scripts.train_generative import _load_standardizers, _validate_generative_standardizers
from scripts.train_m43_b_multires import (
    FIELDS, _forward, _indices_by_case, _manifest_signature, _references_signature,
    atomic_json, build_recipe, file_sha256, load_training_checkpoint, revision,
)

MODES = ("baseline", "device", "cached", "baseline_no_checkpoint", "cached_no_checkpoint", "baseline_repeat")
WARMUP = 1
MEASURED = 3
DETAIL = WARMUP + MEASURED
TOTAL = DETAIL + 1
GIB = 1024 ** 3


class DeviceGeometryCache:
    """Reuse only immutable single-graph geometry; never solution fields or IDs."""
    def __init__(self):
        self.entries = {}

    def move(self, host, mesh, case, device):
        if host.num_graphs != 1:
            raise ValueError("require one physical graph")
        key = (case, id(mesh))
        entry = self.entries.get(key)
        if entry is None:
            moved = task_batch_to_device(host, device=device, dtype=torch.float32)
            self.entries[key] = (mesh, moved.coords, moved.edge_index, moved.batch_index,
                                 moved.ptr, moved.node_weights, moved.attention_edge_indices)
            return moved, False
        previous, coords, edges, batch_index, ptr, weights, attention = entry
        if (previous is not mesh or coords.shape != host.coords.shape
                or edges.shape != host.edge_index.shape
                or set(attention) != set(host.attention_edge_indices)
                or any(attention[k].shape != host.attention_edge_indices[k].shape for k in attention)
                or (weights is None) != (host.node_weights is None)):
            raise RuntimeError("immutable mesh cache contract changed")
        source = replace(host.source, edge_index=edges, batch_index=batch_index,
                         ptr=ptr, node_weights=weights)
        return replace(host, source=source, coords=coords, attention_edge_indices=attention,
                       inputs=host.inputs.to(device=device, dtype=torch.float32),
                       targets=host.targets.to(device=device, dtype=torch.float32),
                       conditioning=host.conditioning.to(device=device, dtype=torch.float32)), True


class CSRBank:
    """Reuse the model's existing version-checked CSR cache separately per mesh."""
    def __init__(self):
        self.entries = {}

    def select(self, model, key):
        model._torch_sparse_topology_cache = self.entries.setdefault(key, {})


def csr_hits(model, problem):
    expected = {"local": problem.edge_index, "dilated": problem.attention_edge_indices["dilated"]}
    hits = 0
    for name, edges in expected.items():
        cached = model._torch_sparse_topology_cache.get(name)
        if (cached is not None and cached[0] is edges and cached[1] == edges._version
                and cached[2].num_nodes == problem.inputs.shape[0]):
            hits += 1
    return hits


def sync():
    torch.cuda.synchronize()


def memory(device):
    return {"allocated_gib": torch.cuda.memory_allocated(device)/GIB,
            "reserved_gib": torch.cuda.memory_reserved(device)/GIB,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device)/GIB,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device)/GIB,
            "host_max_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2)}


def audit_tensors(model):
    return {"gradients": {n: p.grad.detach().cpu().clone() for n, p in model.named_parameters()
                         if p.grad is not None},
            "parameters": {n: p.detach().cpu().clone() for n, p in model.named_parameters()}}


def contract(args):
    train = args.train_dir
    origin = json.loads((train/"run_signature.json").read_text())
    content = verified_content(origin)
    provenance = content["m47_physical_conditions"]
    campaign = provenance["m47_10_campaign"]
    if (content["mode"] != "train" or content["seed"] != 42
            or content["accumulation"] != 6 or content["temporal_embargo"] != 2
            or campaign["variant"] != "a3" or not campaign["periodic_wrap_graph"]
            or campaign["absolute_coordinate_embedding"]
            or campaign["gaussian_source"] != "iid_unit_gaussian_on_model_nodes"
            or provenance["condition_mode"] != "mach_re"):
        raise ValueError("require original M47.10 A3 scientific contract")
    args.qualified_manifest = train/"qualified_manifest.json"
    args.source_inventory = train/"full_source_inventory.json"
    args.selection_policy = train/"stationarity_policy.json"
    args.reference_audit = train/"physical_reference_audit.json"
    current = identity(args)
    for expected_name, actual_name in (
        ("qualified_manifest_sha256", "qualified_manifest_sha256"),
        ("source_inventory_sha256", "source_inventory_sha256"),
        ("stationarity_policy_sha256", "selection_policy_sha256"),
        ("m47_reference_audit_sha256", "reference_audit_sha256"),
    ):
        if provenance[expected_name] != current[actual_name]:
            raise RuntimeError("frozen input changed: " + expected_name)
    if {k.replace("/", "_"): v for k, v in provenance["reference_hashes"].items()} != current["case_reference_sha256"]:
        raise RuntimeError("physical reference hashes differ from training")
    data, split = dataset_and_split(args)
    candidate = _manifest_signature(data, split, _references_signature(data), mode="train",
                                    seed=42, embargo=2, accumulation=6, signature_extras=provenance)
    require_same_manifest(origin, candidate)
    recipe = build_recipe()
    recipe.use_absolute_coordinate_embedding = False
    recipe.sparse_attention_backend = "torch_sparse_triton"
    if OmegaConf.to_container(recipe, resolve=True) != campaign["effective_model_config"]:
        raise RuntimeError("current recipe differs from frozen checkpoint recipe")
    scalers = _load_standardizers(train/"standardizers.pt")
    _validate_generative_standardizers(scalers)
    if (tuple(scalers.train_sample_ids) != tuple(split.train_ids)
            or not scalers.physical_nondimensionalization or scalers.weighting != "sample_balanced"):
        raise RuntimeError("wrong frozen train-only standardizers")
    return origin, M47VariantDataset(data, variant="a3"), split, recipe, scalers


def worker(args):
    out = args.output_dir/args.mode
    out.mkdir(parents=True, exist_ok=False)
    report = {"status": "incomplete", "mode": args.mode, "revision": revision(),
              "host": socket.gethostname(), "checkpoint_epoch": args.epoch, "steps": [],
              "warmup_windows": WARMUP, "measured_windows": MEASURED,
              "detailed_window_index": DETAIL}
    def write():
        atomic_json(out/"report.json", report)
    write()
    stage = "contract"
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("M47.11 requires CUDA")
        device = torch.device("cuda:0")
        origin, dataset, split, recipe, scalers = contract(args)
        checkpoint = args.train_dir/f"epoch_{args.epoch:04d}.pt"
        report.update({
            "checkpoint": str(checkpoint), "checkpoint_sha256": file_sha256(checkpoint),
            "training_signature_sha256": origin["sha256"],
            "standardizers_sha256": file_sha256(args.train_dir/"standardizers.pt"),
            "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
            "gpu_total_gib": torch.cuda.get_device_properties(device).total_memory/GIB,
            "device_cache": args.mode in ("device", "cached", "cached_no_checkpoint"),
            "csr_cache": args.mode in ("cached", "cached_no_checkpoint"),
            "activation_checkpointing": not args.mode.endswith("no_checkpoint"),
        })
        task = FlowMatchingTask(state_fields=FIELDS, conditioning_parameters=CONDITION_NAMES["mach_re"],
                                physical_nondimensionalization=True, validation_seed=1234,
                                time_embedding_scale=1000.0)
        collator = GraphTaskCollator(task, dataset.field_catalog,
                                    {"attention_edge_indices": {"dilated": "exact_two_hop"}})
        order = balanced_case_interleave(_indices_by_case(split.train_ids, dataset),
                                         seed=42, epoch=args.epoch)[:6*TOTAL]
        if len(order) != 6*TOTAL:
            raise RuntimeError("not enough frozen training samples")
        report["sample_ids"] = [dataset.sample_ids[i] for i in order]
        stage = "model_and_checkpoint"
        recipe.activation_checkpointing = report["activation_checkpointing"]
        host = collator([dataset[order[0]]])
        probe = task.make_validation_problem(scalers.transform(host))
        model, _ = instantiate_controlled_model(recipe, probe, seed=42)
        del host, probe
        model = model.to(device=device, dtype=torch.float32)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
        rng = torch.Generator(device=device).manual_seed(1042)
        saved = load_training_checkpoint(checkpoint, signature_sha256=origin["sha256"],
                                         model=model, optimizer=optimizer, generator=rng)
        if int(saved["epoch"]) + 1 != args.epoch or len(saved["history"]) != args.epoch:
            raise RuntimeError("wrong checkpoint milestone")
        del saved
        if any(group["lr"] != 1e-4 or group["weight_decay"] != 0.0 for group in optimizer.param_groups):
            raise RuntimeError("unexpected optimizer checkpoint settings")
        scalers = scalers.to(device=device, dtype=torch.float32)
        geometry = DeviceGeometryCache() if report["device_cache"] else None
        csr_bank = CSRBank() if report["csr_cache"] else None
        torch.cuda.reset_peak_memory_stats(device)
        report["memory_before_windows"] = memory(device)
        stage = "optimizer_windows"
        write()
        for step in range(TOTAL):
            detailed = step == DETAIL
            samples = []
            sync()
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            for index in order[6*step:6*(step+1)]:
                sid = dataset.sample_ids[index]
                case = dataset.case_by_sample_id[sid]
                row = {"sample_id": sid, "case": case,
                       "stored_side": dataset.resolution_by_sample_id[sid]}
                prep_start = time.perf_counter()
                sample = dataset[index]
                mesh_key = (case, id(sample.mesh))
                row["read_and_variant_seconds"] = time.perf_counter()-prep_start
                begin = time.perf_counter()
                host = collator([sample])
                row["host_collation_seconds"] = time.perf_counter()-begin
                begin = time.perf_counter()
                if geometry is None:
                    device_batch = task_batch_to_device(host, device=device, dtype=torch.float32)
                    cache_hit = False
                else:
                    device_batch, cache_hit = geometry.move(host, sample.mesh, case, device)
                if detailed:
                    sync()
                    row["device_transfer_seconds"] = time.perf_counter()-begin
                begin = time.perf_counter()
                prepared = scalers.transform(device_batch)
                del host, device_batch, sample
                if detailed:
                    sync()
                    row["standardization_seconds"] = time.perf_counter()-begin
                begin = time.perf_counter()
                problem = task.make_training_problem(prepared, generator=rng)
                sync()
                if detailed:
                    row["flow_matching_problem_seconds"] = time.perf_counter()-begin
                if csr_bank is not None:
                    csr_bank.select(model, mesh_key)
                row["device_cache_hit"] = cache_hit
                row["csr_cache_hits"] = csr_hits(model, problem)
                row["prepare_seconds"] = time.perf_counter()-prep_start
                original_cache = model._cached_torch_sparse_topology
                if detailed:
                    row["csr_lookup_build_seconds_nested_in_forward"] = 0.0
                    def timed_csr(*a, **kw):
                        sync()
                        t = time.perf_counter()
                        result = original_cache(*a, **kw)
                        sync()
                        row["csr_lookup_build_seconds_nested_in_forward"] += time.perf_counter()-t
                        return result
                    model._cached_torch_sparse_topology = timed_csr
                begin = time.perf_counter()
                try:
                    aggregate = task.training_loss(_forward(model, problem), problem)
                    sync()
                finally:
                    if detailed:
                        model._cached_torch_sparse_topology = original_cache
                row["forward_and_loss_seconds"] = time.perf_counter()-begin
                if aggregate.sample_count != 1:
                    raise RuntimeError("require one physical sample per microbatch")
                begin = time.perf_counter()
                scalar = float(aggregate.mean.detach().cpu())
                if not 0 <= scalar < float("inf"):
                    raise FloatingPointError("nonfinite training loss")
                sync()
                row["loss_scalar_seconds"] = time.perf_counter()-begin
                begin = time.perf_counter()
                aggregate.loss_sum.backward()
                sync()
                row["backward_seconds"] = time.perf_counter()-begin
                row["loss"] = scalar
                samples.append(row)
                del aggregate, problem, prepared
            begin = time.perf_counter()
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(1.0/6)
            optimizer.step()
            sync()
            optimizer_seconds = time.perf_counter()-begin
            elapsed = time.perf_counter()-started
            report["steps"].append({
                "index": step, "phase": "cold" if step < WARMUP else ("detailed" if detailed else "measured"),
                "wall_seconds": elapsed, "optimizer_seconds": optimizer_seconds,
                "loss": sum(row["loss"] for row in samples)/6, "samples": samples,
                "unattributed_seconds": elapsed-optimizer_seconds-sum(
                    r["prepare_seconds"]+r["forward_and_loss_seconds"]+
                    r["loss_scalar_seconds"]+r["backward_seconds"] for r in samples),
                "memory": memory(device),
            })
            if step in (WARMUP, DETAIL-1):
                torch.save(audit_tensors(model), out/f"audit_step_{step}.pt")
            write()
            print(f"[M47.11] {args.mode} step={step} phase={report['steps'][-1]['phase']} "
                  f"wall={elapsed:.3f}s loss={report['steps'][-1]['loss']:.8e}", flush=True)
        measured = [s for s in report["steps"] if s["phase"] == "measured"]
        report["median_measured_step_seconds"] = statistics.median(s["wall_seconds"] for s in measured)
        report["physical_samples_per_second"] = 6/report["median_measured_step_seconds"]
        report["memory_final"] = memory(device)
        report["status"] = "complete"
        write()
    except Exception as exc:
        report.update({"status": "oom" if isinstance(exc, torch.cuda.OutOfMemoryError) else "failed",
                       "failed_stage": stage, "error": repr(exc), "traceback": traceback.format_exc()})
        write()
        raise


def compare_audit(reference, candidate):
    result = {}
    for kind, atol, rtol in (("gradients", 5e-4, 5e-3), ("parameters", 3e-6, 2e-4)):
        a, b = reference[kind], candidate[kind]
        if set(a) != set(b):
            raise ValueError("audit tensor names differ: "+kind)
        bad, count, largest, worst = 0, 0, 0.0, None
        for name in sorted(a):
            x, y = a[name], b[name]
            if x.shape != y.shape or x.dtype != y.dtype or not torch.isfinite(x).all() or not torch.isfinite(y).all():
                raise ValueError("invalid audit tensor: "+name)
            delta = (x-y).abs()
            diff = float(delta.max()) if delta.numel() else 0.0
            if diff > largest:
                largest, worst = diff, name
            count += x.numel()
            bad += int((delta > (atol+rtol*x.abs())).sum())
        result[kind] = {"atol": atol, "rtol": rtol, "elements": count,
                        "violations": bad, "max_abs_delta": largest, "worst_tensor": worst}
    return result


def compare_reports(root):
    reports = {}
    for mode in MODES:
        path = root/mode/"report.json"
        reports[mode] = json.loads(path.read_text()) if path.is_file() else {"status": "missing"}
    base = reports["baseline"]
    if base["status"] != "complete":
        raise RuntimeError("baseline benchmark did not complete")
    outputs = {}
    for mode, row in reports.items():
        if row["status"] != "complete":
            outputs[mode] = {"status": row["status"], "error": row.get("error")}
            continue
        if any(row[key] != base[key] for key in (
            "checkpoint_sha256", "training_signature_sha256", "standardizers_sha256",
            "sample_ids", "revision", "gpu", "gpu_total_gib", "torch_version", "cuda_version",
        )):
            raise RuntimeError("benchmark populations/runtime differ: "+mode)
        audit = {}
        for step in (WARMUP, DETAIL-1):
            name = f"audit_step_{step}.pt"
            audit[str(step)] = compare_audit(
                torch.load(root/"baseline"/name, map_location="cpu", weights_only=True),
                torch.load(root/mode/name, map_location="cpu", weights_only=True),
            )
        loss_pairs = [(a["loss"], b["loss"])
                      for sa, sb in zip(base["steps"], row["steps"], strict=True)
                      for a, b in zip(sa["samples"], sb["samples"], strict=True)]
        losses_ok = all(abs(a-b) <= 5e-5+5e-4*abs(a) for a, b in loss_pairs)
        parity = losses_ok and all(v["violations"] == 0 for pair in audit.values() for v in pair.values())
        measured = row["median_measured_step_seconds"]
        mem = row["memory_final"]
        total = row["gpu_total_gib"]
        measured_rows = [s for step in row["steps"] if step["phase"] == "measured" for s in step["samples"]]
        memory_ok = mem["peak_allocated_gib"] <= 0.85*total and mem["peak_reserved_gib"] <= 0.90*total
        device_hits = sum(s["device_cache_hit"] for s in measured_rows)
        topology_hits = sum(s["csr_cache_hits"] for s in measured_rows)
        cache_ok = ((not row["device_cache"] or device_hits == len(measured_rows))
                    and (not row["csr_cache"] or topology_hits == 2*len(measured_rows)))
        detailed_rows = row["steps"][DETAIL]["samples"]
        timing_names = ("read_and_variant_seconds", "host_collation_seconds",
                        "device_transfer_seconds", "standardization_seconds",
                        "flow_matching_problem_seconds", "prepare_seconds",
                        "csr_lookup_build_seconds_nested_in_forward",
                        "forward_and_loss_seconds", "loss_scalar_seconds", "backward_seconds")
        breakdown = {}
        for side in sorted({s["stored_side"] for s in detailed_rows}):
            group = [s for s in detailed_rows if s["stored_side"] == side]
            breakdown[str(side)] = {name: sum(s[name] for s in group)/len(group)
                                    for name in timing_names}
        outputs[mode] = {
            "status": "complete",
            "detailed_mean_seconds_per_sample_by_stored_side": breakdown, "parity_passed": parity, "memory_headroom_passed": memory_ok,
            "expected_cache_hits_passed": cache_ok, "median_step_seconds": measured,
            "speedup_over_baseline": base["median_measured_step_seconds"]/measured,
            "peak_allocated_gib": mem["peak_allocated_gib"], "peak_reserved_gib": mem["peak_reserved_gib"],
            "gpu_total_gib": total, "measured_device_cache_hits": device_hits,
            "measured_csr_cache_hits": topology_hits,
            "maximum_per_sample_loss_delta": max(abs(a-b) for a,b in loss_pairs),
            "audit": audit, "detailed_window": row["steps"][DETAIL],
        }
    qualified = [k for k,v in outputs.items() if v.get("parity_passed")
                 and v.get("memory_headroom_passed") and v.get("expected_cache_hits_passed")]
    repeat_ok = "baseline_repeat" in qualified
    warm_baseline = outputs["baseline_repeat"]["median_step_seconds"] if repeat_ok else None
    if warm_baseline is not None:
        for v in outputs.values():
            if v.get("status") == "complete":
                v["speedup_over_repeat_baseline"] = warm_baseline/v["median_step_seconds"]
    # Prefer the repeated control for timing if it qualifies, rather than
    # ranking the baseline twice or treating page-cache warming as a gain.
    ranking = [k for k in qualified if k != ("baseline" if repeat_ok else "baseline_repeat")]
    winner = min(ranking, key=lambda k: outputs[k]["median_step_seconds"]) if ranking else None
    if winner == "baseline_repeat":
        winner = "baseline"
    summary = {"protocol": "m47_11_a3_runtime_ablation_v1",
               "status": "complete" if qualified else "review_required",
               "checkpoint_epoch": base["checkpoint_epoch"], "revision": base["revision"],
               "modes": outputs,
               "fastest_qualified_probe": winner,
               "repeat_baseline_qualified": repeat_ok,
               "repeat_baseline_over_initial_wall_ratio": (
                   warm_baseline/base["median_measured_step_seconds"] if repeat_ok else None),
               "warning": "Short same-allocation probe, no production changes; detailed timings add synchronization. HDF5 page cache is not controlled; the repeated baseline diagnoses timing drift. TensorBoard/epoch validation excluded. Numerical agreement is not long-run equivalence."}
    atomic_json(root/"summary.json", summary)
    print(json.dumps({k: {n:v for n,v in r.items() if n not in ("audit", "detailed_window")}
                      for k,r in outputs.items()}, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--mode", choices=(*MODES, "compare"), required=True)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--archive-root", type=Path, default=Path("/archivenfs/phlusim/HIT_DNS_COMP"))
    p.add_argument("--reference-dir", type=Path, default=Path("/scratch/coop/theret/GraphAttention_runs/m47_physical_conditions/case_references"))
    p.add_argument("--train-dir", type=Path, default=Path("/scratch/coop/theret/GraphAttention_runs/m47_10_relative_periodic/a3/train_s42"))
    p.add_argument("--epoch", type=int, default=60)
    args = p.parse_args()
    if args.mode == "compare":
        compare_reports(args.output_dir)
    else:
        worker(args)


if __name__ == "__main__":
    main()
