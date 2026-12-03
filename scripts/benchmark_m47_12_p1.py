"""Disposable E100 P1 optimizer windows, with/without activation checkpointing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
import time
import traceback

import torch

from graph_attention.data.multicase_split import balanced_case_interleave
from graph_attention.training.m47_10_resume import verified_content, reviewed_revision_delta
from scripts.benchmark_m47_11 import audit_tensors, compare_audit, memory, sync
from scripts.benchmark_m47_12 import tensor_error
from scripts.m47_12_common import add_inputs, context, prepare
from scripts.m47_12_partition import PatchPlanner, core_loss, random_origin, check_architecture, tensor_sha256
from scripts.train_m43_b_multires import _forward, _indices_by_case, atomic_json, file_sha256, load_training_checkpoint, revision

MODES = ("baseline", "no_checkpoint", "baseline_repeat")
EPOCH = 100
WARMUP = 1
MEASURED = 3


def worker(args):
    out = args.output_dir / args.mode
    out.mkdir(parents=True, exist_ok=False)
    report = {"status": "incomplete", "mode": args.mode, "epoch": EPOCH,
              "revision": revision(), "steps": [], "activation_checkpointing": args.mode != "no_checkpoint"}

    def write():
        atomic_json(out / "report.json", report)

    write()
    try:
        origin, ds, split, task, collator, scalers, model, opt, rng, _, device, _, initialization = context(args, 0)
        check_architecture(model)
        reviewed_revision_delta(args.repo, origin["content"]["revision"], revision())
        signature = json.loads((args.partition_dir / "partition_manifest.json").read_text())
        manifest = verified_content(signature)
        if (manifest["protocol"] != "m47_12_partition_scratch_v2"
                or manifest["reference_signature_sha256"] != origin["sha256"]
                or manifest["core"] != 64 or manifest["halo"] != 15
                or manifest["initialization"] != initialization
                or manifest["standardizers_sha256"] != file_sha256(args.train_dir / "standardizers.pt")):
            raise RuntimeError("unexpected frozen P1 contract")
        gate = json.loads((args.partition_dir / "parity.json").read_text())
        if gate["status"] != "passed" or not gate["production_math_mode_restored"]:
            raise RuntimeError("P1 qualification did not pass")
        checkpoint = args.partition_dir / "epoch_0100.pt"
        saved = load_training_checkpoint(checkpoint, signature_sha256=signature["sha256"],
                                         model=model, optimizer=opt, generator=rng)
        if (int(saved["epoch"]) + 1 != EPOCH or len(saved["history"]) != EPOCH
                or saved["initialization"] != initialization
                or tensor_sha256(rng.get_state()) != manifest["reference_checkpoints"]["100"]["training_rng_sha256"]):
            raise RuntimeError("P1 E100 checkpoint mismatch")
        del saved
        if any(group["lr"] != 1e-4 or group["weight_decay"] != 0. for group in opt.param_groups):
            raise RuntimeError("unexpected optimizer settings")
        report.update(checkpoint_sha256=file_sha256(checkpoint), signature_sha256=signature["sha256"],
                      torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                      gpu=torch.cuda.get_device_name(device),
                      gpu_total_gib=torch.cuda.get_device_properties(device).total_memory/2**30,
                      math_precision=torch.get_float32_matmul_precision(),
                      allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                      rng_start=tensor_sha256(rng.get_state()))
        order = balanced_case_interleave(_indices_by_case(split.train_ids, ds), seed=42, epoch=EPOCH)
        order = order[:6*(WARMUP+MEASURED)]
        if len(order) != 24:
            raise RuntimeError("require 24 frozen physical samples")
        report["sample_ids"] = [ds.sample_ids[i] for i in order]
        planner = PatchPlanner(device)
        model.train()
        model.activation_checkpointing = report["activation_checkpointing"]
        torch.cuda.reset_peak_memory_stats(device)
        write()
        for step in range(WARMUP+MEASURED):
            sync()
            begin = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            samples = []
            for i in order[6*step:6*(step+1)]:
                t0 = time.perf_counter()
                sample = ds[i]
                sid = ds.sample_ids[i]
                prepared = prepare(sample, collator, scalers, device)
                problem = task.make_training_problem(prepared, generator=rng)
                n = problem.inputs.shape[0]
                sync()
                ready = time.perf_counter()
                if n == 128**3:
                    origin_xyz = random_origin(128, EPOCH, sid)
                    ids = planner.ids(sample.mesh, 128, origin_xyz)
                    output = planner.forward(model, problem, ids)
                    loss = core_loss(output[planner.local_core], problem, ids[planner.local_core])
                    del output, ids
                elif n == 64**3:
                    origin_xyz = None
                    loss = task.training_loss(_forward(model, problem), problem).loss_sum
                else:
                    raise RuntimeError("unqualified parent size")
                scalar = float(loss.detach().cpu())
                if not 0 <= scalar < float("inf"):
                    raise FloatingPointError("invalid P1 benchmark loss")
                sync()
                forward_done = time.perf_counter()
                loss.backward()
                sync()
                backward_done = time.perf_counter()
                samples.append({"sample_id": sid, "side": 128 if n == 128**3 else 64,
                                "core_origin": origin_xyz, "loss": scalar,
                                "prepare_seconds": ready-t0,
                                "forward_and_loss_seconds": forward_done-ready,
                                "backward_seconds": backward_done-forward_done})
                del loss, problem, prepared, sample
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(1./6)
            opt.step()
            sync()
            elapsed = time.perf_counter()-begin
            report["steps"].append({"index": step, "wall_seconds": elapsed,
                                    "phase": "warmup" if step < WARMUP else "measured",
                                    "samples": samples, "memory": memory(device)})
            if step in (WARMUP, WARMUP+MEASURED-1):
                torch.save(audit_tensors(model), out / f"audit_step_{step}.pt")
            write()
            print(f"[P1 runtime] {args.mode} step={step} wall={elapsed:.3f}s", flush=True)
        report.update(status="complete", rng_end=tensor_sha256(rng.get_state()),
                      median_step_seconds=median(s["wall_seconds"] for s in report["steps"] if s["phase"] == "measured"),
                      memory=memory(device))
        write()
    except Exception as exc:
        report.update(status="oom" if isinstance(exc, torch.cuda.OutOfMemoryError) else "failed",
                      error=repr(exc), traceback=traceback.format_exc())
        write()
        raise


def compare(root):
    reports = {}
    for mode in MODES:
        path = root / mode / "report.json"
        reports[mode] = json.loads(path.read_text()) if path.is_file() else {"status": "missing"}
    base = reports["baseline"]
    results = {}
    for mode, row in reports.items():
        result = {"status": row["status"], "error": row.get("error")}
        results[mode] = result
        if base["status"] != "complete" or row["status"] != "complete":
            continue
        keys = ("checkpoint_sha256", "signature_sha256", "sample_ids", "revision",
                "torch_version", "cuda_version", "gpu", "gpu_total_gib", "math_precision",
                "allow_tf32", "rng_start", "rng_end")
        mismatches = [k for k in keys if base[k] != row[k]]
        audits = {}
        for step in (WARMUP, WARMUP+MEASURED-1):
            name = f"audit_step_{step}.pt"
            a = torch.load(root/"baseline"/name, map_location="cpu", weights_only=True)
            b = torch.load(root/mode/name, map_location="cpu", weights_only=True)
            audits[str(step)] = {"elementwise": compare_audit(a,b), **tensor_error(a,b)}
        paired = [(a,b) for sa,sb in zip(base["steps"],row["steps"],strict=True)
                  for a,b in zip(sa["samples"],sb["samples"],strict=True)]
        matched = not mismatches and all(a["sample_id"]==b["sample_id"] and
                                         a["core_origin"]==b["core_origin"] for a,b in paired)
        losses_ok = all(abs(a["loss"]-b["loss"]) <= 5e-5+5e-4*abs(a["loss"]) for a,b in paired)
        parity = (matched and losses_ok and all(
            audit["gradients"]["relative_l2"] is not None
            and audit["gradients"]["relative_l2"] <= 1e-3
            and all(x["violations"]==0 for x in audit["elementwise"].values()) for audit in audits.values()))
        mem, total = row["memory"], row["gpu_total_gib"]
        headroom = mem["peak_allocated_gib"] <= .85*total and mem["peak_reserved_gib"] <= .90*total
        result.update(matched=matched, mismatches=mismatches, parity_passed=parity, memory_headroom_passed=headroom,
                      median_step_seconds=row["median_step_seconds"], memory=mem, audit=audits,
                      speedup_over_baseline=base["median_step_seconds"]/row["median_step_seconds"])
    repeat = results["baseline_repeat"]
    if repeat.get("parity_passed"):
        for result in results.values():
            if "median_step_seconds" in result:
                result["speedup_over_repeat"] = repeat["median_step_seconds"]/result["median_step_seconds"]
    candidate = results["no_checkpoint"]
    eligible = (candidate.get("parity_passed",False) and candidate.get("memory_headroom_passed",False)
                and repeat.get("parity_passed",False))
    summary = {"protocol": "m47_12_p1_checkpoint_ablation_v1",
               "status": "complete" if base["status"]=="complete" else "review_required",
               "modes": results, "candidate_numerically_qualified": bool(eligible),
               "warning": "Disposable short probe; no training checkpoint is written. Production continuation retains activation checkpointing."}
    atomic_json(root/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--partition-dir",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--mode",choices=MODES+("compare",),required=True)
    args = parser.parse_args()
    if args.mode=="compare":
        compare(args.output_dir)
    else:
        worker(args)


if __name__=="__main__":
    main()
