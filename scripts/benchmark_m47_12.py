"""M47.12-R: disposable A3 precision/checkpointing probes, not production training."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import traceback
from unittest.mock import patch

import torch

from graph_attention.models import dinat_dit
from scripts import benchmark_m47_11 as baseline
from scripts.m47_12_common import add_inputs, context, prepare
from scripts.train_m43_b_multires import _forward, atomic_json, revision

MODES = ("baseline", "fp32_small_off", "fp32_selective", "bf16_all",
         "bf16_selective", "bf16_no_checkpoint", "baseline_repeat")
RETAINED = (0, 2)


def policy(mode):
    return {"amp": mode.startswith("bf16"),
            "checkpoint_policy": ("none" if mode == "bf16_no_checkpoint" else
                                  "64^3_none_128^3_all" if mode == "fp32_small_off" else
                                  "all_except_0_2" if mode.endswith("selective") else "all"),
            "retained_layers": list(RETAINED) if mode.endswith("selective") else []}


def selective_checkpoint(original, retained):
    """Use the production block closure; skip rematerialization only for selected blocks."""
    def call(function, *args, **kwargs):
        block = function.__kwdefaults__.get("fixed_block") if function.__kwdefaults__ else None
        if block is None:
            raise RuntimeError("production checkpoint block closure contract changed")
        if id(block) in retained:
            return function(*args)
        return original(function, *args, **kwargs)
    return call


def forward_policy(mode):
    settings = policy(mode)
    def forward(model, problem):
        if settings["amp"] and not torch.cuda.is_bf16_supported():
            raise RuntimeError("allocated device does not support BF16")
        if len(model.blocks) != 10 or tuple(model.attention_hop_schedule) != (1, 2):
            raise RuntimeError("M47.12 expects the original alternating ten-block A3 model")
        previous = model.activation_checkpointing
        keep = settings["checkpoint_policy"] != "none"
        if mode == "fp32_small_off" and problem.inputs.shape[0] == 64**3:
            keep = False
        model.activation_checkpointing = keep
        scoped = nullcontext()
        if settings["retained_layers"]:
            ids = {id(model.blocks[i]) for i in settings["retained_layers"]}
            scoped = patch.object(dinat_dit, "checkpoint",
                                  selective_checkpoint(dinat_dit.checkpoint, ids))
        try:
            with scoped, torch.autocast("cuda", dtype=torch.bfloat16, enabled=settings["amp"]):
                return _forward(model, problem)
        finally:
            model.activation_checkpointing = previous
    return forward


def tensor_error(a, b):
    result = {}
    for kind in ("gradients", "parameters"):
        if set(a[kind]) != set(b[kind]):
            raise ValueError("tensor names differ")
        d2 = r2 = p2 = dot = largest = 0.0
        for name in sorted(a[kind]):
            x, y = a[kind][name].double(), b[kind][name].double()
            if x.shape != y.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all():
                raise ValueError("nonfinite/incompatible tensor: "+name)
            d = x-y
            d2 += float(d.square().sum())
            r2 += float(x.square().sum())
            p2 += float(y.square().sum())
            dot += float((x*y).sum())
            if d.numel():
                largest = max(largest, float(d.abs().max()))
        result[kind] = {"relative_l2": math.sqrt(d2/r2) if r2 else None,
                        "cosine": dot/math.sqrt(r2*p2) if r2*p2 else None,
                        "max_abs": largest}
    return result


def compare(root):
    reports = {}
    for mode in MODES:
        path = root/mode/"report.json"
        reports[mode] = json.loads(path.read_text()) if path.is_file() else {"status":"missing"}
    base = reports["baseline"]
    if base["status"] != "complete":
        raise RuntimeError("FP32 baseline failed")
    out = {}
    for mode, r in reports.items():
        if r["status"] != "complete":
            out[mode] = {"status":r["status"],"error":r.get("error")}
            continue
        keys = ("checkpoint_sha256","training_signature_sha256","standardizers_sha256",
                "sample_ids","revision","gpu","gpu_total_gib","torch_version","cuda_version")
        if any(r[k] != base[k] for k in keys):
            raise RuntimeError("unmatched runtime/population: "+mode)
        audits = {}
        for step in (baseline.WARMUP, baseline.DETAIL-1):
            name = f"audit_step_{step}.pt"
            a = torch.load(root/"baseline"/name,map_location="cpu",weights_only=True)
            b = torch.load(root/mode/name,map_location="cpu",weights_only=True)
            audits[str(step)] = {"strict_fp32_elementwise":baseline.compare_audit(a,b),
                                 **tensor_error(a,b)}
        pairs = [(a["loss"],b["loss"]) for sa,sb in zip(base["steps"],r["steps"],strict=True)
                 for a,b in zip(sa["samples"],sb["samples"],strict=True)]
        max_rel = max(abs(a-b)/max(abs(a),1e-12) for a,b in pairs)
        strict = (all(abs(a-b)<=5e-5+5e-4*abs(a) for a,b in pairs) and
                  all(x["violations"]==0 for audit in audits.values()
                      for x in audit["strict_fp32_elementwise"].values()))
        # Screening thresholds only; BF16 is a different numerical policy.
        bf16_screen = (max_rel<=0.02 and all(
            audit["gradients"]["relative_l2"] is not None and
            audit["gradients"]["relative_l2"]<=0.05 for audit in audits.values()))
        mem = r["memory_final"]
        out[mode] = {"status":"complete",**policy(mode),"strict_fp32_parity":strict,
                     "bf16_short_probe_screen_passed":bf16_screen if policy(mode)["amp"] else None,
                     "memory_headroom_passed":mem["peak_allocated_gib"]<=0.85*r["gpu_total_gib"]
                         and mem["peak_reserved_gib"]<=0.90*r["gpu_total_gib"],
                     "median_step_seconds":r["median_measured_step_seconds"],
                     "peak_allocated_gib":mem["peak_allocated_gib"],"peak_reserved_gib":mem["peak_reserved_gib"],
                     "gpu_total_gib":r["gpu_total_gib"],"maximum_relative_sample_loss_delta":max_rel,
                     "audit":audits}
    repeat = out.get("baseline_repeat",{})
    reference = (repeat["median_step_seconds"] if repeat.get("strict_fp32_parity")
                 else out["baseline"]["median_step_seconds"])
    for row in out.values():
        if row["status"]=="complete":
            row["speedup_vs_repeated_or_initial_baseline"]=reference/row["median_step_seconds"]
    atomic_json(root/"summary.json",{"protocol":"m47_12_runtime_v1","revision":base["revision"],
        "checkpoint_epoch":base["checkpoint_epoch"],"modes":out,
        "warning":"Short probes, same allocation. BF16 is not equivalent to FP32; sparse attention remains FP32. No production changes."})
    print(json.dumps({k:{n:v for n,v in r.items() if n!="audit"} for k,r in out.items()},indent=2))


def profile_operators(args):
    """One warmed training forward/backward at each resolution; no raw trace."""
    root = args.output_dir/"operator_profile"
    root.mkdir(exist_ok=False)
    report = {"protocol":"m47_12_operator_profile_v1","revision":revision(),
              "checkpoint_epoch":args.epoch,"status":"incomplete","resolutions":{}}
    def write():
        atomic_json(root/"report.json",report)
    write()
    try:
        (_, ds, split, task, collator, scalers, model, _, _, _, device, index, _) = context(args,args.epoch)
        model.train()
        for case in ("Re54/Ma0.2","Re94/Ma0.2"):
            sid = next(s for s in split.train_ids if ds.case_by_sample_id[s]==case)
            prepared = prepare(ds[index[sid]],collator,scalers,device)
            problem = task.make_validation_problem(prepared)
            model.zero_grad(set_to_none=True)
            task.training_loss(_forward(model,problem),problem).loss_sum.backward()
            baseline.sync()
            model.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats(device)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA],
                                        record_shapes=False, profile_memory=False, with_stack=False) as prof:
                with torch.profiler.record_function("M47_forward_and_loss"):
                    loss = task.training_loss(_forward(model,problem),problem).loss_sum
                with torch.profiler.record_function("M47_backward"):
                    loss.backward()
                baseline.sync()
            rows = []
            for event in prof.key_averages():
                rows.append({"operator":event.key,"calls":event.count,
                             "self_cpu_us":event.self_cpu_time_total,
                             "cpu_total_us":event.cpu_time_total,
                             "self_device_us":getattr(event,"self_device_time_total",0.0),
                             "device_total_us":getattr(event,"device_time_total",0.0)})
            report["resolutions"][str(problem.inputs.shape[0])] = {
                "case":case,"sample_id":sid,"loss":float(loss.detach().cpu()),"memory":baseline.memory(device),
                "top_self_device":sorted(rows,key=lambda x:x["self_device_us"],reverse=True)[:60],
                "top_self_cpu":sorted(rows,key=lambda x:x["self_cpu_us"],reverse=True)[:40],
                "named_ranges":[x for x in rows if x["operator"].startswith("M47_")]}
            write()
            del loss, prepared, problem, prof
            model.zero_grad(set_to_none=True)
        report["status"]="complete"
        write()
    except Exception as exc:
        report.update(status="failed",error=repr(exc),traceback=traceback.format_exc())
        write()
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    add_inputs(p)
    p.add_argument("--mode",choices=(*MODES,"compare","profile"),required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--epoch",type=int,default=100)
    args=p.parse_args()
    if args.mode=="compare":
        compare(args.output_dir)
    elif args.mode=="profile":
        profile_operators(args)
    else:
        # Process-local instrumentation of the disposable benchmark only.
        with patch.object(baseline,"_forward",forward_policy(args.mode)):
            baseline.worker(args)


if __name__=="__main__":
    main()
