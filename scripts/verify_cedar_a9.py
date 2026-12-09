"""Diagnostic-only A9 numerical and periodic core/halo qualification."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace
import time
import traceback

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from graph_attention.geometry.connectivity import exact_two_hop_edge_index
from graph_attention.geometry.relative import periodic_length_from_mesh_metadata
from graph_attention.training import fit_train_standardizers
from graph_attention.training.data_pipeline import GraphTaskCollator, task_batch_to_device
from graph_attention.training.model_factory import instantiate_controlled_model
from graph_attention.utils.provenance import collect_runtime_provenance
from scripts.cedar_resolution import checked, peak, data_cfg, write
from scripts.m47_12_partition import (PatchPlanner, core_loss, induced_topology_report,
                                      clear_geometry, velocity_agreement)
from scripts.benchmark_m47_11 import audit_tensors, compare_audit
from scripts.benchmark_m47_12 import tensor_error
from scripts.train_generative import _forward_model

ATOL, RTOL = 5e-4, 5e-4
GRAD_REL = 1e-3
CORE, HALO = 32, 15
DEVICE = torch.device("cuda")


def math_mode():
    return dict(precision=torch.get_float32_matmul_precision(),
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                tf32_cudnn=torch.backends.cudnn.allow_tf32)


def restore_math(mode):
    torch.set_float32_matmul_precision(mode["precision"])
    torch.backends.cuda.matmul.allow_tf32 = mode["tf32_matmul"]
    torch.backends.cudnn.allow_tf32 = mode["tf32_cudnn"]


def activate_diagnostic_weights(model, seed):
    # AdaLN-Zero would mask attention errors at initialization. Use identical,
    # nonzero diagnostic gates, not a purported trained checkpoint.
    rng = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for block in model.blocks:
            block.adaLN_modulation[-1].bias.fill_(.25)
        model.final_layer.projection.weight.normal_(std=.2, generator=rng)
    return model


def model_for(cfg, probe, seed, backend, checkpointing):
    model_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    model_cfg.sparse_attention_backend = backend
    model_cfg.activation_checkpointing = checkpointing
    model, _ = instantiate_controlled_model(model_cfg, probe, seed=seed)
    activate_diagnostic_weights(model, seed+100)
    assert model.modernization["rope_fraction"] == 1.
    assert model.modernization["relative_bias_mode"] == "none"
    assert not model.use_absolute_coordinate_embedding and model.dropout == 0.
    assert model.activation_checkpointing == checkpointing
    return model.to(DEVICE).train()


def compare_tensors(a, b):
    # Preserve the original A9 elementwise tolerances; also report global
    # relative L2 and the individual named tensors responsible for failures.
    if set(a) != set(b):
        raise ValueError("tensor name mismatch")
    rows = {}
    d2 = r2 = 0.
    for name in sorted(a):
        x, y = a[name].double(), b[name].double()
        if x.shape != y.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError("nonfinite/incompatible tensor: "+name)
        d = x-y
        q, r = float(d.square().sum()), float(x.square().sum())
        bad = int((d.abs() > ATOL+RTOL*y.abs()).sum())
        rows[name] = dict(violations=bad, count=x.numel(),
                          max_abs=float(d.abs().max()), relative_l2=q**.5/max(r**.5, 1e-12))
        d2 += q
        r2 += r
    rel = d2**.5/max(r2**.5,1e-12)
    return dict(relative_l2=rel, violations=sum(row["violations"] for row in rows.values()),
                passed=rel<=GRAD_REL and all(not row["violations"] for row in rows.values()),
                tensors=rows)


def small_backend(cfg, seed, layers):
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    cfg.num_layers = layers
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(4,5,generator=rng)
    coords = torch.tensor([[.02,.1,.2],[.98,.1,.2],[.1,.4,.3],[.3,.58,.68]])
    edges = torch.tensor([[0,1,1,2,2,3,3,0],[1,0,2,1,3,2,0,3]])
    cond = torch.tensor([[.4]])
    probe = SimpleNamespace(inputs=x,targets=x,coords=coords,conditioning=cond)
    kw = dict(coords=coords.to(DEVICE),edge_index=edges.to(DEVICE),
              conditioning=cond.to(DEVICE),periodic_length=1.,
              attention_edge_indices={"dilated":exact_two_hop_edge_index(edges,4).to(DEVICE)})
    results = {}
    modes = (("scatter","scatter",False),("csr","torch_sparse",False),
             ("triton","torch_sparse_triton",False),("triton_checkpoint","torch_sparse_triton",True))
    for label,backend,checkpoint in modes:
        model = model_for(cfg,probe,seed,backend,checkpoint)
        v = x.to(DEVICE).requires_grad_(True)
        y = model(v,**kw)
        loss = y.square().mean()
        loss.backward()
        gradients = {n:p.grad.detach().cpu().clone() for n,p in model.named_parameters()
                     if p.grad is not None}
        if not any(n.endswith("attention.qkv.weight") and g.abs().max()>0
                   for n,g in gradients.items()):
            raise ValueError("attention gradients were masked")
        results[label] = (y.detach().cpu(),v.grad.detach().cpu(),gradients)
        del model,v,y,loss
    pairs = (("scatter","csr"),("csr","triton"),
             ("triton","triton_checkpoint"),("scatter","triton_checkpoint"))
    comparisons = {}
    for a,b in pairs:
        u,v = results[a],results[b]
        rows = dict(output=compare_tensors({"output":u[0]},{"output":v[0]}),
                    input_gradient=compare_tensors({"input":u[1]},{"input":v[1]}),
                    parameter_gradients=compare_tensors(u[2],v[2]))
        rows["passed"] = all(r["passed"] for r in rows.values())
        comparisons[a+"_vs_"+b] = rows
    return dict(seed=seed,layers=layers,passed=all(r["passed"] for r in comparisons.values()),
                comparisons=comparisons)


def prepare_parent(args, cfg, ds, split):
    # All resolutions use the same train-only 32^3 scaler and same physical
    # parent ID; construct the entire FM problem before taking any patch.
    coarse = instantiate(data_cfg(args.manifest,32))
    task = instantiate(cfg.task)
    lookup = {s:i for i,s in enumerate(coarse.sample_ids)}
    scaler = fit_train_standardizers(task,(coarse[lookup[s]] for s in split.train_ids),
                                     coarse.field_catalog,split)
    sid = split.train_ids[0]
    sample = ds[ds.sample_ids.index(sid)]
    collator = GraphTaskCollator(task,ds.field_catalog,cfg.geometry)
    host = collator([sample])
    batch = task_batch_to_device(host,device=DEVICE,dtype=torch.float32)
    scaled = scaler.to(device=DEVICE,dtype=torch.float32).transform(batch)
    rng = torch.Generator(device=DEVICE).manual_seed(42001)
    problem = task.make_training_problem(scaled,generator=rng)
    if problem.num_graphs != 1 or problem.inputs.shape != (args.side**3,5):
        raise ValueError("unexpected parent FM problem")
    if periodic_length_from_mesh_metadata(problem.source.mesh_metadata)!=1.:
        raise ValueError("unexpected parent period")
    return task, problem, sample.mesh, sid


def check_core(args, cfg, task, problem, mesh, planner, origin, strict):
    ids = planner.ids(mesh,args.side,origin)
    global_core = ids[planner.local_core]
    topology = {
        "one_hop":induced_topology_report(problem.edge_index,planner.edges,ids,args.side**3),
        "two_hop":induced_topology_report(problem.attention_edge_indices["dilated"],
                                         planner.dilated,ids,args.side**3)}
    if not all(row["exact_match"] for row in topology.values()):
        return dict(passed=False,origin=list(origin),topology=topology)
    model = model_for(cfg.model,task.make_model_probe(problem),int(cfg.seed),
                      "torch_sparse_triton",args.side==128)
    radius = sum(model.attention_hop_schedule[i%len(model.attention_hop_schedule)]
                 for i in range(len(model.blocks)))
    if len(model.blocks)!=10 or radius!=HALO:
        raise ValueError("unexpected receptive field")
    outputs, audits, timings = {}, {}, {}
    for mode in ("full","patch"):
        model.activation_checkpointing = mode=="full" and args.side==128
        model.zero_grad(set_to_none=True)
        clear_geometry(model)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(DEVICE)
        start = time.perf_counter()
        if mode=="full":
            pred = _forward_model(model,problem)[global_core]
        else:
            pred = planner.forward(model,problem,ids)[planner.local_core]
        loss = core_loss(pred,problem,global_core)
        torch.cuda.synchronize()
        fwd = time.perf_counter()-start
        start = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        timings[mode] = dict(loss=float(loss.detach()),forward_seconds=fwd,
                             backward_seconds=time.perf_counter()-start,
                             activation_checkpointing=model.activation_checkpointing,
                             **peak(DEVICE))
        outputs[mode] = pred.detach().cpu().clone()
        audits[mode] = audit_tensors(model)
        if not any(n.endswith("attention.qkv.weight") and g.abs().max()>0
                   for n,g in audits[mode]["gradients"].items()):
            raise ValueError("attention gradients were masked")
        del pred,loss
    a,b = audits["full"],audits["patch"]
    velocity = velocity_agreement(outputs["full"],outputs["patch"])
    errors = tensor_error(a,b)
    elementwise = compare_audit(a,b)
    grad_rel = errors["gradients"]["relative_l2"]
    loss_a,loss_b = timings["full"]["loss"],timings["patch"]["loss"]
    gates = dict(topology=True,velocity=velocity["passed"] and
                 (not strict or velocity["legacy_elementwise_passed"]),
                 gradients=(grad_rel is not None and grad_rel<=GRAD_REL
                            and elementwise["gradients"]["violations"]==0),
                 parameters_unchanged=errors["parameters"]["max_abs"]==0.,
                 loss=abs(loss_a-loss_b)<=5e-5+5e-4*abs(loss_a))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return dict(origin=list(origin),passed=all(gates.values()),gates=gates,
                core_nodes=global_core.numel(),patch_nodes=ids.numel(),
                parent_nodes=args.side**3,topology=topology,velocity=velocity,
                errors=errors,elementwise=elementwise,modes=timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--side",type=int,choices=(32,64,128),required=True)
    args = parser.parse_args()
    args.manifest,args.out = args.manifest.resolve(),args.out.resolve()
    cfg,ds,split,git,refs = checked(args)
    path = args.out/("a9_backend.json" if args.side==32 else f"a9_partition_n{args.side}.json")
    if path.exists():
        raise FileExistsError(path)
    default = math_mode()
    report = dict(protocol="cedar_a9_numerical_v1",status="running",git=git,
                  runtime=collect_runtime_provenance(),reference_sha256=refs,
                  side=args.side,model=OmegaConf.to_container(cfg.model,resolve=True),
                  diagnostic_weights=True,backend_atol=ATOL,backend_rtol=RTOL,
                  gradient_relative_l2_limit=GRAD_REL,results={})
    write(path,report)
    try:
        if args.side!=32:
            task,problem,mesh,sid = prepare_parent(args,cfg,ds,split)
            planner = PatchPlanner(DEVICE,core=CORE,halo=HALO)
            report["sample_id"] = sid
        for mode in ("runtime_default","tf32_disabled"):
            restore_math(default)
            if mode=="tf32_disabled":
                torch.set_float32_matmul_precision("highest")
                torch.backends.cuda.matmul.allow_tf32=False
                torch.backends.cudnn.allow_tf32=False
            row = dict(math=math_mode(),cases=[])
            report["results"][mode] = row
            if args.side==32:
                for layers in (2,10):
                    for seed in (42,43,44):
                        row["cases"].append(small_backend(cfg.model,seed,layers))
                        write(path,report)
            else:
                for origin in ((15,15,15),(args.side-8,args.side-4,args.side-2)):
                    row["cases"].append(check_core(args,cfg,task,problem,mesh,planner,
                                                   origin,mode=="tf32_disabled"))
                    write(path,report)
            row["passed"] = all(r["passed"] for r in row["cases"])
            write(path,report)
        a,b = (report["results"][m]["passed"] for m in ("runtime_default","tf32_disabled"))
        report["status"] = "passed" if a and b else "strict_only" if b else "failed"
    except Exception as exc:
        report.update(status="failed",error=repr(exc),traceback=traceback.format_exc())
        raise
    finally:
        restore_math(default)
        report["math_restored"] = math_mode()==default
        write(path,report)
    print("A9_VERIFICATION",args.side,report["status"],flush=True)
    if report["status"]!="passed":
        raise RuntimeError("A9 numerical verification requires review of "+str(path))


if __name__=="__main__":
    main()
