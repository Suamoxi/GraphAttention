"""M47.12-P: random periodic-core supervision, full-mesh validation.

The frozen A3 training preparation and full iid Gaussian stream are retained.
Only the large-graph forward/backward support and supervised nodes change.
The complete halo is a Cartesian overapproximation of the receptive field.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from graph_attention.data.multicase_split import balanced_case_interleave
from graph_attention.evaluation.spectra_3d import infer_cartesian_grid_3d
from graph_attention.geometry.cartesian_halo import partition_cartesian_edges
from graph_attention.geometry.relative import periodic_length_from_mesh_metadata
from graph_attention.training.m47_10_resume import (
    digest, verified_content, require_same_manifest, reviewed_revision_delta,
)
from scripts.benchmark_m47_11 import audit_tensors, compare_audit, memory, sync
from scripts.benchmark_m47_12 import tensor_error
from scripts.generative_checkpoint_io import _atomic_torch_save
from scripts.m47_12_common import add_inputs, context, prepare
from scripts.train_m43_b_multires import (_forward, _indices_by_case, atomic_json, evaluate,
                                           file_sha256, load_training_checkpoint, revision)

CORE = 64
HALO = 15
START = 0
TARGET = 100
STAGES = (50, 100)
CONTINUATION_STAGES = (150, 200, 250, 300)
PATCH_SEED = 47012
PROTOCOL = "m47_12_partition_scratch_v2"


def random_origin(side, epoch, sample_id):
    raw = hashlib.blake2b(f"{PATCH_SEED}/{epoch}/{sample_id}".encode(),digest_size=24).digest()
    return tuple(int.from_bytes(raw[i:i+8],"little") % side for i in (0,8,16))


class PatchPlanner:
    def __init__(self, device, core=CORE, halo=HALO):
        self.core, self.halo, self.device = core, halo, device
        self.width = width = core+2*halo
        if core<1 or halo<1:
            raise ValueError("positive core and halo required")
        # Existing open Cartesian 1-hop and exact-2-hop builder, on the read box.
        flat = np.arange(width**3,dtype=np.int64)
        geom = partition_cartesian_edges(flat,side=width,lower=(0,0,0),upper=(width,)*3)
        self.edges = torch.from_numpy(geom.local_edge_index).to(device)
        self.dilated = torch.from_numpy(geom.dilated_edge_index).to(device)
        self.local_core = torch.arange(width**3,device=device).reshape(width,width,width)[
            halo:halo+core,halo:halo+core,halo:halo+core].contiguous().view(-1)
        self.batch_index = torch.zeros(width**3,device=device,dtype=torch.long)
        self.axis = torch.arange(width,device=device,dtype=torch.long)-halo
        self.maps = {}

    def native_map(self, mesh, side):
        key = id(mesh)
        if key not in self.maps:
            grid = infer_cartesian_grid_3d(mesh.coords.detach().cpu().numpy(),periodic_endpoint_mode="none")
            if tuple(grid.source_shape)!=(side,)*3 or tuple(grid.shape)!=(side,)*3:
                raise RuntimeError("expected complete unique periodic Cartesian lattice")
            linear = np.asarray(grid.linear_indices,dtype=np.int64).reshape(-1)
            if len(linear)!=side**3 or len(np.unique(linear))!=side**3 or linear.min()!=0 or linear.max()!=side**3-1:
                raise RuntimeError("nonbijective Cartesian-to-native order")
            inv = np.empty(side**3,dtype=np.int64)
            inv[linear] = np.arange(side**3,dtype=np.int64)
            self.maps[key] = (mesh,side,torch.from_numpy(inv).to(self.device))
        old, old_side, native = self.maps[key]
        if old is not mesh or old_side != side:
            raise RuntimeError("mesh identity changed")
        return native

    def ids(self, mesh, side, origin):
        if self.width>=side:
            raise ValueError("patch must be smaller than periodic parent in every dimension")
        native = self.native_map(mesh,side)
        a,b,c = [(self.axis+int(v)).remainder(side) for v in origin]
        linear = ((a[:,None,None]*side+b[None,:,None])*side+c[None,None,:]).reshape(-1)
        return native[linear]

    def forward(self, model, problem, ids):
        length = periodic_length_from_mesh_metadata(problem.source.mesh_metadata)
        if length is None or problem.num_graphs!=1:
            raise RuntimeError("partition requires one A3 periodic parent graph")
        return model(problem.inputs[ids],coords=problem.coords[ids],
                     edge_index=self.edges,attention_edge_indices={"dilated":self.dilated},
                     conditioning=problem.conditioning,batch_index=self.batch_index,
                     periodic_length=length,graph_sizes=(ids.numel(),))


def core_loss(core_prediction, problem, global_core):
    """Uniform random translated core gives an unbiased parent-node loss estimate.

    If weights are present, use the *parent* weight sum and N/N_core rather
    than a crop-dependent denominator. This retains equal-parent-sample weighting.
    """
    target = problem.targets[global_core]
    if core_prediction.shape!=target.shape:
        raise ValueError("core prediction/target shape mismatch")
    node = (core_prediction.float()-target.float()).square().mean(dim=1)
    weights = problem.node_weights
    if weights is None:
        return node.mean()
    return (node*weights[global_core]).sum()/weights.sum()*(problem.inputs.shape[0]/global_core.numel())


def check_architecture(model):
    if (getattr(model, "full_attention_layers", ()) or model.use_absolute_coordinate_embedding or model.dropout!=0.0
            or len(model.blocks)!=10 or tuple(model.attention_hop_schedule)!=(1,2)
            or not model.activation_checkpointing
            or model.sparse_attention_backend!="torch_sparse_triton"):
        raise RuntimeError("expected local dropout-free relative-only FP32 A3")
    radius = sum(model.attention_hop_schedule[i%len(model.attention_hop_schedule)]
                 for i in range(len(model.blocks)))
    if radius>HALO:
        raise RuntimeError("halo is smaller than the full receptive field")


def clear_geometry(model):
    model._torch_sparse_topology_cache.clear()
    model._self_attention_edge_cache.clear()


# FP32 qualification budgets in standardized FM velocity units. These are
# numerical screening criteria, not a proof of bitwise identity.
OUTPUT_RELATIVE_L2_TOL = 1e-3
OUTPUT_MAX_ABS_TOL = 1e-2
GRADIENT_RELATIVE_L2_TOL = 1e-3
PRODUCTION_GRADIENT_RELATIVE_L2_TOL = 2e-3
PARITY_PROTOCOL = "m47_12_core_qualification_v3"
QUALIFICATION_ORIGINS = ((32, 32, 32), (120, 124, 126))


def induced_topology_report(full_edges, patch_edges, ids, parent_nodes):
    """Prove exact induced adjacency, independent of edge-list/node order."""
    n = ids.numel()
    if ids.unique().numel() != n or int(ids.min()) < 0 or int(ids.max()) >= parent_nodes:
        raise ValueError("nonbijective or out-of-range patch node mapping")
    inverse = torch.full((parent_nodes,), -1, device=ids.device, dtype=torch.long)
    inverse[ids] = torch.arange(n, device=ids.device)
    source = inverse[full_edges[0]]
    target = inverse[full_edges[1]]
    keep = (source >= 0) & (target >= 0)
    full_keys = (source[keep] * n + target[keep]).sort().values
    if patch_edges.numel() and (int(patch_edges.min()) < 0 or int(patch_edges.max()) >= n):
        raise ValueError("patch edge outside read support")
    patch_keys = (patch_edges[0] * n + patch_edges[1]).sort().values
    exact = bool(torch.equal(full_keys, patch_keys))
    return {"full_induced_edges":full_keys.numel(),
            "patch_edges":patch_keys.numel(),"exact_match":exact}


def velocity_agreement(a, b):
    """Bound full-core and channelwise errors, including near-zero channels.

    Normalize by reference L2, floored at an RMS of 1e-6 standardized
    velocity units. A separate absolute cap catches localized outliers;
    retain the old allclose criterion as a diagnostic.
    """
    if a.ndim != 2 or a.shape != b.shape or not a.numel():
        raise ValueError("invalid matched core predictions")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        return {"passed":False,"finite":False}
    a, b = a.double(), b.double()
    d = a-b
    rel = float(d.norm()/a.norm().clamp_min(1e-6*a.numel()**0.5))
    channel_rel = (d.norm(dim=0)/a.norm(dim=0).clamp_min(1e-6*a.shape[0]**0.5)).tolist()
    max_abs = float(d.abs().max())
    strict = torch.isclose(a,b,rtol=5e-4,atol=5e-5)
    return {"finite":True,
            "passed":rel <= OUTPUT_RELATIVE_L2_TOL
                     and max(channel_rel) <= OUTPUT_RELATIVE_L2_TOL
                     and max_abs <= OUTPUT_MAX_ABS_TOL,
            "relative_l2":rel,"relative_l2_by_channel":channel_rel,
            "max_abs":max_abs,"rmse":float(d.square().mean().sqrt()),
            "legacy_elementwise_passed":bool(strict.all()),
            "legacy_elementwise_violations":int((~strict).sum()),
            "element_count":a.numel()}


def qualify_core(model, problem, mesh, planner, device, sid, origin, *,
                 gradient_tol=GRADIENT_RELATIVE_L2_TOL, strict_output=False):
    """Compare same core loss/gradient at identical parameters and path point."""
    ids = planner.ids(mesh,128,origin)
    topology = {
        "one_hop":induced_topology_report(problem.edge_index,planner.edges,ids,problem.inputs.shape[0]),
        "two_hop":induced_topology_report(problem.attention_edge_indices["dilated"],planner.dilated,ids,problem.inputs.shape[0]),
    }
    report = {"sample_id":sid,"core_origin":list(origin),"core_nodes":planner.core**3,
              "read_nodes":planner.width**3,"parent_nodes":problem.inputs.shape[0],
              "topology":topology}
    if not all(row["exact_match"] for row in topology.values()):
        return {**report,"status":"failed","reason":"induced topology mismatch; no forward/backward"}

    global_core = ids[planner.local_core]
    model.train()
    comparisons = {}
    snapshots = {}
    outputs = {}
    for mode in ("full","patch"):
        model.zero_grad(set_to_none=True)
        clear_geometry(model)
        torch.cuda.empty_cache()
        sync()
        torch.cuda.reset_peak_memory_stats(device)
        begin = time.perf_counter()
        if mode=="full":
            full = _forward(model,problem)
            pred = full[global_core]
        else:
            patch = planner.forward(model,problem,ids)
            pred = patch[planner.local_core]
        loss = core_loss(pred,problem,global_core)
        sync()
        forward_seconds = time.perf_counter()-begin
        begin=time.perf_counter()
        loss.backward()
        sync()
        comparisons[mode]={"loss":float(loss.detach().cpu()),"forward_seconds":forward_seconds,
                           "backward_seconds":time.perf_counter()-begin,"memory":memory(device)}
        snapshots[mode]=audit_tensors(model)
        outputs[mode]=pred.detach().cpu().clone()
        del loss,pred
        if mode=="full":
            del full
        else:
            del patch
    a,b=outputs["full"],outputs["patch"]
    velocities=velocity_agreement(a,b)
    agreement=compare_audit(snapshots["full"],snapshots["patch"])
    errors=tensor_error(snapshots["full"],snapshots["patch"])
    gradients_ok=(agreement["gradients"]["violations"]==0
                  and errors["gradients"]["relative_l2"] is not None
                  and errors["gradients"]["relative_l2"]<=gradient_tol)
    parameters_ok=(errors["parameters"]["max_abs"]==0.0)
    loss_ok=(abs(comparisons["full"]["loss"]-comparisons["patch"]["loss"])
             <=5e-5+5e-4*abs(comparisons["full"]["loss"]))
    checks={"velocity":velocities["passed"] and (
                not strict_output or velocities["legacy_elementwise_passed"]),
            "gradients":gradients_ok,
            "parameters_unchanged":parameters_ok,"loss":loss_ok}
    passed=all(checks.values())
    model.zero_grad(set_to_none=True)
    clear_geometry(model)
    torch.cuda.empty_cache()
    return {**report,"status":"passed" if passed else "failed","checks":checks,
            "velocity_agreement":velocities,"elementwise":agreement,
            "tensor_errors":errors,"modes":comparisons}


def parity_gate(model, problem, mesh, planner, device, sid):
    """Separate production rounding agreement from TF32-disabled verification.

    Production thresholds are exploratory numerical budgets. In addition,
    require the original strict output/gradient tests at highest PyTorch
    matmul precision. Restore the exact training math mode on every exit.
    Custom kernels may have their own arithmetic policies.
    """
    precision = torch.get_float32_matmul_precision()
    tf32 = torch.backends.cuda.matmul.allow_tf32

    def check_cores(*, gradient_tol, strict_output):
        return {
            name: qualify_core(model,problem,mesh,planner,device,sid,origin,
                               gradient_tol=gradient_tol,strict_output=strict_output)
            for name, origin in zip(("interior","periodic_seams"),
                                    QUALIFICATION_ORIGINS,strict=True)
        }

    try:
        production = check_cores(gradient_tol=PRODUCTION_GRADIENT_RELATIVE_L2_TOL,
                                 strict_output=False)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        strict_math = {"float32_matmul_precision":torch.get_float32_matmul_precision(),
                       "cuda_matmul_allow_tf32":torch.backends.cuda.matmul.allow_tf32}
        strict = check_cores(gradient_tol=GRADIENT_RELATIVE_L2_TOL,strict_output=True)
    finally:
        torch.set_float32_matmul_precision(precision)
        if torch.backends.cuda.matmul.allow_tf32 != tf32:
            torch.backends.cuda.matmul.allow_tf32 = tf32

    restored = (torch.get_float32_matmul_precision()==precision
                and torch.backends.cuda.matmul.allow_tf32==tf32)
    passed = restored and all(
        row["status"]=="passed" for results in (production,strict) for row in results.values()
    )
    return {"protocol":PARITY_PROTOCOL,
            "status":"passed" if passed else "failed",
            "thresholds":{"output_relative_l2":OUTPUT_RELATIVE_L2_TOL,
                          "output_relative_l2_each_channel":OUTPUT_RELATIVE_L2_TOL,
                          "output_max_abs_standardized":OUTPUT_MAX_ABS_TOL,
                          "gradient_relative_l2":PRODUCTION_GRADIENT_RELATIVE_L2_TOL,
                          "tf32_disabled_gradient_relative_l2":GRADIENT_RELATIVE_L2_TOL,
                          "legacy_output_atol":5e-5,"legacy_output_rtol":5e-4,
                          "tf32_disabled_requires_legacy_output_allclose":True,
                          "loss_atol":5e-5,"loss_rtol":5e-4},
            "float32_matmul_precision":precision,
            "cuda_matmul_allow_tf32":tf32,
            "cores":production,
            "tf32_disabled":{"math_mode":strict_math,"cores":strict},
            "production_math_mode_restored":restored,
            "warning":"Both precision modes must pass. Highest PyTorch matmul precision does not guarantee bitwise identity or override custom kernel arithmetic. Random-core training is not full-mesh training."}


def tensor_sha256(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def state_sha256(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def require_rng_alignment(out, epoch, generator, references):
    expected=references[str(epoch)]["training_rng_sha256"]
    actual=tensor_sha256(generator.get_state())
    atomic_json(out/f"rng_alignment_{epoch:04d}.json",
                {"epoch":epoch,"expected_full_mesh":expected,"actual_partition":actual,
                 "matched":actual==expected})
    if actual!=expected:
        raise RuntimeError("partition/full-mesh training RNG streams differ")


def control_checkpoint(path, origin, initialization, epoch):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["signature_sha256"] != origin["sha256"]
            or int(saved["epoch"])+1 != epoch or len(saved["history"]) != epoch
            or saved["initialization"] != initialization):
        raise RuntimeError(f"full-mesh reference checkpoint or initialization mismatch: {path}")
    return saved


def train(args):
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=args.resume)
    report={"protocol":PROTOCOL,"status":"incomplete","revision":revision()}
    def write_status():
        atomic_json(out/"status.json",report)
    write_status()
    try:
        (origin,ds,split,task,collator,scalers,model,optimizer,generator,history,device,index,initialization)=context(args,START)
        check_architecture(model)
        planner=PatchPlanner(device)
        # Reconstruct the original initialization, not the trained weights.
        # E50/E100 checkpoints are read-only reference artifacts.
        fresh_weights = state_sha256(model)
        fresh_rng = tensor_sha256(generator.get_state())
        references = {}
        control_history = None
        for epoch in STAGES:
            path = args.train_dir/f"epoch_{epoch:04d}.pt"
            saved = control_checkpoint(path, origin, initialization, epoch)
            references[str(epoch)] = {"checkpoint_sha256":file_sha256(path),
                                       "training_rng_sha256":tensor_sha256(saved["training_generator_state"])}
            if epoch == TARGET:
                control_history = saved["history"]
            del saved
        manifest_content={"protocol":PROTOCOL,"revision":revision(),
                          "reference_signature_sha256":origin["sha256"],
                          "reference_checkpoints":references,
                          "standardizers_sha256":file_sha256(args.train_dir/"standardizers.pt"),
                          "target_epoch":TARGET,"start_epoch":START,"core":CORE,"halo":HALO,
                          "initialization":initialization,"initial_weights_sha256":fresh_weights,
                          "initial_training_rng_sha256":fresh_rng,"seed":42,"training_rng_seed":1042,
                          "parity_protocol":PARITY_PROTOCOL,
                          "patch_seed":PATCH_SEED,"train_samples":len(split.train_ids),
                          "validation_samples":len(split.validation_ids),"accumulation":6,
                          "learning_rate":1e-4,"weight_decay":0.0,
                          "precision":"fp32","small_mesh_support":"full",
                          "large_mesh_support":"uniform_translated_core_with_exact_dependency_halo",
                          "source":"same full-parent iid Gaussian draw and time as A3; slice after preparation",
                          "torch_version":str(torch.__version__),"cuda_version":torch.version.cuda}
        signature={"content":manifest_content,"sha256":digest(manifest_content)}
        start=START
        best=float("inf")
        if args.resume:
            stored=json.loads((out/"partition_manifest.json").read_text())
            original_content=verified_content(stored)
            if args.target_epoch > TARGET:
                require_same_manifest(stored, signature)
                # Reuse the reviewed A3 shared dependency guard, retaining
                # P1's own original signed scientific manifest unchanged.
                audit=reviewed_revision_delta(args.repo, origin["content"]["revision"], revision())
                signature=stored
            elif stored!=signature:
                raise RuntimeError("partition continuation manifest changed")
            saved=load_training_checkpoint(out/"last.pt",signature_sha256=signature["sha256"],
                                           model=model,optimizer=optimizer,generator=generator)
            history=list(saved["history"])
            start=int(saved["epoch"])+1
            best=float(saved["best_validation_velocity_mse"])
            if (not START<start<=args.target_epoch or len(history)!=start
                    or (args.target_epoch > TARGET and start < args.target_epoch-50)):
                raise RuntimeError("invalid partition continuation epoch")
            if args.target_epoch > TARGET:
                atomic_json(out/f"continuation_{args.target_epoch:04d}.json",
                            {**audit,"partition_original_revision":original_content["revision"],
                             "partition_signature_sha256":signature["sha256"],
                             "start_epoch":start,"target_epoch":args.target_epoch,
                             "original_manifest_preserved":True,
                             "activation_checkpointing":True})
            if saved.get("initialization")!=initialization:
                raise RuntimeError("partition checkpoint initialization changed")
            gate=json.loads((out/"parity.json").read_text())
            if (gate["status"]!="passed" or gate.get("protocol")!=PARITY_PROTOCOL
                    or gate.get("production_math_mode_restored") is not True
                    or not all(gate.get(k) is True for k in (
                        "scratch_initial_weights_unchanged","scratch_training_rng_unchanged","scratch_optimizer_empty"))):
                raise RuntimeError("partition qualification did not pass")
            for completed in range(10,start+1,10):
                milestone=out/f"epoch_{completed:04d}.pt"
                if not milestone.exists():
                    if completed!=start:
                        raise FileNotFoundError(milestone)
                    _atomic_torch_save(saved,milestone)
            del saved
            if start in STAGES:
                require_rng_alignment(out,start,generator,references)
        else:
            if args.target_epoch > TARGET:
                raise RuntimeError("extended P1 stages require an existing qualified checkpoint")
            atomic_json(out/"partition_manifest.json",signature)
            atomic_json(out/"full_mesh_reference_signature.json",origin)
            atomic_json(out/"full_mesh_control_history.json",{"reference_checkpoints":references,
                       "initialization":initialization,"epochs":control_history})
            # Use an independent disposable copy for a nontrivial gradient
            # gate. Never load trained weights into the actual scratch model.
            gate_model=copy.deepcopy(model)
            saved=control_checkpoint(args.train_dir/"epoch_0100.pt",origin,initialization,TARGET)
            gate_model.load_state_dict(saved["model_state_dict"],strict=True)
            del saved
            sid=next(s for s in split.train_ids if ds.case_by_sample_id[s]=="Re94/Ma0.2")
            sample=ds[index[sid]]
            problem=task.make_validation_problem(prepare(sample,collator,scalers,device))
            gate=parity_gate(gate_model,problem,sample.mesh,planner,device,sid)
            del gate_model,problem,sample
            torch.cuda.empty_cache()
            gate.update(qualification_only_checkpoint_epoch=100,
                        qualification_checkpoint_sha256=references["100"]["checkpoint_sha256"],
                        scratch_initial_weights_unchanged=state_sha256(model)==fresh_weights,
                        scratch_training_rng_unchanged=tensor_sha256(generator.get_state())==fresh_rng,
                        scratch_optimizer_empty=not bool(optimizer.state))
            atomic_json(out/"parity.json",gate)
            if gate["status"]!="passed" or not all(gate[k] for k in (
                    "scratch_initial_weights_unchanged","scratch_training_rng_unchanged","scratch_optimizer_empty")):
                raise RuntimeError("partition parity or scratch initialization gate failed; no training")
        if any(int(p.stem.split("_")[1])>start for p in out.glob("epoch_*.pt")):
            raise RuntimeError("numbered checkpoint ahead of last.pt")
        report.update(status="training",signature_sha256=signature["sha256"],completed_epochs=start,
                      gpu=torch.cuda.get_device_name(device),
                      gpu_total_gib=torch.cuda.get_device_properties(device).total_memory/2**30)
        write_status()
        selected=_indices_by_case(split.train_ids,ds)
        validation_indices=tuple(index[s] for s in split.validation_ids)
        for epoch in range(start,args.target_epoch):
            started=time.perf_counter()
            model.train()
            torch.cuda.reset_peak_memory_stats(device)
            order=balanced_case_interleave(selected,seed=42,epoch=epoch)
            if len(order)!=240:
                raise RuntimeError("expected 240 frozen training parents")
            losses=[]
            by_side={"64":[],"128":[]}
            read_nodes=core_nodes=parent_nodes=0
            for j in range(0,len(order),6):
                step=order[j:j+6]
                optimizer.zero_grad(set_to_none=True)
                for i in step:
                    t0=time.perf_counter()
                    sample=ds[i]
                    sid=ds.sample_ids[i]
                    prepared=prepare(sample,collator,scalers,device)
                    # Preserve the exact full-size RNG draw and time, then slice.
                    problem=task.make_training_problem(prepared,generator=generator)
                    n=problem.inputs.shape[0]
                    if n==128**3:
                        ids=planner.ids(sample.mesh,128,random_origin(128,epoch,sid))
                        output=planner.forward(model,problem,ids)
                        loss=core_loss(output[planner.local_core],problem,ids[planner.local_core])
                        read_nodes+=ids.numel()
                        core_nodes+=planner.local_core.numel()
                        side="128"
                        del ids,output
                    elif n==64**3:
                        loss=task.training_loss(_forward(model,problem),problem).loss_sum
                        read_nodes+=n
                        core_nodes+=n
                        side="64"
                    else:
                        raise RuntimeError(f"unqualified parent size {n}")
                    parent_nodes+=n
                    scalar=float(loss.detach().cpu())
                    if not 0<=scalar<float("inf"):
                        raise FloatingPointError("invalid core training loss")
                    loss.backward()
                    sync()
                    losses.append(scalar)
                    by_side[side].append(time.perf_counter()-t0)
                    del loss,problem,prepared,sample
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(1.0/len(step))
                optimizer.step()
                sync()
                if (j//6+1)%10==0:
                    print(f"[M47.12-P] epoch={epoch+1} step={j//6+1}/40 loss={sum(losses)/len(losses):.6g}",flush=True)
            train_seconds=time.perf_counter()-started
            optimizer.zero_grad(set_to_none=True)
            validation=evaluate(ds,validation_indices,model=model,task=task,standardizers=scalers,
                                collator=collator,device=device)
            row={"epoch":epoch,"train":{"mean":sum(losses)/len(losses),"samples":len(losses),
                   "optimizer_steps":len(order)//6,"wall_seconds":train_seconds,
                   "parent_nodes":parent_nodes,"processed_nodes":read_nodes,"supervised_nodes":core_nodes,
                   "mean_seconds_per_sample_by_unique_side":{s:sum(v)/len(v) for s,v in by_side.items()}},
                 "validation":validation,"epoch_wall_seconds":time.perf_counter()-started,
                 "memory":memory(device)}
            history.append(row)
            best=min(best,validation["mean"])
            checkpoint={"epoch":epoch,"model_class":type(model).__name__,
                        "model_state_dict":model.state_dict(),"optimizer_state_dict":optimizer.state_dict(),
                        "training_generator_state":generator.get_state(),"signature_sha256":signature["sha256"],
                        "best_validation_velocity_mse":best,"history":history,
                        "m47_10_execution_revision":revision(),"activation_checkpointing":True,
                        "initialization":initialization}
            _atomic_torch_save(checkpoint,out/"last.pt")
            if (epoch+1)%10==0:
                milestone=out/f"epoch_{epoch+1:04d}.pt"
                if milestone.exists():
                    raise FileExistsError(milestone)
                _atomic_torch_save(checkpoint,milestone)
            atomic_json(out/"history.json",{"epochs":history})
            if epoch+1 in STAGES:
                require_rng_alignment(out,epoch+1,generator,references)
            report.update(completed_epochs=epoch+1,latest_full_mesh_validation_mse=validation["mean"])
            write_status()
            print(f"[M47.12-P] completed={epoch+1} full_validation={validation['mean']:.6g} wall={row['epoch_wall_seconds']:.1f}s",flush=True)
        report.update(status="complete" if args.target_epoch in (TARGET,300) else "stage_complete",
                      completed_epochs=args.target_epoch)
        write_status()
        atomic_json(out/"summary.json",{**report,"epochs":history,
                    "warning":"One seed, same number of parent updates but fewer supervised nodes; full-mesh generation required."})
    except Exception as exc:
        report.update(status="failed",error=repr(exc),traceback=traceback.format_exc())
        write_status()
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    add_inputs(p)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--target-epoch",type=int,choices=STAGES+CONTINUATION_STAGES,required=True)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    train(args)


if __name__=="__main__":
    main()
