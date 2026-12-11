"""Controlled P4/H1 and A9-H1 training on frozen periodic HIT references."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from graph_attention.geometry.periodic_helmholtz import FixedHITMomentum, HelmholtzInputFeatures, N
from graph_attention.tasks import FlowMatchingTask, NodeRegressionBatch
from graph_attention.tasks.structured_flow_matching import StructuredMomentumFlowMatchingTask
from graph_attention.tasks.flow_matching import _deterministic_sampling_source
from graph_attention.training.data_pipeline import GraphTaskCollator
from graph_attention.training.model_factory import instantiate_controlled_model
from graph_attention.utils.precision import STRICT_FP32, enable_strict_fp32, require_strict_fp32
from scripts.benchmark_m49_depth import trial,choose_trial
from scripts.dinat_modern_campaign import reference,runtime,BATCH,ACCUMULATION
from scripts.dinat_modern_prior_repartition import (
    PROTOCOL, CHANNELS, amplitudes, context, self_test as prior_self_test,
)
from scripts.evaluate_m49_generation import write
from scripts.train_generative import _task_adapter,run_generative_training
from scripts.dinat_modern_fm_time_audit import digest

TRAIN_PROTOCOL="dinat_modern_prior_training_v1"
EPOCHS=500


def self_test():
    prior_self_test()
    n=N**3
    coords=torch.stack(torch.meshgrid(*([torch.arange(N,dtype=torch.float64)/N]*3),
                                    indexing="ij"),dim=-1).reshape(n,3)
    rng=torch.Generator().manual_seed(7)
    perm=torch.randperm(n,generator=rng)
    coords=coords[perm]
    inputs=torch.randn((n,5),generator=rng,dtype=coords.dtype)
    scale=(1.1,.9,1.3)
    common=dict(state_fields=("rho","rhou","rhov","rhow","rhoE"),
                physical_nondimensionalization=True,time_embedding_scale=1000.)
    a_s,a_d=amplitudes(.00025)
    original=FlowMatchingTask(**common)
    task=StructuredMomentumFlowMatchingTask(**common,momentum_scale=scale,
        a_s=a_s,a_d=a_d,profile_sha256="0"*64)
    source=SimpleNamespace(num_graphs=1,ptr=torch.tensor([0,n]),
        batch_index=torch.zeros(n,dtype=torch.long),sample_ids=("synthetic",),
        mesh_metadata=({"periodic_endpoint_policy":"periodic_quotient",
                        "periodic_length_nondimensional":1.},),
        edge_index=torch.empty((2,0),dtype=torch.long),node_weights=None)
    batch=NodeRegressionBatch(source=source,coords=coords,inputs=inputs,targets=inputs,
        conditioning=torch.empty((1,0),dtype=inputs.dtype),input_channels=CHANNELS,
        target_channels=CHANNELS,conditioning_names=())
    # Both task construction paths use exactly the same underlying RNG draws.
    for training in (True,False):
        if training:
            base=original.make_training_problem(batch,generator=torch.Generator().manual_seed(11))
            changed=task.make_training_problem(batch,generator=torch.Generator().manual_seed(11))
        else:
            base=original.make_validation_problem(batch)
            changed=task.make_validation_problem(batch)
        iid=inputs-base.targets
        colored=task.operator.recolor(iid,coords,a_s,a_d)
        torch.testing.assert_close(changed.targets,inputs-colored,rtol=1e-10,atol=1e-10)
        t=base.conditioning[0,-1]/1000.
        torch.testing.assert_close(changed.inputs,(1-t)*colored+t*inputs,rtol=1e-10,atol=1e-10)
        torch.testing.assert_close(changed.conditioning,base.conditioning,rtol=0,atol=0)
        torch.testing.assert_close(changed.targets[:,[0,4]],base.targets[:,[0,4]],rtol=0,atol=0)

    class ZeroDrift(torch.nn.Module):
        use_absolute_coordinate_embedding=False
        def forward(self,state,**kwargs):
            return torch.zeros_like(state)
    iid=_deterministic_sampling_source(batch,5678,("gen_000000",))
    expected=task.recolor(batch,iid)
    actual=task.sample_standardized(ZeroDrift(),batch,steps=1,sampling_keys=("gen_000000",))
    torch.testing.assert_close(actual,expected,rtol=1e-10,atol=1e-10)

    op=FixedHITMomentum(scale)
    # Construct one pure longitudinal plus one transverse Fourier wave.
    wave=torch.cos(2*torch.pi*coords[:,0])
    x=torch.zeros_like(inputs)
    x[:,1]=wave/scale[0]
    x[:,2]=2*wave/scale[1]
    x[:,3]=.7 # constant momentum must stay out of both features
    f=op.features(x,coords)
    expected=torch.zeros_like(f)
    expected[:,1]=x[:,2]
    expected[:,3]=x[:,1]
    torch.testing.assert_close(f,expected,rtol=1e-9,atol=1e-9)
    module=HelmholtzInputFeatures(8,scale).double()
    result=module(x,coords)
    torch.testing.assert_close(result,torch.zeros_like(result),rtol=0,atol=0)
    result.square().sum().backward()
    if module.projection.weight.grad is None or not torch.isfinite(module.projection.weight.grad).all():
        raise ValueError("H1 projection backward failed")
    # Ensure features can actually drive an update despite zero initial weights.
    module.zero_grad()
    module(x,coords).sum(dim=-1).mul(wave).mean().backward()
    if not bool(module.projection.weight.grad.abs().max()>0):
        raise ValueError("H1 new input weights received no learning signal")
    print("P4 train/validation/source consistency and H1 instantaneous feature tests passed",flush=True)


def configuration(args):
    run=args.reference_run.resolve()
    a9=args.variant=="a9h1"
    base="a9" if a9 else "a7"
    if run.name!=f"dinat_modern_{base}_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50":
        raise ValueError(f"use the completed frozen {base} control")
    source,manifest,scaler,fingerprints=reference(run)
    _,_,dataset,_,_,lookup,_,_,fingerprint,_=context(run)
    if (source.model.get("rope_direction_scheme")!=("mixed_a2_extended" if a9 else "tetrahedral")
        or float(source.model.get("rope_fraction",0))!=(1. if a9 else .5)
        or source.model.get("relative_bias_mode")!=("none" if a9 else "displacement")
        or source.model.get("ffn_type")!="gelu" or source.model.get("qk_norm")
        or source.model.get("helmholtz_momentum_scale") is not None
        or str(source.task._target_)!="graph_attention.tasks.FlowMatchingTask"
        or bool(source.generative.get("strict_fp32",False))!=a9):
        raise ValueError(f"reference differs from original {base}")
    if a9:
        from scripts.evaluate_m49_generation import validate_checkpoint
        summary=json.loads((run/"summary.json").read_text())
        checkpoint=torch.load(run/"epoch_0500.pt",map_location="cpu",weights_only=True)
        validate_checkpoint(checkpoint,source,500)
        if (summary.get("fp32_math_policy")!=STRICT_FP32
            or checkpoint.get("fp32_math_policy")!=STRICT_FP32
            or summary.get("model_parameters")!=3051525):
            raise ValueError("expected completed strict-FP32 A9 baseline")
        del checkpoint
    profile=json.loads(args.profile.read_text())
    if (profile["protocol"]!=PROTOCOL or profile["fit_split"]!="train"
        or profile["count"]!=800 or profile["fingerprint"]!=fingerprint):
        raise ValueError("profile does not match frozen A7 data, task and scaling")
    a_s,a_d=amplitudes(profile["target_dilatational_fraction"])
    if not np.allclose([a_s,a_d],[profile["a_s"],profile["a_d"]],rtol=1e-12,atol=0):
        raise ValueError("profile amplitude mismatch")
    profile_sha=digest(args.profile)
    scale=scaler.inputs.scale.reshape(5)[1:4].tolist()
    source=OmegaConf.create(OmegaConf.to_container(source,resolve=True))
    if args.variant=="p4":
        source.task._target_="graph_attention.tasks.structured_flow_matching.StructuredMomentumFlowMatchingTask"
        source.task.momentum_scale=scale
        source.task.a_s=a_s
        source.task.a_d=a_d
        source.task.profile_sha256=profile_sha
    elif args.variant in ("h1","a9h1"):
        source.model.helmholtz_momentum_scale=scale
    else:
        raise ValueError("expected p4, h1 or a9h1")
    source.run_name=f"dinat_modern_{args.variant}_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
    source.generative.output_root=str(args.output_root.resolve())
    source.generative.max_epochs=EPOCHS
    source.generative.resume=False
    source.generative.strict_resume=True
    source.generative.checkpoint_every=25
    source.generative.evaluate_test=False
    source.generative.split_manifest_file=str(run/"dataset_split_manifest.json")
    source.generative.frozen_standardizers_file=str(run/"standardizers.pt")
    source.generative.frozen_standardizers_sha256=fingerprints["standardizers.pt"]
    contract=dict(protocol=TRAIN_PROTOCOL,variant=args.variant,
        reference_run=str(run),reference_sha256=fingerprints,profile_sha256=profile_sha,
        config=OmegaConf.to_container(source,resolve=True))
    return source,manifest,scaler,dataset,lookup,contract


def benchmark(args):
    if args.variant=="a9h1":
        enable_strict_fp32()
    source,manifest,scaler,dataset,lookup,contract=configuration(args)
    provenance=runtime()
    total=torch.cuda.get_device_properties("cuda").total_memory/1024**3
    report=dict(**contract,status="running",provenance=provenance,gpu_total_gib=total,
                train_ids=manifest["train_ids"][:BATCH*ACCUMULATION],
                allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                allow_tf32_cudnn=torch.backends.cudnn.allow_tf32,
                matmul_precision=torch.get_float32_matmul_precision())
    args.report.parent.mkdir(parents=True,exist_ok=True)
    if args.report.exists():
        raise FileExistsError(args.report)
    write(args.report,report)
    try:
        self_test()
        task=instantiate(source.task)
        collator=GraphTaskCollator(task,dataset.field_catalog,source.geometry)
        samples=[dataset[lookup[sid]] for sid in report["train_ids"]]
        first=collator(samples[:1])
        edges={"local":first.edge_index.shape[1],**{k:v.shape[1] for k,v in first.attention_edge_indices.items()}}
        if first.inputs.shape!=(32768,5) or edges!={"local":196608,"dilated":589824}:
            raise ValueError("unexpected periodic training geometry")
        if args.variant=="a9h1":
            # Use the same factory and RNG seed, and compare every shared
            # parameter AND buffer, not merely the parameter count.
            probe=task.make_model_probe(task.make_validation_problem(scaler.transform(first)))
            base_cfg=OmegaConf.create(OmegaConf.to_container(source.model,resolve=True))
            del base_cfg["helmholtz_momentum_scale"]
            base_model,_=instantiate_controlled_model(base_cfg,probe,seed=int(source.seed))
            augmented,_=instantiate_controlled_model(source.model,probe,seed=int(source.seed))
            old=base_model.state_dict()
            new=augmented.state_dict()
            extra="helmholtz_input.projection.weight"
            if set(new)-set(old)!={extra} or set(old)-set(new):
                raise ValueError("A9-H1 changed the shared state-dict contract")
            for name,value in old.items():
                torch.testing.assert_close(new[name],value,rtol=0,atol=0)
            torch.testing.assert_close(new[extra],torch.zeros_like(new[extra]),rtol=0,atol=0)
            if sum(p.numel() for p in base_model.parameters())!=3051525:
                raise ValueError("unmatched A9 baseline parameter count")
            report["shared_initialization_exact"]=True
            report["new_projection_zero_initialized"]=True
            del old,new,base_model,augmented,probe
        del first
        row=trial(batch_size=BATCH,checkpointing=False,samples=samples,collator=collator,
                  task=task,standardizers=scaler,source=source,model_cfg=source.model,
                  device=torch.device("cuda"),adapter=_task_adapter(task))
        report["trial"]=row
        if args.variant=="a9h1":
            report["fp32_math_policy"]=require_strict_fp32()
        report["status"]="ok" if choose_trial([row],total) is not None else "unsafe"
        if report["status"]=="ok":
            params=row["parameters"]
            expected_params=(3051525+768 if args.variant=="a9h1" else
                             3051845+(768 if args.variant=="h1" else 0))
            if params != expected_params:
                raise ValueError(f"unmatched model parameter count: {params}")
            report["estimated_training_hours"]=EPOCHS*row["estimated_epoch_seconds"]/3600
            if report["estimated_training_hours"]>10.5:
                report["status"]="walltime_unsafe"
        write(args.report,report)
    except Exception as exc:
        report.update(status="failed",error=repr(exc))
        write(args.report,report)
        raise
    print(f"Qualification={args.report}, status={report['status']}",flush=True)
    if report["status"]!="ok":
        raise RuntimeError("full-mesh qualification failed; review report before training")


def train(args):
    a9=args.variant=="a9h1"
    if a9:
        enable_strict_fp32()
    if args.resume and (not a9 or args.epochs!=500):
        raise ValueError("only A9-H1 has the staged 250-to-500 continuation")
    if args.epochs!=500 and (not a9 or args.epochs!=250):
        raise ValueError("expected 500 epochs, or the first 250-epoch A9-H1 stage")
    source,_,_,_,_,contract=configuration(args)
    report=json.loads(args.report.read_text())
    provenance=runtime()
    total=torch.cuda.get_device_properties("cuda").total_memory/1024**3
    if (any(report.get(k)!=v for k,v in contract.items())
        or report["status"]!="ok" or report["provenance"]!=provenance
        or abs(report["gpu_total_gib"]-total)>1e-6
        or report["trial"]["microbatch"]!=BATCH or report["trial"]["accumulation"]!=ACCUMULATION
        or report["trial"]["activation_checkpointing"]
        or choose_trial([report["trial"]],total) is None
        or report["estimated_training_hours"]>10.5
        or report["allow_tf32_matmul"]!=torch.backends.cuda.matmul.allow_tf32
        or report["allow_tf32_cudnn"]!=torch.backends.cudnn.allow_tf32
        or report["matmul_precision"]!=torch.get_float32_matmul_precision()):
        raise ValueError("missing compatible current-revision full-mesh qualification")
    if a9:
        if (report.get("fp32_math_policy")!=STRICT_FP32
            or not report.get("shared_initialization_exact")
            or not report.get("new_projection_zero_initialized")
            or report["trial"]["parameters"]!=3051525+768):
            raise ValueError("A9-H1 strict FP32 and matched initialization qualification required")
        source.generative.max_epochs=args.epochs
        source.generative.resume=args.resume
        if args.resume:
            run=args.output_root.resolve()/source.run_name
            checkpoint=torch.load(run/"last.pt",map_location="cpu",weights_only=True)
            if (checkpoint.get("fp32_math_policy")!=STRICT_FP32
                or checkpoint.get("runtime_provenance")!=provenance
                or checkpoint["epoch"]!=249 or checkpoint["global_step"]!=250*50
                or len(checkpoint["history"])!=250
                or "helmholtz_input.projection.weight" not in checkpoint["model_state_dict"]):
                raise ValueError("expected matching completed A9-H1 epoch-250 checkpoint")
            del checkpoint
    run_generative_training(source)
    if a9:
        require_strict_fp32()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("self-test")
    for mode in ("benchmark","train"):
        p=sub.add_parser(mode)
        p.add_argument("--variant",choices=("p4","h1","a9h1"),required=True)
        if mode=="train":
            p.add_argument("--epochs",type=int,choices=(250,500),default=500)
            p.add_argument("--resume",action="store_true")
        p.add_argument("--reference-run",type=Path,required=True)
        p.add_argument("--profile",type=Path,required=True)
        p.add_argument("--output-root",type=Path,required=True)
        p.add_argument("--report",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="self-test":
        self_test()
    elif args.command=="benchmark":
        benchmark(args)
    else:
        train(args)


if __name__=="__main__":
    main()
