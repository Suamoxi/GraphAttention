"""Qualify and train two periodic Full DiT encodings on frozen M49 HIT.

Benchmark first, then explicitly select a qualified backend. No training
or generation is automatically started by the benchmark.
"""
from __future__ import annotations
import argparse
import gc
import json
import math
from pathlib import Path
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from graph_attention.training.data_pipeline import GraphTaskCollator
from graph_attention.utils.provenance import collect_runtime_provenance
from scripts.audit_m49_global_integrals import sha256
from scripts.benchmark_m49_depth import trial, choose_trial
from scripts.evaluate_m49_generation import write
from scripts.m51_common import contract, REPO, SPLIT, PERIODIC
from scripts.train_generative import _task_adapter, run_generative_training

VARIANTS = ("bias_flex", "bias_tiled", "rope", "hybrid")
TARGET = "graph_attention.models.periodic_full_dit.PeriodicFullDiTGraphTransformer"
PROTOCOL = "m49_periodic_full_real_mesh_v1"


def run_name(variant):
    layers = 9 if variant == "hybrid" else 10
    return f"m49_pfull_{variant}_fp32_h128_l{layers}_h4_seed42_blocked50"


def configuration(control, root, variant):
    cfg, manifest, scalers = contract(control)
    if (control.name != PERIODIC or str(cfg.task._target_) != "graph_attention.tasks.FlowMatchingTask"
            or int(cfg.seed)!=42 or int(cfg.model.hidden_dim)!=128 or int(cfg.model.num_heads)!=4
            or int(cfg.model.num_layers)!=10 or int(cfg.model.mlp_ratio)!=4
            or int(cfg.model.condition_embed_dim)!=128 or float(cfg.model.dropout)!=0.
            or int(cfg.generative.batch_size)!=8 or int(cfg.generative.gradient_accumulation_steps)!=2
            or float(cfg.optimizer.lr)!=1e-4 or float(cfg.optimizer.weight_decay)!=0.):
        raise ValueError("unexpected periodic M49 control")
    case = REPO/"cases/HIT_LES_FORCED.yaml"
    if (sha256(case) != sha256(Path(str(cfg.data.case_file))) or
            sha256(SPLIT) != sha256(Path(str(cfg.generative.split_manifest_file)))):
        raise ValueError("main case or split differs from the frozen control")
    cfg.data.case_file = str(case)
    cfg.generative.split_manifest_file = str(SPLIT)
    if variant == "hybrid":
        if (str(cfg.model.sparse_attention_backend) != "torch_sparse_triton"
                or cfg.model.get("include_self_attention", False)
                or cfg.model.get("include_local_self_attention", False)
                or tuple(cfg.model.get("attention_hop_schedule",(1,2))) != (1,2)):
            raise ValueError("hybrid requires original periodic sparse control")
        cfg.model.num_layers = 9
        cfg.model.attention_hop_schedule = [1,2,1,2,1,1,2,1,2]
        cfg.model.full_attention_layers = [5]
        cfg.model.activation_checkpointing = False
        # Make the actual task-probe dimensions explicit for this new arm.
        cfg.model.in_channels = 5
        cfg.model.out_channels = 5
        cfg.model.spatial_dim = 3
        cfg.model.conditioning_channels = 1
        cfg.geometry = OmegaConf.load(REPO/"configs/geometry/dinat_exact2.yaml")
    else:
        old = cfg.model
        full = OmegaConf.load(REPO/"configs/model/full_dit_transformer.yaml")
        for key in full.keys():
            if key in old and key != "_target_":
                full[key] = old[key]
        full._target_ = TARGET
        full.positional_encoding = "rope" if variant == "rope" else "relative_bias"
        full.relative_bias_backend = "tiled" if variant == "bias_tiled" else "flex"
        full.rope_harmonics = [1,2,4,8,12]
        full.bias_query_chunk_size = 128
        full.activation_checkpointing = False
        cfg.model = full
        cfg.geometry = OmegaConf.create({"attention_edge_indices": {}})
    cfg.run_name = run_name(variant)
    cfg.generative.output_root = str(root/"training")
    cfg.generative.resume = False
    cfg.generative.strict_resume = True
    cfg.generative.evaluate_test = False
    cfg.generative.checkpoint_every = 5
    cfg.generative.frozen_standardizers_file = str(control/"standardizers.pt")
    cfg.generative.frozen_standardizers_sha256 = sha256(control/"standardizers.pt")
    cfg.generative.periodic_full_control_manifest_sha256 = sha256(control/"dataset_split_manifest.json")
    cfg.generative.periodic_full_control_config_sha256 = sha256(control/"resolved_config.yaml")
    return cfg, manifest, scalers


def contract_record(cfg):
    record = dict(model=OmegaConf.to_container(cfg.model,resolve=True),
                task=OmegaConf.to_container(cfg.task,resolve=True),
                data=OmegaConf.to_container(cfg.data,resolve=True),
                optimizer=OmegaConf.to_container(cfg.optimizer,resolve=True),
                split_sha256=sha256(SPLIT), case_sha256=sha256(Path(str(cfg.data.case_file))),
                standardizers_sha256=cfg.generative.frozen_standardizers_sha256,
                control_manifest_sha256=cfg.generative.periodic_full_control_manifest_sha256,
                control_config_sha256=cfg.generative.periodic_full_control_config_sha256)
    if cfg.model.get("full_attention_layers", ()):
        record["geometry"] = OmegaConf.to_container(cfg.geometry,resolve=True)
    return record


def benchmark(args, cfg, manifest, scalers):
    if args.output is None:
        raise ValueError("benchmark requires --output")
    out=args.output
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    device=torch.device("cuda")
    runtime=collect_runtime_provenance(REPO)
    if runtime["git"]["dirty"] is not False or not runtime["git"]["sha"]:
        raise ValueError("benchmark requires clean Git provenance")
    total=torch.cuda.get_device_properties(device).total_memory/1024**3
    report=dict(protocol=PROTOCOL,variant=args.variant,status="running",
                provenance=runtime,contract=contract_record(cfg),gpu_total_gib=total,
                matmul_precision=torch.get_float32_matmul_precision(),
                allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                train_ids=list(manifest["train_ids"][:16]),trials=[],selected=None,
                memory_gate={"allocated_fraction":.85,"reserved_fraction":.90},
                effective_batch=16,nodes_per_graph=32**3)
    write(out,report)
    try:
        task=instantiate(cfg.task)
        dataset=instantiate(cfg.data)
        idx={sid:i for i,sid in enumerate(dataset.sample_ids)}
        samples=[dataset[idx[sid]] for sid in report["train_ids"]]
        collator=GraphTaskCollator(task,dataset.field_catalog,cfg.geometry)
        first=collator(samples[:1])
        if first.inputs.shape != (32**3,5) or first.edge_index.shape != (2,6*32**3):
            raise ValueError("unexpected real M49 periodic mesh")
        if args.variant == "hybrid" and first.attention_edge_indices["dilated"].shape != (2,18*32**3):
            raise ValueError("unexpected periodic exact-two-hop graph")
        del first
        adapter=_task_adapter(task)
        # Compare B=8 first. Only try smaller microbatches when no safe
        # configuration was measured; preserve 16 physical samples/update.
        for batch in (8,4,2):
            row=trial(batch_size=batch,checkpointing=False,samples=samples,
                      collator=collator,task=task,standardizers=scalers,source=cfg,
                      model_cfg=cfg.model,device=device,adapter=adapter)
            report["trials"].append(row)
            gc.collect()
            torch.cuda.empty_cache()
            report["selected"]=choose_trial(report["trials"],total)
            write(out,report)
            print(f"{args.variant} B={batch}: {row}",flush=True)
            if report["selected"] is not None:
                break
        report["status"]="ok" if report["selected"] is not None else "no_safe_config"
    except Exception as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        write(out,report)
        raise
    write(out,report)
    if report["status"]!="ok":
        raise RuntimeError("no qualified configuration; inspect report")
    print(f"COMPLETE {out}",flush=True)


def train(args,cfg):
    if args.benchmark is None:
        raise ValueError("training requires a completed benchmark")
    b=json.loads(args.benchmark.read_text())
    now=collect_runtime_provenance(REPO)
    if (b["protocol"]!=PROTOCOL or b["variant"]!=args.variant or b["status"]!="ok"
            or b["contract"]!=contract_record(cfg)
            or b["provenance"]["runtime"]!=now["runtime"] or b["provenance"]["hardware"]!=now["hardware"]
            or now["git"]["dirty"] is not False or b["provenance"]["git"]["dirty"] is not False
            or b["matmul_precision"]!=torch.get_float32_matmul_precision()
            or b["allow_tf32"]!=torch.backends.cuda.matmul.allow_tf32):
        raise ValueError("benchmark contract/runtime mismatch")
    if b["provenance"]["git"]["sha"]!=now["git"]["sha"]:
        print("WARNING: benchmark performance is historical across repository revisions",flush=True)
    total=torch.cuda.get_device_properties("cuda").total_memory/1024**3
    row=choose_trial(b["trials"],total)
    if row is None or row!=b["selected"]:
        raise ValueError("benchmark selection is no longer qualified")
    cfg.generative.batch_size=row["microbatch"]
    cfg.generative.gradient_accumulation_steps=row["accumulation"]
    cfg.model.activation_checkpointing=row["activation_checkpointing"]
    cfg.generative.periodic_full_benchmark_sha256=sha256(args.benchmark)
    cfg.generative.max_epochs=args.max_epochs
    cfg.generative.resume=args.resume
    run=args.root/"training"/cfg.run_name
    completed=0
    if args.resume:
        checkpoint=torch.load(run/"last.pt",map_location="cpu",weights_only=True)
        completed=int(checkpoint["epoch"])+1
        del checkpoint
    remaining=args.max_epochs-completed
    if remaining<=0 or remaining*row["estimated_epoch_seconds"]>10*3600:
        raise ValueError("choose a positive cumulative target within the estimated 10h compute budget")
    print(OmegaConf.to_yaml(cfg,resolve=True),flush=True)
    run_generative_training(cfg)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--variant",choices=VARIANTS,required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--benchmark",type=Path)
    p.add_argument("--max-epochs",type=int,default=25)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    args.root=args.root.resolve()
    cfg,manifest,scalers=configuration(args.control.resolve(),args.root,args.variant)
    if args.benchmark is None:
        benchmark(args,cfg,manifest,scalers)
    else:
        limit = 300 if args.variant == "hybrid" else 250
        if not 5<=args.max_epochs<=limit or args.max_epochs%5:
            p.error(f"cumulative epoch target must be a multiple of 5, <={limit}")
        train(args,cfg)


if __name__=="__main__":
    main()
