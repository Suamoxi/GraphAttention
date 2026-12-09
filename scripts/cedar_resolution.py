"""Qualify Re94 CEDAR data/geometry and the unchanged A9 architecture."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from graph_attention.data.cedar import CEDARMultiresolutionDataset, sha256
from graph_attention.data.splits import load_explicit_split_manifest
from graph_attention.geometry.relative import periodic_length_from_mesh_metadata
from graph_attention.training import fit_train_standardizers
from graph_attention.training.data_pipeline import GraphTaskCollator, task_batch_to_device
from graph_attention.training.model_factory import instantiate_controlled_model
from graph_attention.utils.provenance import collect_runtime_provenance
from scripts.dinat_modern_campaign import reference, model_config
from scripts.train_generative import _forward_model, run_generative_training

MANIFEST_SHA = "49d479e33c13c1ee22cdbff279a1b58cac800ce47fa4eb97bd2038f1012fc4cb"
REFERENCE = Path("/scratch/coop/theret/GraphAttention_runs/m49/training/m49_dinat_periodic_relative_fp32_h128_l10_h4_b8_a2_seed42_blocked50")


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def revision():
    git = collect_runtime_provenance()["git"]
    if git["branch"] != "m49-cedar-resolution" or git["dirty"] is not False or not git["sha"]:
        raise ValueError("use clean m49-cedar-resolution checkout")
    return git


def data_cfg(manifest, side):
    return OmegaConf.create(dict(
        _target_="graph_attention.data.cedar.CEDARMultiresolutionDataset",
        manifest_file=str(manifest.resolve()), manifest_sha256=MANIFEST_SHA,
        resolution=side))


def preflight(args):
    git = revision()
    ds = instantiate(data_cfg(args.manifest,32))
    ds.verify_files()
    split_file = args.out/"split_manifest.json"
    if split_file.exists() or (args.out/"preflight.json").exists():
        raise FileExistsError("preflight outputs already exist")
    payload = {k+"_ids": v for k,v in ds.split_ids.items()}
    payload["test_ids"] = []
    write(split_file, payload)
    split, excluded = load_explicit_split_manifest(
        split_file, ds.sample_ids, ds.sample_ids, allow_empty_test=True)
    write(args.out/"preflight.json", dict(status="passed", git=git,
        dataset_manifest=str(ds.manifest_file), dataset_manifest_sha256=MANIFEST_SHA,
        split_sha256=sha256(split_file), verified_files=len(ds),
        counts=dict(train=len(split.train_ids),validation=len(split.validation_ids),
                    excluded=len(excluded),test=0)))
    print("CEDAR_PREFLIGHT_PASSED",flush=True)


def checked(args):
    git = revision()
    receipt = json.loads((args.out/"preflight.json").read_text())
    split_file = args.out/"split_manifest.json"
    if (receipt["status"] != "passed" or receipt["git"] != git
            or receipt["dataset_manifest"] != str(args.manifest.resolve())
            or receipt["dataset_manifest_sha256"] != MANIFEST_SHA
            or receipt["split_sha256"] != sha256(split_file)):
        raise ValueError("preflight does not match the dataset/revision")
    cfg, _, _, refs = reference(REFERENCE)
    model = model_config(cfg, "a9")
    # The uncheckpointed 128^3 qualification exhausted the GH200 memory.
    # Retain the original execution policy at 32^3 and 64^3. Use the same
    # resolution-specific policy in qualification and production training.
    model.activation_checkpointing = args.side == 128
    cfg.model = model
    cfg.data = data_cfg(args.manifest,args.side)
    ds = instantiate(cfg.data)
    split, excluded = load_explicit_split_manifest(
        split_file, ds.sample_ids, ds.sample_ids, allow_empty_test=True)
    if (list(split.train_ids) != ds.split_ids["train"]
            or list(split.validation_ids) != ds.split_ids["validation"]
            or list(excluded) != ds.split_ids["excluded"] or split.test_ids):
        raise ValueError("split membership changed")
    return cfg, ds, split, git, refs


def peak(device):
    return dict(allocated_gib=torch.cuda.max_memory_allocated(device)/1024**3,
                reserved_gib=torch.cuda.max_memory_reserved(device)/1024**3)


def qualify(args):
    cfg, ds, split, git, refs = checked(args)
    report_path = args.out/f"qualification_n{args.side}.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    report = dict(status="running", stage="data", git=git,
                  manifest_sha256=MANIFEST_SHA, split_sha256=sha256(args.out/"split_manifest.json"),
                  reference_sha256=refs, resolution=args.side, microbatch=1,
                  activation_checkpointing=bool(cfg.model.activation_checkpointing),
                  runtime=collect_runtime_provenance())
    write(report_path, report)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA qualification required")
        device = torch.device("cuda")
        total = torch.cuda.get_device_properties(device).total_memory/1024**3
        report.update(gpu_total_gib=total, gate=dict(allocated_fraction=.85,reserved_fraction=.90))
        task = instantiate(cfg.task)
        by_id = dict(zip(ds.sample_ids,range(len(ds)),strict=True))
        start = time.perf_counter()
        scaler = fit_train_standardizers(task, (ds[by_id[sid]] for sid in split.train_ids),
                                         ds.field_catalog, split)
        report["scaler_fit_seconds"] = time.perf_counter()-start
        report["scaler_train_ids"] = list(scaler.train_sample_ids)
        report["scaler_mean"] = scaler.inputs.mean.tolist()
        report["scaler_scale"] = scaler.inputs.scale.tolist()
        collator = GraphTaskCollator(task,ds.field_catalog,cfg.geometry)
        start = time.perf_counter()
        host = collator([ds[by_id[split.train_ids[0]]]])
        n = args.side**3
        if (host.inputs.shape != (n,5) or host.edge_index.shape != (2,6*n)
                or host.attention_edge_indices["dilated"].shape != (2,18*n)
                or periodic_length_from_mesh_metadata(host.source.mesh_metadata) != 1.):
            raise ValueError("incorrect CEDAR graph/task contract")
        report.update(host_setup_seconds=time.perf_counter()-start, nodes=n,
                      local_edges=6*n, exact_two_hop_edges=18*n, nondimensional_period=1.)
        report["stage"]="device"
        write(report_path,report)
        batch = task_batch_to_device(host,device=device,dtype=torch.float32)
        scale = scaler.to(device=device,dtype=torch.float32)
        scaled = scale.transform(batch)
        problem = task.make_validation_problem(scaled)
        model, meta = instantiate_controlled_model(cfg.model,task.make_model_probe(problem),seed=int(cfg.seed))
        model = model.to(device=device,dtype=torch.float32)
        if bool(model.activation_checkpointing) != report["activation_checkpointing"]:
            raise ValueError("model checkpointing differs from qualification policy")
        report.update(parameters=sum(p.numel() for p in model.parameters()), initialization=meta)
        report["stage"]="forward"
        write(report_path,report)
        def timed_forward():
            torch.cuda.synchronize()
            t = time.perf_counter()
            y = _forward_model(model,problem)
            torch.cuda.synchronize()
            if y.shape != problem.targets.shape or not torch.isfinite(y).all():
                raise ValueError("nonfinite or malformed forward")
            return time.perf_counter()-t
        def safe(m):
            return m["allocated_gib"] <= .85*total and m["reserved_gib"] <= .90*total
        model.eval()
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            times = [timed_forward(),timed_forward()]
        m = peak(device)
        report["forward"] = dict(status="ok" if safe(m) else "unsafe",
                                 seconds=times, **m)
        report["stage"]="train"
        write(report_path,report)
        if not safe(m):
            report["training"] = dict(status="not_attempted",reason="forward memory gate failed")
        else:
            model.train()
            optimizer = instantiate(cfg.optimizer,params=model.parameters())
            torch.cuda.reset_peak_memory_stats(device)
            timings=[]
            losses=[]
            rng = torch.Generator(device=device).manual_seed(int(cfg.seed)+1000)
            try:
                for _ in range(2):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    optimizer.zero_grad(set_to_none=True)
                    pr = task.make_training_problem(scaled,generator=rng)
                    value = task.training_loss(_forward_model(model,pr),pr).loss_sum
                    if not torch.isfinite(value):
                        raise ValueError("nonfinite training loss")
                    value.backward()
                    optimizer.step()
                    torch.cuda.synchronize()
                    timings.append(time.perf_counter()-t)
                    losses.append(float(value.detach()))
                m = peak(device)
                report["training"] = dict(status="ok" if safe(m) else "unsafe",
                                          seconds=timings,losses=losses,**m)
            except torch.cuda.OutOfMemoryError as exc:
                report["training"] = dict(status="cuda_oom",error=str(exc),**peak(device))
        report.update(status="complete",stage="done")
    except torch.cuda.OutOfMemoryError as exc:
        report.update(status="cuda_oom",error=str(exc))
    except Exception as exc:
        report.update(status="failed",error=repr(exc))
        raise
    finally:
        write(report_path,report)
    print(json.dumps(report,indent=2),flush=True)


def train(args):
    cfg, ds, split, git, refs = checked(args)
    row = json.loads((args.out/f"qualification_n{args.side}.json").read_text())
    if (row["status"] != "complete" or row["git"] != git
            or row["manifest_sha256"] != MANIFEST_SHA
            or row["split_sha256"] != sha256(args.out/"split_manifest.json")
            or row["reference_sha256"] != refs
            or row["runtime"] != collect_runtime_provenance()
            or row["resolution"] != args.side or row["microbatch"] != 1
            or row["activation_checkpointing"] != bool(cfg.model.activation_checkpointing)
            or row["training"]["status"] != "ok"):
        raise ValueError("training requires matching successful real-mesh memory qualification")
    if args.epochs < 25 or args.epochs % 25 or not 1 <= args.accumulation <= 30:
        raise ValueError("epochs must be a positive multiple of 25; accumulation in [1,30]")
    suffix = "_actrue" if cfg.model.activation_checkpointing else ""
    cfg.run_name = f"cedar_re94_a9_n{args.side}_b1_a{args.accumulation}_seed42{suffix}"
    cfg.generative.output_root = str(args.out/"training")
    cfg.generative.split_manifest_file = str(args.out/"split_manifest.json")
    cfg.generative.group_metadata_key = "parent_id"
    cfg.generative.allow_empty_test = True
    cfg.generative.evaluate_test = False
    cfg.generative.batch_size = 1
    cfg.generative.gradient_accumulation_steps = args.accumulation
    cfg.generative.num_workers = 0
    cfg.generative.max_epochs = args.epochs
    cfg.generative.checkpoint_every = 25
    cfg.generative.resume = False
    cfg.generative.strict_resume = True
    # Never inherit normalization fitted to the M49 LES population.
    for key in ("frozen_standardizers_file","frozen_standardizers_sha256"):
        if key in cfg.generative:
            del cfg.generative[key]
    run_generative_training(cfg)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command",required=True)
    for command in ("preflight","qualify","train"):
        q = sub.add_parser(command)
        q.add_argument("--manifest",type=Path,required=True)
        q.add_argument("--out",type=Path,required=True)
        if command != "preflight":
            q.add_argument("--side",type=int,choices=(32,64,128),required=True)
        if command == "train":
            q.add_argument("--epochs",type=int,required=True)
            q.add_argument("--accumulation",type=int,required=True)
    a = p.parse_args()
    a.manifest,a.out = a.manifest.resolve(),a.out.resolve()
    {"preflight":preflight,"qualify":qualify,"train":train}[a.command](a)


if __name__ == "__main__":
    main()
