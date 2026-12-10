"""Replay the completed A9 campaign and observe accepted Heun states.

Never changes the training checkpoint, source scaler, noise stream, or source
generation files. Diagnostics and compact diversity features are written to
a separate scratch campaign. Source revision 22cdfbe is deliberately pinned.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from graph_attention.evaluation.spectra_3d import infer_cartesian_grid_3d
from graph_attention.training.data_pipeline import GraphTaskCollator, task_batch_to_device
from graph_attention.training.model_factory import instantiate_controlled_model
from graph_attention.utils.provenance import collect_runtime_provenance
from scripts.cedar_resolution import MANIFEST_SHA, peak, sha256, write
from scripts.generative_checkpoint_io import _load_standardizers
from scripts.train_cedar_a9_mixed import ARMS, STRICT, strict_math
from scripts.verify_cedar_a9 import math_mode
from scripts.cedar_a9_trajectory_metrics import PeriodicDiagnostics, population, compare_to_reference

DEVICE=torch.device("cuda")
SOURCE_REV="22cdfbe9510de669873c132acc92b3c2d73c02cf"
STEPS=50
OBSERVATIONS=tuple(range(0,STEPS+1,5))
SEED=5678
PROTOCOL="cedar_a9_trajectory_v1"


def read(path):
    return json.loads(path.read_text())


def context(args):
    strict_math()
    run=args.campaign/"training"/args.arm
    cfg=OmegaConf.load(run/"resolved_config.yaml")
    signature=read(run/"run_manifest.json")
    runtime=collect_runtime_provenance()
    if (signature["protocol"]!="cedar_a9_mixed_core_v1" or signature["arm"]!=args.arm
            or signature["git"]["sha"]!=SOURCE_REV or signature["git"]["dirty"]
            or signature["resolutions"]!=list(ARMS[args.arm]) or signature["math"]!=STRICT
            or signature["dataset_manifest_sha256"]!=MANIFEST_SHA
            or signature["split_sha256"]!=sha256(args.campaign/"split_manifest.json")
            or signature["scaler_sha256"]!=sha256(run/"standardizers.pt")
            or Path(str(cfg.data.manifest_file)).resolve()!=args.manifest
            or sha256(args.manifest)!=MANIFEST_SHA):
        raise ValueError("source A9 campaign provenance mismatch")
    for name in ("model","task","geometry"):
        if OmegaConf.to_container(cfg[name],resolve=True)!=signature[name]:
            raise ValueError("source configuration differs: "+name)
    generation_dir=run/"generations"/f"e{args.epoch:04d}_n{args.side}"
    original=read(generation_dir/"metrics.json")
    old=original["signature"]
    checkpoint_path=run/f"epoch_{args.epoch:04d}.pt"
    split=read(run/"dataset_split_manifest.json")
    ids=tuple(split["validation_ids"])
    if (original["status"]!="complete" or len(original["samples"])!=22 or len(ids)!=22
            or old["arm"]!=args.arm or old["side"]!=args.side or old["epoch"]!=args.epoch
            or old["checkpoint_sha256"]!=sha256(checkpoint_path)
            or old["scaler_sha256"]!=signature["scaler_sha256"]
            or tuple(old["validation_ids"])!=ids
            or old["seed"]!=SEED or old["steps"]!=STEPS or old["solver"]!="heun"
            or old["math"]!=STRICT or old["runtime"]["git"]["sha"]!=SOURCE_REV):
        raise ValueError("original completed evaluation differs")
    for k in ("runtime","hardware"):
        if old["runtime"][k]!=runtime[k]:
            raise ValueError("replay runtime/hardware differs from source: "+k)
    if (set(ids)&set(split["train_ids"]) or split["test_ids"] or len(set(ids))!=22):
        raise ValueError("invalid reference split")
    scaler=_load_standardizers(run/"standardizers.pt")
    if tuple(scaler.train_sample_ids)!=tuple(split["train_ids"]):
        raise ValueError("source scaler population differs")
    task=instantiate(cfg.task)
    coarse=instantiate(cfg.data)
    if coarse.sample_ids!=tuple(split["sample_ids"]):
        raise ValueError("source parent inventory differs")
    collator32=GraphTaskCollator(task,coarse.field_catalog,cfg.geometry)
    probe=collator32([coarse[coarse.sample_ids.index(split["train_ids"][0])]])
    probe=task.make_model_probe(task.make_validation_problem(scaler.transform(probe)))
    model,initialization=instantiate_controlled_model(cfg.model,probe,seed=int(cfg.seed))
    checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=True)
    if (checkpoint["signature"]!=signature or checkpoint["completed_epochs"]!=args.epoch
            or checkpoint["initialization"]!=initialization or checkpoint["math"]!=STRICT):
        raise ValueError("source checkpoint provenance differs")
    model.load_state_dict(checkpoint["model_state_dict"],strict=True)
    del checkpoint,probe,coarse,collator32
    model=model.to(device=DEVICE,dtype=torch.float32).eval()
    if (model.modernization["rope_fraction"]!=1.
            or model.modernization["relative_bias_mode"]!="none"
            or model.use_absolute_coordinate_embedding or model.dropout!=0.
            or model.sparse_attention_backend!="torch_sparse_triton"):
        raise ValueError("unexpected source architecture")
    cfg.data.resolution=args.side
    ds=instantiate(cfg.data)
    if ds.sample_ids!=tuple(split["sample_ids"]):
        raise ValueError("resolution changed parent population")
    grid=infer_cartesian_grid_3d(ds.mesh.coords.numpy(),periodic_endpoint_mode="none")
    collator=GraphTaskCollator(task,ds.field_catalog,cfg.geometry)
    scaler=scaler.to(device=DEVICE,dtype=torch.float32)
    info=dict(protocol=PROTOCOL,source_campaign=str(args.campaign),
              source_revision=SOURCE_REV,source_checkpoint_sha256=old["checkpoint_sha256"],
              scaler_sha256=old["scaler_sha256"],dataset_manifest_sha256=MANIFEST_SHA,
              original_metrics_sha256=sha256(generation_dir/"metrics.json"),
              arm=args.arm,epoch=args.epoch,side=args.side,source_training_resolutions=list(ARMS[args.arm]),
              training_gpu_hours=old["training_gpu_hours"],validation_ids=list(ids),
              steps=STEPS,observation_steps=list(OBSERVATIONS),sampling_seed=SEED,solver="heun",
              source_distribution="original iid standardized Gaussian",math=STRICT,runtime=runtime)
    return model,task,ds,collator,scaler,grid,ids,generation_dir,original,info


def save_features(path, reference, trajectory):
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream,reference_lattice=reference["lattice"],reference_low=reference["low"],
                 lattice=np.stack([row["lattice"] for row in trajectory]),
                 low=np.stack([row["low"] for row in trajectory]))
    tmp.replace(path)


def load_sample(root,i,expected_id,source):
    path=root/f"sample_{i:03d}.json"
    npz=root/f"sample_{i:03d}.npz"
    row=read(path)
    if (row["generated_id"]!=f"gen_{i:06d}" or row["reference_id"]!=expected_id
            or row["source_field_sha256"]!=source["field_sha256"]
            or row["features_sha256"]!=sha256(npz)
            or row["observation_steps"]!=list(OBSERVATIONS)):
        raise ValueError("saved sample diagnostic provenance mismatch")
    with np.load(npz,allow_pickle=False) as data:
        ref=dict(lattice=data["reference_lattice"],low=data["reference_low"])
        feat=[dict(lattice=l,low=z) for l,z in zip(data["lattice"],data["low"],strict=True)]
    return row,ref,feat


def replay_error(new_field,previous,scaler):
    # Compare each channel in training-standardized units: dimensional
    # rhoE magnitude must not hide a momentum discrepancy.
    a=new_field.detach().cpu().double()
    b=previous.detach().cpu().double()
    if a.shape!=b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("nonfinite or mismatched replay endpoint")
    d=(a-b)/scaler.inputs.scale.detach().cpu().double()
    rms=d.square().mean(dim=0).sqrt()
    max_abs=d.abs().amax(dim=0)
    return dict(bitwise_equal=bool(torch.equal(a,b)),
                standardized_rms_by_channel=rms.tolist(),
                standardized_max_abs_by_channel=max_abs.tolist(),
                passed=bool((rms<=5e-4).all() and (max_abs<=1e-2).all()))


def run(args):
    root=args.out/f"{args.arm}_e{args.epoch:04d}_n{args.side}"
    root.mkdir(parents=True,exist_ok=True)
    path=root/"summary.json"
    try:
        model,task,ds,collator,scaler,grid,ids,generation_dir,original,info=context(args)
        diag=PeriodicDiagnostics(grid,float(ds.case.reference_scales["U_ref"].value),
                                 scaler.inputs.channel_names)
        if path.exists():
            previous=read(path)
            if previous.get("signature")!=info:
                raise ValueError("diagnostic resume signature changed")
            if previous["status"]=="complete":
                return
        report=dict(status="running",signature=info,grid=diag.metadata(),completed_samples=0,
                    replay_rms_tolerance=5e-4,replay_max_abs_tolerance=1e-2)
        write(path,report)
        rows,refs,features=[],[],[]
        for i,sid in enumerate(ids):
            source=original["samples"][i]
            key=f"gen_{i:06d}"
            if source["generated_id"]!=key or source["reference_id"]!=sid:
                raise ValueError("source sample order changed")
            j=ds.sample_ids.index(sid)
            if sha256(ds.files[j])!=ds.records[j]["sha256"]:
                raise ValueError("reference field changed: "+sid)
            old_file=generation_dir/source["field"]
            if sha256(old_file)!=source["field_sha256"]:
                raise ValueError("original generated field changed: "+key)
            if (root/f"sample_{i:03d}.json").exists():
                row,ref,feat=load_sample(root,i,sid,source)
            else:
                sample=ds[j]
                batch=task_batch_to_device(collator([sample]),device=DEVICE,dtype=torch.float32)
                scaled=scaler.transform(batch)
                reference,ref=diag.measure(batch.inputs.cpu().numpy())
                if not reference["valid"]:
                    raise ValueError("invalid physical reference")
                trajectory=[]
                feat=[]
                observation=[]
                mean=scaler.inputs.mean
                scale=scaler.inputs.scale

                def observe(step,state):
                    if step not in OBSERVATIONS:
                        return
                    start=time.perf_counter()
                    # Invert the same frozen affine map at every path point.
                    # Intermediate states are not assumed thermodynamic DNS.
                    field=(state*scale+mean).cpu()
                    measured,f=diag.measure(field.numpy())
                    trajectory.append(measured)
                    feat.append(f)
                    observation.append(dict(step=step,t=step/STEPS,
                                            diagnostic_seconds=time.perf_counter()-start))

                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(DEVICE)
                start=time.perf_counter()
                with torch.inference_mode():
                    gen=task.sample_standardized(model,scaled,steps=STEPS,method="flow_ode",
                        solver="heun",sampling_eps=0.,final_denoise=False,
                        sampling_seed=SEED,sampling_keys=(key,),step_observer=observe)
                    field=(gen*scale+mean).cpu()
                torch.cuda.synchronize()
                seconds=time.perf_counter()-start
                if tuple(r["step"] for r in observation)!=OBSERVATIONS:
                    raise ValueError("missing accepted ODE observations")
                old=torch.load(old_file,map_location="cpu",weights_only=True)
                if (old["generated_id"]!=key or old["resolution"]!=args.side
                        or tuple(old["channel_names"])!=diag.names or old["reference_pairing"]):
                    raise ValueError("original saved field semantics differ")
                error=replay_error(field,old["state_nondimensional"],scaler)
                # Independent endpoint spectrum/TKE check against archived
                # evaluator (same radial bins and physical conventions).
                for label,a,b in (("reference",reference,source["reference"]),
                                  ("generated",trajectory[-1],source["generated"])):
                    if a["valid"] and b["valid"]:
                        error[label+"_tke_relative"]=abs(a["tke_m2_s2"]-b["tke_m2_s2"])/max(b["tke_m2_s2"],1e-30)
                        ea=np.asarray(a["E_m3_per_s2"]); eb=np.asarray(b["E_m3_per_s2"])
                        error[label+"_spectrum_l1"]=float(np.abs(ea-eb).sum()/max(eb.sum(),1e-30))
                npz=root/f"sample_{i:03d}.npz"
                save_features(npz,ref,feat)
                row=dict(generated_id=key,reference_id=sid,source_field_sha256=source["field_sha256"],
                         features_sha256=sha256(npz),observation_steps=list(OBSERVATIONS),
                         reference=reference,trajectory=trajectory,observation=observation,
                         endpoint_replay=error,wall_seconds=seconds,**peak(DEVICE))
                write(root/f"sample_{i:03d}.json",row)
                del old,gen,field,scaled,batch,sample
            rows.append(row)
            refs.append(ref)
            features.append(feat)
            report["completed_samples"]=len(rows)
            write(path,report)
            print(f"{root.name} {i+1}/{len(ids)} endpoint_pass={row['endpoint_replay']['passed']}",flush=True)
        reference=population([r["reference"] for r in rows],refs,diag)
        times=[]
        for j,step in enumerate(OBSERVATIONS):
            generated=population([r["trajectory"][j] for r in rows],
                                 [f[j] for f in features],diag)
            times.append(dict(step=step,t=step/STEPS,generated=generated,
                              comparison=compare_to_reference(generated,reference)))
        all_passed=all(r["endpoint_replay"]["passed"] for r in rows)
        report.update(status="complete" if all_passed else "replay_mismatch",
                      reference=reference,trajectory=times,
                      endpoint_replay_passed=all_passed,
                      per_sample_wall_seconds=[r["wall_seconds"] for r in rows],
                      peak_allocated_gib=max(r["allocated_gib"] for r in rows),
                      peak_reserved_gib=max(r["reserved_gib"] for r in rows))
        if math_mode()!=STRICT:
            raise ValueError("replay arithmetic policy changed")
        write(path,report)
        if not all_passed:
            raise RuntimeError("replay endpoints differ; inspect summary before interpretation")
    except Exception as exc:
        # Keep a complete replay-mismatch report rather than discarding it.
        if path.exists():
            saved=read(path)
            if saved.get("status")!="replay_mismatch":
                saved.update(status="failed",error=repr(exc),traceback=traceback.format_exc())
                write(path,saved)
        else:
            write(root/"failure.json",dict(error=repr(exc),traceback=traceback.format_exc()))
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=tuple(ARMS),required=True)
    p.add_argument("--side",type=int,choices=(32,64,128),required=True)
    p.add_argument("--epoch",type=int,choices=(450,500),required=True)
    args=p.parse_args()
    args.campaign,args.manifest,args.out=(p.resolve() for p in (args.campaign,args.manifest,args.out))
    if args.epoch==450 and args.arm!="r3":
        raise ValueError("E450 checkpoint control restricted to R3")
    run(args)


if __name__=="__main__":
    main()
