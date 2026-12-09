"""Strict-FP32 CEDAR A9: balanced parent exposures, supervised core/halo training.

The CEDAR dataset, original A9 model, scaler, FM path, halo builder and
physical spectrum implementation are reused. Only training orchestration differs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from graph_attention.evaluation.spectra_3d import (
    infer_cartesian_grid_3d, sample_velocity_energy_spectra_3d,
)
from graph_attention.geometry.relative import periodic_length_from_mesh_metadata
from graph_attention.training import fit_train_standardizers
from graph_attention.training.data_pipeline import GraphTaskCollator, task_batch_to_device
from graph_attention.training.model_factory import instantiate_controlled_model
from graph_attention.utils.provenance import collect_runtime_provenance
from scripts.cedar_resolution import MANIFEST_SHA, checked, data_cfg, peak, sha256, write
from scripts.generative_checkpoint_io import _atomic_torch_save, _load_standardizers
from scripts.m47_12_partition import PatchPlanner, core_loss, random_origin
from scripts.train_generative import _forward_model, _write_dataset_artifacts
from scripts.verify_cedar_a9 import math_mode

ARMS = {"r1": (32,), "r2": (32,64), "r3": (32,64,128)}
CORE, HALO, ACCUMULATION, EPOCHS = 32, 15, 6, 500
SEED, SAMPLE_SEED = 42, 5678
DEVICE = torch.device("cuda")
PROTOCOL = "cedar_a9_mixed_core_v1"
STRICT = {"precision":"highest", "tf32_matmul":False, "tf32_cudnn":False}
VERIFIED_REVISION = "52a689a101f554fca2b92b93ebf1a8d3a3cc6e86"
# SHA256 of the actual 2026-12-09 strict-FP32 verification archive members.
EVIDENCE = {
    "preflight.json":"ad60cd790a8e6e0ebee767f9e82118d274f052d35534865aed62acb47e6cad4b",
    "a9_original_tests.txt":"b1122279c8bdd1279e0a3914bb604beb6b0a793119c20c20147105a9fda40766",
    "a9_backend.json":"0407fb1605b1ecfe003b9c1e2f57dbc206fb3ebf19563713a790be4d3ba1be74",
    "a9_partition_n64.json":"6616d6fa172e09b177f7d546ef2b006c6c26a5143ee64f17058e66d9782826ea",
    "a9_partition_n128.json":"d0678b9addfc343c4bc0747e6f41ece72d4899bc52977d49ecb3c118e45e0e90",
}


def strict_math():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if math_mode() != STRICT or not torch.cuda.is_available():
        raise RuntimeError("verified strict FP32 CUDA arithmetic required")


def key_seed(*parts):
    return int.from_bytes(hashlib.blake2b(
        "/".join(map(str,parts)).encode(),digest_size=8).digest(),"little") % (2**63)


def schedule(ids, arm, epoch):
    """One exposure per parent; exact balance per update and per epoch.

    A fixed shuffled partition of the parent IDs is cyclically assigned to
    resolutions. Each parent visits every training resolution once per cycle.
    Order within each resolution is independently shuffled at each epoch.
    """
    sides = ARMS[arm]
    parents = sorted(ids)
    if len(parents)!=30 or len(set(parents))!=30 or epoch<0:
        raise ValueError("expected 30 distinct frozen training parent IDs")
    random.Random(SEED).shuffle(parents)
    groups = {n:[] for n in sides}
    for i,sid in enumerate(parents):
        groups[sides[(i+epoch)%len(sides)]].append(sid)
    for n,group in groups.items():
        random.Random(key_seed(SEED,epoch,n,"order")).shuffle(group)
    order = [(n,sid) for block in zip(*(groups[n] for n in sides),strict=True)
             for n,sid in zip(sides,block,strict=True)]
    assert len(order)==30 and len({sid for _,sid in order})==30
    return order


def read(path):
    return json.loads(path.read_text())


def verified_evidence(args,cfg,refs):
    root = args.out/"evidence"
    for name,digest in EVIDENCE.items():
        if sha256(root/name)!=digest:
            raise ValueError("verification evidence hash differs: "+name)
    pre = read(root/"preflight.json")
    if (pre["dataset_manifest_sha256"]!=MANIFEST_SHA
            or pre["split_sha256"]!=sha256(args.out/"split_manifest.json")
            or pre["git"]["sha"]!=VERIFIED_REVISION):
        raise ValueError("verification dataset/split/revision differs")
    expected = OmegaConf.to_container(cfg.model,resolve=True)
    for name in ("a9_backend.json","a9_partition_n64.json","a9_partition_n128.json"):
        row = read(root/name)
        result = row["results"]["tf32_disabled"]
        previous_model = dict(row["model"])
        previous_model["activation_checkpointing"] = False
        if (row["git"]["sha"]!=VERIFIED_REVISION or row["git"]["dirty"]
                or row["reference_sha256"]!=refs or previous_model!=expected
                or result["math"]!=STRICT or result["passed"] is not True
                or not all(case["passed"] for case in result["cases"])):
            raise ValueError("missing matching strict numerical qualification: "+name)


class Campaign:
    def __init__(self,args):
        strict_math()
        args.side=32
        self.args=args
        self.cfg,self.coarse,self.split,self.git,self.refs=checked(args)
        self.cfg.model.activation_checkpointing=False
        verified_evidence(args,self.cfg,self.refs)
        self.runtime=collect_runtime_provenance()
        self.task=instantiate(self.cfg.task)
        self.datasets={32:self.coarse}
        self.collators={}
        self.planner=None
        self.standardizers=None
        self.scaler=None
        self.common=args.out/"common"

    def dataset(self,side):
        if side not in self.datasets:
            ds=instantiate(data_cfg(self.args.manifest,side))
            if ds.sample_ids!=self.coarse.sample_ids or ds.split_ids!=self.coarse.split_ids:
                raise ValueError("resolution changed the physical-parent population")
            self.datasets[side]=ds
        return self.datasets[side]

    def sample(self,side,sid):
        ds=self.dataset(side)
        return ds[ds.sample_ids.index(sid)]

    def prepare(self,side,sid,*,full):
        ds=self.dataset(side)
        sample=self.sample(side,sid)
        if full:
            if side not in self.collators:
                self.collators[side]=GraphTaskCollator(self.task,ds.field_catalog,self.cfg.geometry)
            host=self.collators[side]([sample])
        else:
            # The full FM path still exists on every parent node. Only the
            # model graph is restricted; there is no need to materialize
            # unused full-parent attention edges during crop supervision.
            host=self.task.pack_and_prepare([sample],ds.field_catalog)
            if host.edge_index.numel():
                raise ValueError("unexpected full graph in partition preparation")
        batch=task_batch_to_device(host,device=DEVICE,dtype=torch.float32)
        if (batch.num_graphs!=1 or batch.inputs.shape!=(side**3,5)
                or periodic_length_from_mesh_metadata(batch.source.mesh_metadata)!=1.):
            raise ValueError("unexpected CEDAR parent problem")
        return sample.mesh,batch,self.scaler.transform(batch)

    def set_scaler(self,standardizers):
        if tuple(standardizers.train_sample_ids)!=tuple(self.split.train_ids):
            raise ValueError("scaler population differs")
        if (standardizers.inputs.channel_names!=standardizers.targets.channel_names
                or not torch.equal(standardizers.inputs.mean,standardizers.targets.mean)
                or not torch.equal(standardizers.inputs.scale,standardizers.targets.scale)):
            raise ValueError("FM requires one common state scaler")
        self.standardizers=standardizers
        self.scaler=standardizers.to(device=DEVICE,dtype=torch.float32)

    def fit_scaler(self):
        ds=self.coarse
        self.set_scaler(fit_train_standardizers(
            self.task,(self.sample(32,s) for s in self.split.train_ids),
            ds.field_catalog,self.split))

    def make_model(self):
        _,_,batch=self.prepare(32,self.split.train_ids[0],full=True)
        probe=self.task.make_model_probe(self.task.make_validation_problem(batch))
        model,initialization=instantiate_controlled_model(self.cfg.model,probe,seed=SEED)
        model=model.to(device=DEVICE,dtype=torch.float32)
        radius=sum(model.attention_hop_schedule[i%len(model.attention_hop_schedule)]
                   for i in range(len(model.blocks)))
        if (len(model.blocks)!=10 or radius!=HALO or model.hidden_dim!=128
                or model.modernization["rope_fraction"]!=1.
                or model.modernization["relative_bias_mode"]!="none"
                or model.use_absolute_coordinate_embedding or model.dropout!=0.
                or model.activation_checkpointing
                or model.sparse_attention_backend!="torch_sparse_triton"):
            raise ValueError("A9 architecture changed")
        return model,initialization

    def loss(self,model,side,sid,epoch):
        mesh,_,scaled=self.prepare(side,sid,full=side==32)
        # Sample-keyed full-parent FM randomness, independent of resolution
        # scheduling and restart boundaries. This does NOT couple the Gaussian
        # source distributions across spatial discretizations.
        rng=torch.Generator(device=DEVICE).manual_seed(key_seed(SEED,"fm",epoch,sid))
        problem=self.task.make_training_problem(scaled,generator=rng)
        if side==32:
            return self.task.training_loss(_forward_model(model,problem),problem).mean
        if self.planner is None:
            self.planner=PatchPlanner(DEVICE,core=CORE,halo=HALO)
        ids=self.planner.ids(mesh,side,random_origin(side,epoch,sid))
        pred=self.planner.forward(model,problem,ids)[self.planner.local_core]
        return core_loss(pred,problem,ids[self.planner.local_core])

    @torch.no_grad()
    def validation(self,model):
        # Common full 32^3 validation every epoch. High-resolution full-domain
        # ODE evaluations are separate and never use this loss for selection.
        model.eval()
        values=[]
        for sid in self.split.validation_ids:
            _,_,batch=self.prepare(32,sid,full=True)
            pr=self.task.make_validation_problem(batch)
            values.append(float(self.task.training_loss(_forward_model(model,pr),pr).mean))
        if not all(math.isfinite(x) for x in values):
            raise ValueError("nonfinite validation loss")
        return sum(values)/len(values)

    def window(self,model,optimizer,items,epoch,measure=False):
        if len(items)!=ACCUMULATION:
            raise ValueError("incomplete effective batch")
        optimizer.zero_grad(set_to_none=True)
        rows=[]
        for side,sid in items:
            if measure:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(DEVICE)
            start=time.perf_counter()
            loss=self.loss(model,side,sid,epoch)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite FM loss: "+sid)
            (loss/len(items)).backward()
            value=float(loss.detach())
            del loss
            if measure:
                torch.cuda.synchronize()
                rows.append(dict(side=side,sample_id=sid,loss=value,
                                 seconds=time.perf_counter()-start,**peak(DEVICE)))
            else:
                rows.append(dict(side=side,loss=value))
        # Keep the original optimizer and LR. No gradient clipping or AMP.
        if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise ValueError("nonfinite parameter gradient")
        optimizer.step()
        if measure:
            torch.cuda.synchronize()
        return rows

    def signature(self,arm):
        return dict(protocol=PROTOCOL,arm=arm,resolutions=list(ARMS[arm]),
                    core=CORE,halo=HALO,seed=SEED,accumulation=ACCUMULATION,
                    model=OmegaConf.to_container(self.cfg.model,resolve=True),
                    task=OmegaConf.to_container(self.cfg.task,resolve=True),
                    optimizer=OmegaConf.to_container(self.cfg.optimizer,resolve=True),
                    geometry=OmegaConf.to_container(self.cfg.geometry,resolve=True),
                    git=self.git,reference_sha256=self.refs,math=STRICT,
                    dataset_manifest_sha256=MANIFEST_SHA,
                    split_sha256=sha256(self.args.out/"split_manifest.json"),
                    scaler_sha256=sha256(self.common/"standardizers.pt"))

    def require_qualification(self):
        row=read(self.args.out/"mixed_qualification.json")
        if (row["status"]!="passed" or row["runtime"]!=self.runtime
                or row["signature"]!=self.signature("r3")
                or row["math"]!=STRICT):
            raise ValueError("mixed training memory/runtime qualification does not match")
        self.set_scaler(_load_standardizers(self.common/"standardizers.pt"))
        return row

    def run_dir(self,arm):
        return self.args.out/"training"/arm


def qualify(c):
    path=c.args.out/"mixed_qualification.json"
    if path.exists() or c.common.exists():
        raise FileExistsError("qualification output already exists")
    report=dict(protocol=PROTOCOL,status="running",runtime=c.runtime,math=STRICT)
    write(path,report)
    try:
        c.fit_scaler()
        c.common.mkdir()
        _write_dataset_artifacts(c.common,dataset=c.coarse,
            sample_ids=c.coarse.sample_ids,group_ids=c.coarse.sample_ids,group_key="parent_id",
            split=c.split,runtime_provenance=c.runtime,standardizers=c.standardizers,
            excluded_ids=tuple(c.coarse.split_ids["excluded"]),
            explicit_split_file=str(c.args.out/"split_manifest.json"))
        report["signature"]=c.signature("r3")
        model,initialization=c.make_model()
        optimizer=instantiate(c.cfg.optimizer,params=model.parameters())
        model.train()
        order=schedule(c.split.train_ids,"r3",0)
        total=torch.cuda.get_device_properties(DEVICE).total_memory/2**30
        report.update(gpu_total_gib=total,initialization=initialization,
                      parameters=sum(p.numel() for p in model.parameters()),windows=[])
        for start in (0,ACCUMULATION):
            rows=c.window(model,optimizer,order[start:start+ACCUMULATION],0,measure=True)
            report["windows"].append(dict(samples=rows,optimizer_peak=peak(DEVICE)))
            write(path,report)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(DEVICE)
        start=time.perf_counter()
        loss=c.validation(model)
        torch.cuda.synchronize()
        report["validation"]=dict(loss=loss,seconds=time.perf_counter()-start,**peak(DEVICE))
        memories=[r for w in report["windows"] for r in w["samples"]]
        memories += [w["optimizer_peak"] for w in report["windows"]]+[report["validation"]]
        report["peak_allocated_gib"]=max(r["allocated_gib"] for r in memories)
        report["peak_reserved_gib"]=max(r["reserved_gib"] for r in memories)
        report["status"]="passed" if (report["peak_allocated_gib"]<=.85*total
                                     and report["peak_reserved_gib"]<=.90*total
                                     and math_mode()==STRICT) else "unsafe"
        write(path,report)
    except Exception as exc:
        report.update(status="failed",error=repr(exc))
        write(path,report)
        raise
    if report["status"]!="passed":
        raise RuntimeError("mixed-resolution memory gate failed")
    print("CEDAR_A9_MIXED_QUALIFIED",flush=True)


def save_history(path,history):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    tmp.replace(path)


def train(c,arm,target):
    if target not in (100,200,300,400,500):
        raise ValueError("train in 100-epoch stages")
    c.require_qualification()
    signature=c.signature(arm)
    run=c.run_dir(arm)
    model,initialization=c.make_model()
    optimizer=instantiate(c.cfg.optimizer,params=model.parameters())
    history=[]
    last=run/"last.pt"
    if run.exists():
        if read(run/"run_manifest.json")!=signature or not last.is_file():
            raise ValueError("incompatible/incomplete existing run; do not overwrite")
        if sha256(run/"standardizers.pt")!=signature["scaler_sha256"]:
            raise ValueError("saved scaler changed")
        checkpoint=torch.load(last,map_location="cpu",weights_only=True)
        if checkpoint["signature"]!=signature or checkpoint["initialization"]!=initialization:
            raise ValueError("checkpoint provenance changed")
        model.load_state_dict(checkpoint["model_state_dict"],strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        history=checkpoint["history"]
        if len(history)!=checkpoint["epoch"]+1 or len(history)>target:
            raise ValueError("checkpoint epoch/history mismatch")
        if len(history)%25==0 and len(history)>0:
            milestone=run/f"epoch_{len(history):04d}.pt"
            if not milestone.exists():
                _atomic_torch_save(checkpoint,milestone)
        del checkpoint
    else:
        if target!=100:
            raise ValueError("initial stage must target epoch 100")
        run.mkdir(parents=True)
        write(run/"run_manifest.json",signature)
        cfg=OmegaConf.create(OmegaConf.to_container(c.cfg,resolve=True))
        cfg.run_name=f"cedar_re94_a9_{arm}_strict_fp32"
        cfg.cedar_mixed=dict(resolutions=list(ARMS[arm]),core=CORE,halo=HALO,
                             scaler_resolution=32,math=STRICT)
        cfg.generative.output_root=str(run.parent)
        cfg.generative.split_manifest_file=str(c.args.out/"split_manifest.json")
        cfg.generative.group_metadata_key="parent_id"
        cfg.generative.allow_empty_test=True
        cfg.generative.evaluate_test=False
        cfg.generative.batch_size=1
        cfg.generative.gradient_accumulation_steps=ACCUMULATION
        cfg.generative.max_epochs=EPOCHS
        cfg.generative.num_workers=0
        cfg.generative.checkpoint_every=25
        cfg.generative.resume=False
        cfg.generative.strict_resume=True
        cfg.generative.frozen_standardizers_file=str(c.common/"standardizers.pt")
        cfg.generative.frozen_standardizers_sha256=signature["scaler_sha256"]
        OmegaConf.save(cfg,run/"resolved_config.yaml",resolve=True)
        for name in ("standardizers.pt","dataset_split_manifest.json"):
            shutil.copy2(c.common/name,run/name)
    # A previous stage can have completed even if its final bookkeeping was
    # interrupted. Numbered milestones are immutable and reconstructed only
    # from an exact matching last checkpoint.
    start_epoch=len(history)
    for epoch in range(start_epoch,target):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(DEVICE)
        start=time.perf_counter()
        model.train()
        rows=[]
        order=schedule(c.split.train_ids,arm,epoch)
        for j in range(0,len(order),ACCUMULATION):
            rows.extend(c.window(model,optimizer,order[j:j+ACCUMULATION],epoch))
        train_seconds=time.perf_counter()-start
        val=c.validation(model)
        torch.cuda.synchronize()
        row=dict(epoch=epoch,completed_epochs=epoch+1,
                 train_flow_velocity_mse=sum(r["loss"] for r in rows)/len(rows),
                 validation_flow_velocity_mse=val,train_seconds=train_seconds,
                 epoch_compute_seconds=time.perf_counter()-start,
                 **peak(DEVICE))
        for side in (32,64,128):
            losses=[r["loss"] for r in rows if r["side"]==side]
            row[f"count_n{side}"]=len(losses)
            row[f"train_n{side}"]=sum(losses)/len(losses) if losses else None
        history.append(row)
        if math_mode()!=STRICT:
            raise RuntimeError("arithmetic policy changed during training")
        if not math.isfinite(row["train_flow_velocity_mse"]):
            raise ValueError("nonfinite epoch loss")
        checkpoint=dict(epoch=epoch,completed_epochs=epoch+1,
                        model_class=type(model).__name__,model_state_dict=model.state_dict(),
                        optimizer_state_dict=optimizer.state_dict(),initialization=initialization,
                        signature=signature,runtime_provenance=c.runtime,
                        validation_flow_velocity_mse=val,history=history,
                        random_stream="stateless parent/epoch keyed",math=STRICT)
        _atomic_torch_save(checkpoint,last)
        if (epoch+1)%25==0:
            milestone=run/f"epoch_{epoch+1:04d}.pt"
            if milestone.exists():
                raise FileExistsError(milestone)
            _atomic_torch_save(checkpoint,milestone)
        save_history(run/"history.csv",history)
        print(f"{arm} epoch={epoch+1:04d} train={row['train_flow_velocity_mse']:.8e} "
              f"val32={val:.8e} seconds={row['epoch_compute_seconds']:.2f}",flush=True)
    if history:
        save_history(run/"history.csv",history)
    write(run/"summary.json",dict(protocol=PROTOCOL,arm=arm,status="complete" if target==EPOCHS else "stage_complete",
         completed_epochs=len(history),training_resolutions=list(ARMS[arm]),
         validation_resolution=32,train_parents=30,validation_parents=22,
         optimizer_updates=len(history)*5,parameters=sum(p.numel() for p in model.parameters()),
         training_gpu_hours=sum(r["epoch_compute_seconds"] for r in history)/3600.,
         peak_allocated_gib=max(r["allocated_gib"] for r in history),
         peak_reserved_gib=max(r["reserved_gib"] for r in history),math=STRICT))


def physical_metrics(state,names,grid,u_ref):
    values=np.asarray(state,dtype=np.float64)
    index={name.split(".",1)[0]:i for i,name in enumerate(names)}
    rho=values[:,index["rho"]]
    invalid=(~np.isfinite(values).all(axis=1)) | (rho<=0.)
    row=dict(invalid_nodes=int(invalid.sum()),nodes=len(rho))
    if invalid.any():
        return dict(**row,valid=False)
    velocity=values[:,[index["rhou"],index["rhov"],index["rhow"]]]/rho[:,None]*u_ref
    fluctuations=velocity-velocity.mean(axis=0)
    tke=float(.5*np.mean(np.sum(fluctuations**2,axis=1)))
    k,energy=sample_velocity_energy_spectra_3d(
        values[None],grid,tuple(names),num_k_bins=grid.shape[0]//2-1)
    return dict(**row,valid=True,tke_m2_s2=tke,
                k_rad_per_m=k.tolist(),E_m3_per_s2=(energy[0]*u_ref**2).tolist())


def population_metrics(rows):
    valid=[r for r in rows if r["valid"]]
    result=dict(samples=len(rows),valid_samples=len(valid),
                invalid_node_fraction=sum(r["invalid_nodes"] for r in rows)/sum(r["nodes"] for r in rows))
    if not valid:
        return result
    k=valid[0]["k_rad_per_m"]
    if any(r["k_rad_per_m"]!=k for r in valid):
        raise ValueError("inconsistent spectra bins")
    energies=np.asarray([r["E_m3_per_s2"] for r in valid])
    tke=np.asarray([r["tke_m2_s2"] for r in valid])
    return dict(**result,k_rad_per_m=k,E_m3_per_s2=energies.mean(axis=0).tolist(),
                E_std_m3_per_s2=energies.std(axis=0).tolist(),
                tke_mean_m2_s2=float(tke.mean()),tke_std_m2_s2=float(tke.std()))


def evaluate(c,arm,side,epoch):
    if side not in (32,64,128) or epoch not in range(50,EPOCHS+1,50):
        raise ValueError("invalid generation request")
    c.require_qualification()
    run=c.run_dir(arm)
    if read(run/"run_manifest.json")!=c.signature(arm):
        raise ValueError("source training manifest mismatch")
    checkpoint_path=run/f"epoch_{epoch:04d}.pt"
    checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=True)
    if checkpoint["signature"]!=c.signature(arm) or checkpoint["completed_epochs"]!=epoch:
        raise ValueError("source checkpoint mismatch")
    model,_=c.make_model()
    model.load_state_dict(checkpoint["model_state_dict"],strict=True)
    train_gpu_hours=sum(r["epoch_compute_seconds"] for r in checkpoint["history"])/3600.
    del checkpoint
    model.eval()
    ds=c.dataset(side)
    grid=infer_cartesian_grid_3d(ds.mesh.coords.numpy(),periodic_endpoint_mode="none")
    u_ref=float(ds.case.reference_scales["U_ref"].value)
    if grid.shape!=(side,)*3:
        raise ValueError("invalid evaluation grid")
    out=run/"generations"/f"e{epoch:04d}_n{side}"
    path=out/"metrics.json"
    signature=dict(protocol=PROTOCOL,arm=arm,epoch=epoch,side=side,
                   train_resolutions=list(ARMS[arm]),zero_shot_resolution=side not in ARMS[arm],
                   checkpoint_sha256=sha256(checkpoint_path),scaler_sha256=c.signature(arm)["scaler_sha256"],
                   validation_ids=list(c.split.validation_ids),runtime=c.runtime,
                   training_gpu_hours=train_gpu_hours,seed=SAMPLE_SEED,steps=50,solver="heun",math=STRICT)
    if path.exists():
        report=read(path)
        if report["signature"]!=signature:
            raise ValueError("generation resume signature changed")
        for r in report["samples"]:
            if sha256(out/r["field"])!=r["field_sha256"]:
                raise ValueError("previous generated field hash changed")
        if report["status"]=="complete":
            return
    else:
        out.mkdir(parents=True,exist_ok=False)
        report=dict(status="running",signature=signature,samples=[])
        write(path,report)
    if len(report["samples"])>len(c.split.validation_ids):
        raise ValueError("invalid generation progress")
    with torch.inference_mode():
        for i in range(len(report["samples"]),len(c.split.validation_ids)):
            sid=c.split.validation_ids[i]
            _,batch,scaled=c.prepare(side,sid,full=True)
            key=f"gen_{i:06d}"
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(DEVICE)
            start=time.perf_counter()
            generated=c.task.sample_standardized(model,scaled,steps=50,
                         method="flow_ode",solver="heun",sampling_eps=0.,final_denoise=False,
                         sampling_seed=SAMPLE_SEED,sampling_keys=(key,))
            torch.cuda.synchronize()
            seconds=time.perf_counter()-start
            # Do not silently clamp nonphysical output. If standardized
            # output is nonfinite, preserve it and mark the sample invalid.
            if torch.isfinite(generated).all():
                field=c.scaler.inputs.inverse(generated,scaled.input_channels).cpu()
            else:
                mean=c.scaler.inputs.mean
                scale=c.scaler.inputs.scale
                field=(generated*scale+mean).cpu()
            filename=key+".pt"
            _atomic_torch_save(dict(state_nondimensional=field,channel_names=scaled.input_channels,
                                    resolution=side,generated_id=key,reference_pairing=False),out/filename)
            reference=physical_metrics(batch.inputs.cpu().numpy(),batch.input_channels,grid,u_ref)
            if not reference["valid"]:
                raise ValueError("nonphysical validation reference")
            result=physical_metrics(field.numpy(),scaled.input_channels,grid,u_ref)
            report["samples"].append(dict(generated_id=key,reference_id=sid,field=filename,
                         field_sha256=sha256(out/filename),seconds=seconds,**peak(DEVICE),
                         generated=result,reference=reference))
            write(path,report)
            print(f"{arm} E{epoch} n{side} {i+1}/{len(c.split.validation_ids)}: {seconds:.3f}s",flush=True)
            del generated,field,batch,scaled
    g=population_metrics([r["generated"] for r in report["samples"]])
    r=population_metrics([r["reference"] for r in report["samples"]])
    metrics=dict(generated=g,reference=r,reference_pairing=False,
                 metric_scope="all_generated" if g["valid_samples"]==g["samples"] else "valid_generated_only")
    if g["valid_samples"]:
        a,b=np.asarray(g["E_m3_per_s2"]),np.asarray(r["E_m3_per_s2"])
        if g["k_rad_per_m"]!=r["k_rad_per_m"]:
            raise ValueError("reference and generated spectrum grids differ")
        metrics["relative_spectrum_l1"]=float(np.abs(a-b).sum()/b.sum())
        metrics["normalized_shape_l1"]=float(np.abs(a/a.sum()-b/b.sum()).sum()) if a.sum()>0 else None
        metrics["tke_recovery"]=g["tke_mean_m2_s2"]/r["tke_mean_m2_s2"]
    report.update(status="complete",metrics=metrics,
                  generation_seconds=sum(row["seconds"] for row in report["samples"]))
    if math_mode()!=STRICT:
        raise RuntimeError("generation arithmetic policy changed")
    write(path,report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("qualify","train","evaluate"))
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--arm",choices=tuple(ARMS))
    parser.add_argument("--epoch",type=int)
    parser.add_argument("--resolution",type=int,choices=(32,64,128))
    args=parser.parse_args()
    args.manifest,args.out=args.manifest.resolve(),args.out.resolve()
    campaign=Campaign(args)
    if args.command=="qualify":
        qualify(campaign)
    elif args.command=="train":
        train(campaign,args.arm,args.epoch)
    else:
        evaluate(campaign,args.arm,args.resolution,args.epoch)


if __name__=="__main__":
    main()
