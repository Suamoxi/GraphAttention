"""M47.13 staged evaluation-only campaign on immutable A3/P1 checkpoints."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from scripts.m47_10_evaluate import CASES, run
from scripts.m47_10_metrics import canonical_field, diagnose, aggregate, pdf_comparison
from scripts.m47_13_trajectory import TrajectoryProbe, safe
from scripts.train_m43_b_multires import atomic_json

ROOT=Path("/scratch/coop/theret/GraphAttention_runs")
FULL=ROOT/"m47_10_relative_periodic/a3/train_s42"
PATCH=ROOT/"m47_12/partition_scratch/job_526110"
CHECKPOINTS=(("a3",200),("a3",300),("p1",250),("p1",300))
INTERVENTION_CASES=("Re54/Ma0.05","Re54/Ma0.3","Re94/Ma0.3")
PHASES=("trajectory","diversity","intervention")


def tasks(phase):
    if phase=="intervention":
        return [(a,300,c) for a in ("a3","p1") for c in INTERVENTION_CASES]
    return [(a,e,c) for a,e in CHECKPOINTS for c in CASES]


def task_path(phase,i):
    a,e,c=tasks(phase)[i]
    return Path(phase)/f"{a}_e{e:04d}"/c.replace("/","_")


def counter(sid):
    m=re.search(r"(\d+)$",sid)
    if m is None:
        raise ValueError("snapshot ID missing chronological counter")
    return int(m.group(1))


def thin(ids,gap=3):
    chosen=[]
    for sid in sorted(ids,key=counter):
        if not chosen or counter(sid)-counter(chosen[-1])>=gap:
            chosen.append(sid)
    return chosen


def impose_mean(x,target):
    """Constant affine shift preserving the standardized nonzero Fourier modes."""
    return x+(target-x.mean(dim=0,dtype=torch.float64)).to(x.dtype)


class MeanVelocity(torch.nn.Module):
    """Single-graph diagnostic wrapper; no model parameters modified."""
    def __init__(self,model,velocity_mean):
        super().__init__()
        self.model=model
        self.velocity_mean=velocity_mean
        self.use_absolute_coordinate_embedding=getattr(model,"use_absolute_coordinate_embedding",None)
        self.sparse_attention_backend=getattr(model,"sparse_attention_backend",None)

    def forward(self,state,**kwargs):
        return impose_mean(self.model(state,**kwargs),self.velocity_mean)


class Probe:
    def __init__(self,phase):
        self.phase=phase
        self.refs={}
        self.train_means={}
        self.interventions={}
        self.failures=[]
        self.parity=None

    def setup(self,grid,case):
        self.shape=tuple(grid.shape)
        if len(set(self.shape))!=1 or not np.allclose(grid.spacing,grid.spacing[0],rtol=1e-5,atol=0):
            raise ValueError("M47.13 diagnostics require a uniform periodic cubic lattice")
        self.spacing=tuple(grid.spacing)
        self.uref=float(case.reference_scales["U_ref"].value)
        rho=float(case.reference_scales["rho_ref"].value)
        volume=float(np.prod(np.asarray(grid.shape)*np.asarray(grid.spacing)))
        self.integral_factors=volume*rho*np.asarray([1,self.uref,self.uref,self.uref,self.uref**2])
        if not np.isfinite(self.integral_factors).all() or np.any(self.integral_factors<=0):
            raise ValueError("invalid physical reference factors")
        if self.phase=="diversity":
            from scripts.m47_13_diversity import DiversityProbe
            self.diversity=DiversityProbe(grid.shape,self.uref)
            self.diversity.nyquist=min(np.pi/h for h in grid.spacing)

    def training_ids(self,dataset,split,case):
        if self.phase=="trajectory":
            return []
        ids=[sid for sid in split.train_ids if dataset.case_by_sample_id[sid]==case]
        chosen=thin(ids)
        if not chosen or set(chosen)&(set(split.validation_ids)|set(split.test_ids)):
            raise ValueError("invalid training reference cohort")
        return chosen

    def reference(self,cohort,sid,full,grid,row,pdf):
        q=full[:-1,:-1,:-1] if grid.periodic_endpoint_mode=="drop_max" else full
        if q.shape!=(*self.shape,5):
            raise ValueError("reference shape mismatch")
        if self.phase=="trajectory" and cohort=="validation":
            self.refs[sid]=np.ascontiguousarray(q)
        if cohort=="training_thinned":
            self.train_means[sid]=q.mean((0,1,2),dtype=np.float64)
        if self.phase=="diversity":
            self.diversity.add(cohort,sid,q,row,pdf)

    def bind(self,grid,scalers,batch,task,model,out):
        self.grid,self.scaler,self.batch,self.task,self.model,self.out=grid,scalers.inputs,batch,task,model,out
        self.channels=batch.input_channels
        if tuple(c.split(".")[0] for c in self.channels)!=("rho","rhou","rhov","rhow","rhoE") or batch.num_graphs!=1:
            raise ValueError("unexpected M47.13 state contract")
        self.mean=self.scaler.mean.detach().cpu().double().numpy()
        self.scale=self.scaler.scale.detach().cpu().double().numpy()
        if self.phase=="trajectory":
            means=[(q.mean((0,1,2),dtype=np.float64)-self.mean)/self.scale for q in self.refs.values()]
            self.trajectory=TrajectoryProbe(grid,self.scale,self.scaler,self.channels,self.uref,means)
            self.target_order=np.random.default_rng(20261207).permutation(list(self.refs)).tolist()
        if self.phase=="intervention":
            (out/"interventions").mkdir()

    def ordinary(self,**kwargs):
        return self.task.sample_standardized(self.model,self.batch,**kwargs)

    def sample(self,key,**kwargs):
        j=int(key.rsplit("_",1)[1])
        initial=kwargs["initial_source"]
        if self.phase=="diversity":
            return self.ordinary(**kwargs)
        if self.phase=="trajectory":
            sid=self.target_order[j%len(self.target_order)]
            # Convert the physically nondimensional canonical DNS target to the
            # exact native graph ordering and frozen ML-standardized state.
            q=self.refs[sid].reshape(-1,5)[self.grid.linear_indices]
            target=self.scaler.transform(torch.as_tensor(q,device=initial.device,dtype=initial.dtype),self.channels)
            observer=self.trajectory.observer(key,initial,target,sid,self.model,self.batch,self.task,kwargs["steps"])
            result=self.ordinary(**kwargs,step_observer=observer)
            atomic_json(self.out/f"trajectory_{j:04d}.json",safe(self.trajectory.draws[key]))
            if j==0:
                plain=self.ordinary(**kwargs)
                d=(plain-result).double()
                self.parity=dict(key=key,max_abs=float(d.abs().max().item()),
                    rms=float(d.square().mean().sqrt().item()),
                    allclose=bool(torch.allclose(plain,result,rtol=1e-4,atol=1e-4)))
                atomic_json(self.out/"terminal_parity.json",self.parity)
            return result
        # The intervention target is a deterministic training-only empirical
        # global mean draw, independent of validation and the generated source.
        ids=sorted(self.train_means,key=counter)
        index=int(np.random.default_rng(20261207+j).integers(len(ids)))
        sid=ids[index]
        mean=torch.as_tensor((self.train_means[sid]-self.mean)/self.scale,
                             device=initial.device,dtype=torch.float64)
        start=initial.mean(0,dtype=torch.float64)
        traces={}
        def observer(arm,steps):
            traces[arm]=[]
            def observe(step,state):
                traces[arm].append(dict(step=step,t=step/steps,mean=state.mean(0,dtype=torch.float64).cpu().tolist()))
            return observe
        result=self.ordinary(**kwargs,step_observer=observer("B0",kwargs["steps"]))
        row=dict(training_target_id=sid,target_mean_standardized=mean.cpu().tolist(),
                 traces=traces,arms={},arm_failures={})

        def record(arm,x):
            q=self.scaler.inverse(x,self.channels).detach().cpu().numpy()
            full=canonical_field(q,self.grid)
            metrics,pdf=diagnose(full,self.grid,self.grid,uref=self.uref,key=key)
            metrics["global_mean_standardized"]=x.mean(0,dtype=torch.float64).cpu().tolist()
            metrics["max_abs_global_target_error"]=float((x.mean(0,dtype=torch.float64)-mean).abs().max().item())
            row["arms"][arm]=(metrics,pdf)

        record("B1_endpoint_shift",impose_mean(result,mean))
        wrapper=MeanVelocity(self.model,mean-start).eval()
        try:
            corrected=self.task.sample_standardized(wrapper,self.batch,**kwargs,
                         step_observer=observer("B2",kwargs["steps"]))
        except ValueError as exc:
            if str(exc)!="flow-matching sampler produced NaN or Inf values":
                raise
            row["arm_failures"]["B2_linear_mean_path"]=str(exc)
            row["B2_mean_path_pass"]=False
        else:
            record("B2_linear_mean_path",corrected)
            path=np.asarray([r["mean"] for r in traces["B2"]])
            t=np.linspace(0,1,len(path))[:,None]
            expected=(1-t)*start.cpu().numpy()+t*mean.cpu().numpy()
            row["B2_mean_path_max_abs_error"]=float(np.max(np.abs(path-expected)))
            row["B2_mean_path_pass"]=bool(np.allclose(path,expected,rtol=1e-5,atol=1e-5))
            del corrected
        # Targeted 100-step comparison; no change to physical or latent conditions.
        alt={**kwargs,"steps":100}
        try:
            refined=self.ordinary(**alt,step_observer=observer("H100",100))
        except ValueError as exc:
            if str(exc)!="flow-matching sampler produced NaN or Inf values":
                raise
            row["arm_failures"]["H100"]=str(exc)
        else:
            record("H100",refined)
        self.interventions[key]=row
        atomic_json(self.out/"interventions"/f"replicate_{j:04d}.json",safe({
            **row,"arms":{a:r[0] for a,r in row["arms"].items()}}))
        return result

    def endpoint(self,key,full,grid,row,pdf):
        if self.phase=="diversity":
            self.diversity.add("generated",key,full,row,pdf)
        elif self.phase=="intervention":
            self.interventions[key]["B0_endpoint"]=row

    def failed(self,key,row):
        self.failures.append(key)
        if self.phase=="diversity":
            self.diversity.add("generated",key,None,row,{})

    def finish(self,evaluation,reference_pdfs):
        status="review_required" if self.failures else "complete"
        data=dict(protocol="m47_13_v1",phase=self.phase,status=status,
            case=evaluation["case"],epoch=evaluation["epoch"],training_support=evaluation["training_support"],
            checkpoint_sha256=evaluation["checkpoint_sha256"],revision=evaluation["revision"],
            source_keys=[r["key"] for r in evaluation["generated_per_snapshot"]],
            failures=self.failures,shape=self.shape,spacing_m=self.spacing,
            physical_integral_factors=self.integral_factors,integral_units=["kg","kg m/s","kg m/s","kg m/s","J"],
            standardizer_mean=self.mean,standardizer_scale=self.scale,
            training_reference_ids=sorted(self.train_means,key=counter))
        if self.phase=="trajectory":
            if self.failures:
                data["status"]="review_required"
            else:
                data["trajectory"]=self.trajectory.report()
            data["terminal_parity"]=self.parity
            if self.parity is None or not self.parity["allclose"]:
                data["status"]="review_required"
        elif self.phase=="diversity":
            data["diversity"]=self.diversity.report(evaluation["pdf"])
            if data["diversity"]["cohorts"]["generated"]["velocity_valid"]!=evaluation["sample_count"]:
                data["status"]="review_required"
        else:
            data["interventions"]={k:{**r,"arms":{a:x[0] for a,x in r["arms"].items()}}
                                   for k,r in self.interventions.items()}
            data["comparison"]={}
            for arm in ("B1_endpoint_shift","B2_linear_mean_path","H100"):
                pairs=[r["arms"][arm] for r in self.interventions.values() if arm in r["arms"]]
                if pairs:
                    rows,pdfs=zip(*pairs)
                    data["comparison"][arm]=dict(aggregate=aggregate(rows),pdf=pdf_comparison(reference_pdfs,pdfs))
            if len(self.interventions)!=evaluation["sample_count"] or not all(
                    r["B2_mean_path_pass"] and not r["arm_failures"] for r in self.interventions.values()):
                data["status"]="review_required"
        atomic_json(self.out/"m47_13.json",safe(data))


def collect(campaign,phase):
    dest=ROOT/"m47_13/analysis_bundles"
    dest.mkdir(parents=True,exist_ok=True)
    archive=dest/(campaign.name+"_"+phase+".zip")
    tmp=archive.with_suffix(".zip.tmp")
    include=[]; missing=[]; statuses={}
    for i in range(len(tasks(phase))):
        rel=task_path(phase,i)
        path=campaign/rel
        for name in ("status.json","result.json","m47_13.json"):
            p=path/name
            if p.is_file():
                include.append(p)
                if name=="m47_13.json":
                    statuses[str(rel)]=json.loads(p.read_text()).get("status")
            else:
                missing.append(str(p.relative_to(campaign)))
        include.extend(p for p in path.glob("trajectory_*.json") if p.is_file())
        include.extend(p for p in path.glob("replicate_*.json") if p.is_file())
        include.extend(p for p in (path/"interventions").glob("*.json") if p.is_file())
        if (path/"terminal_parity.json").is_file(): include.append(path/"terminal_parity.json")
    for p in (campaign/"submission.txt",campaign/"accounting.txt"):
        if p.is_file(): include.append(p)
        else: missing.append(p.name)
    include.extend(p for p in (campaign/"slurm").glob("*") if p.is_file())
    with ZipFile(tmp,"w",compression=ZIP_DEFLATED) as z:
        for p in include:
            z.write(p,str(Path(campaign.name)/p.relative_to(campaign)))
        z.writestr(campaign.name+"/collection_manifest.json",json.dumps(dict(
            included=[str(p.relative_to(campaign)) for p in include],missing=missing,
            statuses=statuses,complete=not missing and len(statuses)==len(tasks(phase))
            and all(s=="complete" for s in statuses.values())),indent=2))
    tmp.replace(archive)
    print("UPLOAD:",archive,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=PHASES,required=True)
    p.add_argument("--campaign",type=Path,required=True)
    p.add_argument("--task-index",type=int)
    p.add_argument("--collect",action="store_true")
    args=p.parse_args()
    if args.collect:
        collect(args.campaign,args.phase)
        return
    if args.task_index is None or not 0<=args.task_index<len(tasks(args.phase)):
        p.error("invalid task index")
    arm,epoch,case=tasks(args.phase)[args.task_index]
    run(argparse.Namespace(repo=Path(__file__).resolve().parents[1],train_dir=FULL,
        arm="a3",case=case,epoch=epoch,partition_dir=PATCH if arm=="p1" else None,
        output_dir=args.campaign/task_path(args.phase,args.task_index),
        archive_root=Path("/archivenfs/phlusim/HIT_DNS_COMP"),
        reference_dir=ROOT/"m47_physical_conditions/case_references",
        samples=30 if args.phase=="diversity" else 4,steps=50,store_fields=False,
        ensemble_probe=Probe(args.phase)))


if __name__=="__main__":
    main()
