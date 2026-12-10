"""Train-only global momentum profile and inference diagnostics for periodic HIT.

G1 modifies only the terminal mean of a stored P3 generation. G2 replaces only
the spatially uniform momentum drift during Heun integration. Neither fits
statistics on the validation data nor changes model weights, density, energy,
or the nonzero-mode component of an individual drift correction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

PROTOCOL = "dinat_h1_global_momentum_v1"
EPOCHS = (350,400,450,500)
NODES = 32**3


def read_profile(path, fingerprint):
    profile = json.loads(Path(path).read_text())
    values = np.asarray(profile["per_sample_mean_momentum"],dtype=np.float64)
    if (profile.get("protocol") != PROTOCOL or profile.get("fit_split") != "train"
        or profile.get("fingerprint") != fingerprint or profile.get("count") != 800
        or values.shape != (800,3) or not np.isfinite(values).all()):
        raise ValueError("global profile differs from frozen training membership")
    return profile


def draw_targets(profile, keys, seed, *, device, dtype):
    """Sample joint three-component empirical means, independent of the noise.

    The hash domain is distinct from the original Gaussian source. Targets
    are identical across checkpoints, G1/G2, and batches with the same keys.
    """
    values = np.asarray(profile["per_sample_mean_momentum"],dtype=np.float64)
    indices = [
        int.from_bytes(hashlib.blake2b(
            f"{PROTOCOL}:{int(seed)}:{key}".encode(),digest_size=8).digest(),"little")
        % len(values) for key in keys
    ]
    return torch.as_tensor(values[indices],device=device,dtype=dtype),indices


def set_momentum_mean(state, target):
    """Replace the mean of channels 1:4, leaving density/energy unchanged."""
    if state.ndim!=3 or state.shape[-1]!=5 or target.shape!=(state.shape[0],3):
        raise ValueError("expected [batch,nodes,5] state and [batch,3] target")
    corrected=state.clone()
    corrected[...,1:4] += (target-state[...,1:4].mean(dim=1))[:,None,:]
    return corrected


class LinearMeanDrift(torch.nn.Module):
    """Replace only the global momentum drift by a constant per realization."""

    def __init__(self, model, source, target, mean, scale):
        super().__init__()
        self.model=model
        self.use_absolute_coordinate_embedding=model.use_absolute_coordinate_embedding
        self.sparse_attention_backend=model.sparse_attention_backend
        self.start_mean_z=source.reshape(-1,NODES,5)[...,1:4].mean(1)
        self.target_mean_z=(target-mean[1:4])/scale[1:4]
        self.slope=self.target_mean_z-self.start_mean_z

    def forward(self,state,**kwargs):
        raw=self.model(state,**kwargs)
        return set_momentum_mean(raw.reshape(-1,NODES,5),self.slope).reshape_as(raw)


def fit(args):
    from graph_attention.training.data_pipeline import GraphTaskCollator,make_loader
    from scripts.dinat_modern_prior_repartition import context,BATCH,CHANNELS
    from scripts.evaluate_m49_generation import write

    run=args.run_dir.resolve()
    out=args.global_profile.resolve()
    if out.exists():
        raise FileExistsError(out)
    cfg,manifest,dataset,task,scaler,lookup,mesh,order,fingerprint,provenance=context(run)
    loader=make_loader(dataset,[lookup[s] for s in fingerprint["train_ids"]],
        batch_size=BATCH,num_workers=4,
        collator=GraphTaskCollator(task,dataset.field_catalog,{}),
        shuffle=False,seed=int(cfg.seed))
    seen,rows=[],[]
    for batch in loader:
        q=batch.inputs.reshape(-1,NODES,5).to(torch.float64)
        if (tuple(batch.input_channels)!=CHANNELS or not torch.isfinite(q).all()
            or tuple((batch.ptr[1:]-batch.ptr[:-1]).tolist())!=(NODES,)*len(q)):
            raise ValueError("unexpected training fields or topology")
        rows.append(q[...,1:4].mean(1).numpy())
        seen.extend(batch.source.sample_ids)
    if seen!=fingerprint["train_ids"]:
        raise ValueError("training loader membership/order changed")
    values=np.concatenate(rows)
    out.parent.mkdir(parents=True,exist_ok=True)
    write(out,dict(protocol=PROTOCOL,fit_split="train",count=len(seen),
        fit_run=str(run),fingerprint=fingerprint,provenance=provenance,
        mean_momentum=values.mean(0).tolist(),
        covariance_momentum=np.cov(values,rowvar=False,ddof=1).tolist(),
        rms_mean_momentum=float(np.sqrt(np.mean(np.sum(values**2,axis=1)))),
        per_sample_mean_momentum=values.tolist(),
        units="nondimensional conservative momentum",
        sampling_policy="independent sample-keyed empirical joint three-component mean"))
    print(f"Global profile={out}; train RMS mean momentum={np.sqrt(np.mean(np.sum(values**2,axis=1))):.8g}",flush=True)


def terminal(args):
    from scripts.dinat_modern_prior_repartition import (
        context,evaluate,PROTOCOL as PRIOR_PROTOCOL,SEED,STEPS,digest,
    )
    from scripts.evaluate_m49_generation import write

    run=args.run_dir.resolve()
    epoch=args.epoch
    if run.name.split("_")[2]!="h1" or epoch not in EPOCHS:
        raise ValueError("G1 requires a frozen H1 checkpoint at 350/400/450/500")
    cfg,manifest,dataset,task,scaler,lookup,mesh,order,fingerprint,provenance=context(run)
    profile=read_profile(args.global_profile,fingerprint)
    prior=json.loads(args.profile.read_text())
    if (prior.get("protocol")!=PRIOR_PROTOCOL or prior.get("fingerprint")!=fingerprint):
        raise ValueError("P3 profile mismatch")
    control=run/"generations"/f"dinat_prior_repartition_epoch_{epoch:04d}_heun50_seed5678"
    out=run/"generations"/f"dinat_prior_g1_epoch_{epoch:04d}_heun50_seed5678"
    if out.exists():
        raise FileExistsError(out)
    meta=json.loads((control/"prior_trajectory.json").read_text())
    ids=tuple(manifest["validation_ids"])
    keys=tuple(f"gen_{i:06d}" for i in range(len(ids)))
    if (meta["arm"]!="h1" or meta["variant"]!="p3" or meta["epoch"]!=epoch
        or meta["profile_sha256"]!=digest(args.profile)
        or tuple(meta["sample_ids"])!=ids or tuple(meta["generated_keys"])!=keys
        or meta["sampling_seed"]!=SEED or meta["sampling_steps"]!=STEPS):
        raise ValueError("G1 requires matched P3 generation")
    artifact=torch.load(control/"generated_validation.pt",map_location="cpu",weights_only=True)
    if (tuple(artifact["generated_ids"])!=keys or tuple(artifact["reference_ids"])!=ids
        or tuple(artifact["node_counts"])!=(NODES,)*len(ids)):
        raise ValueError("G1 control artifact differs")
    q=artifact["generated_nondimensional"].reshape(-1,NODES,5)
    before=q[...,1:4].to(torch.float64).mean(1)
    target,indices=draw_targets(profile,keys,SEED,device=q.device,dtype=torch.float64)
    delta=target-before
    # Match the empirical target in physical units; keep the original dtype.
    corrected=q.clone()
    corrected[...,1:4]=(q[...,1:4].to(torch.float64)+delta[:,None,:]).to(q.dtype)
    after=corrected[...,1:4].to(torch.float64).mean(1)
    torch.testing.assert_close(after,target,rtol=0,atol=2e-6)
    torch.testing.assert_close(corrected[...,[0,4]],q[...,[0,4]],rtol=0,atol=0)
    rho=corrected[...,0]
    internal=corrected[...,4]-.5*corrected[...,1:4].square().sum(-1)/rho
    if not torch.isfinite(corrected).all():
        raise ValueError("nonfinite terminal correction")
    # Keep the original P3 artifact intact. The corrected field can be
    # reconstructed exactly from the original and the stored float64 shift.
    artifact["generated_nondimensional"]=corrected.reshape_as(artifact["generated_nondimensional"])
    del q
    out.mkdir(parents=True,exist_ok=False)
    metadata=dict(global_mode_policy="terminal_uniform_momentum_shift",
        global_profile_sha256=digest(args.global_profile),global_profile=str(args.global_profile.resolve()),
        p3_profile_sha256=digest(args.profile),comparison_control_generation=str(control),
        a_s=prior["a_s"],a_d=prior["a_d"],new_model_evaluations=0,
        raw_fields_saved=False)
    write(out/"global_momentum.json",dict(protocol=PROTOCOL,variant="g1",
        epoch=epoch,arm="h1",provenance=provenance,**metadata,
        generated_keys=list(keys),train_target_indices=indices,
        target_mean_momentum=target.tolist(),original_mean_momentum=before.tolist(),
        applied_uniform_shift=delta.tolist(),corrected_mean_momentum=after.tolist(),
        max_abs_mean_error=float((after-target).abs().max()),
        admissible_count=int(((rho>0)&(internal>0)).all(dim=1).sum())))
    evaluate(run,epoch,cfg,manifest,dataset,lookup,mesh,out,control,prior,"g1",
             artifact=artifact,metadata=metadata)
    print(f"G1 terminal correction complete: {out}",flush=True)


def self_test():
    rng=torch.Generator().manual_seed(7)
    state=torch.randn((2,NODES,5),generator=rng,dtype=torch.float64)
    target=torch.tensor([[.001,-.002,.003],[-.001,.002,.001]],dtype=state.dtype)
    corrected=set_momentum_mean(state,target)
    torch.testing.assert_close(corrected[...,1:4].mean(1),target,rtol=0,atol=1e-12)
    torch.testing.assert_close(corrected[...,[0,4]],state[...,[0,4]],rtol=0,atol=0)
    torch.testing.assert_close(corrected[...,1:4]-corrected[...,1:4].mean(1,keepdim=True),
                               state[...,1:4]-state[...,1:4].mean(1,keepdim=True),
                               rtol=0,atol=1e-12)
    class Drift(torch.nn.Module):
        use_absolute_coordinate_embedding=False
        sparse_attention_backend="torch_sparse_triton"
        def forward(self,x,**kwargs):
            return 2*x+1
    mean=torch.tensor([1.,.001,.002,.003,710.],dtype=state.dtype)
    scale=torch.tensor([.01,1.1,1.2,.9,3.],dtype=state.dtype)
    flat=state.reshape(-1,5)
    model=LinearMeanDrift(Drift(),flat,target,mean,scale)
    # Exact same linear mean path at predictor and accepted Heun states.
    for i in range(10):
        k1=model(flat)
        predictor=flat+.1*k1
        k2=model(predictor)
        flat=flat+.05*(k1+k2)
        expected=model.start_mean_z+(i+1)/10*model.slope
        torch.testing.assert_close(flat.reshape(2,NODES,5)[...,1:4].mean(1),
                                   expected,rtol=0,atol=1e-11)
    torch.testing.assert_close(flat.reshape(2,NODES,5)[...,1:4].mean(1)*scale[1:4]+mean[1:4],
                               target,rtol=0,atol=1e-11)
    profile={"per_sample_mean_momentum":state[:,:4,1:4].reshape(-1,3).tolist()}
    a,idx=draw_targets(profile,("a","b"),5678,device="cpu",dtype=state.dtype)
    b,jdx=draw_targets(profile,("b",),5678,device="cpu",dtype=state.dtype)
    torch.testing.assert_close(a[1:],b,rtol=0,atol=0)
    assert idx[1:]==jdx
    print("Global mean correction and linear Heun mean-path tests passed",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("self-test")
    for mode in ("fit","terminal"):
        p=sub.add_parser(mode)
        p.add_argument("--run-dir",type=Path,required=True)
        p.add_argument("--global-profile",type=Path,required=True)
        if mode=="terminal":
            p.add_argument("--profile",type=Path,required=True)
            p.add_argument("--epoch",type=int,required=True)
    args=parser.parse_args()
    if args.command=="self-test":
        self_test()
    elif args.command=="fit":
        fit(args)
    else:
        terminal(args)


if __name__=="__main__":
    main()
