"""Inference-only Gaussian momentum repartition on the frozen periodic HIT split.

Fit a fixed solenoidal/dilatational energy ratio from training snapshots only.
Keep the original Gaussian keys, density, energy, zero mode, sampler and model.
The diagnostic prior is deliberately out of distribution for frozen checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.dinat_modern_fm_time_audit import (
    BATCH, CHANNELS, SEED, STEPS, BANDS, COMPONENTS,
    MomentumFFT, append_terminal, append_times, digest, state_stats,
)

PROTOCOL = "dinat_modern_prior_repartition_v1"
N = 32
NODES = N**3
ENERGY_NAMES = ("centered_total", "solenoidal", "dilatational",
                "nonzero_derivative_null", "zero_mode")


class RealHelmholtz:
    """Orthogonal, real-compatible periodic Fourier projection.

    On an even grid the collocated real spectral derivative sets the Nyquist
    symbol to zero on each axis. Eight modes then have all derivative symbols
    zero (including k=0). Keep these modes unchanged, reporting the seven
    nonzero null modes separately rather than silently assigning them to a
    longitudinal or transverse branch. The historical M47 diagnostic uses a
    different Nyquist convention and is retained for comparison only.
    """

    def __init__(self, order, device, dtype=torch.float32, n=N):
        if n < 4 or n % 2:
            raise ValueError("expected an even cubic grid")
        self.n = n
        self.order = torch.as_tensor(order, dtype=torch.long, device=device)
        self.inverse_order = self.order.argsort()
        if self.order.shape != (n**3,) or not torch.equal(
            self.order.sort().values, torch.arange(n**3, device=device)
        ):
            raise ValueError("invalid native-to-Cartesian permutation")
        k = torch.fft.fftfreq(n, d=1/n, device=device, dtype=dtype)
        k[n//2] = 0
        wave = torch.stack(torch.meshgrid(k,k,k,indexing="ij"),dim=-1)
        radius = torch.linalg.vector_norm(wave,dim=-1)
        self.active = radius > 0
        self.unit = wave / radius.clamp_min(1)[...,None]

    def decompose(self, momentum):
        if momentum.ndim != 3 or momentum.shape[1:] != (self.n**3,3):
            raise ValueError("expected [batch,n^3,3] momentum")
        v = momentum.index_select(1,self.order).reshape(-1,self.n,self.n,self.n,3)
        f = torch.fft.fftn(v,dim=(1,2,3),norm="forward")
        d = (f*self.unit).sum(dim=-1,keepdim=True)*self.unit
        s = (f-d)*self.active[...,None]
        null = f*(~self.active)[...,None]
        return s,d,null

    @staticmethod
    def energy(modes):
        s,d,null = modes
        def halfnorm(f):
            return .5*f.abs().square().sum(dim=(1,2,3,4))
        es,ed,en = halfnorm(s),halfnorm(d),halfnorm(null)
        e0 = .5*null[:,0,0,0,:].abs().square().sum(dim=-1)
        en = (en-e0).clamp_min(0)
        return torch.stack((es+ed+en,es,ed,en,e0),dim=-1)

    def recolor(self, momentum, a_s, a_d):
        s,d,null = self.decompose(momentum)
        f = a_s*s+a_d*d+null
        v = torch.fft.ifftn(f,dim=(1,2,3),norm="forward")
        limit = 1e-5*max(float(v.real.abs().max()),1.)
        if float(v.imag.abs().max()) > limit:
            raise ValueError("Fourier recoloring violated real-valued conjugacy")
        v = v.real.reshape(-1,self.n**3,3).index_select(1,self.inverse_order)
        return v, self.energy((s,d,null))


def amplitudes(fraction):
    # Cubic symmetry gives E_s:E_d=2:1 in expectation even with unequal
    # Cartesian input standardizer scales. Derivative-null modes are excluded.
    if not np.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("need a strictly positive, nondegenerate target fraction")
    return float(np.sqrt(1.5*(1-fraction))),float(np.sqrt(3*fraction))


def recolor_source(source, scale, projector, a_s, a_d):
    # Work in nondimensional physical momentum, NOT componentwise standardized
    # coordinates. The constant affine mean is untouched by recoloring.
    z = source.reshape(-1,projector.n**3,5)
    physical_noise = z[...,1:4]*scale[1:4]
    modified, original_energy = projector.recolor(physical_noise,a_s,a_d)
    modified_energy = projector.energy(projector.decompose(modified))
    out = z.clone()
    out[...,1:4] = modified/scale[1:4]
    return out.reshape_as(source),original_energy,modified_energy


def self_test():
    n=8
    order=torch.randperm(n**3,generator=torch.Generator().manual_seed(7))
    p=RealHelmholtz(order,"cpu",dtype=torch.float64,n=n)
    q=torch.randn((12,n**3,5),generator=torch.Generator().manual_seed(42),dtype=torch.float64)
    scale=torch.tensor([.01,1.1,1.3,.9,3.],dtype=q.dtype)
    f=.00025
    a_s,a_d=amplitudes(f)
    out,before,after=recolor_source(q,scale,p,a_s,a_d)
    torch.testing.assert_close(out[...,[0,4]],q[...,[0,4]],rtol=0,atol=0)
    torch.testing.assert_close(out.mean(1),q.mean(1),rtol=1e-11,atol=1e-11)
    torch.testing.assert_close(after[:,1],before[:,1]*a_s**2,rtol=1e-11,atol=1e-11)
    torch.testing.assert_close(after[:,2],before[:,2]*a_d**2,rtol=1e-11,atol=1e-11)
    torch.testing.assert_close(after[:,3:],before[:,3:],rtol=1e-11,atol=1e-11)
    physical=q[...,1:4]*scale[1:4]
    expected=.5*(physical-physical.mean(1,keepdim=True)).square().sum(-1).mean(1)
    torch.testing.assert_close(before[:,0],expected,rtol=1e-11,atol=1e-11)
    # Test real conjugacy on a mixed Nyquist mode and a pure checkerboard mode.
    x=torch.arange(n,dtype=q.dtype)
    checker=(-1.)**x
    wave=checker[:,None,None]*torch.cos(2*torch.pi*x[None,:,None]/n)
    wave=wave.expand(n,n,n).reshape(1,-1)
    vector=torch.stack((wave,2*wave,3*wave),dim=-1).index_select(1,p.inverse_order)
    _,b=p.recolor(vector,a_s,a_d)
    torch.testing.assert_close(b[0,1:3],torch.tensor([2.5,1.],dtype=q.dtype))
    pure=checker[:,None,None].expand(n,n,n).reshape(1,-1)
    vector=torch.stack((pure,pure,pure),dim=-1).index_select(1,p.inverse_order)
    v,b=p.recolor(vector,a_s,a_d)
    torch.testing.assert_close(v,vector,rtol=1e-11,atol=1e-11)
    torch.testing.assert_close(b[0,3],torch.tensor(1.5,dtype=q.dtype))
    # Fixed factors preserve the EXPECTED energy, not each realization.
    assert abs((2/3)*a_s**2+(1/3)*a_d**2-1)<1e-12
    assert abs(a_d**2/(2*a_s**2+a_d**2)-f)<1e-12
    print("Real Helmholtz, Parseval, Nyquist, affine scaling and prior tests passed",flush=True)


def context(run):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from graph_attention.evaluation.spectra_3d import infer_cartesian_grid_3d
    from graph_attention.tasks import FlowMatchingTask
    from graph_attention.training.data_pipeline import dataset_sample_ids
    from graph_attention.utils.provenance import collect_runtime_provenance
    from scripts.generate_generative import _load_standardizers, _validate_generative_standardizers, _manifest_reference_ids

    cfg=OmegaConf.load(run/"resolved_config.yaml")
    manifest=json.loads((run/"dataset_split_manifest.json").read_text())
    ids=_manifest_reference_ids(manifest,"validation")
    train=tuple(manifest["train_ids"])
    if (len(train)!=800 or len(set(train))!=800 or len(ids)!=180
        or set(train)&set(manifest.get("test_ids",[]))
        or cfg.data.periodic_endpoint_policy!="periodic_quotient"):
        raise ValueError("expected the frozen M49 split and quotient topology")
    dataset=instantiate(cfg.data)
    task=instantiate(cfg.task)
    if not isinstance(task,FlowMatchingTask) or not task.physical_nondimensionalization:
        raise TypeError("expected nondimensional conservative FlowMatchingTask")
    inventory=dataset_sample_ids(dataset)
    if inventory!=tuple(manifest["sample_ids"]):
        raise ValueError("dataset inventory differs from manifest")
    lookup={sid:i for i,sid in enumerate(inventory)}
    scaler_path=run/"standardizers.pt"
    scaler=_load_standardizers(scaler_path)
    _validate_generative_standardizers(scaler)
    scaler_hash=digest(scaler_path)
    if (tuple(scaler.train_sample_ids)!=train
        or tuple(scaler.inputs.channel_names)!=CHANNELS
        or not scaler.physical_nondimensionalization
        or scaler_hash!=cfg.generative.get("frozen_standardizers_sha256")):
        raise ValueError("expected frozen training standardizers")
    mesh=dataset[lookup[train[0]]].mesh
    coords=mesh.coords.cpu().numpy()
    grid=infer_cartesian_grid_3d(coords,periodic_endpoint_mode="none")
    if grid.shape!=(N,N,N) or not np.allclose(grid.spacing,grid.spacing[0],rtol=1e-6,atol=0):
        raise ValueError("expected the fixed cubic periodic HIT mesh")
    order=np.argsort(grid.linear_indices)
    provenance=collect_runtime_provenance()
    if provenance["git"]["branch"]!="dinat-modernization" or provenance["git"]["dirty"] is not False:
        raise ValueError("expected a clean modernization checkout")
    fingerprint=dict(train_ids=list(train),validation_ids=list(ids),
        scaler_sha256=scaler_hash,mesh_coords_sha256=hashlib.sha256(coords.tobytes()).hexdigest(),
        mesh_shape=list(grid.shape),spacing_m=list(grid.spacing),
        data=OmegaConf.to_container(cfg.data,resolve=True),
        task=OmegaConf.to_container(cfg.task,resolve=True))
    return cfg,manifest,dataset,task,scaler,lookup,mesh,order,fingerprint,provenance


def fit(args):
    from graph_attention.training.data_pipeline import GraphTaskCollator,make_loader
    from scripts.evaluate_m49_generation import write

    run=args.run_dir.resolve()
    out=args.profile.resolve()
    if out.exists():
        raise FileExistsError(out)
    cfg,manifest,dataset,task,scaler,lookup,mesh,order,fingerprint,provenance=context(run)
    # No training or validation model evaluations, nor reading held-out fields.
    loader=make_loader(dataset,[lookup[s] for s in fingerprint["train_ids"]],
        batch_size=BATCH,num_workers=4,collator=GraphTaskCollator(task,dataset.field_catalog,{}),
        shuffle=False,seed=int(cfg.seed))
    projector=RealHelmholtz(order,"cpu",dtype=torch.float64)
    legacy=MomentumFFT(order,"cpu",dtype=torch.float64)
    rows,legacy_rows,seen=[],[],[]
    for batch in loader:
        q=batch.inputs.reshape(-1,NODES,5).to(torch.float64)
        if tuple(batch.input_channels)!=CHANNELS or not torch.isfinite(q).all():
            raise ValueError("unexpected training state channels or nonfinite fields")
        if tuple((batch.ptr[1:]-batch.ptr[:-1]).tolist())!=(NODES,)*len(q):
            raise ValueError("training mesh changed")
        m=q[...,1:4]
        rows.append(projector.energy(projector.decompose(m)).numpy())
        legacy_rows.append(legacy.energy(legacy.transform(m))[:,:,0].numpy())
        seen.extend(batch.source.sample_ids)
        if len(seen)%80==0:
            print(f"Fitted {len(seen)}/800 training snapshots",flush=True)
    if seen!=fingerprint["train_ids"]:
        raise ValueError("training loader membership/order changed")
    values=np.concatenate(rows)
    old=np.concatenate(legacy_rows)
    means=values.mean(0)
    fd=float(means[2]/(means[1]+means[2]))
    a_s,a_d=amplitudes(fd)
    fractions=values[:,2]/(values[:,1]+values[:,2])
    if not np.isfinite(values).all() or not np.isfinite(fractions).all():
        raise ValueError("invalid training energy profile")
    out.parent.mkdir(parents=True,exist_ok=True)
    write(out,dict(protocol=PROTOCOL,fit_split="train",fit_run=str(run),
        fingerprint=fingerprint,provenance=provenance,count=len(seen),
        energy_columns=list(ENERGY_NAMES),mean_energy=means.tolist(),
        std_energy=values.std(0,ddof=1).tolist(),per_sample_energy=values.tolist(),
        fraction_definition="ratio of ensemble mean dilatational to ensemble mean solenoidal+dilatational energy",
        target_dilatational_fraction=fd,mean_individual_dilatational_fraction=float(fractions.mean()),
        std_individual_dilatational_fraction=float(fractions.std(ddof=1)),
        legacy_mean_energy_total_solenoidal_dilatational=old.mean(0).tolist(),
        legacy_dilatational_fraction=float(old[:,2].mean()/old[:,0].mean()),
        a_s=a_s,a_d=a_d,source_total_energy_policy="unchanged in expectation; no per-sample normalization",
        nyquist_policy="zero spectral derivative symbol on each Nyquist axis; keep all derivative-null modes unchanged"))
    print(f"Profile={out}, fraction={fd:.8g}, a_s={a_s:.8g}, a_d={a_d:.8g}",flush=True)


def evaluate(run,epoch,cfg,manifest,dataset,lookup,mesh,dest,control,profile):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from graph_attention.data.case_definition import load_case_definition
    from graph_attention.data.periodic_endpoints import reduce_cartesian_endpoints,lift_periodic_endpoints
    from graph_attention.evaluation.spectra_3d import infer_cartesian_grid_3d
    from graph_attention.utils.provenance import collect_runtime_provenance
    from scripts.evaluate_m49_generation import population,write
    from scripts.m47_generation_metrics import population_wasserstein,relative_spectrum_l1

    artifact=torch.load(dest/"generated_validation.pt",map_location="cpu",weights_only=True)
    original=torch.load(control/"generated_validation.pt",map_location="cpu",weights_only=True)
    ids=tuple(manifest["validation_ids"])
    keys=tuple(f"gen_{i:06d}" for i in range(len(ids)))
    for a in (artifact,original):
        if (tuple(a["reference_ids"])!=ids or tuple(a["generated_ids"])!=keys
            or tuple(a["node_counts"])!=(NODES,)*len(ids)
            or tuple(a["channel_names"])!=CHANNELS or a["sampling_steps"]!=STEPS
            or a["sampling_seed"]!=SEED or a["sampling_solver"]!="heun"
            or a["sampling_method"]!="flow_ode" or a["generated_reference_pairing"]):
            raise ValueError("generation control/reference protocol changed")
    if not torch.equal(artifact["target_nondimensional"],original["target_nondimensional"]):
        raise ValueError("reference fields differ from control")
    del original
    native_cfg=OmegaConf.create(OmegaConf.to_container(cfg.data,resolve=True))
    native_cfg.periodic_endpoint_policy="keep"
    native=instantiate(native_cfg)
    if tuple(native.sample_ids)!=tuple(dataset.sample_ids):
        raise ValueError("native dataset inventory differs")
    full_mesh=native[lookup[ids[0]]].mesh
    reduction=reduce_cartesian_endpoints(full_mesh,side=33)
    if not torch.equal(reduction.mesh.coords,mesh.coords):
        raise ValueError("retained mesh ordering changed")
    grid=infer_cartesian_grid_3d(full_mesh.coords.cpu().numpy(),periodic_endpoint_mode="drop_max")
    if grid.source_shape!=(33,33,33) or grid.shape!=(N,N,N):
        raise ValueError("unexpected native diagnostic grid")
    u_ref=float(load_case_definition(cfg.data.case_file).reference_scales["U_ref"].value)
    ref=lift_periodic_endpoints(artifact["target_nondimensional"].reshape(-1,NODES,5),reduction).numpy()
    gen=lift_periodic_endpoints(artifact["generated_nondimensional"].reshape(-1,NODES,5),reduction).numpy()
    ref_metrics,rn=population(ref,ids,grid,CHANNELS,u_ref)
    gen_metrics,gn=population(gen,keys,grid,CHANNELS,u_ref)
    write(dest/"physical_metrics.json",dict(protocol=PROTOCOL,epoch=epoch,
        source_checkpoint=f"epoch_{epoch:04d}.pt",reference_split="validation",
        comparison_mode="unpaired_population",control_generation=str(control),
        target_dilatational_fraction=profile["target_dilatational_fraction"],
        sampling_seed=SEED,sampling_steps=STEPS,model_node_count=NODES,
        periodic_endpoint_policy="periodic_quotient",endpoint_values_lifted_for_diagnostics=True,
        provenance=collect_runtime_provenance(),reference=ref_metrics,generated=gen_metrics,
        one_point_wasserstein=population_wasserstein(rn,gn) if rn and gn else None,
        relative_spectrum_l1=relative_spectrum_l1(ref_metrics["velocity_energy_spectrum"],
                                                gen_metrics["velocity_energy_spectrum"])))


def generate(args):
    from omegaconf import OmegaConf
    from graph_attention.tasks.flow_matching import _deterministic_sampling_source
    from scripts.evaluate_m49_generation import validate_checkpoint,write
    from scripts.generate_generative import run_generative_generation

    run=args.run_dir.resolve()
    arm=run.name.split("_")[2]
    epoch=args.epoch
    if arm not in ("a2","a7") or epoch not in (400,450,475):
        raise ValueError("expected A2/A7 at epoch 400/450/475")
    cfg,manifest,dataset,task,scaler,lookup,mesh,order,fingerprint,provenance=context(run)
    profile=json.loads(args.profile.read_text())
    if (profile["protocol"]!=PROTOCOL or profile["fit_split"]!="train"
        or profile["fingerprint"]!=fingerprint or profile["count"]!=800):
        raise ValueError("prior fit does not match frozen data/scaler/mesh")
    a_s,a_d=amplitudes(profile["target_dilatational_fraction"])
    if not np.allclose([a_s,a_d],[profile["a_s"],profile["a_d"]],rtol=1e-12,atol=0):
        raise ValueError("profile amplitude mismatch")
    ckpt=f"epoch_{epoch:04d}.pt"
    checkpoint=torch.load(run/ckpt,map_location="cpu",weights_only=True)
    validate_checkpoint(checkpoint,cfg,epoch)
    checkpoint_provenance=checkpoint.get("runtime_provenance")
    del checkpoint
    control=run/"generations"/f"m49_validation_epoch_{epoch:04d}_heun50_seed5678"
    old=json.loads((control/"summary.json").read_text())
    if (old["source_checkpoint"]!=ckpt or old["source_checkpoint_epoch"]!=epoch-1
        or old["source_run_name"]!=run.name or old["sampling_seed"]!=SEED
        or old["sampling_steps"]!=STEPS or old["sampling_solver"]!="heun"
        or old["sampling_method"]!="flow_ode" or old["reference_population"]!="validation"
        or old["generation_batch_size"]!=BATCH):
        raise ValueError("missing matched original Gaussian generation")
    if not (control/"physical_metrics.json").is_file() or not (control/"generated_validation.pt").is_file():
        raise FileNotFoundError("missing baseline physical metrics or generated fields")
    name=f"dinat_prior_repartition_epoch_{epoch:04d}_heun50_seed5678"
    dest=run/"generations"/name
    if dest.exists():
        raise FileExistsError(dest)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for matched inference")
    device=torch.device("cuda")
    projector=RealHelmholtz(order,device)
    legacy=MomentumFFT(order,device)
    scaler_device=scaler.to(device=device,dtype=torch.float32)
    mean=scaler_device.inputs.mean.reshape(5)
    scale=scaler_device.inputs.scale.reshape(5)
    ids=tuple(manifest["validation_ids"])
    keys=tuple(f"gen_{i:06d}" for i in range(len(ids)))
    cursor=0
    store={}

    def diagnostic(model,batch,*,task,**kwargs):
        nonlocal cursor
        b=batch.num_graphs
        end=cursor+b
        if (tuple(kwargs["sampling_keys"])!=keys[cursor:end]
            or tuple(batch.source.sample_ids)!=ids[cursor:end]
            or tuple((batch.ptr[1:]-batch.ptr[:-1]).tolist())!=(NODES,)*b):
            raise ValueError("changed Gaussian keys, reference membership or mesh")
        original=_deterministic_sampling_source(batch,kwargs["sampling_seed"],kwargs["sampling_keys"])
        source,e0,e1=recolor_source(original,scale,projector,a_s,a_d)
        torch.testing.assert_close(source.reshape(b,NODES,5)[...,[0,4]],
                                   original.reshape(b,NODES,5)[...,[0,4]],rtol=0,atol=0)
        torch.testing.assert_close(source.reshape(b,NODES,5).mean(1),
                                   original.reshape(b,NODES,5).mean(1),rtol=1e-5,atol=2e-6)
        for label,e in (("iid",e0),("repartition",e1)):
            append_terminal(store,label,dict(momentum_energy_real_helmholtz=e))
        original_stats,_=state_stats(original.reshape(b,NODES,5),mean,scale,legacy)
        append_terminal(store,"iid",original_stats)
        rows=[]
        def observe(step,state):
            if step!=len(rows):
                raise ValueError("nonsequential accepted step")
            z=state.reshape(b,NODES,5)
            row,_=state_stats(z,mean,scale,legacy)
            row["momentum_energy_real_helmholtz"]=projector.energy(
                projector.decompose(z[...,1:4]*scale[1:4]))
            rows.append(row)
        output=task.sample_standardized(model,batch,initial_source=source,step_observer=observe,**kwargs)
        append_times(store,"rollout",rows)
        cursor=end
        print(f"{arm} epoch={epoch} generated {cursor}/{len(ids)}",flush=True)
        return output

    generation_cfg=OmegaConf.create(dict(run_dir=str(run),checkpoint=ckpt,device="cuda",
        batch_size=BATCH,num_workers=4,overwrite=False,output_name=name,reference_split="validation",
        sampling=dict(steps=STEPS,method="flow_ode",solver="heun",sampling_eps=0.,
                      final_denoise=False,seed=SEED)))
    run_generative_generation(generation_cfg,diagnostic_sampler=diagnostic,
                             diagnostic_source_distribution=PROTOCOL)
    if cursor!=len(ids):
        raise ValueError("incomplete population")
    arrays={k:np.concatenate(v,axis=0) for k,v in store.items()}
    for key,a in arrays.items():
        if a.shape[0]!=len(ids) or not np.isfinite(a).all():
            raise ValueError(f"invalid trajectory array {key}")
    e0=arrays["iid__momentum_energy_real_helmholtz"]
    e1=arrays["repartition__momentum_energy_real_helmholtz"]
    np.testing.assert_allclose(e1[:,1],e0[:,1]*a_s**2,rtol=2e-5,atol=1e-7)
    np.testing.assert_allclose(e1[:,2],e0[:,2]*a_d**2,rtol=2e-5,atol=1e-8)
    np.testing.assert_allclose(e1[:,3:],e0[:,3:],rtol=2e-4,atol=1e-8)
    # Explicitly record the realized ratio, which need not equal expectation
    # exactly in a finite population of Gaussian draws.
    stats={key:dict(shape=list(a.shape),mean=a.mean(0,dtype=np.float64).tolist(),
                    std=a.std(0,ddof=1,dtype=np.float64).tolist()) for key,a in arrays.items()}
    with (dest/"prior_trajectory.npz.tmp").open("xb") as f:
        np.savez_compressed(f,**arrays)
    (dest/"prior_trajectory.npz.tmp").replace(dest/"prior_trajectory.npz")
    write(dest/"prior_trajectory.json",dict(protocol=PROTOCOL,arm=arm,epoch=epoch,
        source_checkpoint=ckpt,checkpoint_provenance=checkpoint_provenance,provenance=provenance,
        control_generation=str(control),profile=str(args.profile.resolve()),profile_sha256=digest(args.profile),
        sample_ids=list(ids),generated_keys=list(keys),times=[i/STEPS for i in range(STEPS+1)],
        channels=list(CHANNELS),scaler_mean=mean.cpu().tolist(),scaler_scale=scale.cpu().tolist(),
        sampling_steps=STEPS,sampling_seed=SEED,sampling_solver="heun",batch_size=BATCH,
        target_dilatational_fraction=profile["target_dilatational_fraction"],a_s=a_s,a_d=a_d,
        observed_iid_fraction=float(e0[:,2].mean()/(e0[:,1]+e0[:,2]).mean()),
        observed_repartition_fraction=float(e1[:,2].mean()/(e1[:,1]+e1[:,2]).mean()),
        observed_centered_total_energy_ratio=float(e1[:,0].mean()/e0[:,0].mean()),
        real_helmholtz_energy_columns=list(ENERGY_NAMES),
        legacy_momentum_fft_components=list(COMPONENTS),legacy_momentum_fft_bands=list(BANDS),
        momentum_units="squared nondimensional conservative momentum, not physical kinetic energy",
        prior_policy="fixed linear recoloring of Gaussian source; derivative-null modes unchanged",
        statistics=stats,arrays="prior_trajectory.npz"))
    evaluate(run,epoch,cfg,manifest,dataset,lookup,mesh,dest,control,profile)
    print(f"Prior diagnostic complete: {dest}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("self-test")
    for command in ("fit","generate"):
        p=sub.add_parser(command)
        p.add_argument("--run-dir",type=Path,required=True)
        p.add_argument("--profile",type=Path,required=True)
        if command=="generate":
            p.add_argument("--epoch",type=int,required=True)
    args=parser.parse_args()
    if args.command=="self-test":
        self_test()
    elif args.command=="fit":
        fit(args)
    else:
        generate(args)


if __name__=="__main__":
    main()
