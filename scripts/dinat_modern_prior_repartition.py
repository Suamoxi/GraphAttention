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
H1_EPOCHS = (350,400,450,500)
# Complete the 3x3 fixed amplitude grid. The four corners already correspond
# to P0-P3. Solenoidal midpoint is arithmetic; longitudinal midpoint is
# geometric because the low and high amplitudes differ by a factor of ~41.
SWEEP_VARIANTS = {
    "sweep_slow_dmid": ("low","mid"),
    "sweep_smid_dlow": ("mid","low"),
    "sweep_smid_dmid": ("mid","mid"),
    "sweep_smid_dhigh": ("mid","high"),
    "sweep_shigh_dmid": ("high","mid"),
}
ENERGY_NAMES = ("centered_total", "solenoidal", "dilatational",
                "nonzero_derivative_null", "zero_mode")


from graph_attention.geometry.periodic_helmholtz import RealHelmholtz


def amplitudes(fraction):
    # Cubic symmetry gives E_s:E_d=2:1 in expectation even with unequal
    # Cartesian input standardizer scales. Derivative-null modes are excluded.
    if not np.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("need a strictly positive, nondegenerate target fraction")
    return float(np.sqrt(1.5*(1-fraction))),float(np.sqrt(3*fraction))


def selected_amplitudes(variant, fitted_s, fitted_d):
    if variant=="p1":
        return 1.,fitted_d
    if variant=="p2":
        return fitted_s,1.
    if variant in ("p3","g2"):
        return fitted_s,fitted_d
    s,d=SWEEP_VARIANTS[variant]
    sol={"low":1.,"mid":.5*(1.+fitted_s),"high":fitted_s}
    dil={"low":fitted_d,"mid":float(np.sqrt(fitted_d)),"high":1.}
    return sol[s],dil[d]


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
    assert selected_amplitudes("p1",a_s,a_d)==(1.,a_d)
    assert selected_amplitudes("p2",a_s,a_d)==(a_s,1.)
    assert selected_amplitudes("p3",a_s,a_d)==selected_amplitudes("g2",a_s,a_d)
    mid=selected_amplitudes("sweep_smid_dmid",a_s,a_d)
    assert 1.<mid[0]<a_s and a_d<mid[1]<1.
    assert len({selected_amplitudes(v,a_s,a_d) for v in SWEEP_VARIANTS})==5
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


def evaluate(run,epoch,cfg,manifest,dataset,lookup,mesh,dest,control,profile,variant='p3',*,
             artifact=None,metadata=None):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from graph_attention.data.case_definition import load_case_definition
    from graph_attention.data.periodic_endpoints import reduce_cartesian_endpoints,lift_periodic_endpoints
    from graph_attention.evaluation.spectra_3d import infer_cartesian_grid_3d
    from graph_attention.utils.provenance import collect_runtime_provenance
    from scripts.evaluate_m49_generation import population,write
    from scripts.m47_generation_metrics import population_wasserstein,relative_spectrum_l1

    if artifact is None:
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
    write(dest/"physical_metrics.json",dict(protocol=PROTOCOL,variant=variant,epoch=epoch,
        source_checkpoint=f"epoch_{epoch:04d}.pt",reference_split="validation",
        comparison_mode="unpaired_population",control_generation=str(control),
        target_dilatational_fraction=profile["target_dilatational_fraction"],
        sampling_seed=SEED,sampling_steps=STEPS,model_node_count=NODES,
        periodic_endpoint_policy="periodic_quotient",endpoint_values_lifted_for_diagnostics=True,
        provenance=collect_runtime_provenance(),reference=ref_metrics,generated=gen_metrics,
        one_point_wasserstein=population_wasserstein(rn,gn) if rn and gn else None,
        relative_spectrum_l1=relative_spectrum_l1(ref_metrics["velocity_energy_spectrum"],
                                                gen_metrics["velocity_energy_spectrum"]),
        **(metadata or {})))


def generate(args):
    from omegaconf import OmegaConf
    from graph_attention.tasks.flow_matching import _deterministic_sampling_source
    from scripts.evaluate_m49_generation import validate_checkpoint,write
    from scripts.generate_generative import run_generative_generation

    run=args.run_dir.resolve()
    arm=run.name.split("_")[2]
    epoch=args.epoch
    a9=arm in ("a9","a9h1")
    if a9:
        if epoch not in H1_EPOCHS or args.variant!="p3":
            raise ValueError("A9/A9-H1 initial study requires P3 at epoch 350/400/450/500")
        from graph_attention.utils.precision import STRICT_FP32,enable_strict_fp32,require_strict_fp32
        enable_strict_fp32()
    elif arm=="h1":
        if epoch not in H1_EPOCHS:
            raise ValueError("H1 requires epoch 350/400/450/500")
    elif (arm not in ("a2","a7") or epoch not in (400,450,475)
          or args.variant not in ("p1","p2","p3")):
        raise ValueError("expected A2/A7 at epoch 400/450/475, or H1+P3 at 350/400/450/500")
    cfg,manifest,dataset,task,scaler,lookup,mesh,order,fingerprint,provenance=context(run)
    if a9:
        if (str(cfg.task._target_)!="graph_attention.tasks.FlowMatchingTask"
            or cfg.model.get("rope_direction_scheme")!="mixed_a2_extended"
            or float(cfg.model.get("rope_fraction",0))!=1.
            or cfg.model.get("relative_bias_mode")!="none"
            or cfg.model.get("use_absolute_coordinate_embedding",True)
            or cfg.model.get("qk_norm") or cfg.model.get("ffn_type")!="gelu"
            or cfg.model.get("activation_checkpointing")
            or not cfg.generative.get("strict_fp32",False)
            or (cfg.model.get("helmholtz_momentum_scale") is not None)!=(arm=="a9h1")):
            raise ValueError("expected the frozen strict-FP32 A9 or A9-H1 model")
    if arm in ("h1","a9h1"):
        if (str(cfg.task._target_)!="graph_attention.tasks.FlowMatchingTask"
            or cfg.model.get("rope_direction_scheme")!=("mixed_a2_extended" if a9 else "tetrahedral")
            or cfg.model.get("helmholtz_momentum_scale") is None
            or not np.array_equal(
                np.asarray(cfg.model.helmholtz_momentum_scale,dtype=np.float64),
                scaler.inputs.scale.reshape(5)[1:4].cpu().numpy().astype(np.float64))):
            raise ValueError("expected the frozen H1 architecture with original FM source and matched scales")
    profile=json.loads(args.profile.read_text())
    if (profile["protocol"]!=PROTOCOL or profile["fit_split"]!="train"
        or profile["fingerprint"]!=fingerprint or profile["count"]!=800):
        raise ValueError("prior fit does not match frozen data/scaler/mesh")
    a_s,a_d=amplitudes(profile["target_dilatational_fraction"])
    if not np.allclose([a_s,a_d],[profile["a_s"],profile["a_d"]],rtol=1e-12,atol=0):
        raise ValueError("profile amplitude mismatch")
    variant=args.variant
    a_s,a_d=selected_amplitudes(variant,a_s,a_d)
    global_profile=None
    global_metadata={}
    if variant=="g2":
        from scripts.dinat_modern_global_momentum import read_profile,draw_targets,LinearMeanDrift
        if args.global_profile is None:
            raise ValueError("G2 requires a training-only global mean profile")
        global_profile=read_profile(args.global_profile,fingerprint)
        p3=run/"generations"/f"dinat_prior_repartition_epoch_{epoch:04d}_heun50_seed5678"
        p3_meta=json.loads((p3/"prior_trajectory.json").read_text())
        if (p3_meta.get("arm")!="h1" or p3_meta.get("variant")!="p3"
            or p3_meta.get("epoch")!=epoch or p3_meta.get("profile_sha256")!=digest(args.profile)
            or p3_meta.get("sampling_seed")!=SEED or p3_meta.get("sampling_steps")!=STEPS
            or p3_meta.get("sample_ids")!=list(manifest["validation_ids"])):
            raise ValueError("G2 requires the matched H1 P3 control")
        global_metadata=dict(global_mode_policy="linear_empirical_mean_path",
            global_profile_sha256=digest(args.global_profile),
            global_profile=str(args.global_profile.resolve()),
            comparison_control_generation=str(p3))
    elif args.global_profile is not None:
        raise ValueError("global profile is used only by G2")
    expected_active_fraction=a_d**2/(2*a_s**2+a_d**2)
    ckpt=f"epoch_{epoch:04d}.pt"
    checkpoint=torch.load(run/ckpt,map_location="cpu",weights_only=True)
    validate_checkpoint(checkpoint,cfg,epoch)
    checkpoint_provenance=checkpoint.get("runtime_provenance")
    if a9 and checkpoint.get("fp32_math_policy")!=STRICT_FP32:
        raise ValueError("A9/A9-H1 checkpoint lacks strict-FP32 provenance")
    if arm in ("h1","a9h1"):
        weight=checkpoint["model_state_dict"].get("helmholtz_input.projection.weight")
        if weight is None or tuple(weight.shape)!=(128,6) or not torch.isfinite(weight).all():
            raise ValueError("expected the trained H1 input projection")
    del checkpoint
    control=run/"generations"/f"m49_validation_epoch_{epoch:04d}_heun50_seed5678"
    old=json.loads((control/"summary.json").read_text())
    if (old["source_checkpoint"]!=ckpt or old["source_checkpoint_epoch"]!=epoch-1
        or old["source_run_name"]!=run.name or old["sampling_seed"]!=SEED
        or old["sampling_steps"]!=STEPS or old["sampling_solver"]!="heun"
        or old["sampling_method"]!="flow_ode" or old["reference_population"]!="validation"
        or old["generation_batch_size"]!=BATCH
        or old["initial_state_distribution"]!="standard_normal_at_t0"):
        raise ValueError("missing matched original Gaussian generation")
    if a9 and old.get("fp32_math_policy")!=STRICT_FP32:
        raise ValueError("A9/A9-H1 control generation lacks strict-FP32 provenance")
    if not (control/"physical_metrics.json").is_file() or not (control/"generated_validation.pt").is_file():
        raise FileNotFoundError("missing baseline physical metrics or generated fields")
    prefix="dinat_prior_repartition" if variant=="p3" else f"dinat_prior_{variant}"
    name=f"{prefix}_epoch_{epoch:04d}_heun50_seed5678"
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
        sample_model=model
        if global_profile is not None:
            target,target_indices=draw_targets(global_profile,keys[cursor:end],SEED,
                                               device=source.device,dtype=source.dtype)
            sample_model=LinearMeanDrift(model,source,target,mean,scale).eval()
            start=sample_model.start_mean_z*scale[1:4]+mean[1:4]
            append_terminal(store,"global",dict(target_mean_momentum=target,
                source_mean_momentum=start,
                train_target_index=torch.as_tensor(target_indices,device=source.device)))
        def observe(step,state):
            if step!=len(rows):
                raise ValueError("nonsequential accepted step")
            z=state.reshape(b,NODES,5)
            row,_=state_stats(z,mean,scale,legacy)
            row["momentum_energy_real_helmholtz"]=projector.energy(
                projector.decompose(z[...,1:4]*scale[1:4]))
            if global_profile is not None:
                t=step/STEPS
                row["global_mean_momentum_error"]=row["mean_q_star"][:,1:4]-((1-t)*start+t*target)
            rows.append(row)
        output=task.sample_standardized(sample_model,batch,initial_source=source,step_observer=observe,**kwargs)
        append_times(store,"rollout",rows)
        cursor=end
        print(f"{arm} epoch={epoch} generated {cursor}/{len(ids)}",flush=True)
        return output

    generation_cfg=OmegaConf.create(dict(run_dir=str(run),checkpoint=ckpt,device="cuda",
        batch_size=BATCH,num_workers=4,overwrite=False,output_name=name,reference_split="validation",
        sampling=dict(steps=STEPS,method="flow_ode",solver="heun",sampling_eps=0.,
                      final_denoise=False,seed=SEED)))
    run_generative_generation(generation_cfg,diagnostic_sampler=diagnostic,
                             diagnostic_source_distribution=PROTOCOL if variant=="p3" else PROTOCOL+"_"+variant)
    precision_metadata={}
    if a9:
        precision_metadata["fp32_math_policy"]=require_strict_fp32()
        generated_summary=json.loads((dest/"summary.json").read_text())
        if generated_summary.get("fp32_math_policy")!=STRICT_FP32:
            raise ValueError("A9/A9-H1 generation lost strict-FP32 provenance")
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
    if global_profile is not None:
        max_error=float(np.abs(arrays["rollout__global_mean_momentum_error"]).max())
        if max_error>2e-6:
            raise ValueError(f"G2 mean path error exceeds tolerance: {max_error}")
        global_metadata["max_abs_global_mean_path_error"]=max_error
    # Explicitly record the realized ratio, which need not equal expectation
    # exactly in a finite population of Gaussian draws.
    stats={key:dict(shape=list(a.shape),mean=a.mean(0,dtype=np.float64).tolist(),
                    std=a.std(0,ddof=1,dtype=np.float64).tolist()) for key,a in arrays.items()}
    with (dest/"prior_trajectory.npz.tmp").open("xb") as f:
        np.savez_compressed(f,**arrays)
    (dest/"prior_trajectory.npz.tmp").replace(dest/"prior_trajectory.npz")
    write(dest/"prior_trajectory.json",dict(protocol=PROTOCOL,variant=variant,arm=arm,epoch=epoch,
        source_checkpoint=ckpt,checkpoint_provenance=checkpoint_provenance,provenance=provenance,
        control_generation=str(control),profile=str(args.profile.resolve()),profile_sha256=digest(args.profile),
        sample_ids=list(ids),generated_keys=list(keys),times=[i/STEPS for i in range(STEPS+1)],
        channels=list(CHANNELS),scaler_mean=mean.cpu().tolist(),scaler_scale=scale.cpu().tolist(),
        sampling_steps=STEPS,sampling_seed=SEED,sampling_solver="heun",batch_size=BATCH,
        target_dilatational_fraction=profile["target_dilatational_fraction"],
        expected_active_dilatational_fraction=expected_active_fraction,
        expected_active_energy_ratio=(2*a_s**2+a_d**2)/3,
        a_s=a_s,a_d=a_d,
        observed_iid_fraction=float(e0[:,2].mean()/(e0[:,1]+e0[:,2]).mean()),
        observed_repartition_fraction=float(e1[:,2].mean()/(e1[:,1]+e1[:,2]).mean()),
        observed_centered_total_energy_ratio=float(e1[:,0].mean()/e0[:,0].mean()),
        real_helmholtz_energy_columns=list(ENERGY_NAMES),
        legacy_momentum_fft_components=list(COMPONENTS),legacy_momentum_fft_bands=list(BANDS),
        momentum_units="squared nondimensional conservative momentum, not physical kinetic energy",
        prior_policy="fixed linear recoloring of Gaussian source; derivative-null modes unchanged",
        statistics=stats,arrays="prior_trajectory.npz",**global_metadata,**precision_metadata))
    evaluate(run,epoch,cfg,manifest,dataset,lookup,mesh,dest,control,profile,variant,
        metadata=dict(a_s=a_s,a_d=a_d,expected_active_dilatational_fraction=expected_active_fraction,
                      **global_metadata,**precision_metadata))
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
            p.add_argument("--variant",choices=("p1","p2","p3",*SWEEP_VARIANTS,"g2"),default="p3")
            p.add_argument("--global-profile",type=Path)
    args=parser.parse_args()
    if args.command=="self-test":
        self_test()
    elif args.command=="fit":
        fit(args)
    else:
        generate(args)


if __name__=="__main__":
    main()
