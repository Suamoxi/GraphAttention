"""Dense periodic RoPE P3 inference, matched to the sparse A9 P3 population.

Reuses the original M49 generator, explicit source hook, real-compatible
Helmholtz projector, and physical population evaluator. No training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from graph_attention.geometry.periodic_helmholtz import RealHelmholtz
from graph_attention.data.case_definition import load_case_definition
from graph_attention.data.periodic_endpoints import reduce_cartesian_endpoints,lift_periodic_endpoints
from graph_attention.evaluation.spectra_3d import infer_cartesian_grid_3d
from graph_attention.tasks import FlowMatchingTask
from graph_attention.tasks.flow_matching import _deterministic_sampling_source
from graph_attention.training.data_pipeline import dataset_sample_ids
from graph_attention.utils.provenance import collect_runtime_provenance
from scripts.evaluate_m49_generation import population,validate_checkpoint,write
from scripts.generate_generative import (
    run_generative_generation,_load_standardizers,_validate_generative_standardizers,
    _manifest_reference_ids,
)
from scripts.m47_generation_metrics import population_wasserstein,relative_spectrum_l1

PROTOCOL="dinat_modern_prior_repartition_v1"
CHANNELS=("rho.value","rhou.x","rhov.y","rhow.z","rhoE.value")
ENERGY_NAMES=("centered_total","solenoidal","dilatational","nonzero_derivative_null","zero_mode")
NODES=32**3
BATCH,STEPS,SEED=8,50,5678


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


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



def check_artifact(a,ids,keys):
    if (tuple(a["reference_ids"])!=ids or tuple(a["generated_ids"])!=keys
        or tuple(a["node_counts"])!=(NODES,)*len(ids) or tuple(a["channel_names"])!=CHANNELS
        or a["sampling_steps"]!=STEPS or a["sampling_seed"]!=SEED
        or a["sampling_solver"]!="heun" or a["sampling_method"]!="flow_ode"
        or a["sampling_eps"]!=0 or a["sampling_final_denoise"]
        or a["generated_reference_pairing"]):
        raise ValueError("generation tensor protocol differs from matched unique-grid Heun-50")


def run(args):
    run=args.run_dir.resolve()
    if run.name!="m49_pfull_rope_fp32_h128_l10_h4_seed42_blocked50":
        raise ValueError("use the periodic dense RoPE run, not the endpoint-inclusive or bias run")
    epoch=args.epoch
    sparse=args.sparse_p3.resolve()
    cfg=OmegaConf.load(run/"resolved_config.yaml")
    manifest=json.loads((run/"dataset_split_manifest.json").read_text())
    ids=_manifest_reference_ids(manifest,"validation")
    train=tuple(manifest["train_ids"])
    keys=tuple(f"gen_{i:06d}" for i in range(len(ids)))
    if (len(train)!=800 or len(ids)!=180 or cfg.data.periodic_endpoint_policy!="periodic_quotient"
        or str(cfg.model._target_)!="graph_attention.models.periodic_full_dit.PeriodicFullDiTGraphTransformer"
        or cfg.model.get("positional_encoding")!="rope"
        or tuple(cfg.model.get("rope_harmonics",()))!=(1,2,4,8,12)
        or int(cfg.model.hidden_dim)!=128 or int(cfg.model.num_layers)!=10 or int(cfg.model.num_heads)!=4
        or int(cfg.seed)!=42 or str(cfg.task._target_)!="graph_attention.tasks.FlowMatchingTask"):
        raise ValueError("dense architecture, task or frozen split changed")
    prov=collect_runtime_provenance()
    if prov["git"]["branch"]!="main" or prov["git"]["dirty"] is not False:
        raise ValueError("use a clean main checkout")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the matched dense generation")
    precision=dict(matmul_precision=torch.get_float32_matmul_precision(),
        allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        allow_tf32_cudnn=torch.backends.cudnn.allow_tf32)
    profile=json.loads(args.profile.read_text())
    fp=profile["fingerprint"]
    data=OmegaConf.to_container(cfg.data,resolve=True)
    ref_data=dict(fp["data"])
    # The dense launcher substitutes the main-checkout case path; the
    # original training launcher already requires byte-identical case files.
    if digest(data.pop("case_file"))!=digest(ref_data.pop("case_file")):
        raise ValueError("dense and sparse physical scales differ")
    scaler_path=run/"standardizers.pt"
    scaler_hash=digest(scaler_path)
    if (profile["protocol"]!=PROTOCOL or profile["fit_split"]!="train" or profile["count"]!=800
        or list(train)!=fp["train_ids"] or list(ids)!=fp["validation_ids"]
        or scaler_hash!=fp["scaler_sha256"]
        or scaler_hash!=cfg.generative.get("frozen_standardizers_sha256")
        or data!=ref_data or OmegaConf.to_container(cfg.task,resolve=True)!=fp["task"]):
        raise ValueError("dense prior fit does not match the frozen sparse task, data and scaler")
    a_s,a_d=amplitudes(profile["target_dilatational_fraction"])
    np.testing.assert_allclose([a_s,a_d],[profile["a_s"],profile["a_d"]],rtol=1e-12,atol=0)
    profile_sha=digest(args.profile)

    ds=instantiate(cfg.data)
    task=instantiate(cfg.task)
    if not isinstance(task,FlowMatchingTask) or not task.physical_nondimensionalization:
        raise ValueError("expected original nondimensional conservative FM task")
    inventory=dataset_sample_ids(ds)
    if inventory!=tuple(manifest["sample_ids"]):
        raise ValueError("snapshot inventory changed")
    lookup={sid:i for i,sid in enumerate(inventory)}
    mesh=ds[lookup[train[0]]].mesh
    coords=mesh.coords.cpu().numpy()
    grid=infer_cartesian_grid_3d(coords,periodic_endpoint_mode="none")
    if (grid.shape!=(32,32,32) or list(grid.shape)!=fp["mesh_shape"]
        or list(grid.spacing)!=fp["spacing_m"]
        or hashlib.sha256(coords.tobytes()).hexdigest()!=fp["mesh_coords_sha256"]):
        raise ValueError("dense and sparse unique mesh order or coordinates differ")
    scaler=_load_standardizers(scaler_path)
    _validate_generative_standardizers(scaler)
    if (tuple(scaler.train_sample_ids)!=train or tuple(scaler.inputs.channel_names)!=CHANNELS
        or not scaler.physical_nondimensionalization):
        raise ValueError("standardizer differs from fitted profile")

    ckpt=f"epoch_{epoch:04d}.pt"
    checkpoint=torch.load(run/ckpt,map_location="cpu",weights_only=True)
    model_class,policy=validate_checkpoint(checkpoint,cfg,epoch)
    checkpoint_provenance=checkpoint.get("runtime_provenance")
    del checkpoint
    control=run/"generations"/f"m49_validation_epoch_{epoch:04d}_heun50_seed5678"
    old=json.loads((control/"summary.json").read_text())
    if (old["source_checkpoint"]!=ckpt or old["source_checkpoint_epoch"]!=epoch-1
        or old["source_run_name"]!=run.name or old["model"]!=model_class
        or old["sampling_seed"]!=SEED or old["sampling_steps"]!=STEPS
        or old["sampling_solver"]!="heun" or old["sampling_method"]!="flow_ode"
        or old["reference_population"]!="validation" or old["generation_batch_size"]!=BATCH
        or old["initial_state_distribution"]!="standard_normal_at_t0"):
        raise ValueError("missing matched original Gaussian generation")
    old_metrics=json.loads((control/"physical_metrics.json").read_text())
    old_artifact=torch.load(control/"generated_validation.pt",map_location="cpu",weights_only=True)
    check_artifact(old_artifact,ids,keys)
    target=old_artifact["target_nondimensional"]
    del old_artifact

    sparse_meta=json.loads((sparse/"prior_trajectory.json").read_text())
    if (sparse_meta["protocol"]!=PROTOCOL or sparse_meta["arm"]!="a9"
        or sparse_meta["variant"]!="p3" or sparse_meta["epoch"]!=400
        or sparse_meta["profile_sha256"]!=profile_sha
        or tuple(sparse_meta["sample_ids"])!=ids or tuple(sparse_meta["generated_keys"])!=keys
        or sparse_meta["sampling_steps"]!=STEPS or sparse_meta["sampling_seed"]!=SEED
        or sparse_meta["sampling_solver"]!="heun" or sparse_meta["batch_size"]!=BATCH):
        raise ValueError("missing exact sparse A9 P3 source control")
    sparse_artifact=torch.load(sparse/"generated_validation.pt",map_location="cpu",weights_only=True)
    check_artifact(sparse_artifact,ids,keys)
    if not torch.equal(target,sparse_artifact["target_nondimensional"]):
        raise ValueError("dense and sparse reference fields differ")
    del sparse_artifact
    sparse_metrics=json.loads((sparse/"physical_metrics.json").read_text())
    source_keys=("iid__momentum_energy_real_helmholtz","repartition__momentum_energy_real_helmholtz",
                 "iid__mean_z","iid__centered_variance_z")
    with np.load(sparse/"prior_trajectory.npz",allow_pickle=False) as archive:
        sparse_source={k:archive[k].copy() for k in source_keys}
    if any(v.shape!=(len(ids),5) or not np.isfinite(v).all() for v in sparse_source.values()):
        raise ValueError("invalid sparse source control arrays")

    name=f"m49_dense_p3_epoch_{epoch:04d}_heun50_seed5678"
    dest=run/"generations"/name
    if dest.exists():
        raise FileExistsError(dest)
    device=torch.device("cuda")
    projector=RealHelmholtz(np.argsort(grid.linear_indices),device)
    scaler_device=scaler.to(device=device,dtype=torch.float32)
    mean=scaler_device.inputs.mean.reshape(5)
    scale=scaler_device.inputs.scale.reshape(5)
    np.testing.assert_array_equal(mean.cpu().numpy(),np.asarray(sparse_meta["scaler_mean"],dtype=np.float32))
    np.testing.assert_array_equal(scale.cpu().numpy(),np.asarray(sparse_meta["scaler_scale"],dtype=np.float32))
    cursor=0
    store={}
    max_source_errors={k:0. for k in source_keys}

    def append(key,value):
        store.setdefault(key,[]).append(value.cpu().numpy())

    def stats(z):
        mu=z.mean(dim=1)
        var=(z-mu[:,None,:]).square().mean(dim=1)
        return dict(mean_z=mu,centered_variance_z=var,mean_q_star=mu*scale+mean,
            centered_variance_q_star=var*scale.square(),
            momentum_energy_real_helmholtz=projector.energy(projector.decompose(z[...,1:4]*scale[1:4])))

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
        z=original.reshape(b,NODES,5)
        recolored=source.reshape(b,NODES,5)
        torch.testing.assert_close(recolored[...,[0,4]],z[...,[0,4]],rtol=0,atol=0)
        torch.testing.assert_close(recolored.mean(1),z.mean(1),rtol=1e-5,atol=2e-6)
        iid=stats(z)
        paired=dict(zip(source_keys,(e0,e1,iid["mean_z"],iid["centered_variance_z"]),strict=True))
        for key,value in paired.items():
            current=value.cpu().numpy()
            expected=sparse_source[key][cursor:end]
            np.testing.assert_allclose(current,expected,rtol=2e-5,atol=1e-7)
            max_source_errors[key]=max(max_source_errors[key],float(np.max(np.abs(current-expected))))
            append(key,value)
        rows=[]
        def observe(step,state):
            if step!=len(rows):
                raise ValueError("nonsequential accepted step")
            rows.append(stats(state.reshape(b,NODES,5)))
        result=task.sample_standardized(model,batch,initial_source=source,step_observer=observe,**kwargs)
        if len(rows)!=STEPS+1:
            raise ValueError("incomplete accepted-state trajectory")
        for key in rows[0]:
            append("rollout__"+key,torch.stack([row[key] for row in rows],dim=1))
        cursor=end
        print(f"Dense P3 epoch={epoch}: {cursor}/{len(ids)}",flush=True)
        return result

    generation_cfg=OmegaConf.create(dict(run_dir=str(run),checkpoint=ckpt,device="cuda",
        batch_size=BATCH,num_workers=4,overwrite=False,output_name=name,reference_split="validation",
        sampling=dict(steps=STEPS,method="flow_ode",solver="heun",sampling_eps=0.,final_denoise=False,seed=SEED)))
    run_generative_generation(generation_cfg,diagnostic_sampler=diagnostic,diagnostic_source_distribution=PROTOCOL)
    if cursor!=len(ids):
        raise ValueError("incomplete generated population")
    arrays={k:np.concatenate(v,axis=0) for k,v in store.items()}
    for key,a in arrays.items():
        if a.shape[0]!=len(ids) or not np.isfinite(a).all():
            raise ValueError(f"invalid trajectory array {key}")
    e0=arrays[source_keys[0]]
    e1=arrays[source_keys[1]]
    np.testing.assert_allclose(e1[:,1],e0[:,1]*a_s**2,rtol=2e-5,atol=1e-7)
    np.testing.assert_allclose(e1[:,2],e0[:,2]*a_d**2,rtol=2e-5,atol=1e-8)
    np.testing.assert_allclose(e1[:,3:],e0[:,3:],rtol=2e-4,atol=1e-8)
    with (dest/"prior_trajectory.npz.tmp").open("xb") as f:
        np.savez_compressed(f,**arrays)
    (dest/"prior_trajectory.npz.tmp").replace(dest/"prior_trajectory.npz")
    common=dict(protocol=PROTOCOL,variant="p3",arm="dense",epoch=epoch,
        source_checkpoint=ckpt,checkpoint_provenance=checkpoint_provenance,provenance=prov,
        control_generation=str(control),sparse_p3_control=str(sparse),profile=str(args.profile.resolve()),
        profile_sha256=profile_sha,sampling_steps=STEPS,sampling_seed=SEED,sampling_solver="heun",
        batch_size=BATCH,a_s=a_s,a_d=a_d,fp32_math_policy=precision,
        target_dilatational_fraction=profile["target_dilatational_fraction"],
        expected_active_dilatational_fraction=a_d**2/(2*a_s**2+a_d**2),
        observed_repartition_fraction=float(e1[:,2].mean()/(e1[:,1]+e1[:,2]).mean()),
        observed_centered_total_energy_ratio=float(e1[:,0].mean()/e0[:,0].mean()),
        matched_sparse_source_statistics=True,max_abs_source_statistic_errors=max_source_errors)
    write(dest/"prior_trajectory.json",dict(**common,sample_ids=list(ids),generated_keys=list(keys),
        times=[i/STEPS for i in range(STEPS+1)],channels=list(CHANNELS),
        scaler_mean=mean.cpu().tolist(),scaler_scale=scale.cpu().tolist(),
        real_helmholtz_energy_columns=list(ENERGY_NAMES),arrays="prior_trajectory.npz",
        momentum_units="squared nondimensional conservative momentum, not physical kinetic energy",
        statistics={k:dict(shape=list(v.shape),mean=v.mean(0,dtype=np.float64).tolist(),
                          std=v.std(0,ddof=1,dtype=np.float64).tolist()) for k,v in arrays.items()}))

    artifact=torch.load(dest/"generated_validation.pt",map_location="cpu",weights_only=True)
    check_artifact(artifact,ids,keys)
    if not torch.equal(artifact["target_nondimensional"],target):
        raise ValueError("generated reference fields differ from matched controls")
    native_cfg=OmegaConf.create(OmegaConf.to_container(cfg.data,resolve=True))
    native_cfg.periodic_endpoint_policy="keep"
    native=instantiate(native_cfg)
    if tuple(native.sample_ids)!=tuple(ds.sample_ids):
        raise ValueError("native dataset inventory differs")
    full_mesh=native[lookup[ids[0]]].mesh
    reduction=reduce_cartesian_endpoints(full_mesh,side=33)
    if not torch.equal(reduction.mesh.coords,mesh.coords):
        raise ValueError("retained mesh ordering changed")
    full_grid=infer_cartesian_grid_3d(full_mesh.coords.cpu().numpy(),periodic_endpoint_mode="drop_max")
    if full_grid.source_shape!=(33,33,33) or full_grid.shape!=(32,32,32):
        raise ValueError("unexpected native diagnostic grid")
    u_ref=float(load_case_definition(cfg.data.case_file).reference_scales["U_ref"].value)
    ref=lift_periodic_endpoints(target.reshape(-1,NODES,5),reduction).numpy()
    gen=lift_periodic_endpoints(artifact["generated_nondimensional"].reshape(-1,NODES,5),reduction).numpy()
    reference,rn=population(ref,ids,full_grid,CHANNELS,u_ref)
    generated,gn=population(gen,keys,full_grid,CHANNELS,u_ref)
    for m in (old_metrics,sparse_metrics):
        np.testing.assert_allclose(reference["velocity_energy_spectrum"]["E_m3_per_s2"],
            m["reference"]["velocity_energy_spectrum"]["E_m3_per_s2"],rtol=1e-7,atol=0)
        np.testing.assert_allclose(reference["mean_tke_m2_s2"],m["reference"]["mean_tke_m2_s2"],rtol=1e-7,atol=0)
    write(dest/"physical_metrics.json",dict(**common,reference_split="validation",
        comparison_mode="unpaired_population",model_class=model_class,model_node_count=NODES,
        periodic_endpoint_policy=policy,endpoint_values_lifted_for_diagnostics=True,
        reference=reference,generated=generated,
        one_point_wasserstein=population_wasserstein(rn,gn) if rn and gn else None,
        relative_spectrum_l1=relative_spectrum_l1(reference["velocity_energy_spectrum"],
                                                generated["velocity_energy_spectrum"])))
    print(f"Dense P3 complete: {dest}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--run-dir",type=Path)
    parser.add_argument("--profile",type=Path)
    parser.add_argument("--sparse-p3",type=Path)
    parser.add_argument("--epoch",type=int,default=300)
    args=parser.parse_args()
    if args.self_test:
        self_test()
    elif any(x is None for x in (args.run_dir,args.profile,args.sparse_p3)):
        parser.error("--run-dir, --profile and --sparse-p3 are required")
    else:
        run(args)


if __name__=="__main__":
    main()
