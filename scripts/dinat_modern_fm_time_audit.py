"""Time-resolved FM drift and accepted-state audit on the frozen periodic HIT split.

No training, modified integration, or full-field trajectory storage. The
teacher path uses the exact same sample-keyed Gaussian source as the rollout
but is NOT an assumed generated/reference reconstruction pairing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

STEPS = 50
SEED = 5678
BATCH = 8
CHANNELS = ("rho.value", "rhou.x", "rhov.y", "rhow.z", "rhoE.value")
BANDS = ("all_nonzero", "0<|n|<=4", "4<|n|<=8", "8<|n|<=16", "|n|>16")
COMPONENTS = ("total", "solenoidal", "dilatational")


class MomentumFFT:
    """Parseval-normalized FFT on the native unique 32^3 periodic grid.

    Fourier projection is diagnostic only. Integer wave numbers suffice
    because the mesh is cubic; Nyquist convention matches the M47 FFT.
    """
    def __init__(self, order, device, n=32, dtype=torch.float32):
        self.n = n
        self.order = torch.as_tensor(order, dtype=torch.long, device=device)
        if self.order.shape != (n**3,) or not torch.equal(
            self.order.sort().values, torch.arange(n**3, device=device)
        ):
            raise ValueError("invalid unique Cartesian node permutation")
        k = torch.fft.fftfreq(n, d=1/n, device=device, dtype=dtype)
        wave = torch.stack(torch.meshgrid(k, k, k, indexing="ij"), dim=-1)
        radius = torch.linalg.vector_norm(wave, dim=-1)
        self.unit = wave / radius.clamp_min(1)[...,None]
        self.masks = tuple(m.flatten() for m in (
            radius > 0, (radius > 0) & (radius <= 4),
            (radius > 4) & (radius <= 8),
            (radius > 8) & (radius <= 16), radius > 16,
        ))

    def transform(self, v):
        if v.ndim != 3 or v.shape[1:] != (self.n**3, 3):
            raise ValueError("expected [batch,n^3,3] vector field")
        v = v - v.mean(dim=1, keepdim=True)
        v = v.index_select(1,self.order).reshape(-1,self.n,self.n,self.n,3)
        f = torch.fft.fftn(v, dim=(1,2,3), norm="forward")
        long = (f * self.unit).sum(dim=-1)
        return f, long

    def reduce(self, total, dil):
        # component, then radial band; signed cross-production is allowed.
        values = torch.stack((total,total-dil,dil),dim=1).flatten(start_dim=2)
        return torch.stack([values[...,mask].sum(dim=-1) for mask in self.masks],dim=-1)

    def energy(self, modes):
        f, long = modes
        return self.reduce(.5*f.abs().square().sum(dim=-1), .5*long.abs().square())

    def production(self, state, drift):
        f, long = state
        g, long_g = drift
        return self.reduce((f.conj()*g).real.sum(dim=-1),
                           (long.conj()*long_g).real)


# The H1 audit also uses the exact real-compatible projector shared by H1
# inputs and P1-P3. Preserve the historical bands separately.
REAL_COMPONENTS = ("centered_total","solenoidal","dilatational",
                   "nonzero_derivative_null","zero_mode")

def real_momentum_rate(modes,drift_modes):
    production=[(x.conj()*v).real.sum(dim=(1,2,3,4))
                for x,v in zip(modes,drift_modes,strict=True)]
    sol,dil,null=production
    zero=(modes[2][:,0,0,0,:].conj()*drift_modes[2][:,0,0,0,:]).real.sum(-1)
    null=null-zero
    return torch.stack((sol+dil+null,sol,dil,null,zero),dim=-1)


def centered(x):
    return x - x.mean(dim=1,keepdim=True)


def state_stats(z, mean, scale, fft):
    mu = z.mean(dim=1)
    var = centered(z).square().mean(dim=1)
    modes = fft.transform(z[...,1:4]*scale[1:4])
    result = dict(mean_z=mu, centered_variance_z=var,
                  mean_q_star=mu*scale+mean,
                  centered_variance_q_star=var*scale.square(),
                  momentum_energy_q_star2=fft.energy(modes))
    return result, modes


def teacher_stats(z, pred, target, mean, scale, fft):
    result, state_modes = state_stats(z,mean,scale,fft)
    err = pred-target
    err_mean = err.mean(dim=1)
    centered_state = centered(z)
    p = centered(pred)
    v = centered(target)
    pred_modes = fft.transform(pred[...,1:4]*scale[1:4])
    target_modes = fft.transform(target[...,1:4]*scale[1:4])
    error_modes = (pred_modes[0]-target_modes[0],pred_modes[1]-target_modes[1])
    result.update(
        drift_mse_z=err.square().mean(dim=1),
        drift_centered_mse_z=centered(err).square().mean(dim=1),
        drift_zero_mode_mse_z=err_mean.square(),
        target_drift_mse_scale_z=target.square().mean(dim=1),
        predicted_mean_drift_q_star=pred.mean(dim=1)*scale,
        target_mean_drift_q_star=target.mean(dim=1)*scale,
        predicted_centered_variance_rate_z=2*(centered_state*p).mean(dim=1),
        target_centered_variance_rate_z=2*(centered_state*v).mean(dim=1),
        predicted_momentum_energy_rate_q_star2=fft.production(state_modes,pred_modes),
        target_momentum_energy_rate_q_star2=fft.production(state_modes,target_modes),
        momentum_drift_error_energy_q_star2=fft.energy(error_modes),
        momentum_target_drift_energy_q_star2=fft.energy(target_modes),
    )
    return result


def terminal_stats(z, mean, scale, fft, u_ref):
    q = z*scale+mean
    rho = q[...,0:1]
    if not torch.isfinite(q).all() or (rho<=0).any():
        raise ValueError("nonfinite terminal state or nonpositive density")
    internal = q[...,4] - .5*q[...,1:4].square().sum(dim=-1)/rho.squeeze(-1)
    if (internal<=0).any():
        raise ValueError("terminal state is thermodynamically inadmissible")
    vel = u_ref*q[...,1:4]/rho
    energy = fft.energy(fft.transform(vel))
    return dict(velocity_energy_m2_s2=energy,
                tke_m2_s2=.5*centered(vel).square().sum(dim=-1).mean(dim=1),
                mean_velocity_m_s=vel.mean(dim=1))


def self_test():
    n=32
    fft=MomentumFFT(torch.arange(n**3),"cpu",n=n,dtype=torch.float64)
    x=torch.arange(n,dtype=torch.float64)*2*torch.pi/n
    wave=x.cos()[:,None,None].expand(n,n,n).reshape(1,-1)
    u=torch.stack((2*wave,3*wave,torch.zeros_like(wave)),dim=-1)
    f=fft.transform(u)
    energy=fft.energy(f)
    torch.testing.assert_close(energy[0,:,0],torch.tensor([3.25,2.25,1.],dtype=u.dtype))
    torch.testing.assert_close(energy[...,0],energy[...,1:].sum(-1))
    torch.testing.assert_close(fft.production(f,fft.transform(2*u)),4*energy)
    torch.testing.assert_close(fft.energy(fft.transform(u+9)),energy)
    z=torch.cat((wave[...,None],u,wave[...,None]),dim=-1)
    mean=torch.zeros(5,dtype=z.dtype)
    scale=torch.ones(5,dtype=z.dtype)
    r=teacher_stats(z,2*z,z,mean,scale,fft)
    torch.testing.assert_close(r["drift_mse_z"],
                               r["drift_centered_mse_z"]+r["drift_zero_mode_mse_z"])
    torch.testing.assert_close(r["predicted_centered_variance_rate_z"],
                               4*r["centered_variance_z"])
    torch.testing.assert_close(r["predicted_momentum_energy_rate_q_star2"],4*energy)
    torch.testing.assert_close(r["target_momentum_energy_rate_q_star2"],2*energy)
    r=teacher_stats(z,z,z,mean,scale,fft)
    torch.testing.assert_close(r["drift_mse_z"],torch.zeros_like(r["drift_mse_z"]))
    from graph_attention.geometry.periodic_helmholtz import RealHelmholtz
    real=RealHelmholtz(torch.arange(n**3),"cpu",n=n,dtype=torch.float64)
    modes=real.decompose(u)
    e=real.energy(modes)
    torch.testing.assert_close(e[0,:3],torch.tensor([3.25,2.25,1.],dtype=u.dtype))
    torch.testing.assert_close(real_momentum_rate(modes,real.decompose(2*u)),4*e)
    print("FM time audit analytic tests passed",flush=True)


def append_times(store,prefix,rows):
    if len(rows)!=STEPS+1:
        raise ValueError("expected every accepted time including t=0")
    for key in rows[0]:
        x=torch.stack([r[key] for r in rows],dim=1).cpu().numpy()
        store.setdefault(prefix+"__"+key,[]).append(x)


def append_terminal(store,prefix,row):
    for key,x in row.items():
        store.setdefault(prefix+"__"+key,[]).append(x.cpu().numpy())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def run_audit(args):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from graph_attention.data.case_definition import load_case_definition
    from graph_attention.evaluation.spectra_3d import infer_cartesian_grid_3d
    from graph_attention.tasks import FlowMatchingTask
    from graph_attention.tasks.flow_matching import _flow_problem, _deterministic_sampling_source
    from graph_attention.training.data_pipeline import (
        GraphTaskCollator, make_loader, dataset_sample_ids, task_batch_to_device,
    )
    from graph_attention.training.model_factory import instantiate_controlled_model
    from graph_attention.utils.provenance import collect_runtime_provenance
    from scripts.generate_generative import (
        _load_standardizers, _validate_generative_standardizers, _manifest_reference_ids,
    )
    from scripts.train_generative import _forward_model
    from scripts.evaluate_m49_generation import validate_checkpoint, write

    run=args.run_dir.resolve()
    arm=run.name.split("_")[2]
    h1=arm=="h1"
    if h1:
        if args.epoch not in (350,400,450,500):
            raise ValueError("H1 requires epoch 350/400/450/500")
    elif arm not in ("a0","a2","a7") or args.epoch not in (400,450,475):
        raise ValueError("expected A0/A2/A7 at epoch 400/450/475")
    dest=run/"generations"/f"m49_validation_epoch_{args.epoch:04d}_heun50_seed5678"
    out=dest/"fm_time_audit.json"
    arrays_path=dest/"fm_time_audit.npz"
    if out.exists() or arrays_path.exists():
        raise FileExistsError("audit output already exists; preserve previous results")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the matched generation protocol")
    device=torch.device("cuda")
    provenance=collect_runtime_provenance()
    if provenance["git"]["branch"]!="dinat-modernization" or provenance["git"]["dirty"] is not False:
        raise ValueError("expected clean modernization branch")
    cfg=OmegaConf.load(run/"resolved_config.yaml")
    if h1 and (str(cfg.task._target_)!="graph_attention.tasks.FlowMatchingTask"
               or cfg.model.get("helmholtz_momentum_scale") is None
               or cfg.model.get("rope_direction_scheme")!="tetrahedral"):
        raise ValueError("expected H1 with the original Gaussian FM task")
    manifest=json.loads((run/"dataset_split_manifest.json").read_text())
    ids=_manifest_reference_ids(manifest,"validation")
    if len(ids)!=180 or len(manifest["train_ids"])!=800 or cfg.data.periodic_endpoint_policy!="periodic_quotient":
        raise ValueError("expected frozen periodic validation population")
    ckpt_name=f"epoch_{args.epoch:04d}.pt"
    summary=json.loads((dest/"summary.json").read_text())
    old_metrics=json.loads((dest/"physical_metrics.json").read_text())
    if (summary["source_checkpoint"]!=ckpt_name or summary["source_checkpoint_epoch"]!=args.epoch-1
        or summary["source_run_name"]!=run.name or summary["reference_population"]!="validation"
        or summary["sampling_steps"]!=STEPS or summary["sampling_seed"]!=SEED
        or summary["sampling_method"]!="flow_ode" or summary["sampling_solver"]!="heun"
        or summary["generation_batch_size"]!=BATCH or summary["generated_reference_pairing"]
        or old_metrics["epoch"]!=args.epoch or old_metrics["source_checkpoint"]!=ckpt_name):
        raise ValueError("existing generation protocol differs")
    if h1 and summary.get("initial_state_distribution")!="standard_normal_at_t0":
        raise ValueError("H1 audit must reproduce the original Gaussian source")
    artifact=torch.load(dest/"generated_validation.pt",map_location="cpu",weights_only=True)
    keys=tuple(f"gen_{i:06d}" for i in range(len(ids)))
    if (tuple(artifact["reference_ids"])!=ids or tuple(artifact["generated_ids"])!=keys
        or tuple(artifact["node_counts"])!=(32768,)*len(ids)
        or tuple(artifact["channel_names"])!=CHANNELS
        or artifact["sampling_steps"]!=STEPS or artifact["sampling_seed"]!=SEED
        or artifact["sampling_method"]!="flow_ode" or artifact["sampling_solver"]!="heun"
        or artifact["sampling_eps"]!=0 or artifact["sampling_final_denoise"]
        or artifact["generated_reference_pairing"]):
        raise ValueError("saved field artifact differs from matched protocol")

    dataset=instantiate(cfg.data)
    task=instantiate(cfg.task)
    if not isinstance(task,FlowMatchingTask):
        raise TypeError("expected existing straight-path FlowMatchingTask")
    scaler_path=run/"standardizers.pt"
    scaler=_load_standardizers(scaler_path)
    _validate_generative_standardizers(scaler)
    if (tuple(scaler.train_sample_ids)!=tuple(manifest["train_ids"])
        or scaler.physical_nondimensionalization!=task.physical_nondimensionalization
        or not scaler.physical_nondimensionalization
        or tuple(scaler.inputs.channel_names)!=CHANNELS):
        raise ValueError("scaler differs from the frozen training protocol")
    lookup={sid:i for i,sid in enumerate(dataset_sample_ids(dataset))}
    indices=[lookup[sid] for sid in ids]
    loader=make_loader(dataset,indices,batch_size=BATCH,num_workers=4,
                       collator=GraphTaskCollator(task,dataset.field_catalog,cfg.geometry),
                       shuffle=False,seed=int(cfg.seed))
    mesh=dataset[indices[0]].mesh
    grid=infer_cartesian_grid_3d(mesh.coords.cpu().numpy(),periodic_endpoint_mode="none")
    if grid.shape!=(32,32,32) or not np.allclose(grid.spacing,grid.spacing[0],rtol=1e-6,atol=0):
        raise ValueError("expected the unique cubic periodic HIT mesh")
    order=np.argsort(grid.linear_indices)
    fft=MomentumFFT(order,device)
    if h1:
        from graph_attention.geometry.periodic_helmholtz import RealHelmholtz
        real=RealHelmholtz(order,device)
    u_ref=float(load_case_definition(cfg.data.case_file).reference_scales["U_ref"].value)
    probe=scaler.transform(next(iter(loader)))
    model,_=instantiate_controlled_model(cfg.model,task.make_model_probe(task.make_validation_problem(probe)),
                                         seed=int(cfg.seed))
    model=model.to(device=device,dtype=torch.float32)
    checkpoint=torch.load(run/ckpt_name,map_location="cpu",weights_only=True)
    validate_checkpoint(checkpoint,cfg,args.epoch)
    if h1:
        weight=checkpoint["model_state_dict"].get("helmholtz_input.projection.weight")
        if weight is None or tuple(weight.shape)!=(128,6) or not torch.isfinite(weight).all():
            raise ValueError("expected the trained H1 feature projection")
    model.load_state_dict(checkpoint["model_state_dict"],strict=True)
    checkpoint_provenance=checkpoint.get("runtime_provenance")
    del checkpoint
    model.eval()
    scaler_device=scaler.to(device=device,dtype=torch.float32)
    mean=scaler_device.inputs.mean.reshape(5)
    scale=scaler_device.inputs.scale.reshape(5)
    expected_generated=artifact["generated_standardized"].reshape(180,32768,5)
    expected_reference=artifact["target_nondimensional"].reshape(180,32768,5)
    store={}
    cursor=0
    parity=True
    with torch.inference_mode():
        for host in loader:
            batch=task_batch_to_device(host,device=device,dtype=torch.float32)
            scaled=scaler_device.transform(batch)
            b=scaled.num_graphs
            end=cursor+b
            if (tuple(batch.source.sample_ids)!=ids[cursor:end]
                or tuple((batch.ptr[1:]-batch.ptr[:-1]).tolist())!=(32768,)*b):
                raise ValueError("validation loader order or grid changed")
            torch.testing.assert_close(batch.inputs.reshape(b,32768,5).cpu(),
                                       expected_reference[cursor:end],rtol=1e-6,atol=1e-7)
            x1=scaled.inputs.reshape(b,32768,5)
            source=_deterministic_sampling_source(scaled,SEED,keys[cursor:end])
            rows=[]
            def observe(step,state):
                if step!=len(rows):
                    raise ValueError("nonsequential accepted step")
                z=state.reshape(b,32768,5)
                row,_=state_stats(z,mean,scale,fft)
                if h1:
                    row["momentum_energy_real_helmholtz"]=real.energy(
                        real.decompose(z[...,1:4]*scale[1:4]))
                rows.append(row)
            end_state=task.sample_standardized(
                model,scaled,steps=STEPS,method="flow_ode",solver="heun",
                sampling_eps=0.,final_denoise=False,sampling_seed=SEED,
                sampling_keys=keys[cursor:end],initial_source=source,step_observer=observe,
            ).reshape(b,32768,5)
            append_times(store,"rollout",rows)
            old=expected_generated[cursor:end].to(device)
            diff=end_state-old
            parity=parity and bool(torch.allclose(end_state,old,rtol=1e-4,atol=1e-4))
            append_terminal(store,"parity",dict(rms_z=diff.square().mean(dim=(1,2)).sqrt(),
                                                max_abs_z=diff.abs().amax(dim=(1,2))))
            append_terminal(store,"generated_terminal",terminal_stats(end_state,mean,scale,fft,u_ref))
            if h1:
                append_terminal(store,"saved_generated_terminal",terminal_stats(old,mean,scale,fft,u_ref))
                append_terminal(store,"parity",dict(
                    mean_momentum_error_q_star=(end_state[...,1:4].mean(1)-old[...,1:4].mean(1))*scale[1:4]))
            append_terminal(store,"reference_terminal",terminal_stats(x1,mean,scale,fft,u_ref))
            rows=[]
            for step in range(STEPS+1):
                times=torch.full((b,),step/STEPS,device=device,dtype=scaled.inputs.dtype)
                problem=_flow_problem(scaled,times,source,time_embedding_scale=task.time_embedding_scale)
                pred=_forward_model(model,problem).reshape(b,32768,5)
                z=problem.inputs.reshape(b,32768,5)
                target=problem.targets.reshape(b,32768,5)
                row=teacher_stats(z,pred,target,mean,scale,fft)
                if h1:
                    modes=real.decompose(z[...,1:4]*scale[1:4])
                    predicted=real.decompose(pred[...,1:4]*scale[1:4])
                    exact=real.decompose(target[...,1:4]*scale[1:4])
                    row.update(
                        momentum_energy_real_helmholtz=real.energy(modes),
                        predicted_momentum_energy_rate_real_helmholtz=real_momentum_rate(modes,predicted),
                        target_momentum_energy_rate_real_helmholtz=real_momentum_rate(modes,exact),
                        momentum_drift_error_energy_real_helmholtz=real.energy(
                            tuple(p-v for p,v in zip(predicted,exact,strict=True))),
                        momentum_target_drift_energy_real_helmholtz=real.energy(exact))
                rows.append(row)
            append_times(store,"teacher",rows)
            cursor=end
            print(f"{arm} epoch={args.epoch} samples={cursor}/{len(ids)}",flush=True)
    if cursor!=len(ids):
        raise ValueError("incomplete audit")
    arrays={k:np.concatenate(v,axis=0) for k,v in store.items()}
    for key,a in arrays.items():
        if a.shape[0]!=len(ids) or not np.isfinite(a).all():
            raise ValueError(f"invalid audit array {key}")
    # Reference interpolation and actual rollout must have precisely the same
    # t=0 statistics. Check the quadratic moment and band-energy conventions.
    for key in ("mean_z","centered_variance_z","momentum_energy_q_star2"):
        np.testing.assert_allclose(arrays["rollout__"+key][:,0],
                                   arrays["teacher__"+key][:,0],rtol=1e-6,atol=1e-7)
    for prefix in ("teacher","rollout"):
        e=arrays[prefix+"__momentum_energy_q_star2"]
        np.testing.assert_allclose(e[...,0],e[...,1:].sum(-1),rtol=2e-5,atol=1e-8)
        np.testing.assert_allclose(e[:,:,0,:],e[:,:,1,:]+e[:,:,2,:],rtol=2e-5,atol=1e-8)
    np.testing.assert_allclose(arrays["teacher__drift_mse_z"],
        arrays["teacher__drift_centered_mse_z"]+arrays["teacher__drift_zero_mode_mse_z"],
        rtol=2e-5,atol=1e-7)
    # Keep the original strict elementwise gate unchanged. H1 additionally
    # qualifies a bounded statistical reproduction as a DISTINCT outcome.
    # This never relabels a strict parity failure as a strict pass.
    statistical_parity=None
    statistical_checks=None
    if h1:
        np.testing.assert_allclose(arrays["rollout__momentum_energy_real_helmholtz"][:,0],
                                   arrays["teacher__momentum_energy_real_helmholtz"][:,0],
                                   rtol=2e-5,atol=1e-8)
        for prefix in ("rollout","teacher"):
            e=arrays[prefix+"__momentum_energy_real_helmholtz"]
            np.testing.assert_allclose(e[...,0],e[...,1:4].sum(-1),rtol=2e-5,atol=1e-8)
        statistical_checks=dict(
            rms_z_le_2e_4=bool(np.max(arrays["parity__rms_z"])<=2e-4),
            max_abs_z_le_2e_3=bool(np.max(arrays["parity__max_abs_z"])<=2e-3),
            mean_momentum_abs_le_2e_5=bool(np.max(np.abs(arrays["parity__mean_momentum_error_q_star"]))<=2e-5),
            terminal_tke_rtol_2e_4_atol_1e_3=bool(np.allclose(
                arrays["generated_terminal__tke_m2_s2"],arrays["saved_generated_terminal__tke_m2_s2"],
                rtol=2e-4,atol=1e-3)),
            terminal_velocity_band_energy_rtol_5e_3_atol_1e_3=bool(np.allclose(
                arrays["generated_terminal__velocity_energy_m2_s2"],
                arrays["saved_generated_terminal__velocity_energy_m2_s2"],rtol=5e-3,atol=1e-3)),
            terminal_mean_velocity_rtol_2e_4_atol_5e_4=bool(np.allclose(
                arrays["generated_terminal__mean_velocity_m_s"],
                arrays["saved_generated_terminal__mean_velocity_m_s"],rtol=2e-4,atol=5e-4)))
        statistical_parity=all(statistical_checks.values())
    accepted=statistical_parity if h1 else parity
    for label, sample_ids in (("reference",ids),("generated",keys)):
        records={r["sample_id"]:r for r in old_metrics[label]["per_sample"]}
        tke=arrays[label+"_terminal__tke_m2_s2"]
        e=arrays[label+"_terminal__velocity_energy_m2_s2"]
        np.testing.assert_allclose(tke,e[:,0,0],rtol=2e-5,atol=1e-4)
        ref=np.asarray([records[sid]["tke_m2_s2"] for sid in sample_ids])
        if label=="reference":
            np.testing.assert_allclose(tke,ref,rtol=2e-4,atol=1e-3)
        elif h1:
            statistical_checks["archived_tke_rtol_2e_4_atol_1e_3"]=bool(
                np.allclose(tke,ref,rtol=2e-4,atol=1e-3))
            statistical_parity=all(statistical_checks.values())
            accepted=statistical_parity
        elif parity:
            np.testing.assert_allclose(tke,ref,rtol=2e-4,atol=1e-3)
    # Store per-snapshot arrays separately; the existing collector supports npz.
    # Publish summary last. Do not write full fields or alter existing metrics.
    temp=arrays_path.with_suffix(".npz.tmp")
    with temp.open("xb") as f:
        np.savez_compressed(f,**arrays)
    temp.replace(arrays_path)
    stats={}
    for key,a in arrays.items():
        stats[key]=dict(shape=list(a.shape),mean=a.mean(axis=0,dtype=np.float64).tolist(),
                        std=a.std(axis=0,ddof=1,dtype=np.float64).tolist())
    status=("complete" if parity and accepted else
            "complete_statistical_parity_only" if accepted else "terminal_parity_failed")
    result=dict(protocol="dinat_modern_fm_time_audit_v1",status=status,
                arm=arm,epoch=args.epoch,source_checkpoint=ckpt_name,run=str(run),
                source_generation_provenance=summary["runtime_provenance"],
                source_checkpoint_provenance=checkpoint_provenance,provenance=provenance,
                scaler_sha256=digest(scaler_path),manifest_sha256=digest(run/"dataset_split_manifest.json"),
                frozen_scaler_sha256=cfg.generative.get("frozen_standardizers_sha256"),
                sample_ids=list(ids),generated_keys=list(keys),channels=list(CHANNELS),
                scaler_mean=mean.cpu().tolist(),scaler_scale=scale.cpu().tolist(),
                times=[i/STEPS for i in range(STEPS+1)],sampling_seed=SEED,
                sampling_steps=STEPS,sampling_solver="heun",batch_size=BATCH,
                time_embedding_scale=task.time_embedding_scale,u_ref_m_s=u_ref,
                spectral_bands=list(BANDS),spectral_components=list(COMPONENTS),
                spectral_normalization="half centered mean square; integer modes including corners; zero mode excluded",
                momentum_units="nondimensional conservative momentum squared, not velocity TKE",
                drift_error="MSE versus paired straight-path target, includes irreducible conditional variance",
                moment_rate="derivative of centered variance or half Fourier mean square w.r.t. FM time",
                pairing="same Gaussian key for diagnostic interpolation and generation; no reconstruction pairing",
                terminal_parity_allclose_rtol_1e_4_atol_1e_4=parity,
                arrays=arrays_path.name,statistics=stats)
    if h1:
        result.update(
            real_helmholtz_energy_columns=list(REAL_COMPONENTS),
            real_helmholtz_policy="Nyquist symbols zero per axis; report seven derivative-null modes separately; zero mode relative to standardizer mean",
            terminal_statistical_parity=statistical_parity,
            terminal_statistical_checks=statistical_checks)
    write(out,result)
    print(f"Audit={out}; per-sample arrays={arrays_path}; strict parity={parity}; statistical parity={statistical_parity}",flush=True)
    if not accepted:
        raise RuntimeError("terminal parity qualification failed; diagnostic saved; do not pool with original generations")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--run-dir",type=Path)
    parser.add_argument("--epoch",type=int)
    args=parser.parse_args()
    if args.self_test:
        self_test()
    elif args.run_dir is None or args.epoch is None:
        parser.error("--run-dir and --epoch required")
    else:
        run_audit(args)


if __name__=="__main__":
    main()
