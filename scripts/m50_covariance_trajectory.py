"""M50.4: measure accepted Flow Matching states and instantaneous quadratic rates.

Use the existing task-owned Heun sampler and its observer. Reference linear
interpolants use the same iid sources and independent validation targets.
This is a probability-path comparison, not a paired reconstruction benchmark.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.m50_population_audit import canonical_indices, validate_m49_report
from scripts.m49_one_point_pdfs import CHANNELS

STEPS = 50
SEED = 5678
OBSERVE = (0, 1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 48, 49, 50)
BANDS = ("low_0_to_0.25", "middle_0.25_to_0.5",
         "high_0.5_to_1", "outside_nyquist_sphere")


def spectral_layout(shape, spacing):
    if len(shape) != 3 or len(spacing) != 3 or min(shape) < 2:
        raise ValueError("expected a 3D Cartesian grid")
    if not all(np.isfinite(h) and h > 0 for h in spacing):
        raise ValueError("invalid physical spacing")
    wave = np.stack(np.meshgrid(
        *(2*np.pi*np.fft.fftfreq(n, d=h) for n, h in zip(shape, spacing)),
        indexing="ij"), axis=-1)
    k2 = np.sum(wave**2, axis=-1)
    ratio = np.sqrt(k2) / min(np.pi/h for h in spacing)
    nonzero = k2 > 0
    bands = [(ratio < .25) & nonzero,
             (ratio >= .25) & (ratio < .5),
             (ratio >= .5) & (ratio <= 1.+1e-12),
             ratio > 1.+1e-12]
    if not np.array_equal(np.sum(bands, axis=0), nonzero.astype(int)):
        raise ValueError("Fourier bands do not partition nonzero modes")
    nyquist = np.zeros(shape, dtype=bool)
    for axis, n in enumerate(shape):
        if n % 2 == 0:
            s = [slice(None)]*3
            s[axis] = n//2
            nyquist[tuple(s)] = True
    return dict(shape=tuple(shape), wave=wave, k2=k2,
                bands=bands, nyquist=nyquist, count=int(np.prod(shape)))


def transform(state, layout, scales):
    x = np.asarray(state, dtype=np.float64)
    if x.ndim != 5 or x.shape[1:] != (*layout["shape"], 5) or not np.isfinite(x).all():
        raise ValueError("expected finite Cartesian standardized state [B,Nx,Ny,Nz,5]")
    means = x.mean(axis=(1, 2, 3))
    f = np.fft.fftn(x, axes=(1, 2, 3), norm="ortho")
    mom = f[..., 1:4] * scales[1:4]
    wave, k2 = layout["wave"], layout["k2"]
    dot = np.sum(mom * wave, axis=-1)
    longitudinal = wave * (dot / np.where(k2 > 0, k2, 1))[..., None]
    transverse = mom - longitudinal
    return means, f, mom, transverse, longitudinal


def bilinear(a, b, layout):
    """Quadratic polarization B(a,b), with Q(a)=B(a,a)."""
    ma, fa, pa, sa, da = a
    mb, fb, pb, sb, db = b
    n = layout["count"]
    def cross(x, y):
        return np.real(x.conj()*y) / n
    powers = cross(fa, fb)
    channel = np.stack([powers[:, mask].sum(axis=1)
                        for mask in layout["bands"]], axis=1)
    total = cross(pa, pb).sum(axis=-1)
    sol = cross(sa, sb).sum(axis=-1)
    dil = cross(da, db).sum(axis=-1)
    keep = ~layout["nyquist"]
    momentum = np.stack([
        np.stack([power[:, mask & keep].sum(axis=1) for power in (total, sol, dil)], axis=1)
        for mask in layout["bands"]], axis=1)
    if not np.allclose(momentum[..., 0], momentum[..., 1] + momentum[..., 2],
                       rtol=1e-10, atol=1e-12):
        raise ValueError("momentum Helmholtz bilinear closure failed")
    return dict(zero_mode_second_moment=ma*mb,
                within_snapshot_variance=channel.sum(axis=1),
                channel_band_power=channel,
                momentum_band_power=momentum,
                momentum_excluded_nyquist_power=total[:, layout["nyquist"]].sum(axis=1))


def observed(a, tangent, layout):
    q = bilinear(a, a, layout)
    rate = {k: 2*v for k, v in bilinear(a, tangent, layout).items()}
    q["zero_mode_mean"] = a[0]
    rate["zero_mode_mean"] = tangent[0]
    return q, rate


def linear_path(a, b, layout, t):
    """Empirical independent-source interpolation and derivative via polarization."""
    qa, qb, cross = bilinear(a, a, layout), bilinear(b, b, layout), bilinear(a, b, layout)
    q = {k: (1-t)**2*qa[k] + t*t*qb[k] + 2*t*(1-t)*cross[k] for k in qa}
    rate = {k: -2*(1-t)*qa[k] + 2*t*qb[k] + 2*(1-2*t)*cross[k] for k in qa}
    q["zero_mode_mean"] = (1-t)*a[0] + t*b[0]
    rate["zero_mode_mean"] = b[0] - a[0]
    return q, rate


def aggregate(records):
    """Population moments over equally weighted physical realizations."""
    result = {}
    for key in records[0][0]:
        q = np.concatenate([r[0][key] for r in records], axis=0)
        rate = np.concatenate([r[1][key] for r in records], axis=0)
        if not np.isfinite(q).all() or not np.isfinite(rate).all():
            raise ValueError("nonfinite trajectory diagnostic")
        result[key] = dict(mean=q.mean(axis=0).tolist(),
                           std=q.std(axis=0).tolist(),
                           mean_rate=rate.mean(axis=0).tolist(),
                           std_rate=rate.std(axis=0).tolist())
    m = np.asarray(result["zero_mode_mean"]["mean"])
    dm = np.asarray(result["zero_mode_mean"]["mean_rate"])
    second = np.asarray(result["zero_mode_second_moment"]["mean"])
    dsecond = np.asarray(result["zero_mode_second_moment"]["mean_rate"])
    result["zero_mode_population_variance"] = dict(
        mean=(second-m*m).tolist(), mean_rate=(dsecond-2*m*dm).tolist())
    return result


def main():
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from graph_attention.evaluation.spectra_3d import infer_cartesian_grid_3d
    from graph_attention.tasks import FlowMatchingTask
    from graph_attention.tasks.flow_matching import _model_velocity
    from graph_attention.utils.provenance import collect_runtime_provenance
    from scripts.evaluate_m49_generation import validate_checkpoint, write
    from scripts.generate_generative import run_generative_generation

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.epoch <= 1000 or not args.tag.replace("_","").isalnum():
        p.error("positive milestone epoch and unique alphanumeric/underscore tag required")
    run, out = args.run_dir.resolve(), args.output_dir.resolve()
    source = OmegaConf.load(run / "resolved_config.yaml")
    manifest = json.loads((run / "dataset_split_manifest.json").read_text())
    ids = tuple(manifest["validation_ids"])
    if len(ids) != 180 or len(manifest["train_ids"]) != 800:
        raise ValueError("expected M49 frozen validation population")
    ckpt = f"epoch_{args.epoch:04d}.pt"
    checkpoint = torch.load(run/ckpt, map_location="cpu", weights_only=True)
    model_class, policy = validate_checkpoint(checkpoint, source, args.epoch)
    del checkpoint
    with (run/ckpt).open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    ordinary = run / "generations" / f"m49_validation_epoch_{args.epoch:04d}_heun50_seed5678"
    metrics = json.loads((ordinary / "physical_metrics.json").read_text())
    summary = json.loads((ordinary / "summary.json").read_text())
    batch_size = int(OmegaConf.load(ordinary / "generation_config.yaml").batch_size)
    if (summary["source_checkpoint"] != ckpt or summary["source_checkpoint_epoch"] != args.epoch-1 or
            summary["source_run_name"] != run.name or summary["model"] != model_class or
            summary["sampling_steps"] != STEPS or summary["sampling_seed"] != SEED or
            summary["sampling_solver"] != "heun" or summary["reference_population"] != "validation"):
        raise ValueError("existing standard evaluation has different provenance")
    dataset = instantiate(source.data)
    idx = {sid:i for i,sid in enumerate(dataset.sample_ids)}
    mesh = dataset[idx[ids[0]]].mesh
    grid = infer_cartesian_grid_3d(mesh.coords.cpu().numpy(),
                                  periodic_endpoint_mode="drop_max" if policy=="keep" else "none")
    if grid.shape != (32,32,32):
        raise ValueError("expected unique M49 HIT cube")
    order = canonical_indices(grid)
    layout = spectral_layout(grid.shape, grid.spacing)
    n = mesh.num_nodes
    original = torch.load(ordinary/"generated_validation.pt", map_location="cpu", weights_only=True)
    generated_ids = tuple(f"gen_{i:06d}" for i in range(len(ids)))
    if (tuple(original["reference_ids"]) != ids or tuple(original["generated_ids"]) != generated_ids or
            tuple(original["node_counts"]) != (n,)*len(ids) or
            original["sampling_steps"] != STEPS or original["sampling_seed"] != SEED or
            original["sampling_solver"] != "heun" or original["sampling_method"] != "flow_ode" or
            original["generated_reference_pairing"]):
        raise ValueError("ordinary generation tensor protocol mismatch")
    topology_source = validate_m49_report(
        metrics, policy=policy, node_count=n, epoch=args.epoch,
        reference_ids=ids, generated_ids=generated_ids)
    del original
    coords = mesh.coords.detach().cpu()
    scalers = torch.load(run/"standardizers.pt", map_location="cpu", weights_only=True)
    channels = tuple(scalers["inputs"]["channel_names"])
    scales = scalers["inputs"]["scale"].detach().cpu().double().numpy().reshape(-1)
    if (tuple(c.split(".")[0] for c in channels) != CHANNELS or scales.shape != (5,)
            or np.any(scales <= 0) or not np.isfinite(scales).all()
            or tuple(scalers["train_sample_ids"]) != tuple(manifest["train_ids"])):
        raise ValueError("invalid frozen training standardizer")
    del dataset, scalers
    name = f"m50_covariance_e{args.epoch:04d}_heun50_{args.tag}"
    dest = run/"generations"/name
    out.mkdir(parents=True, exist_ok=False)
    if dest.exists():
        raise FileExistsError(dest)
    records = {step:{"generated":[], "linear_reference":[]} for step in OBSERVE}
    seen_ids = []

    def diagnostic_sampler(model, batch, *, task, **kwargs):
        if not isinstance(task, FlowMatchingTask) or batch.input_channels != channels:
            raise ValueError("expected frozen Flow Matching channel contract")
        b = batch.num_graphs
        if tuple((batch.ptr[1:] - batch.ptr[:-1]).tolist()) != (n,)*b:
            raise ValueError("unexpected mixed meshes")
        current = batch.source.coords.reshape(b,n,3)
        expected = coords.to(device=current.device, dtype=current.dtype)
        if not torch.equal(current, expected.expand_as(current)):
            raise ValueError("mesh order changed")
        ix = torch.as_tensor(order, dtype=torch.long, device=batch.inputs.device)
        def unique(x):
            return x.reshape(b,n,5).index_select(1,ix).reshape(b,*grid.shape,5).cpu().numpy()
        target = transform(unique(batch.inputs), layout, scales)
        initial = None

        def observe(step, state):
            nonlocal initial
            if step not in records:
                return
            t = step / STEPS
            a = transform(unique(state), layout, scales)
            if step == 0:
                initial = a
            if initial is None:
                raise RuntimeError("observer missed initial state")
            # Extra forward at the actual accepted state, not the Heun predictor.
            # Uses the task's own time/geometry/conditioning implementation.
            times = torch.full((b,), t, dtype=state.dtype, device=state.device)
            velocity = _model_velocity(model,batch,state,times,
                                       time_embedding_scale=task.time_embedding_scale)
            v = transform(unique(velocity), layout, scales)
            records[step]["generated"].append(observed(a, v, layout))
            records[step]["linear_reference"].append(linear_path(initial, target, layout, t))
        result = task.sample_standardized(model,batch,**kwargs,step_observer=observe)
        seen_ids.extend(batch.source.sample_ids)
        print(f"M50 observed {len(seen_ids)}/{len(ids)} reference keys", flush=True)
        return result

    cfg = OmegaConf.create(dict(run_dir=str(run),checkpoint=ckpt,device="cuda",
        batch_size=batch_size,num_workers=4,overwrite=False,output_name=name,
        reference_split="validation",sampling=dict(steps=STEPS,method="flow_ode",
        solver="heun",sampling_eps=0.,final_denoise=False,seed=SEED)))
    run_generative_generation(cfg,diagnostic_sampler=diagnostic_sampler,
        diagnostic_source_distribution="iid_standard_normal_model_nodes")
    if tuple(seen_ids) != ids:
        raise ValueError("observer did not cover frozen validation IDs in order")
    original = torch.load(ordinary/"generated_validation.pt", map_location="cpu", weights_only=True)
    observed_artifact = torch.load(dest/"generated_validation.pt", map_location="cpu", weights_only=True)
    if (tuple(original["reference_ids"]) != ids or tuple(observed_artifact["reference_ids"]) != ids
            or tuple(original["generated_ids"]) != tuple(observed_artifact["generated_ids"])
            or tuple(original["node_counts"]) != (n,)*180
            or tuple(observed_artifact["node_counts"]) != (n,)*180
            or not torch.equal(original["target_nondimensional"], observed_artifact["target_nondimensional"])):
        raise ValueError("ordinary and observed generation populations differ")
    diff = observed_artifact["generated_standardized"].double() - original["generated_standardized"].double()
    parity = dict(max_abs=float(diff.abs().max()), rms=float(diff.square().mean().sqrt()),
                  allclose_rtol_1e_4_atol_1e_4=bool(torch.allclose(
                      observed_artifact["generated_standardized"], original["generated_standardized"],
                      rtol=1e-4,atol=1e-4)))
    trajectory = {}
    for step, arms in records.items():
        for arm, rec in arms.items():
            if sum(len(r[0]["zero_mode_mean"]) for r in rec) != 180:
                raise ValueError(f"incomplete observer coverage at step {step}/{arm}")
        trajectory[str(step/STEPS)] = {arm:aggregate(rec) for arm, rec in arms.items()}
    write(out/"trajectory.json",dict(
        protocol="m50_covariance_trajectory_v1",run=run.name,epoch=args.epoch,
        model_class=model_class,endpoint_policy=policy,report_topology_source=topology_source,
        checkpoint=ckpt,checkpoint_sha256=digest,
        provenance=collect_runtime_provenance(),reference_ids=ids,steps=STEPS,sampling_seed=SEED,
        observation_steps=list(OBSERVE),extra_model_calls_per_batch=len(OBSERVE),
        channel_names=channels,training_scales=scales.tolist(),grid_shape=grid.shape,
        bands=BANDS,momentum_components=("total","solenoidal","dilatational"),
        state_space="standardized conservative fields; nonzero Fourier moments per unique spatial node",
        momentum_space="nondimensional momentum fluctuations via frozen channel scales, not physical velocity",
        momentum_nyquist_convention="exclude all even-grid Nyquist planes; report excluded power separately",
        reference_path="empirical linear interpolant using same iid sources and independent validation targets; not paired reconstruction",
        derivative="instantaneous quadratic derivative using learned velocity at accepted states; reference analytic derivative",
        terminal_reproduction=parity,ordinary_generation=str(ordinary),
        diagnostic_generation=str(dest),trajectory=trajectory))
    print(f"M50 trajectory complete {out/'trajectory.json'} parity={parity}",flush=True)


if __name__ == "__main__":
    main()
