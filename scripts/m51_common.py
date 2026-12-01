"""Frozen M49 periodic HIT contract and reusable M50-P/M51 evaluation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from graph_attention.data.case_definition import load_case_definition
from graph_attention.data.periodic_endpoints import reduce_cartesian_endpoints, lift_periodic_endpoints
from graph_attention.evaluation.spectra_3d import infer_cartesian_grid_3d
from graph_attention.utils.provenance import collect_runtime_provenance
from scripts.audit_m49_global_integrals import check_split, sha256
from scripts.evaluate_m49_generation import json_safe, population, write
from scripts.generate_generative import _load_standardizers, _validate_generative_standardizers
from scripts.m47_generation_metrics import population_wasserstein, relative_spectrum_l1
from scripts.m49_one_point_pdfs import CHANNELS, EDGES, columns
from scripts.m50_population_audit import canonical_indices, pdf_population, add_physical_energies, write_report, QUANTILES

REPO = Path(__file__).resolve().parents[1]
SPLIT = REPO/"configs/splits/m49_hit_les_forced_blocked50.json"
PERIODIC = "m49_dinat_periodic_relative_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
NODES = 32**3
STEPS = 50
SEED = 5678
PRIOR_SEED = 9173
GEN_IDS = tuple(f"gen_{i:06d}" for i in range(180))
STATE_CHANNELS = ("rho.value","rhou.x","rhov.y","rhow.z","rhoE.value")
NAMES = {"a":"m51_a_mean_fluctuation_periodic_h128_l10_h4_b8_a2_seed42_blocked50",
         "b":"m51_b_trigonometric_periodic_h128_l10_h4_b8_a2_seed42_blocked50"}


def contract(run):
    cfg = OmegaConf.load(run/"resolved_config.yaml")
    manifest = json.loads((run/"dataset_split_manifest.json").read_text())
    split = json.loads(SPLIT.read_text())
    check_split(manifest,split)
    if set(manifest.get("excluded_ids",[])) != set(split.get("excluded_ids",[])):
        raise ValueError("excluded split membership differs")
    if (str(cfg.data.case_id) != "HIT_LES_FORCED"
            or str(cfg.data.get("periodic_endpoint_policy")) != "periodic_quotient"
            or tuple(cfg.data.field_names) != CHANNELS
            or str(cfg.model._target_).rsplit(".",1)[-1] != "AlternatingDilatedGeometricDiT"
            or bool(cfg.model.use_absolute_coordinate_embedding)
            or not cfg.task.physical_nondimensionalization):
        raise ValueError("expected frozen periodic relative-only M49 HIT contract")
    scalers = _load_standardizers(run/"standardizers.pt")
    _validate_generative_standardizers(scalers)
    if (tuple(scalers.train_sample_ids) != tuple(manifest["train_ids"])
            or tuple(scalers.inputs.channel_names) != STATE_CHANNELS
            or not scalers.physical_nondimensionalization):
        raise ValueError("unexpected frozen standardizers")
    return cfg,manifest,scalers


def prior_table(audit_path,cfg,manifest):
    """Read only the training population from the qualified FP64 integral audit."""
    a = json.loads(Path(audit_path).read_text())
    if (a["protocol"] != "m49_global_integrals_periodic_unique_v1"
            or a["split_sha256"] != sha256(SPLIT)
            or a["mesh_sha256"] != sha256(Path(str(cfg.data.mesh_file)))
            or a["case_sha256"] != sha256(Path(str(cfg.data.case_file)))
            or tuple(a["channels"]) != CHANNELS or a["unique_node_count"] != NODES):
        raise ValueError("global-integral audit is not qualified for this mesh/case/split")
    train = a["reference"]["train"]
    records = train["per_snapshot"]
    if tuple(r["sample_id"] for r in records) != tuple(manifest["train_ids"]):
        raise ValueError("global prior is not the exact training population")
    if not all(r["finite_unique"] and r["thermodynamic_invalid_fraction"] == 0 for r in records):
        raise ValueError("invalid training prior realization")
    means = np.asarray([r["mean_nondimensional"] for r in records],dtype=np.float64)
    if means.shape != (800,5) or not np.isfinite(means).all() or not np.all(means[:,0] > 0):
        raise ValueError("invalid global mean table")
    mass = float(means[:,0].mean())
    if np.max(np.abs(means[:,0]-mass)) > 1e-10*mass:
        raise ValueError("density invariant not established on training population")
    # Only density is fixed. Keep momentum and total energy from the SAME
    # training row to preserve their empirical joint distribution.
    means[:,0] = mass
    return means


def standardized_prior(means, scalers):
    # Match the FP32 affine inverse used by the generic generation runner.
    offset = scalers.inputs.mean.float().double().cpu().numpy()
    scale = scalers.inputs.scale.float().double().cpu().numpy()
    return (np.asarray(means,dtype=np.float64)-offset)/scale


def prior_indices(keys, population_size, seed=PRIOR_SEED):
    """Sample with replacement independently of noise and validation IDs."""
    if population_size <= 0 or any(not isinstance(k,str) or not k for k in keys):
        raise ValueError("invalid prior sampling keys")
    return np.asarray([int.from_bytes(hashlib.blake2b(
        f"{seed}:m51_joint_train_mean:{key}".encode(),digest_size=8).digest(),"little") % population_size
        for key in keys],dtype=np.int64)


def prior_record(means, manifest):
    indices = prior_indices(GEN_IDS,len(means))
    return dict(seed=PRIOR_SEED, distribution="uniform joint training rows with replacement; fixed mass",
                generated_ids=list(GEN_IDS), train_sample_ids=[manifest["train_ids"][i] for i in indices],
                target_mean_nondimensional=means[indices].tolist())


def generation_config(run,epoch,name):
    return OmegaConf.create(dict(run_dir=str(run),checkpoint=f"epoch_{epoch:04d}.pt",
        device="cuda",batch_size=8,num_workers=4,overwrite=False,output_name=name,
        reference_split="validation",sampling=dict(steps=STEPS,method="flow_ode",
        solver="heun",sampling_eps=0.,final_denoise=False,seed=SEED)))


def read_generation(path,manifest):
    a = torch.load(path/"generated_validation.pt",map_location="cpu",weights_only=True)
    if (tuple(a["reference_ids"]) != tuple(manifest["validation_ids"])
            or tuple(a["generated_ids"]) != GEN_IDS or tuple(a["node_counts"]) != (NODES,)*180
            or tuple(a["channel_names"]) != STATE_CHANNELS
            or a["sampling_steps"] != STEPS or a["sampling_seed"] != SEED
            or a["sampling_solver"] != "heun" or a["sampling_method"] != "flow_ode"
            or a["generated_reference_pairing"]):
        raise ValueError("generation violates fixed comparison protocol")
    for key in ("generated_standardized","generated_nondimensional","target_nondimensional"):
        if a[key].shape != (180*NODES,5) or a[key].dtype != torch.float32:
            raise ValueError("unexpected frozen tensor shape/dtype")
    return a


def evaluation_mesh(cfg,manifest):
    full_cfg = OmegaConf.create(OmegaConf.to_container(cfg.data,resolve=True))
    full_cfg.periodic_endpoint_policy = "keep"
    dataset = instantiate(full_cfg)
    first = dataset[tuple(dataset.sample_ids).index(manifest["validation_ids"][0])]
    reduction = reduce_cartesian_endpoints(first.mesh,side=33)
    reduced = instantiate(cfg.data)
    actual = reduced[tuple(reduced.sample_ids).index(first.sample_id)].mesh
    if not torch.equal(actual.coords,reduction.mesh.coords):
        raise ValueError("unexpected unique-node ordering")
    grid = infer_cartesian_grid_3d(first.mesh.coords.cpu().numpy(),periodic_endpoint_mode="drop_max")
    u_ref = float(load_case_definition(cfg.data.case_file).reference_scales["U_ref"].value)
    return reduction,grid,u_ref


def evaluate(artifact,cfg,manifest,dest,*,metadata,desired_means=None):
    """Same native-lift, spectral and PDF conventions as the M49/M50 reports."""
    dest.mkdir(parents=True,exist_ok=True)
    reduction,grid,u_ref = evaluation_mesh(cfg,manifest)
    order = canonical_indices(grid)
    ref = lift_periodic_endpoints(artifact["target_nondimensional"].reshape(180,NODES,5),reduction).numpy()
    gen = lift_periodic_endpoints(artifact["generated_nondimensional"].reshape(180,NODES,5),reduction).numpy()
    ref_phys,rn = population(ref,artifact["reference_ids"],grid,STATE_CHANNELS,u_ref)
    gen_phys,gn = population(gen,GEN_IDS,grid,STATE_CHANNELS,u_ref)
    ref_phys = add_physical_energies(ref_phys,artifact["reference_ids"])
    gen_phys = add_physical_energies(gen_phys,GEN_IDS)
    canonical_ref = ref[:,order,:]
    canonical_gen = gen[:,order,:]
    result = dict(protocol="m50_m51_periodic_population_v1",**metadata,
                  provenance=collect_runtime_provenance(REPO),reference_split="validation",
                  comparison_mode="unpaired_reference_population",model_node_count=NODES,
                  periodic_endpoint_policy="periodic_quotient",endpoint_values_lifted_for_diagnostics=True,
                  sampling_steps=STEPS,sampling_seed=SEED,sampling_solver="heun",
                  reference=ref_phys,generated=gen_phys,
                  one_point_wasserstein=population_wasserstein(rn,gn) if rn and gn else None,
                  relative_spectrum_l1=relative_spectrum_l1(ref_phys["velocity_energy_spectrum"],
                                                           gen_phys["velocity_energy_spectrum"]))
    if desired_means is not None:
        actual = canonical_gen.mean(axis=1,dtype=np.float64)
        residual = actual-np.asarray(desired_means)
        result["global_mean_adherence"] = dict(
            channel_names=list(CHANNELS),target_mean_nondimensional=np.asarray(desired_means).tolist(),
            achieved_mean_nondimensional=actual.tolist(),max_abs=np.max(np.abs(residual),axis=0).tolist(),
            rms=np.sqrt(np.mean(residual**2,axis=0)).tolist())
    write(dest/"physical_metrics.json",result)
    if np.isfinite(canonical_gen).all() and (canonical_gen[...,0] > 0).all():
        normalization = {name:dict(mean=float(np.mean(x,dtype=np.float64)),
                                   std=float(np.std(x,dtype=np.float64)))
                         for name,x in columns(canonical_ref)}
        pdf = pdf_population(canonical_gen,GEN_IDS,normalization)
        write_report(dest/"snapshot_statistics.json.gz",json_safe(dict(
            protocol="m50_snapshot_pdf_v1",population="generated",**metadata,
            normalization=normalization,bin_edges=EDGES.tolist(),quantile_levels=list(QUANTILES),
            node_weighting="uniform on unique 32^3 Cartesian nodes",
            comparison="unpaired populations",pdf=pdf,physical=gen_phys)))
        write(dest/"snapshot_audit_status.json",{"status":"complete"})
    else:
        write(dest/"snapshot_audit_status.json",{"status":"invalid_density_or_nonfinite"})
    print(f"COMPLETE {dest/'physical_metrics.json'}",flush=True)
    return result
