"""Directional physical statistics of saved periodic HIT modernization populations.

CPU-only postprocessing. No model execution, projection, clipping, or pairing
of generated and reference fields. Reuse M49's exact native-grid reduction,
physical velocity convention and angular spectral tensor diagnostic.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DIRECTIONS = (
    (1, 0, 0), (0, 1, 0), (0, 0, 1),
    (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1),
    (0, 1, 1), (0, 1, -1),
    (1, 1, 1), (1, -1, 1), (1, 1, -1), (-1, 1, 1),
)
PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
SECTORS = ("axis_like", "face_diagonal_like", "body_diagonal_like", "other")
LAGS = np.arange(1, 17)
KEYS = ("R_LL_m2_s2", "R_TT_m2_s2", "S2_LL_m2_s2", "S2_TT_m2_s2")


def direction_geometry(spacing):
    """Integer lattice offsets and their actual physical distances."""
    h = np.asarray(spacing, dtype=np.float64)
    if h.shape != (3,) or not np.isfinite(h).all() or np.any(h <= 0):
        raise ValueError("invalid physical grid spacing")
    d = np.asarray(DIRECTIONS)
    physical = d * h[None, :]
    lengths = np.linalg.norm(physical, axis=1)
    return d, physical / lengths[:, None], lengths[:, None] * LAGS[None, :]


def directional(velocity, spacing):
    """Symmetric periodic velocity covariance, via the Wiener-Khinchin identity.

    R_TT and S2_TT are averages of TWO transverse components, not their sum.
    All dimensional statistics use physical m/s, per-snapshot mean removal,
    uniform unique-node weights and no window. The increment statistic is
    2*(R(0)-R(r)); correlations retain their physical amplitude.
    """
    u = np.asarray(velocity, dtype=np.float64)
    if u.ndim != 4 or u.shape[-1] != 3 or min(u.shape[:3]) < 32 or not np.isfinite(u).all():
        raise ValueError("expected finite periodic [Nx,Ny,Nz,3], min side 32")
    d, e, r = direction_geometry(spacing)
    offsets = d[:, None, :] * LAGS[None, :, None]
    idx = tuple(offsets[..., a] % u.shape[a] for a in range(3))
    u = u - u.mean(axis=(0, 1, 2), keepdims=True)
    U = np.fft.fftn(u, axes=(0, 1, 2), norm="ortho")
    RL = np.zeros(offsets.shape[:2])
    RL0 = np.zeros(len(d))
    trace = np.zeros_like(RL)
    trace0 = 0.0
    for i, j in PAIRS:
        corr = np.fft.ifftn((U[..., i] * U[..., j].conj()).real).real
        weight = e[:, i] * e[:, j] * (1 if i == j else 2)
        RL += weight[:, None] * corr[idx]
        RL0 += weight * corr[0, 0, 0]
        if i == j:
            trace += corr[idx]
            trace0 += corr[0, 0, 0]
    RT = (trace - RL) / 2
    RT0 = (trace0 - RL0) / 2
    DL = 2 * (RL0[:, None] - RL)
    DT = 2 * (RT0[:, None] - RT)
    tolerance = 1e-10 * max(trace0, 1.)
    if min(DL.min(), DT.min(), RL0.min(), RT0.min()) < -tolerance:
        raise ValueError("negative increment variance or zero-lag covariance")
    return dict(R_LL_m2_s2=RL, R_TT_m2_s2=RT,
                S2_LL_m2_s2=np.maximum(DL, 0), S2_TT_m2_s2=np.maximum(DT, 0),
                R_LL_zero_m2_s2=RL0, R_TT_zero_m2_s2=RT0,
                tke_m2_s2=float(trace0/2))


def self_test():
    """Analytic longitudinal and transverse waves, plus direct-roll parity."""
    n = 32
    x = 2*np.pi*np.arange(n)/n
    wave = np.broadcast_to(np.cos(x)[:, None, None], (n, n, n))
    u = np.stack((2*wave, 3*wave, np.zeros_like(wave)), axis=-1)
    row = directional(u, (1., 1., 1.))
    np.testing.assert_allclose(row["R_LL_m2_s2"][0], 2*np.cos(x[1:17]), atol=1e-12)
    np.testing.assert_allclose(row["S2_TT_m2_s2"][0], 4.5*(1-np.cos(x[1:17])), atol=1e-12)
    np.testing.assert_allclose(row["tke_m2_s2"], 3.25, atol=1e-12)
    u = np.random.default_rng(42).normal(size=(n,n,n,3))
    row = directional(u, (0.25,)*3)
    d, e, _ = direction_geometry((0.25,)*3)
    for i in range(len(d)):
        for j in (0, 5, 15):
            delta = np.roll(u, tuple(d[i]*LAGS[j]), axis=(0,1,2)) - u
            long = np.einsum("...i,i->...", delta, e[i])
            dl = np.mean(long**2)
            dt = (np.mean(np.sum(delta**2, axis=-1))-dl)/2
            np.testing.assert_allclose(row["S2_LL_m2_s2"][i,j], dl, atol=1e-12)
            np.testing.assert_allclose(row["S2_TT_m2_s2"][i,j], dt, atol=1e-12)
    print("Directional analytic and direct-roll tests passed", flush=True)


def safe_ratio(a, b):
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)


def population(values, ids, grid, u_ref, original_records):
    from scripts.m47_6_spatial_metrics import physical_velocity
    from scripts.m47_7_covariance_metrics import spectral_tensor_audit

    rows, angular_rows, tke = [], [], []
    expected = {r["sample_id"]: r for r in original_records}
    spectral_grid = None
    for state, sid in zip(values, ids, strict=True):
        q = np.asarray(state, dtype=np.float64)
        if not np.isfinite(q).all() or np.any(q[:,0] <= 0):
            raise ValueError(f"{sid}: nonfinite state or nonpositive density")
        if np.any(q[:,4] - np.sum(q[:,1:4]**2, axis=1)/(2*q[:,0]) <= 0):
            raise ValueError(f"{sid}: thermodynamically inadmissible state")
        v = physical_velocity(q, grid, u_ref)
        row = directional(v, grid.spacing)
        np.testing.assert_allclose(row["tke_m2_s2"], expected[sid]["tke_m2_s2"],
                                   rtol=1e-9, atol=1e-9)
        tke.append(row["tke_m2_s2"])
        rows.append(row)
        audit = spectral_tensor_audit(v, grid, bins=16)
        counts = np.asarray([audit["angular_sectors"][s]["mode_count_per_shell"]
                             for s in SECTORS])
        E = np.asarray([audit["angular_sectors"][s]["E_total_m3_per_s2"] for s in SECTORS])
        L = np.asarray([audit["angular_sectors"][s]["E_longitudinal_m3_per_s2"] for s in SECTORS])
        np.testing.assert_array_equal(counts.sum(0), audit["mode_count_per_shell"])
        np.testing.assert_allclose(E.sum(0), audit["E_total_m3_per_s2"], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(L.sum(0), audit["E_longitudinal_m3_per_s2"], rtol=1e-10, atol=1e-12)
        metadata = (audit["k_rad_per_m"], counts.tolist())
        if spectral_grid is not None and spectral_grid != metadata:
            raise ValueError("angular bins changed across snapshots")
        spectral_grid = metadata
        angular_rows.append(np.stack((E,L,E-L)))
    if len(rows) != len(expected) or len(rows) != 180:
        raise ValueError("expected full 180-snapshot population")
    curves = {}
    for key in (*KEYS, "R_LL_zero_m2_s2", "R_TT_zero_m2_s2"):
        a = np.asarray([r[key] for r in rows])
        curves[key] = dict(mean=a.mean(0).tolist(), std=a.std(0,ddof=1).tolist(),
                           per_sample=a.tolist())
    for name in ("LL", "TT"):
        for prefix in ("R", "S2"):
            a = np.asarray([r[f"{prefix}_{name}_m2_s2"] for r in rows])
            denom = np.asarray([r[f"R_{name}_zero_m2_s2"] for r in rows])[...,None]
            ratio = safe_ratio(a, denom if prefix == "R" else 2*denom)
            curves[f"{prefix}_{name}_normalized"] = dict(
                mean=np.mean(ratio,axis=0).tolist(), per_sample=ratio.tolist())
    spectra = np.asarray(angular_rows)  # sample, [total,longitudinal,transverse], sector, shell
    mean = spectra.mean(axis=0)
    counts = np.asarray(spectral_grid[1])
    per_mode = safe_ratio(mean, counts[None,...])
    shell_per_mode = safe_ratio(mean.sum(axis=1), counts.sum(axis=0)[None,:])
    # Relative to the full shell mean per Fourier mode, not the sector sum.
    anisotropy = safe_ratio(per_mode, shell_per_mode[:,None,:])
    return dict(sample_ids=list(ids), tke_m2_s2=tke, directional=curves,
                angular=dict(k_rad_per_m=spectral_grid[0], sectors=list(SECTORS),
                             components=["total","longitudinal","transverse"],
                             mode_count_per_shell=counts.tolist(),
                             mean_spectral_density_m3_s2=mean.tolist(),
                             std_spectral_density_m3_s2=spectra.std(0,ddof=1).tolist(),
                             per_sample_spectral_density_m3_s2=spectra.tolist(),
                             relative_mean_energy_per_mode=anisotropy.tolist(),
                             longitudinal_fraction_ratio_of_means=safe_ratio(mean[1],mean[0]).tolist()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--epoch", type=int)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    if args.run_dir is None or args.epoch not in (350,375,400,425,450,475,500):
        p.error("provide --run-dir and a 350-500 epoch milestone (step 25)")
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from graph_attention.data.case_definition import load_case_definition
    from graph_attention.data.periodic_endpoints import reduce_cartesian_endpoints, lift_periodic_endpoints
    from graph_attention.evaluation.spectra_3d import infer_cartesian_grid_3d
    from graph_attention.utils.provenance import collect_runtime_provenance
    from scripts.evaluate_m49_generation import write

    run = args.run_dir.resolve()
    arm = run.name.split("_")[2]
    if arm not in ("a2","a7"):
        raise ValueError("directional comparison is restricted to A2 and A7")
    dest = run/"generations"/f"m49_validation_epoch_{args.epoch:04d}_heun50_seed5678"
    out = dest/"directional_metrics.json"
    if out.exists():
        raise FileExistsError(out)
    manifest = json.loads((run/"dataset_split_manifest.json").read_text())
    source = OmegaConf.load(run/"resolved_config.yaml")
    if source.data.periodic_endpoint_policy != "periodic_quotient":
        raise ValueError("expected original periodic quotient protocol")
    artifact = torch.load(dest/"generated_validation.pt",map_location="cpu",weights_only=True)
    summary = json.loads((dest/"summary.json").read_text())
    original_metrics = json.loads((dest/"physical_metrics.json").read_text())
    expected_ckpt = f"epoch_{args.epoch:04d}.pt"
    if (summary["source_checkpoint"] != expected_ckpt
        or summary["source_checkpoint_epoch"] != args.epoch-1
        or summary["source_run_name"] != run.name
        or summary["reference_population"] != "validation"
        or original_metrics["source_checkpoint"] != expected_ckpt
        or original_metrics["epoch"] != args.epoch
        or artifact["sampling_seed"] != 5678 or artifact["sampling_steps"] != 50
        or artifact["sampling_solver"] != "heun" or artifact["sampling_method"] != "flow_ode"
        or artifact["generated_reference_pairing"]
        or tuple(artifact["reference_ids"]) != tuple(manifest["validation_ids"])
        or len(manifest["train_ids"]) != 800
        or tuple(artifact["generated_ids"]) != tuple(f"gen_{i:06d}" for i in range(180))
        or tuple(artifact["node_counts"]) != (32768,)*180
        or tuple(artifact["channel_names"]) != ("rho.value","rhou.x","rhov.y","rhow.z","rhoE.value")):
        raise ValueError("saved generation differs from the frozen M49 protocol")
    dataset = instantiate(source.data)
    idx = {sid:i for i,sid in enumerate(dataset.sample_ids)}
    sid = artifact["reference_ids"][0]
    mesh = dataset[idx[sid]].mesh
    native_cfg = OmegaConf.create(OmegaConf.to_container(source.data,resolve=True))
    native_cfg.periodic_endpoint_policy = "keep"
    native = instantiate(native_cfg)
    if tuple(native.sample_ids) != tuple(dataset.sample_ids):
        raise ValueError("native and quotient dataset inventories differ")
    full_mesh = native[idx[sid]].mesh
    reduction = reduce_cartesian_endpoints(full_mesh,side=33)
    if not torch.equal(reduction.mesh.coords,mesh.coords):
        raise ValueError("native retained node order differs from generated fields")
    grid = infer_cartesian_grid_3d(full_mesh.coords.cpu().numpy(),periodic_endpoint_mode="drop_max")
    if grid.source_shape != (33,33,33) or grid.shape != (32,32,32):
        raise ValueError("expected the native HIT grid")
    if not np.allclose(grid.spacing, grid.spacing[0], rtol=1e-6, atol=0):
        raise ValueError("expected cubic periodic HIT spacing")
    u_ref = float(load_case_definition(source.data.case_file).reference_scales["U_ref"].value)
    d, _, r = direction_geometry(grid.spacing)
    result = dict(protocol="dinat_modern_directional_v1", arm=arm, epoch=args.epoch,
                  source_checkpoint=expected_ckpt, generation=str(dest),
                  source_generation_provenance=summary["runtime_provenance"],
                  provenance=collect_runtime_provenance(), spacing_m=list(grid.spacing),
                  u_ref_m_s=u_ref, directions=d.tolist(),
                  direction_family=["axis"]*3+["face_diagonal"]*6+["body_diagonal"]*4,
                  separation_m=r.tolist(), lag_cells=LAGS.tolist(),
                  interpretation="unpaired populations; transverse is per component; centered velocity; periodic FFT; compare directions at matched physical separation")
    for label, key, ids in (
        ("reference","target_nondimensional",artifact["reference_ids"]),
        ("generated","generated_nondimensional",artifact["generated_ids"]),
    ):
        q = artifact[key].reshape(180,32768,5)
        values = lift_periodic_endpoints(q,reduction).numpy()
        result[label] = population(values,ids,grid,u_ref,original_metrics[label]["per_sample"])
        del values
    write(out,result)
    print(f"Directional metrics={out}",flush=True)


if __name__ == "__main__":
    main()
