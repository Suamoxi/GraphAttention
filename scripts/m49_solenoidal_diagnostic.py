"""M49 CPU postprocessing: diagnose missing solenoidal velocity amplitude.

No generated artifact is changed. Compare full velocity fluctuations,
Nyquist-plane-filtered fluctuations, transverse projections, and a single
population-calibrated rescaling of the transverse generated fields.
The last comparison is an oracle diagnostic, not an inference method.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.m49_one_point_pdfs import CHANNELS, EDGES, histogram


def kinetic_energy(u):
    return float(0.5 * np.mean(np.sum(u**2, axis=-1)))


def decompose(velocity, spacing):
    """Real Fourier projection; exclude ambiguous even-grid Nyquist planes.

    Removing any plane containing a Nyquist component ensures that the
    signed wave vector is odd under conjugation on every retained mode.
    Report the excluded energy separately from longitudinal energy.
    """
    u = np.asarray(velocity, dtype=np.float64)
    if u.ndim != 4 or u.shape[-1] != 3 or not np.isfinite(u).all():
        raise ValueError("expected finite Cartesian velocity [Nx,Ny,Nz,3]")
    if len(spacing) != 3 or not all(np.isfinite(h) and h > 0 for h in spacing):
        raise ValueError("invalid physical grid spacing")
    u = u - u.mean(axis=(0, 1, 2), keepdims=True)
    U = np.fft.fftn(u, axes=(0, 1, 2), norm="ortho")
    for axis, n in enumerate(u.shape[:3]):
        if n % 2 == 0:
            plane = [slice(None)] * 4
            plane[axis] = n // 2
            U[tuple(plane)] = 0
    wave = np.stack(np.meshgrid(
        *(2 * np.pi * np.fft.fftfreq(n, d=h)
          for n, h in zip(u.shape[:3], spacing)), indexing="ij"), axis=-1)
    k2 = np.sum(wave**2, axis=-1)
    dot = np.sum(wave * U, axis=-1)
    longitudinal = wave * (dot / np.where(k2 > 0, k2, 1))[..., None]
    transverse = U - longitudinal

    def real_inverse(a):
        field = np.fft.ifftn(a, axes=(0, 1, 2), norm="ortho")
        if np.max(np.abs(field.imag)) > 1e-10 * max(1.0, np.max(np.abs(field.real))):
            raise ValueError("non-real inverse Helmholtz transform")
        return field.real

    filtered = real_inverse(U)
    sol = real_inverse(transverse)
    dil = real_inverse(longitudinal)
    total, retained, ks, kd = map(kinetic_energy, (u, filtered, sol, dil))
    if not np.isclose(retained, ks + kd, rtol=1e-10, atol=1e-12):
        raise ValueError("Helmholtz energy closure failure")
    if retained > total + 1e-10 * max(1.0, total):
        raise ValueError("filter increased energy")
    return u, filtered, sol, dict(
        total=total, retained=retained, solenoidal=ks, dilatational=kd,
        excluded_nyquist=total-retained,
    )


def population(state, grid, u_ref):
    from graph_attention.evaluation.spectra_3d import scatter_to_grid_3d
    from scripts.m47_6_spatial_metrics import helmholtz_spectrum

    shape = (len(state), *grid.shape, 3)
    raw, filtered, sol = (np.empty(shape, dtype=np.float64) for _ in range(3))
    energy, spectra = [], []
    for i, q in enumerate(state):
        if not np.isfinite(q).all() or np.any(q[:, 0] <= 0):
            raise ValueError("nonfinite conservative field or nonpositive density")
        u = np.stack([scatter_to_grid_3d(u_ref * q[:, j].astype(np.float64) /
                                        q[:, 0], grid)
                      for j in (1, 2, 3)], axis=-1)
        raw[i], filtered[i], sol[i], e = decompose(u, grid.spacing)
        energy.append(e)
        spectra.append(helmholtz_spectrum(filtered[i], grid, k_bins=16))
    keys = ("E_total_m3_per_s2", "E_solenoidal_m3_per_s2",
            "E_dilatational_m3_per_s2")
    spectrum = {"k_rad_per_m": spectra[0]["k_rad_per_m"]}
    for key in keys:
        spectrum[key] = np.mean([s[key] for s in spectra], axis=0).tolist()
    return dict(raw=raw, filtered=filtered, solenoidal=sol), dict(
        per_sample_tke_m2_s2=energy,
        mean_tke_m2_s2={k: float(np.mean([e[k] for e in energy])) for k in energy[0]},
        filtered_spectrum=spectrum,
    )


def pdfs(fields, norm, *, scale=1.0):
    return {name: histogram(fields[..., i] * scale, norm[name]["mean"], norm[name]["std"])
            for i, name in enumerate(("u", "v", "w"))}


def main():
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from graph_attention.data.case_definition import load_case_definition
    from graph_attention.evaluation.spectra_3d import infer_cartesian_grid_3d
    from graph_attention.utils.provenance import collect_runtime_provenance

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, nargs="+", default=[250, 500, 1000])
    p.add_argument("--steps", type=int, nargs="+", default=[50])
    args = p.parse_args()
    root = args.root.resolve()
    reports = sorted(root.glob(
        "training/*/generations/m49_validation_epoch_*_heun*_seed5678/physical_metrics.json"))
    records, grids = [], {}
    ref_ids = None
    normalization = None
    canonical_raw = None
    for report in reports:
        dest, run = report.parent, report.parents[2]
        metrics = json.loads(report.read_text())
        if metrics["epoch"] not in args.epochs or metrics["sampling_steps"] not in args.steps:
            continue
        a = torch.load(dest / "generated_validation.pt", map_location="cpu", weights_only=True)
        ids = tuple(a["reference_ids"])
        manifest = json.loads((run / "dataset_split_manifest.json").read_text())
        if ids != tuple(manifest["validation_ids"]) or len(ids) != 180:
            raise ValueError(f"validation manifest mismatch: {dest}")
        if ref_ids is None:
            ref_ids = ids
        if ids != ref_ids or tuple(a["generated_ids"]) != tuple(f"gen_{i:06d}" for i in range(180)):
            raise ValueError(f"population mismatch: {dest}")
        if tuple(c.split(".")[0] for c in a["channel_names"]) != CHANNELS:
            raise ValueError(f"unexpected conservative channel semantics: {dest}")
        if (a["sampling_seed"] != 5678 or a["sampling_solver"] != "heun"
                or a["sampling_method"] != "flow_ode"
                or a["sampling_steps"] != metrics["sampling_steps"]):
            raise ValueError(f"sampling protocol mismatch: {dest}")
        n = a["node_counts"][0]
        if tuple(a["node_counts"]) != (n,) * 180:
            raise ValueError("expected fixed HIT mesh")
        if run not in grids:
            source = OmegaConf.load(run / "resolved_config.yaml")
            policy = str(source.data.get("periodic_endpoint_policy", "keep"))
            if policy not in ("keep", "drop_max", "periodic_quotient"):
                raise ValueError("unsupported endpoint policy")
            dataset = instantiate(source.data)
            index = {sid: i for i, sid in enumerate(dataset.sample_ids)}
            mesh = dataset[index[ids[0]]].mesh
            mode = "drop_max" if policy == "keep" else "none"
            grid = infer_cartesian_grid_3d(mesh.coords.cpu().numpy(), periodic_endpoint_mode=mode)
            case = load_case_definition(source.data.case_file)
            u_ref = float(case.reference_scales["U_ref"].value)
            if grid.shape != (32, 32, 32) or np.prod(grid.source_shape) != n:
                raise ValueError("unexpected HIT mesh")
            grids[run] = grid, u_ref, policy
            del dataset
        grid, u_ref, policy = grids[run]
        ref, ref_stats = population(a["target_nondimensional"].reshape(180, n, 5).numpy(), grid, u_ref)
        gen, gen_stats = population(a["generated_nondimensional"].reshape(180, n, 5).numpy(), grid, u_ref)
        if normalization is None:
            canonical_raw = ref["raw"].copy()
            normalization = {
                name: dict(mean=float(ref["raw"][..., i].mean()),
                           std=float(ref["raw"][..., i].std()))
                for i, name in enumerate(("u", "v", "w"))
            }
        if not np.allclose(ref["raw"], canonical_raw, rtol=1e-5, atol=1e-5):
            raise ValueError(f"reference fields differ after Cartesian mapping: {dest}")
        ref_ks = ref_stats["mean_tke_m2_s2"]["solenoidal"]
        gen_ks = gen_stats["mean_tke_m2_s2"]["solenoidal"]
        if gen_ks <= 0 or ref_ks <= 0:
            raise ValueError("positive solenoidal population energy required")
        alpha = float(np.sqrt(ref_ks / gen_ks))
        for fields, stats in ((ref, ref_stats), (gen, gen_stats)):
            stats["pdfs"] = {name: pdfs(field, normalization)
                             for name, field in fields.items()}
        gen_stats["oracle_corrected_solenoidal"] = dict(
            alpha=alpha, mean_tke_m2_s2=alpha**2 * gen_ks,
            pdfs=pdfs(gen["solenoidal"], normalization, scale=alpha),
            k_rad_per_m=gen_stats["filtered_spectrum"]["k_rad_per_m"],
            E_solenoidal_m3_per_s2=(alpha**2 * np.asarray(
                gen_stats["filtered_spectrum"]["E_solenoidal_m3_per_s2"])).tolist(),
        )
        records.append(dict(run=run.name, epoch=metrics["epoch"], steps=a["sampling_steps"],
                            endpoint_policy=policy, generation=str(dest.relative_to(root)),
                            reference=ref_stats, generated=gen_stats))
        print(f"Projection: {run.name} E{metrics['epoch']} Heun{a['sampling_steps']} alpha={alpha:.5f}",
              flush=True)
        del a, ref, gen
    if not records:
        raise ValueError("no matching completed validation reports")
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    result = dict(protocol="m49_solenoidal_oracle_v1", reference_ids=ref_ids,
                  provenance=collect_runtime_provenance(), bin_edges=EDGES.tolist(),
                  normalization_m_per_s=normalization,
                  field_definition="velocity fluctuations about each realization's spatial mean",
                  filter="exclude every even-grid Nyquist plane for real Fourier projection",
                  energy_units="m^2/s^2", pdf_coordinate="common reference raw fluctuation z-score",
                  spectral_range="existing 16-bin Nyquist sphere on filtered fields",
                  oracle_warning="one alpha per evaluation fitted to validation reference solenoidal TKE; diagnostic only",
                  evaluations=records)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(out)
    print(f"Saved {len(records)} evaluations to {out}", flush=True)


if __name__ == "__main__":
    main()
