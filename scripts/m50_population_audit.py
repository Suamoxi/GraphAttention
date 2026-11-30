"""M50.1/2: frozen split statistics and unpaired per-snapshot PDFs.

Read the original CFD data through the frozen M49 task, and reuse completed
generation artifacts and physical reports. No training, sampling or scaler fit.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path

import numpy as np

from scripts.m49_one_point_pdfs import CHANNELS, EDGES, columns, histogram

VARIABLES = (*CHANNELS, "u", "v", "w")
PDF_MODES = ("raw", "centered", "standardized")
QUANTILES = (0.01, 0.05, 0.5, 0.95, 0.99)
BASELINE = "m49_dinat_dit_fp32_h128_l10_h4_b8_a2_seed42_blocked50"


def canonical_indices(grid):
    """Stored-node indices in unique Cartesian C order, irrespective of exporter order."""
    order = np.argsort(grid.linear_indices).reshape(grid.source_shape)
    if grid.periodic_endpoint_mode == "drop_max":
        order = order[:-1, :-1, :-1]
    if order.shape != grid.shape:
        raise ValueError("inconsistent Cartesian grid")
    return order.reshape(-1)


def validate_m49_report(metrics, *, policy, node_count, epoch, reference_ids, generated_ids):
    """Validate modern reports and the historical fixed 33^3 evaluator.

    The legacy evaluator required 33^3 stored nodes and dropped the maximum
    endpoints for physical statistics, but omitted endpoint metadata.
    Callers must verify the frozen configuration, Cartesian grid and native
    tensor node counts independently. Never infer a reduced topology.
    """
    expected_nodes = {"keep": 33**3, "drop_max": 32**3, "periodic_quotient": 32**3}
    if policy not in expected_nodes or node_count != expected_nodes[policy]:
        raise ValueError("unexpected native topology")
    if (metrics["protocol"] != "m49_validation_checkpoint_v1" or
            metrics["epoch"] != epoch or metrics["source_checkpoint"] != f"epoch_{epoch:04d}.pt" or
            metrics["sampling_steps"] != 50 or metrics["sampling_seed"] != 5678 or
            metrics["reference_split"] != "validation" or
            metrics["comparison_mode"] != "unpaired_population"):
        raise ValueError("generation report protocol mismatch")
    for label, ids in (("reference", reference_ids), ("generated", generated_ids)):
        population = metrics[label]
        if (population["count"] != len(ids) or
                tuple(r["sample_id"] for r in population["per_sample"]) != tuple(ids)):
            raise ValueError(f"{label} report population mismatch")
    if ("model_node_count" in metrics and metrics["model_node_count"] != node_count or
            "periodic_wrap_edges" in metrics and
            metrics["periodic_wrap_edges"] != (policy == "periodic_quotient") or
            "endpoint_values_lifted_for_diagnostics" in metrics and
            metrics["endpoint_values_lifted_for_diagnostics"] != (policy != "keep")):
        raise ValueError("generation report topology mismatch")
    if "periodic_endpoint_policy" in metrics:
        if metrics["periodic_endpoint_policy"] != policy:
            raise ValueError("generation report topology mismatch")
        return "explicit_report_metadata"
    if policy != "keep":
        raise ValueError("missing endpoint metadata for reduced topology")
    return "legacy_fixed_33_cube_verified"


def snapshot_pdf(values, norm):
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    raw = histogram(x, norm["mean"], norm["std"])
    mu, sigma = raw["mean"], raw["std"]
    def counts(center, scale):
        h = histogram(x, center, scale)
        return {k: h[k] for k in ("count", "counts", "below", "above")}

    z = (x - mu) / sigma if sigma > 0 else None
    return dict(
        mean=mu, std=sigma,
        skewness=float(np.mean(z**3)) if z is not None else None,
        kurtosis=float(np.mean(z**4)) if z is not None else None,
        quantiles=np.quantile(x, QUANTILES).tolist(),
        raw={k: raw[k] for k in ("count", "counts", "below", "above")},
        centered=counts(mu, norm["std"]),
        standardized=counts(mu, sigma) if sigma > 0 else None,
    )


def summarize_variable(records):
    means = np.asarray([r["mean"] for r in records], dtype=np.float64)
    stds = np.asarray([r["std"] for r in records], dtype=np.float64)
    within = float(np.mean(stds**2))
    between = float(np.var(means))
    result = dict(mean=float(means.mean()),
                  within_snapshot_variance=within,
                  between_snapshot_variance=between,
                  pooled_variance=within + between,
                  pooled_std=float(np.sqrt(within + between)))
    for key in ("mean", "std", "skewness", "kurtosis"):
        valid = np.array([r[key] for r in records if r[key] is not None])
        result.setdefault("snapshot_statistics", {})[key] = (
            dict(count=len(valid), mean=float(valid.mean()), std=float(valid.std()),
                 quantiles=np.quantile(valid, QUANTILES).tolist()) if len(valid)
            else dict(count=0, mean=None, std=None, quantiles=None))
    result["pdfs"] = {}
    for mode in PDF_MODES:
        valid = [r[mode] for r in records if r[mode] is not None]
        if not valid:
            result["pdfs"][mode] = None
            continue
        n = np.asarray([r["count"] for r in valid])
        hist = np.asarray([r["counts"] for r in valid], dtype=np.int64)
        below = sum(r["below"] for r in valid)
        above = sum(r["above"] for r in valid)
        if int(hist.sum()) + below + above != int(n.sum()):
            raise ValueError("pooled histogram count mismatch")
        density = hist / (n[:, None] * np.diff(EDGES)[None, :])
        result["pdfs"][mode] = dict(
            snapshot_count=len(valid), count=int(n.sum()),
            counts=hist.sum(axis=0).tolist(), below=below, above=above,
            density_quantiles_05_50_95=np.quantile(density, (0.05, 0.5, 0.95), axis=0).tolist(),
        )
    return result


def temporal_acf(ids, values, max_lag=50):
    """Empirical autocorrelation on uniform simulation-output indices, never generated order."""
    matches = [re.fullmatch(r"solut_hit_(\d+)", sid) for sid in ids]
    if not all(matches):
        raise ValueError("unrecognized HIT temporal sample IDs")
    indices = np.array([int(m.group(1)) for m in matches])
    gaps = np.diff(indices)
    if len(gaps) == 0 or np.any(gaps <= 0) or not np.all(gaps == gaps[0]):
        return dict(status="not_uniform_chronological", snapshot_indices=indices.tolist())
    a = np.asarray(values, dtype=np.float64)
    if a.shape != indices.shape or not np.isfinite(a).all():
        raise ValueError("invalid temporal diagnostic values")
    a = a - a.mean()
    variance_sum = float(a @ a)
    if variance_sum == 0:
        return dict(status="constant", snapshot_index_stride=int(gaps[0]))
    lags = np.arange(min(max_lag, len(a)-1)+1)
    return dict(status="ok", snapshot_index_stride=int(gaps[0]),
                lag_in_snapshot_intervals=lags.tolist(),
                autocorrelation=[float(a[:len(a)-k] @ a[k:] / variance_sum) for k in lags])


def pdf_population(fields, ids, normalization, *, chronological=False):
    records = []
    for q, sid in zip(fields, ids, strict=True):
        if not np.isfinite(q).all() or np.any(q[:, 0] <= 0):
            raise ValueError(f"nonfinite state or nonpositive density: {sid}")
        records.append(dict(sample_id=sid, variables={
            name: snapshot_pdf(x, normalization[name]) for name, x in columns(q)
        }))
    summary = {name: summarize_variable([r["variables"][name] for r in records])
               for name in VARIABLES}
    result = dict(snapshot_count=len(records), variables=summary, per_sample=records)
    if chronological:
        result["temporal_autocorrelation"] = {
            name: {key: temporal_acf(ids, [r["variables"][name][key] for r in records])
                   for key in ("mean", "std")} for name in VARIABLES
        }
    return result


def add_physical_energies(physical, ids, *, chronological=False):
    records = physical["per_sample"]
    if tuple(r["sample_id"] for r in records) != tuple(ids):
        raise ValueError("physical diagnostics do not match population IDs")
    for record in records:
        k, f = record.get("tke_m2_s2"), record.get("dilatational_energy_fraction")
        # Full-grid FFT fraction, not the spherical-cutoff spectral integral.
        if k is not None and f is not None:
            record["solenoidal_tke_m2_s2"] = k * (1-f)
            record["dilatational_tke_m2_s2"] = k * f
        else:
            record["solenoidal_tke_m2_s2"] = None
            record["dilatational_tke_m2_s2"] = None
    keys = ("tke_m2_s2", "solenoidal_tke_m2_s2", "dilatational_tke_m2_s2",
            "dilatational_energy_fraction")
    physical["snapshot_energy_statistics"] = {}
    for key in keys:
        values = [r[key] for r in records if r.get(key) is not None]
        physical["snapshot_energy_statistics"][key] = (
            dict(count=len(values), mean=float(np.mean(values)), std=float(np.std(values)),
                 quantiles=np.quantile(values, QUANTILES).tolist()) if values
            else dict(count=0, mean=None, std=None, quantiles=None))
    if chronological:
        physical["temporal_autocorrelation"] = {
            key: temporal_acf(ids, [r[key] for r in records])
            for key in keys if all(r.get(key) is not None for r in records)
        }
    return physical


def write_report(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=4) as handle:
        json.dump(data, handle, separators=(",", ":"), allow_nan=False)
    tmp.replace(path)


def main():
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from graph_attention.data.case_definition import load_case_definition
    from graph_attention.evaluation.spectra_3d import infer_cartesian_grid_3d
    from graph_attention.training.data_pipeline import GraphTaskCollator, dataset_sample_ids
    from graph_attention.utils.provenance import collect_runtime_provenance
    from scripts.evaluate_m49_generation import population, json_safe, write

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--phase", choices=("all", "reference", "generated"), default="all")
    p.add_argument("--run-name", help="Limit generated audit to one exact run name")
    p.add_argument("--include-test", action="store_true",
                   help="Explicitly open the reserved test population for a separate final audit")
    args = p.parse_args()
    if args.include_test and args.phase == "generated":
        p.error("--include-test requires reference phase")
    root, out = args.root.resolve(), args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    baseline = root / "training" / BASELINE
    source = OmegaConf.load(baseline / "resolved_config.yaml")
    manifest = json.loads((baseline / "dataset_split_manifest.json").read_text())
    split = {name: tuple(manifest[f"{name}_ids"]) for name in ("train", "validation", "test")}
    if tuple(map(len, split.values())) != (800, 180, 181):
        raise ValueError("expected the frozen M49 blocked50 split")
    all_ids = sum(split.values(), ())
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("overlapping or duplicate split IDs")
    if str(source.data.get("periodic_endpoint_policy", "keep")) != "keep":
        raise ValueError("canonical M49 baseline must retain stored endpoints")
    dataset = instantiate(source.data)
    task = instantiate(source.task)
    if not task.physical_nondimensionalization:
        raise ValueError("expected frozen physical nondimensionalization")
    collator = GraphTaskCollator(task, dataset.field_catalog, {})
    index = {sid: i for i, sid in enumerate(dataset_sample_ids(dataset))}
    if set(all_ids) - set(index):
        raise ValueError("frozen split IDs missing from dataset")
    first = dataset[index[split["validation"][0]]]
    mesh = first.mesh
    grid = infer_cartesian_grid_3d(mesh.coords.cpu().numpy(), periodic_endpoint_mode="drop_max")
    if grid.source_shape != (33, 33, 33) or grid.shape != (32, 32, 32):
        raise ValueError("unexpected HIT geometry")
    order = canonical_indices(grid)
    u_ref = float(load_case_definition(source.data.case_file).reference_scales["U_ref"].value)

    def read_reference(ids):
        values = np.empty((len(ids), mesh.num_nodes, len(CHANNELS)), dtype=np.float32)
        channels = None
        for i, sid in enumerate(ids):
            sample = dataset[index[sid]]
            if sample.sample_id != sid or (sample.mesh is not mesh and
                    not torch.equal(sample.mesh.coords, mesh.coords)):
                raise ValueError(f"sample identity or native mesh differs: {sid}")
            batch = collator([sample])
            if tuple(c.split(".")[0] for c in batch.input_channels) != CHANNELS:
                raise ValueError("unexpected task channel order")
            if channels is not None and batch.input_channels != channels:
                raise ValueError("inconsistent channel labels")
            channels = batch.input_channels
            values[i] = batch.inputs.detach().to(dtype=torch.float32, device="cpu").numpy()
        return values, channels

    # Validation normalization is diagnostic only and matches the M49 PDF convention.
    val, channels = read_reference(split["validation"])
    canonical = val[:, order, :].copy()
    normalization = {name: dict(mean=float(np.mean(x, dtype=np.float64)),
                                std=float(np.std(x, dtype=np.float64)))
                     for name, x in columns(canonical)}
    for name, norm in normalization.items():
        if not np.isfinite(norm["std"]) or norm["std"] <= 0:
            raise ValueError(f"invalid reference scale: {name}")
    common = dict(protocol="m50_snapshot_pdf_v1", normalization=normalization,
                  bin_edges=EDGES.tolist(), quantile_levels=list(QUANTILES),
                  node_weighting="uniform on unique 32^3 Cartesian nodes",
                  variable_units="physically nondimensional conservative variables and velocities",
                  physical_energy_units="m^2/s^2",
                  pdf_coordinates=dict(raw="(q-mu_validation)/sigma_validation",
                                       centered="(q-mu_snapshot)/sigma_validation",
                                       standardized="(q-mu_snapshot)/sigma_snapshot"),
                  kurtosis="Pearson (Gaussian=3)",
                  comparison="unpaired populations; no sample-to-sample reconstruction pairing",
                  source_manifest=str(baseline / "dataset_split_manifest.json"),
                  provenance=collect_runtime_provenance())
    reports = []

    def emit(label, path, values, ids, physical, *, chronological, **metadata):
        pdf = pdf_population(values, ids, normalization, chronological=chronological)
        physics = add_physical_energies(physical, ids, chronological=chronological)
        # Keep individual histograms and exact existing physical metrics.
        write_report(path, json_safe(dict(**common, population=label, **metadata,
                                          pdf=pdf, physical=physics)))
        reports.append(dict(population=label, path=str(path.relative_to(out)), count=len(ids), **metadata))
        print(f"M50 complete {label} {path}", flush=True)

    if args.phase != "generated":
        names = ["validation", "train"] + (["test"] if args.include_test else [])
        for name in names:
            ids = split[name]
            values, ch = (val, channels) if name == "validation" else read_reference(ids)
            if ch != channels:
                raise ValueError("reference channel labels differ")
            physical, nodes = population(values, ids, grid, ch, u_ref)
            del nodes
            emit(name, out / f"reference_{name}.json.gz", values[:, order, :],
                 ids, physical, chronological=True)
            del values, physical
    del val, first, collator, dataset

    if args.phase != "reference":
        paths = sorted(root.glob(
            "training/*/generations/m49_validation_epoch_*_heun50_seed5678/physical_metrics.json"))
        if args.run_name:
            paths = [path for path in paths if path.parents[2].name == args.run_name]
        if not paths:
            raise ValueError("no matching completed Heun-50 evaluations")
        orders = {}
        for path in paths:
            dest, run = path.parent, path.parents[2]
            metrics = json.loads(path.read_text())
            saved = json.loads((run / "dataset_split_manifest.json").read_text())
            if any(tuple(saved[f"{name}_ids"]) != ids for name, ids in split.items()):
                raise ValueError(f"split mismatch: {run}")
            a = torch.load(dest / "generated_validation.pt", map_location="cpu", weights_only=True)
            ids = tuple(a["generated_ids"])
            if (tuple(a["reference_ids"]) != split["validation"] or
                    ids != tuple(f"gen_{i:06d}" for i in range(180)) or
                    tuple(a["channel_names"]) != channels or
                    a["sampling_steps"] != 50 or a["sampling_seed"] != 5678 or
                    a["sampling_solver"] != "heun" or a["sampling_method"] != "flow_ode" or
                    a["generated_reference_pairing"]):
                raise ValueError(f"generation protocol mismatch: {dest}")
            n = a["node_counts"][0]
            if tuple(a["node_counts"]) != (n,) * len(ids):
                raise ValueError("unexpected varying mesh size")
            if run not in orders:
                cfg = OmegaConf.load(run / "resolved_config.yaml")
                policy = str(cfg.data.get("periodic_endpoint_policy", "keep"))
                if policy not in ("keep", "drop_max", "periodic_quotient"):
                    raise ValueError("unsupported endpoint policy")
                d = instantiate(cfg.data)
                idx = {sid: i for i, sid in enumerate(dataset_sample_ids(d))}
                g = infer_cartesian_grid_3d(d[idx[split["validation"][0]]].mesh.coords.cpu().numpy(),
                    periodic_endpoint_mode="drop_max" if policy == "keep" else "none")
                if g.shape != grid.shape or not np.allclose(g.spacing, grid.spacing, rtol=1e-6, atol=0):
                    raise ValueError("generation grid differs from reference")
                orders[run] = canonical_indices(g), int(np.prod(g.source_shape)), policy
                del d
            ix, expected, policy = orders[run]
            if n != expected:
                raise ValueError("generation tensor topology mismatch")
            epoch = int(dest.name.split("_")[3])
            topology_source = validate_m49_report(
                metrics, policy=policy, node_count=n, epoch=epoch,
                reference_ids=split["validation"], generated_ids=ids)
            summary = json.loads((dest / "summary.json").read_text())
            if (summary["source_checkpoint"] != f"epoch_{epoch:04d}.pt" or
                    summary["source_checkpoint_epoch"] != epoch - 1 or
                    summary["source_run_name"] != run.name or
                    summary["sampling_solver"] != "heun" or
                    summary["sampling_steps"] != 50 or summary["sampling_seed"] != 5678 or
                    summary["reference_population"] != "validation"):
                raise ValueError(f"generation summary protocol mismatch: {dest}")
            ref = a["target_nondimensional"].reshape(len(ids), n, len(CHANNELS)).numpy()[:, ix, :]
            if not np.array_equal(ref, canonical):
                raise ValueError(f"saved reference differs from reread CFD after Cartesian mapping: {dest}")
            del ref
            values = a["generated_nondimensional"].reshape(len(ids), n, len(CHANNELS)).numpy()[:, ix, :]
            emit("generated", out / run.name / f"epoch_{metrics['epoch']:04d}_heun50.json.gz",
                 values, ids, metrics["generated"], chronological=False, run=run.name,
                 epoch=metrics["epoch"], steps=50, endpoint_policy=policy,
                 report_topology_source=topology_source,
                 generation=str(dest.relative_to(root)))
            del a, values, metrics
    write(out / "index.json", dict(**common, phase=args.phase,
                                  test_included=args.include_test, reports=reports))
    print(f"M50 audit complete: {out}", flush=True)


if __name__ == "__main__":
    main()
