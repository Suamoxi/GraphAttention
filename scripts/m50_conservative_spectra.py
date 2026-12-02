"""Read-only M49/M51 conservative-field shell spectra on the common HIT cube.

This diagnostic is distinct from the existing Nyquist-sphere kinetic-energy
spectra. Retain every nonzero scalar Fourier mode for Parseval closure.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.m49_one_point_pdfs import CHANNELS

PROTOCOL = "m50_conservative_full_cube_shell_power_v1"
BASE = "m49_dinat_dit_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
STANDARD_EPOCHS = (25, 100, 250, 500, 750, 1000)
CAMPAIGN = {
    "m49": {
        BASE: STANDARD_EPOCHS,
        "m49_dinat_relative_only_fp32_h128_l10_h4_b8_a2_seed42_blocked50": STANDARD_EPOCHS,
        "m49_dinat_periodic_relative_fp32_h128_l10_h4_b8_a2_seed42_blocked50": STANDARD_EPOCHS,
        "m49_full_dit_fp32_h128_l10_h4_b8_a2_seed42_blocked50": (25, 100, 120, 150, 175, 200, 225, 250),
        "m49_dinat_depth_8x123_fp32_h128_h4_b8_a2_acfalse_seed42_blocked50": (250,),
        "m49_dinat_depth_9x123_fp32_h128_h4_b8_a2_acfalse_seed42_blocked50": (250,),
        "m49_dinat_depth_15x123_fp32_h128_h4_b8_a2_acfalse_seed42_blocked50": (250,),
        "m49_dinat_depth_20x12_fp32_h128_h4_b4_a4_acfalse_seed42_blocked50": (250,),
    },
    "m51": {
        "m51_a_mean_fluctuation_periodic_h128_l10_h4_b8_a2_seed42_blocked50": (100, 250, 500),
        "m51_b_trigonometric_periodic_h128_l10_h4_b8_a2_seed42_blocked50": (100, 250, 500),
    },
}


def shell_layout(shape, spacing):
    """Integer lattice shells, [j-1/2,j+1/2), including the cube corners."""
    if len(shape) != 3 or len(set(shape)) != 1 or shape[0] < 2:
        raise ValueError("require a cubic Cartesian grid")
    if len(spacing) != 3 or not np.isfinite(spacing).all() or min(spacing) <= 0:
        raise ValueError("invalid grid spacing")
    if not np.allclose(spacing, spacing[0], rtol=1e-6, atol=0):
        raise ValueError("integer radial shells require isotropic spacing")
    n = shape[0]
    modes = np.rint(np.fft.fftfreq(n)*n).astype(np.int64)
    i, j, k = np.meshgrid(modes, modes, modes, indexing="ij")
    shell = np.floor(np.sqrt(i*i+j*j+k*k)+0.5).astype(np.int64).reshape(-1)
    count = np.bincount(shell)[1:]
    if shell.size != n**3 or np.count_nonzero(shell == 0) != 1 or count.sum() != n**3-1:
        raise ValueError("Fourier shell partition does not close")
    return dict(shape=tuple(shape), shell=shell, count=count)


def shell_power(values, layout):
    """Return shell variance [channel,shell] and spatial variance [channel]."""
    n = int(np.prod(layout["shape"]))
    x = np.asarray(values, dtype=np.float64)
    if x.shape != (n, len(CHANNELS)) or not np.isfinite(x).all():
        raise ValueError("expected finite canonical [nodes,5] conservative values")
    # Shift first to avoid cancellation for an almost constant large background.
    x = x-x[:1]
    x -= x.mean(axis=0)
    variance = np.mean(x*x, axis=0)
    f = np.fft.fftn(x.reshape(*layout["shape"], len(CHANNELS)),
                    axes=(0, 1, 2), norm="ortho")
    p = (np.abs(f)**2/n).reshape(n, len(CHANNELS))
    power = np.stack([np.bincount(layout["shell"], weights=p[:, c],
                                 minlength=len(layout["count"])+1)[1:]
                      for c in range(len(CHANNELS))])
    if not np.isfinite(power).all() or not np.isfinite(variance).all():
        raise ValueError("nonfinite spectral variance")
    if not np.allclose(power.sum(axis=1), variance, rtol=1e-10, atol=0):
        raise ValueError("Parseval closure failed for a conservative variable")
    return power, variance


def population(fields, ids, layout):
    """Equal realization weighting, with separate variance-weighted and equal-shape means."""
    results = [shell_power(q, layout) for _, q in zip(ids, fields, strict=True)]
    if not results or len(set(ids)) != len(ids):
        raise ValueError("empty or duplicate sample population")
    p = np.stack([r[0] for r in results])
    v = np.stack([r[1] for r in results])
    mean = p.mean(axis=0)
    vm = v.mean(axis=0)
    residual = np.abs(p.sum(axis=2)-v)
    relative = np.divide(residual, v, out=np.zeros_like(v), where=v > 0)
    shape, equal_shape, valid = [], [], []
    for c in range(len(CHANNELS)):
        mask = v[:, c] > 0
        valid.append(int(mask.sum()))
        shape.append((mean[c]/vm[c]).tolist() if vm[c] > 0 else None)
        equal_shape.append((p[mask, c]/v[mask, c, None]).mean(0).tolist() if mask.any() else None)
    return dict(sample_ids=list(ids), sample_count=len(ids),
                shell_power_per_sample=p.tolist(), spatial_variance_per_sample=v.tolist(),
                shell_power_mean=mean.tolist(), shell_power_std=p.std(axis=0).tolist(),
                shell_power_q05=np.quantile(p, .05, axis=0).tolist(),
                shell_power_q95=np.quantile(p, .95, axis=0).tolist(),
                spatial_variance_mean=vm.tolist(), spatial_variance_std=v.std(axis=0).tolist(),
                normalized_population_power=shape, mean_snapshot_normalized_power=equal_shape,
                nonzero_variance_count=valid, parseval_max_abs=residual.max(axis=0).tolist(),
                parseval_max_relative=relative.max(axis=0).tolist())


def main():
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from graph_attention.evaluation.spectra_3d import infer_cartesian_grid_3d
    from graph_attention.training.data_pipeline import GraphTaskCollator, dataset_sample_ids
    from graph_attention.utils.provenance import collect_runtime_provenance
    from scripts.audit_m49_global_integrals import check_split, sha256
    from scripts.evaluate_m49_generation import write
    from scripts.m50_population_audit import canonical_indices, validate_m49_report, write_report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="GraphAttention_runs")
    parser.add_argument("--repo", type=Path, required=True, help="checkout supplying existing data/geometry helpers")
    parser.add_argument("--audit-revision", required=True, help="Git revision of the staged or installed audit")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root, repo, out = (p.resolve() for p in (args.root, args.repo, args.output_dir))
    out.mkdir(parents=True, exist_ok=False)
    jobs = [(family, name, epoch) for family, runs in CAMPAIGN.items()
            for name, epochs in runs.items() for epoch in epochs]
    def report_path(family, name, epoch):
        return Path(family)/name/f"epoch_{epoch:04d}.json.gz"
    expected = ["reference_validation.json.gz", "reference_train.json.gz", "spectra.csv", "index.json"]
    expected.extend(str(report_path(*job)) for job in jobs)
    (out/"expected.txt").write_text("\n".join(expected)+"\n")

    baseline = root/"m49"/"training"/BASE
    source = OmegaConf.load(baseline/"resolved_config.yaml")
    split = json.loads((repo/"configs/splits/m49_hit_les_forced_blocked50.json").read_text())
    manifest_path = baseline/"dataset_split_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    check_split(manifest, split)
    if set(manifest["excluded_ids"]) != set(split["excluded_ids"]):
        raise ValueError("excluded split membership differs")
    if (str(source.data.case_id) != "HIT_LES_FORCED" or
            tuple(source.data.field_names) != CHANNELS or
            not source.task.physical_nondimensionalization or
            str(source.data.get("periodic_endpoint_policy", "keep")) != "keep"):
        raise ValueError("require the frozen native M49 HIT conservative-field contract")
    case_hash = sha256(Path(str(source.data.case_file)))
    dataset = instantiate(source.data)
    task = instantiate(source.task)
    collator = GraphTaskCollator(task, dataset.field_catalog, {})
    index = {sid: i for i, sid in enumerate(dataset_sample_ids(dataset))}
    val_ids, train_ids = tuple(split["validation_ids"]), tuple(split["train_ids"])
    first = dataset[index[val_ids[0]]]
    mesh = first.mesh
    grid = infer_cartesian_grid_3d(mesh.coords.cpu().numpy(), periodic_endpoint_mode="drop_max")
    if grid.source_shape != (33, 33, 33) or grid.shape != (32, 32, 32):
        raise ValueError("require the known endpoint-inclusive HIT cube")
    ix = canonical_indices(grid)
    coordinates = mesh.coords.cpu().numpy()[ix]
    layout = shell_layout(grid.shape, grid.spacing)
    channels = tuple(collator([first]).input_channels)
    if tuple(c.split(".")[0] for c in channels) != CHANNELS:
        raise ValueError("unexpected ordered conservative channels")

    def read_reference(ids):
        for sid in ids:
            sample = dataset[index[sid]]
            if sample.sample_id != sid or (sample.mesh is not mesh and
                    not torch.equal(sample.mesh.coords, mesh.coords)):
                raise ValueError(f"reference identity or node order changed: {sid}")
            batch = collator([sample])
            if tuple(batch.input_channels) != channels:
                raise ValueError(f"reference channel mismatch: {sid}")
            yield batch.inputs.detach().cpu().to(torch.float32).numpy()[ix]

    validation = np.stack(list(read_reference(val_ids)))
    common = dict(
        protocol=PROTOCOL, channel_names=list(channels),
        field_units="physical convective nondimensionalization, not ML standardization",
        spectrum_units="squared nondimensional conservative variable per shell",
        population_weighting="equal physical realizations, uniform unique Cartesian nodes",
        grid_shape=grid.shape, grid_spacing=grid.spacing, shell_index=list(range(1, len(layout["count"])+1)),
        shell_mode_count=layout["count"].tolist(), shell_rule="[j-0.5,j+0.5) on integer wavevector norm",
        axis_nyquist_shell=grid.shape[0]//2,
        includes_cube_corners=True, includes_even_nyquist_planes=True, excludes_zero_mode=True,
        power_definition="sum |FFT_ortho(q - spatial_mean)|^2 / N per shell",
        shape_definition="population mean shell power divided by population mean spatial variance",
        equal_shape_definition="equal mean of per-snapshot variance-normalized spectra; zero variance omitted",
        parseval_rtol=1e-10, split_sha256=sha256(repo/"configs/splits/m49_hit_les_forced_blocked50.json"),
        baseline_manifest_sha256=sha256(manifest_path), case_sha256=case_hash,
        reference_validation_sha256=hashlib.sha256(validation.tobytes()).hexdigest(),
        audit_revision=args.audit_revision, audit_source_sha256=sha256(Path(__file__)),
        provenance=collect_runtime_provenance(repo), test_included=False,
    )
    reports, failures = [], []
    csv_path = out/"spectra.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["family", "run", "epoch", "population", "channel", "shell_index", "mode_count",
                         "mean_power", "std_power", "q05_power", "q95_power", "normalized_population_power",
                         "mean_snapshot_normalized_power", "mean_spatial_variance", "sample_count"])

        def emit(fields, ids, rel, *, family, run, epoch, label, metadata=None):
            stats = population(fields, ids, layout)
            record = dict(**common, family=family, run=run, epoch=epoch, population=label,
                          source=metadata or {}, **stats)
            write_report(out/rel, record)
            for c, channel in enumerate(channels):
                for k, count in enumerate(common["shell_mode_count"]):
                    norm, equal = stats["normalized_population_power"][c], stats["mean_snapshot_normalized_power"][c]
                    writer.writerow([family, run, epoch, label, channel, k+1, count,
                                     stats["shell_power_mean"][c][k], stats["shell_power_std"][c][k],
                                     stats["shell_power_q05"][c][k], stats["shell_power_q95"][c][k],
                                     None if norm is None else norm[k], None if equal is None else equal[k],
                                     stats["spatial_variance_mean"][c], stats["sample_count"]])
            stream.flush()
            reports.append(dict(path=str(rel), family=family, run=run, epoch=epoch,
                                population=label, count=len(ids),
                                parseval_max_relative=max(stats["parseval_max_relative"])))
            print(f"COMPLETE {rel}", flush=True)

        emit(validation, val_ids, Path("reference_validation.json.gz"),
             family="CFD", run="reference", epoch=None, label="validation")
        emit(read_reference(train_ids), train_ids, Path("reference_train.json.gz"),
             family="CFD", run="reference", epoch=None, label="train")
        del first, collator, dataset

        orders = {}
        generated_ids = tuple(f"gen_{i:06d}" for i in range(len(val_ids)))
        for family, name, epoch in jobs:
            run = root/family/"training"/name
            dest = run/"generations"/f"{family}_validation_epoch_{epoch:04d}_heun50_seed5678"
            rel = report_path(family, name, epoch)
            try:
                if run not in orders:
                    cfg_path = run/"resolved_config.yaml"
                    saved_manifest = run/"dataset_split_manifest.json"
                    saved = json.loads(saved_manifest.read_text())
                    check_split(saved, split)
                    if set(saved["excluded_ids"]) != set(split["excluded_ids"]):
                        raise ValueError("excluded split membership differs")
                    cfg = OmegaConf.load(cfg_path)
                    if (str(cfg.data.case_id) != str(source.data.case_id) or
                            tuple(cfg.data.field_names) != CHANNELS or
                            not cfg.task.physical_nondimensionalization or
                            sha256(Path(str(cfg.data.case_file))) != case_hash):
                        raise ValueError("physical field convention differs")
                    policy = str(cfg.data.get("periodic_endpoint_policy", "keep"))
                    if policy not in ("keep", "drop_max", "periodic_quotient"):
                        raise ValueError("unsupported endpoint policy")
                    d = instantiate(cfg.data)
                    idx = {sid: i for i, sid in enumerate(dataset_sample_ids(d))}
                    native = d[idx[val_ids[0]]].mesh.coords.cpu().numpy()
                    g = infer_cartesian_grid_3d(native, periodic_endpoint_mode="drop_max" if policy == "keep" else "none")
                    order = canonical_indices(g)
                    if (g.shape != grid.shape or not np.allclose(g.spacing, grid.spacing, rtol=1e-6, atol=0)
                            or not np.allclose(native[order], coordinates, rtol=1e-6, atol=1e-10)):
                        raise ValueError("generation grid differs from reference")
                    orders[run] = (order, int(np.prod(g.source_shape)), policy,
                                   sha256(cfg_path), sha256(saved_manifest))
                    del d
                order, n, policy, cfg_hash, manifest_hash = orders[run]
                summary_path, metrics_path = dest/"summary.json", dest/"physical_metrics.json"
                summary, metrics = (json.loads(p.read_text()) for p in (summary_path, metrics_path))
                if (summary["source_checkpoint"] != f"epoch_{epoch:04d}.pt" or
                        summary["source_checkpoint_epoch"] != epoch-1 or summary["source_run_name"] != name or
                        summary["sampling_steps"] != 50 or summary["sampling_seed"] != 5678 or
                        summary["sampling_method"] != "flow_ode" or summary["sampling_solver"] != "heun" or
                        summary["reference_population"] != "validation" or summary["generated_reference_pairing"]):
                    raise ValueError("generation summary protocol differs")
                if family == "m49":
                    topology_source = validate_m49_report(metrics, policy=policy, node_count=n, epoch=epoch,
                                                          reference_ids=val_ids, generated_ids=generated_ids)
                else:
                    if (metrics["protocol"] != "m50_m51_periodic_population_v1" or metrics["run"] != name or
                            metrics["epoch"] != epoch or metrics["reference_split"] != "validation" or
                            metrics["comparison_mode"] != "unpaired_reference_population" or
                            metrics["sampling_steps"] != 50 or metrics["sampling_seed"] != 5678 or
                            metrics["sampling_solver"] != "heun" or policy != "periodic_quotient" or
                            metrics["periodic_endpoint_policy"] != policy or n != 32**3 or
                            metrics["model_node_count"] != n):
                        raise ValueError("M51 report protocol differs")
                    for label, ids in (("reference", val_ids), ("generated", generated_ids)):
                        if (metrics[label]["count"] != len(ids) or
                                tuple(r["sample_id"] for r in metrics[label]["per_sample"]) != ids):
                            raise ValueError("M51 report population differs")
                    topology_source = "explicit_m51_report_metadata"
                artifact_path = dest/"generated_validation.pt"
                a = torch.load(artifact_path, map_location="cpu", weights_only=True)
                if (tuple(a["reference_ids"]) != val_ids or tuple(a["generated_ids"]) != generated_ids or
                        tuple(a["channel_names"]) != channels or tuple(a["node_counts"]) != (n,)*len(val_ids) or
                        a["sampling_steps"] != 50 or a["sampling_seed"] != 5678 or
                        a["sampling_method"] != "flow_ode" or a["sampling_solver"] != "heun" or
                        a["generated_reference_pairing"]):
                    raise ValueError("saved field protocol differs")
                for key in ("target_nondimensional", "generated_nondimensional"):
                    if a[key].shape != (len(val_ids)*n, len(channels)) or a[key].dtype != torch.float32:
                        raise ValueError(f"unexpected tensor shape/dtype: {key}")
                ref = a["target_nondimensional"].reshape(len(val_ids), n, len(channels)).numpy()[:, order, :]
                if not np.array_equal(ref, validation):
                    raise ValueError("saved reference differs from reread validation after canonical mapping")
                del ref
                values = a["generated_nondimensional"].reshape(len(val_ids), n, len(channels)).numpy()
                emit((q[order] for q in values), generated_ids, rel,
                     family=family, run=name, epoch=epoch, label="generated",
                     metadata=dict(generation=str(dest.relative_to(root)), endpoint_policy=policy,
                                   topology_source=topology_source, config_sha256=cfg_hash,
                                   manifest_sha256=manifest_hash, summary_sha256=sha256(summary_path),
                                   physical_metrics_sha256=sha256(metrics_path), artifact_sha256=sha256(artifact_path),
                                   sampling_seed=5678, sampling_steps=50, sampling_solver="heun"))
                del values, a
            except Exception as exc:
                failures.append(dict(family=family, run=name, epoch=epoch, path=str(rel),
                                     error=f"{type(exc).__name__}: {exc}"))
                print(f"FAILED {rel}: {exc}", flush=True)

    write(out/"index.json", dict(**common, reports=reports, failures=failures, expected=expected,
                                 status="partial_failure" if failures else "complete"))
    print(f"Completed {len(reports)}/{len(jobs)+2} populations; {len(failures)} failures", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
