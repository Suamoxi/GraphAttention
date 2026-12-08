"""Read the published, qualified Re94 CEDAR multi-resolution states in SI."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import hashlib
import json

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset

from .avbp import AVBP_FIELD_CATALOG
from .case_definition import load_case_definition
from .contracts import FieldCatalog, Mesh, Sample

FIELDS = ("rho", "rhou", "rhov", "rhow", "rhoE")
UNITS = ("kg/m^3", "kg/(m^2 s)", "kg/(m^2 s)", "kg/(m^2 s)", "J/m^3")
TRIANGULAR = "d7cba5c0f93842430c39e1866e791f990fe85d92d85df7583b8b7f4cf2bc8a81"


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class CEDARMultiresolutionDataset(Dataset[Sample]):
    """One resolution of the same frozen parent population.

    No endpoint removal, filtering, resampling, or statistical normalization.
    Mesh coordinates and fields remain dimensional until the task prepares them.
    The trusted CEDAR manifest is pinned by its hash. Preflight hashes the full
    field files once; repeated training reads check identity, layout and size.
    """
    def __init__(self, manifest_file: str, manifest_sha256: str, resolution: int):
        self.manifest_file = Path(manifest_file).resolve()
        self.manifest_sha256 = str(manifest_sha256)
        if sha256(self.manifest_file) != self.manifest_sha256:
            raise ValueError("CEDAR manifest digest mismatch")
        m = json.loads(self.manifest_file.read_text())
        self.resolution = resolution
        if type(resolution) is not int or resolution not in (32, 64, 128):
            raise ValueError("unsupported resolution")
        expected_splits = {"train": list(range(41, 71)),
                           "excluded": list(range(71, 79)),
                           "validation": list(range(79, 101))}
        if (m.get("schema") != "cedar.re94.multires.v1" or m.get("status") != "complete"
                or m["case"]["case_id"] != "Re94/Ma0.05"
                or m.get("operator_sha256") != TRIANGULAR
                or m["operator"]["coefficients"] != [.25, .5, .25]
                or m["operator"]["ratio"] != 2 or m["periodic_endpoints"] != "unique"
                or m["dtype"] != "float64"
                or tuple(m["channel_order"]) != FIELDS or tuple(m["channel_units"]) != UNITS
                or m["splits"] != expected_splits):
            raise ValueError("unexpected published Re94 dataset contract")
        geom = m["geometry"]
        self.length = float(m["periodic_length_m"])
        if (not geom["complete_hex_coverage"] or geom["source_shape"] != [128]*3
                or not np.array_equal(geom["origin"], np.zeros(3))
                or not np.array_equal(geom["basis"], np.eye(3))
                or not np.isclose(self.length, geom["periodic_length_m"], rtol=1e-12, atol=0)
                or not np.isclose(self.length, 0.0014905102551249576, rtol=1e-12, atol=0)):
            raise ValueError("expected certified origin-zero axis-aligned periodic cube")
        self.level = m["levels"][str(resolution)]
        if (self.level["shape"] != [resolution]*3+[5]
                or self.level["dataset"] != f"state_{resolution}"
                or self.level["nodes"] != resolution**3
                or not np.isclose(self.level["spacing_m"], self.length/resolution, rtol=1e-12, atol=0)):
            raise ValueError("invalid lattice level")
        self.records = tuple(m["files"])
        if [r["snapshot_id"] for r in self.records] != list(range(41, 101)):
            raise ValueError("parent inventory changed")
        self.files = tuple(self.manifest_file.parent / r["path"] for r in self.records)
        self.sample_ids = tuple(r["parent_id"] for r in self.records)
        for record, path in zip(self.records, self.files, strict=True):
            sid = record["snapshot_id"]
            if (record["parent_id"] != f"Re94/Ma0.05/snapshot_{sid:08d}"
                    or record["path"] != f"fields/snapshot_{sid:08d}.h5"
                    or sid not in expected_splits[record["split"]]
                    or not path.is_file() or path.stat().st_size != record["bytes"]):
                raise ValueError(f"invalid published field inventory: {sid}")
        self.split_ids = {
            k: [r["parent_id"] for r in self.records if r["split"] == k]
            for k in expected_splits
        }
        self.case_file = self.manifest_file.parent.parent/"case_reference.yaml"
        if sha256(self.case_file) != m["case_reference_sha256"]:
            raise ValueError("case reference hash mismatch")
        if OmegaConf.to_container(OmegaConf.load(self.case_file), resolve=False) != m["case"]:
            raise ValueError("case definition differs from manifest")
        self.case = load_case_definition(self.case_file)
        if not np.isclose(self.case.reference_scales["L_ref"].value, self.length,
                          rtol=1e-12, atol=0):
            raise ValueError("reference period mismatch")
        self.field_catalog = FieldCatalog(tuple(
            replace(AVBP_FIELD_CATALOG[f], source_path=self.level["dataset"],
                    units=u, provenance="qualified CEDAR conservative nodal restriction in SI")
            for f, u in zip(FIELDS, UNITS, strict=True)
        ))
        self._mesh = None

    def __len__(self):
        return len(self.records)

    @property
    def mesh(self):
        if self._mesh is None:
            n = self.resolution
            x = torch.arange(n, dtype=torch.float64) * (self.length/n)
            coords = torch.stack(torch.meshgrid(x, x, x, indexing="ij"), dim=-1).reshape(-1, 3)
            self._mesh = Mesh(coords=coords, edge_index=torch.empty((2, 0), dtype=torch.long),
                              mesh_id=f"cedar_re94_n{n}",
                              metadata=dict(cedar_unique_cartesian=True,
                                            periodic_endpoint_policy="periodic_quotient",
                                            periodic_wrap_edges=True, unique_grid_shape=(n,)*3,
                                            periodic_box_lengths=(self.length,)*3,
                                            cedar_manifest_sha256=self.manifest_sha256))
        return self._mesh

    def group_id(self, index, key):
        if key == "parent_id":
            return self.sample_ids[index]
        if key == "case_id":
            return self.case.case_id
        if key == "mesh_id":
            return f"cedar_re94_n{self.resolution}"
        raise KeyError(key)

    def verify_files(self):
        """Read every field-file hash once before any experiment."""
        for r, path in zip(self.records, self.files, strict=True):
            if sha256(path) != r["sha256"]:
                raise ValueError(f"published field hash mismatch: {path}")
            with h5py.File(path, "r") as f:
                self._validate_file(f, r)
                for n in (32, 64, 128):
                    ds = f[f"state_{n}"]
                    if (ds.shape != (n,n,n,5) or ds.dtype != np.dtype("float64")
                            or tuple(ds.attrs["grid_shape"]) != (n,)*3
                            or not np.isclose(ds.attrs["spacing_m"], self.length/n, rtol=1e-12, atol=0)):
                        raise ValueError(f"invalid field level: {path}, {n}")

    @staticmethod
    def _validate_file(f, record):
        if (f.attrs["case"] != "Re94/Ma0.05"
                or int(f.attrs["snapshot_id"]) != record["snapshot_id"]
                or f.attrs["split"] != record["split"]
                or f.attrs["source_sha256"] != record["source_sha256"]
                or f.attrs["operator_sha256"] != TRIANGULAR
                or tuple(json.loads(f.attrs["channel_order"])) != FIELDS
                or tuple(json.loads(f.attrs["units"])) != UNITS):
            raise ValueError("CEDAR field metadata mismatch")

    def __getitem__(self, index):
        record = self.records[index]
        path = self.files[index]
        if path.stat().st_size != record["bytes"]:
            raise ValueError("published field file size changed")
        with h5py.File(path, "r") as f:
            self._validate_file(f, record)
            ds = f[self.level["dataset"]]
            if ds.shape != tuple(self.level["shape"]) or ds.dtype != np.dtype("float64"):
                raise ValueError("unexpected field shape/dtype")
            state = torch.from_numpy(ds[...].reshape(-1, 5))
        if not torch.isfinite(state).all():
            raise ValueError("nonfinite conservative state")
        sample = Sample(sample_id=record["parent_id"], mesh=self.mesh,
                        fields={name: state[:, i] for i, name in enumerate(FIELDS)},
                        reference_scales=self.case.reference_scales,
                        regime_parameters=self.case.regime_parameters,
                        case_id=self.case.case_id,
                        metadata=dict(parent_id=record["parent_id"], split=record["split"],
                                      snapshot_file=str(path), snapshot_id=record["snapshot_id"],
                                      resolution=self.resolution))
        sample.validate_against(self.field_catalog)
        return sample
