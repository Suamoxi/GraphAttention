"""Reconstruct the original frozen M47.10 data, split, recipe and scalers."""
from __future__ import annotations

import json
from omegaconf import OmegaConf

from graph_attention.data.m47_variants import M47VariantDataset
from graph_attention.training.m47_10_resume import require_same_manifest, verified_content
from scripts.m47_10_preflight import dataset_and_split, identity
from scripts.generative_checkpoint_io import _load_standardizers, _validate_generative_standardizers
from scripts.train_m43_b_multires import _manifest_signature, _references_signature, build_recipe


def contract(args, *, variant: str = "a3"):
    train = args.train_dir
    origin = json.loads((train/"run_signature.json").read_text())
    content = verified_content(origin)
    provenance = content["m47_physical_conditions"]
    campaign = provenance["m47_10_campaign"]
    if (content["mode"] != "train" or content["seed"] != 42
            or content["accumulation"] != 6 or content["temporal_embargo"] != 2
            or variant not in ("a1", "a2", "a3") or campaign["variant"] != variant
            or campaign["periodic_wrap_graph"] != (variant == "a3")
            or campaign["periodic_endpoint_policy"] != ("keep" if variant == "a1" else "drop_max")
            or campaign["absolute_coordinate_embedding"]
            or campaign["gaussian_source"] != "iid_unit_gaussian_on_model_nodes"
            or provenance["condition_mode"] != "mach_re"):
        raise ValueError("require original M47.10 scientific contract for requested arm")
    args.qualified_manifest = train/"qualified_manifest.json"
    args.source_inventory = train/"full_source_inventory.json"
    args.selection_policy = train/"stationarity_policy.json"
    args.reference_audit = train/"physical_reference_audit.json"
    current = identity(args)
    for expected_name, actual_name in (
        ("qualified_manifest_sha256", "qualified_manifest_sha256"),
        ("source_inventory_sha256", "source_inventory_sha256"),
        ("stationarity_policy_sha256", "selection_policy_sha256"),
        ("m47_reference_audit_sha256", "reference_audit_sha256"),
    ):
        if provenance[expected_name] != current[actual_name]:
            raise RuntimeError("frozen input changed: " + expected_name)
    if {k.replace("/", "_"): v for k, v in provenance["reference_hashes"].items()} != current["case_reference_sha256"]:
        raise RuntimeError("physical reference hashes differ from training")
    data, split = dataset_and_split(args)
    candidate = _manifest_signature(data, split, _references_signature(data), mode="train",
                                    seed=42, embargo=2, accumulation=6, signature_extras=provenance)
    require_same_manifest(origin, candidate)
    recipe = build_recipe()
    recipe.use_absolute_coordinate_embedding = False
    recipe.sparse_attention_backend = "torch_sparse_triton"
    if OmegaConf.to_container(recipe, resolve=True) != campaign["effective_model_config"]:
        raise RuntimeError("current recipe differs from frozen checkpoint recipe")
    scalers = _load_standardizers(train/"standardizers.pt")
    _validate_generative_standardizers(scalers)
    if (tuple(scalers.train_sample_ids) != tuple(split.train_ids)
            or not scalers.physical_nondimensionalization or scalers.weighting != "sample_balanced"):
        raise RuntimeError("wrong frozen train-only standardizers")
    return origin, M47VariantDataset(data, variant=variant), split, recipe, scalers

