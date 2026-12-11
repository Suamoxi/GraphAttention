"""Model construction policies shared by controlled training runners."""

from __future__ import annotations

from typing import Any

import torch
from omegaconf import DictConfig

from graph_attention.models import (
    AlternatingDilatedGeometricDiT,
    AlternatingDilatedGeometricSparseGraphTransformer,
    FullDiTGraphTransformer,
    GeometricSparseGraphTransformer,
    LocalDiTGraphTransformer,
    PhysicsTokenDiTGraphTransformer,
    SparseGraphTransformer,
)
from graph_attention.tasks import NodeRegressionBatch

_M8_TARGET = "graph_attention.models.SparseGraphTransformer"
_M9_TARGET = "graph_attention.models.GeometricSparseGraphTransformer"
_M12_DILATED_TARGET = "graph_attention.models.AlternatingDilatedGeometricSparseGraphTransformer"
_FULL_DIT_TARGET = "graph_attention.models.full_dit.FullDiTGraphTransformer"
_LOCAL_DIT_TARGET = "graph_attention.models.local_dit.LocalDiTGraphTransformer"
_DINAT_DIT_TARGET = "graph_attention.models.dinat_dit.AlternatingDilatedGeometricDiT"
_PHYSICS_TOKEN_DIT_TARGET = "graph_attention.models.physics_token_dit.PhysicsTokenDiTGraphTransformer"


def instantiate_controlled_model(
    model_cfg: DictConfig,
    probe: NodeRegressionBatch,
    *,
    seed: int,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Instantiate a controlled model family with reproducible matched initialization."""

    target = str(model_cfg.get("_target_", ""))
    if target in {_FULL_DIT_TARGET, _LOCAL_DIT_TARGET, _DINAT_DIT_TARGET, _PHYSICS_TOKEN_DIT_TARGET}:
        return _instantiate_matched_dit(model_cfg, probe, seed=seed)
    if target not in {_M8_TARGET, _M9_TARGET, _M12_DILATED_TARGET}:
        raise TypeError("unsupported controlled graph model class")

    common = {
        "in_channels": probe.inputs.shape[1],
        "out_channels": probe.targets.shape[1],
        "hidden_dim": int(model_cfg.hidden_dim),
        "num_heads": int(model_cfg.num_heads),
        "num_layers": int(model_cfg.num_layers),
        "mlp_ratio": int(model_cfg.mlp_ratio),
        "conditioning_channels": probe.conditioning.shape[1],
    }

    torch.manual_seed(seed)
    reference = SparseGraphTransformer(**common)
    if target == _M8_TARGET:
        return reference, {
            "policy": "shared_m8_reference_initialization",
            "shared_parameter_seed": seed,
            "geometry_parameter_seed": None,
        }

    geometry_seed = seed + 1
    torch.manual_seed(geometry_seed)
    geometric_reference = GeometricSparseGraphTransformer(
        **common,
        spatial_dim=probe.coords.shape[1],
    )
    incompatible = geometric_reference.load_state_dict(reference.state_dict(), strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(
            f"unexpected keys while matching M8/M9 initialization: {incompatible.unexpected_keys}"
        )
    expected_geometry_keys = sorted(
        name for name in geometric_reference.state_dict() if ".geometry_mlp." in name
    )
    if sorted(incompatible.missing_keys) != expected_geometry_keys:
        raise RuntimeError(
            "M8/M9 shared-parameter initialization mismatch: "
            f"missing={sorted(incompatible.missing_keys)}, expected={expected_geometry_keys}"
        )

    if target == _M9_TARGET:
        return geometric_reference, {
            "policy": "matched_m8_shared_parameters_plus_m9_geometry",
            "shared_parameter_seed": seed,
            "geometry_parameter_seed": geometry_seed,
            "geometry_parameter_names": expected_geometry_keys,
        }

    model = AlternatingDilatedGeometricSparseGraphTransformer(
        **common,
        spatial_dim=probe.coords.shape[1],
    )
    model.load_state_dict(geometric_reference.state_dict(), strict=True)
    return model, {
        "policy": "exact_m9_parameter_initialization_with_external_alternating_topology",
        "shared_parameter_seed": seed,
        "geometry_parameter_seed": geometry_seed,
        "geometry_parameter_names": expected_geometry_keys,
        "layer_topology_schedule": "local_exact2hop_alternating_local_first",
    }


def _instantiate_matched_dit(
    model_cfg: DictConfig,
    probe: NodeRegressionBatch,
    *,
    seed: int,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    target = str(model_cfg.get("_target_", ""))
    common = {
        "in_channels": probe.inputs.shape[1],
        "out_channels": probe.targets.shape[1],
        "hidden_dim": int(model_cfg.hidden_dim),
        "num_heads": int(model_cfg.num_heads),
        "num_layers": int(model_cfg.num_layers),
        "spatial_dim": probe.coords.shape[1],
        "mlp_ratio": int(model_cfg.mlp_ratio),
        "conditioning_channels": probe.conditioning.shape[1],
        "condition_embed_dim": int(
            model_cfg.get("condition_embed_dim", model_cfg.hidden_dim)
        ),
        "use_coord_mlp": bool(model_cfg.get("use_coord_mlp", True)),
        "coordinate_normalization": str(
            model_cfg.get("coordinate_normalization", "centered_bbox")
        ),
        "coordinate_normalization_eps": float(
            model_cfg.get("coordinate_normalization_eps", 1.0e-8)
        ),
        "use_sdpa": bool(model_cfg.get("use_sdpa", True)),
        "dropout": float(model_cfg.get("dropout", 0.0)),
        "qkv_bias": bool(model_cfg.get("qkv_bias", True)),
        "out_proj_bias": bool(model_cfg.get("out_proj_bias", False)),
    }

    torch.manual_seed(seed)
    full_reference = FullDiTGraphTransformer(
        **common,
        activation_checkpointing=(target == _FULL_DIT_TARGET and bool(model_cfg.get("activation_checkpointing", False))),
    )
    if target == _FULL_DIT_TARGET:
        attention_mode = "full"
    elif target == _LOCAL_DIT_TARGET:
        attention_mode = "local_one_hop_plus_self"
    elif target == _PHYSICS_TOKEN_DIT_TARGET:
        attention_mode = "transolver_dynamic_global_physics_tokens"
    else:
        include_self_attention = bool(model_cfg.get("include_self_attention", False))
        include_local_self_attention = bool(
            model_cfg.get("include_local_self_attention", False)
        )
        if include_self_attention:
            attention_mode = "alternating_self_plus_local_self_plus_exact2hop_geometric"
        elif include_local_self_attention:
            attention_mode = "alternating_self_plus_local_exact2hop_geometric"
        else:
            attention_mode = "alternating_local_exact2hop_geometric"

    metadata = {
        "policy": (
            "matched_full_local_dit_initialization"
            if target in {_FULL_DIT_TARGET, _LOCAL_DIT_TARGET}
            else (
                "matched_dit_backbone_independent_physics_attention"
                if target == _PHYSICS_TOKEN_DIT_TARGET
                else "matched_full_dit_shared_parameters_plus_dinat_geometry"
            )
        ),
        "shared_parameter_seed": seed,
        "architecture_family": "dit_adaln_zero",
        "coordinate_conditioning": "absolute_centered_bbox",
        "attention_mode": attention_mode,
    }
    if target == _FULL_DIT_TARGET:
        metadata["activation_checkpointing"] = full_reference.activation_checkpointing
        return full_reference, metadata

    if target == _LOCAL_DIT_TARGET:
        local = LocalDiTGraphTransformer(**common)
        incompatible = local.load_state_dict(full_reference.state_dict(), strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "full/local DiT parameter contracts diverged: "
                f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )
        return local, metadata

    if target == _PHYSICS_TOKEN_DIT_TARGET:
        # Control all shared DiT weights (input, coordinates, time/adaLN,
        # MLP and final projection) against Full DiT. New attention weights
        # have their own independent seed: they do not share qkv semantics.
        physics_seed = seed + 1
        torch.manual_seed(physics_seed)
        physics_model = PhysicsTokenDiTGraphTransformer(
            **common,
            num_tokens=int(model_cfg.get("num_tokens", 64)),
            slice_temperature=float(model_cfg.get("slice_temperature", 0.5)),
            token_chunk_size=model_cfg.get("token_chunk_size", None),
        )
        shared = {
            key: tensor
            for key, tensor in full_reference.state_dict().items()
            if ".attention." not in key
        }
        incompatible = physics_model.load_state_dict(shared, strict=False)
        expected_attention = sorted(
            key for key in physics_model.state_dict() if ".attention." in key
        )
        if incompatible.unexpected_keys or sorted(incompatible.missing_keys) != expected_attention:
            raise RuntimeError(
                "Physics-token DiT shared backbone initialization mismatch: "
                f"missing={incompatible.missing_keys}, "
                f"unexpected={incompatible.unexpected_keys}"
            )
        metadata.update(
            {
                "physics_token_attention_seed": physics_seed,
                "num_tokens": physics_model.num_tokens,
                "slice_temperature": float(model_cfg.get("slice_temperature", 0.5)),
                "token_chunk_size": physics_model.token_chunk_size,
                "matched_backbone_key_count": len(shared),
            }
        )
        return physics_model, metadata

    geometry_seed = seed + 1
    sparse_attention_backend = str(
        model_cfg.get("sparse_attention_backend", "scatter")
    )
    include_self_attention = bool(model_cfg.get("include_self_attention", False))
    include_local_self_attention = bool(
        model_cfg.get("include_local_self_attention", False)
    )
    torch.manual_seed(geometry_seed)
    dinat_dit = AlternatingDilatedGeometricDiT(
        **common,
        sparse_attention_backend=sparse_attention_backend,
        include_self_attention=include_self_attention,
        include_local_self_attention=include_local_self_attention,
        activation_checkpointing=bool(model_cfg.get("activation_checkpointing", False)),
        use_absolute_coordinate_embedding=bool(
            model_cfg.get("use_absolute_coordinate_embedding", True)
        ),
        attention_hop_schedule=tuple(model_cfg.get("attention_hop_schedule",(1,2))),
    )
    incompatible = dinat_dit.load_state_dict(full_reference.state_dict(), strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(
            "unexpected keys while matching Full DiT/DiNAT-DiT initialization: "
            f"{incompatible.unexpected_keys}"
        )
    expected_geometry_keys = sorted(
        name for name in dinat_dit.state_dict() if ".geometry_mlp." in name
    )
    if sorted(incompatible.missing_keys) != expected_geometry_keys:
        raise RuntimeError(
            "Full DiT/DiNAT-DiT shared-parameter initialization mismatch: "
            f"missing={sorted(incompatible.missing_keys)}, "
            f"expected={expected_geometry_keys}"
        )
    metadata.update(
        {
            "geometry_parameter_seed": geometry_seed,
            "geometry_parameter_names": expected_geometry_keys,
            "layer_topology_schedule": (
                "self_plus_local_self_plus_exact2hop_alternating_local_first"
                if include_self_attention
                else (
                    "self_plus_local_exact2hop_alternating_local_first"
                    if include_local_self_attention
                    else "local_exact2hop_alternating_local_first"
                )
            ),
            "attention_hop_schedule": list(dinat_dit.attention_hop_schedule),
            "include_self_attention": include_self_attention,
            "include_local_self_attention": include_local_self_attention,
            "sparse_attention_backend": sparse_attention_backend,
            "activation_checkpointing": dinat_dit.activation_checkpointing,
            "absolute_coordinate_embedding": dinat_dit.use_absolute_coordinate_embedding,
            "coordinate_conditioning": (
                "absolute_centered_bbox" if dinat_dit.use_absolute_coordinate_embedding
                else "relative_displacement_only"
            ),
        }
    )
    if dinat_dit.attention_hop_schedule != (1,2):
        metadata["attention_mode"] = "scheduled_exact_hop_geometric"
        metadata["layer_topology_schedule"] = "repeat_" + "_".join(map(str,dinat_dit.attention_hop_schedule))
    modern_options = dict(
        qk_norm=bool(model_cfg.get("qk_norm", False)),
        rope_fraction=float(model_cfg.get("rope_fraction", 0.0)),
        positional_wavelengths=tuple(model_cfg.get("positional_wavelengths", (0.05, 0.2, 0.8))),
        relative_bias_mode=str(model_cfg.get("relative_bias_mode", "displacement")),
        ffn_type=str(model_cfg.get("ffn_type", "gelu")),
        rope_direction_scheme=str(model_cfg.get("rope_direction_scheme", "mixed")),
        rope_periodic_mode_scales=model_cfg.get("rope_periodic_mode_scales", None),
    )
    if (
        modern_options["qk_norm"] or modern_options["rope_fraction"]
        or modern_options["relative_bias_mode"] != "displacement"
        or modern_options["ffn_type"] != "gelu"
        or modern_options["rope_direction_scheme"] != "mixed"
        or modern_options["rope_periodic_mode_scales"] is not None
    ):
        torch.manual_seed(seed + 2)
        dinat_dit.configure_modernization(**modern_options)
        metadata["modernization"] = dict(dinat_dit.modernization)
        if modern_options["relative_bias_mode"] == "none":
            metadata["coordinate_conditioning"] = "relative_rope_only"
            metadata["geometry_parameter_names"] = []
            metadata["geometry_parameter_seed"] = None
        metadata["modernization_parameter_seed"] = seed + 2
        metadata["policy"] = "matched_legacy_dinat_then_modernization"
    helmholtz_scale = model_cfg.get("helmholtz_momentum_scale", None)
    if helmholtz_scale is not None:
        dinat_dit.configure_helmholtz_input(tuple(helmholtz_scale))
        metadata["helmholtz_input"] = {
            "added_channels": 6, "momentum_scale": list(helmholtz_scale),
            "initialization": ("zero_new_projection_preserve_A9"
                if modern_options["rope_direction_scheme"]=="mixed_a2_extended"
                else "zero_new_projection_preserve_A7"),
            "source": "instantaneous_noisy_state",
        }
    return dinat_dit, metadata
