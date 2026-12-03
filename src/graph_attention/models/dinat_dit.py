"""DiT-conditioned DiNAT-style alternating geometric sparse attention."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import torch
from torch.utils.checkpoint import checkpoint

from graph_attention.geometry import edge_relative_displacement
from graph_attention.geometry.periodic_lattice import (
    periodic_lattice, minimum_image_table, canonical_lattice_order,
)
from .periodic_full_dit import PeriodicFullDiTAttention

from .dit_common import (
    _BaseDiTGraphTransformer,
    _normalize_coordinates_by_graph,
    _validate_packed_batch_index,
    _with_missing_self_loops,
)
from .geometric_transformer import (
    GeometricSparseMultiheadAttention,
    _validate_model_coords,
)
from .sparse_transformer import (
    _TorchSparseTopology,
    _build_dgl_sparse_adjacency,
    _build_torch_sparse_topology,
    _validate_edge_index,
    _validate_model_inputs,
)

_DILATED_TOPOLOGY_NAME = "dilated"
_HOP_NAMES = {1: "local", 2: _DILATED_TOPOLOGY_NAME, 3: "dilated_3"}


def _tensor_version_or_none(tensor: torch.Tensor) -> int | None:
    """Return the mutation version when available.

    Tensors created inside torch.inference_mode() intentionally do not track
    version counters. Sparse topology inputs are treated as immutable in that
    mode, so object identity remains sufficient for within-forward cache reuse.
    """

    try:
        return int(tensor._version)
    except RuntimeError as exc:
        if "Inference tensors do not track version counter" not in str(exc):
            raise
        return None


class DiNATDiTMultiheadAttention(GeometricSparseMultiheadAttention):
    """M12 geometric sparse attention with the DiT block call signature."""

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        edge_index: torch.Tensor,
        batch_index: torch.Tensor | None,
        edge_displacement: torch.Tensor,
        sparse_adj: object | None = None,
    ) -> torch.Tensor:
        del batch_index
        # Hybrid BF16 AMP: retain the existing FP32 CSR attention implementation
        # (including geometric bias, QKV, softmax and output projection).
        # This boundary is specific to DiNAT's CSR backends; no sparse kernel
        # precision contract is relaxed, and the default FP32 path is unchanged.
        if (
            self.sparse_attention_backend in {"torch_sparse", "torch_sparse_triton"}
            and inputs.device.type == "cuda"
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and self.qkv.weight.dtype == torch.float32
            and inputs.dtype in (torch.float32, torch.bfloat16)
            and edge_displacement.dtype == torch.float32
        ):
            with torch.autocast("cuda", enabled=False):
                output = super().forward(
                    inputs.float(),
                    edge_index,
                    edge_displacement,
                    sparse_adj=sparse_adj,
                )
            # Return the activation in the surrounding AMP precision, not
            # FP32, so the residual stream can retain BF16 where eligible.
            return output.to(torch.bfloat16)
        return super().forward(
            inputs,
            edge_index,
            edge_displacement,
            sparse_adj=sparse_adj,
        )


class AlternatingDilatedGeometricDiT(_BaseDiTGraphTransformer):
    """DiT backbone with configurable repeating exact-hop geometric attention.

    The default (1,2) preserves the historical alternating architecture.
    include_local_self_attention adds (i,i) only in one-hop layers;
    include_self_attention adds (i,i) in every scheduled topology.
    Neither option changes the raw geometric graph topology or exact-two-hop
    definition; both reuse the learned relative-displacement score bias.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_dim: int,
        num_heads: int,
        num_layers: int,
        spatial_dim: int,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        conditioning_channels: int = 0,
        condition_embed_dim: int = 128,
        use_coord_mlp: bool = True,
        coordinate_normalization: str = "centered_bbox",
        coordinate_normalization_eps: float = 1.0e-8,
        use_absolute_coordinate_embedding: bool = True,
        use_sdpa: bool = True,
        qkv_bias: bool = True,
        out_proj_bias: bool = False,
        sparse_attention_backend: str = "scatter",
        include_self_attention: bool = False,
        include_local_self_attention: bool = False,
        activation_checkpointing: bool = False,
        attention_hop_schedule: Sequence[int] = (1, 2),
        full_attention_layers: Sequence[int] = (),
    ) -> None:
        # Sparse geometric attention does not use dense SDPA, but this argument
        # keeps the same public configuration contract as the other DiT models.
        del use_sdpa
        backend = str(sparse_attention_backend)
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            spatial_dim=spatial_dim,
            attention_factory=lambda dim, heads: DiNATDiTMultiheadAttention(
                hidden_dim=dim,
                num_heads=heads,
                spatial_dim=spatial_dim,
                dropout=dropout,
                qkv_bias=qkv_bias,
                out_proj_bias=out_proj_bias,
                sparse_attention_backend=backend,
            ),
            uses_local_edges=False,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            conditioning_channels=conditioning_channels,
            condition_embed_dim=condition_embed_dim,
            use_coord_mlp=use_coord_mlp,
            coordinate_normalization=coordinate_normalization,
            coordinate_normalization_eps=coordinate_normalization_eps,
        )
        schedule = tuple(attention_hop_schedule)
        if not schedule or any(type(hop) is not int or hop not in _HOP_NAMES for hop in schedule):
            raise ValueError("attention_hop_schedule must contain integers in {1,2,3}")
        self.attention_hop_schedule = schedule
        # Positions are one-based; the underlying hop schedule is unchanged
        # at every other layer. The global module has the same parameter
        # contract as sparse geometric attention.
        full_layers = tuple(full_attention_layers)
        if (any(type(i) is not int or not 1 <= i <= self.num_layers for i in full_layers)
                or len(set(full_layers)) != len(full_layers)):
            raise ValueError("full_attention_layers requires distinct one-based layer indices")
        if full_layers and (spatial_dim != 3 or use_absolute_coordinate_embedding or dropout != 0.):
            raise ValueError("hybrid full attention requires 3D relative-only geometry and dropout=0")
        self.full_attention_layers = tuple(sorted(full_layers))
        if self.full_attention_layers:
            # Preserve the identical seeded sparse-model initialization,
            # including all geometry MLPs, and do not advance CPU RNG.
            with torch.random.fork_rng(devices=[]):
                for layer in self.full_attention_layers:
                    block = self.blocks[layer - 1]
                    dense = PeriodicFullDiTAttention(
                        self.hidden_dim, self.num_heads,
                        positional_encoding="relative_bias",
                        relative_bias_backend="flex", bias_query_chunk_size=128,
                        qkv_bias=qkv_bias, out_proj_bias=out_proj_bias,
                    )
                    dense.load_state_dict(block.attention.state_dict(), strict=True)
                    block.attention = dense
        self.sparse_attention_backend = backend
        self.include_self_attention = bool(include_self_attention)
        self.include_local_self_attention = bool(include_local_self_attention)
        # Opt-in non-reentrant rematerialization of each DiT block.
        # Disabled by default to preserve existing M37 behavior.
        self.activation_checkpointing = bool(activation_checkpointing)
        # Ablation: bypass absolute coordinate addition but retain physical
        # relative edge displacements. The M37 default remains unchanged.
        self.use_absolute_coordinate_embedding = bool(use_absolute_coordinate_embedding)
        # Diagnostic only: called after each *original* forward block, not
        # during activation recomputation in the backward pass.
        self._block_memory_observer: Callable[[int], None] | None = None
        self._self_attention_edge_cache: dict[
            str,
            tuple[torch.Tensor, int | None, int, torch.Tensor],
        ] = {}
        self._torch_sparse_topology_cache: dict[
            str,
            tuple[torch.Tensor, int | None, _TorchSparseTopology],
        ] = {}

    def set_block_memory_observer(
        self, observer: Callable[[int], None] | None,
    ) -> None:
        """Register an opt-in post-block diagnostics hook, never saved in weights."""
        if observer is not None and not callable(observer):
            raise TypeError("block memory observer must be callable or None")
        self._block_memory_observer = observer

    def _attention_edges_with_optional_self(
        self,
        name: str,
        edge_index: torch.Tensor,
        *,
        num_nodes: int,
    ) -> torch.Tensor:
        """Return the requested topology, optionally augmented by self loops."""

        add_self = self.include_self_attention or (
            name == "local" and self.include_local_self_attention
        )
        if not add_self:
            return edge_index

        version = _tensor_version_or_none(edge_index)
        cached = self._self_attention_edge_cache.get(name)
        if (
            cached is not None
            and cached[0] is edge_index
            and cached[1] == version
            and cached[2] == num_nodes
        ):
            return cached[3]

        # Build cached connectivity outside inference mode so an inference-first
        # forward can safely be followed by training on the same graph.
        with torch.inference_mode(False):
            attention_edge_index = _with_missing_self_loops(
                edge_index,
                num_nodes=num_nodes,
            )
        self._self_attention_edge_cache[name] = (
            edge_index,
            version,
            num_nodes,
            attention_edge_index,
        )
        return attention_edge_index

    def _cached_torch_sparse_topology(
        self,
        name: str,
        edge_index: torch.Tensor,
        *,
        num_nodes: int,
    ) -> _TorchSparseTopology:
        version = _tensor_version_or_none(edge_index)
        cached = self._torch_sparse_topology_cache.get(name)
        if (
            cached is not None
            and cached[0] is edge_index
            and cached[1] == version
            and cached[2].num_nodes == num_nodes
        ):
            return cached[2]

        # Always build cached topology tensors outside inference mode. Otherwise an
        # inference-first forward can cache inference tensors and a later training
        # forward on the same edge_index cannot save them for backward.
        with torch.inference_mode(False):
            topology = _build_torch_sparse_topology(
                edge_index,
                num_nodes=num_nodes,
            )
        self._torch_sparse_topology_cache[name] = (
            edge_index,
            version,
            topology,
        )
        return topology

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        edge_index: torch.Tensor,
        coords: torch.Tensor,
        batch_index: torch.Tensor | None = None,
        conditioning: torch.Tensor | None = None,
        attention_edge_indices: Mapping[str, torch.Tensor] | None = None,
        periodic_length: float | None = None,
        graph_sizes: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        _validate_model_inputs(
            inputs,
            expected_channels=self.in_channels,
            parameter=self.input_projection.weight,
        )
        _validate_model_coords(
            coords,
            num_nodes=inputs.shape[0],
            spatial_dim=self.spatial_dim,
            dtype=inputs.dtype,
            device=inputs.device,
        )
        if batch_index is not None:
            counts = _validate_packed_batch_index(
                batch_index,
                num_nodes=inputs.shape[0],
                device=inputs.device,
            )
            if graph_sizes is not None and (
                type(graph_sizes) is not tuple
                or tuple(int(count) for count in counts) != graph_sizes
            ):
                raise ValueError(
                    "graph_sizes must exactly match the contiguous packed graph batch"
                )
        elif graph_sizes is not None:
            raise ValueError("graph_sizes requires a packed batch_index")

        _validate_edge_index(
            edge_index,
            num_nodes=inputs.shape[0],
            device=inputs.device,
        )
        periodic_groups = ()
        if self.full_attention_layers:
            if periodic_length is None:
                raise ValueError("hybrid full attention requires explicit nondimensional periodic length")
            sizes = ((inputs.shape[0],) if batch_index is None else
                     tuple(int(n) for n in counts.tolist()))
            grouped = ([(len(sizes), sizes[0])] if len(set(sizes)) == 1
                       else [(1, n) for n in sizes])
            groups = []
            offset = 0
            for b, n in grouped:
                end = offset + b*n
                lattice, side = periodic_lattice(coords[offset:end].reshape(b,n,3),
                                                 float(periodic_length))
                table = minimum_image_table(side, float(periodic_length),
                                            device=coords.device, dtype=coords.dtype)
                groups.append((lattice, side, table, canonical_lattice_order(lattice, side)))
                offset = end
            periodic_groups = tuple(groups)
        topologies = {}
        # Build only the local/dilated topologies actually consumed by
        # sparse blocks. Historical repeating schedules remain unchanged.
        active_hops = (self.attention_hop_schedule if not self.full_attention_layers else
                       tuple(self.attention_hop_schedule[i % len(self.attention_hop_schedule)]
                             for i in range(self.num_layers)
                             if i+1 not in self.full_attention_layers))
        for hop in dict.fromkeys(active_hops):
            name = _HOP_NAMES[hop]
            if hop == 1:
                raw_edges = edge_index
            else:
                if attention_edge_indices is None or name not in attention_edge_indices:
                    raise ValueError(f"DiNAT-DiT requires attention_edge_indices[{name!r}]")
                raw_edges = attention_edge_indices[name]
                _validate_edge_index(raw_edges,num_nodes=inputs.shape[0],device=inputs.device)
            topologies[hop] = self._attention_edges_with_optional_self(
                name,raw_edges,num_nodes=inputs.shape[0])

        hidden = self.input_projection(inputs)
        if self.use_absolute_coordinate_embedding:
            model_coords = coords
            if self.coordinate_normalization == "centered_bbox":
                model_coords = _normalize_coordinates_by_graph(
                    coords,
                    batch_index=batch_index,
                    eps=self.coordinate_normalization_eps,
                )
            hidden = hidden + self.coordinate_projection(model_coords)
        condition_embedding = self._condition_embedding(
            inputs,
            batch_index=batch_index,
            conditioning=conditioning,
        )

        displacements = {
            hop: edge_relative_displacement(coords,edges,periodic_length=periodic_length)
            for hop,edges in topologies.items()
        }
        sparse_adjs = dict.fromkeys(topologies)
        for hop,edges in topologies.items():
            if self.sparse_attention_backend == "dgl":
                sparse_adjs[hop] = _build_dgl_sparse_adjacency(edges,num_nodes=inputs.shape[0])
            elif self.sparse_attention_backend in {"torch_sparse","torch_sparse_triton"}:
                sparse_adjs[hop] = self._cached_torch_sparse_topology(
                    _HOP_NAMES[hop],edges,num_nodes=inputs.shape[0])

        for layer_index, block in enumerate(self.blocks):
            if layer_index+1 in self.full_attention_layers:
                kwargs = dict(edge_index=edge_index, batch_index=batch_index,
                              attention_kwargs={"periodic_groups": periodic_groups},
                              graph_sizes=graph_sizes)
                if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                    hidden = checkpoint(block, hidden, condition_embedding, **kwargs,
                                        use_reentrant=False, preserve_rng_state=True)
                else:
                    hidden = block(hidden, condition_embedding, **kwargs)
                if self._block_memory_observer is not None:
                    self._block_memory_observer(layer_index)
                continue
            hop = self.attention_hop_schedule[layer_index % len(self.attention_hop_schedule)]
            layer_edge_index = topologies[hop]
            layer_displacement = displacements[hop]
            layer_sparse_adj = sparse_adjs[hop]

            attention_kwargs: dict[str, object] = {
                "edge_displacement": layer_displacement,
            }
            if layer_sparse_adj is not None:
                attention_kwargs["sparse_adj"] = layer_sparse_adj

            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                # Bind the individual block and its fixed graph explicitly.
                # A closure over the loop variables would otherwise select
                # the last layer during backward recomputation.
                # Pass the differentiable geometric displacement as a tensor
                # argument so coordinate gradients are also well-defined.
                def rematerialized_block(
                    state: torch.Tensor,
                    condition: torch.Tensor,
                    displacement: torch.Tensor,
                    *,
                    fixed_block=block,
                    fixed_edges=layer_edge_index,
                    fixed_batch_index=batch_index,
                    fixed_graph_sizes=graph_sizes,
                    fixed_sparse_adj=layer_sparse_adj,
                ) -> torch.Tensor:
                    kwargs: dict[str, object] = {"edge_displacement": displacement}
                    if fixed_sparse_adj is not None:
                        kwargs["sparse_adj"] = fixed_sparse_adj
                    return fixed_block(
                        state, condition, edge_index=fixed_edges,
                        batch_index=fixed_batch_index,
                        attention_kwargs=kwargs,
                        graph_sizes=fixed_graph_sizes,
                    )

                hidden = checkpoint(
                    rematerialized_block,
                    hidden,
                    condition_embedding,
                    layer_displacement,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
            else:
                hidden = block(
                    hidden,
                    condition_embedding,
                    edge_index=layer_edge_index,
                    batch_index=batch_index,
                    attention_kwargs=attention_kwargs,
                    graph_sizes=graph_sizes,
                )
            if self._block_memory_observer is not None:
                self._block_memory_observer(layer_index)

        return self.final_layer(
            hidden,
            condition_embedding,
            batch_index=batch_index,
            graph_sizes=graph_sizes,
        )
