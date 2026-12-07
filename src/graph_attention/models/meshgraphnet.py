"""Conditioned residual MeshGraphNet with optional X-MGN multiscale topology."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from graph_attention.geometry.relative import edge_relative_displacement
from .dit_common import (
    _broadcast_graph_features,
    _num_graphs,
    _sinusoidal_condition_features,
)
from .geometric_transformer import _validate_model_coords
from .sparse_transformer import _positive_count, _validate_edge_index, _validate_model_inputs


def _encoder(in_dim: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.SiLU(),
        nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
    )


class MeshGraphNetBlock(nn.Module):
    """Residual edge update, sum aggregation and residual node update."""

    def __init__(self, hidden: int):
        super().__init__()
        # Split the first edge linear into three projections: algebraically
        # equivalent to concatenating [edge, source, target], but smaller.
        self.edge_in = nn.Linear(hidden, hidden)
        self.source_in = nn.Linear(hidden, hidden, bias=False)
        self.target_in = nn.Linear(hidden, hidden, bias=False)
        self.edge_out = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.node_update = _encoder(2 * hidden, hidden)

    def forward(self, nodes, edges, source, target):
        edge_update = self.edge_in(edges)
        edge_update = edge_update + self.source_in(nodes)[source]
        edge_update = edge_update + self.target_in(nodes)[target]
        edges = edges + self.edge_out(edge_update)
        aggregate = edges.new_zeros((nodes.shape[0], edges.shape[1]))
        aggregate.index_add_(0, target, edges)
        nodes = nodes + self.node_update(torch.cat((nodes, aggregate), dim=-1))
        return nodes, edges


class MeshGraphNet(nn.Module):
    """MeshGraphNet vector field; X-MGN when multiscale=True.

    The packed graph interface is shared with the existing Flow Matching
    backbones. Absolute coordinates are not supplied to the node encoder.
    Fourier time/regime features reuse the DiT condition feature definition.
    """

    use_absolute_coordinate_embedding = False

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_dim: int = 128,
        num_layers: int = 10,
        spatial_dim: int = 3,
        conditioning_channels: int = 1,
        condition_embed_dim: int = 128,
        multiscale: bool = True,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = _positive_count(in_channels, "in_channels")
        self.out_channels = _positive_count(out_channels, "out_channels")
        self.hidden_dim = _positive_count(hidden_dim, "hidden_dim")
        self.num_layers = _positive_count(num_layers, "num_layers")
        self.spatial_dim = _positive_count(spatial_dim, "spatial_dim")
        self.conditioning_channels = int(conditioning_channels)
        if self.conditioning_channels < 0:
            raise ValueError("conditioning_channels must be nonnegative")
        self.condition_embed_dim = _positive_count(condition_embed_dim, "condition_embed_dim")
        self.multiscale = bool(multiscale)
        self.activation_checkpointing = bool(activation_checkpointing)
        d = self.hidden_dim
        self.node_encoder = _encoder(self.in_channels, d)
        self.edge_encoder = _encoder(self.spatial_dim + 1, d)
        self.condition_projection = (
            nn.Sequential(
                nn.Linear(self.conditioning_channels * self.condition_embed_dim, d),
                nn.SiLU(), nn.Linear(d, d),
            ) if self.conditioning_channels else None
        )
        self.blocks = nn.ModuleList(MeshGraphNetBlock(d) for _ in range(self.num_layers))
        self.decoder = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, self.out_channels))
        # Match the existing DiT convention of a zero initial vector field.
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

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
    ) -> torch.Tensor:
        _validate_model_inputs(
            inputs, expected_channels=self.in_channels, parameter=self.node_encoder[0].weight
        )
        _validate_model_coords(
            coords, num_nodes=inputs.shape[0], spatial_dim=self.spatial_dim,
            dtype=inputs.dtype, device=inputs.device,
        )
        if self.multiscale:
            if attention_edge_indices is None or "xmgn" not in attention_edge_indices:
                raise ValueError("multiscale MeshGraphNet requires geometry=x_meshgraphnet")
            edge_index = attention_edge_indices["xmgn"]
        _validate_edge_index(edge_index, num_nodes=len(inputs), device=inputs.device)
        num_graphs = _num_graphs(batch_index, len(inputs))
        nodes = self.node_encoder(inputs)
        if self.condition_projection is not None:
            if conditioning is None or conditioning.shape != (num_graphs, self.conditioning_channels):
                raise ValueError("conditioning must have shape [B, conditioning_channels]")
            if conditioning.device != inputs.device or conditioning.dtype != inputs.dtype:
                raise ValueError("conditioning must share input device and dtype")
            condition = self.condition_projection(_sinusoidal_condition_features(
                conditioning, embed_dim=self.condition_embed_dim,
            ))
            nodes = nodes + _broadcast_graph_features(
                condition, batch_index=batch_index, num_nodes=len(inputs),
            )
        elif conditioning is not None and conditioning.shape != (num_graphs, 0):
            raise ValueError("unexpected conditioning")

        delta = edge_relative_displacement(coords, edge_index, periodic_length=periodic_length)
        edges = self.edge_encoder(torch.cat((delta, delta.norm(dim=-1, keepdim=True)), dim=-1))
        source, target = edge_index
        for block in self.blocks:
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                nodes, edges = checkpoint(block, nodes, edges, source, target, use_reentrant=False)
            else:
                nodes, edges = block(nodes, edges, source, target)
        return self.decoder(nodes)
