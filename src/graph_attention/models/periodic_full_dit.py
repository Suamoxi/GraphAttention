"""Opt-in global DiT on a cubic periodic quotient.

The two scientific variants differ only in positional interaction. The
relative-bias FlexAttention and tiled execution paths implement the same
score equation. Historical Full DiT and DiNAT are unchanged.
"""
from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from graph_attention.geometry.periodic_lattice import (
    periodic_lattice, minimum_image_table, pair_displacement_indices, periodic_rope_phases,
    canonical_lattice_order, canonical_displacement_index,
)
from .dit_common import _BaseDiTGraphTransformer, _validate_packed_batch_index
from .full_dit import FullDiTMultiheadAttention
from .geometric_transformer import _validate_model_coords
from .sparse_transformer import _validate_hidden_inputs, _validate_model_inputs


def apply_periodic_rope(q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent channel pairs of [B,H,N,D]; leave the remaining channels."""
    d = 2 * cos.shape[-1]
    if d > q.shape[-1] or cos.shape != sin.shape or cos.shape[:2] != (q.shape[0], q.shape[2]):
        raise ValueError("incompatible periodic rotary channels or phases")
    pairs = q[..., :d].unflatten(-1, (-1, 2))
    a, b = pairs.unbind(-1)
    c, s = cos[:, None].to(q.dtype), sin[:, None].to(q.dtype)
    rotated = torch.stack((a*c - b*s, a*s + b*c), dim=-1).flatten(-2)
    return torch.cat((rotated, q[..., d:]), dim=-1)


@lru_cache(maxsize=1)
def _compiled_flex():
    # Lazy import: older runtimes and RoPE do not need FlexAttention.
    from torch.nn.attention.flex_attention import flex_attention
    return torch.compile(flex_attention, dynamic=False, fullgraph=True)


def relative_attention_flex(q, k, v, table, lattice, side, scale, *, ordering=None):
    """Fused score lookup with canonical node order and a trainable bias table."""
    if not q.is_cuda:
        raise ValueError("FlexAttention periodic bias is qualified on CUDA only")

    # The NVIDIA PyTorch 2.7 build only rewrites score_mod indexing when
    # ALL indices are tensors. Mixed lattice[b, ki, 0] indexing caused a
    # fake-tensor scalar extraction during the joint forward/backward trace.
    # Canonicalize outside the compiled kernel and use integer arithmetic
    # instead of six per-score coordinate lookups. Preserve native ordering
    # in the model interface, including for different exporter permutations.
    order, restore = canonical_lattice_order(lattice, side) if ordering is None else ordering

    def permute_nodes(x, permutation):
        return x.gather(2, permutation[:, None, :, None].expand_as(x))

    q, k, v = (permute_nodes(x, order) for x in (q, k, v))

    def score_mod(score, b, h, qi, ki):
        index = canonical_displacement_index(qi, ki, side)
        # Keep both indices as scalar tensors. This uses FlexAttention's
        # own learnable-buffer indexing/backward transformation.
        return score + table[h, index]

    attended = _compiled_flex()(q, k, v, score_mod=score_mod, scale=scale)
    return permute_nodes(attended, restore)


def relative_attention_tiled(q, k, v, table, lattice, side, scale, chunk):
    """Exact query-tiled softmax across ALL keys; recompute tiles on backward.

    Explicit bias memory is O(B*H*chunk*N), not O(B*H*N*N). This is a
    bounded reference/fallback, not a claim of fused-kernel performance.
    SDPA may select its math implementation for a tile with trainable bias.
    """
    if type(chunk) is not int or not 1 <= chunk <= 512:
        raise ValueError("relative bias query tile must be between 1 and 512")

    def one_tile(qt, keys, values, bias, qxyz, xyz):
        index = pair_displacement_indices(qxyz, xyz, side)
        mask = bias[:, index].permute(1, 0, 2, 3).to(qt.dtype)
        return F.scaled_dot_product_attention(qt, keys, values, attn_mask=mask,
                                              dropout_p=0., scale=scale)

    out = []
    for start in range(0, q.shape[-2], chunk):
        stop = min(start + chunk, q.shape[-2])
        args = (q[:, :, start:stop], k, v, table, lattice[:, start:stop], lattice)
        if torch.is_grad_enabled() and any(x.requires_grad for x in args[:4]):
            tile = checkpoint(one_tile, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            tile = one_tile(*args)
        out.append(tile)
    return torch.cat(out, dim=-2)


def _rope_sdpa(q, k, v, scale):
    if not q.is_cuda:
        return F.scaled_dot_product_attention(q, k, v, dropout_p=0., scale=scale)
    # Never permit a full-resolution CUDA math fallback allocating N^2 scores.
    from torch.nn.attention import SDPBackend, sdpa_kernel
    backends = [getattr(SDPBackend, name) for name in
                ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION")
                if hasattr(SDPBackend, name)]
    with sdpa_kernel(backends):
        return F.scaled_dot_product_attention(q, k, v, dropout_p=0., scale=scale)


class PeriodicFullDiTAttention(FullDiTMultiheadAttention):
    def __init__(self, hidden_dim, num_heads, *, positional_encoding,
                 relative_bias_backend, bias_query_chunk_size, qkv_bias, out_proj_bias):
        super().__init__(hidden_dim, num_heads, dropout=0., use_sdpa=True,
                         qkv_bias=qkv_bias, out_proj_bias=out_proj_bias)
        self.positional_encoding = positional_encoding
        self.relative_bias_backend = relative_bias_backend
        self.bias_query_chunk_size = bias_query_chunk_size
        if positional_encoding == "relative_bias":
            # Exactly the existing geometric sparse attention MLP dimensions.
            self.geometry_mlp = nn.Sequential(nn.Linear(3, self.num_heads), nn.GELU(),
                                              nn.Linear(self.num_heads, self.num_heads, bias=False))

    def forward(self, inputs, *, edge_index, batch_index, periodic_groups):
        del edge_index, batch_index
        _validate_hidden_inputs(inputs, expected_channels=self.hidden_dim,
                                parameter=self.qkv.weight, allow_autocast=True)
        outputs = []
        start = 0
        for lattice, side, geometry, ordering in periodic_groups:
            b, n, _ = lattice.shape
            stop = start + b*n
            dense = inputs[start:stop].reshape(b, n, self.hidden_dim)
            qkv = self.qkv(dense).reshape(b, n, 3, self.num_heads, self.head_dim)
            q, k, v = (z.transpose(1, 2) for z in qkv.unbind(2))
            if self.positional_encoding == "rope":
                cos, sin = geometry
                q = apply_periodic_rope(q, cos, sin)
                k = apply_periodic_rope(k, cos, sin)
                attended = _rope_sdpa(q, k, v, self.scale)
            else:
                # The table is differentiable and shared across graphs of
                # this side/period. Each layer has its own learned MLP.
                table = self.geometry_mlp(geometry).T.contiguous()
                if self.relative_bias_backend == "flex":
                    attended = relative_attention_flex(
                        q, k, v, table, lattice, side, self.scale, ordering=ordering)
                else:
                    attended = relative_attention_tiled(
                        q, k, v, table, lattice, side, self.scale, self.bias_query_chunk_size)
            outputs.append(self.out_proj(attended.transpose(1, 2).reshape(b*n, self.hidden_dim)))
            start = stop
        if start != inputs.shape[0]:
            raise ValueError("periodic geometry does not cover packed graph nodes")
        return torch.cat(outputs, dim=0) if len(outputs) != 1 else outputs[0]


class PeriodicFullDiTGraphTransformer(_BaseDiTGraphTransformer):
    """Global attention with no absolute positional projection in the forward path."""
    def __init__(self, *, positional_encoding: str, relative_bias_backend: str = "flex",
                 rope_harmonics=(1, 2, 4, 8, 12), bias_query_chunk_size: int = 128,
                 use_sdpa: bool = True, qkv_bias: bool = True, out_proj_bias: bool = False,
                 **common):
        if common["spatial_dim"] != 3 or common.get("dropout", 0.) != 0. or not use_sdpa:
            raise ValueError("periodic Full DiT currently requires 3D, dropout=0 and SDPA enabled")
        if positional_encoding not in ("rope", "relative_bias"):
            raise ValueError("unknown periodic positional encoding")
        if relative_bias_backend not in ("flex", "tiled"):
            raise ValueError("unknown relative bias backend")
        if type(bias_query_chunk_size) is not int or not 1 <= bias_query_chunk_size <= 512:
            raise ValueError("invalid bounded query tile size")
        harmonics = tuple(rope_harmonics)
        head_dim = common["hidden_dim"] // common["num_heads"]
        if positional_encoding == "rope" and 6*len(harmonics) > head_dim:
            raise ValueError("not enough head channels for 3D periodic RoPE")
        super().__init__(**common, uses_local_edges=False,
                         attention_factory=lambda dim, heads: PeriodicFullDiTAttention(
                             dim, heads, positional_encoding=positional_encoding,
                             relative_bias_backend=relative_bias_backend,
                             bias_query_chunk_size=bias_query_chunk_size,
                             qkv_bias=qkv_bias, out_proj_bias=out_proj_bias))
        self.use_absolute_coordinate_embedding = False
        self.positional_encoding = positional_encoding
        self.relative_bias_backend = relative_bias_backend
        self.rope_harmonics = harmonics
        self.bias_query_chunk_size = bias_query_chunk_size
        # Keep the inactive coordinate projection in the state dictionary to
        # preserve the exact matched Full DiT initialization contract.

    def _periodic_groups(self, coords, counts, length):
        groups = []
        start = 0
        sizes = [(len(counts), counts[0])] if len(set(counts)) == 1 else [(1, n) for n in counts]
        for b, n in sizes:
            stop = start + b*n
            lattice, side = periodic_lattice(coords[start:stop].reshape(b, n, 3), length)
            ordering = None
            if self.positional_encoding == "rope":
                geometry = periodic_rope_phases(lattice, side, self.rope_harmonics, dtype=coords.dtype)
            else:
                geometry = minimum_image_table(side, length, device=coords.device, dtype=coords.dtype)
                if self.relative_bias_backend == "flex":
                    ordering = canonical_lattice_order(lattice, side)
            groups.append((lattice, side, geometry, ordering))
            start = stop
        return tuple(groups)

    def forward(self, inputs, *, edge_index, coords, batch_index=None, conditioning=None,
                attention_edge_indices: Mapping[str, torch.Tensor] | None = None,
                periodic_length: float | None = None):
        del attention_edge_indices
        if periodic_length is None:
            raise ValueError("periodic Full DiT requires explicit nondimensional box length")
        _validate_model_inputs(inputs, expected_channels=self.in_channels,
                               parameter=self.input_projection.weight)
        _validate_model_coords(coords, num_nodes=inputs.shape[0], spatial_dim=3,
                               dtype=inputs.dtype, device=inputs.device)
        counts = ((inputs.shape[0],) if batch_index is None else
                  tuple(_validate_packed_batch_index(batch_index, num_nodes=inputs.shape[0],
                                                    device=inputs.device).tolist()))
        groups = self._periodic_groups(coords, counts, float(periodic_length))
        hidden = self.input_projection(inputs)
        condition = self._condition_embedding(inputs, batch_index=batch_index,
                                              conditioning=conditioning)
        kwargs = dict(edge_index=edge_index, batch_index=batch_index,
                      attention_kwargs={"periodic_groups": groups})
        for block in self.blocks:
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                hidden = checkpoint(block, hidden, condition, **kwargs, use_reentrant=False,
                                    preserve_rng_state=True)
            else:
                hidden = block(hidden, condition, **kwargs)
        return self.final_layer(hidden, condition, batch_index=batch_index)
