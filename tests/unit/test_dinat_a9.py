"""Pure full rotary sparse attention: preserved A2 bank and backend parity."""
from types import SimpleNamespace
import pytest
import torch
from omegaconf import OmegaConf

from graph_attention.geometry.connectivity import exact_two_hop_edge_index
from graph_attention.models.dinat_modern import ContinuousRoPE
from graph_attention.training.model_factory import instantiate_controlled_model
from scripts.dinat_modern_campaign import WAVELENGTHS


def test_a9_preserves_a2_modes():
    half = ContinuousRoPE(4, 32, 3, .5, WAVELENGTHS)
    full = ContinuousRoPE(4, 32, 3, 1., WAVELENGTHS,
                          direction_scheme="mixed_a2_extended")
    torch.testing.assert_close(full.wavevectors[:, :8], half.wavevectors, rtol=0, atol=0)
    modes = (full.wavevectors / (2 * torch.pi)).round()
    for head in modes:
        keys = {min(tuple(row.tolist()), tuple((-row).tolist())) for row in head}
        assert len(keys) == 16
        assert torch.all(head.abs().sum(-1) > 0)
    coords = torch.rand(7, 3)
    q, k = torch.randn(7, 4, 32), torch.randn(7, 4, 32)
    qr, kr = full(q, k, coords, 1.)
    torch.testing.assert_close(qr.norm(dim=-1), q.norm(dim=-1))
    torch.testing.assert_close(kr.norm(dim=-1), k.norm(dim=-1))
    qa, ka = half(q, k, coords, 1.)
    torch.testing.assert_close(qr[..., :16], qa[..., :16], rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(kr[..., :16], ka[..., :16], rtol=2e-6, atol=2e-6)


def build(backend, bias, fraction, checkpointing=False):
    x = torch.randn(4, 5)
    coords = torch.tensor([[.02,.1,.2],[.98,.1,.2],[.1,.4,.3],[.3,.58,.68]])
    edges = torch.tensor([[0,1,1,2,2,3,3,0],[1,0,2,1,3,2,0,3]])
    cond = torch.tensor([[.4]])
    cfg = OmegaConf.create(dict(
        _target_="graph_attention.models.dinat_dit.AlternatingDilatedGeometricDiT",
        hidden_dim=128,num_heads=4,num_layers=2,mlp_ratio=4,condition_embed_dim=128,
        use_absolute_coordinate_embedding=False,attention_hop_schedule=[1,2],
        sparse_attention_backend=backend,activation_checkpointing=checkpointing,
        rope_fraction=fraction,relative_bias_mode=bias,
        positional_wavelengths=list(WAVELENGTHS),
        rope_direction_scheme="mixed_a2_extended" if fraction == 1. else "mixed",
    ))
    model, meta = instantiate_controlled_model(
        cfg, SimpleNamespace(inputs=x,targets=x,coords=coords,conditioning=cond), seed=42)
    kw = dict(coords=coords,edge_index=edges,conditioning=cond,periodic_length=1.,
              attention_edge_indices={"dilated": exact_two_hop_edge_index(edges,len(coords))})
    return model, meta, x, kw


def test_a9_removes_bias_and_preserves_initialization(monkeypatch):
    a2, _, _, _ = build("scatter", "displacement", .5)
    a9, meta, x, kw = build("scatter", "none", 1.)
    assert meta["coordinate_conditioning"] == "relative_rope_only"
    assert all(b.attention.geometry_mlp is None for b in a9.blocks)
    assert not any("geometry_mlp" in n for n in a9.state_dict())
    for name,p in a9.state_dict().items():
        if not name.endswith("wavevectors"):
            torch.testing.assert_close(p,a2.state_dict()[name],rtol=0,atol=0)
    def forbidden(*args, **kwargs):
        raise AssertionError("A9 must not construct relative edge displacements")
    monkeypatch.setattr("graph_attention.models.dinat_dit.edge_relative_displacement", forbidden)
    with torch.no_grad():
        for b in a9.blocks:
            b.adaLN_modulation[-1].bias.fill_(.25)
        a9.final_layer.projection.weight.normal_(std=.2)
    y = a9(x, **kw)
    assert y.abs().max() > 0
    torch.testing.assert_close(y, a9(x, **dict(kw,coords=(kw["coords"]+.13)%1.)),
                               atol=5e-5,rtol=5e-5)
    y.square().mean().backward()
    assert a9.blocks[0].attention.qkv.weight.grad.abs().max() > 0


def test_a9_sparse_triton_backward():
    assert torch.cuda.is_available(), "A9 qualification requires CUDA"
    import triton
    a, _, x, kw = build("scatter", "none", 1.)
    b, _, _, _ = build("torch_sparse_triton", "none", 1., checkpointing=True)
    with torch.no_grad():
        for block in a.blocks:
            block.adaLN_modulation[-1].bias.fill_(.25)
        a.final_layer.projection.weight.normal_(std=.2)
    b.load_state_dict(a.state_dict(),strict=True)
    a,b = a.cuda(),b.cuda()
    kw = {k: (v.cuda() if isinstance(v, torch.Tensor) else
              {j:t.cuda() for j,t in v.items()} if isinstance(v,dict) else v)
          for k,v in kw.items()}
    x = x.cuda().requires_grad_()
    z = x.detach().clone().requires_grad_()
    ya,yb = a(x,**kw),b(z,**kw)
    torch.testing.assert_close(ya,yb,atol=5e-4,rtol=5e-4)
    ya.square().mean().backward()
    yb.square().mean().backward()
    torch.testing.assert_close(x.grad,z.grad,atol=5e-4,rtol=5e-4)
    for (n,p),(m,q) in zip(a.named_parameters(),b.named_parameters(),strict=True):
        assert n == m
        if p.grad is None:
            assert q.grad is None
        else:
            assert q.grad is not None and torch.isfinite(q.grad).all()
            torch.testing.assert_close(p.grad,q.grad,atol=5e-4,rtol=5e-4)
