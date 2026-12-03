"""A7 simplex RoPE: geometry, matching, periodicity and sparse execution."""
from types import SimpleNamespace
from math import pi

import pytest
import torch
from omegaconf import OmegaConf

from graph_attention.geometry.connectivity import exact_two_hop_edge_index
from graph_attention.models.dinat_dit import AlternatingDilatedGeometricDiT
from graph_attention.models.dinat_modern import ContinuousRoPE
from graph_attention.training.model_factory import instantiate_controlled_model

SCALES = ((2, 3), (2, 4), (3, 4), (2, 4))
WAVES = (.13884009181744894, .2267249205292772, .2776801836348979)
TETRA = dict(rope_direction_scheme="tetrahedral", rope_periodic_mode_scales=SCALES)


def _rope(**kwargs):
    return ContinuousRoPE(4, 32, 3, .5, WAVES,
                         direction_scheme="tetrahedral",
                         periodic_mode_scales=kwargs.get("scales", SCALES))


def _model(backend="scatter", **kwargs):
    return AlternatingDilatedGeometricDiT(
        in_channels=5, out_channels=5, hidden_dim=128, num_heads=4,
        num_layers=2, spatial_dim=3, mlp_ratio=4, conditioning_channels=1,
        condition_embed_dim=128, use_absolute_coordinate_embedding=False,
        attention_hop_schedule=(1, 2), sparse_attention_backend=backend,
        rope_fraction=.5, positional_wavelengths=WAVES, **kwargs,
    )


def _case(device="cpu", packed=False):
    coords = torch.tensor([[.02,.1,.2],[.98,.1,.2],[.1,.4,.3],[.3,.58,.68]], device=device)
    edges = torch.tensor([[0,1,1,2,2,3,3,0],[1,0,2,1,3,2,0,3]], device=device)
    dilated = exact_two_hop_edge_index(edges.cpu(), 4).to(device)
    kw = dict(coords=coords, edge_index=edges, attention_edge_indices={"dilated": dilated},
              conditioning=torch.tensor([[.4]], device=device), periodic_length=1.)
    n = 4
    if packed:
        kw.update(coords=torch.cat((coords, (coords + .17).remainder(1.))),
                  edge_index=torch.cat((edges, edges+4), dim=1),
                  attention_edge_indices={"dilated":torch.cat((dilated,dilated+4),dim=1)},
                  conditioning=torch.tensor([[.4],[.7]],device=device),
                  batch_index=torch.arange(2,device=device).repeat_interleave(4),
                  graph_sizes=(4,4))
        n = 8
    return torch.randn(n,5,device=device), kw


def _activate(model):
    with torch.no_grad():
        for block in model.blocks:
            block.adaLN_modulation[-1].bias.fill_(.25)
        model.final_layer.projection.weight.normal_(std=.1)


def test_tetrahedral_shells_and_periodic_modes():
    rope = _rope()
    assert rope.wavevectors.shape == (4,8,3)
    assert not list(rope.parameters())
    shell = rope.wavevectors.double().reshape(4,2,4,3)/(2*pi)
    signs = torch.tensor([[1.,1.,1.],[1.,-1.,-1.],[-1.,1.,-1.],[-1.,-1.,1.]],
                         dtype=torch.float64)
    expected = torch.tensor(SCALES,dtype=torch.float64)[...,None,None] * signs
    torch.testing.assert_close(shell,expected,rtol=1e-6,atol=1e-6)
    unit = shell / shell.norm(dim=-1, keepdim=True)
    identity = torch.eye(3,dtype=torch.float64).expand(4,2,3,3)
    torch.testing.assert_close(unit.sum(-2),torch.zeros_like(unit.sum(-2)),atol=1e-12,rtol=0)
    torch.testing.assert_close(unit.transpose(-1,-2) @ unit,4/3*identity,atol=1e-12,rtol=0)
    # Check actual phases rather than merely the stored wavevector buffer.
    # Unit coordinate increments yield the integer mode; on a small box,
    # zero-mode fallback must remain a full tetrahedron.
    for length in (1.,.1,1.7):
        eps = length / 1000
        coords = torch.eye(3,dtype=torch.float64)*eps
        cos,sin = rope.phases(coords,periodic_length=length)
        actual = (torch.atan2(sin,cos)*length/(2*pi*eps)).permute(1,2,0).reshape(4,2,4,3)
        modes = (torch.tensor(SCALES,dtype=torch.float64)*length).round().clamp_min(1)
        torch.testing.assert_close(actual,modes[...,None,None]*signs,atol=1e-9,rtol=1e-9)


@pytest.mark.parametrize("kwargs", [
    dict(spatial_dim=2),
    dict(fraction=.25),
    dict(periodic_mode_scales=None),
    dict(periodic_mode_scales=((2,3),)),
    dict(periodic_mode_scales=((2,2),(2,4),(3,4),(2,4))),
    dict(periodic_mode_scales=((0,3),(2,4),(3,4),(2,4))),
    dict(periodic_mode_scales=((2.5,3),(2,4),(3,4),(2,4))),
])
def test_invalid_tetrahedral_configuration(kwargs):
    args = dict(heads=4,head_dim=32,spatial_dim=3,fraction=.5,wavelengths=WAVES,
                direction_scheme="tetrahedral",periodic_mode_scales=SCALES)
    args.update(kwargs)
    with pytest.raises(ValueError):
        ContinuousRoPE(**args)


@pytest.mark.parametrize("length", [None, 1., .1, 1.7])
def test_tetrahedral_scores_are_relative(length):
    torch.manual_seed(8)
    rope = _rope()
    scale = length if length is not None else 1.
    coords = torch.rand(5,3,dtype=torch.float64)*scale
    q,k = torch.randn(5,4,32,dtype=torch.float64),torch.randn(5,4,32,dtype=torch.float64)
    def score(c):
        qr,kr = rope(q,k,c,length)
        torch.testing.assert_close(qr.norm(dim=-1),q.norm(dim=-1),atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(kr[...,16:],k[...,16:],atol=0,rtol=0)
        return torch.einsum("ihd,jhd->ijh",qr,kr)
    shifted = coords+torch.tensor([.13,.37,-.22],dtype=torch.float64)*scale
    if length is not None:
        shifted = shifted.remainder(length)
    torch.testing.assert_close(score(coords),score(shifted),atol=1e-10,rtol=1e-10)


def test_mixed_default_preserves_historical_wavevectors():
    # Literal historical construction: no new scheme can change A2.
    dirs = [(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1),
            (1,-1,0),(1,0,-1),(0,1,-1),(1,1,1),(1,-1,1),(1,1,-1),(-1,1,1)]
    values=[]
    for h in range(4):
        for m in range(8):
            d=torch.tensor(dirs[(8*h+m)%len(dirs)],dtype=torch.float64)
            values.append(d/d.norm()*(2*pi/WAVES[m%len(WAVES)]))
    expected=torch.stack(values).reshape(4,8,3).float()
    old=ContinuousRoPE(4,32,3,.5,WAVES)
    explicit=ContinuousRoPE(4,32,3,.5,WAVES,direction_scheme="mixed")
    torch.testing.assert_close(old.wavevectors,expected,atol=0,rtol=0)
    torch.testing.assert_close(old.wavevectors,explicit.wavevectors,atol=0,rtol=0)
    assert set(old.state_dict()) == {"wavevectors"}


def test_a7_factory_matches_a2_and_restores_checkpoint():
    torch.manual_seed(41)
    x,kw = _case()
    probe = SimpleNamespace(inputs=x,targets=x,coords=kw["coords"],conditioning=kw["conditioning"])
    cfg = OmegaConf.create(dict(
        _target_="graph_attention.models.dinat_dit.AlternatingDilatedGeometricDiT",
        hidden_dim=128,num_heads=4,num_layers=2,mlp_ratio=4,condition_embed_dim=128,
        use_absolute_coordinate_embedding=False,attention_hop_schedule=[1,2],
        sparse_attention_backend="scatter",rope_fraction=.5,positional_wavelengths=list(WAVES)))
    a2,old_meta=instantiate_controlled_model(cfg,probe,seed=42)
    assert "rope_direction_scheme" not in old_meta["modernization"]
    cfg.rope_direction_scheme="tetrahedral"
    cfg.rope_periodic_mode_scales=[list(row) for row in SCALES]
    a7,meta=instantiate_controlled_model(cfg,probe,seed=42)
    assert meta["modernization"]["rope_direction_scheme"] == "tetrahedral"
    assert meta["modernization"]["rope_periodic_mode_scales"] == [list(row) for row in SCALES]
    assert a2.state_dict().keys() == a7.state_dict().keys()
    assert sum(p.numel() for p in a2.parameters()) == sum(p.numel() for p in a7.parameters())
    for name,p in a2.state_dict().items():
        if not name.endswith(".rope.wavevectors"):
            torch.testing.assert_close(a7.state_dict()[name],p,atol=0,rtol=0)
    _activate(a7)
    restored,_=instantiate_controlled_model(cfg,probe,seed=42)
    restored.load_state_dict(a7.state_dict(),strict=True)
    torch.testing.assert_close(restored(x,**kw),a7(x,**kw),atol=0,rtol=0)


@pytest.mark.parametrize("periodic", [False, True])
def test_a7_translation_and_permutation_both_hops(periodic):
    torch.manual_seed(53)
    model = _model(**TETRA)
    _activate(model)
    x,kw=_case()
    coords=kw["coords"]
    shifted=coords+torch.tensor([.13,.37,.22])
    if periodic:
        shifted=shifted.remainder(1.)
    else:
        kw["periodic_length"]=None
    y=model(x,**kw)
    assert y.abs().max()>0
    torch.testing.assert_close(model(x,**dict(kw,coords=shifted)),y,atol=5e-5,rtol=5e-5)
    order=torch.tensor([2,0,3,1])
    inverse=order.argsort()
    permuted=model(x[order],**dict(kw,coords=coords[order],
        edge_index=inverse[kw["edge_index"]],
        attention_edge_indices={"dilated":inverse[kw["attention_edge_indices"]["dilated"]]}))
    torch.testing.assert_close(permuted,y[order],atol=5e-5,rtol=5e-5)
    y.square().mean().backward()
    for block in model.blocks:
        grad=block.attention.qkv.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.norm()>0


@pytest.mark.parametrize("backend,device", [
    ("torch_sparse","cpu"),("torch_sparse","cuda"),("torch_sparse_triton","cuda"),
])
def test_a7_packed_sparse_forward_backward_checkpoint(backend,device):
    if device=="cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend=="torch_sparse_triton":
        pytest.importorskip("triton")
    torch.manual_seed(61)
    ref=_model(**TETRA).to(device)
    _activate(ref)
    sparse=_model(backend,activation_checkpointing=True,**TETRA).to(device)
    sparse.load_state_dict(ref.state_dict(),strict=True)
    x,kw=_case(device,packed=True)
    a=x.detach().clone().requires_grad_()
    b=x.detach().clone().requires_grad_()
    ya=ref(a,**kw)
    yb=sparse(b,**kw)
    tol=5e-4 if device=="cuda" else 5e-5
    torch.testing.assert_close(ya,yb,atol=tol,rtol=tol)
    ya.square().mean().backward()
    yb.square().mean().backward()
    torch.testing.assert_close(a.grad,b.grad,atol=tol,rtol=tol)
    for (name,p),(other,q) in zip(ref.named_parameters(),sparse.named_parameters(),strict=True):
        assert name==other
        if p.grad is None:
            assert q.grad is None
        else:
            assert torch.isfinite(q.grad).all()
            torch.testing.assert_close(p.grad,q.grad,atol=tol,rtol=tol)


def test_a7_hybrid_bf16():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 required")
    pytest.importorskip("triton")
    torch.manual_seed(62)
    model=_model("torch_sparse_triton",**TETRA).cuda()
    _activate(model)
    x,kw=_case("cuda",packed=True)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        y=model(x,**kw)
    assert y.dtype==torch.bfloat16 and torch.isfinite(y).all()
    y.float().square().mean().backward()
    for block in model.blocks:
        grad=block.attention.qkv.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.norm()>0
