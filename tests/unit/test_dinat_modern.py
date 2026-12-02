"""Qualification tests for relative-only DiNAT modernization."""
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from graph_attention.geometry import edge_relative_displacement
from graph_attention.geometry.connectivity import exact_two_hop_edge_index
from graph_attention.models.dinat_dit import AlternatingDilatedGeometricDiT
from graph_attention.models.dinat_modern import ContinuousRoPE, HeadRMSNorm
from graph_attention.training.model_factory import instantiate_controlled_model


def _options():
    return dict(qk_norm=True, rope_fraction=.5, relative_bias_mode="fourier",
                ffn_type="swiglu", positional_wavelengths=(.1,.3,1.))


def _model(backend="scatter", *, hop_schedule=(1,), **kwargs):
    return AlternatingDilatedGeometricDiT(
        in_channels=5, out_channels=5, hidden_dim=24, num_heads=3,
        num_layers=2, spatial_dim=3, mlp_ratio=2, conditioning_channels=1,
        condition_embed_dim=16, use_absolute_coordinate_embedding=False,
        attention_hop_schedule=hop_schedule, sparse_attention_backend=backend, **kwargs,
    )


def _case():
    # No edge lies on the periodic minimum-image cut locus (|delta|=L/2).
    # The 0--1 edge still crosses a periodic face. Half-box ties are tested
    # separately because the historical signed displacement is discontinuous.
    coords = torch.tensor([[.02,.1,.2],[.98,.1,.2],[.1,.4,.3],[.3,.58,.68]])
    edges = torch.tensor([[0,1,1,2,2,3,3,0],[1,0,2,1,3,2,0,3]])
    return torch.randn(4,5), dict(coords=coords, edge_index=edges,
                                 conditioning=torch.tensor([[.4]]), periodic_length=1.)


def _nontrivial(model):
    # Avoid passing symmetry tests on identically zero DiT outputs.
    with torch.no_grad():
        for block in model.blocks:
            block.adaLN_modulation[-1].bias.fill_(.25)
        model.final_layer.projection.weight.normal_(std=.2)


def test_rotary_scores_and_periodic_wrap():
    rope = ContinuousRoPE(3,8,3,.5,(.1,.3,1.))
    q, k = torch.randn(4,3,8), torch.randn(4,3,8)
    _, kwargs = _case()
    coords = kwargs["coords"]
    def scores(c, length):
        qr, kr = rope(q,k,c,length)
        return torch.einsum("ihd,jhd->ijh",qr,kr)
    torch.testing.assert_close(scores(coords,None),scores(coords+.25,None),
                               atol=4e-5,rtol=4e-5)
    wraps = torch.tensor([[1.,0.,0.],[0.,-1.,0.],[0.,0.,2.],[1.,1.,-1.]])
    torch.testing.assert_close(scores(coords,1.),scores(coords+wraps,1.),
                               atol=4e-5,rtol=4e-5)
    qr, kr = rope(q,k,coords)
    torch.testing.assert_close(qr.norm(dim=-1),q.norm(dim=-1))
    torch.testing.assert_close(kr[...,4:],k[...,4:])


def test_head_rms_norm():
    x = torch.randn(4,3,8)
    torch.testing.assert_close(HeadRMSNorm(3,8)(x).square().mean(-1),
                               torch.ones(4,3),atol=1e-5,rtol=1e-5)


def test_model_symmetry_and_gradients():
    torch.manual_seed(9)
    model = _model(**_options())
    _nontrivial(model)
    x, kw = _case()
    y = model(x,**kw)
    assert y.abs().max() > 0
    shift = torch.tensor([.13,.37,.22])
    shifted = (kw["coords"] + shift) % 1.
    displacement = edge_relative_displacement(kw["coords"], kw["edge_index"], periodic_length=1.)
    shifted_displacement = edge_relative_displacement(shifted, kw["edge_index"], periodic_length=1.)
    assert displacement.abs().max() < .49
    torch.testing.assert_close(displacement, shifted_displacement, atol=1e-6, rtol=0)
    torch.testing.assert_close(y,model(x,**dict(kw,coords=shifted)),
                               atol=3e-5,rtol=3e-5)
    order = torch.tensor([2,0,3,1])
    yp = model(x[order],**dict(kw,coords=kw["coords"][order],
                             edge_index=order.argsort()[kw["edge_index"]]))
    torch.testing.assert_close(y[order],yp,atol=3e-5,rtol=3e-5)
    y.square().mean().backward()
    for block in model.blocks:
        for param in (block.attention.q_norm.weight,block.attention.k_norm.weight,
                      block.attention.relative_bias_extension.net[-1].weight,
                      block.mlp.in_proj.weight):
            assert param.grad is not None and torch.isfinite(param.grad).all()
            assert param.grad.abs().max() > 0
    with pytest.raises(NotImplementedError):
        model.require_legacy_partition_execution()


def test_csr_checkpoint_forward_backward_parity():
    torch.manual_seed(11)
    ref = _model(**_options())
    _nontrivial(ref)
    csr = _model("torch_sparse",activation_checkpointing=True,**_options())
    csr.load_state_dict(ref.state_dict(),strict=True)
    x, kw = _case()
    a, b = x.clone().requires_grad_(),x.clone().requires_grad_()
    ya,yb = ref(a,**kw),csr(b,**kw)
    torch.testing.assert_close(ya,yb,atol=3e-5,rtol=3e-5)
    ya.square().mean().backward()
    yb.square().mean().backward()
    torch.testing.assert_close(a.grad,b.grad,atol=5e-5,rtol=5e-5)
    for (name,p),(other,q) in zip(ref.named_parameters(),csr.named_parameters()):
        assert name == other
        if p.grad is None:
            assert q.grad is None
        else:
            torch.testing.assert_close(p.grad,q.grad,atol=5e-5,rtol=5e-5)


def test_factory_matches_legacy_and_checkpoint_contract():
    x, kw = _case()
    probe = SimpleNamespace(inputs=x,targets=x,coords=kw["coords"],
                            conditioning=kw["conditioning"])
    cfg = OmegaConf.create(dict(
        _target_="graph_attention.models.dinat_dit.AlternatingDilatedGeometricDiT",
        hidden_dim=24,num_heads=3,num_layers=2,mlp_ratio=2,condition_embed_dim=16,
        use_absolute_coordinate_embedding=False,attention_hop_schedule=[1],
        sparse_attention_backend="scatter",
    ))
    base,_ = instantiate_controlled_model(cfg,probe,seed=42)
    cfg.update(_options())
    modern,meta = instantiate_controlled_model(cfg,probe,seed=42)
    assert meta["modernization"]["qk_norm"]
    for name,value in base.state_dict().items():
        if ".mlp." not in name:
            torch.testing.assert_close(value,modern.state_dict()[name],atol=0,rtol=0)
    for block in modern.blocks:
        assert torch.count_nonzero(block.attention.relative_bias_extension(torch.randn(5,3))) == 0
    copy,_ = instantiate_controlled_model(cfg,probe,seed=42)
    _nontrivial(modern)
    copy.load_state_dict(modern.state_dict(),strict=True)
    torch.testing.assert_close(copy(x,**kw),modern(x,**kw))


def test_relative_only_a0_rejects_unqualified_m41_paths():
    # M41 executors still add absolute coordinate projection unconditionally.
    legacy_relative = _model()
    with pytest.raises(NotImplementedError, match="relative-only"):
        legacy_relative.require_legacy_partition_execution()


def test_rope_periodic_wavevectors_are_reciprocal_lattice_modes():
    rope = ContinuousRoPE(4, 32, 3, 0.5, (0.05, 0.2, 0.8))
    coords = torch.tensor([[0.11, 0.24, 0.39], [0.83, 0.46, 0.91]])
    q = torch.randn(2, 4, 32)
    k = torch.randn(2, 4, 32)
    wrapped = coords + torch.tensor([[2., -1., 0.], [-3., 1., 4.]])
    q0, k0 = rope(q, k, coords, periodic_length=1.)
    q1, k1 = rope(q, k, wrapped, periodic_length=1.)
    torch.testing.assert_close(q0, q1, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(k0, k1, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("backend", ["torch_sparse", "torch_sparse_triton"])
def test_gpu_sparse_modern_parity_and_checkpoint(backend):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "torch_sparse_triton":
        pytest.importorskip("triton")
    torch.manual_seed(29)
    scatter = _model("scatter", **_options()).cuda()
    _nontrivial(scatter)
    sparse = _model(backend, activation_checkpointing=True, **_options()).cuda()
    sparse.load_state_dict(scatter.state_dict(), strict=True)
    x, kwargs = _case()
    kwargs = {key: value.cuda() if isinstance(value, torch.Tensor) else value
              for key, value in kwargs.items()}
    a = x.cuda().requires_grad_()
    b = a.detach().clone().requires_grad_()
    y0 = scatter(a, **kwargs)
    y1 = sparse(b, **kwargs)
    torch.testing.assert_close(y0, y1, atol=5e-4, rtol=5e-4)
    y0.square().mean().backward()
    y1.square().mean().backward()
    torch.testing.assert_close(a.grad, b.grad, atol=5e-4, rtol=5e-4)
    for (name, p), (other, q) in zip(scatter.named_parameters(),
                                     sparse.named_parameters(), strict=True):
        assert name == other
        if p.grad is None:
            assert q.grad is None
        else:
            assert torch.isfinite(q.grad).all()
            torch.testing.assert_close(p.grad, q.grad, atol=5e-4, rtol=5e-4)


@pytest.mark.parametrize("checkpointing", [False, True])
def test_gpu_bf16_modern_sparse_island(checkpointing):
    pytest.importorskip("triton")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 required")
    model = _model("torch_sparse_triton", activation_checkpointing=checkpointing,
                   **_options()).cuda()
    _nontrivial(model)
    x, kwargs = _case()
    kwargs = {key: value.cuda() if isinstance(value, torch.Tensor) else value
              for key, value in kwargs.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(x.cuda(), **kwargs)
    assert result.dtype == torch.bfloat16
    assert torch.isfinite(result).all()
    result.float().square().mean().backward()
    for block in model.blocks:
        for param in (block.attention.q_norm.weight,
                      block.attention.k_norm.weight,
                      block.attention.relative_bias_extension.net[-1].weight,
                      block.mlp.in_proj.weight):
            assert param.grad is not None and torch.isfinite(param.grad).all()


@pytest.mark.parametrize("bias_mode", ["displacement", "distance", "fourier"])
@pytest.mark.parametrize("periodic", [False, True])
def test_trained_bias_symmetries_with_dilated_topology(bias_mode, periodic):
    # Exercise both attention shells and a nonzero learned residual bias.
    # Testing only the zero-initialized residual cannot establish its symmetry.
    torch.manual_seed(73)
    model = _model(hop_schedule=(1, 2),
                   **dict(_options(), relative_bias_mode=bias_mode))
    _nontrivial(model)
    with torch.no_grad():
        for block in model.blocks:
            if bias_mode != "displacement":
                block.attention.relative_bias_extension.net[-1].weight.normal_(std=.1)
    x, kw = _case()
    coords, edges = kw["coords"], kw["edge_index"]
    dilated = exact_two_hop_edge_index(edges, len(coords))
    assert dilated.numel() > 0
    kw["attention_edge_indices"] = {"dilated": dilated}
    kw["periodic_length"] = 1. if periodic else None
    shifted = coords + torch.tensor([.13, .37, .22])
    if periodic:
        shifted = shifted.remainder(1.)
        for topology in (edges, dilated):
            delta = edge_relative_displacement(coords, topology, periodic_length=1.)
            delta_shifted = edge_relative_displacement(shifted, topology, periodic_length=1.)
            assert delta.abs().max() < .49
            torch.testing.assert_close(delta, delta_shifted, atol=1e-6, rtol=0)
    y = model(x, **kw)
    assert y.abs().max() > 0
    torch.testing.assert_close(model(x, **dict(kw, coords=shifted)), y,
                               atol=3e-5, rtol=3e-5)
    order = torch.tensor([2, 0, 3, 1])
    inverse = order.argsort()
    permuted = model(x[order], **dict(
        kw, coords=coords[order], edge_index=inverse[edges],
        attention_edge_indices={"dilated": inverse[dilated]},
    ))
    torch.testing.assert_close(permuted, y[order], atol=3e-5, rtol=3e-5)


def test_half_box_cut_locus_rope_scores_not_signed_displacement():
    # Keep an explicit half-box case for the rotary scores. No assertion
    # of continuity is made for the legacy signed-displacement MLP there.
    coords = torch.tensor([[0.02, .10, .20], [.30, .60, .70]])
    edges = torch.tensor([[0, 1], [1, 0]])
    delta = edge_relative_displacement(coords, edges, periodic_length=1.)
    torch.testing.assert_close(delta[:, 1:].abs(), torch.full((2, 2), .5))
    shifted = (coords + torch.tensor([.13, .37, .22])).remainder(1.)
    shifted_delta = edge_relative_displacement(shifted, edges, periodic_length=1.)
    torch.testing.assert_close(shifted_delta.abs(), delta.abs(), atol=1e-6, rtol=0)
    torch.manual_seed(74)
    rope = ContinuousRoPE(3, 8, 3, .5, (.1, .3, 1.))
    q, k = torch.randn(2, 3, 8), torch.randn(2, 3, 8)
    def scores(c):
        qr, kr = rope(q, k, c, periodic_length=1.)
        return (qr[edges[1]] * kr[edges[0]]).sum(-1)
    torch.testing.assert_close(scores(shifted), scores(coords), atol=4e-5, rtol=4e-5)
