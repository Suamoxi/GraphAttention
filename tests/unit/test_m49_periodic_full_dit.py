"""Nontrivial periodic translation, packing and trainable bias reference gates."""
import math
from types import SimpleNamespace
import pytest
import torch
from omegaconf import OmegaConf

from graph_attention.geometry.periodic_lattice import (
    periodic_lattice, minimum_image_table, pair_displacement_indices, periodic_rope_phases,
    canonical_lattice_order, canonical_displacement_index,
)
from graph_attention.geometry.relative import edge_relative_displacement
from graph_attention.models.periodic_full_dit import (
    PeriodicFullDiTGraphTransformer, apply_periodic_rope, relative_attention_flex,
    relative_attention_tiled,
)
from graph_attention.training.model_factory import instantiate_controlled_model


def cube(side, dtype=torch.float64, device="cpu"):
    a = torch.arange(side, dtype=dtype, device=device)
    return torch.cartesian_prod(a, a, a)


def test_lattice_coordinate_order_and_minimum_image():
    coords = cube(4)
    p = torch.randperm(len(coords))
    x = coords[p] + 7
    lattice, side = periodic_lattice(x[None], 4.)
    assert side == 4 and torch.equal(lattice[0], coords[p].long())
    table = minimum_image_table(side, 4., device=x.device, dtype=x.dtype)
    idx = pair_displacement_indices(lattice, lattice, side)[0]
    q, k = torch.meshgrid(torch.arange(len(x)), torch.arange(len(x)), indexing="ij")
    edges = torch.stack((k.flatten(), q.flatten()))
    expected = edge_relative_displacement(x, edges, periodic_length=4.)
    torch.testing.assert_close(table[idx].reshape(-1, 3), expected, atol=0, rtol=0)
    bad = x.clone()
    bad[0] = bad[1]
    with pytest.raises(ValueError, match="duplicate or missing"):
        periodic_lattice(bad[None], 4.)


@pytest.mark.parametrize("side", [3, 4, 5, 8])
def test_canonical_flex_displacement_indices(side):
    # Every pair on odd/even cubes, independently shuffled graph order.
    torch.manual_seed(17)
    xyz = cube(side).long()
    n = len(xyz)
    lattice = torch.stack([xyz[torch.randperm(n)] for _ in range(2)])
    order, restore = canonical_lattice_order(lattice, side)
    canonical = lattice.gather(1, order[..., None].expand_as(lattice))
    assert torch.equal(canonical, xyz.expand_as(lattice))
    assert torch.equal(canonical.gather(1, restore[..., None].expand_as(lattice)), lattice)
    nodes = torch.arange(n)
    index = canonical_displacement_index(nodes[:, None], nodes[None, :], side)
    native = pair_displacement_indices(lattice, lattice, side)
    assert torch.equal(index[restore[:, :, None], restore[:, None, :]], native)


def test_rope_relative_rotations_and_unrotated_channels():
    torch.manual_seed(42)
    xyz = cube(4).long()[None]
    q = torch.randn(1, 2, 64, 8, dtype=torch.float64)
    k = torch.randn_like(q)
    c, s = periodic_rope_phases(xyz, 4, (1,), dtype=q.dtype)
    cs, ss = periodic_rope_phases((xyz + torch.tensor([1, 2, 3])) % 4, 4, (1,), dtype=q.dtype)
    a, b = apply_periodic_rope(q, c, s), apply_periodic_rope(k, c, s)
    aa, bb = apply_periodic_rope(q, cs, ss), apply_periodic_rope(k, cs, ss)
    torch.testing.assert_close(a @ b.transpose(-2, -1), aa @ bb.transpose(-2, -1),
                               atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(a[..., -2:], q[..., -2:], atol=0, rtol=0)
    with pytest.raises(ValueError, match="below Nyquist"):
        periodic_rope_phases(xyz, 4, (2,), dtype=q.dtype)


def _bias_case(device, dtype, heads=2, head_dim=8, side=4):
    torch.manual_seed(17)
    xyz = cube(side, device=device).long()
    n = len(xyz)
    lattice = torch.stack([xyz[torch.randperm(n, device=device)] for _ in range(2)])
    tensors = [torch.randn(2, heads, n, head_dim, device=device, dtype=dtype) for _ in range(3)]
    tensors.append(torch.randn(heads, n, device=device, dtype=dtype)*.1)
    weight = torch.randn_like(tensors[0])
    return lattice, tensors, weight


def _output_grads(op, tensors, weight, *, trainable_bias=True):
    x = [v.detach().clone().requires_grad_(i < 3 or trainable_bias)
         for i, v in enumerate(tensors)]
    out = op(*x)
    grads = torch.autograd.grad((out*weight).sum(), [v for v in x if v.requires_grad])
    assert all(torch.isfinite(g).all() for g in grads)
    if trainable_bias:
        assert grads[-1].abs().max() > 0
    return (out.detach(), *[g.detach() for g in grads])


def test_tiled_relative_bias_forward_and_backward():
    lattice, tensors, weight = _bias_case("cpu", torch.float64)
    scale = 1/math.sqrt(8)
    index = pair_displacement_indices(lattice, lattice, 4)

    def dense(q, k, v, table):
        logits = q @ k.transpose(-2, -1) * scale + table[:, index].permute(1, 0, 2, 3)
        return logits.softmax(-1) @ v

    expected = _output_grads(dense, tensors, weight)
    actual = _output_grads(lambda q,k,v,b: relative_attention_tiled(
        q,k,v,b,lattice,4,scale,13), tensors, weight)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-11)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires actual target CUDA FlexAttention")
@pytest.mark.parametrize("side,trainable_bias", [(4, False), (4, True), (8, True)],
                         ids=["fixed_bias", "learned_bias", "learned_bias_multitile"])
def test_flex_cuda_bias_backward(side, trainable_bias):
    # Fixed bias isolates kernel tracing/QKV backward from captured-buffer
    # gradient support. The multitile case exercises shared-bias accumulation.
    lattice, tensors, weight = _bias_case(
        "cuda", torch.float32, heads=4, head_dim=32, side=side)
    scale = 1/math.sqrt(32)
    old_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        expected = _output_grads(lambda q,k,v,b: relative_attention_tiled(
            q,k,v,b,lattice,side,scale,32), tensors, weight, trainable_bias=trainable_bias)
        ordering = canonical_lattice_order(lattice, side)
        actual = _output_grads(lambda q,k,v,b: relative_attention_flex(
            q,k,v,b,lattice,side,scale,ordering=ordering), tensors, weight,
            trainable_bias=trainable_bias)
        for a,b in zip(actual, expected):
            torch.testing.assert_close(a,b,rtol=3e-3,atol=3e-4)
    finally:
        torch.set_float32_matmul_precision(old_precision)


def model_args(mode):
    return dict(in_channels=5, out_channels=5, hidden_dim=16, num_heads=2,
                num_layers=2, spatial_dim=3, conditioning_channels=1,
                condition_embed_dim=16, positional_encoding=mode,
                relative_bias_backend="tiled", rope_harmonics=(1,), bias_query_chunk_size=17)


def activate(model):
    # Avoid passing equivariance checks merely because adaLN and head are zero.
    with torch.no_grad():
        model.final_layer.projection.weight.normal_(std=.1)
        for block in model.blocks:
            block.adaLN_modulation[-1].weight.normal_(std=.05)
            block.adaLN_modulation[-1].bias.normal_(std=.05)


@pytest.mark.parametrize("mode", ["rope", "relative_bias"])
def test_periodic_model_translation_renumbering_packed_and_gradients(mode):
    torch.manual_seed(23)
    model = PeriodicFullDiTGraphTransformer(**model_args(mode)).double()
    activate(model)
    xyz = cube(4)
    x = torch.randn(len(xyz), 5, dtype=xyz.dtype)
    t = torch.tensor([[.4]], dtype=xyz.dtype)
    edges = torch.empty(2, 0, dtype=torch.long)

    def call(x, coords, batch=None, times=t):
        return model(x, coords=coords, edge_index=edges, batch_index=batch,
                     conditioning=times, periodic_length=4.)

    y = call(x, xyz)
    assert y.abs().max() > 1e-5
    shifted = (xyz.long() + torch.tensor([1,2,3])) % 4
    perm = (shifted[:,0]*4+shifted[:,1])*4+shifted[:,2]
    torch.testing.assert_close(call(x[perm], xyz), y[perm], atol=1e-9, rtol=1e-9)
    p = torch.randperm(len(xyz))
    torch.testing.assert_close(call(x[p], xyz[p]), y[p], atol=1e-9, rtol=1e-9)

    # Unequal graph sizes with a common physical period, different origin/order.
    xyz2 = cube(5)*(.8) + 10
    x2 = torch.randn(len(xyz2), 5, dtype=xyz.dtype)
    t2 = t+1
    batch = torch.repeat_interleave(torch.arange(2), torch.tensor([len(x),len(x2)]))
    packed = call(torch.cat((x,x2)), torch.cat((xyz,xyz2)), batch, torch.cat((t,t2)))
    torch.testing.assert_close(packed, torch.cat((y,call(x2,xyz2,times=t2))),
                               atol=1e-9, rtol=1e-9)
    loss = packed.square().mean()
    loss.backward()
    assert all(p.grad is None for p in model.coordinate_projection.parameters())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if mode == "relative_bias":
        for block in model.blocks:
            assert any(p.grad is not None and p.grad.abs().max()>0
                       for p in block.attention.geometry_mlp.parameters())


@pytest.mark.parametrize("mode", ["rope", "relative_bias"])
def test_flow_matching_training_sampling_contract(mode):
    from dataclasses import replace
    from test_m49_periodic_endpoints import periodic_fixture
    from graph_attention.training.data_pipeline import GraphTaskCollator, task_batch_to_device
    from graph_attention.data.avbp import AVBP_FIELD_CATALOG
    from graph_attention.tasks.flow_matching import _flow_problem, _model_velocity
    from graph_attention.data.periodic_endpoints import lift_periodic_endpoints
    from scripts.train_generative import _forward_model

    _, reduction, sample, task, _ = periodic_fixture()
    collator = GraphTaskCollator(task, AVBP_FIELD_CATALOG, {})
    batch = task_batch_to_device(collator([sample]), device=torch.device("cpu"), dtype=torch.float32)
    model = PeriodicFullDiTGraphTransformer(**model_args(mode)).eval()
    activate(model)
    times = torch.tensor([.4])
    state = torch.randn_like(batch.inputs)
    problem = _flow_problem(batch, times, state, time_embedding_scale=1000.)
    problem = replace(problem, inputs=state)
    with torch.no_grad():
        expected = _forward_model(model, problem)
        actual = _model_velocity(model, batch, state, times, time_embedding_scale=1000.)
        torch.testing.assert_close(actual, expected)
        generated = task.sample_standardized(model,batch,steps=2,sampling_keys=("a",))
    assert generated.shape == state.shape and torch.isfinite(generated).all()
    lifted = lift_periodic_endpoints(generated, reduction)
    torch.testing.assert_close(lifted[reduction.retained], generated, atol=0,rtol=0)


def test_factory_shared_initialization():
    probe = SimpleNamespace(inputs=torch.randn(64,5), targets=torch.randn(64,5),
                            coords=cube(4).float(), conditioning=torch.ones(1,1))
    cfg = OmegaConf.create(dict(_target_="graph_attention.models.full_dit.FullDiTGraphTransformer",
                                hidden_dim=16,num_heads=2,num_layers=2,mlp_ratio=4,
                                condition_embed_dim=16))
    base,_ = instantiate_controlled_model(cfg,probe,seed=42)
    cfg._target_ = "graph_attention.models.periodic_full_dit.PeriodicFullDiTGraphTransformer"
    cfg.rope_harmonics = [1]
    cfg.positional_encoding = "rope"
    rope,_ = instantiate_controlled_model(cfg,probe,seed=42)
    cfg.positional_encoding = "relative_bias"
    cfg.relative_bias_backend = "tiled"
    tiled,_ = instantiate_controlled_model(cfg,probe,seed=42)
    cfg.relative_bias_backend = "flex"
    flex,_ = instantiate_controlled_model(cfg,probe,seed=42)
    assert set(rope.state_dict()) == set(base.state_dict())
    for name,p in base.state_dict().items():
        for model in (rope,tiled,flex):
            torch.testing.assert_close(p,model.state_dict()[name],atol=0,rtol=0)
    for name,p in tiled.state_dict().items():
        torch.testing.assert_close(p,flex.state_dict()[name],atol=0,rtol=0)
