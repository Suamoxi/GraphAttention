from types import SimpleNamespace
import torch

from scripts.m47_12_partition import PatchPlanner, core_loss, random_origin


def test_wrapped_patch_geometry_native_permutation():
    side=8
    coords=torch.cartesian_prod(*(torch.arange(side,dtype=torch.float64),)*3)
    perm=torch.randperm(side**3,generator=torch.Generator().manual_seed(7))
    mesh=SimpleNamespace(coords=coords[perm])
    p=PatchPlanner(torch.device("cpu"),core=2,halo=2)
    ids=p.ids(mesh,side,(7,7,7))
    assert ids.unique().numel()==6**3
    assert ids.numel()==6**3 and p.local_core.numel()==8
    expected=torch.cartesian_prod(*(torch.tensor([7.,0.],dtype=torch.float64),)*3)
    assert torch.equal(mesh.coords[ids[p.local_core]],expected)
    for edges,hop in ((p.edges,1),(p.dilated,2)):
        delta=mesh.coords[ids[edges[0]]]-mesh.coords[ids[edges[1]]]
        delta=(delta+side/2).remainder(side)-side/2
        assert torch.all(delta.abs().sum(dim=1)==hop)
        degree=torch.bincount(edges[1],minlength=ids.numel())
        assert torch.all(degree[p.local_core]==(6 if hop==1 else 18))


def test_weighted_core_estimator_preserves_full_parent_loss_in_expectation():
    q=SimpleNamespace(inputs=torch.zeros(4,1),targets=torch.zeros(4,1),
                      node_weights=torch.tensor([1.,2.,3.,4.]))
    pred=torch.tensor([[1.],[2.],[3.],[4.]])
    expected=(q.node_weights*pred[:,0].square()).sum()/q.node_weights.sum()
    losses=[]
    for i in range(4):
        ids=torch.tensor([i,(i+1)%4])
        losses.append(core_loss(pred[ids],q,ids))
    assert torch.allclose(torch.stack(losses).mean(),expected)
    assert random_origin(128,100,"sample")==random_origin(128,100,"sample")


def test_scratch_campaign_contract():
    from scripts.m47_12_partition import CORE, HALO, START, TARGET, STAGES
    assert (CORE, HALO, CORE+2*HALO)==(64,15,94)
    assert START==0 and TARGET==100 and STAGES==(50,100)


def test_rng_alignment_is_checkpointed_and_rejects_mismatch(tmp_path):
    import json
    import pytest
    from scripts.m47_12_partition import require_rng_alignment, tensor_sha256

    generator=torch.Generator().manual_seed(1042)
    references={"50":{"training_rng_sha256":tensor_sha256(generator.get_state())}}
    require_rng_alignment(tmp_path,50,generator,references)
    path=tmp_path/"rng_alignment_0050.json"
    assert json.loads(path.read_text())["matched"] is True
    torch.rand(1,generator=generator)
    with pytest.raises(RuntimeError,match="RNG streams differ"):
        require_rng_alignment(tmp_path,50,generator,references)
    assert json.loads(path.read_text())["matched"] is False
