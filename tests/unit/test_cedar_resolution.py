"""Cartesian direct shells must exactly match generic shortest-path geometry."""
import json

import pytest
import torch

from graph_attention.geometry.cartesian import periodic_cartesian_shell_edge_index
from graph_attention.geometry.connectivity import exact_two_hop_edge_index
from graph_attention.data.splits import load_explicit_split_manifest


@pytest.mark.parametrize("side", [5, 7, 8])
def test_periodic_shell_equivalence(side):
    n = side**3
    one = periodic_cartesian_shell_edge_index(side, 1)
    two = periodic_cartesian_shell_edge_index(side, 2)
    assert one.shape == (2, 6*n)
    assert two.shape == (2, 18*n)
    for hop, edges, degree in ((1,one,6),(2,two,18)):
        for row in edges:
            torch.testing.assert_close(torch.bincount(row, minlength=n),
                                       torch.full((n,),degree))
        keys = edges[0]*n+edges[1]
        assert torch.unique(keys).numel() == len(keys)
        assert not torch.any(edges[0] == edges[1])
        i,j,k = edges//(side*side), (edges//side)%side, edges%side
        delta = torch.stack((i[0]-i[1],j[0]-j[1],k[0]-k[1]))
        delta = delta.abs()
        torch.testing.assert_close(torch.minimum(delta, side-delta).sum(0),
                                   torch.full((len(keys),),hop))
    generic = exact_two_hop_edge_index(one, n)
    torch.testing.assert_close((two[0]*n+two[1]).sort().values,
                               (generic[0]*n+generic[1]).sort().values)
    for wrap in (side-1, (side-1)*side, (side-1)*side**2):
        assert ((one[0]==0)&(one[1]==wrap)).any()


def test_explicit_validation_only_opt_in(tmp_path):
    p = tmp_path/"split.json"
    p.write_text(json.dumps(dict(train_ids=["a"],validation_ids=["b"],
                                 test_ids=[],excluded_ids=["gap"])))
    ids = ("a","b","gap")
    with pytest.raises(ValueError):
        load_explicit_split_manifest(p, ids, ids)
    split, excluded = load_explicit_split_manifest(p, ids, ids, allow_empty_test=True)
    assert split.train_ids == ("a",)
    assert split.validation_ids == ("b",)
    assert split.test_ids == ()
    assert excluded == ("gap",)
