"""Periodic synthetic benchmark graph parity with the exact Manhattan shells."""
import torch
from scripts.benchmark_m49_scaling import periodic_edges

def test_periodic_scaling_shells():
    side = 8
    for hop, degree in ((1, 6), (2, 18)):
        source, target = periodic_edges(side, hop)
        n = side**3
        assert source.numel() == degree*n
        assert torch.equal(target.bincount(minlength=n), torch.full((n,), degree))
        assert torch.equal(source.bincount(minlength=n), torch.full((n,), degree))
        assert (source*n+target).unique().numel() == degree*n
        def xyz(i):
            return torch.stack((i//side**2, i//side % side, i % side))
        delta = (xyz(source)-xyz(target)).abs()
        assert torch.all(torch.minimum(delta, side-delta).sum(0) == hop)
