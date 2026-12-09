"""Cheap contract checks for balanced A9 mixed-resolution sampling."""
from collections import Counter
import numpy as np

from scripts.train_cedar_a9_mixed import ARMS, ACCUMULATION, schedule, population_metrics


def test_schedule_balance_and_rotation():
    parents=tuple(f"parent_{i}" for i in range(30))
    for arm,sides in ARMS.items():
        visited={sid:[] for sid in parents}
        for epoch in range(len(sides)):
            order=schedule(parents,arm,epoch)
            assert order==schedule(parents,arm,epoch)
            assert sorted(sid for _,sid in order)==sorted(parents)
            assert Counter(n for n,_ in order)=={n:30//len(sides) for n in sides}
            for start in range(0,30,ACCUMULATION):
                assert Counter(n for n,_ in order[start:start+ACCUMULATION])=={
                    n:ACCUMULATION//len(sides) for n in sides}
            for n,sid in order:
                visited[sid].append(n)
        assert all(sorted(v)==sorted(sides) for v in visited.values())


def test_population_metrics_reports_invalid_samples():
    a=dict(valid=True,nodes=10,invalid_nodes=0,k_rad_per_m=[1.,2.],
           E_m3_per_s2=[2.,4.],tke_m2_s2=3.)
    b=dict(valid=False,nodes=10,invalid_nodes=2)
    result=population_metrics([a,b])
    assert result["samples"]==2 and result["valid_samples"]==1
    assert np.isclose(result["invalid_node_fraction"],.1)
    assert result["E_m3_per_s2"]==[2.,4.]
