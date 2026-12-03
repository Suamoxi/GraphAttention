import pytest
from scripts.m47_12_long_campaign import nearest_milestone


def test_nearest_milestone_and_tie():
    hours={100:17.5,110:19.25,120:21.0,130:22.75}
    assert nearest_milestone(hours,20.44,[100,110,120,130])==120
    assert nearest_milestone(hours,18.375,[100,110,120])==100
    with pytest.raises(ValueError,match="outside"):
        nearest_milestone(hours,30,[100,110,120,130])


def test_campaign_plan_uses_actual_timings_and_milestones(tmp_path):
    import json
    from types import SimpleNamespace
    from scripts.m47_12_long_campaign import plan

    full=tmp_path/"full"
    patch=tmp_path/"patch"
    out=tmp_path/"campaign"
    for d, seconds in ((full,630.),(patch,370.)):
        d.mkdir()
        (d/"history.json").write_text(json.dumps({"epochs":[{"epoch":i,"epoch_wall_seconds":seconds} for i in range(300)]}))
        for e in range(10,301,10):
            (d/f"epoch_{e:04d}.pt").touch()
    out.mkdir()
    plan(SimpleNamespace(train_dir=full,partition_dir=patch,campaign_dir=out))
    report=json.loads((out/"plan.json").read_text())
    assert len(report["entries"])==8
    assert len(report["pairs"])==5
    pairs={p["label"]:p for p in report["pairs"]}
    assert pairs["equal_time_p200"]["full_epoch"]==120
    assert pairs["equal_time_p300"]["full_epoch"]==180
    assert pairs["equal_epoch_250"]["patch_epoch"]==250
    assert pairs["equal_epoch_250"]["full_epoch"]==250
