import pytest
from scripts.m47_12_long_campaign import nearest_milestone


def test_nearest_milestone_and_tie():
    hours={100:17.5,110:19.25,120:21.0,130:22.75}
    assert nearest_milestone(hours,20.44,[100,110,120,130])==120
    assert nearest_milestone(hours,18.375,[100,110,120])==100
    with pytest.raises(ValueError,match="outside"):
        nearest_milestone(hours,30,[100,110,120,130])
