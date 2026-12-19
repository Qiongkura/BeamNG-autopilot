from __future__ import annotations

import numpy as np
import pytest

from beamng_autopilot.experiments.labels import (
    intervention_regions, lane_counts, lane_rates,
)


def bits(s):
    return np.array([[b == "1" for b in s]])


def test_stage_conservation_with_ignore():
    gt, a, b, keep = map(bits, ("11110000", "10101010", "11000101", "11111110"))
    start = lane_counts(gt, a, valid=keep)
    end = lane_counts(gt, b, valid=keep, previous=a)
    assert end == dict(tp=2, fp=1, fn=2, tn=2, valid=7, ignored=1,
                       recovered=1, lost=1, added_fp=1, removed_fp=2)
    assert start["tp"] + end["recovered"] - end["lost"] == end["tp"]
    assert start["fp"] + end["added_fp"] - end["removed_fp"] == end["fp"]


def test_no_line_denominators():
    counts = lane_counts(bits("00"), bits("10"))
    assert counts["fp"] == 1 and counts["fn"] == 0
    assert lane_rates(0, 1, 0) == dict(precision=0., recall=None, iou=0.)
    assert all(v is None for v in lane_rates(0, 0, 0).values())
    assert lane_rates(2, 1, 2)["iou"] == 0.4
    with pytest.raises(ValueError):
        lane_rates(1, -1, 1)


@pytest.mark.parametrize("bad", [bits("11"), np.ones((1, 3)), np.array([True])])
def test_bad_mask_refused(bad):
    with pytest.raises(ValueError):
        lane_counts(bits("000"), bad)


def test_intervention_requires_pavement_and_preserves_neighbor():
    regions = intervention_regions(
        bits("11100001"), bits("01000000"), bits("00011000"), bits("00010000"),
        bits("00000110"), bits("10001111"), valid=bits("11111110"), near=bits("11111101"))
    assert np.array_equal(regions["S"], bits("10000000"))
    assert np.array_equal(regions["U"], bits("00010000"))
    assert np.array_equal(regions["V"], bits("00000100"))
    with pytest.raises(ValueError):
        intervention_regions(*([bits("1")] * 6), valid=bits("1"), near=bits("1"))
