"""Pixel and instance accounting for the lane-only development experiments."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from beamng_autopilot.experiments.labels import (
    lane_edge_counts, lane_instance_iou, match_lane_instances,
)


def mask(row):
    return np.array([[v == "1" for v in row]])


def test_bands_exclude_paint_and_unknown_and_preserve_denominators():
    result = lane_edge_counts(mask("01000"), mask("11110"), mask("10100"),
                              valid=mask("01111"), radii=(0, 1, 2))
    assert result == {
        "negative": 3, "fp": 2, "edge": 1,
        "bands": {0: {"negative": 1, "fp": 1}, 1: {"negative": 2, "fp": 2},
                  2: {"negative": 3, "fp": 2}},
    }


def test_euclidean_bands_and_missing_reference():
    zero = np.zeros((3, 3), bool)
    edge = zero.copy()
    edge[1, 1] = True
    counts = lane_edge_counts(zero, ~zero, edge, valid=~zero, radii=[1, 2])
    assert counts["bands"][1]["fp"] == 5
    assert counts["bands"][2]["fp"] == 9
    empty = lane_edge_counts(zero, ~zero, zero, valid=~zero, radii=[10**6])
    assert empty["bands"][10**6] == {"negative": 0, "fp": 0}
    assert empty["fp"] == 9


@pytest.mark.parametrize("radii", [[-1], [1.1], [1, 1], [False]])
def test_refuse_broken_radii(radii):
    m = mask("1")
    with pytest.raises(ValueError):
        lane_edge_counts(m, m, m, valid=m, radii=radii)


def test_ignore_clipping_and_duplicate_predictions():
    a, b = mask("10111"), mask("00111")
    scores = lane_instance_iou([a], [b, b], valid=mask("01111"))
    assert np.array_equal(scores, [[1., 1.]])
    result = match_lane_instances(scores, threshold=1.)
    assert result["tp"] == result["fp"] == 1 and result["fn"] == 0
    assert len(result["matches"]) == 1
    with pytest.raises(ValueError, match="empty"):
        lane_instance_iou([a], [mask("10000")], valid=mask("01111"))
    with pytest.raises(ValueError):
        lane_instance_iou([mask("1")], [], valid=a)


@pytest.mark.parametrize("n,m", [(0, 2), (0, 0), (1, 0)])
def test_empty_frame_counts(n, m):
    a = mask("1")
    scores = lane_instance_iou([a] * n, [a] * m, valid=a)
    assert match_lane_instances(scores) == dict(matches=[], tp=0, fp=m, fn=n)


def test_cardinality_before_overlap_and_inclusive_threshold():
    a = np.array([[.99, .3], [.3, .29]])
    result = match_lane_instances(a, threshold=.30)
    assert result["matches"] == [(0, 1), (1, 0)]
    assert result["tp"] == 2 and result["fp"] == result["fn"] == 0


def test_optimum_matches_small_exhaustive_search():
    rng = np.random.default_rng(347)
    for n, m in [(1, 1), (2, 4), (4, 3)]:
        for _ in range(20):
            a = rng.random((n, m))
            result = match_lane_instances(a, threshold=.4)
            def choices():
                for cols in itertools.permutations(range(m + n), n):
                    if all(j >= m or a[i, j] >= .4 for i, j in enumerate(cols)):
                        vals = [a[i, j] for i, j in enumerate(cols) if j < m]
                        yield len(vals), sum(vals)

            tp, total = max(choices())
            assert result["tp"] == tp
            assert sum(a[i, j] for i, j in result["matches"]) == pytest.approx(total)


@pytest.mark.parametrize("matrix,t", [
    ([[1.01]], .5), ([[-.01]], .5), ([[np.nan]], .5), ([1.], .5),
    ([[0.]], 0.), ([[1.]], 1.01), ([[1.]], np.nan),
])
def test_invalid_assignment_inputs(matrix, t):
    with pytest.raises(ValueError):
        match_lane_instances(matrix, threshold=t)
