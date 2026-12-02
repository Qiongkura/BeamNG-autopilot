"""The perception-only lane width learned from two-sided pairs.

Why this exists: the one-sided fallback mirrors a lone painted edge at
``lane_width``, and that number used to be the 3.5 m default on every
frame.  Measured on ``s36_live_r1`` the real lane is 3.93-5.64 m wide, so
the mirrored centre sat ``(W - 3.5)/2`` off - up to 1.07 m - and the car
was dragged onto the centre line.  These tests pin the estimate to what
perception actually measured and nothing else.
"""

from __future__ import annotations

import pytest

from beamng_autopilot.fsd_stack import FSDStack
from beamng_autopilot.lane import (
    LANE_OFF_CENTER_WIDTH_MAX_M,
    LANE_WIDTH_DEFAULT_M,
    LANE_WIDTH_MIN_M,
)


def _stack() -> FSDStack:
    """Bare instance: only ``_learn_lane_width`` is under test."""
    st = object.__new__(FSDStack)
    st._observed_lane_width_m = float(LANE_WIDTH_DEFAULT_M)
    return st


def test_a_measured_width_pulls_the_estimate_toward_it() -> None:
    st = _stack()
    st._learn_lane_width(5.64)
    assert st._observed_lane_width_m > LANE_WIDTH_DEFAULT_M
    assert st._observed_lane_width_m < 5.64


def test_repeated_measurements_converge_on_the_real_width() -> None:
    st = _stack()
    for _ in range(40):
        st._learn_lane_width(5.64)
    assert st._observed_lane_width_m == pytest.approx(5.64, abs=0.05)


def test_a_single_measurement_moves_the_estimate_only_slightly() -> None:
    st = _stack()
    st._learn_lane_width(5.64)
    assert st._observed_lane_width_m == pytest.approx(
        0.8 * LANE_WIDTH_DEFAULT_M + 0.2 * 5.64, abs=1e-9)


def test_the_estimate_is_clamped_to_the_single_lane_range() -> None:
    st = _stack()
    for _ in range(100):
        st._learn_lane_width(9.0)          # beyond a lane: ignored
    assert st._observed_lane_width_m == pytest.approx(LANE_WIDTH_DEFAULT_M)
    for _ in range(100):
        st._learn_lane_width(0.5)          # nonsense: ignored
    assert st._observed_lane_width_m == pytest.approx(LANE_WIDTH_DEFAULT_M)
    assert LANE_WIDTH_MIN_M <= st._observed_lane_width_m
    assert st._observed_lane_width_m <= LANE_OFF_CENTER_WIDTH_MAX_M


def test_broken_samples_leave_the_estimate_alone() -> None:
    st = _stack()
    for bad in (None, float("nan"), float("inf"), "x", [], object()):
        st._learn_lane_width(bad)
    assert st._observed_lane_width_m == pytest.approx(LANE_WIDTH_DEFAULT_M)


def test_the_estimate_never_reads_the_map_width() -> None:
    """A map lane width must not leak in even when it is set.

    ``_learn_lane_width`` takes ONE argument - the paired measurement.
    This test pins that by setting ``map_lane_width_m`` to a value the
    estimate must ignore; a future edit that consults it fails here.
    """
    st = _stack()
    st.map_lane_width_m = 9.5
    st._learn_lane_width(4.0)
    assert st._observed_lane_width_m == pytest.approx(
        0.8 * LANE_WIDTH_DEFAULT_M + 0.2 * 4.0, abs=1e-9)
