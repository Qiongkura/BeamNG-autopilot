"""Stage 28 D8: the horizon speed cap must be the EXACT inverse of the
stopping margin the hold audit charges.

docs/T16_STAGE28_PREREG_20261130.md, V-28-1.

The value of this function is that it answers the same question as
``stopping_margin_m`` from the other side: "how much distance do I need
to stop from v" versus "given this distance, what is the highest v that
still stops".  If the two ever disagree, the speed layer and the D7 gate
would be enforcing two different braking models on the same path, which
is exactly what the stage-28 review warned against.
"""

from __future__ import annotations

import math

import pytest

from beamng_autopilot.obstacle_risk import (
    RISK_BRAKE_DECEL_MPS2, stopping_margin_m)
from beamng_autopilot.planning.longitudinal import horizon_speed_cap

LAT = 0.35
EXTRA = 0.5


# --------------------------------------------------------------------
# V-28-1(a): exact inverse
# --------------------------------------------------------------------
@pytest.mark.parametrize("v", [0.1, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0,
                               6.0, 7.0, 8.0, 10.0, 15.0])
def test_cap_is_the_exact_inverse_of_the_stopping_margin(v) -> None:
    dist, _ = stopping_margin_m(v, latency_s=LAT,
                                a_min_mps2=RISK_BRAKE_DECEL_MPS2,
                                extra_m=EXTRA)
    back = horizon_speed_cap(dist, latency_s=LAT,
                             a_min_mps2=RISK_BRAKE_DECEL_MPS2,
                             extra_margin_m=EXTRA)
    assert back == pytest.approx(v, rel=1e-12)


def test_round_trip_through_the_margin_is_stable() -> None:
    """cap -> margin -> cap must land on the same distance."""
    for arc in (2.0, 5.0, 8.726, 20.0, 50.0):
        cap = horizon_speed_cap(arc, latency_s=LAT,
                                a_min_mps2=RISK_BRAKE_DECEL_MPS2,
                                extra_margin_m=EXTRA)
        dist, _ = stopping_margin_m(cap, latency_s=LAT,
                                    a_min_mps2=RISK_BRAKE_DECEL_MPS2,
                                    extra_m=EXTRA)
        assert dist == pytest.approx(arc, rel=1e-12)


# --------------------------------------------------------------------
# V-28-1(b): boundaries
# --------------------------------------------------------------------
def test_none_arc_abstains() -> None:
    """UNKNOWN must NOT become a cap (absent evidence invents nothing)."""
    assert horizon_speed_cap(None) is None


@pytest.mark.parametrize("arc", [0.0, 0.1, 0.3, 0.5])
def test_no_room_left_returns_zero(arc) -> None:
    assert horizon_speed_cap(arc, extra_margin_m=EXTRA) == 0.0


def test_huge_arc_stays_finite_and_positive() -> None:
    got = horizon_speed_cap(10000.0)
    assert got is not None
    assert math.isfinite(got)
    assert got > 50.0


def test_non_positive_deceleration_abstains() -> None:
    assert horizon_speed_cap(10.0, a_min_mps2=0.0) is None
    assert horizon_speed_cap(10.0, a_min_mps2=-1.0) is None


# --------------------------------------------------------------------
# V-28-1(c): monotone in the arc
# --------------------------------------------------------------------
def test_cap_is_monotone_non_decreasing_in_the_arc() -> None:
    arcs = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    caps = [horizon_speed_cap(a) for a in arcs]
    assert all(c is not None for c in caps)
    assert all(b >= a - 1e-12 for a, b in zip(caps, caps[1:]))


# --------------------------------------------------------------------
# V-28-2(b): a long path must not restrict cruising
# --------------------------------------------------------------------
@pytest.mark.parametrize("arc", [20.0, 30.0, 50.0])
def test_long_paths_do_not_cap_a_7mps_cruise(arc) -> None:
    cap = horizon_speed_cap(arc)
    assert cap is not None
    assert cap >= 9.0          # never binds a 6-7 m/s plan


# --------------------------------------------------------------------
# The measured stage-26/27 frames (docs §3 V-28-2(c))
# --------------------------------------------------------------------
def test_r3_i25_caps_below_the_planned_speed() -> None:
    """i=25: plan_speed 6.7, arc 6.900 -> cap 4.849 (3 frames early)."""
    cap = horizon_speed_cap(6.900)
    assert cap is not None
    assert cap == pytest.approx(4.849, abs=1e-3)
    assert cap < 6.7


def test_r3_i28_caps_below_the_actual_speed() -> None:
    """i=28: v 5.54, arc 5.544 -> cap 4.223."""
    cap = horizon_speed_cap(5.544)
    assert cap is not None
    assert cap == pytest.approx(4.223, abs=1e-3)
    assert cap < 5.54


def test_start_frame_is_not_pinned() -> None:
    """s27 i=0: arc 13.827 -> 7.335, NOT zero (the car must pull away)."""
    cap = horizon_speed_cap(13.827)
    assert cap is not None
    assert cap == pytest.approx(7.335, abs=1e-3)
    assert cap > 1.0
