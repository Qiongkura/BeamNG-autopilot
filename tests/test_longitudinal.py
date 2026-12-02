"""Longitudinal composition + jerk limiting (plan phase D4)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from beamng_autopilot.obstacle_risk import ttc_speed_cap
from beamng_autopilot.planning.longitudinal import (
    LONG_CONFIDENCE_FLOOR,
    LONG_MAX_ACCEL_MPS2,
    LONG_MAX_DECEL_MPS2,
    LONG_MAX_JERK_MPS3,
    LongitudinalPlanner,
)


# ---------------------------------------------------------------------------
# composition
# ---------------------------------------------------------------------------

def test_curvature_cap_from_radius() -> None:
    p = LongitudinalPlanner(comfort_lat_mps2=2.0)
    t = p.compose(plan_speed=20.0, radius_m=16.0)
    assert t.curvature == pytest.approx(math.sqrt(2.0 * 16.0))
    assert t.target == pytest.approx(math.sqrt(32.0))


def test_missing_radius_does_not_cap() -> None:
    t = LongitudinalPlanner().compose(plan_speed=8.0)
    assert math.isinf(t.curvature)
    assert t.target == pytest.approx(8.0)


def test_obstacle_cap_matches_the_risk_model_formula() -> None:
    t = LongitudinalPlanner().compose(plan_speed=20.0, gap_m=10.0, ttc_s=2.0)
    assert t.obstacle == pytest.approx(ttc_speed_cap(10.0, 5.0))


def test_obstacle_inside_the_margin_targets_zero() -> None:
    t = LongitudinalPlanner().compose(plan_speed=6.0, gap_m=1.0)
    assert t.target == 0.0


def test_confidence_scales_down_but_never_up() -> None:
    p = LongitudinalPlanner()
    weak = p.compose(plan_speed=10.0, road_conf=0.0, line_conf=0.0)
    assert weak.confidence == pytest.approx(LONG_CONFIDENCE_FLOOR)
    assert weak.target == pytest.approx(10.0 * LONG_CONFIDENCE_FLOOR)
    # the WEAKEST confidence governs: 0.9 does not pass as 1.0
    strong = p.compose(plan_speed=10.0, road_conf=1.0, line_conf=0.9)
    assert strong.confidence == pytest.approx(
        LONG_CONFIDENCE_FLOOR + (1.0 - LONG_CONFIDENCE_FLOOR) * 0.9)
    assert strong.target == pytest.approx(10.0 * strong.confidence)
    full = p.compose(plan_speed=10.0, road_conf=1.0, line_conf=1.0)
    assert full.confidence == pytest.approx(1.0)
    assert full.target == pytest.approx(10.0)            # never above plan
    assert p.compose(plan_speed=10.0).confidence == 1.0  # unknown -> no scale


def test_tightest_cap_wins() -> None:
    t = LongitudinalPlanner().compose(
        plan_speed=30.0, radius_m=100.0, gap_m=12.0, ttc_s=6.0,
        road_conf=0.5, line_conf=0.5)
    assert t.target < min(t.curvature, t.obstacle)
    assert t.target == pytest.approx(
        min(t.curvature, t.obstacle) * t.confidence, rel=1e-6)


# ---------------------------------------------------------------------------
# shaping
# ---------------------------------------------------------------------------

def _ramp(p: LongitudinalPlanner, target_plan: float, steps: int = 60,
          v0: float = 0.0, dt: float = 0.05):
    v = v0
    out = []
    for _ in range(steps):
        t = p.update(speed_mps=v, dt=dt, plan_speed=target_plan)
        out.append(t)
        v = t.reference
    return out


def test_reference_respects_the_acceleration_and_jerk_bounds() -> None:
    p = LongitudinalPlanner()
    terms = _ramp(p, 12.0)
    accels = [t.accel for t in terms]
    jerks = [abs(t.jerk) for t in terms]
    assert max(accels) <= LONG_MAX_ACCEL_MPS2 + 1e-9
    assert max(jerks) <= LONG_MAX_JERK_MPS3 + 1e-9
    # the ramp is visible: it does not jump to full accel in one step
    assert accels[0] < LONG_MAX_ACCEL_MPS2
    assert terms[-1].reference > terms[0].reference


def test_braking_is_jerk_limited_too() -> None:
    p = LongitudinalPlanner()
    _ramp(p, 12.0, steps=80)
    v = 12.0
    decels = []
    # 3 m/s^2 with a 2.5 m/s^3 jerk ramp needs ~1.5 s just to reach full
    # braking, so stopping from 12 m/s takes ~6 s - that IS the comfort
    # bound; the emergency paths bypass this module entirely.
    for _ in range(200):
        t = p.update(speed_mps=v, dt=0.05, plan_speed=0.0)
        decels.append(t.accel)
        v = t.reference
    assert min(decels) >= -LONG_MAX_DECEL_MPS2 - 1e-9
    jerks = np.abs(np.diff(np.asarray(decels, dtype=float))) / 0.05
    assert float(jerks.max()) <= LONG_MAX_JERK_MPS3 + 1e-6
    assert v == pytest.approx(0.0, abs=0.05)          # it does stop


def test_no_overshoot_toward_the_target() -> None:
    p = LongitudinalPlanner()
    v = 0.0
    for _ in range(120):
        t = p.update(speed_mps=v, dt=0.05, plan_speed=5.0)
        assert t.reference <= 5.0 + 1e-9
        v = t.reference
    assert v == pytest.approx(5.0, abs=0.05)


def test_stop_is_not_overshot_from_above() -> None:
    p = LongitudinalPlanner()
    v = 8.0
    for _ in range(120):
        t = p.update(speed_mps=v, dt=0.05, plan_speed=0.0)
        assert t.reference >= -1e-9
        v = t.reference
    assert v == pytest.approx(0.0, abs=0.05)


def test_degenerate_dt_is_safe() -> None:
    p = LongitudinalPlanner()
    for dt in (0.0, -1.0, float("nan"), 99.0):
        t = p.update(speed_mps=3.0, dt=dt, plan_speed=6.0)
        assert np.isfinite(t.reference)
        assert np.isfinite(t.accel) and np.isfinite(t.jerk)


def test_reset_clears_the_accel_state() -> None:
    p = LongitudinalPlanner()
    _ramp(p, 10.0, steps=20)
    p.reset()
    assert p.accel == 0.0 and p.started is False
    t = p.update(speed_mps=0.0, dt=0.05, plan_speed=10.0)
    assert t.jerk <= LONG_MAX_JERK_MPS3 + 1e-9


def test_digest_is_json_safe_with_infinities() -> None:
    t = LongitudinalPlanner().compose(plan_speed=7.0)
    text = json.dumps(t.digest())
    assert "Infinity" not in text and "NaN" not in text
    assert t.digest()["curve"] is None


# ---------------------------------------------------------------------------
# _path_radius_m (fsd_drive helper feeding the curvature cap)
# ---------------------------------------------------------------------------

def test_path_radius_none_for_straight_and_short_paths() -> None:
    from beamng_autopilot.fsd_drive import _path_radius_m
    assert _path_radius_m(None, (0.0, 0.0, 0.0), 0.0) is None
    straight = np.column_stack([np.linspace(0.0, 30.0, 31), np.zeros(31)])
    assert _path_radius_m(straight, (0.0, 0.0, 0.0), 0.0) is None
    assert _path_radius_m(straight[:2], (0.0, 0.0, 0.0), 0.0) is None


def test_path_radius_matches_a_known_arc() -> None:
    """A 20 m-radius arc must measure as ~20 m (step-independent)."""
    from beamng_autopilot.fsd_drive import _path_radius_m
    r = 20.0
    ang = np.linspace(0.0, math.radians(60.0), 40)
    arc = np.column_stack([r * np.sin(ang), r * (1.0 - np.cos(ang))])
    got = _path_radius_m(arc, (0.0, 0.0, 0.0), 0.0)
    assert got is not None
    assert got == pytest.approx(r, rel=0.05), got


# ---------------------------------------------------------------------------
# lateral-error speed cap (stage 33)
# ---------------------------------------------------------------------------
#
# docs/T16_STAGE33_AUDIT_STEP1_20261201.md §2.4: the four measured lateral
# jumps and the speed each was carrying.  r3 had the steepest per-tick
# lateral rate of the four and did NOT depart, so the predictor is the
# error the car must absorb at the speed it carries - not the rate alone.

_MEASURED = [
    # run, |ref_lat| after the jump, rate, speed, must the cap engage?
    ("r1 i=15", 1.408, -2.05, 6.02, True),
    ("r2 i=12", 1.013, -1.69, 5.67, True),
    ("r2 i=13", 2.111, -2.34, 6.54, True),
    ("r3 i=8", 0.808, 2.53, 2.44, True),
]


def test_lateral_cap_engages_on_every_measured_departure_pair() -> None:
    from beamng_autopilot.planning.longitudinal import (
        lateral_error_speed_cap)
    for name, err, rate, speed, _ in _MEASURED:
        cap = lateral_error_speed_cap(err, lat_rate_mps=rate,
                                      speed_mps=speed)
        assert cap is not None, f"{name}: no cap on a real departure"
        assert cap < speed, f"{name}: cap {cap} did not reduce {speed}"


def test_lateral_cap_brings_the_three_departures_below_the_executable_speed() -> None:
    """v^2/COMFORT_LAT > ~8.8 m is where the steering can no longer hold.

    The three departures all needed 16-21 m of radius at the speed they were
    carrying; the cap must bring them under the speed whose required radius
    the documented 0.55 authority can still deliver.
    """
    from beamng_autopilot.planning.longitudinal import (
        COMFORT_LAT, lateral_error_speed_cap)
    executable_r = 8.8
    v_ok = math.sqrt(executable_r * COMFORT_LAT)
    assert 4.0 < v_ok < 4.4
    for name in ("r1 i=15", "r2 i=12", "r2 i=13"):
        err, rate, speed = next((e, r, s) for n, e, r, s, _ in _MEASURED
                                if n == name)
        assert speed > v_ok, f"{name}: {speed} was already under {v_ok}"
        cap = lateral_error_speed_cap(err, lat_rate_mps=rate,
                                      speed_mps=speed)
        assert cap <= v_ok, (
            f"{name}: cap {cap:.2f} still above the executable {v_ok:.2f}")


def test_lateral_cap_is_gentle_when_the_car_is_already_slow() -> None:
    """r3 carried the highest lateral rate and did not depart: stay gentle."""
    from beamng_autopilot.planning.longitudinal import (
        lateral_error_speed_cap)
    err, rate, speed = 0.808, 2.53, 2.44
    cap = lateral_error_speed_cap(err, lat_rate_mps=rate, speed_mps=speed)
    assert cap is not None
    assert cap > 2.0, f"r3 was slowed to {cap}: it did not depart"


def test_lateral_cap_ignores_a_healthy_lateral_error() -> None:
    from beamng_autopilot.planning.longitudinal import (
        LAT_ERR_DEADBAND_M, lateral_error_speed_cap)
    for err in (0.0, 0.10, 0.25, LAT_ERR_DEADBAND_M):
        assert lateral_error_speed_cap(
            err, lat_rate_mps=0.1, speed_mps=7.0) is None


def test_unknown_lateral_error_never_caps() -> None:
    """Absent evidence must not slow the car (same contract as radius/gap)."""
    from beamng_autopilot.planning.longitudinal import (
        lateral_error_speed_cap)
    assert lateral_error_speed_cap(None) is None
    assert lateral_error_speed_cap(None, lat_rate_mps=3.0) is None
    assert lateral_error_speed_cap(float("nan")) is None


def test_lateral_cap_is_a_ceiling_not_a_restatement_of_the_current_speed():
    """The cap is the speed the geometry allows, not "the speed you have".

    It used to be clamped to ``speed_mps``, which for any ``speed_mps <=
    min_cap_mps`` pinned it to exactly that value (``min(cap, v)`` then
    ``max(..., min(floor, v)) == v``).  A stopped car therefore published
    a cap equal to its crawl speed and the drive loop's ``min()`` read it
    as "may not accelerate" - measured on s35: 36/37/45 capped frames had
    ``cap == speed``.  The "never speed up" duty belongs to ``compose``
    (which takes ``plan_speed``) and to the drive loop's final ``min()``.

    ``1.2 m`` of error at a 2.0 m/s rate needs 3.0 m/s; the car doing 1.0
    must therefore see 3.0, and the composed target must still respect
    the plan it was given.
    """
    from beamng_autopilot.planning.longitudinal import (
        LatErr, LongitudinalPlanner, lateral_error_speed_cap)
    cap = lateral_error_speed_cap(1.2, lat_rate_mps=-2.0, speed_mps=1.0)
    assert cap == pytest.approx(3.0, abs=1e-9), (
        f"the ceiling was re-clamped to the current speed: {cap}")
    # ...but the COMPOSED target still takes the plan term, so a plan of
    # 2.0 m/s is what the car gets: the ceiling never authorises speeding.
    terms = LongitudinalPlanner().compose(
        plan_speed=2.0, lat=LatErr(err_m=1.2, rate_mps=-2.0, speed_mps=1.0))
    assert terms.lateral == pytest.approx(3.0, abs=1e-9)
    assert terms.target == pytest.approx(2.0, abs=1e-9)


def test_lateral_cap_never_removes_more_than_the_removal_bound() -> None:
    """One bad lateral sample must not command a full brake."""
    from beamng_autopilot.planning.longitudinal import (
        LAT_ERR_MAX_REMOVAL_MPS, lateral_error_speed_cap)
    cap = lateral_error_speed_cap(6.0, lat_rate_mps=-9.0, speed_mps=8.0)
    assert cap is not None
    assert cap >= 8.0 - LAT_ERR_MAX_REMOVAL_MPS - 1e-9


def test_lateral_cap_respects_its_floor() -> None:
    from beamng_autopilot.planning.longitudinal import (
        LAT_ERR_MIN_CAP_MPS, lateral_error_speed_cap)
    from beamng_autopilot.planning.longitudinal import LatErrTuning
    cap = lateral_error_speed_cap(
        9.0, lat_rate_mps=-9.0, speed_mps=8.0,
        tuning=LatErrTuning(max_removal_mps=100.0))
    assert cap is not None
    assert cap >= LAT_ERR_MIN_CAP_MPS - 1e-9


def test_compose_takes_the_lateral_term_into_the_target() -> None:
    """The new term must actually lower the composed target."""
    from beamng_autopilot.planning.longitudinal import (
        LongitudinalPlanner)
    p = LongitudinalPlanner()
    loose = p.compose(plan_speed=7.0, radius_m=30.0)
    from beamng_autopilot.planning.longitudinal import LatErr
    tight = p.compose(plan_speed=7.0, radius_m=30.0,
                      lat=LatErr(err_m=1.408, rate_mps=-2.05,
                                 speed_mps=6.02))
    assert loose.lateral == float("inf")
    assert tight.lateral < float("inf")
    assert tight.target < loose.target
    assert tight.digest()["lat"] == round(tight.lateral, 3)


def test_compose_leaves_the_lateral_term_infinite_when_unmeasured() -> None:
    from beamng_autopilot.planning.longitudinal import (
        LongitudinalPlanner)
    p = LongitudinalPlanner()
    terms = p.compose(plan_speed=7.0, radius_m=30.0)
    assert terms.lateral == float("inf")
    assert terms.digest()["lat"] is None


def test_lateral_cap_fires_on_rate_alone_inside_the_deadband() -> None:
    """A small but fast-moving error must still cap.

    Isolation test for the rate term: ``err=0.20`` is well inside the
    0.45 m deadband, so the MAGNITUDE term contributes nothing.  Only the
    reference sliding at 3 m/s does.  Without this case a mutation that
    dropped the rate term survived every other test, because those all had
    a magnitude large enough to trigger on its own.
    """
    from beamng_autopilot.planning.longitudinal import (
        LAT_ERR_DEADBAND_M, lateral_error_speed_cap)
    assert 0.20 < LAT_ERR_DEADBAND_M
    assert lateral_error_speed_cap(
        0.20, lat_rate_mps=0.0, speed_mps=6.0) is None
    cap = lateral_error_speed_cap(0.20, lat_rate_mps=3.0, speed_mps=6.0)
    assert cap is not None
    assert cap < 6.0
