"""Bounded PATH_HOLD + current/planned crossing split (plan phases B/C1).

Offline regression for the safety-monitor degradation ladder: a tick that
loses the planner path may re-serve the last VERIFIED trajectory inside a
bounded window (re-checked against the current scene), and a planned body
crossing far ahead degrades instead of stopping the car dead.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from beamng_autopilot import config
from beamng_autopilot.config import (
    FSD_PATH_HOLD_GRACE_S,
    FSD_PATH_HOLD_MAX_S,
    FSD_PLANNED_CROSS_HARD_M,
)
from beamng_autopilot.occupancy import OccupancyGrid
from beamng_autopilot.planning import Scene
from beamng_autopilot.safety_monitor import PathHold, SafetyMonitor

_T0 = 1000.0   # explicit test clock (evaluate now_s / offer now_s)


def _scene(strict: bool = True, left=None, right=None,
           pos=(0.0, 0.0), heading: float = 0.0, pavement=True) -> Scene:
    grid = OccupancyGrid(60, 60, 0.5)
    if pavement:
        grid.observed[:] = 1
        grid.drivable[:] = 1
    grid.origin = (0.0, 0.0)
    grid.heading = 0.0
    xs = np.linspace(0, 30, 31)
    route = np.column_stack([xs, np.zeros_like(xs)])
    return Scene(pos=np.asarray(pos, dtype=float), heading=heading,
                 grid=grid, route=route,
                 lane_ref=None if strict else route,
                 lane_left=left, lane_right=right,
                 strict_perception=strict)


def _straight(y: float = 0.0):
    return np.column_stack([np.linspace(0, 15, 20), np.full(20, y)])


# ---------------------------------------------------------------------------
# PathHold pure logic
# ---------------------------------------------------------------------------

def test_path_hold_rejects_unusable_offers() -> None:
    hold = PathHold()
    assert hold.offer(None, 0.0, 5.0, now_s=_T0) is False
    assert hold.offer(np.array([[0.0, 0.0], [np.nan, 1.0]]),
                      0.0, 5.0, now_s=_T0) is False
    # too short to steer with
    assert hold.offer(np.array([[0.0, 0.0], [1.0, 0.0]]),
                      0.0, 5.0, now_s=_T0) is False
    assert hold.active is False


def test_path_hold_phase_ladder() -> None:
    hold = PathHold()
    hold.offer(_straight(), 0.0, 5.0, now_s=_T0)
    served = hold.request((0.0, 0.0), _T0 + 0.1)
    assert served is not None
    held, age, phase = served
    assert phase == "grace"
    assert age == pytest.approx(0.1)
    assert np.allclose(held.path, _straight())
    served = hold.request((0.0, 0.0),
                          _T0 + FSD_PATH_HOLD_GRACE_S + 0.1)
    assert served is not None
    assert served[2] == "creep"
    # past the horizon the hold is cleared and cannot be revived
    assert hold.request((0.0, 0.0),
                        _T0 + FSD_PATH_HOLD_MAX_S + 0.1) is None
    assert hold.active is False


def test_path_hold_refuses_ego_drift_and_spent_path() -> None:
    hold = PathHold()
    hold.offer(_straight(), 0.0, 5.0, now_s=_T0)
    # ego drifted 3 m off the held path
    assert hold.request((0.0, 3.0), _T0 + 0.1) is None
    # ego near the path END: almost nothing ahead to steer with
    hold2 = PathHold()
    hold2.offer(np.column_stack([np.linspace(0, 10, 21), np.zeros(21)]),
                0.0, 5.0, now_s=_T0)
    assert hold2.request((9.5, 0.0), _T0 + 0.1) is None
    assert hold2.request((0.0, 0.0), _T0 + 0.1) is not None


# ---------------------------------------------------------------------------
# SafetyMonitor integration
# ---------------------------------------------------------------------------

def test_hold_serves_grace_phase_at_the_offered_target() -> None:
    mon = SafetyMonitor(max_speed=6.0)
    scene = _scene()
    assert mon.offer_verified_path(_straight(), 0.0, 5.0,
                                   now_s=_T0, strict=True)
    v = mon.evaluate(scene, None, now_s=_T0 + 0.1)
    assert v.level == "degraded"
    assert v.drivable
    assert v.path_hold_active is True
    assert v.path_hold_phase == "grace"
    assert v.reason == "path hold (grace)"
    assert v.target_speed == pytest.approx(5.0)
    assert np.allclose(np.asarray(v.held_path), _straight())


def test_hold_creeps_after_the_grace_window() -> None:
    mon = SafetyMonitor(max_speed=6.0)
    mon.offer_verified_path(_straight(), 0.0, 5.0, now_s=_T0, strict=True)
    v = mon.evaluate(_scene(), None,
                     now_s=_T0 + FSD_PATH_HOLD_GRACE_S + 0.1)
    assert v.level == "degraded"
    assert v.path_hold_phase == "creep"
    # the creep cap is the monitor's minimal-risk speed
    assert v.target_speed == pytest.approx(mon.min_risk_speed)


def test_hold_expires_into_a_minimal_risk_stop() -> None:
    mon = SafetyMonitor(max_speed=6.0)
    mon.offer_verified_path(_straight(), 0.0, 5.0, now_s=_T0, strict=True)
    v = mon.evaluate(_scene(), None,
                     now_s=_T0 + FSD_PATH_HOLD_MAX_S + 0.1)
    assert v.level == "minimal_risk"
    assert v.reason == "no drivable path"
    assert v.target_speed == 0.0
    assert v.path_hold_active is False
    assert mon.path_hold.active is False


def test_hold_refuses_when_the_current_body_crosses() -> None:
    left = np.array([[0.0, 0.5], [30.0, 0.5]])
    mon = SafetyMonitor(max_speed=6.0)
    mon.offer_verified_path(_straight(), 0.0, 5.0, now_s=_T0, strict=True)
    # the ego itself sits across the boundary - no replay may drive it
    scene = _scene(left=left, pos=(5.0, 0.4))
    v = mon.evaluate(scene, None, now_s=_T0 + 0.1)
    assert v.level == "minimal_risk"
    assert v.path_hold_active is False


def test_hold_refuses_when_the_held_path_now_crosses() -> None:
    # boundary at 1.5 m keeps the EGO's inflated body (1.15 m) clean, so
    # only the held path's own crossing can refuse the replay
    left = np.array([[0.0, 1.5], [30.0, 1.5]])
    mon = SafetyMonitor(max_speed=6.0)
    # offered path drifts toward the boundary and its body would cross it
    drifting = np.column_stack([np.linspace(0, 15, 20),
                                np.linspace(0.0, 0.9, 20)])
    mon.offer_verified_path(drifting, 0.0, 5.0, now_s=_T0, strict=True)
    scene = _scene(left=left)
    v = mon.evaluate(scene, None, now_s=_T0 + 0.1)
    assert v.level == "minimal_risk"
    assert v.path_hold_active is False


def test_hold_refuses_when_the_held_path_is_blocked() -> None:
    mon = SafetyMonitor(max_speed=6.0)
    mon.offer_verified_path(_straight(), 0.0, 5.0, now_s=_T0, strict=True)
    scene = _scene()
    scene.grid.mark_obstacle_region(6.0, 0.0, 6.0, 0.5)
    v = mon.evaluate(scene, None, now_s=_T0 + 0.1)
    assert v.level == "minimal_risk"
    assert v.path_hold_active is False


def test_hold_refuses_when_the_ego_left_the_held_path() -> None:
    mon = SafetyMonitor(max_speed=6.0)
    mon.offer_verified_path(_straight(), 0.0, 5.0, now_s=_T0, strict=True)
    v = mon.evaluate(_scene(pos=(0.0, 3.0)), None, now_s=_T0 + 0.1)
    assert v.level == "minimal_risk"
    assert v.path_hold_active is False


def test_no_offer_keeps_the_single_frame_stop() -> None:
    mon = SafetyMonitor(max_speed=6.0)
    v = mon.evaluate(_scene(), None, now_s=_T0)
    assert v.level == "minimal_risk"
    assert v.reason == "no drivable path"
    assert v.path_hold_active is False


@pytest.mark.parametrize("stale", ["sensor", "planner"])
def test_hold_cannot_reuse_stale_evidence(stale):
    mon = SafetyMonitor(max_speed=6.)
    mon.offer_verified_path(_straight(), 0., 5., now_s=_T0, strict=True)
    v = mon.evaluate(_scene(), None, now_s=_T0 + 0.1,
                     snapshot_age_s=2. if stale == "sensor" else 0.,
                     planner_age_s=2. if stale == "planner" else 0.)
    assert v.level == "minimal_risk"
    assert v.target_speed == 0.
    assert not v.path_hold_active


def test_a_held_path_is_not_proof_of_current_pavement():
    mon = SafetyMonitor(max_speed=6., road_surface_gate=False)
    mon.offer_verified_path(_straight(), 0., 5., now_s=_T0, strict=True)
    v = mon.evaluate(_scene(pavement=False), None, now_s=_T0 + .1)
    assert v.path_hold_active and v.effective_rule == "road_surface"
    assert v.reason == "path surface unknown"
    assert v.level == "minimal_risk" and v.target_speed == 0.


def test_held_path_does_not_bypass_a_sustained_road_loss():
    mon = SafetyMonitor(max_speed=6., road_surface_gate=True)
    scene = _scene(strict=False, pavement=False)
    mon.evaluate(scene, _straight(), now_s=_T0)
    mon.offer_verified_path(_straight(), 0., 5., now_s=_T0 + 9., strict=True)
    scene.lane_ref = None
    scene.strict_perception = True
    v = mon.evaluate(scene, None, now_s=_T0 + 9.1)
    assert v.path_hold_active
    assert v.road_checked
    assert v.level == "minimal_risk"
    assert v.reason == "perceived road surface lost"
    assert v.target_speed == 0.
    assert v.effective_rule == "road_surface"


def test_hold_trace_keeps_hard_checks_after_its_soft_winner():
    mon = SafetyMonitor(max_speed=6.)
    mon.offer_verified_path(_straight(), 0., 5., now_s=_T0, strict=True)
    v = mon.evaluate(_scene(), None, now_s=_T0 + 0.1)
    assert v.effective_rule == "path_hold"
    assert {"road_surface", "path_blocked", "body_crosses_boundary",
            "path_off_lane", "obstacle_risk"} <= set(v.rules_evaluated)
    assert v.masked_hard_rules == []


# ---------------------------------------------------------------------------
# current/planned crossing split
# ---------------------------------------------------------------------------

def test_far_planned_crossing_degrades_instead_of_stopping() -> None:
    """A planned sweep crossing beyond the near/far bound caps the speed
    and lets the next tick re-plan; it must not stand the car dead.

    The cap is ``min(min_risk_speed * 2, ego_speed)`` - U-31-4b.  The flat
    double floor sat ABOVE the speed the car was already doing, so the
    "warning" authorised acceleration.  Evaluating with no speed passed is
    the most conservative case (no evidence how fast the car is going ->
    cap 0.0); at 3 m/s the cap must hold 3 m/s rather than lift it to the
    flat 4.0.
    """
    # boundary starts 10 m ahead; the ego's INFLATED body (half width
    # 0.9 + monitor margin 0.25 = 1.15) stays inside the 1.5 m boundary
    left = np.array([[10.0, 1.5], [30.0, 1.5]])
    scene = _scene(strict=False, left=left)
    path = _straight(y=0.55)   # body (half width 0.9) clips it out ahead
    mon = SafetyMonitor(max_speed=6.0)
    v = mon.evaluate(scene, path)
    assert v.body_cross_current is False
    assert v.body_cross_planned is True
    assert v.first_crossing_distance_m is not None
    assert v.first_crossing_distance_m >= FSD_PLANNED_CROSS_HARD_M
    assert v.crossing_boundary_side == "left"
    assert v.crossing_path_index is not None and v.crossing_path_index >= 0
    assert v.level == "degraded"
    assert v.reason == "planned boundary crossing ahead"
    # No speed passed: an unknown ego speed is never a licence to move.
    assert v.target_speed == 0.0
    # Doing 3 m/s: hold it there, never lift it toward the flat 4.0.
    v3 = mon.evaluate(scene, path, ego_speed_mps=3.0)
    assert v3.reason == "planned boundary crossing ahead"
    assert v3.target_speed <= 3.0 + 1e-9


def test_near_planned_crossing_still_stops() -> None:
    left = np.array([[0.0, 1.5], [30.0, 1.5]])
    scene = _scene(strict=False, left=left)
    path = _straight(y=0.55)
    v = SafetyMonitor(max_speed=6.0).evaluate(scene, path)
    assert v.body_cross_current is False
    assert v.body_cross_planned is True
    assert v.first_crossing_distance_m < FSD_PLANNED_CROSS_HARD_M
    assert v.level == "minimal_risk"
    assert v.reason == "planned vehicle body crosses lane boundary"
    assert v.target_speed == 0.0


def test_current_cross_sets_structured_fields() -> None:
    """A current body crossing reports itself as the CURRENT event."""
    left = np.array([[0.0, 4.0], [20.0, 4.0]])
    right = np.array([[0.0, -4.0], [20.0, -4.0]])
    scene = Scene(pos=np.array([10.0, 3.0]), heading=math.radians(18.0),
                  grid=OccupancyGrid(60, 60, 0.5),
                  route=np.array([[0.0, 0.0], [20.0, 0.0]]),
                  lane_ref=np.array([[0.0, 0.0], [20.0, 0.0]]),
                  lane_left=left, lane_right=right, lane_width=8.0)
    scene.lane_ref_src = "sensor"
    verdict = SafetyMonitor(max_speed=6.0).evaluate(
        scene, np.array([[10.0, 3.0], [16.0, 4.5]]))
    assert verdict.body_cross_current is True
    assert verdict.level == "minimal_risk"
    assert "vehicle body" in verdict.reason


# --------------------------------------------------------------------------
# T09: the joint conditions the plan asks for (contraction only)
# --------------------------------------------------------------------------
class TestJointConditionsStayOutOfTheWindow:
    """This round does not approve extending the hold window."""

    def test_the_window_numbers_are_untouched(self):
        assert config.FSD_PATH_HOLD_GRACE_S == pytest.approx(0.30)
        assert config.FSD_PATH_HOLD_MAX_S == pytest.approx(0.80)

    def test_the_joint_gate_is_off_by_default(self):
        from beamng_autopilot.planning import hold_audit
        assert hold_audit.HOLD_JOINT_GATE is False

    def test_an_expired_hold_stays_expired_when_asked_again(self):
        """The plan's 反例: expired 后重复请求."""
        ph = PathHold(grace_s=0.30, max_s=0.80)
        path = np.column_stack([np.linspace(2.0, 14.0, 13), np.zeros(13)])
        assert ph.offer(path, 0.0, 4.0, now_s=0.0)
        assert ph.request(np.zeros(3), 0.5) is not None
        assert ph.request(np.zeros(3), 1.5) is None       # expired
        # asking again must NOT revive it, even at the same age
        assert ph.request(np.zeros(3), 1.5) is None
        assert ph.active is False
        # and the joint audit reports the reason when asked about it
        from beamng_autopilot.planning.hold_audit import audit_hold
        a = audit_hold(path=path, pos=np.zeros(3), observation_age_s=1.6,
                       travelled_since_obs_m=0.0, sigma_lat_m=0.1,
                       sigma_theta_rad=0.01, speed_mps=1.0, latency_s=0.35,
                       a_min_mps2=2.5)
        assert a.satisfied is False
        assert any("observation_age" in f for f in a.failed)

    def test_a_hold_inside_the_window_can_still_be_audited_clean(self):
        from beamng_autopilot.planning.hold_audit import audit_hold
        path = np.column_stack([np.linspace(2.0, 20.0, 19), np.zeros(19)])
        a = audit_hold(path=path, pos=np.zeros(3), observation_age_s=0.2,
                       travelled_since_obs_m=2.0, sigma_lat_m=0.15,
                       sigma_theta_rad=0.02, speed_mps=3.0, latency_s=0.35,
                       a_min_mps2=2.5)
        assert a.satisfied is True


# ---------------------------------------------------------------------------
# Hold-refusal diagnostics (2026-10-06): "offered N times, reused M" needs
# an attributable reason, not a guess.
# ---------------------------------------------------------------------------

def test_request_reports_why_it_refused() -> None:
    hold = PathHold()
    why: list = []
    # nothing offered at all
    assert hold.request((0.0, 0.0), _T0, refuse_out=why) is None
    assert why and "no hold offered" in why[-1]
    hold.offer(_straight(), 0.0, 5.0, now_s=_T0)
    # expired past the horizon
    why.clear()
    assert hold.request((0.0, 0.0), _T0 + FSD_PATH_HOLD_MAX_S + 0.1,
                        refuse_out=why) is None
    assert "expired" in why[-1]
    # ego drifted off the held path
    hold.offer(_straight(), 0.0, 5.0, now_s=_T0)
    why.clear()
    assert hold.request((0.0, 3.0), _T0 + 0.1, refuse_out=why) is None
    assert "drifted" in why[-1]
    # spent path (ego near its end)
    hold2 = PathHold()
    hold2.offer(np.column_stack([np.linspace(0, 10, 21), np.zeros(21)]),
                0.0, 5.0, now_s=_T0)
    why.clear()
    assert hold2.request((9.5, 0.0), _T0 + 0.1, refuse_out=why) is None
    assert "ahead" in why[-1]


def test_serve_hold_records_the_scene_recheck_that_refused() -> None:
    """A served hold is re-checked on the current scene; the refusal reason
    must reach the verdict so the drive can record it (2026-10-06: 481
    no-path frames had path_hold_active=0 and nothing said why)."""
    from beamng_autopilot.safety_monitor import SafetyMonitor
    mon = SafetyMonitor(max_speed=6.0)
    mon.offer_verified_path(_straight(), 0.0, 5.0, now_s=_T0, strict=True)
    # current body across the boundary -> refuse, with a reason
    left = np.array([[0.0, 0.5], [30.0, 0.5]])
    v = mon.evaluate(_scene(left=left, pos=(5.0, 0.4)), None, now_s=_T0 + 0.1)
    assert v.level == "minimal_risk"
    assert v.path_hold_active is False
    assert v.hold_refuse_reason, "拒绝必须带原因"
    assert "body" in v.hold_refuse_reason
    # a served hold carries no refusal reason
    v2 = mon.evaluate(_scene(), None, now_s=_T0 + 0.1)
    assert v2.path_hold_active is True
    assert v2.hold_refuse_reason == ""


# ---------------------------------------------------------------------------
# Hold window bounded by the T09 observation contract (BEAMNG_HOLD_OBS_WINDOW)
#
# Measured 2026-10-06: the offer-age window (0.80 s) expired long before the
# next drivable planner tick, so ~75% of the no-path frames had no hold to
# serve at all (docs/T16_DRIVING_ROOTCAUSE_PREREG_20261006.md §6).  With the
# switch ON the hold is served past its offer age while the observation is
# fresh and the car has not driven far since it -- and it may only CREEP.
# ---------------------------------------------------------------------------

def _obs_window(monkeypatch, on: bool = True):
    from beamng_autopilot import safety_monitor as sm
    monkeypatch.setattr(sm, "HOLD_OBS_WINDOW", bool(on))


def test_obs_window_serves_an_old_hold_as_creep(monkeypatch) -> None:
    from beamng_autopilot.safety_monitor import SafetyMonitor
    _obs_window(monkeypatch, True)
    mon = SafetyMonitor(max_speed=6.0)
    mon.offer_verified_path(_straight(), 0.0, 5.0, now_s=_T0, strict=True)
    # offer is 2 s old (way past FSD_PATH_HOLD_MAX_S) but perception is fresh
    # and the car has barely moved since the observation
    v = mon.evaluate(_scene(), None, now_s=_T0 + 2.0,
                     observation_age_s=0.3, travelled_since_obs_m=1.0)
    assert v.path_hold_active is True
    assert v.path_hold_phase == "creep", "过期 offer 只能蠕行，不得回到 grace"
    assert v.level == "degraded" and v.drivable
    assert v.target_speed == pytest.approx(mon.min_risk_speed)


def test_obs_window_refuses_when_the_observation_is_stale(monkeypatch) -> None:
    from beamng_autopilot.safety_monitor import SafetyMonitor
    _obs_window(monkeypatch, True)
    mon = SafetyMonitor(max_speed=6.0)
    mon.offer_verified_path(_straight(), 0.0, 5.0, now_s=_T0, strict=True)
    v = mon.evaluate(_scene(), None, now_s=_T0 + 2.0,
                     observation_age_s=1.5, travelled_since_obs_m=1.0)
    assert v.level == "minimal_risk" and v.target_speed == 0.0
    assert v.path_hold_active is False
    assert "observation" in v.hold_refuse_reason


def test_obs_window_refuses_when_the_car_drove_too_far(monkeypatch) -> None:
    from beamng_autopilot.safety_monitor import SafetyMonitor
    _obs_window(monkeypatch, True)
    mon = SafetyMonitor(max_speed=6.0)
    mon.offer_verified_path(_straight(), 0.0, 5.0, now_s=_T0, strict=True)
    v = mon.evaluate(_scene(), None, now_s=_T0 + 2.0,
                     observation_age_s=0.3, travelled_since_obs_m=15.0)
    assert v.level == "minimal_risk"
    assert v.path_hold_active is False
    assert "travelled" in v.hold_refuse_reason


def test_obs_window_never_invents_a_missing_measurement(monkeypatch) -> None:
    """没有观测年龄/行驶量就不放行（UNKNOWN 不是"没问题"）。"""
    from beamng_autopilot.safety_monitor import SafetyMonitor
    _obs_window(monkeypatch, True)
    mon = SafetyMonitor(max_speed=6.0)
    mon.offer_verified_path(_straight(), 0.0, 5.0, now_s=_T0, strict=True)
    v = mon.evaluate(_scene(), None, now_s=_T0 + 2.0)
    assert v.level == "minimal_risk" and v.path_hold_active is False
    assert "unknown" in v.hold_refuse_reason


def test_obs_window_off_keeps_the_offer_age_bound(monkeypatch) -> None:
    """默认关：过期就是过期，即使观测新鲜也不行（这是 A/B 的对照臂）。"""
    from beamng_autopilot.safety_monitor import SafetyMonitor
    _obs_window(monkeypatch, False)
    mon = SafetyMonitor(max_speed=6.0)
    mon.offer_verified_path(_straight(), 0.0, 5.0, now_s=_T0, strict=True)
    v = mon.evaluate(_scene(), None, now_s=_T0 + 2.0,
                     observation_age_s=0.3, travelled_since_obs_m=1.0)
    assert v.level == "minimal_risk" and v.path_hold_active is False
    assert "expired" in v.hold_refuse_reason


def test_obs_window_still_refuses_a_blocked_held_path(monkeypatch) -> None:
    """观测窗口不能绕过场景复检：held path 现在被占住照样拒绝。"""
    from beamng_autopilot.safety_monitor import SafetyMonitor
    _obs_window(monkeypatch, True)
    mon = SafetyMonitor(max_speed=6.0)
    mon.offer_verified_path(_straight(), 0.0, 5.0, now_s=_T0, strict=True)
    scene = _scene()
    scene.grid.mark_obstacle_region(6.0, 0.0, 6.0, 0.5)
    v = mon.evaluate(scene, None, now_s=_T0 + 2.0,
                     observation_age_s=0.3, travelled_since_obs_m=1.0)
    assert v.level == "minimal_risk" and v.path_hold_active is False
    assert "blocked" in v.hold_refuse_reason
