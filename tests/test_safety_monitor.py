"""Offline tests for the FSD-style safety monitor."""

from __future__ import annotations

import math
import numpy as np
import pytest

from beamng_autopilot.occupancy import OccupancyGrid
from beamng_autopilot.planning import Scene
from beamng_autopilot.obstacle_risk import (
    RISK_BRAKING, RISK_HARD_COLLISION)
from beamng_autopilot.safety_monitor import SafetyMonitor


def _scene(obs_at=None, n=60, obs_half=1.0):
    grid = OccupancyGrid(n, n, 0.5)
    grid.origin = (0.0, 0.0)
    grid.heading = 0.0
    if obs_at is not None:
        x, y = obs_at
        grid.mark_obstacle_region(x, y, obs_half, obs_half)
    xs = np.linspace(0, 30, 31)
    route = np.column_stack([xs, np.zeros_like(xs)])
    return Scene(pos=np.array([0.0, 0.0]), heading=0.0, grid=grid,
                 route=route, lane_ref=route)


def _straight():
    return np.column_stack([np.linspace(0, 15, 20), np.zeros(20)])


def test_safe_open_road() -> None:
    mon = SafetyMonitor(max_speed=12.0)
    v = mon.evaluate(_scene(), _straight())
    assert v.safe
    assert v.target_speed == pytest.approx(12.0)


def test_minimal_risk_when_blocked() -> None:
    mon = SafetyMonitor()
    # a wall spanning the whole forward corridor locks every path
    scene = _scene(obs_at=(4.0, 0.0), obs_half=50.0)
    v = mon.evaluate(scene, _straight())
    assert v.level == "minimal_risk"
    assert v.target_speed == 0.0
    assert "blocked" in v.reason


def test_scattered_cluster_degrades_not_stops() -> None:
    """A cluster of roadside poles leaves the corridor open: the monitor
    must degrade (slow, find another path) instead of a full stop."""
    mon = SafetyMonitor(occ_fraction_degrade=0.05,
                        occ_fraction_stop=0.5)
    scene = _scene()
    for y in (-4.0, -2.0, 2.0, 4.0):
        scene.grid.mark_obstacle_region(6.0, y, 0.4, 0.4)
    v = mon.evaluate(scene, _straight())
    assert v.level != "minimal_risk"


def test_degraded_when_obstacle_grazed() -> None:
    mon = SafetyMonitor(occ_fraction_degrade=0.02,
                        occ_fraction_stop=0.4)
    scene = _scene(obs_at=(6.0, 0.0))
    path = np.column_stack([np.linspace(0, 15, 30),
                            np.zeros(30)])
    v = mon.evaluate(scene, path)
    # straight path runs through the box -> a high occupied fraction
    assert v.level in ("minimal_risk", "degraded")


def test_rotated_roadside_wall_does_not_false_graze_open_path() -> None:
    """A thin diagonal roadside wall must not become an AABB block."""
    grid = OccupancyGrid(60, 60, 0.5)
    grid.origin = (0.0, 0.0)
    grid.heading = 0.0
    grid.mark_obstacle_region(
        6.0, 1.0, 0.0, 0.0,
        axis=np.array([1.0, 1.0]), half_len=4.0, half_thick=0.25)
    path = _straight()
    scene = Scene(pos=np.array([0.0, 0.0]), heading=0.0,
                  grid=grid, route=path, lane_ref=path)
    verdict = SafetyMonitor().evaluate(scene, path)
    assert verdict.reason != "path grazes obstacle"
    assert verdict.level == "safe"


def test_open_corridor_treats_scattered_path_occupancy_as_soft():
    mon = SafetyMonitor(max_speed=15.0, occ_fraction_degrade=0.01,
                        occ_fraction_stop=0.9)
    scene = _scene()
    for x in (4.0, 6.0, 8.0):
        scene.grid.mark_obstacle_region(x, 0.0, 0.35, 0.35)
    verdict = mon.evaluate(scene, _straight())
    assert verdict.corridor_open is True
    assert verdict.reason == "scattered obstacle"
    assert verdict.level == "degraded"
    assert verdict.target_speed >= 15.0 * 0.55 - 1e-9


def test_stale_sensor_degrades() -> None:
    mon = SafetyMonitor(max_speed=12.0)
    v = mon.evaluate(_scene(), _straight(),
                     snapshot_age_s=2.0)
    assert v.degraded
    assert "stale" in v.reason


def test_stale_sensor_escalates_to_stop_after_sustained_window() -> None:
    """One stale frame caps; one second of stale frames must stop.

    The cap alone keeps re-issuing commands against a frozen picture at
    4 m/s, and fsd_drive's wire-level check only fires at 1.5 s.  The
    monitor escalates at 1.0 s so the brake is applied before the send
    path has to force it.
    """
    mon = SafetyMonitor(max_speed=12.0)
    scene, path = _scene(), _straight()
    v = mon.evaluate(scene, path, snapshot_age_s=2.0, now_s=100.0)
    assert v.degraded and not v.stale_stop
    assert v.target_speed == pytest.approx(mon.min_risk_speed * 2.0)
    v = mon.evaluate(scene, path, snapshot_age_s=2.0, now_s=100.9)
    assert v.degraded and not v.stale_stop
    v = mon.evaluate(scene, path, snapshot_age_s=2.0, now_s=101.0)
    assert v.stale_stop is True
    assert v.level == "minimal_risk"
    assert v.target_speed == 0.0
    assert "sustained" in v.reason


def test_stale_planner_uses_the_same_timed_escalation() -> None:
    mon = SafetyMonitor(max_speed=12.0)
    scene, path = _scene(), _straight()
    v = mon.evaluate(scene, path, planner_age_s=0.9, now_s=300.0)
    assert v.stale_planner and v.degraded and not v.stale_stop
    v = mon.evaluate(scene, path, planner_age_s=0.9, now_s=301.0)
    assert v.stale_stop is True
    assert v.level == "minimal_risk"


def test_range_age_escalates_on_the_same_timer() -> None:
    """> 2.0 s of range age is the range modality's own stale bound."""
    mon = SafetyMonitor(max_speed=12.0)
    scene, path = _scene(), _straight()
    scene.meta = {"range_age_s": 2.5}
    v = mon.evaluate(scene, path, now_s=400.0)
    assert v.stale_sensor and v.degraded and not v.stale_stop
    v = mon.evaluate(scene, path, now_s=401.0)
    assert v.stale_stop is True
    assert v.level == "minimal_risk"


def test_stale_stop_holds_through_the_release_debounce() -> None:
    """One fresh frame must not release a sustained-stale stop."""
    mon = SafetyMonitor(max_speed=12.0)
    scene, path = _scene(), _straight()
    mon.evaluate(scene, path, snapshot_age_s=2.0, now_s=200.0)
    mon.evaluate(scene, path, snapshot_age_s=2.0, now_s=201.0)
    v = mon.evaluate(scene, path, snapshot_age_s=0.0, now_s=201.1)
    assert v.stale_stop is True
    assert v.level == "minimal_risk" and v.target_speed == 0.0
    assert "debounce" in v.reason
    v = mon.evaluate(scene, path, snapshot_age_s=0.0, now_s=201.8)
    assert v.stale_stop is True          # only 0.7 s of fresh ticks
    v = mon.evaluate(scene, path, snapshot_age_s=0.0, now_s=201.9)
    assert v.stale_stop is False
    assert v.level == "safe"
    assert v.target_speed == pytest.approx(12.0)


def test_stale_stop_updates_road_and_body_evidence() -> None:
    """The sustained-stale stop must not skip the evidence gates.

    The first version returned BEFORE ``_road_surface_gate`` and
    ``_body_coverage_gate``.  During the 0.8 s release debounce a FRESH
    tick was therefore published with the constructor defaults
    (``road_surface=unknown``, empty body status), and a stale tick never
    interrupted an in-progress ON confirmation (2026-12-11).
    """
    mon = SafetyMonitor(max_speed=6.0, road_surface_gate=True)
    path = _straight()
    mon.evaluate(_road_scene(), path, snapshot_age_s=2.0, now_s=0.0)
    v = mon.evaluate(_road_scene(), path, snapshot_age_s=2.0, now_s=1.0)
    assert v.stale_stop is True

    # Release debounce: fresh frame, stop still held, real readings.
    v = mon.evaluate(_road_scene(), path, now_s=1.1)
    assert v.stale_stop is True
    assert v.road_surface == "on_road"
    assert v.road_checked is True
    assert v.body_cov_checked is True
    assert v.body_cov_status != ""
    assert mon._road_last_on_s == pytest.approx(1.1)

    # A stale read inside the debounce must interrupt the ON confirmation.
    v = mon.evaluate(_road_scene(), path, snapshot_age_s=2.0, now_s=1.2)
    assert v.stale_stop is True
    assert v.road_checked is False
    assert mon._road_last_on_s is None


def test_no_path_minimal_risk() -> None:
    mon = SafetyMonitor()
    v = mon.evaluate(_scene(), None)
    assert v.level == "minimal_risk"
    assert v.target_speed == 0.0


def test_obstacle_approach_slows() -> None:
    mon = SafetyMonitor(max_speed=15.0)
    scene = _scene(obs_at=(5.0, 2.0))  # off to the side path still clears
    path = _straight()
    v = mon.evaluate(scene, path)
    # A roadside box with the forward corridor open is a lane bound, not
    # a blockage: the monitor stays safe (FSD keeps control) but eases
    # speed as the obstacle approaches (town 2026-08-21).
    assert v.safe
    assert 0.0 < v.target_speed < 15.0


def test_corridor_open_never_crawls_to_creep() -> None:
    """Dense intersection LiDAR leaves the forward corridor open: the
    target may ease, but must not drop to the 2 m/s minimal-risk creep
    (fsd opt21 t=54-60: junction clutter pulled target to ~2-3 m/s and
    the car brake->nearly-stalled).  With corridor_open_floor_frac the
    eased target stays at cruise * floor."""
    mon = SafetyMonitor(max_speed=15.0)
    scene = _scene(obs_at=(5.0, 2.0), obs_half=1.0)  # intrudes the 1.6 m ease band
    v = mon.evaluate(scene, _straight())
    assert v.safe
    assert v.target_speed >= 15.0 * 0.55 - 1e-9
    assert v.target_speed < 15.0


def test_closed_corridor_still_eases_to_creep() -> None:
    """A really blocked forward corridor (free band gone) still eases all
    the way down - the floor must not apply when the road is closed."""
    mon = SafetyMonitor(max_speed=15.0)
    scene = _scene()
    # close the corridor: occupied cells across the whole lateral width
    # at every ahead band
    for x in range(3, 28, 3):
        scene.grid.mark_obstacle_region(float(x), 0.0, 8.0, 0.5)
    v = mon.evaluate(scene, _straight())
    assert not v.safe or v.target_speed < 15.0 * 0.55


def test_roadside_clutter_beside_lane_does_not_creep() -> None:
    """Continuous roadside trees/curbs beside the lane are lane bounds:
    with the forward corridor open they must NOT pin the target to the
    2 m/s creep (run 2026-08-27: plan 6 m/s, monitor crept all run).
    Only a corridor-intruding obstacle ahead of the ego eases speed."""
    mon = SafetyMonitor(max_speed=15.0)
    scene = _scene()
    # a wall of clutter 2 m beside the straight path (outside the 1.6 m
    # ease corridor), present along the whole approach
    for x in range(3, 28, 3):
        scene.grid.mark_obstacle_region(float(x), 2.5, 0.4, 0.4)
    v = mon.evaluate(scene, _straight())
    assert v.safe
    assert v.target_speed == pytest.approx(15.0)


def test_long_route_past_grid_horizon_not_occupied() -> None:
    """A nav-route reference extends beyond the sensor grid horizon.

    The grid only holds evidence inside its extent (unknown beyond);
    the monitor must not read the far tail of a long route as a wall
    and degrade a perfectly straight path (town stall 2026-08-21).
    """
    mon = SafetyMonitor(max_speed=8.0, occ_fraction_degrade=0.05,
                        occ_fraction_stop=0.4)
    grid = OccupancyGrid(60, 60, 0.5)
    grid.origin = (0.0, 0.0)
    grid.heading = 0.0
    xs = np.linspace(0, 120, 100)
    route = np.column_stack([xs, np.zeros_like(xs)])
    scene = Scene(pos=np.array([0.0, 0.0]), heading=0.0, grid=grid,
                  route=route, lane_ref=route)
    v = mon.evaluate(scene, route)
    assert v.safe


def test_path_inside_grid_still_blocked() -> None:
    """Real in-grid walls must still trip the safety monitor."""
    mon = SafetyMonitor(occ_fraction_degrade=0.05,
                        occ_fraction_stop=0.4)
    scene = _scene(obs_at=(5.0, 0.0), obs_half=1.0)
    path = np.column_stack([np.linspace(0, 10, 30), np.zeros(30)])
    v = mon.evaluate(scene, path)
    assert v.level in ("minimal_risk", "degraded")


def test_safety_monitor_allows_a_converging_path_when_body_is_over() -> None:
    """A car already across the line may creep back along a converging path.

    The old gate refused EVERY path while a body corner was over the
    boundary - including the one that brings the car back - so the car
    froze across the line and the stuck detector armed a reverse escape
    (live east_coast 2026-09-18).  A converging path is the legal
    recovery, capped to a creep.
    """
    from beamng_autopilot.planning import Scene
    from beamng_autopilot.occupancy import OccupancyGrid
    from beamng_autopilot.safety_monitor import SafetyMonitor
    grid = OccupancyGrid(60, 60, 0.5)
    left = np.array([[0., 4.], [20., 4.]])
    right = np.array([[0., -4.], [20., -4.]])
    # the car is yawed with its front-left corner over lane_left, and the
    # path runs straight down the lane: driving it rotates the body back
    # inside, so the crossing strictly shrinks.
    scene = Scene(pos=np.array([10., 3.0]), heading=math.radians(18.),
                  grid=grid, route=np.array([[0., 0.], [20., 0.]]),
                  lane_ref=np.array([[0., 0.], [20., 0.]]),
                  lane_left=left, lane_right=right, lane_width=8.)
    scene.lane_ref_src = "sensor"
    verdict = SafetyMonitor(max_speed=6.).evaluate(
        scene, np.array([[10., 3.], [15., 3.]]))
    assert verdict.level == "degraded"
    assert verdict.reason == "lane boundary recovery"
    assert verdict.target_speed <= 1.0


def test_safety_monitor_still_stops_a_diverging_crossing() -> None:
    """A path that keeps (or deepens) the crossing must still hard-stop."""
    from beamng_autopilot.planning import Scene
    from beamng_autopilot.occupancy import OccupancyGrid
    from beamng_autopilot.safety_monitor import SafetyMonitor
    grid = OccupancyGrid(60, 60, 0.5)
    left = np.array([[0., 4.], [20., 4.]])
    right = np.array([[0., -4.], [20., -4.]])
    scene = Scene(pos=np.array([10., 3.0]), heading=math.radians(18.),
                  grid=grid, route=np.array([[0., 0.], [20., 0.]]),
                  lane_ref=np.array([[0., 0.], [20., 0.]]),
                  lane_left=left, lane_right=right, lane_width=8.)
    scene.lane_ref_src = "sensor"
    # the path keeps drifting further left, deeper across the boundary
    verdict = SafetyMonitor(max_speed=6.).evaluate(
        scene, np.array([[10., 3.], [16., 4.5]]))
    assert verdict.level == "minimal_risk"
    assert verdict.target_speed == 0.0
    assert "vehicle body" in verdict.reason



def test_strict_perception_stops_without_sensor_lane() -> None:
    """Strict FSD: a nav route is intent, never lateral geometry.

    With a perfectly good map route but no perception lane, the monitor
    must fail closed instead of measuring the path against the route
    (docs/fsd_realism.md §2 / §4).
    """
    xs = np.linspace(0, 30, 31)
    route = np.column_stack([xs, np.zeros_like(xs)])
    grid = OccupancyGrid(60, 60, 0.5)
    grid.origin = (0.0, 0.0)
    grid.heading = 0.0
    scene = Scene(pos=np.array([0.0, 0.0]), heading=0.0, grid=grid,
                  route=route, lane_ref=None, strict_perception=True)
    v = SafetyMonitor(max_speed=12.0).evaluate(scene, _straight())
    assert v.level == "minimal_risk"
    assert v.reason == "perception lane unavailable"
    assert v.target_speed == 0.0
    assert v.lane_ref_src == "none"


def test_strict_perception_measures_against_sensor_lane() -> None:
    """Strict mode aligns to the perception lane, not the road centre."""
    xs = np.linspace(0, 30, 31)
    route = np.column_stack([xs, np.zeros_like(xs)])       # road centre
    lane = np.column_stack([xs, np.full_like(xs, -1.8)])   # own lane
    grid = OccupancyGrid(60, 60, 0.5)
    grid.origin = (0.0, 0.0)
    grid.heading = 0.0
    grid.drivable[:] = grid.observed[:] = 1.
    scene = Scene(pos=np.array([0.0, 0.0]), heading=0.0, grid=grid,
                  route=route, lane_ref=lane, strict_perception=True)
    path = np.column_stack([np.linspace(0, 15, 20), np.full(20, -1.8)])
    v = SafetyMonitor(max_speed=12.0).evaluate(scene, path)
    assert v.safe
    assert v.lane_dev_m < 0.2
    assert v.lane_ref_src == "sensor"


def test_legacy_mode_keeps_route_fallback() -> None:
    """Non-strict scenes keep the old map-route fallback (M5 compat)."""
    xs = np.linspace(0, 30, 31)
    route = np.column_stack([xs, np.zeros_like(xs)])
    grid = OccupancyGrid(60, 60, 0.5)
    grid.origin = (0.0, 0.0)
    grid.heading = 0.0
    scene = Scene(pos=np.array([0.0, 0.0]), heading=0.0, grid=grid,
                  route=route, lane_ref=None)
    v = SafetyMonitor(max_speed=12.0).evaluate(scene, _straight())
    assert v.safe
    assert v.lane_ref_src == "route"


def test_degraded_verdict_is_drivable_but_minimal_risk_is_not() -> None:
    """A degraded verdict must still be driven at its reduced cap.

    Gating the arbiter on ``safe`` instead threw the degraded speed cap
    away and force-stopped the car: the 2026-09-18 live east_coast demo
    stopped on 122 of 222 ticks, 83 of them ``level=degraded`` with
    ``mon_target`` 3.30 m/s and an open corridor (strict mode has no rule
    backup to fall through to).
    """
    from beamng_autopilot.safety_monitor import SafetyVerdict

    assert SafetyVerdict(level="safe").drivable
    assert SafetyVerdict(level="degraded").drivable
    assert not SafetyVerdict(level="minimal_risk").drivable


def test_monitor_keeps_a_degraded_path_drivable_with_its_speed_cap():
    """End to end: the scattered-obstacle degrade keeps a non-zero cap."""
    from beamng_autopilot.planning import Scene
    from beamng_autopilot.occupancy import OccupancyGrid
    from beamng_autopilot.safety_monitor import SafetyMonitor
    grid = OccupancyGrid(60, 60, 0.5)
    grid.origin = (0.0, 0.0)
    grid.heading = 0.0
    for x, y in ((6.0, -0.8), (7.0, 0.8), (8.0, -0.6)):
        grid.mark_obstacle_region(x, y, 0.4, 0.4)
    route = np.column_stack([np.linspace(0, 30, 31), np.zeros(31)])
    scene = Scene(pos=np.array([0.0, 0.0]), heading=0.0, grid=grid,
                  route=route, lane_ref=route)
    verdict = SafetyMonitor(
        max_speed=6.0, occ_fraction_degrade=0.05,
        occ_fraction_stop=0.5).evaluate(scene, _straight())
    assert verdict.level == "degraded"
    assert verdict.drivable
    assert verdict.target_speed > 0.0


def _track(x, y, vx=0.0, vy=0.0, matches: int = 4, lost: int = 0,
           category: str = "object", track_id: int = 1):
    """A ``temporal.TrackedObject``-shaped detection for risk tests."""
    from types import SimpleNamespace
    return SimpleNamespace(x=float(x), y=float(y), vx=float(vx),
                           vy=float(vy), matches=int(matches),
                           lost=int(lost), category=category,
                           track_id=int(track_id))


def _monitor_scene(tracks=None):
    """Scene with an optional tracked-object snapshot (risk layer)."""
    from beamng_autopilot.occupancy import OccupancyGrid
    from beamng_autopilot.perception_snapshot import PerceptionSnapshot
    from beamng_autopilot.planning import Scene
    path = _straight()
    scene = Scene(pos=np.array([0.0, 0.0]), heading=0.0,
                  grid=OccupancyGrid(60, 60, 0.5), route=path,
                  lane_ref=path)
    if tracks is not None:
        scene.perception_snapshot = PerceptionSnapshot(
            captured_at=0.0, tick_id=1, pos=np.array([0.0, 0.0]),
            heading=0.0, tracks=list(tracks))
    return scene


def test_monitor_caps_target_for_a_closing_track() -> None:
    """The risk model must reach the verdict, not just the module."""
    from beamng_autopilot.safety_monitor import SafetyMonitor

    # no dynamic perception -> no risk fields, no risk cap
    v0 = SafetyMonitor(max_speed=8.0).evaluate(
        _monitor_scene(), _straight(), ego_speed_mps=8.0)
    assert v0.risk_kind == ""
    assert v0.min_ttc_s is None
    assert v0.target_speed == pytest.approx(8.0)

    # a vehicle closing head-on caps the target below cruise
    v1 = SafetyMonitor(max_speed=8.0).evaluate(
        _monitor_scene([_track(12.0, 0.0, vx=-6.0)]), _straight(),
        ego_speed_mps=8.0)
    assert v1.risk_kind == RISK_BRAKING
    assert v1.min_ttc_s is not None and v1.min_ttc_s < 3.0
    assert v1.risk_closest_m == pytest.approx(12.0, abs=0.5)
    assert v1.target_speed < 8.0


def test_monitor_stops_on_a_contact_band_obstacle() -> None:
    from beamng_autopilot.safety_monitor import SafetyMonitor
    v = SafetyMonitor(max_speed=8.0).evaluate(
        _monitor_scene([_track(2.0, 0.0, matches=1)]), _straight(),
        ego_speed_mps=8.0)
    assert v.level == "minimal_risk"
    assert v.reason == "obstacle contact risk"
    assert v.target_speed == 0.0
    assert v.risk_kind == RISK_HARD_COLLISION


def test_monitor_ignores_roadside_and_unconfirmed_tracks() -> None:
    from beamng_autopilot.safety_monitor import SafetyMonitor
    scene = _monitor_scene([_track(6.0, 4.0),
                            _track(20.0, 0.0, matches=1)])
    v = SafetyMonitor(max_speed=8.0).evaluate(
        scene, _straight(), ego_speed_mps=8.0)
    assert v.level != "minimal_risk"
    assert v.target_speed == pytest.approx(8.0)


def test_risk_layer_constrains_a_served_path_hold() -> None:
    """A hold may not drive toward a contact-band obstacle.

    The risk layer runs AFTER the core arbitration, so a degraded verdict
    - including a served PATH_HOLD - still gets the obstacle check.
    """
    from beamng_autopilot.safety_monitor import SafetyMonitor
    path = _monitor_scene()
    mon = SafetyMonitor(max_speed=8.0)
    assert mon.offer_verified_path(_straight(), 0.0, 5.0,
                                   now_s=100.0, strict=True)
    scene = _monitor_scene([_track(2.0, 0.0, matches=1)])
    v = mon.evaluate(scene, None, now_s=100.1, ego_speed_mps=5.0)
    assert v.path_hold_active is True          # the hold WAS served...
    assert v.level == "minimal_risk"           # ...and then stopped
    assert v.reason == "obstacle contact risk"
    assert v.target_speed == 0.0


# ---------------------------------------------------------------------
# Perceived road-surface gate (2026-09-20)
#
# ``lat_left`` / ``lat_right`` were BOTH None on 82-99% of frames in every
# 2026-09-20 town run, so an off-road metric built on detected boundaries
# read 0.0 m ("perfectly on the road") while the car finished 6.96 m past
# the pavement edge.  The road-surface gate reads the SAME 2-12 m drivable
# band the lateral guard and the corner governor use, and separates cleanly
# on the recorded runs: the 8 runs that stayed on the pavement never lost
# the band for more than 5 consecutive frames, the one that left it lost it
# for 91.
# ---------------------------------------------------------------------

def _road_scene(y_lo: float = -3.0, y_hi: float = 3.0,
                x_lo: float = 2.0, x_hi: float = 9.0):
    """Monitor scene whose BEV carries a drivable road slab."""
    scene = _scene()
    ext = scene.grid.extent
    res = scene.grid.res
    r0 = int((ext - x_hi) / res)
    r1 = int((ext - x_lo) / res)
    c0 = int((ext - y_hi) / res)
    c1 = int((ext - y_lo) / res)
    scene.grid.drivable[r0:r1 + 1, c0:c1 + 1] = 1.0
    return scene


def test_road_surface_present_keeps_the_verdict_safe() -> None:
    mon = SafetyMonitor(max_speed=12.0, road_surface_gate=True)
    for t in (0.0, 3.0, 6.0, 12.0):
        v = mon.evaluate(_road_scene(), _straight(), now_s=t)
        assert v.road_surface == "on_road"
        assert v.road_checked is True
        assert v.safe
        assert v.target_speed == pytest.approx(12.0)


def test_road_observation_is_not_skipped_when_no_path_exists() -> None:
    mon = SafetyMonitor(max_speed=12.0, road_surface_gate=True)
    v = mon.evaluate(_road_scene(), None, now_s=0.0)
    assert v.reason == "no drivable path"
    assert v.road_surface == "on_road"
    assert v.road_lost_s == 0.0
    assert v.road_checked is True
    assert v.target_speed == 0.0

    mon.evaluate(_scene(), None, now_s=1.0)
    v = mon.evaluate(_scene(), _straight(), now_s=10.0)
    assert v.reason == "perceived road surface lost"
    assert v.road_lost_s == 9.0
    assert v.target_speed == 0.0


def test_the_road_check_is_flagged_on_a_grid_with_no_evidence() -> None:
    """Consulted + no evidence and not-consulted are different verdicts."""
    mon = SafetyMonitor(max_speed=12.0, road_surface_gate=True)
    v = mon.evaluate(_scene(), _straight(), now_s=0.0)
    assert v.road_surface == "unknown"
    assert v.road_checked is True


def test_road_surface_unknown_is_not_reported_as_on_road() -> None:
    """A grid with no road evidence must read UNKNOWN, not "on the road".

    This is the contract the old off-road metric broke: ``_scene()`` has
    an empty drivable layer, so the band reader returns None - and that
    silence used to surface as 0.0 m, i.e. "perfectly on the road".
    """
    mon = SafetyMonitor(max_speed=12.0, road_surface_gate=True)
    v = mon.evaluate(_scene(), _straight(), now_s=0.0)
    assert v.road_surface == "unknown"
    assert v.road_surface != "on_road"


def test_one_blind_tick_is_not_a_fail_closed_event() -> None:
    """A single lost band must not stop the car (that is the stall trap)."""
    mon = SafetyMonitor(max_speed=12.0, road_surface_gate=True)
    v = mon.evaluate(_scene(), _straight(), now_s=0.0)
    assert v.road_surface == "unknown"
    assert v.safe
    assert v.target_speed == pytest.approx(12.0)


def test_sustained_road_loss_degrades_then_stops() -> None:
    mon = SafetyMonitor(max_speed=12.0, road_surface_gate=True)
    blind = _scene()
    mon.evaluate(blind, _straight(), now_s=0.0)          # clock starts here
    v = mon.evaluate(blind, _straight(), now_s=5.0)      # 5 s blind
    assert v.level == "degraded"
    assert v.reason == "perceived road surface lost"
    assert v.target_speed == pytest.approx(mon.min_risk_speed)
    v = mon.evaluate(blind, _straight(), now_s=9.0)      # 9 s blind
    assert v.level == "minimal_risk"
    assert v.reason == "perceived road surface lost"
    assert v.target_speed == 0.0


def test_brief_road_loss_does_not_stop() -> None:
    """~3 s of blindness is inside the recorded benign worst case."""
    mon = SafetyMonitor(max_speed=12.0, road_surface_gate=True)
    blind = _scene()
    mon.evaluate(blind, _straight(), now_s=0.0)
    v = mon.evaluate(blind, _straight(), now_s=3.0)
    assert v.safe
    v = mon.evaluate(_road_scene(), _straight(), now_s=3.1)
    assert v.road_surface == "on_road"
    assert v.safe


def test_road_loss_timer_resets_when_the_band_returns() -> None:
    mon = SafetyMonitor(max_speed=12.0, road_surface_gate=True)
    blind = _scene()
    mon.evaluate(blind, _straight(), now_s=0.0)
    mon.evaluate(_road_scene(), _straight(), now_s=3.0)   # recovered
    v = mon.evaluate(blind, _straight(), now_s=4.0)       # timer restarts
    assert v.safe
    assert v.road_surface == "unknown"


def test_band_beside_the_ego_degrades_at_once() -> None:
    """A perceived road entirely beside the car is OFF, not UNKNOWN.

    OFF degrades on the FIRST tick - positive evidence that the car is
    off the road must not read as a normal safe state - but it does not
    hard-stop immediately, because the band is read 2-12 m AHEAD and a
    bend can slide it sideways.  Sustained OFF still fails closed.
    """
    mon = SafetyMonitor(max_speed=12.0, road_surface_gate=True)
    v = mon.evaluate(_road_scene(y_lo=2.5, y_hi=8.0), _straight(),
                     now_s=0.0)
    assert v.road_surface == "off_road"
    assert v.level == "degraded"
    assert v.reason == "off perceived road surface"
    assert v.target_speed == pytest.approx(mon.min_risk_speed)


def test_sustained_off_road_stops() -> None:
    mon = SafetyMonitor(max_speed=12.0, road_surface_gate=True)
    off = _road_scene(y_lo=2.5, y_hi=8.0)
    mon.evaluate(off, _straight(), now_s=0.0)
    v = mon.evaluate(off, _straight(), now_s=9.0)
    assert v.road_surface == "off_road"
    assert v.level == "minimal_risk"
    assert v.target_speed == 0.0


def test_brief_off_road_recovers_without_a_stop() -> None:
    """A bend that slides the band off the car must not park the car."""
    mon = SafetyMonitor(max_speed=12.0, road_surface_gate=True)
    mon.evaluate(_road_scene(y_lo=2.5, y_hi=8.0), _straight(), now_s=0.0)
    v = mon.evaluate(_road_scene(), _straight(), now_s=1.0)
    assert v.road_surface == "on_road"
    assert v.safe
    assert v.target_speed == pytest.approx(12.0)


def test_gate_off_reports_the_state_but_never_acts() -> None:
    """With the switch off the state is still measured (A/B evidence)."""
    mon = SafetyMonitor(max_speed=12.0, road_surface_gate=False)
    blind = _scene()
    for t in (0.0, 5.0, 20.0):
        v = mon.evaluate(blind, _straight(), now_s=t)
        assert v.road_surface == "unknown"
        assert v.safe
        assert v.target_speed == pytest.approx(12.0)


def test_gate_off_still_reports_off_road_without_acting() -> None:
    mon = SafetyMonitor(max_speed=12.0, road_surface_gate=False)
    v = mon.evaluate(_road_scene(y_lo=2.5, y_hi=8.0), _straight(),
                     now_s=0.0)
    assert v.road_surface == "off_road"
    assert v.safe


def test_gate_defaults_to_the_module_switch() -> None:
    import beamng_autopilot.safety_monitor as sm
    mon = SafetyMonitor(max_speed=12.0)
    assert mon.road_surface_gate == bool(sm.ROAD_SURFACE_GATE_ENABLED)


def test_grid_less_scene_reports_unknown_without_starting_the_clock() -> None:
    """No BEV at all is a different failure from a silent BEV.

    A scene that never builds a grid must not accrue "road lost" time,
    or a BEV-less configuration would stop the car after the threshold
    with road evidence never having existed.
    """
    mon = SafetyMonitor(max_speed=12.0, road_surface_gate=True)
    scene = _scene()
    scene.grid = None
    for t in (0.0, 5.0, 20.0):
        v = mon.evaluate(scene, _straight(), now_s=t)
        assert v.road_surface == "unknown"
        assert v.road_lost_s == 0.0
        assert v.safe


@pytest.mark.parametrize("crossing", ["current", "planned", "off_lane"])
@pytest.mark.parametrize("soft", ["scattered", "graze", "stale", "road"])
def test_soft_verdict_cannot_mask_a_hard_lane_rule(crossing, soft):
    scene = _scene()
    path = _straight()
    if crossing == "current":
        scene.lane_right = np.array([[-10., -0.5], [30., -0.5]])
    elif crossing == "planned":
        scene.lane_left = np.array([[-10., 1.5], [30., 1.5]])
        path[:, 1] = 0.55
    else:
        scene.lane_ref[:, 1] = 7.0
    if soft == "scattered":
        scene.grid.mark_obstacle_region(12., float(path[-1, 1]), 3., 0.2)
    elif soft == "graze":
        for x in (7.75, 11.25, 14.75):
            scene.grid.mark_obstacle_region(x, 0., 0.05, 20.)
    mon = SafetyMonitor(max_speed=6., road_surface_gate=(soft == "road"),
                        occ_fraction_degrade=0.05, occ_fraction_stop=0.9)
    if soft == "road":
        mon.evaluate(scene, path, now_s=0.)
    v = mon.evaluate(scene, path, now_s=5.,
                     snapshot_age_s=2. if soft == "stale" else 0.)
    assert v.level == "minimal_risk"
    assert v.target_speed == 0.0
    rule = "path_off_lane" if crossing == "off_lane" else "body_crosses_boundary"
    assert v.effective_rule == rule
    assert rule in v.rules_evaluated
    if soft in ("scattered", "graze"):
        assert v.path_occupied_frac >= mon.occ_degrade
        assert v.corridor_open is (soft == "scattered")


@pytest.mark.parametrize("stale", [False, True])
def test_road_slowdown_cannot_mask_a_blocked_path(stale):
    scene = _scene(obs_at=(4., 0.), obs_half=50.)
    mon = SafetyMonitor(max_speed=6., road_surface_gate=True)
    mon.evaluate(scene, _straight(), now_s=0.)
    v = mon.evaluate(scene, _straight(), now_s=5.,
                     snapshot_age_s=2. if stale else 0.)
    assert v.level == "minimal_risk"
    assert v.target_speed == 0.
    assert v.reason == "path blocked by obstacle"


def test_stale_verdict_does_not_authorize_a_missing_path():
    v = SafetyMonitor(max_speed=6.).evaluate(
        _scene(), None, snapshot_age_s=2.)
    assert v.level == "minimal_risk"
    assert v.reason == "no drivable path"
    assert v.target_speed == 0.


def test_scattered_obstacles_preserve_the_convergence_recovery_cap():
    scene = _scene()
    scene.pos = np.array([10., 3.])
    scene.heading = math.radians(18.)
    scene.lane_left = np.array([[0., 4.], [30., 4.]])
    scene.lane_right = np.array([[0., -4.], [30., -4.]])
    scene.grid.mark_obstacle_region(14., 3., 0.4, 0.2)
    path = np.column_stack([np.linspace(10., 15., 21), np.full(21, 3.)])
    mon = SafetyMonitor(max_speed=6., occ_fraction_degrade=0.01,
                        occ_fraction_stop=0.9)
    v = mon.evaluate(scene, path)
    assert v.path_occupied_frac >= mon.occ_degrade
    assert v.corridor_open
    assert v.level == "degraded"
    assert v.reason == "lane boundary recovery"
    assert v.target_speed == 1.
    assert v.masked_hard_rules == []


def test_road_stop_remains_until_on_confirmation_completes():
    mon = SafetyMonitor(max_speed=6., road_surface_gate=True)
    mon.road_recover_confirm_s = 2.
    mon.evaluate(_scene(), _straight(), now_s=0.)
    assert mon.evaluate(_scene(), _straight(), now_s=9.).target_speed == 0.
    v = mon.evaluate(_road_scene(), _straight(), now_s=9.1)
    assert v.road_surface == "on_road"
    assert v.road_lost_s == pytest.approx(9.1)
    assert v.target_speed == 0.
    assert v.level == "minimal_risk"
    v = mon.evaluate(_road_scene(), _straight(), now_s=11.2)
    assert v.road_lost_s == 0.
    assert v.target_speed == 6.


def test_off_road_crawl_remains_during_unconfirmed_recovery():
    mon = SafetyMonitor(max_speed=6., road_surface_gate=True)
    mon.road_recover_confirm_s = 2.
    mon.evaluate(_road_scene(y_lo=2.5, y_hi=8.), _straight(), now_s=0.)
    v = mon.evaluate(_road_scene(), _straight(), now_s=0.1)
    assert v.road_surface == "on_road"
    assert v.level == "degraded"
    assert v.target_speed == mon.min_risk_speed


def test_stale_on_read_cannot_clear_an_existing_road_stop():
    mon = SafetyMonitor(max_speed=6., road_surface_gate=True)
    mon.evaluate(_scene(), _straight(), now_s=0.)
    mon.evaluate(_scene(), _straight(), now_s=9.)
    v = mon.evaluate(_road_scene(), _straight(), now_s=10., snapshot_age_s=2.)
    assert v.road_checked is False
    assert v.road_lost_s == 9.
    assert v.level == "minimal_risk"
    assert v.target_speed == 0.


def test_contact_risk_updates_the_final_trace_winner():
    v = SafetyMonitor(max_speed=6.).evaluate(
        _monitor_scene([_track(2., 0., matches=1)]), _straight())
    assert v.effective_rule == "obstacle_risk"
    assert "obstacle_risk" in v.rules_evaluated
    assert v.level == "minimal_risk"
    assert v.masked_hard_rules == []


# ---------------------------------------------------------------------------
# Bounded STATIONARY RECENTRE (option ②, BEAMNG_STATIONARY_RECENTRE)
#
# Measured 2026-10-06 (12 town runs, 512 "planned vehicle body crosses" frames):
# 96% stationary, current body inside in 512/512, crossing at median 2.50 m
# (509/512 in 2-4 m) -> a car parked crooked is refused every path and can
# never re-centre (stall_frac 0.93-1.0 in every arm measured).
# ---------------------------------------------------------------------------

def _sensor_scene(*, left_y: float = 1.5, pos=(0.0, 0.0), heading: float = 0.0):
    """Strict scene WITH a perception lane reference (lane_ref set -> REF_SENSOR)."""
    grid = OccupancyGrid(60, 60, 0.5)
    grid.origin = (0.0, 0.0)
    grid.heading = 0.0
    # Isolate boundary recovery on an observed road.
    grid.drivable[:] = grid.observed[:] = 1.
    xs = np.linspace(0, 30, 31)
    route = np.column_stack([xs, np.zeros_like(xs)])
    left = np.array([[0.0, left_y], [30.0, left_y]])
    return Scene(pos=np.asarray(pos, dtype=float), heading=heading, grid=grid,
                 route=route, lane_ref=route, lane_left=left, lane_right=None,
                 strict_perception=True)


def _crossing_path(y: float = 0.55):
    return np.column_stack([np.linspace(0, 15, 20), np.full(20, y)])


def test_stationary_recentre_creeps_instead_of_a_static_stop(monkeypatch) -> None:
    from beamng_autopilot import safety_monitor as sm
    monkeypatch.setattr(sm, "STATIONARY_RECENTRE", True)
    mon = SafetyMonitor(max_speed=6.0)
    v = mon.evaluate(_sensor_scene(), _crossing_path(),
                     ego_speed_mps=0.0)
    assert v.body_cross_current is False
    assert v.body_cross_planned is True
    assert v.first_crossing_distance_m >= sm.STATIONARY_RECENTRE_MIN_CLEAR_M
    assert v.level == "degraded", "静止 + 当前车体在内 -> 蠕行而不是锁死"
    assert v.reason == "stationary recentre creep"
    assert v.target_speed == pytest.approx(mon.min_risk_speed * 0.5)
    assert v.effective_rule == "stationary_recentre"


def test_stationary_recentre_does_not_apply_when_moving(monkeypatch) -> None:
    """一旦车动起来（> 0.3 m/s），例外失效——不能用它带着越界扫掠行驶。"""
    from beamng_autopilot import safety_monitor as sm
    monkeypatch.setattr(sm, "STATIONARY_RECENTRE", True)
    mon = SafetyMonitor(max_speed=6.0)
    v = mon.evaluate(_sensor_scene(), _crossing_path(), ego_speed_mps=1.5)
    assert v.level == "minimal_risk"
    assert v.reason == "planned vehicle body crosses lane boundary"


def test_stationary_recentre_does_not_apply_to_a_close_crossing(monkeypatch) -> None:
    """越界点必须仍在 N m 之外（这里是 1.5 m < 2.0 m）。"""
    from beamng_autopilot import safety_monitor as sm
    monkeypatch.setattr(sm, "STATIONARY_RECENTRE", True)
    mon = SafetyMonitor(max_speed=6.0)
    v = mon.evaluate(_sensor_scene(left_y=1.5), _crossing_path(y=1.2),
                     ego_speed_mps=0.0)
    assert v.first_crossing_distance_m < sm.STATIONARY_RECENTRE_MIN_CLEAR_M
    assert v.level == "minimal_risk"
    assert v.reason == "planned vehicle body crosses lane boundary"


def test_stationary_recentre_still_stops_on_a_current_crossing(monkeypatch) -> None:
    """当前车体已越界：例外绝不适用（真实侵占立即停车）。"""
    from beamng_autopilot import safety_monitor as sm
    monkeypatch.setattr(sm, "STATIONARY_RECENTRE", True)
    mon = SafetyMonitor(max_speed=6.0)
    sc = _sensor_scene(left_y=0.5, pos=(5.0, 0.4))
    v = mon.evaluate(sc, _crossing_path(), ego_speed_mps=0.0)
    assert v.body_cross_current is True
    assert v.level == "minimal_risk"
    assert v.reason == "current vehicle body crosses lane boundary"


def test_stationary_recentre_needs_a_perception_reference(monkeypatch) -> None:
    """没有感知车道参考（REF_NONE）时不适用——铁律：横向参考只来自感知。"""
    from beamng_autopilot import safety_monitor as sm
    monkeypatch.setattr(sm, "STATIONARY_RECENTRE", True)
    mon = SafetyMonitor(max_speed=6.0)
    grid = OccupancyGrid(60, 60, 0.5)
    grid.origin = (0.0, 0.0)
    grid.heading = 0.0
    xs = np.linspace(0, 30, 31)
    route = np.column_stack([xs, np.zeros_like(xs)])
    sc = Scene(pos=np.array([0.0, 0.0]), heading=0.0, grid=grid, route=route,
               lane_ref=None, lane_left=np.array([[0.0, 1.5], [30.0, 1.5]]),
               strict_perception=True)
    v = mon.evaluate(sc, _crossing_path(), ego_speed_mps=0.0)
    assert v.level == "minimal_risk"


def test_stationary_recentre_off_keeps_the_hard_stop(monkeypatch) -> None:
    """默认关：静止 + 当前车体在内 + 越界点在 2.5 m 之外 —— 仍然立即停车。"""
    from beamng_autopilot import safety_monitor as sm
    monkeypatch.setattr(sm, "STATIONARY_RECENTRE", False)
    mon = SafetyMonitor(max_speed=6.0)
    v = mon.evaluate(_sensor_scene(), _crossing_path(), ego_speed_mps=0.0)
    assert v.level == "minimal_risk"
    assert v.target_speed == 0.0
    assert v.reason == "planned vehicle body crosses lane boundary"


# --- U-31-4: a boundary-crossing warning must never authorise speeding up --
#
# Stage 31 live run r2 frame 19 recorded exactly this: verdict reason
# "planned boundary crossing ahead", first_cross_m 4.63, ego speed 3.0
# m/s - and throttle 0.27 on the next tick.  The flat cap was
# ``min_risk_speed * 2.0`` = 4.0 m/s, i.e. ABOVE the speed already being
# driven, so a warning raised the ceiling instead of lowering it.

def _far_crossing_scene():
    """Ego centred in an 8 m lane, planned path crossing the left line 6 m on.

    The body is NOT currently over a boundary - that case is a hard stop
    and would make this test pass for the wrong reason.  This isolates
    the ``planned_boundary_crossing`` rule.
    """
    grid = OccupancyGrid(80, 80, 0.5)
    left = np.array([[0., 8.], [40., 8.]])
    right = np.array([[0., 0.], [40., 0.]])
    scene = Scene(pos=np.array([10., 4.0]), heading=0.0, grid=grid,
                  route=np.array([[0., 4.], [40., 4.]]),
                  lane_ref=np.array([[0., 4.], [40., 4.]]),
                  lane_left=left, lane_right=right, lane_width=8.)
    scene.lane_ref_src = "sensor"
    xs = np.linspace(10.0, 26.0, 17)
    ys = 4.0 + np.clip((xs - 16.0) / 8.0, 0.0, 1.0) * 6.0
    return scene, np.column_stack([xs, ys])


def test_planned_boundary_crossing_never_caps_above_the_current_speed():
    """The cap is min(flat limit, ego speed) - never a speed-up licence.

    Recorded behaviour before the fix: ``min_risk_speed * 2.0`` = 4.0 m/s
    regardless of what the car was doing, so at 3.0 m/s the verdict
    ``planned boundary crossing ahead`` RAISED the ceiling and the live
    run applied throttle 0.27 (r2 frame 19, U-31-4).
    """
    scene, path = _far_crossing_scene()
    mon = SafetyMonitor(max_speed=8.0)
    v1 = mon.evaluate(scene, path, ego_speed_mps=1.0)
    v3 = mon.evaluate(scene, path, ego_speed_mps=3.0)
    v5 = mon.evaluate(scene, path, ego_speed_mps=5.0)
    assert v1.reason == "planned boundary crossing ahead"
    assert v1.target_speed <= 1.0 + 1e-9
    assert v3.target_speed <= 3.0 + 1e-9
    # Above the flat limit the flat limit still binds.
    assert v5.target_speed <= mon.min_risk_speed * 2.0 + 1e-9
    assert v5.target_speed < 5.0


def test_planned_boundary_crossing_still_permits_slowing_down():
    """The cap must not become a stop - the car still has to move."""
    scene, path = _far_crossing_scene()
    mon = SafetyMonitor(max_speed=8.0)
    v = mon.evaluate(scene, path, ego_speed_mps=3.0)
    assert v.level == "degraded"
    assert v.target_speed > 0.0


def test_a_stopped_car_under_a_far_planned_crossing_may_creep():
    """The self-lock: ``min(4.0, 0.012) = 0.012`` forbade the motion needed.

    Live ``s35_live_r1`` i=44/46 sat at 0.012 m/s with the planned crossing
    5.74 / 5.57 m ahead, and ``s35_live_r2`` i=55 at 0.069 m/s with it
    5.68 m ahead.  ``min_risk_speed * 2.0`` is a CEILING, so on a car that
    has already stopped for another rule it degenerated into "never move",
    and the crossing it was warning about could never be reached and
    re-planned from.  A fresh perception reference lifts the floor to
    ``min_risk_speed * 0.5`` = 1.0 m/s - still far below the 4.0 m/s flat
    limit, so this is not a licence to speed up.
    """
    scene, path = _far_crossing_scene()
    mon = SafetyMonitor(max_speed=8.0)
    for ego in (0.0, 0.012, 0.069, 0.3, 1.0):
        v = mon.evaluate(scene, path, ego_speed_mps=ego)
        assert v.reason == "planned boundary crossing ahead", ego
        assert v.target_speed == pytest.approx(
            mon.min_risk_speed * 0.5, abs=1e-9), (
            f"a stopped car (ego={ego}) was pinned at {v.target_speed} m/s")


def test_the_creep_never_raises_a_crossing_ceiling_above_the_old_one():
    """At or above the creep floor the published cap must not move at all."""
    scene, path = _far_crossing_scene()
    mon = SafetyMonitor(max_speed=8.0)
    for ego, want in ((1.0, 1.0), (3.0, 3.0), (5.0, 4.0)):
        v = mon.evaluate(scene, path, ego_speed_mps=ego)
        assert v.target_speed == pytest.approx(want, abs=1e-9), (
            f"ego={ego}: {v.target_speed} != {want}")


def test_a_stopped_car_stays_stopped_without_fresh_perception():
    """Fail-closed: no speed reading, or a stale/absent lane reference.

    The creep exists to reach a crossing the car can SEE.  Without a fresh
    perception reference there is nothing to creep toward, so the old
    ``min(4.0, ego)`` behaviour must be preserved exactly.
    """
    scene, path = _far_crossing_scene()
    mon = SafetyMonitor(max_speed=8.0)
    # Unknown ego speed: never a licence to move.
    v = mon.evaluate(scene, path)
    assert v.target_speed == pytest.approx(0.0, abs=1e-12)
    # Stale sensor: the creep must NOT fire - the published cap stays on
    # the old ``min(4.0, ego)`` branch, i.e. exactly the current speed.
    v = mon.evaluate(scene, path, ego_speed_mps=0.012, snapshot_age_s=99.0)
    assert v.target_speed == pytest.approx(0.012, abs=1e-9), (
        f"stale sensor authorised a creep: {v.target_speed}")
    # No perception lane reference: the reference RESOLVER reads
    # ``scene.lane_ref``, not ``scene.lane_ref_src`` - clearing the source
    # alone leaves the sensor reference in place and would test nothing.
    scene.lane_ref = None
    v = mon.evaluate(scene, path, ego_speed_mps=0.012)
    assert v.lane_ref_src != "sensor", v.lane_ref_src
    assert v.target_speed <= 0.012 + 1e-9, (
        f"no perception reference but the cap lifted to {v.target_speed}")
    assert v.target_speed < mon.min_risk_speed * 0.5


def test_stationary_recentre_wins_the_arbitration_when_enabled(monkeypatch):
    """With the switch ON the creep rule must not be eaten by far_crossing.

    The two caps used to run in sequence, so ``far_crossing`` published
    ``min(4.0, 0.0) = 0.0`` and ``stationary_recentre``'s ``min(0.0, 1.0)``
    could only confirm the zero - the designed 1.0 m/s creep never
    appeared.  Deciding both booleans first makes the further-away
    crossing (which ``stationary_recentre`` covers) genuinely win.
    """
    from beamng_autopilot import safety_monitor as sm

    monkeypatch.setattr(sm, "STATIONARY_RECENTRE", True)
    scene, path = _far_crossing_scene()
    mon = SafetyMonitor(max_speed=8.0)
    v = mon.evaluate(scene, path, ego_speed_mps=0.0)
    assert v.effective_rule == "stationary_recentre", v.effective_rule
    assert v.target_speed == pytest.approx(
        mon.min_risk_speed * 0.5, abs=1e-9)


def test_failed_range_prevents_a_path_hold_until_a_new_healthy_read():
    from beamng_autopilot.perception_snapshot import PerceptionSnapshot

    scene = _scene()
    scene.strict_perception = True
    scene.grid.drivable[:] = scene.grid.observed[:] = 1
    scene.perception_snapshot = PerceptionSnapshot(
        captured_at=100., tick_id=1, pos=scene.pos, heading=0.,
        head_age_s={"semantic": .1}, bev_age_s=.1, range_age_s=.1,
        errors={"range": "no valid range source"})
    mon = SafetyMonitor(max_speed=6.)
    assert mon.offer_verified_path(_straight(), 0., 2., now_s=100., strict=True)
    for path in (None, _straight()):
        v = mon.evaluate(scene, path, now_s=100.1, ego_speed_mps=2.)
        assert not v.path_hold_active and v.level == "minimal_risk"
        assert v.target_speed == 0. and v.effective_rule == "range_unavailable"
    scene.perception_snapshot.errors.clear()
    v = mon.evaluate(scene, _straight(), now_s=101.5, ego_speed_mps=0.)
    assert v.target_speed > 0 and v.effective_rule != "range_unavailable"


@pytest.mark.parametrize("lateral", [0., -.65, .65])
def test_open_band_elsewhere_cannot_release_a_blocked_strict_path(lateral):
    scene = _scene()
    scene.strict_perception = True
    scene.grid.drivable[:] = scene.grid.observed[:] = 1
    scene.grid.obstacle[scene.grid.world_to_cell(4., lateral)] = 1
    v = SafetyMonitor(max_speed=6.).evaluate(scene, _straight(), ego_speed_mps=0.)
    assert v.corridor_open and v.level == "minimal_risk"
    assert v.effective_rule == "path_blocked" and v.target_speed == 0.
