"""Offline tests for the fsd_drive module's pure helper functions."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from beamng_autopilot import fsd_drive
from beamng_autopilot.planning import (
    arbitrate_fsd_tick, strict_lane_unavailable,
)
from beamng_autopilot.perception_snapshot import PerceptionSnapshot


def test_fs_drive_session_keeps_args_and_compat_wrapper():
    args = SimpleNamespace(runtime="tech", attach=True)
    session = fsd_drive.FSDriveSession(args)
    assert session.args is args
    assert callable(fsd_drive.run)


def test_fs_drive_consumes_the_shared_fail_closed_contract():
    # The runtime must consume the planner's no-perception-lane decision
    # through the shared arbiter contract, not a local re-implementation
    # (docs/fsd_realism.md §4).  ``check_fail_closed_consumers`` proves
    # the other half: no bare ``arbitrate`` call remains in this module.
    assert fsd_drive.arbitrate_fsd_tick is arbitrate_fsd_tick
    assert fsd_drive.strict_lane_unavailable is strict_lane_unavailable


def test_fs_drive_session_build_route_without_goal_is_safe():
    class _Conn:
        class _State:
            pos = np.array([0.0, 0.0, 0.0])

        def get_state(self):
            return self._State()

        def read_navigation_route(self):
            return None

    args = SimpleNamespace(goal=None, traffic=0)
    result = fsd_drive.FSDriveSession(args)._build_route(_Conn())
    assert result == (None, None, None, None)




# --- _trim_backtrack ---------------------------------------------------
def test_trim_backtrack_drops_reversed_tail() -> None:
    fwd = np.column_stack([np.linspace(0, 20, 11), np.zeros(11)])
    back = np.column_stack([np.linspace(18, 14, 3), np.full(3, 0.3)])
    route = np.vstack([fwd, back])
    trimmed = fsd_drive._trim_backtrack(route)
    assert len(trimmed) < len(route)
    # the trimmed route never doubles back
    seg = np.diff(trimmed[:, 0])
    assert (seg >= 0).all()


def test_trim_backtrack_keeps_normal_route() -> None:
    route = np.column_stack([np.linspace(0, 30, 16),
                             np.zeros(16)])
    assert fsd_drive._trim_backtrack(route) is route or len(
        fsd_drive._trim_backtrack(route)) == len(route)


def test_trim_backtrack_short_route_untouched() -> None:
    route = np.array([[0.0, 0.0], [5.0, 0.0], [1.0, 0.0]])
    out = fsd_drive._trim_backtrack(route)
    assert len(out) == len(route)


# --- _ref_bearing ------------------------------------------------------
def test_ref_bearing_straight_east() -> None:
    ref = np.column_stack([np.linspace(0, 40, 41), np.zeros(41)])
    assert fsd_drive._ref_bearing(ref, np.array([0.0, 0.0])) == 0.0


def test_ref_bearing_window_and_none() -> None:
    ref = np.column_stack([np.linspace(0, 40, 41), np.zeros(41)])
    # only samples 5..15 m are measured
    b = fsd_drive._ref_bearing(ref, np.array([0.0, 0.0]),
                               min_m=5.0, max_m=15.0)
    assert b == 0.0
    assert fsd_drive._ref_bearing(None, np.array([0.0, 0.0])) is None
    # fewer than 2 samples beyond min_m: no measurable forward extent
    short = np.array([[0.0, 0.0], [1.0, 0.0]])
    assert fsd_drive._ref_bearing(short, np.array([0.0, 0.0])) is None


def test_ref_bearing_north() -> None:
    ref = np.column_stack([np.zeros(41), np.linspace(0, 40, 41)])
    assert fsd_drive._ref_bearing(ref, np.array([0.0, 0.0])) == 90.0


# --- _perception_off_road_m --------------------------------------------
def _lane_out(left=None, right=None):
    """Perception stub carrying ONLY detected lane boundaries."""
    return SimpleNamespace(lane_left=left, lane_right=right)


def _line(x0, y0, x1, y1, n=13):
    """Straight boundary polyline in travel direction."""
    return np.column_stack([np.linspace(x0, x1, n),
                            np.linspace(y0, y1, n)])


def test_perception_off_road_unknown_without_boundaries() -> None:
    # A boundary the sensors did not publish this tick is "unknown" ->
    # 0.0, never a map / nav fallback (project lateral rule).
    assert fsd_drive._perception_off_road_m(
        _lane_out(), np.array([10.0, 0.0]), 0.0) == 0.0
    assert fsd_drive._perception_off_road_m(
        None, np.array([10.0, 0.0]), 0.0) == 0.0
    # Degenerate boundary (a single vertex, no segment) is unusable too.
    assert fsd_drive._perception_off_road_m(
        _lane_out(left=np.array([[0.0, 3.5]])),
        np.array([10.0, 0.0]), 0.0) == 0.0


def test_perception_off_road_in_lane_is_zero() -> None:
    out = _lane_out(left=_line(0, 3.5, 60, 3.5),
                    right=_line(0, -3.5, 60, -3.5))
    assert fsd_drive._perception_off_road_m(
        out, np.array([10.0, 0.0]), 0.0) == 0.0


def test_perception_off_road_right_corner_overshoot() -> None:
    # Centre 3.0 m right of the lane centre: the right corners sit 0.4 m
    # past the detected right boundary (half width 0.9 m, line at -3.5 m).
    out = _lane_out(right=_line(0, -3.5, 60, -3.5))
    off = fsd_drive._perception_off_road_m(
        out, np.array([10.0, -3.0]), 0.0)
    assert off == pytest.approx(0.4, abs=1e-6)


def test_perception_off_road_left_corner_overshoot() -> None:
    # Mirrored: a corner past the left line is oncoming-traffic territory.
    out = _lane_out(left=_line(0, 3.5, 60, 3.5))
    off = fsd_drive._perception_off_road_m(
        out, np.array([10.0, 4.2]), 0.0)
    assert off == pytest.approx(1.6, abs=1e-6)


def test_perception_off_road_reports_worst_corner() -> None:
    # Worst of the four corners wins (not the centre point, not a sum).
    out = _lane_out(left=_line(0, 3.5, 60, 3.5),
                   right=_line(0, -3.5, 60, -3.5))
    off = fsd_drive._perception_off_road_m(
       out, np.array([10.0, 3.0]), 0.0)
    assert off == pytest.approx(0.4, abs=1e-6)


# --- _map_body_edge_over: map truth, metric only -----------------------
def _map_edges():
    route = np.column_stack([np.linspace(0, 60, 61), np.zeros(61)])
    left = np.column_stack([np.linspace(0, 60, 61), np.full(61, 3.5)])
    right = np.column_stack([np.linspace(0, 60, 61), np.full(61, -3.5)])
    return route, left, right


def test_map_body_edge_over_is_zero_inside_the_pavement() -> None:
    route, left, right = _map_edges()
    assert fsd_drive._map_body_edge_over(
        route, left, right, np.array([10.0, 0.0, 0.0]), 0.0) == 0.0


def test_map_body_edge_over_measures_the_worst_corner() -> None:
    route, left, right = _map_edges()
    over = fsd_drive._map_body_edge_over(
        route, left, right, np.array([10.0, 3.2, 0.0]), 0.0)
    assert over == pytest.approx(0.6, abs=1e-3)


def test_map_body_edge_over_is_unknown_without_map_geometry() -> None:
    route, left, right = _map_edges()
    pos = np.array([10.0, 0.0, 0.0])
    assert fsd_drive._map_body_edge_over(
        None, left, right, pos, 0.0) is None
    assert fsd_drive._map_body_edge_over(
        route, None, right, pos, 0.0) is None
    assert fsd_drive._map_body_edge_over(
        route, left[:1], right, pos, 0.0) is None


def test_map_edge_metrics_reports_centre_and_worst_body_overshoot() -> None:
    route, left, right = _map_edges()
    dist, over, body = fsd_drive._map_edge_metrics(
        route, left, right, np.array([10.0, 3.2, 0.0]), 0.0)
    assert dist == pytest.approx(3.2, abs=1e-3)
    assert over == 0.0
    assert body == pytest.approx(0.6, abs=1e-3)
    assert fsd_drive._map_edge_metrics(
        None, None, None, np.array([10.0, 0.0, 0.0]), 0.0) == (
            None, None, None)


# --- _endzone_align_yaw_dev --------------------------------------------
def test_endzone_align_uses_perceived_lane_direction() -> None:
    # Straight ahead, lane bearing 0 -> nothing to straighten.
    assert fsd_drive._endzone_align_yaw_dev(
        0.0, np.array([1.0, 0.0]), "painted") == 0.0
    # Nose 0.2 rad left of the perceived lane direction -> +0.2 (steer
    # right pulls the heading back down).
    dev = fsd_drive._endzone_align_yaw_dev(
        0.2, np.array([1.0, 0.0]), "sensor_lane")
    assert dev == pytest.approx(0.2, abs=1e-9)


def test_endzone_align_wraps_at_pi_boundary() -> None:
    # 350 deg heading vs a 10 deg lane bearing is -20 deg, not +340.
    bear = math.radians(10.0)
    dev = fsd_drive._endzone_align_yaw_dev(
        math.radians(350.0), np.array([math.cos(bear), math.sin(bear)]),
        "painted")
    assert dev == pytest.approx(math.radians(-20.0), abs=1e-9)


def test_endzone_align_refuses_map_and_degenerate_directions() -> None:
    # A nav-route / heading fallback must NOT become a steering
    # reference: no perceived lane direction -> None -> hold the brake.
    d = np.array([1.0, 0.0])
    for src in ("route", "none", "", None):
        assert fsd_drive._endzone_align_yaw_dev(0.3, d, src) is None, src
    for bad in (None, np.array([0.0, 0.0]), np.array([np.nan, 0.0]),
                np.array([1.0])):
        assert fsd_drive._endzone_align_yaw_dev(0.3, bad, "painted") is None


# --- _endzone_travel_direction -----------------------------------------
def test_endzone_direction_prefers_perception_over_route() -> None:
    d, src = fsd_drive._endzone_travel_direction(
        0.0, painted=(1.0, 0.0), sensor=(0.0, 1.0),
        route_tangent=(0.0, -1.0))
    assert src == "painted"
    assert d == pytest.approx([1.0, 0.0])
    d, src = fsd_drive._endzone_travel_direction(
        0.0, sensor=(0.0, 1.0), route_tangent=(0.0, -1.0))
    assert src == "sensor_lane"
    assert d == pytest.approx([0.0, 1.0])


def test_endzone_direction_strict_never_uses_route_tangent() -> None:
    # Route tangent 90 deg off the ego heading must NOT steer the stop
    # ray: strict FSD holds the current heading instead (the legal
    # no-perception degradation).
    d, src = fsd_drive._endzone_travel_direction(
        0.0, route_tangent=(0.0, -1.0), strict=True)
    assert src == "none"
    assert d == pytest.approx([1.0, 0.0])


def test_endzone_direction_legacy_route_fallback_kept() -> None:
    d, src = fsd_drive._endzone_travel_direction(
        0.0, route_tangent=(0.0, 2.0), strict=False)
    assert src == "route"
    assert d == pytest.approx([0.0, 1.0])


def test_endzone_direction_normalises_and_rejects_degenerate() -> None:
    d, src = fsd_drive._endzone_travel_direction(0.0, painted=(3.0, 0.0))
    assert src == "painted"
    assert float(np.hypot(float(d[0]), float(d[1]))) == pytest.approx(1.0)
    for bad in (None, (0.0, 0.0), (float("nan"), 0.0), (1.0,)):
        _, src = fsd_drive._endzone_travel_direction(
            0.5, painted=bad, strict=True)
        assert src == "none"
# --- _path_curvature_ff ------------------------------------------------
def test_ff_zero_on_straight_path() -> None:
    path = np.column_stack([np.linspace(0, 30, 61), np.zeros(61)])
    ff = fsd_drive._path_curvature_ff(path, np.array([0.0, 0.0, 0.0]), 0.0)
    assert ff == 0.0


def test_ff_left_curve_gives_negative_input() -> None:
    # left-bending arc: heading rotates from 0 toward +90 deg
    t = np.linspace(0.0, 1.6, 80)
    r = 10.0
    path = np.column_stack([r * np.sin(t), r - r * np.cos(t)])
    ff = fsd_drive._path_curvature_ff(
        path, np.array([0.0, 0.0, 0.0]), 0.0)
    assert ff < 0.0                      # left curve -> negative input
    assert abs(ff) <= 0.40 + 1e-9        # clamped at max_ff


def test_ff_short_path_zero() -> None:
    path = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.1]])
    assert fsd_drive._path_curvature_ff(
        path, np.array([0.0, 0.0, 0.0]), 0.0) == 0.0


def test_snapshot_age_uses_required_semantic_not_optional_object_or_range():
    out = SimpleNamespace(
        frame=np.zeros((4, 4, 3), dtype=np.uint8),
        head_outputs={"semantic": object()},
        meta={"head_age_s": {"semantic": 0.2, "object": 1.8},
              "range_age_s": 1.5})
    assert fsd_drive._sensor_snapshot_age(out) == pytest.approx(0.2)


def test_snapshot_age_missing_semantic_is_infinite_even_with_optional_heads():
    out = SimpleNamespace(
        frame=np.zeros((4, 4, 3), dtype=np.uint8),
        head_outputs={"object": object()},
        meta={"head_age_s": {"object": 0.1}, "range_age_s": 0.1})
    assert math.isinf(fsd_drive._sensor_snapshot_age(out))


def test_snapshot_age_no_sensor_is_infinite():
    out = SimpleNamespace(frame=None, head_outputs={}, meta={})
    assert math.isinf(fsd_drive._sensor_snapshot_age(out))


def test_snapshot_age_prefers_canonical_snapshot():
    snapshot = PerceptionSnapshot(
        captured_at=0.0, tick_id=4,
        pos=np.array([0.0, 0.0, 0.0]), heading=0.0,
        bev=np.zeros((4, 4)), head_age_s={"semantic": 1.3},
        range_age_s=0.2, bev_age_s=0.1)
    out = SimpleNamespace(
        frame=np.zeros((4, 4, 3), dtype=np.uint8),
        head_outputs={"semantic": object()},
        snapshot=snapshot,
        meta={"head_age_s": {"semantic": 0.0},
              "range_age_s": 0.0, "bev_age_s": 0.0})
    assert fsd_drive._sensor_snapshot_age(out) == pytest.approx(1.3)


def test_sensor_lane_is_centered_requires_strict_sensor_reference():
    out = SimpleNamespace(
        meta={"lane_src_sel": "sensor"},
        lane_paired=True,
        lane_ref=np.array([[0.0, 0.0], [4.0, 0.0], [8.0, 0.0]]),
        lane_left=_line(0.0, 2.5, 20.0, 2.5),
        lane_right=_line(0.0, -2.5, 20.0, -2.5))
    assert fsd_drive._sensor_lane_is_centered(
        out, np.array([0.0, 0.0, 0.0]), 0.0)

    out.meta["lane_src_sel"] = "map"
    assert not fsd_drive._sensor_lane_is_centered(
        out, np.array([0.0, 0.0, 0.0]), 0.0)


def test_sensor_lane_is_centered_rejects_far_reference():
    out = SimpleNamespace(
        meta={"lane_src_sel": "sensor"},
        lane_paired=True,
        lane_ref=np.array([[5.0, 0.0], [9.0, 0.0], [13.0, 0.0]]),
        lane_left=_line(0.0, 2.5, 20.0, 2.5),
        lane_right=_line(0.0, -2.5, 20.0, -2.5))
    assert not fsd_drive._sensor_lane_is_centered(
        out, np.array([0.0, 0.0, 0.0]), 0.0)


def test_sensor_lane_is_centered_rejects_a_yawed_pose():
    """Standing in the lane but yawed is NOT "centered".

    A 2.2 x 0.9 m footprint rotated against the lane puts a corner over
    the boundary without the car ever driving there (live east_coast
    2026-09-18: the pit pose passed the position-only check, the
    alignment teleport was skipped, and the body-cross gate fired 5 s
    later).  The pose must point along the lane.
    """
    out = SimpleNamespace(
        meta={"lane_src_sel": "sensor"},
        lane_paired=True,
        lane_ref=np.array([[0.0, 0.0], [4.0, 0.0], [8.0, 0.0]]),
        lane_left=_line(0.0, 2.5, 20.0, 2.5),
        lane_right=_line(0.0, -2.5, 20.0, -2.5))
    pos = np.array([0.0, 0.0, 0.0])
    assert fsd_drive._sensor_lane_is_centered(out, pos, 0.0)
    assert fsd_drive._sensor_lane_is_centered(out, pos, math.radians(5.0))
    # a car lying across the lane must not pass the placement check
    assert not fsd_drive._sensor_lane_is_centered(out, pos,
                                                  math.radians(90.0))
    assert not fsd_drive._sensor_lane_is_centered(out, pos,
                                                  math.radians(180.0))
    # ...nor one yawed well past the tolerance
    assert not fsd_drive._sensor_lane_is_centered(out, pos,
                                                  math.radians(30.0))


def test_snapshot_age_canonical_ignores_optional_heads_and_range():
    snapshot = PerceptionSnapshot(
        captured_at=0.0, tick_id=6,
        pos=np.array([0.0, 0.0, 0.0]), heading=0.0,
        bev=np.zeros((4, 4)),
        head_age_s={"semantic": 0.2, "object": 1.8},
        range_age_s=1.5, bev_age_s=0.1)
    out = SimpleNamespace(
        frame=np.zeros((4, 4, 3), dtype=np.uint8),
        head_outputs={"semantic": object()}, snapshot=snapshot)
    assert fsd_drive._sensor_snapshot_age(out) == pytest.approx(0.2)


def test_snapshot_age_invalid_canonical_snapshot_is_infinite():
    snapshot = PerceptionSnapshot(
        captured_at=0.0, tick_id=5,
        pos=np.array([0.0, 0.0, 0.0]), heading=0.0)
    out = SimpleNamespace(snapshot=snapshot, meta={})
    assert math.isinf(fsd_drive._sensor_snapshot_age(out))


# --- _painted_line_lat -------------------------------------------------
def _tick_with_marks(world):
    marks = [SimpleNamespace(world=np.asarray(world, dtype=float))]
    sem = SimpleNamespace(masks={"line": np.zeros((4, 4), dtype=bool)})
    return SimpleNamespace(
        frame=np.zeros((4, 4, 3), dtype=np.uint8),
        cam=object(),
        head_outputs={"semantic": sem}), marks


def test_painted_line_lat_left_positive() -> None:
    out, marks = _tick_with_marks([[0.0, 2.0, 0.0], [20.0, 2.0, 0.0]])
    lat = fsd_drive._painted_line_lat(
        out, np.array([0.0, 0.0, 0.0]), 0.0, marks=marks)
    assert lat == pytest.approx(2.0, abs=1e-6)   # left = +


def test_painted_line_lat_right_negative() -> None:
    out, marks = _tick_with_marks([[0.0, -1.75, 0.0], [20.0, -1.75, 0.0]])
    lat = fsd_drive._painted_line_lat(
        out, np.array([0.0, 0.0, 0.0]), 0.0, marks=marks)
    assert lat == pytest.approx(-1.75, abs=1e-6)


def test_painted_line_lat_near_window_only() -> None:
    # a far marking segment 40 m left must not drag the mean
    out, marks = _tick_with_marks([
        [0.0, 2.0, 0.0], [20.0, 2.0, 0.0],
        [39.0, 9.0, 0.0], [60.0, 9.0, 0.0]])
    lat = fsd_drive._painted_line_lat(
        out, np.array([0.0, 0.0, 0.0]), 0.0, marks=marks)
    assert lat == pytest.approx(2.0, abs=1e-6)


def test_painted_line_lat_none_cases() -> None:
    assert fsd_drive._painted_line_lat(None, None, 0.0) is None
    out = SimpleNamespace(frame=None, cam=None, head_outputs={})
    assert fsd_drive._painted_line_lat(
        out, np.array([0.0, 0.0, 0.0]), 0.0, marks=[]) is None


# --- _snap_heading ------------------------------------------------------
def test_snap_heading_rejects_graph_diagonal_start() -> None:
    # route: first interpolated step points 250 deg (graph zigzag),
    # then the road runs ~172 deg - the snap must face the ROAD way
    road = np.column_stack([np.linspace(0, 60, 41), np.zeros(41)])
    route = np.vstack([[[0.0, 0.0]],
                       [[-0.8, -1.9]],          # diagonal lead-in (250 deg)
                       road + np.array([1.7, 0.6])])
    h = fsd_drive._snap_heading(route, 0.0, 0.0, math.radians(250.0))
    assert abs(math.degrees(h)) < 30.0          # along the road, not 250


def test_snap_heading_keeps_agreeing_segment() -> None:
    # first segment already runs along the road: keep it
    route = np.column_stack([np.linspace(0, 40, 41), np.zeros(41)])
    h = fsd_drive._snap_heading(route, 0.0, 0.0, 0.0)
    assert abs(math.degrees(h)) < 1e-6


def test_snap_heading_falls_back_without_bearing() -> None:
    # a degenerate route with no measurable forward extent keeps h_seg
    route = np.array([[0.0, 0.0], [0.5, 0.0]])
    assert fsd_drive._snap_heading(route, 0.0, 0.0, 1.23) == 1.23


def test_snap_heading_keeps_the_road_when_the_goal_route_is_a_u_turn() -> None:
    """If both the graph's first segment and near-ahead route bearing
    disagree with the current road heading, never turn the car across its
    lane just to satisfy a backwards goal (2026-09-18 east_coast)."""
    route = np.vstack([
        [[0.0, 0.0]],
        [[-1.0, 0.0]],
        [[-3.0, 3.0]],
        [[-8.0, 3.0]],
    ])
    current = math.radians(-105.0)
    h = fsd_drive._snap_heading(
        route, 0.0, 0.0, math.radians(65.0),
        reference_heading=current)
    assert abs(math.degrees(h) + 105.0) < 1e-6


# --- _in_end_pull_zone --------------------------------------------------
def test_in_end_pull_zone_only_inside_the_zone() -> None:
    start = fsd_drive.END_PULL_START_M
    assert fsd_drive._in_end_pull_zone(start - 0.1)
    assert fsd_drive._in_end_pull_zone(0.0)
    assert not fsd_drive._in_end_pull_zone(start)
    assert not fsd_drive._in_end_pull_zone(start + 5.0)


def test_in_end_pull_zone_handles_missing_and_bad_values() -> None:
    assert fsd_drive._in_end_pull_zone(None) is False
    assert fsd_drive._in_end_pull_zone(float("nan")) is False
    assert fsd_drive._in_end_pull_zone("bad") is False


def test_in_end_pull_zone_respects_custom_start() -> None:
    assert fsd_drive._in_end_pull_zone(7.0, start_m=8.0)
    assert not fsd_drive._in_end_pull_zone(9.0, start_m=8.0)


def test_stuck_timer_sees_a_commanded_stop() -> None:
    """A zero commanded speed with a close obstacle must count as stuck.

    Measured 2026-09-11: plan_speed 0.00 with closest_obs pinned at 1.17 m
    for 164 of 224 town frames, brake 1.00 (so thr == 0) and level=safe.
    The old predicate required thr > 0, so the timer never advanced, the
    bounded reverse escape never armed, and the car sat for 73% of the run.
    """
    from beamng_autopilot.fsd_drive import _counts_as_stuck

    # (a) the original case: throttle held against an obstruction
    assert _counts_as_stuck(has_path=True, force_stop=False, v=0.0,
                            thr=0.5, plan_speed=2.0, near_obs_m=1.0,
                            rem_end=70.0)
    # (b) the new case: commanded stop, parking brake, obstacle in reserve
    assert _counts_as_stuck(has_path=True, force_stop=False, v=0.0,
                            thr=0.0, plan_speed=0.0, near_obs_m=1.17,
                            rem_end=73.9)


def test_stuck_timer_does_not_fire_on_legitimate_waits() -> None:
    from beamng_autopilot.fsd_drive import (
        END_PULL_START_M, _counts_as_stuck)

    def stuck(**kw):
        base = dict(has_path=True, force_stop=False, v=0.0, thr=0.0,
                    plan_speed=0.0, near_obs_m=1.17, rem_end=70.0)
        base.update(kw)
        return _counts_as_stuck(**base)

    # waiting behind a lead vehicle: the obstacle is not in the reserve
    assert not stuck(near_obs_m=6.0)
    # the end-pull stop IS the goal, not a wedge
    assert not stuck(rem_end=END_PULL_START_M - 1.0)
    # an unknown remaining distance is not a goal stop either
    assert stuck(rem_end=None)
    # an emergency stop owns the tick
    assert not stuck(force_stop=True)
    # no live path: the no-path degradation is not this detector's job
    assert not stuck(has_path=False)
    # still moving
    assert not stuck(v=1.2)
    # moving with throttle is the normal case
    assert not stuck(v=1.2, thr=0.4, plan_speed=3.0)


# --- _sensor_lane_is_centered: the paved-boundary placement path -------
def _paved_out(src: str = "paved"):
    """Perception stub shaped like the paved-boundary candidate's tick.

    ``lane_ref`` is anchored AT the ego (that is what the candidate
    publishes), so the placement test can not be a distance-to-polyline
    check; ``lane_left``/``lane_right`` are the un-anchored pavement
    edges the alignment is read from.
    """
    ref = _line(0.0, 0.0, 24.0, 0.0)          # keep-right target line
    return SimpleNamespace(
        meta={"lane_src_sel": src},
        lane_paired=(src == "sensor"),
        lane_ref=ref,
        lane_left=_line(2.0, 3.5, 26.0, 3.5),
        lane_right=_line(2.0, -3.5, 26.0, -3.5),
    )


def test_paved_placement_accepts_an_aligned_car_on_the_pavement():
    out = _paved_out()
    assert fsd_drive._sensor_lane_is_centered(
        out, np.array([5.0, 0.0, 0.0]), 0.0)


def test_paved_placement_rejects_a_yawed_car():
    """A car across the road must not start driving from that pose - the
    reason placement carries a heading gate at all (2026-09-18)."""
    out = _paved_out()
    assert not fsd_drive._sensor_lane_is_centered(
        out, np.array([5.0, 0.0, 0.0]), math.radians(40.0))


def test_paved_placement_needs_the_observed_pavement_edges():
    out = _paved_out()
    out.lane_right = None
    out.lane_left = None
    assert not fsd_drive._sensor_lane_is_centered(
        out, np.array([5.0, 0.0, 0.0]), 0.0)


def test_paved_placement_is_ignored_when_the_source_is_not_perception():
    out = _paved_out(src="map_lane")
    assert not fsd_drive._sensor_lane_is_centered(
        out, np.array([5.0, 0.0, 0.0]), 0.0)


def _lane_out_with_ref(src: str = "sensor", half_m: float = 2.5):
    """Sensor-lane tick stub: reference centred on the car, boundaries at
    +-half_m, so the placement predicate can be probed directly."""
    ref = _line(0.0, 0.0, 40.0, 0.0)
    return SimpleNamespace(
        meta={"lane_src_sel": src},
        lane_paired=(src == "sensor"),
        lane_ref=ref,
        lane_left=_line(0.0, half_m, 40.0, half_m),
        lane_right=_line(0.0, -half_m, 40.0, -half_m),
    )


def test_placement_accepts_a_centred_lane_with_clearance():
    out = _lane_out_with_ref(half_m=2.5)
    assert fsd_drive._sensor_lane_is_centered(
        out, np.array([5.0, 0.0, 0.0]), 0.0)


def test_placement_rejects_a_lane_with_the_body_at_the_boundary():
    """A lane only 1.05 m away from the centre leaves the 0.9 m half-body
    0.15 m of clearance - inside by less than PLACEMENT_BODY_CLEARANCE_M,
    which is the pose that froze the 2026-09-18 fine-tuned arm."""
    out = _lane_out_with_ref(half_m=1.05)
    assert not fsd_drive._sensor_lane_is_centered(
        out, np.array([5.0, 0.0, 0.0]), 0.0)


def test_placement_rejects_a_boundary_on_the_wrong_side():
    """A car spawned LEFT of the centre paint (teleport lands on the road
    node) has the published left boundary 1.4 m to its RIGHT.  The
    re-anchored lane centre makes the distance test vacuous and the paint
    fragment starts 5 m ahead, so only the boundary SIDE catches it -
    otherwise every forward path crosses the paint and the run stalls in
    planned-body-cross stops (base_speed3 t=2.3-7.2, 2026-09-19)."""
    out = _lane_out_with_ref(half_m=2.5)
    # move the "left" boundary to the car's RIGHT side
    out.lane_left = _line(2.0, -1.44, 26.0, -1.44)
    assert not fsd_drive._sensor_lane_is_centered(
        out, np.array([5.0, 0.0, 0.0]), 0.0)
    # and a right boundary on the wrong (left) side is rejected too
    out2 = _lane_out_with_ref(half_m=2.5)
    out2.lane_right = _line(2.0, 1.44, 26.0, 1.44)
    assert not fsd_drive._sensor_lane_is_centered(
        out2, np.array([5.0, 0.0, 0.0]), 0.0)
    # a correctly sided pair still passes
    out3 = _lane_out_with_ref(half_m=2.5)
    assert fsd_drive._sensor_lane_is_centered(
        out3, np.array([5.0, 0.0, 0.0]), 0.0)


# --- _needs_hard_pedal: the no-path emergency brake --------------------
def test_hard_pedal_bypasses_the_ramp_when_no_path_remains():
    """A no-path tick commands brake 1.0 but used to flow through the
    pedal ramp; at 1.9 m/s the coast-down measured 2.8 m and buried the
    car in the dirt past the pavement (east_coast 2026-09-19)."""
    assert fsd_drive._needs_hard_pedal(
        has_path=False, force_stop=False, stuck=False, climb=False,
        reverse_active=False, reversing=False, rem_end=None)
    # a normal driving tick with a path keeps the ramp
    assert not fsd_drive._needs_hard_pedal(
        has_path=True, force_stop=False, stuck=False, climb=False,
        reverse_active=False, reversing=False, rem_end=None)
    # the original emergency set still bypasses
    assert fsd_drive._needs_hard_pedal(
        has_path=True, force_stop=True, stuck=False, climb=False,
        reverse_active=False, reversing=False, rem_end=None)
    assert fsd_drive._needs_hard_pedal(
        has_path=True, force_stop=False, stuck=False, climb=False,
        reverse_active=False, reversing=False, rem_end=1.0)


def test_stuck_timer_ignores_brake_release_pedal_overlap() -> None:
    """When rate_limit_pedal is still releasing brake (brk > 0.05), thr > 0
    is a launch pedal overlap, not a stuck spin (gridmap_plain_drive fix)."""
    assert not fsd_drive._counts_as_stuck(
        has_path=True, force_stop=False, v=0.0, thr=0.25, brk=0.60,
        plan_speed=2.8, near_obs_m=999.0, rem_end=None)
    assert fsd_drive._counts_as_stuck(
        has_path=True, force_stop=False, v=0.0, thr=0.25, brk=0.0,
        plan_speed=2.8, near_obs_m=999.0, rem_end=None)


def test_climb_clearance_ok_accepts_infinite_clearance() -> None:
    """path_grid_clearance_m returns +inf on an obstacle-free road; climb
    must treat +inf as clear (> 3.0) rather than rejecting via isfinite."""
    assert fsd_drive._climb_clearance_ok(float("inf"))
    assert fsd_drive._climb_clearance_ok(8.5)
    assert not fsd_drive._climb_clearance_ok(2.5)
    assert not fsd_drive._climb_clearance_ok(float("nan"))



def test_stuck_detector_receives_last_applied_brake() -> None:
    """The stuck filter must see the brake actually in force (prev_brk).

    The raw controller brake is 0 whenever target > v, so passing it made
    ``brk <= 0.05`` always true and the brake-release overlap filter a
    no-op (2026-11-05 review).
    """
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "beamng_autopilot"
           / "fsd_drive.py").read_text("utf-8")
    assert "brk=prev_brk" in src
    assert "_log_drive" not in src


def test_scenario_road_reference_follows_scene_centreline(tmp_path):
    import json
    import numpy as np
    scene = {"scene": {"mid": [40.0, -612.0, 100.0],
                       "dir": [-1.0, 0.0, 0.0]}}
    p = tmp_path / "scene.json"
    p.write_text(json.dumps(scene), encoding="utf-8")
    ref = fsd_drive._scenario_road_reference(
        str(p), np.array([40.0, -610.9, 100.1]))
    assert ref is not None and len(ref) >= 4
    assert np.allclose(ref[:, 1], -612.0)      # 道路中线，不是自车线
    assert ref[0, 0] > ref[-1, 0]              # 沿场景 dir（-x）向前


def test_scenario_road_reference_degenerate_and_missing(tmp_path):
    import json
    import numpy as np
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"scene": {"mid": [0, 0, 0],
                                         "dir": [0, 0, 0]}}), encoding="utf-8")
    assert fsd_drive._scenario_road_reference(
        str(bad), np.array([0.0, 0.0])) is None
    assert fsd_drive._scenario_road_reference(
        str(tmp_path / "missing.json"), np.array([0.0, 0.0])) is None


# --- strict scenario-reference wiring (TRANSITION 2026-11-07 §6.3) ------
class _RouteConn:
    class _State:
        pos = np.array([0.0, 0.0, 0.0])

    def get_state(self):
        return self._State()

    def read_navigation_route(self):
        return None


def test_strict_scenario_build_failure_aborts_route_build():
    args = SimpleNamespace(goal=None, traffic=0, scenario_json="s.json",
                           strict=True, lane_mode="sensor")
    session = fsd_drive.FSDriveSession(args)
    with pytest.raises(fsd_drive.ScenarioReferenceError):
        session._build_route(_RouteConn(), scenario_ready=False)


def test_non_strict_scenario_build_failure_keeps_old_fallback():
    args = SimpleNamespace(goal=None, traffic=0, scenario_json="s.json",
                           strict=False, lane_mode="map")
    session = fsd_drive.FSDriveSession(args)
    assert session._build_route(
        _RouteConn(), scenario_ready=False) == (None, None, None, None)


def test_scenario_setup_reports_failed_build(tmp_path):
    args = SimpleNamespace(
        scenario_json=str(tmp_path / "missing.json"), map=None,
        tod=None, weather_preset=None, teleport=None,
        mat_white=None, mat_yellow=None, mat_pave=None, mat_gravel=None)
    record: dict = {}
    ok = fsd_drive.FSDriveSession(args)._setup_scenario_and_env(
        None, args, record)
    assert ok is False
    assert record["scenario"]["loaded"] is False
    assert record["scenario"]["error"]


class _EnvConn:
    """Minimal BeamNG connection for the TOD/weather readback record."""

    class _Env:
        def set_weather_preset(self, name):
            self.weather = name

        def set_tod(self, tod):
            self.tod = tod

        def get_tod(self):
            return {"timeStr": "12:00:01"}

    class _Control:
        def __init__(self, weather):
            self.weather = weather

        def queue_lua_command(self, *a, **k):
            if self.weather == "raise":
                raise RuntimeError("weather state unavailable")
            return self.weather

    def __init__(self, weather="rainy"):
        self.bng = SimpleNamespace(env=self._Env(),
                                   control=self._Control(weather))


def _env_args(wx="rainy"):
    return SimpleNamespace(
        scenario_json=None, map=None, tod="12:00", weather_preset=wx,
        teleport=None, mat_white=None, mat_yellow=None, mat_pave=None,
        mat_gravel=None)


def test_environment_record_carries_weather_readback(monkeypatch):
    """§6.4: 天气读回必须来自引擎侧状态，而不是请求回声。"""
    monkeypatch.setattr(fsd_drive.time, "sleep", lambda _s: None)
    args = _env_args()
    record: dict = {}
    fsd_drive.FSDriveSession(args)._setup_scenario_and_env(
        _EnvConn("rainy"), args, record)
    env = record["environment"]
    assert env["tod"] == "12:00" and env["tod_after"] == "12:00:01"
    assert env["weather_preset"] == "rainy"
    assert env["weather_after"] == "rainy"
    assert env["weather_readback_ok"] is True


def test_environment_record_weather_readback_failure_is_none(monkeypatch):
    """读回失败记 None（评分侧 fail-closed），不把请求回声伪装成读回。"""
    monkeypatch.setattr(fsd_drive.time, "sleep", lambda _s: None)
    args = _env_args()
    record: dict = {}
    fsd_drive.FSDriveSession(args)._setup_scenario_and_env(
        _EnvConn("raise"), args, record)
    assert record["environment"]["weather_after"] is None
    assert record["environment"]["weather_readback_ok"] is False


def test_environment_record_clear_nil_is_checked(monkeypatch):
    """clear 的引擎状态是 nil：查询成功但无预设，仍算有效读回。"""
    monkeypatch.setattr(fsd_drive.time, "sleep", lambda _s: None)
    args = _env_args(wx="")
    record: dict = {}
    fsd_drive.FSDriveSession(args)._setup_scenario_and_env(
        _EnvConn(None), args, record)
    env = record["environment"]
    assert env["weather_after"] is None
    assert env["weather_readback_ok"] is True


# --- _no_route_crawl_cap_mps -------------------------------------------
def test_no_route_guard_caps_only_when_there_is_no_reference_at_all():
    """无参考线才爬行；有场景参考线时不设限。

    守卫的原始意图是"完全没有先验时别巡航上草地"。旧实现只看
    ``nav_route``，而 ``--scenario-json`` 路径**故意**不设它（避免 snap
    把车从车道中心拉走），改由 ``nav_route_ref`` 提供 60 点场景参考。
    旧判据于是把这个有感知、有参考的运行压到 1.0 m/s —— 阶段 10 闭环
    全程 40 s 卡在 1.5 m/s 就是这个原因（2026-11-25 实测
    ``target=1.0`` + 0.45 m/s 死区 => ``thr=0.000 brk=0.078``）。
    """
    cap = fsd_drive._no_route_crawl_cap_mps
    route = np.column_stack([np.linspace(0, 20, 11), np.zeros(11)])

    # 两者都没有 -> 爬行
    assert cap(None, None) == fsd_drive.NO_ROUTE_CRAWL_MPS
    # 只有场景参考线（scenario-json 路径的形状）-> 不设限
    assert cap(None, route) == float("inf")
    # 只有 nav route -> 不设限
    assert cap(route, None) == float("inf")
    # 都有 -> 不设限
    assert cap(route, route) == float("inf")


def test_no_route_guard_treats_degenerate_references_as_missing():
    """空/单点参考线不算参考线：``local_route`` 同样建不出可用窗口。"""
    cap = fsd_drive._no_route_crawl_cap_mps
    assert cap(np.zeros((0, 2)), None) == fsd_drive.NO_ROUTE_CRAWL_MPS
    assert cap(None, np.zeros((1, 2))) == fsd_drive.NO_ROUTE_CRAWL_MPS
    assert cap(np.zeros((1, 2)), np.zeros((0, 2))) == fsd_drive.NO_ROUTE_CRAWL_MPS


def test_the_stage10_crawl_is_reproducible_from_the_cap() -> None:
    """回归锁：1.0 m/s 上限 + deadband/hyst 足以复现实测的油门/刹车。

    这是把"根因"钉住的证据测试，不是行为规定：只要 ``target=1.0`` 且
    v≈1.5，SpeedController 就必须给出 ``thr≈0`` 和 ``brk≈0.075`` ——
    与阶段 10 日志的 ``thr=0.000 brk=0.074..0.083`` 一致。若哪天常量改了
    导致这条不再成立，说明爬行机理已变，必须重新归因。
    """
    from beamng_autopilot.control.speed import SpeedController

    ctrl = SpeedController(deadband=fsd_drive.SPEED_DEADBAND_MPS,
                           hyst_mps=fsd_drive.SPEED_HYST_MPS)
    for _ in range(40):                      # settle into the band
        thr, brk = ctrl.update(1.0, 1.5, dt=0.25)
    assert thr < 0.01, f"target=1.0 v=1.5 应无油门，实得 {thr:.3f}"
    assert 0.05 < brk < 0.10, f"实测刹车 0.074..0.083，实得 {brk:.3f}"


# --- stage 33: the lateral-error cap's drive-loop glue ---------------------
#
# Every test below builds a NEW dict per tick.  ``FSDStack.tick()`` returns a
# fresh ``FSDTick`` whose ``meta`` is empty (fsd_stack.py:638/:1695), so
# anything a test carries in a reused dict does not survive on the car.  The
# first version of these tests reused one dict and hid exactly that bug: the
# rate term was dead code in the drive loop while the tests stayed green.

def _tick(ref_lat_m=None):
    """One tick's ``out.meta``, as ``FSDStack.tick()`` really builds it."""
    return {} if ref_lat_m is None else {"ref_lat_m": ref_lat_m}


def test_lat_err_cap_step_returns_no_cap_without_a_measurement():
    """No ``ref_lat_m`` published -> an infinite cap, never a guess."""
    from beamng_autopilot.fsd_drive import _lat_err_cap_step
    from beamng_autopilot.planning.longitudinal import LongitudinalPlanner
    meta = _tick()
    cap = _lat_err_cap_step(meta, 100.0, 5.0, LongitudinalPlanner())
    assert float(cap) == float("inf")
    assert cap.who == "lat_err"
    assert meta["lat_err_cap"] is None


def test_lat_err_cap_step_caps_on_a_measured_departure():
    """r1 i=15's reading: -1.408 m at 6.02 m/s must produce a real cap."""
    from beamng_autopilot.fsd_drive import _lat_err_cap_step
    from beamng_autopilot.planning.longitudinal import LongitudinalPlanner
    meta = _tick(-1.408)
    cap = _lat_err_cap_step(meta, 100.0, 6.02, LongitudinalPlanner())
    assert float(cap) < 6.02
    assert meta["lat_err_cap"] == round(float(cap), 3)


def test_lat_err_cap_step_forms_the_rate_across_two_ticks():
    """The second tick knows where the reference came from, so it caps harder.

    This is the regression test for the state-location bug: the state must
    live on the PLANNER, because each tick's ``meta`` is thrown away.
    """
    from beamng_autopilot.fsd_drive import _lat_err_cap_step
    from beamng_autopilot.planning.longitudinal import LongitudinalPlanner
    planner = LongitudinalPlanner()
    first = _lat_err_cap_step(_tick(-0.2), 100.0, 6.0, planner)
    second = _lat_err_cap_step(_tick(-1.408), 100.5, 6.0, planner)
    assert float(first) == float("inf"), "a healthy 0.2 m reading must not cap"
    assert float(second) < 6.0


def test_lat_err_cap_step_clears_the_rate_across_a_perception_gap():
    """A stale pair must not fabricate a rate over a missing frame."""
    from beamng_autopilot.fsd_drive import _lat_err_cap_step
    from beamng_autopilot.planning.longitudinal import LongitudinalPlanner
    planner = LongitudinalPlanner()
    _lat_err_cap_step(_tick(-0.9), 100.0, 5.0, planner)
    cap = _lat_err_cap_step(_tick(), 100.5, 5.0, planner)
    assert float(cap) == float("inf")
    assert getattr(planner, "_lat_err_prev_m", "unset") is None
    assert getattr(planner, "_lat_err_prev_t", "unset") is None
    # and the NEXT measured frame starts a fresh pair rather than diffing
    # against the pre-gap value
    cap2 = _lat_err_cap_step(_tick(-0.4), 101.0, 5.0, planner)
    assert float(cap2) == float("inf")


def test_lat_err_cap_step_can_cap_on_rate_alone():
    """Inside the deadband, a fast-sliding reference must still cap.

    The earlier rate tests all moved far enough that the MAGNITUDE term
    fired on its own, so a mutation dropping the rate survived.  Keep the
    error small (0.20 m) and move it fast (0.20 m in 0.1 s = 2 m/s).
    """
    from beamng_autopilot.fsd_drive import _lat_err_cap_step
    from beamng_autopilot.planning.longitudinal import (
        LAT_ERR_DEADBAND_M, LongitudinalPlanner)
    assert 0.20 < LAT_ERR_DEADBAND_M
    planner = LongitudinalPlanner()
    first = _lat_err_cap_step(_tick(0.0), 100.0, 6.0, planner)
    assert float(first) == float("inf")
    second = _lat_err_cap_step(_tick(0.20), 100.1, 6.0, planner)
    assert float(second) < 6.0, (
        "a 2 m/s lateral slide inside the deadband must still cap; without "
        "it the rate term is doing no work at the drive-loop level")


def test_lat_err_cap_step_state_survives_a_fresh_meta_dict():
    """Direct guard on the bug: a discarded ``meta`` must not lose the rate.

    Paint the failure mode rather than the fix - two ticks whose dicts are
    both empty after the call must still form a rate on the planner.
    """
    from beamng_autopilot.fsd_drive import _lat_err_cap_step
    from beamng_autopilot.planning.longitudinal import LongitudinalPlanner
    planner = LongitudinalPlanner()
    a, b = _tick(0.0), _tick(0.20)
    _lat_err_cap_step(a, 100.0, 6.0, planner)
    cap = _lat_err_cap_step(b, 100.1, 6.0, planner)
    assert float(cap) < 6.0
    assert "_lat_err_prev_m" not in a and "_lat_err_prev_m" not in b, (
        "the cross-tick state must not ride in the per-tick telemetry dict")


def test_pp_alpha_is_wrapped_into_plus_minus_180():
    """s34_live_r3 i=19: the target was 6.5 deg to the RIGHT of the car.

    The raw ``atan2(dy,dx) - heading`` recorded it as -353.4, which reads as a
    353-degree error and sent one debugging round chasing "integral
    saturation" that did not exist (T16_STAGE34_STEER_AUDIT_20261201).
    """
    from beamng_autopilot.fsd_drive import _pp_alpha_deg

    pos = [-182.999, 924.729]
    heading = 3.0352
    tgt = [-187.99, 924.69]
    got = _pp_alpha_deg(tgt, pos, heading)
    assert got == pytest.approx(6.5, abs=0.15), (
        f"a target 5 m ahead and slightly right must read ~+6.5 deg, got {got}")
    assert -180.0 <= got <= 180.0

    # the same geometry on the other side must wrap the other way
    left = _pp_alpha_deg([-177.99, 924.69], pos, heading)
    assert -180.0 <= left <= 180.0
    assert left < 0.0

    # exact geometry: heading 0 along +x, target straight ahead -> 0 deg
    assert _pp_alpha_deg([5.0, 0.0], [0.0, 0.0], 0.0) == pytest.approx(0.0)
    # straight behind -> -180, per the repo-wide (x+180)%360-180 convention
    assert _pp_alpha_deg([-5.0, 0.0], [0.0, 0.0], 0.0) == pytest.approx(-180.0)
    assert _pp_alpha_deg([0.0, 5.0], [0.0, 0.0], 0.0) == pytest.approx(90.0)
    assert _pp_alpha_deg([0.0, -5.0], [0.0, 0.0], 0.0) == pytest.approx(-90.0)


# --- the drive-loop lateral cap must not pin the target (s35) -------------
# `_lat_err_cap_step` reads the drive loop's lateral speed ceiling.  It used
# to equal the current speed on every capped frame - measured 36/37/45 of
# the capped frames on s35 runs r1/r2/r3, with the loop's own `target`
# pinned by it on 29/34/36 frames - so a car that had slowed for ANY reason
# could never accelerate again while 0.45 m+ of lateral error remained.

_S35_PINNED = (
    # run, frame, speed_mps, ref_lat_m  (telemetry, logs/stage16)
    ("s35 r1 i=6", 0.281, -0.456),
    ("s35 r1 i=7", 0.046, -0.755),
    ("s35 r1 i=8", 0.030, -0.670),
    ("s35 r2 i=41", 0.001, -0.939),
    ("s35 r2 i=43", 0.011, -0.935),
    ("s35 r2 i=53", 0.028, 0.836),
    ("s35 r3 i=9", 1.876, -1.055),
)


def test_lat_err_cap_step_does_not_pin_the_target_at_the_current_speed():
    """Every recorded self-lock frame must publish a real ceiling now."""
    from beamng_autopilot.fsd_drive import _lat_err_cap_step
    from beamng_autopilot.planning.longitudinal import LongitudinalPlanner
    for name, speed, err in _S35_PINNED:
        planner = LongitudinalPlanner()
        cap = _lat_err_cap_step(_tick(err), 100.0, speed, planner)
        assert float(cap) > speed + 1e-6, (
            f"{name}: cap {float(cap):.4f} still pinned at the current "
            f"speed {speed} - the drive loop would refuse to accelerate")
        # and it is the real ceiling: the error is outside the 0.45 m
        # deadband, so the term must not be UNRESTRICTING either
        assert math.isfinite(float(cap))


def test_lat_err_cap_step_still_commands_a_real_slow_down():
    """The other direction must not regress: a genuine cap still caps."""
    from beamng_autopilot.fsd_drive import _lat_err_cap_step
    from beamng_autopilot.planning.longitudinal import (
        LAT_ERR_MAX_REMOVAL_MPS, LongitudinalPlanner)
    planner = LongitudinalPlanner()
    # 8.0 m/s with a 1.408 m error and a 2.05 m/s closing rate: the model
    # gives 2.5 m/s, and max_removal_mps bounds the single-frame drop.
    cap = _lat_err_cap_step(_tick(-1.408), 100.0, 8.0, planner)
    assert float(cap) < 8.0
    assert float(cap) >= 8.0 - LAT_ERR_MAX_REMOVAL_MPS - 1e-9, (
        f"one bad sample braked {8.0 - float(cap):.2f} m/s in one tick")


def test_lat_err_cap_step_keeps_the_removal_bound_on_a_wild_sample():
    """A 6 m error at 8 m/s must not command a full brake via the clamp."""
    from beamng_autopilot.fsd_drive import _lat_err_cap_step
    from beamng_autopilot.planning.longitudinal import (
        LAT_ERR_MAX_REMOVAL_MPS, LongitudinalPlanner)
    planner = LongitudinalPlanner()
    cap = _lat_err_cap_step(_tick(-6.0), 100.0, 8.0, planner)
    assert float(cap) >= 8.0 - LAT_ERR_MAX_REMOVAL_MPS - 1e-9, (
        f"removal bound broken: {8.0 - float(cap):.2f} m/s in one tick")


def _s36_i13_path() -> np.ndarray:
    """The real control_path recorded on s36_live_r1 i=13 (ego frame).

    First step 4.29 m, then 0.70/1.40/1.87/0.72 m.  The planner leaves a
    gap between the ego and its uniform grid, and that gap alone made
    ``_path_curvature_ff`` saturate.
    """
    return np.array([
        [0.00, 0.00], [4.29, -0.71], [4.99, -0.59],
        [6.39, -0.43], [8.26, -0.17], [8.98, 0.10]])


def test_ff_does_not_read_a_sampling_gap_as_curvature() -> None:
    """A hole between the ego and the path grid must not become steering.

    On s36_live_r1 i=13 the recorded ``ff_steer`` was -0.400 (saturated
    hard left) while ``ref_lat = -0.299`` asked for a slight RIGHT: the
    car was steered onto the centre line.  Recomputing the SAME recorded
    path with the gap excluded drops it to -0.270, and the gap-free
    section carries no road bend at all - the path only re-centres.
    """
    path = _s36_i13_path()
    ff = fsd_drive._path_curvature_ff(
        path, np.array([0.0, 0.0, 0.0]), 0.0)
    assert abs(ff) < 0.40 - 1e-9, "a 4.3 m sampling gap must not saturate ff"


def test_ff_still_saturates_a_real_tight_bend() -> None:
    """The gap guard must not blunt a genuine hairpin.

    Same near/horizon windows, points 1.5 m apart: an R=10 m arc still
    reaches the -0.400 clamp, so the guard only skips holes.
    """
    t = np.linspace(0.0, 1.2, 40)
    r = 10.0
    path = np.column_stack([r * np.sin(t), r - r * np.cos(t)])
    ff = fsd_drive._path_curvature_ff(
        path, np.array([0.0, 0.0, 0.0]), 0.0)
    assert ff < -0.20, f"a real R=10 m bend must still command a turn, got {ff}"


def test_ff_ignores_the_gap_on_an_otherwise_straight_path() -> None:
    """Straight grid behind a long first step: no fake curvature at all."""
    rest = np.column_stack([np.linspace(6.0, 30.0, 17), np.zeros(17)])
    path = np.vstack([[0.0, 0.0], rest])
    ff = fsd_drive._path_curvature_ff(
        path, np.array([0.0, 0.0, 0.0]), 0.0)
    assert abs(ff) < 1e-9


def test_semantic_label_is_none_without_road_evidence():
    """无路面证据 -> 不产标签（否则整帧被标成背景）。"""
    sem = SimpleNamespace(
        masks={"road": np.zeros((6, 8), bool),
               "line": np.zeros((6, 8), bool)},
        meta={"road_mask_valid": False})
    frame = np.zeros((6, 8, 3), np.uint8)
    assert fsd_drive._semantic_label_from_outputs(sem, frame) is None


def test_semantic_label_still_built_for_a_measured_empty_road():
    """健康模型的空路面是一次测量，标签照old样生成（全 0 背景）。"""
    sem = SimpleNamespace(
        masks={"road": np.zeros((6, 8), bool),
               "line": np.zeros((6, 8), bool)},
        meta={"road_mask_valid": True})
    frame = np.zeros((6, 8, 3), np.uint8)
    lab = fsd_drive._semantic_label_from_outputs(sem, frame)
    assert lab is not None and lab.shape == (6, 8)


def test_semantic_label_marks_road_and_line():
    road = np.zeros((6, 8), bool)
    road[2:4] = True
    line = np.zeros((6, 8), bool)
    line[2, :] = True
    sem = SimpleNamespace(masks={"road": road, "line": line},
                          meta={"road_mask_valid": True})
    lab = fsd_drive._semantic_label_from_outputs(
        sem, np.zeros((6, 8, 3), np.uint8))
    assert lab[3, 0] == 1 and lab[2, 0] == 2


def test_semantic_label_none_without_head_or_frame():
    assert fsd_drive._semantic_label_from_outputs(None, np.zeros((4, 4, 3))) is None
    sem = SimpleNamespace(masks={"road": np.ones((4, 4), bool)}, meta={})
    assert fsd_drive._semantic_label_from_outputs(sem, None) is None


# --- strict-mode segmentation fail-fast (2026-12-03) -------------------
def _strict_args(**kw):
    base = dict(strict=True, lane_mode="sensor", allow_classic_cv=False)
    base.update(kw)
    return SimpleNamespace(**base)


def test_strict_sensor_run_refuses_to_start_without_a_model():
    """strict + sensor + 模型没加载 -> 必须中止。

    历史：Segmenter() 抛 FileNotFoundError 后只打印一行就退回经典 CV，
    六趟实车被当成「模型成绩」分析（T16_SEG_DEPLOY_AUDIT_20261201）。
    现在没有路面证据的 strict 跑不许开。
    """
    status = {"loaded": False, "kind": "classic_cv", "reason": "FileNotFound"}
    assert fsd_drive._segmentation_must_abort(status, _strict_args()) is True


def test_allow_classic_cv_is_the_explicit_diagnostic_escape():
    status = {"loaded": False, "kind": "classic_cv", "reason": "FileNotFound"}
    assert fsd_drive._segmentation_must_abort(
        status, _strict_args(allow_classic_cv=True)) is False


def test_a_loaded_model_never_aborts():
    for kind in ("pinned", "default"):
        assert fsd_drive._segmentation_must_abort(
            {"loaded": True, "kind": kind}, _strict_args()) is False


def test_non_strict_or_map_mode_keeps_the_classic_fallback():
    status = {"loaded": False, "kind": "classic_cv", "reason": "x"}
    assert fsd_drive._segmentation_must_abort(status, _strict_args(strict=False)) is False
    assert fsd_drive._segmentation_must_abort(status, _strict_args(lane_mode="map")) is False


def test_abort_with_park_records_and_stops_the_car():
    class Conn:
        def __init__(self):
            self.calls = []
        def control(self, **kw):
            self.calls.append(("control", kw))
        def step(self, n):
            self.calls.append(("step", n))

    conn = Conn()
    rec: dict = {}
    assert fsd_drive._abort_with_park(conn, rec, exit_code=6,
                               termination="segmentation_model_unavailable",
                               segmentation_error="boom") == 6
    assert rec == {"exit_code": 6,
                   "termination": "segmentation_model_unavailable",
                   "segmentation_error": "boom"}
    assert conn.calls[0][1]["brake"] == 1.0
    assert conn.calls[0][1]["parkingbrake"] == 1.0
    assert conn.calls[1] == ("step", 5)


def test_abort_with_park_survives_a_disconnected_runtime():
    class Dead:
        def control(self, **kw):
            raise OSError("beamng gone")
        def step(self, n):
            raise OSError("beamng gone")

    rec: dict = {}
    assert fsd_drive._abort_with_park(Dead(), rec, exit_code=5,
                               termination="scenario_reference_unavailable") == 5
    assert rec["exit_code"] == 5


# --- controller exclusivity preflight ----------------------------------
def test_exclusivity_preflight_passes_only_a_verified_alone_result():
    gate = fsd_drive.exclusivity_preflight(procs=[])
    assert gate["ok"] is True and gate["status"] == "ok"
    rec: dict = {}
    assert fsd_drive.record_exclusivity_preflight(rec, gate) is None
    assert rec["exclusivity"]["status"] == "ok"


def test_exclusivity_preflight_turns_an_exception_into_unknown():
    import beamng_autopilot.run_manifest as rm

    def boom(**kw):
        raise RuntimeError("cannot read process table")

    old = rm.exclusivity
    rm.exclusivity = boom
    try:
        gate = fsd_drive.exclusivity_preflight()
    finally:
        rm.exclusivity = old
    assert gate["ok"] is False and gate["status"] == "unknown"
    assert "cannot read process table" in gate["reason"]


def test_exclusivity_preflight_refuses_unknown_and_conflict():
    for gate, termination in (
            ({"ok": False, "status": "unknown", "others": [],
              "reason": "psutil missing"}, "exclusivity_unavailable"),
            ({"ok": False, "status": "conflict",
              "others": [{"pid": 42}]}, "exclusivity_conflict")):
        rec: dict = {}
        assert fsd_drive.record_exclusivity_preflight(rec, gate) == 7
        assert rec["exit_code"] == 7
        assert rec["termination"] == termination
        assert rec["exclusivity"] == gate


def _arc(radius: float, t_max: float = 1.2, n: int = 40) -> np.ndarray:
    t = np.linspace(0.0, t_max, n)
    return np.column_stack([radius * np.sin(t), radius - radius * np.cos(t)])


def test_ff_ignores_a_very_gentle_bend() -> None:
    """A bend gentler than the dead band (R = 100 m) gives no feed-forward.

    The perceived lane line is rough: on the live runs its direction changes
    by a median of 3.7 deg between samples 1.5 m apart, which reads as a
    curvature of about 1/23 m on a straight road.  The dead band (1/60 m)
    has to sit above that, so an R = 100 m bend - which is well within it -
    must read as straight.
    """
    ff = fsd_drive._path_curvature_ff(
        _arc(100.0), np.array([0.0, 0.0, 0.0]), 0.0)
    assert ff == 0.0, f"R=100 m 的缓弯不应触发前馈，得到 {ff}"


def test_ff_dead_band_is_what_suppresses_the_gentle_bend() -> None:
    """The same gentle bend DOES bend: without the dead band the term reacts.

    This pins that the zero above comes from the dead band and not from the
    path shape or the measurement window.
    """
    ff = fsd_drive._path_curvature_ff(
        _arc(100.0), np.array([0.0, 0.0, 0.0]), 0.0, min_curvature=0.0)
    assert ff < 0.0, "不带死区的缓弯应给出左转前馈"


@pytest.mark.parametrize("radius", (30.0, 15.0, 10.0))
def test_ff_keeps_a_real_bend_unchanged(radius: float) -> None:
    """The dead band must not alter the term on a real bend.

    R = 30 / 15 / 10 m are all far beyond the 1/60 m band, so the value has
    to be the same with and without it.  The hairpin case above still holds.
    """
    with_band = fsd_drive._path_curvature_ff(
        _arc(radius), np.array([0.0, 0.0, 0.0]), 0.0)
    without = fsd_drive._path_curvature_ff(
        _arc(radius), np.array([0.0, 0.0, 0.0]), 0.0, min_curvature=0.0)
    assert with_band == pytest.approx(without, abs=1e-12), (
        f"半径 {radius:.0f} m 的弯道上前馈不应被死区改变："
        f"{without} -> {with_band}")
    assert with_band < 0.0


def _uneven_arc(radius: float) -> np.ndarray:
    """An arc sampled the way the live path is: a long first step, dense near
    samples, then wider ones.  Direction and length are those of the circle."""
    s = np.concatenate([[0.0, 4.5], 4.5 + 0.5 * np.arange(1, 5),
                        6.5 + 1.5 * np.arange(1, 9)])
    ang = s / radius
    return np.column_stack([radius * np.sin(ang), radius - radius * np.cos(ang)])


def test_ff_does_not_follow_a_kink_in_the_dense_near_samples() -> None:
    """A direction must not be read from two samples 0.5 m apart.

    Near the car the lane line is sampled 0.5 m apart.  Reading the direction
    from the two neighbouring samples there spans about a metre, so one
    sample's error became a direction of its own.  The direction is now read
    over at least 2.5 m, and the kink below is averaged out.
    """
    s = np.concatenate([[0.0, 4.5], 4.5 + 0.5 * np.arange(1, 5),
                        6.5 + 1.5 * np.arange(1, 9)])
    lat = np.zeros_like(s)
    # The window starts at sample 2 and the old direction there ran from
    # sample 1 to sample 3, so it is sample 3 that has to be moved: moving
    # sample 2 (the one in the middle of that span) changed nothing.
    lat[3] = 0.23
    path = np.column_stack([s, lat])
    ff = fsd_drive._path_curvature_ff(
        path, np.array([0.0, 0.0, 0.0]), 0.0)
    assert ff == 0.0, f"近处密集采样里的一个偏移点不应触发前馈，得到 {ff}"


def test_ff_reads_nothing_from_a_window_shorter_than_five_metres() -> None:
    """Three to five samples are not a road shape: too short gives no term.

    Dividing a small turn by two or three metres turned a small kink into a
    full-size steering command on the live runs.
    """
    # ego point, a 2.0 m step, then three samples 1.0 m apart: 4 m of line
    path = np.array([[0.0, 0.0], [2.0, 0.0], [3.0, 0.05],
                     [4.0, 0.15], [5.0, 0.35]])
    ff = fsd_drive._path_curvature_ff(
        path, np.array([0.0, 0.0, 0.0]), 0.0)
    assert ff == 0.0, f"短于 5 m 的窗口不应给出前馈，得到 {ff}"


@pytest.mark.parametrize("radius", (30.0, 15.0, 10.0))
def test_ff_on_a_bend_with_uneven_samples(radius: float) -> None:
    """The curvature of a circle does not depend on how it is sampled.

    The path is sampled unevenly (4.5 m first step, 0.5 m near, 1.5 m after).
    The term has to come out close to the value for the same circle sampled
    evenly, and a hairpin must still saturate.
    """
    even = fsd_drive._path_curvature_ff(
        _arc(radius), np.array([0.0, 0.0, 0.0]), 0.0)
    uneven = fsd_drive._path_curvature_ff(
        _uneven_arc(radius), np.array([0.0, 0.0, 0.0]), 0.0)
    assert uneven == pytest.approx(even, rel=0.06, abs=1e-6), (
        f"半径 {radius:.0f} m：采样不均匀时的前馈 {uneven} 与均匀采样 {even} "
        "相差超过 6%")
    assert uneven < 0.0


def test_ff_hairpin_still_saturates_on_a_full_length_path() -> None:
    """The 5 m window floor must not switch the term off on a real hairpin."""
    assert fsd_drive._path_curvature_ff(
        _arc(10.0), np.array([0.0, 0.0, 0.0]), 0.0) == pytest.approx(-0.40)


def test_ff_on_a_straight_line_with_one_sample_moved() -> None:
    """What one moved sample on a straight line does, pinned as it is.

    Samples 1.5 m apart, the window 1.5-8 m ahead (samples 1 to 7).  A
    sample in the middle of the window does not enter at all.  A sample at
    the very inside end of the window does enter, because the direction there
    is read over 2.5 m and that reaches it: this is the known limit recorded
    in the function's docstring, not something this test approves of.
    """
    pos = np.array([0.0, 0.0, 0.0])
    xs = np.linspace(0.0, 30.0, 21)

    def moved(idx: int, off: float) -> float:
        ys = np.zeros_like(xs)
        ys[idx] = off
        return fsd_drive._path_curvature_ff(np.column_stack([xs, ys]), pos, 0.0)

    for idx in (0, 2, 4, 5, 9, 12):          # before, inside and after the window
        assert moved(idx, 0.40) == 0.0, f"第 {idx} 个点偏 0.40 m 不应触发前馈"
    for idx in (1, 3, 6, 8):                  # the ends the widened spans reach
        assert abs(moved(idx, 0.40)) < 0.10, (
            f"第 {idx} 个点偏 0.40 m 的前馈 {moved(idx, 0.40)} 超出了已记录的范围")


def _ctrl_rate_in_subprocess(value):
    """Read REALTIME_CTRL_HZ in a fresh process with BEAMNG_CTRL_HZ=value.

    A subprocess is used because the rate is read when the module is
    loaded; reloading fsd_drive in this process would reset its other
    module-level settings to whatever the environment holds.
    """
    import os
    import subprocess
    import sys

    env = dict(os.environ)
    env.pop("BEAMNG_CTRL_HZ", None)
    if value is not None:
        env["BEAMNG_CTRL_HZ"] = value
    code = "import beamng_autopilot.fsd_drive as m; print(m.REALTIME_CTRL_HZ)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                        text=True, env=env,
                        cwd=os.path.dirname(os.path.dirname(
                            os.path.abspath(fsd_drive.__file__))))
    assert out.returncode == 0, out.stderr[-300:]
    return out.stdout.strip()


@pytest.mark.parametrize("value,expected", [
    (None, "2.0"),          # not set: the rate is what it always was
    ("3.0", "3.0"),         # a faster loop for an experiment run
    ("0", "2.0"),           # both uses divide 1.0 by the rate
    ("-1", "2.0"),
    ("fast", "2.0"),
])
def test_the_control_rate_can_be_raised_for_an_experiment(value, expected):
    """BEAMNG_CTRL_HZ sets the loop rate; the default stays 2.0.

    With the asynchronous range switch on a tick takes ~0.31 s, yet the
    command interval only fell from 0.53 s to 0.48 s, because the loop
    still waited for the rest of the 0.5 s period.  The rate has to rise
    for the saved time to reach the controller.
    """
    assert _ctrl_rate_in_subprocess(value) == expected


def test_the_control_rate_is_recorded_on_every_frame():
    """The rate in force is written into the run record, so a run can be
    read back without knowing the environment it was started with."""
    import inspect

    src = inspect.getsource(fsd_drive)
    assert '"ctrl_rate_hz": round(float(REALTIME_CTRL_HZ), 3)' in src, (
        "运行记录里没有写下实际生效的控制节奏")


def test_measured_edges_use_real_asymmetric_sides_and_finite_segment_coverage():
    route, left, right = _map_edges()
    left[:, 1] = 4.
    right[:, 1] = -2.
    metrics = fsd_drive._map_edge_metrics
    assert metrics(route, left, right, [20., -2.], 0.) == pytest.approx((2., 0., .9))
    assert metrics(route, left, right, [20., -2.5], 0.) == pytest.approx((2.5, .5, 1.4))
    # Last measured point is usable, its extension is unknown.
    assert metrics(route, left, right, [60., -2.1], 0.)[1] == pytest.approx(.1)
    assert metrics(route, left, right, [61., 0.], 0.)[1] is None
    partial = fsd_drive._map_measurements(route, left, right, [59., -2.], 0.)
    assert partial["corners"] == 2
    assert partial["body_edge_over"] is None
    assert partial["known_over_m"] == pytest.approx(.9)


@pytest.mark.parametrize("flip", [False, True])
def test_measured_approach_covers_real_rear_corners_without_mutating_navigation(flip):
    pts = np.array([[-8., 0.], [0., 0.], [8., 0.]])
    route = pts[1:].copy()
    left, right = route + [0., 3.], route - [0., 3.]
    rows = pts[::-1] if flip else pts
    roads = SimpleNamespace(nodes=rows, lefts=rows + [0., 3.], rights=rows - [0., 3.],
                            node_roads=["a"] * 3)
    assert fsd_drive._map_measurements(route, left, right, [0., 0.], 0.)["corners"] == 2
    audit = fsd_drive._measured_approach(roads, route, left, right)
    assert fsd_drive._map_measurements(*audit, [0., 0.], 0.)["corners"] == 4
    assert fsd_drive._map_measurements(*audit, [-9., 0.], 0.)["corners"] < 4
    np.testing.assert_array_equal(route, pts[1:])
    roads.node_roads[2 if flip else 0] = "other"
    assert fsd_drive._measured_approach(roads, route, left, right) is None
    roads.node_roads = ["a"] * 3
    roads.rights[2 if flip else 0] = np.nan
    assert fsd_drive._measured_approach(roads, route, left, right) is None


def test_measured_bend_joint_requires_a_real_containing_surface():
    route = np.array([[-8., .4], [0., 0.], [8., .4]])
    left = route + [0., 2.]
    right = route - [0., 2.]
    left[1], right[1] = right[1].copy(), left[1].copy()
    for pos in ([0., -1.], [4., -1.]):
        assert fsd_drive._map_measurements(route, left, right, pos, 0.)["edge_over"] == 0.
    assert fsd_drive._map_measurements(route, left, right, [0., -3.], 0.)["edge_over"] is None
    left[1] = np.nan
    assert fsd_drive._map_measurements(route, left, right, [0., -1.], 0.)["edge_over"] is None


def test_sparse_segment_interpolation_and_branch_ambiguity():
    route = np.array([[0., 0.], [20., 0.]])
    left = np.array([[0., 3.], [20., 5.]])
    right = np.array([[0., -3.], [20., -3.]])
    dist, edge, body = fsd_drive._map_edge_metrics(route, left, right, [10., 4.2], 0.)
    assert dist == pytest.approx(4.2)
    assert edge == pytest.approx(.2)
    assert body == pytest.approx(1.32)
    route = np.array([[-4., -4.], [4., 4.], [-4., 4.], [4., -4.]])
    assert fsd_drive._map_edge_metrics(
        route, route + [0., 3.], route - [0., 3.], [0., 0.], 0.)[1] is None


def test_unseen_corners_are_unknown_while_a_measured_violation_survives():
    xs = np.linspace(0., 15., 16)
    out = SimpleNamespace(lane_left=np.column_stack([xs, np.full(16, .5)]),
                          lane_right=np.column_stack([xs, np.full(16, -2.)]))
    body = fsd_drive._observed_body_edges(out, [0., 0.], 0.)
    assert body["left"]["covered"] == body["right"]["covered"] == 2
    assert body["left"]["cross"] == 1 and body["right"]["cross"] is None
    body = fsd_drive._observed_body_edges(out, [6., 0.], 0.)
    assert body["right"]["complete"] and body["right"]["cross"] == 0


def test_cannot_disarm_or_claim_park_if_step_fails(monkeypatch):
    calls = []

    def lost(*args):
        raise OSError("step failed")

    conn = SimpleNamespace(control=lambda **kw: calls.append("stop"), step=lost)
    record = {"exit_code": 0}
    monkeypatch.setattr(fsd_drive, "wd_disarm", lambda c: calls.append("disarm"))
    fsd_drive._park_after_drive(conn, 2, record)
    assert calls == ["stop"]
    assert record["exit_code"] != 0
    assert record["final_brake"]["write_returned"]
    assert not record["final_brake"]["stepped"]


@pytest.mark.parametrize("age", [float("nan"), float("inf"), -1., False, "0", 1 << 2000])
def test_an_invalid_source_age_cannot_hide_behind_a_fresh_semantic_head(age):
    from types import SimpleNamespace

    snap = SimpleNamespace(valid=True, head_age_s={"semantic": .2}, bev_age_s=age)
    out = SimpleNamespace(snapshot=snap, meta={
        "snapshot": {"freshness": {"semantic": .2, "bev": age}}})
    assert math.isinf(fsd_drive._sensor_snapshot_age(out))
    assert fsd_drive._perception_age_s(out, ("semantic", "bev")) is None


@pytest.mark.parametrize("others", [None, [{"pid": 311}]])
def test_startup_refuses_contradictory_exclusivity(others):
    rec = {}
    gate = dict(ok=True, status="ok", others=others)
    assert fsd_drive.record_exclusivity_preflight(rec, gate) == 7
    assert rec["exclusivity"] == gate
