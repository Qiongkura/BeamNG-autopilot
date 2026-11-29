"""Ego footprint geometry: one authoritative body for every safety gate."""

from __future__ import annotations

import math

import numpy as np
import pytest

from beamng_autopilot import config, vehicle_body
from beamng_autopilot.planning import constraints


def test_footprint_follows_config():
    assert vehicle_body.HALF_LENGTH_M == pytest.approx(config.EGO_HALF_LENGTH_M)
    assert vehicle_body.HALF_WIDTH_M == pytest.approx(config.EGO_HALF_WIDTH_M)


def test_footprint_corners_axis_aligned():
    corners = vehicle_body.footprint_corners((1.0, 2.0), 0.0)
    hl, hw = config.EGO_HALF_LENGTH_M, config.EGO_HALF_WIDTH_M
    assert corners.shape == (4, 2)
    for got, want in zip(corners, [(1.0 + hl, 2.0 + hw),
                                   (1.0 + hl, 2.0 - hw),
                                   (1.0 - hl, 2.0 + hw),
                                   (1.0 - hl, 2.0 - hw)]):
        assert got == pytest.approx(want)


def test_footprint_corners_rotate_with_heading():
    # 90 deg: the car's length now runs along +y, its width along -x.
    corners = vehicle_body.footprint_corners((0.0, 0.0), math.pi / 2.0)
    hl, hw = config.EGO_HALF_LENGTH_M, config.EGO_HALF_WIDTH_M
    assert corners[0] == pytest.approx((-hw, hl))
    assert corners[1] == pytest.approx((hw, hl))
    assert corners[2] == pytest.approx((-hw, -hl))
    assert corners[3] == pytest.approx((hw, -hl))


def test_body_crosses_boundary_now_uses_full_body():
    # Lane edge (left boundary) parallel to travel, 1.0 m left of a
    # centred ego: a 0.9 m half width fits, a 0.4 m offset does not.
    left = np.array([[0.0, 1.0], [30.0, 1.0]])
    assert not vehicle_body.body_crosses_boundary_now(
        (5.0, 0.0), 0.0, left, None)
    assert vehicle_body.body_crosses_boundary_now(
        (5.0, 0.4), 0.0, left, None)
    # Yaw alone is enough: a 30 deg yawed nose corner reaches past a
    # boundary the centre point never touches.
    assert vehicle_body.body_crosses_boundary_now(
        (5.0, 0.0), math.radians(30.0), left, None)


def test_body_crossing_ignores_line_end():
    # A boundary that stops short of the ego (paint ends at an
    # intersection) must not be reported as a crossing.
    left = np.array([[10.0, 0.6], [30.0, 0.6]])
    assert not vehicle_body.body_crosses_boundary_now(
        (2.0, 0.0), 0.0, left, None)


def test_swept_check_covers_the_gap_between_waypoints():
    """A poke between two waypoints is caught by the sweep.

    The path is a straight 4 m-sampled line; the boundary poke sits where
    only an interpolated body pose reaches it.  Coarse (waypoint-only)
    sampling misses it - which is exactly the old behaviour.
    """
    path = np.array([[0.0, 0.0], [4.0, 0.0], [8.0, 0.0], [12.0, 0.0]])
    poke = np.array([[9.0, 0.8], [9.4, 0.8]])
    coarse = vehicle_body.first_boundary_crossing_m(
        (0.0, 0.0), path, poke, None, step_m=8.0)
    assert coarse == 0.0
    swept = vehicle_body.first_boundary_crossing_m(
        (0.0, 0.0), path, poke, None)
    assert swept > 0.0
    # The crossing sits between the second and the last waypoint.
    assert 4.0 < swept < 12.0


def test_swept_check_stops_at_the_first_crossing():
    left = np.array([[0.0, 0.5], [30.0, 0.5]])
    path = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    dist = vehicle_body.first_boundary_crossing_m(
        (0.0, 0.0), path, left, None)
    assert dist > 0.0
    # Later samples are far past the line; only the first is reported.
    assert dist < 5.0


def test_swept_detail_reports_first_segment_and_boundary_side():
    left = np.array([[0.0, 0.5], [30.0, 0.5]])
    path = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    detail = vehicle_body.first_boundary_crossing_detail(
        (0.0, 0.0), path, left, None)
    dist, index, side = detail
    assert 0.0 < dist < 5.0
    assert index == 0
    assert side == "left"


def test_swept_detail_reports_right_boundary():
    right = np.array([[0.0, -0.5], [30.0, -0.5]])
    path = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    dist, index, side = vehicle_body.first_boundary_crossing_detail(
        (0.0, 0.0), path, None, right)
    assert dist > 0.0
    assert index == 0
    assert side == "right"


def test_swept_check_starts_at_the_front_bumper():
    """No near-field hole just past the bumper.

    ``body_crosses_boundary_now`` owns the ground the car already
    covers: its rectangle reaches ``HALF_LENGTH_M`` ahead of the ego
    centre.  The sweep therefore starts at ``HALF_LENGTH_M``: with a
    boundary 0.5 m to the side, the first reported crossing is the first
    path sample past the bumper (2.25 m), where the old 2.5 m start
    reported the next one (2.5 m) instead.
    """
    hl = vehicle_body.HALF_LENGTH_M
    path = np.column_stack([np.linspace(0.0, 10.0, 41), np.zeros(41)])
    left = np.array([[0.0, 0.5], [6.0, 0.5]])
    dist = vehicle_body.first_boundary_crossing_m(
        (0.0, 0.0), path, left, None)
    assert hl <= dist < 2.5, dist
    # ...and the sweep window itself now starts at the bumper.
    assert vehicle_body.SWEEP_NEAR_M == pytest.approx(hl)


def test_no_boundary_never_crosses():
    path = np.array([[0.0, 0.0], [5.0, 0.0]])
    assert vehicle_body.first_boundary_crossing_m(
        (0.0, 0.0), path, None, None) == 0.0
    assert not vehicle_body.body_crosses_boundary_now(
        (0.0, 0.0), 0.0, None, None)


class _Scene:
    def __init__(self, left=None, right=None, pos=(0.0, 0.0), heading=0.0,
                 envelope=None):
        self.lane_left = left
        self.lane_right = right
        self.pos = np.asarray(pos, dtype=float)
        self.heading = heading
        self.lane_envelope = envelope


class _Envelope:
    def __init__(self, left, right):
        self.left = left
        self.right = right


def test_constraint_gates_share_the_configured_footprint():
    """Constraints must use the shared body, not their own constants."""
    assert constraints.body_pose_crosses_lane.__defaults__[0] == \
        pytest.approx(config.EGO_HALF_LENGTH_M)
    assert constraints.body_pose_crosses_lane.__defaults__[1] == \
        pytest.approx(config.EGO_HALF_WIDTH_M)
    assert constraints.body_lane_cross_dist_m.__defaults__[0] == \
        pytest.approx(config.EGO_HALF_LENGTH_M)
    assert constraints.body_lane_cross_dist_m.__defaults__[1] == \
        pytest.approx(config.EGO_HALF_WIDTH_M)


def test_constraints_read_lane_envelope_when_lines_are_absent():
    left = np.array([[0.0, 0.40], [30.0, 0.40]])
    scene = _Scene(envelope=_Envelope(left, None))
    assert constraints.body_pose_crosses_lane(scene, (5.0, 0.0), 0.0)
    path = np.array([[0.0, 0.0], [6.0, 0.0]])
    assert constraints.body_lane_cross_dist_m(scene, path) > 0.0


def test_constraints_body_gate_matches_vertex_only_on_straight_lane():
    left = np.array([[0.0, 1.2], [30.0, 1.2]])
    scene = _Scene(left=left)
    path = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    assert constraints.body_pose_crosses_lane(scene, (0.0, 0.0), 0.0) is False
    assert constraints.body_lane_cross_dist_m(scene, path) == 0.0


#: A divider as the SENSOR delivered it (STEP4 r3 i=68, 2026-11-29):
#: 24 of that frame's 62 vertices in delivery order, in the car frame.
#: It is a POINT SET, so consecutive stations wander backwards.
_SENSOR_DIVIDER = np.array([
    (0.0000, -0.0658), (-0.0167, -0.0177), (-0.0277, 0.0140),
    (0.0871, -0.0283), (0.0396, 0.0731), (0.1331, -0.0084),
    (0.1769, -0.0019), (0.2128, -0.0375), (0.2251, -0.0496),
    (0.1921, 0.1020), (0.2850, -0.0413), (0.3343, -0.0201),
    (0.3856, 0.0019), (0.4378, 0.0890), (1.3920, -0.0622),
    (1.5545, -0.0588), (1.6645, 0.1558), (1.8357, 0.1563),
    (2.0221, 0.1569), (4.8849, 0.0722), (5.7240, 0.0792),
    (6.4005, 0.0849), (7.6579, 0.0955), (8.7517, -0.0502),
], dtype=float)


def test_vertex_slack_never_covers_a_point_past_the_endpoint():
    """The interior-vertex slack must not fire for a far-away point.

    ``boundary_lateral`` projects onto each segment with an UNCLIPPED
    parameter ``t``; ``tc = clip(t)`` is only used for the distance.  The
    slack that re-enables coverage at an interior vertex (so a path
    cutting the line at a bend is still punished) originally tested the
    unclipped value, so ``t >= 0.98`` held for ``t = 32`` too - a corner
    tens of metres past the end of the line.

    Measured 2026-11-29 (STEP4 r3 i=68): a rear-right corner landed on a
    segment whose extension ran 32x its own length past the endpoint and
    was reported ``covered`` with lat=-6.547.  ``_perception_off_road_m``
    turns that into ``road_off`` and ``body_lat_left``, which is how eight
    frames reported the car 6 m off lane while it was stationary on
    pavement (``painted_body_cross`` = 0 in all of them).
    """
    pos = np.zeros(2)
    fwd = np.array([1.0, 0.0])
    lft = np.array([0.0, 1.0])
    corners = [2.2 * fwd + 0.9 * lft, 2.2 * fwd - 0.9 * lft,
               -2.2 * fwd + 0.9 * lft, -2.2 * fwd - 0.9 * lft]
    worst = 0.0
    for c in corners:
        lat, covered = vehicle_body.boundary_lateral(
            float(c[0]), float(c[1]), _SENSOR_DIVIDER, fwd)
        if covered:
            worst = max(worst, abs(float(lat)))
    # The car is beside the paint, not on it: a covered reading can only
    # be within the body's own half-diagonal.
    assert worst < 1.5, (
        f"a corner reported {worst:.2f} m of covered lateral offset - "
        f"the sensor polyline's far segments were treated as covering")


def test_vertex_slack_still_covers_a_projection_on_a_bend():
    """The slack must survive for what it was written for.

    A path cutting the line exactly at an interior vertex has to be
    punished, so a projection landing ON that vertex stays covered.
    """
    poly = np.array([[0.0, 2.0], [10.0, 2.0], [10.5, 3.5],
                     [20.0, 3.5]])
    lat, covered = vehicle_body.boundary_lateral(10.0, 2.0, poly, None)
    assert covered is True, "interior vertex lost its coverage"
    assert abs(lat) < 0.1


def test_a_corner_cutting_a_bend_is_still_a_crossing():
    """A corner just outside a BEND is a real crossing, both ways.

    The projection of such a corner lands on the outgoing segment at a
    t near 0 (or the incoming one near 1), a fraction of a metre from
    the bend vertex.  It is outside the paint and must trip the gate.

    Measured 2026-11-29: an earlier version of the vertex slack - which
    only glued the two segments end-to-end - reported ``covered=False``
    for corners 0.2-1.0 m outside a 15 degree bend, in BOTH turn
    directions.  That is a silently dropped lane crossing, caught in
    review before it shipped.
    """
    p0 = np.array([0.0, 0.0])
    p1 = np.array([10.0, 0.0])
    for sign in (1, -1):
        ang = np.radians(15.0 * sign)
        p2 = p1 + 10.0 * np.array([np.cos(ang), np.sin(ang)])
        poly = np.array([p0, p1, p2])
        d0 = (p1 - p0) / np.linalg.norm(p1 - p0)
        d1 = (p2 - p1) / np.linalg.norm(p2 - p1)
        # Convex side of a turn is opposite the turn direction.
        n0 = np.array([d0[1], -d0[0]]) * (-sign)
        n1 = np.array([d1[1], -d1[0]]) * (-sign)
        bis = n0 + n1
        bis = bis / np.linalg.norm(bis)
        for r in (0.2, 0.5, 1.0):
            q = p1 + r * bis
            lat, covered = vehicle_body.boundary_lateral(
                float(q[0]), float(q[1]), poly, None)
            assert covered is True, (
                f"corner {r} m outside a {15 * sign:+.0f} deg bend lost "
                f"coverage (lat={lat:.3f})")
            assert abs(abs(lat) - r) < 0.03, (
                f"offset should be the vertex distance {r}, got {lat:.3f}")
            if lat > 0:
                assert vehicle_body.corners_cross_boundaries(
                    [q], poly, None), "left-side bend crossing not caught"
            else:
                assert vehicle_body.corners_cross_boundaries(
                    [q], None, poly), "right-side bend crossing not caught"


def test_a_corner_just_past_the_bend_vertex_still_covers():
    """t a hair PAST 1.0 is still the same boundary, not a line end.

    On a bend the convex side projects onto the incoming segment with
    t slightly greater than 1 even at 0.3 m out - measured below at
    t = 1.0026..1.0078 for a 15 degree bend.  A version of the slack
    that clamped t to [0.98, 1.0] reported covered=False for exactly
    those points, which is a real lane crossing going unpunished.
    """
    p0 = np.array([0.0, 0.0])
    p1 = np.array([10.0, 0.0])
    ang = np.radians(15.0)
    p2 = p1 + 10.0 * np.array([np.cos(ang), np.sin(ang)])
    poly = np.array([p0, p1, p2])
    for deg in (275.0, 280.0, 285.0):
        th = np.radians(deg)
        q = p1 + 0.3 * np.array([np.cos(th), np.sin(th)])
        t = float((q - p0) @ (p1 - p0)) / float((p1 - p0) @ (p1 - p0))
        assert t > 1.0, f"fixture no longer exercises t>1 (t={t:.4f})"
        lat, covered = vehicle_body.boundary_lateral(
            float(q[0]), float(q[1]), poly, None)
        assert covered is True, (
            f"bearing {deg} deg with t={t:.4f} lost coverage "
            f"(lat={lat:.3f})")


def test_vertex_slack_is_bounded_by_distance_not_by_t():
    """A point on a segment's infinite EXTENSION is not covered.

    ``best_t`` is unclipped, so a corner tens of metres past the end of
    a short paint band still reports t >= 0.98.  Measured 2026-11-29
    (STEP4 r3 i=68): t=32 and t=41 at 6.1-6.9 m from the nearest vertex
    read lat=-6.547 / -7.004 with covered=True, and that became 6 m of
    ``road_off`` for a stationary car sitting on pavement.

    The band must be the NEAREST thing for this to bite: a long parallel
    segment elsewhere legitimately covers its own span, so the fixture
    here is the real one - a short noisy stub, with the point far along
    its extension.
    """
    # A 0.5 m stub; the point sits 30 m along its extension, where t = 60.
    poly = np.array([[0.0, 2.0], [0.5, 2.0]])
    for x in (10.0, 30.0):
        lat, covered = vehicle_body.boundary_lateral(x, 2.0, poly, None)
        assert covered is False, (
            f"x={x} on the stub's extension reported covered "
            f"(lat={lat:.3f})")


def test_vertex_slack_still_covers_near_the_vertex():
    """Hugging the vertex from just past the end must stay covered."""
    poly = np.array([[0.0, 2.0], [10.0, 2.0], [10.5, 3.5],
                     [20.0, 3.5]])
    for x, y in ((10.05, 2.05), (10.1, 2.1), (10.3, 2.2)):
        _lat, covered = vehicle_body.boundary_lateral(x, y, poly, None)
        assert covered is True, f"({x}, {y}) lost coverage near the vertex"
