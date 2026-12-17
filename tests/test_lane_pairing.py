"""Pairing regressions for US single-edge lane recovery."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from beamng_autopilot.lane import pair_lane_markings
from beamng_autopilot.vision.lanes import LaneMarking
from beamng_autopilot.lane.pairing import (
    _order_as_chains,
    _pair_perspective_valid,
    _pair_world_geometry,
)


def _line(y: float, x0: float = 4.0, x1: float = 9.0,
          kind: str = "solid", color: str = "white") -> LaneMarking:
    world = np.column_stack([
        np.linspace(x0, x1, 8), np.full(8, y)])
    return LaneMarking(world=world, pixels=world.copy(),
                       color=color, kind=kind, confidence=0.75)


def test_near_left_painted_edge_is_trusted_in_strict_mode():
    debug = {}
    frame = pair_lane_markings([_line(2.3)], np.zeros(3), 0.0,
                               debug=debug)
    assert frame is not None
    assert frame.paired is False
    assert frame.confidence >= 0.50
    assert debug["mode"] == "mirror_left"


def test_far_yellow_center_line_builds_own_lane():
    world = np.column_stack([
        np.linspace(20.0, 32.0, 12), np.full(12, 1.8)])
    frame = pair_lane_markings([
        LaneMarking(world=world, pixels=world.copy(),
                    color="yellow", kind="solid", confidence=0.9)],
        np.zeros(3), 0.0)
    assert frame is not None
    assert frame.paired is True
    assert frame.span_m >= 6.0


def test_short_explicit_center_paint_fragment_builds_own_lane():
    """A real 2.1 m yellow dashed fragment is enough to keep strict
    control alive; generic white fragments keep the old 4 m floor."""
    world = np.column_stack([
        np.linspace(4.0, 6.1, 8), np.full(8, 0.05)])
    frame = pair_lane_markings([
        LaneMarking(world=world, pixels=world.copy(),
                    color="yellow", kind="dashed", confidence=0.42)],
        np.zeros(3), 0.0)
    assert frame is not None
    assert frame.paired is True
    assert frame.span_m == pytest.approx(2.1)


def test_short_white_fragment_does_not_become_center_paint():
    world = np.column_stack([
        np.linspace(4.0, 6.1, 8), np.full(8, 0.05)])
    frame = pair_lane_markings([
        LaneMarking(world=world, pixels=world.copy(),
                    color="white", kind="solid", confidence=0.9)],
        np.zeros(3), 0.0)
    assert frame is None or frame.span_m >= 4.0


def test_pair_perspective_accepts_far_vanishing_point():
    s = np.linspace(2.0, 20.0, 10)
    left = np.column_stack([s, 2.0 + 0.02 * s])
    right = np.column_stack([s, -1.5 + 0.01 * s])
    ok, reason = _pair_perspective_valid(left, right)
    assert ok
    assert reason in {"ok", "parallel_or_diverging"}


def test_pair_perspective_rejects_near_crossing():
    s = np.linspace(2.0, 20.0, 10)
    left = np.column_stack([s, 2.0 - 0.20 * s])
    right = np.column_stack([s, -1.5 + 0.20 * s])
    ok, reason = _pair_perspective_valid(left, right)
    assert not ok
    assert reason == "near_perspective_crossing"


def test_pair_perspective_rejects_unrelated_angles():
    s = np.linspace(2.0, 20.0, 10)
    left = np.column_stack([s, 1.5 + 0.65 * s])
    right = np.column_stack([s, -1.5 - 0.05 * s])
    ok, reason = _pair_perspective_valid(left, right)
    assert not ok
    assert reason == "perspective_angle"

    debug = {}
    frame = pair_lane_markings([_line(4.0)], np.zeros(3), 0.0,
                               debug=debug)
    assert frame is not None
    assert frame.confidence < 0.50


def test_centre_dash_under_the_car_wins_over_mirror_right():
    """Live 2026-09-19 frame_6: the car sat ON the centre dash (med ~0.0);
    read as white it fell through to a right-edge mirror that "centred"
    the car across the paint.  An explicit dashed candidate in the centre
    band must take the centre-line path instead."""
    right_edge = _line(-1.88, x0=4.0, x1=14.0, kind="solid")
    centre = _line(0.07, x0=4.0, x1=14.0, kind="dashed")
    debug = {}
    frame = pair_lane_markings([right_edge, centre], np.zeros(3), 0.0,
                               debug=debug)
    assert frame is not None
    assert debug["mode"] == "centre_line_own_lane"
    assert frame.paired is True


def test_right_of_car_dashed_is_never_a_centre_line():
    """Live 2026-12-01 s33_live_r1 i=25: the four candidates were

        dashed yellow  med -1.97  conf 0.94  span 39.9
        solid  yellow  med +2.79  conf 1.00  span 32.7
        thin   white   med +0.98  conf 0.76  span 29.9
        solid  yellow  med -3.76  conf 0.46  span  3.1

    The dashed pass reached to med >= -2.5, so the line at -1.97 m was
    taken as the centre divider; half a lane was added on its far side
    and the published reference landed at -3.17 m - on the grass - with
    paired=True at confidence 0.83.  The car steered right onto it.
    A centre line the car builds a lane from is never to its right.
    """
    debug = {}
    frame = pair_lane_markings([
        _line(-1.97, x0=4.0, x1=44.0, kind="dashed", color="yellow"),
        _line(2.79, x0=4.0, x1=37.0, kind="solid", color="yellow"),
        _line(0.98, x0=4.0, x1=34.0, kind="thin", color="white"),
        _line(-3.76, x0=14.0, x1=17.0, kind="solid", color="yellow"),
    ], np.zeros(3), 0.0, debug=debug)

    assert debug.get("mode") != "centre_line_own_lane", (
        "a dashed line 1.97 m to the RIGHT of the car is not a centre "
        "divider; taking it there fabricates a reference on the grass")
    if frame is not None and frame.center is not None and len(frame.center):
        assert float(np.median(frame.center[:, 1])) > -2.5, (
            "published reference must not sit beyond the dashed line "
            "that used to be mistaken for the divider")


def test_pair_with_centre_paint_and_right_edge_is_the_own_lane():
    """Paint at +0.6 and right edge at -1.88 pair into the correct own
    lane (midpoint -0.64) - the pair path beats both the centre fallback
    and any mirror."""
    debug = {}
    frame = pair_lane_markings(
        [_line(-1.88), _line(0.6, kind="dashed")], np.zeros(3), 0.0,
        debug=debug)
    assert frame is not None
    assert debug["mode"] == "pair"
    assert frame.center[0, 1] == pytest.approx(-0.64, abs=0.05)
    assert frame.left is not None and frame.right is not None


def test_mirror_right_refused_when_it_crosses_the_centre_paint():
    """Belt and braces: when pairing fails (edge+paint too close to pair,
    too far to merge), a mirror whose centre lands on the oncoming side
    of an observed centre paint must be refused (fail closed)."""
    # right edge -1.88, yellow paint -0.9: 0.98 apart -> pair rejected by
    # width/geometry, not merged (gap > axis threshold? 0.98 < 1.2 merges
    # into an axis...) - use a paint far enough to avoid both: -0.2.
    right_edge = _line(-1.88, x0=4.0, x1=14.0, kind="solid")
    centre = _line(-0.2, x0=4.0, x1=14.0, kind="dashed", color="yellow")
    debug = {}
    frame = pair_lane_markings([right_edge, centre], np.zeros(3), 0.0,
                               debug=debug)
    if debug["mode"] == "mirror_right":
        # the mirror was taken: it must NOT have contradicted the paint
        assert frame is not None
        assert frame.center[0, 1] <= centre.world[0, 1]
    else:
        # centre path or refusal - both are safe outcomes
        assert "centre_contradiction" in debug.get("mirror_reject", "")             or debug["mode"] in ("centre_line_own_lane", "none", "pair")


def _world_pair_geometry(left, right, pos=None, heading=0.0):
    pos = np.zeros(2) if pos is None else np.asarray(pos, dtype=float)
    fwd = np.array([np.cos(heading), np.sin(heading)])
    geometry = _pair_world_geometry(
        SimpleNamespace(world=left), SimpleNamespace(world=right),
        pos, fwd, 1.5, 18)
    assert geometry is not None
    return geometry


def _nearest_segment_oracle_details(points, polyline):
    """Scalar Euclidean projection, independent of the batched matcher."""
    projected = []
    covered = []
    stations = []
    lengths = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
    for point in points:
        best_dist = float("inf")
        best_point = None
        best_station = 0.0
        station = 0.0
        for a, b, length in zip(polyline[:-1], polyline[1:], lengths):
            delta = b - a
            squared = float(delta @ delta)
            t = (float((point - a) @ delta) / squared
                 if squared > 0.0 else 0.0)
            t = min(1.0, max(0.0, t))
            q = a + t * delta
            distance = float(np.linalg.norm(point - q))
            if distance < best_dist:
                best_dist = distance
                best_point = q
                best_station = station + t * length
            station += length
        projected.append(best_point)
        covered.append(0.5 <= best_station <= float(lengths.sum()) - 0.5)
        stations.append(best_station)
    return (np.asarray(projected), np.asarray(covered),
            np.asarray(stations))


def _nearest_segment_oracle(points, polyline):
    projected, covered, _stations = _nearest_segment_oracle_details(
        points, polyline)
    return projected, covered


@pytest.mark.parametrize("right_x", [
    [2.0, 18.0],
    [4.0, 15.0],
    [2.0, 2.0, 9.0, 18.0],
])
@pytest.mark.parametrize("heading_deg", [0.0, 37.0, 90.0, 180.0])
def test_world_pair_projection_matches_scalar_oracle(right_x, heading_deg):
    x = np.linspace(2.0, 18.0, 17)
    left = np.column_stack([x, np.full_like(x, 1.75)])
    right = np.column_stack([right_x, np.full(len(right_x), -1.75)])
    heading = np.radians(heading_deg)
    rotation = np.array([[np.cos(heading), -np.sin(heading)],
                         [np.sin(heading), np.cos(heading)]])
    origin = np.array([31.0, -7.0])
    left = left @ rotation.T + origin
    right = right @ rotation.T + origin
    _, center, matched_left, matched_right, valid = _world_pair_geometry(
        left, right, origin, heading)
    expected, covered, stations = _nearest_segment_oracle_details(
        matched_left, right)
    np.testing.assert_allclose(matched_right, expected, atol=1e-10)
    np.testing.assert_array_equal(valid, covered)
    np.testing.assert_allclose(center, 0.5 * (matched_left + expected),
                               atol=1e-10)
    assert valid.any()
    # Overlap-uniform emits only interior stations for this fixture, so a
    # valid station must sit strictly inside the 0.5 m clamp margin.  (The
    # old ``assert not valid.all()`` described the legacy grid emitting
    # clamped endpoints; see the legacy fallback test below for that case.)
    right_len = float(
        np.linalg.norm(np.diff(right, axis=0), axis=1).sum())
    assert np.all(stations[valid] >= 0.5), "clamped endpoint marked valid"
    assert np.all(stations[valid] <= right_len - 0.5), (
        "clamped end endpoint marked valid")


def test_overlap_uniform_gains_center_arc_on_short_inner_right_edge():
    """The short-edge fixture recovers centre arc without extra stations."""
    from beamng_autopilot.lane.pairing import _pair_world_geometry_legacy

    x = np.linspace(2.0, 18.0, 17)
    left = np.column_stack([x, np.full_like(x, 1.75)])
    right = np.column_stack([[4.0, 15.0], [-1.75, -1.75]])
    lc, rc, pos, fwd = _straight_pair_inputs(left, right)
    legacy = _pair_world_geometry_legacy(lc, rc, pos, fwd, 1.5, 18)
    geom = _pair_world_geometry(lc, rc, pos, fwd, 1.5, 18)
    assert legacy is not None and geom is not None

    def kept_arc(g):
        pts = g[1][g[4]]
        return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())

    assert int(geom[4].sum()) >= int(legacy[4].sum())
    assert kept_arc(geom) > kept_arc(legacy) + 1.0
    assert geom[4].all()
    np.testing.assert_allclose(geom[1], 0.5 * (geom[2] + geom[3]),
                               atol=1e-10)


@pytest.mark.parametrize("heading_deg", [12.0, 45.0, 90.0, 180.0])
def test_world_pair_is_rotation_and_translation_equivariant(heading_deg):
    x = np.linspace(2.0, 18.0, 17)
    left = np.column_stack([x, np.full_like(x, 1.75)])
    right = np.column_stack([x, np.full_like(x, -1.75)])
    base = _world_pair_geometry(left, right)
    heading = np.radians(heading_deg)
    rotation = np.array([[np.cos(heading), -np.sin(heading)],
                         [np.sin(heading), np.cos(heading)]])
    origin = np.array([31.0, -7.0])
    moved = _world_pair_geometry(left @ rotation.T + origin,
                                 right @ rotation.T + origin,
                                 origin, heading)
    np.testing.assert_allclose(moved[0], base[0], atol=1e-10)
    np.testing.assert_array_equal(moved[4], base[4])
    for before, after in zip(base[1:4], moved[1:4]):
        np.testing.assert_allclose(after, before @ rotation.T + origin,
                                   atol=1e-10)
    valid = moved[4]
    np.testing.assert_allclose(
        np.linalg.norm(moved[2][valid] - moved[3][valid], axis=1), 3.5,
        atol=1e-10)


@pytest.mark.parametrize("heading_deg", [0.0, 12.0, 45.0, 90.0, 180.0])
def test_overlap_uniform_curved_arc_is_rotation_equivariant(heading_deg):
    """The dense-run margin handling must not jump a station on a bend."""
    theta = np.linspace(0.05, 0.55, 40)
    radius = 24.0
    left = np.column_stack([
        (radius + 1.75) * np.sin(theta),
        radius - (radius + 1.75) * np.cos(theta)])
    right = np.column_stack([
        (radius - 1.75) * np.sin(theta[:25]),
        radius - (radius - 1.75) * np.cos(theta[:25])])
    base = _world_pair_geometry(left, right)
    heading = np.radians(heading_deg)
    rotation = np.array([[np.cos(heading), -np.sin(heading)],
                         [np.sin(heading), np.cos(heading)]])
    origin = np.array([31.0, -7.0])
    moved = _world_pair_geometry(
        left @ rotation.T + origin, right @ rotation.T + origin,
        origin, heading)
    np.testing.assert_allclose(moved[0], base[0], atol=1e-9)
    np.testing.assert_array_equal(moved[4], base[4])
    for before, after in zip(base[1:4], moved[1:4]):
        np.testing.assert_allclose(
            after, before @ rotation.T + origin, atol=1e-9)


def test_overlap_uniform_preserves_legacy_world_branch():
    """Legacy valid < 3 frames stay bit-identical (car-frame branch)."""
    from beamng_autopilot.lane.pairing import _pair_world_geometry_legacy

    xl = np.arange(0.0, 40.01, 0.5)
    left = np.column_stack([xl, np.full(len(xl), 2.0)])
    xr = np.arange(10.0, 11.201, 0.05)
    right = np.column_stack([xr, np.full(len(xr), -2.0)])
    lc, rc, pos, fwd = _straight_pair_inputs(left, right)
    legacy = _pair_world_geometry_legacy(lc, rc, pos, fwd, 1.5, 18)
    geom = _pair_world_geometry(lc, rc, pos, fwd, 1.5, 18)
    assert legacy is not None and geom is not None
    assert int(legacy[4].sum()) < 3
    for before, after in zip(geom, legacy):
        np.testing.assert_allclose(after, before, atol=1e-12)


def test_overlap_uniform_fallback_keeps_clamped_endpoints_invalid():
    """A legacy fallback still reports clamped endpoint stations invalid."""
    from beamng_autopilot.lane.pairing import _pair_world_geometry_legacy

    xl = np.arange(0.0, 40.01, 0.5)
    left = np.column_stack([xl, np.full(len(xl), 2.0)])
    xr = np.arange(3.0, 7.001, 0.05)
    right = np.column_stack([xr, np.full(len(xr), -2.0)])
    lc, rc, pos, fwd = _straight_pair_inputs(left, right)
    legacy = _pair_world_geometry_legacy(lc, rc, pos, fwd, 1.5, 18)
    geom = _pair_world_geometry(lc, rc, pos, fwd, 1.5, 18)
    assert legacy is not None and geom is not None
    assert int(legacy[4].sum()) < 3
    assert geom[4].any() and not geom[4].all()
    for before, after in zip(geom, legacy):
        np.testing.assert_allclose(after, before, atol=1e-12)
    _s, _cw, matched_left, matched_right, valid = geom
    expected, covered = _nearest_segment_oracle(matched_left, right)
    np.testing.assert_allclose(matched_right, expected, atol=1e-10)
    np.testing.assert_array_equal(valid, covered)


def test_overlap_uniform_dense_sawtooth_matches_legacy_exactly():
    """The spatial-extent/winding guard restores the exact legacy grid."""
    from beamng_autopilot.lane.pairing import _pair_world_geometry_legacy

    long_left = np.column_stack([np.arange(0.0, 40.01, 1.5),
                                 2.0 + np.zeros(27)])
    sd = np.arange(4.0, 16.001, 0.036)
    lat = -2.8 + 0.8 * np.where(np.arange(len(sd)) % 2 == 0, 1.0, -1.0)
    dense_saw = np.column_stack([sd, lat])
    lc, rc, pos, fwd = _straight_pair_inputs(long_left, dense_saw)
    legacy = _pair_world_geometry_legacy(lc, rc, pos, fwd, 1.5, 18)
    geom = _pair_world_geometry(lc, rc, pos, fwd, 1.5, 18)
    assert legacy is not None and geom is not None
    for before, after in zip(geom, legacy):
        np.testing.assert_allclose(after, before, atol=1e-12)


def test_overlap_uniform_winding_guard_falls_back_to_legacy():
    """A heavily winding reference whose extent exceeds the other boundary
    must still fall back to the exact legacy station grid."""
    from beamng_autopilot.lane.pairing import (
        _overlap_spatial_extent, _pair_world_geometry_legacy,
        _polyline_arc_length)

    long_left = np.column_stack([np.arange(0.0, 40.01, 0.5),
                                 2.0 + np.zeros(81)])
    sd = np.arange(0.0, 41.001, 0.08)
    lat = 0.6 * np.where(np.arange(len(sd)) % 2 == 0, 1.0, -1.0)
    winding = np.column_stack([sd, lat])
    ratio = (_polyline_arc_length(winding)
             / max(_overlap_spatial_extent(winding), 1e-6))
    assert ratio > 2.0
    assert (_overlap_spatial_extent(winding)
            > _overlap_spatial_extent(long_left))
    lc, rc, pos, fwd = _straight_pair_inputs(long_left, winding)
    legacy = _pair_world_geometry_legacy(lc, rc, pos, fwd, 1.5, 18)
    geom = _pair_world_geometry(lc, rc, pos, fwd, 1.5, 18)
    assert legacy is not None and geom is not None
    for before, after in zip(geom, legacy):
        np.testing.assert_allclose(after, before, atol=1e-12)


def test_overlap_allocate_run_counts_respects_cap_and_floor():
    from beamng_autopilot.lane.pairing import _overlap_allocate_run_counts

    assert _overlap_allocate_run_counts([8.0], 1.5, 18) == [6]
    assert _overlap_allocate_run_counts([0.2], 1.5, 18) == [3]
    assert _overlap_allocate_run_counts([8.0, 2.0], 1.5, 18) == [6, 2]
    capped = _overlap_allocate_run_counts([100.0, 100.0], 1.5, 6)
    assert capped is not None and sum(capped) == 6
    assert len(capped) == 2 and min(capped) >= 2
    assert _overlap_allocate_run_counts([1.0, 2.0], 1.5, 3) is None
    assert _overlap_allocate_run_counts([], 1.5, 18) is None


def test_world_pair_uses_true_curved_boundary_nearest_points():
    """Each boundary is the exact nearest point on the OTHER polyline.

    The two concentric arcs differ in ARC LENGTH (the outer is longer), so
    which one serves as the reference depends on the rule in force.  This
    test pins the invariant that holds either way - every published
    boundary point is the exact projection of its opposite number onto its
    own source polyline - rather than the old assumption that the inner
    arc is always the reference (stage 31 U-31-3 changed that rule from
    vertex COUNT to arc length).
    """
    theta = np.linspace(0.08, 0.75, 17)
    radius = 20.0
    left = np.column_stack([
        (radius - 1.75) * np.sin(theta),
        radius - (radius - 1.75) * np.cos(theta)])
    right = np.column_stack([
        (radius + 1.75) * np.sin(theta),
        radius - (radius + 1.75) * np.cos(theta)])
    _, _center, matched_left, matched_right, valid = _world_pair_geometry(
        left, right)
    # The reference side is an ARC-LENGTH interpolation of its own
    # polyline, not a subset of its vertices, so a nearest-point oracle
    # against the raw polyline agrees only to the curvature error of one
    # station step (0.07 m here at r=20 m).  That is the honest tolerance:
    # the invariant being pinned is "the matched boundary really is the
    # projection of the station grid onto the other line", not bit
    # equality with a vertex table.
    right_expected, _ = _nearest_segment_oracle(matched_left, right)
    np.testing.assert_allclose(matched_right, right_expected, atol=0.10)
    assert valid.any()


# --- stage 31: a jagged RIGHT boundary must never become the lane ----------
#
# The 2026-11-30 stage-30 live runs exposed a right boundary that is not a
# continuous line: its car-frame lateral offset jumps 1.5-1.8 m between
# vertices 0.2-1.9 m apart, while the left boundary beside it is smooth.
# The pair still passed every gate the module had (length, endpoints, and a
# ONE-line fit that averages the jitter away) - see
# ``LANE_BOUNDARY_MAX_JAGGEDNESS`` for the measured calibration - so the
# published midpoint inherited the sawtooth and sat 0.95 m left of the
# healthy single-side read.  The controller chased it and the car stopped.
#
# Both arrays below are RECORDED world coordinates from the run, not
# regenerated from ego-frame offsets: the gate divides by the vertex
# spacing, so a resampled array would not reproduce the measured value.

R1_I31_POS = np.array([-202.067, 923.036])
R1_I31_HEADING = -3.1251  # the recorded pose

#: r1 i=31 right boundary - the sawtooth that caused the 0.95 m reference error
R1_I31_RIGHT = np.array([
    [-206.78680832025546, 925.6012218522112],
    [-206.97277306299242, 925.1585811678877],
    [-208.9174141549708, 926.5866120149157],
    [-209.28030775539344, 925.7180308715072],
    [-209.97654392345336, 926.2879590948198],
    [-210.41980324209456, 925.301824813974],
    [-211.07858655101379, 926.7509778183003],
    [-211.3717440109313, 926.1105065458064],
    [-212.8642469016919, 928.627153715783],
    [-213.49244099282697, 928.8719122599329],
    [-213.42399930497672, 926.5664360829551],
    [-214.6581911261171, 925.276082572391],
    [-215.06112872557608, 926.2730667192196],
    [-215.37036478177214, 927.9007337843893],
    [-216.59828071472066, 926.1581587103046],
    [-218.39667952801477, 926.7340621163607],
    [-219.09069584779576, 925.4065813369457],
    [-219.6621430125305, 929.0504897504784],
])

#: r1 i=3 right boundary - a real continuous edge from the SAME run
R1_I3_POS = np.array([-166.242, 921.966])
R1_I3_HEADING = 2.9193
R1_I3_RIGHT = np.array([
    [-170.8657766433999, 925.9590631606756],
    [-171.7556347856833, 925.9495218350542],
    [-172.76118280828678, 926.1787787585802],
    [-173.90186662430293, 926.1230760743568],
    [-174.59347238980922, 926.4382641435533],
    [-175.7834943446826, 926.3600750628542],
    [-177.12724610140188, 926.4791399641314],
    [-178.39803727075002, 926.7762298028479],
    [-179.8397365609439, 926.7240101049154],
    [-181.35308479281386, 926.6638558971741],
    [-182.84758446456, 926.8795843467838],
    [-184.3552522073947, 927.0201584186299],
    [-185.86627224858935, 927.1341757542439],
])


def _proj(world, pos, heading):
    """World polyline -> the (s, lat) frame ``_boundary_jaggedness`` reads."""
    p = np.asarray(pos, dtype=float)[:2]
    fwd = np.array([np.cos(heading), np.sin(heading)])
    left = np.array([-fwd[1], fwd[0]])
    rel = np.asarray(world, dtype=float)[:, :2] - p
    proj = np.column_stack([rel @ fwd, rel @ left])
    return proj[np.argsort(proj[:, 0])]


def test_recorded_jagged_right_boundary_is_dropped():
    """r1 i=31: the sawtooth that shifted the reference 0.95 m left."""
    from beamng_autopilot.lane.constants import LANE_BOUNDARY_MAX_JAGGEDNESS
    from beamng_autopilot.lane.pairing import _boundary_jaggedness

    jag = _boundary_jaggedness(
        _proj(R1_I31_RIGHT, R1_I31_POS, R1_I31_HEADING))
    assert jag is not None
    # the recorded value, not a lookalike
    assert abs(jag - 2.111) < 0.01
    assert jag > LANE_BOUNDARY_MAX_JAGGEDNESS


def test_recorded_smooth_right_boundary_is_kept():
    """r1 i=3: a real edge from the same run must survive the gate."""
    from beamng_autopilot.lane.constants import LANE_BOUNDARY_MAX_JAGGEDNESS
    from beamng_autopilot.lane.pairing import _boundary_jaggedness

    jag = _boundary_jaggedness(
        _proj(R1_I3_RIGHT, R1_I3_POS, R1_I3_HEADING))
    assert jag is not None
    assert abs(jag - 0.223) < 0.01
    assert jag < LANE_BOUNDARY_MAX_JAGGEDNESS


def test_jagged_right_edge_is_dropped_before_pairing_and_mirror():
    """The gate lives in the candidate collector, so the SINGLE-side
    mirror tail cannot re-select the same broken line.

    Before stage 31 both paths saw it; rejecting it only in
    ``_best_vision_pair`` would have left ``_best_single_boundary`` free
    to rebuild a ``mirror_right`` lane from it.

    The recorded line also fails the older alignment gate (its vertex
    scatter puts the local axis 66 deg off travel), so this asserts the
    OUTCOME - no right-mirror lane is published - rather than which gate
    fired first.  The dedicated jaggedness assertions are in the two
    recorded-geometry tests above.
    """
    debug = {}
    right = LaneMarking(world=R1_I31_RIGHT, pixels=R1_I31_RIGHT.copy(),
                        color="white", kind="solid", confidence=0.9)
    frame = pair_lane_markings([right], R1_I31_POS, R1_I31_HEADING,
                               debug=debug)
    assert frame is None
    assert debug.get("mode") != "mirror_right"


def test_a_jagged_but_aligned_right_edge_is_dropped_as_jagged():
    """Isolate the new gate: a RIGHT edge that is long, aligned and close
    enough for every older gate, but sawtooths laterally.

    Built as a clean forward axis with a sawtooth of the MEASURED amplitude
    and wavelength: r1 i=31 alternates 1.5 m laterally between vertices
    0.2-1.9 m apart.  The forward step is 1.0 m, so the PCA axis still
    points along travel and the OLD alignment gate passes - continuity is
    the only thing wrong with the line.
    """
    from beamng_autopilot.lane.constants import LANE_BOUNDARY_MAX_JAGGEDNESS
    from beamng_autopilot.lane.pairing import _boundary_jaggedness

    s = np.arange(3.0, 18.01, 1.0)
    lat = -2.6 + 0.75 * np.where(np.arange(len(s)) % 2 == 0, 1.0, -1.0)
    sawtooth = np.column_stack([s, lat])
    jag = _boundary_jaggedness(sawtooth)
    assert jag is not None and jag > LANE_BOUNDARY_MAX_JAGGEDNESS
    debug = {}
    mk = LaneMarking(world=sawtooth, pixels=sawtooth.copy(),
                     color="white", kind="solid", confidence=0.9)
    frame = pair_lane_markings([mk], np.zeros(3), 0.0, debug=debug)
    assert frame is None
    assert debug.get("collect_drops", {}).get("solid:jagged") == 1


def test_a_clean_tight_bend_is_not_treated_as_jagged():
    """Guards the 12 m window: a real tight bend sweeps sideways in the car
    frame, and must not be mistaken for a sawtooth."""
    from beamng_autopilot.lane.constants import LANE_BOUNDARY_MAX_JAGGEDNESS
    from beamng_autopilot.lane.pairing import _boundary_jaggedness

    theta = np.linspace(0.0, 0.55, 18)
    radius = 12.0
    bend = np.column_stack([radius * np.sin(theta),
                            radius - radius * np.cos(theta)])
    jag = _boundary_jaggedness(_proj(bend, np.zeros(2), 0.0))
    assert jag is not None
    assert jag < LANE_BOUNDARY_MAX_JAGGEDNESS


def test_too_few_vertices_is_not_judged():
    """``None`` means "cannot decide" - never "clean"."""
    from beamng_autopilot.lane.pairing import _boundary_jaggedness
    assert _boundary_jaggedness(np.zeros((3, 2))) is None
    # 4 vertices but every spacing below the ds floor
    tight = np.array([[0.0, 0.0], [0.1, 0.4], [0.2, 0.1], [0.3, 0.5]])
    assert _boundary_jaggedness(tight) is None


# --- U-31-3: the pairer must not manufacture a zigzag ----------------------
#
# Stage 31 live runs published a `lane_right` whose car-frame lateral
# offset sawtoothed by 1.5-1.9 m between points 0.5-0.7 m apart, while the
# RAW candidate was a smooth, 0.96-confidence line beside the car.  The
# zigzag was created by `_pair_world_geometry`: it chose the reference arc
# by vertex COUNT (so a `thin` skeleton at one vertex per 0.036 m beat a
# solid line twice its length), matched every reference station with an
# unconstrained global `argmin` (so adjacent stations could land on
# different teeth), and left the inverted matches in place.  These tests
# pin all three.

def _straight_pair_inputs(left_pts, right_pts):
    """Two world polylines -> the candidates `_pair_world_geometry` takes."""
    from beamng_autopilot.lane.pairing import _LineCandidate

    pos = np.zeros(2)
    fwd = np.array([1.0, 0.0])
    lft = np.array([0.0, 1.0])

    def mk(world):
        rel = np.asarray(world, dtype=float)[:, :2] - pos
        s = rel @ fwd
        lat = rel @ lft
        order = np.argsort(s)
        proj = np.column_stack([s[order], lat[order]])
        return _LineCandidate(
            proj=proj, span=float(proj[-1, 0] - proj[0, 0]), conf=0.9,
            kind="thin", color="white",
            med_lat=float(np.median(proj[:, 1])), score=0.7,
            world=np.asarray(world, dtype=float)[:, :2])

    return mk(left_pts), mk(right_pts), pos, fwd


def test_dense_skeleton_does_not_become_the_reference_arc():
    """The reference must be chosen by ARC LENGTH, not vertex count.

    A 12 m skeleton at 0.036 m spacing carries 334 vertices and a 40 m
    solid edge carries 27; counting vertices made the skeleton the
    reference and inverted which boundary defines the stations.
    """
    from beamng_autopilot.lane.pairing import (
        _pair_world_geometry, _polyline_arc_length)

    long_left = np.column_stack([np.arange(0.0, 40.01, 1.5),
                                 2.0 + np.zeros(27)])
    dense_right = np.column_stack([np.arange(4.0, 16.001, 0.036),
                                   -2.8 + np.zeros(334)])
    assert _polyline_arc_length(long_left) > _polyline_arc_length(dense_right)

    lc, rc, pos, fwd = _straight_pair_inputs(long_left, dense_right)
    geom = _pair_world_geometry(lc, rc, pos, fwd, 1.5, 18)
    assert geom is not None
    _s, _cw, lw, rw, valid = geom
    # The long straight line must appear as the LEFT boundary with its
    # own geometry; if the skeleton were the reference the left points
    # would sit at the skeleton's lateral offset instead.
    assert int(valid.sum()) >= 3
    assert np.allclose(lw[:, 1], 2.0, atol=0.05)


def test_scrambled_world_points_are_ordered_at_the_pairing_entry():
    """The call site must order: detector order is not order along paint.

    Pins the ``_order_as_chains`` call inside ``_pair_world_geometry`` -
    without it the raw detector sequence is measured for arc length, which
    is what doubled the arc on ``s34_live_r2 i=13`` (17.6 m walked for an
    8.2 m span) and let a stopped, in-lane car read as 0.291 m outside.
    """
    from beamng_autopilot.lane.pairing import _pair_world_geometry

    left = np.column_stack([np.arange(0.0, 12.01, 1.5), 2.0 + np.zeros(9)])
    right = np.column_stack([np.arange(0.0, 12.01, 1.5), -2.0 + np.zeros(9)])
    # Detector order: the far half first, then the near half.  A polyline
    # read in this order walks out 12 m, jumps back, and walks out again.
    scrambled = np.concatenate([left[5:], left[:5]])

    lc, rc, pos, fwd = _straight_pair_inputs(scrambled, right)
    geom = _pair_world_geometry(lc, rc, pos, fwd, 1.5, 18)
    assert geom is not None
    _s, _cw, lw, _rw, valid = geom
    # Ordered, the left boundary's consecutive steps stay on the 1.5 m
    # grid; left scrambled, the arc length doubles and the resampled
    # stations spread over twice the real span.
    steps = np.linalg.norm(np.diff(lw, axis=0), axis=1)
    assert steps.max() < 3.0, (
        f"pairing did not order its input: largest step {steps.max():.2f} m")
    span = float(lw[:, 0].max() - lw[:, 0].min())
    assert span < 13.0, (
        f"the fold doubled the boundary's span: {span:.2f} m over a 12 m "
        "marking")
    assert int(valid.sum()) >= 3


def test_a_dense_sawtooth_source_does_not_survive_pairing():
    """A 0.036 m sawtooth smoothed into a lane must not be re-created.

    This is the exact shape that reached the planner: dense vertices,
    metre-scale lateral swing, high confidence.  After the fix the
    published right boundary stays below the candidate-layer threshold.
    """
    from beamng_autopilot.lane.constants import LANE_BOUNDARY_MAX_JAGGEDNESS
    from beamng_autopilot.lane.pairing import (
        _boundary_jaggedness, _pair_world_geometry)

    long_left = np.column_stack([np.arange(0.0, 40.01, 1.5),
                                 2.0 + np.zeros(27)])
    sd = np.arange(4.0, 16.001, 0.036)
    lat = -2.8 + 0.8 * np.where(np.arange(len(sd)) % 2 == 0, 1.0, -1.0)
    dense_saw = np.column_stack([sd, lat])

    lc, rc, pos, fwd = _straight_pair_inputs(long_left, dense_saw)
    geom = _pair_world_geometry(lc, rc, pos, fwd, 1.5, 18)
    assert geom is not None
    _s, cw, _lw, rw, _valid = geom

    def to_car(world):
        rel = np.asarray(world, dtype=float)[:, :2] - pos
        return np.column_stack([rel @ fwd, rel @ np.array([0.0, 1.0])])

    right_jag = _boundary_jaggedness(to_car(rw))
    center_jag = _boundary_jaggedness(to_car(cw))
    assert right_jag is not None and center_jag is not None
    assert right_jag < LANE_BOUNDARY_MAX_JAGGEDNESS, right_jag
    assert center_jag < LANE_BOUNDARY_MAX_JAGGEDNESS, center_jag


def test_the_match_is_monotone_along_the_line():
    """A later station may never match an earlier point on the other line."""
    from beamng_autopilot.lane.pairing import _monotone_match

    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.0], [2.0, 0.0]])
    along = np.array([0.0, 1.0, 0.5, 2.0])
    out = _monotone_match(pts, along)
    # Station 2 stepped backwards; it must hold station 1's point.
    assert np.array_equal(out[2], out[1])
    # Genuinely monotone input is returned unchanged.
    mono = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    assert np.array_equal(_monotone_match(mono, np.array([0.0, 1.0, 2.0])),
                          mono)


def test_resample_keeps_a_real_bend_and_drops_vertex_wobble():
    """Resampling is interpolation, not smoothing: geometry survives."""
    from beamng_autopilot.lane.pairing import _resample_polyline

    theta = np.linspace(0.0, 0.55, 40)
    radius = 12.0
    bend = np.column_stack([radius * np.sin(theta),
                            radius - radius * np.cos(theta)])
    out = _resample_polyline(bend, 0.5)
    assert len(out) >= 3
    # Every resampled point still lies on the circle.
    r = np.hypot(out[:, 0], out[:, 1] - radius)
    assert np.allclose(r, radius, atol=0.02)

    # A vertex wobble at a period SHORTER than the resample step cannot
    # survive it: sampling a 0.1 m sawtooth at 1.5 m returns points on the
    # smooth trend.  (A wobble whose period is an exact multiple of the
    # step would alias instead - which is why the pairer's fix is a
    # resample of the reference grid and a MONOTONE match, not a claim
    # that resampling alone removes every zigzag.)
    xs = np.arange(0.0, 10.001, 0.05)
    wobble = np.column_stack(
        [xs, 0.6 * np.where(np.arange(len(xs)) % 2 == 0, 1.0, -1.0)])
    smooth = _resample_polyline(wobble, 1.5)
    # Successive resampled points no longer alternate sign every vertex.
    sign_changes = int(np.sum(np.diff(np.sign(smooth[:, 1])) != 0))
    raw_changes = int(np.sum(np.diff(np.sign(wobble[:, 1])) != 0))
    assert sign_changes < raw_changes


# --- chain ordering (stage 35) -------------------------------------------
# Live evidence 2026-12-01: s34_live_r2 i=13 published a `lane_left` whose
# points ran BACKWARDS along travel for 3.59 m, which made the car (stopped,
# 0.002 m of motion) read as 0.291 m off its lane.
#
# The fix is a PURE PERMUTATION - sort along the polyline's own principal
# axis.  A drop-the-outlier rule was implemented first (`d26643e`) and then
# withdrawn: measured against the seven recorded frames, sorting alone takes
# all five false crossings to 0.000 m with zero vertices lost, while logical
# "outliers" turn out to be the nearest real paint.  These tests pin that
# nothing is ever discarded.


def test_ordering_is_a_permutation_and_loses_no_vertex():
    """The whole point of withdrawing the drop rule: nothing disappears."""
    chain = np.array([[-182.739, 921.939], [-182.603, 921.832],
                      [-183.260, 921.922], [-186.818, 921.709],
                      [-186.714, 921.686], [-187.370, 921.780]])
    # 3.46 m from the chain, the point `d26643e` deleted as a "stray".
    near = np.array([[-179.147, 921.963]])
    pts = np.vstack([chain[:1], near, chain[1:]])     # detector order
    left, right = _order_as_chains(pts, chain[::-1])
    assert len(left) == len(pts), (
        f"ordering dropped vertices: kept {len(left)} of {len(pts)}")
    assert len(right) == len(chain)
    # Pure permutation: the same multiset of points, rounded to kill any
    # float noise from the sort (there should be none - argsort permutes).
    assert np.array_equal(np.sort(left, axis=0), np.sort(pts, axis=0)), \
        "ordering moved a vertex instead of permuting"


def test_a_dash_gap_near_the_endpoint_is_not_dropped():
    """A real dashed marking: 3.5 m gap to the next dash, kept as one line.

    This is the case that killed the drop rule.  In s34_live_r2 i=13 the
    vertex the rule removed sat 4.28 m from the ego with the SMALLEST
    along-track position (4.04 m) and the smallest lateral offset (1.41 m)
    of the whole chain - the nearest real paint ahead of a dash gap, i.e.
    exactly the vertex a lateral gate needs.  The gap here is 3.5 m in the
    middle of a sampled chain, so a neighbour-gap rule of the shape
    ``max(2.0, 3 * median)`` would delete both ends of the gap.
    """
    before = np.column_stack([np.arange(5, dtype=float) * 0.9, np.zeros(5)])
    after = np.column_stack([3.5 + np.arange(5, dtype=float) * 0.9,
                             np.zeros(5)])
    pts = np.vstack([before, after])
    left, _right = _order_as_chains(pts, pts.copy())
    assert len(left) == len(pts), (
        f"a 3.5 m dash gap lost vertices: kept {len(left)} of {len(pts)}")


def test_tightly_sampled_line_keeps_every_vertex():
    """A thin skeleton arrives one vertex per 0.036 m - nothing is stray."""
    xs = np.arange(0.0, 3.0, 0.036)
    pts = np.column_stack([xs, np.zeros_like(xs)])
    left, _right = _order_as_chains(pts, pts.copy())
    assert len(left) == len(pts), (
        "a densely sampled straight line lost vertices")


def test_a_hard_bend_is_not_mistaken_for_a_stray():
    """A real bend keeps every vertex."""
    theta = np.linspace(0.0, 1.2, 30)
    pts = np.column_stack([6.0 * np.sin(theta), 6.0 - 6.0 * np.cos(theta)])
    left, _right = _order_as_chains(pts, pts.copy())
    assert len(left) == len(pts), "a 69-degree bend lost vertices"


def test_chain_ordering_makes_a_reversed_polyline_walk_forward():
    """Detector order can run backwards; the chain must not.

    Reproduces the -3.59 m step: points 0 and 1 were swapped relative to
    the paint, so the polyline walked out and came back, doubling its arc
    length (17.6 m measured against an 8.2 m span).
    """
    forward = np.column_stack([np.arange(10, dtype=float) * 0.9,
                               np.zeros(10)])
    # The live shape: the polyline walked to the FAR end first, came back,
    # then continued.  That is what turned an 8.2 m span into 17.6 m of
    # arc - three points of the near end appear after the far end.
    scrambled = np.concatenate([forward[7:], forward[:7]])
    arc_raw = float(np.sum(np.linalg.norm(np.diff(scrambled, axis=0), axis=1)))
    arc_ok = float(np.sum(np.linalg.norm(np.diff(forward, axis=0), axis=1)))
    assert arc_raw > arc_ok * 1.3, (
        f"fixture does not reproduce the fold: {arc_raw:.2f} vs {arc_ok:.2f}")

    left, _right = _order_as_chains(scrambled, forward)
    steps = np.linalg.norm(np.diff(left, axis=0), axis=1)
    # A chain ordered along the paint has uniform spacing; a fold shows up
    # as one step several times the median.
    assert steps.max() < 3.0 * np.median(steps), (
        f"ordering left a folded step: max {steps.max():.2f} m "
        f"vs median {np.median(steps):.2f} m")


def test_the_real_in_lane_frame_reads_zero_after_the_fix():
    """End-to-end on the recorded geometry: 0.291 m -> 0.0, and a real
    crossing stays a real crossing.

    Coordinates are quoted from ``logs/stage16/s34_live_r2`` frame 13
    (``geometry_probe``): the car was stationary at (-174.971, 922.912)
    facing 3.0285 rad, and its front-left corner at (-177.259, 922.266)
    was 0.30 m INSIDE the left paint.  The recorded ``lane_left`` made
    ``boundary_lateral`` report +0.291 because its first segment ran
    backwards.
    """
    import math

    from beamng_autopilot.vehicle_body import (boundary_lateral,
                                              footprint_corners)

    lane_left = np.array([[-182.739, 921.939], [-179.147, 921.963],
                          [-182.603, 921.832], [-183.260, 921.922],
                          [-186.818, 921.709], [-186.714, 921.686],
                          [-187.370, 921.780], [-190.619, 919.846],
                          [-190.824, 921.539], [-190.928, 921.576]])
    car = np.array([-174.971, 922.912])
    heading = 3.0285
    fwd = np.array([math.cos(heading), math.sin(heading)])

    def worst(poly):
        out = 0.0
        for c in footprint_corners(car, heading):
            lat, cov = boundary_lateral(float(c[0]), float(c[1]), poly, fwd)
            if cov and lat > out:
                out = float(lat)
        return out

    # The defect: an in-lane car reads as 0.291 m outside the left paint.
    assert worst(lane_left) > 0.25, (
        "this fixture no longer reproduces the recorded false crossing")

    fixed, _ = _order_as_chains(lane_left, lane_left)
    assert worst(fixed) < 1e-6, (
        f"after ordering the in-lane corner still reads {worst(fixed):.3f} m")


def test_a_real_crossing_is_not_removed_by_the_fix():
    """Counter-example: s32_live_r1 i=16 must stay a crossing.

    That frame's ``lane_left`` has three vertices and the car's front-left
    corner really is 0.135 m over the paint.  Ordering must not touch it -
    otherwise the fix would be loosening a safety gate.
    """
    import math

    from beamng_autopilot.vehicle_body import (boundary_lateral,
                                              footprint_corners)

    lane_left = np.array([[-189.735, 921.662], [-192.621, 921.197],
                          [-195.542, 921.274]])
    car = np.array([-189.522, 922.695])
    heading = -2.8791
    fwd = np.array([math.cos(heading), math.sin(heading)])

    def worst(poly):
        out = 0.0
        for c in footprint_corners(car, heading):
            lat, cov = boundary_lateral(float(c[0]), float(c[1]), poly, fwd)
            if cov and lat > out:
                out = float(lat)
        return out

    before = worst(lane_left)
    fixed, _ = _order_as_chains(lane_left, lane_left)
    after = worst(fixed)
    assert before > 0.05, f"fixture is not a crossing any more ({before:.3f})"
    assert after == pytest.approx(before, abs=1e-9), (
        f"the fix changed a real crossing: {before:.3f} -> {after:.3f}")


def _long_thin_right(start_s: float, span_m: float) -> LaneMarking:
    """A right-hand thin line starting ``start_s`` ahead, with dense samples.

    ``_line`` spans only 5 m; a 35 m stage-36 edge has to be built with
    the same density the camera really produced (``near_n`` 16-32 points
    inside 6 m), otherwise the test would pass for the wrong reason.
    """
    s = np.concatenate([np.arange(start_s, 6.01, 0.08),
                        np.linspace(6.0, start_s + span_m, 24)])
    world = np.column_stack([s, np.full(len(s), -3.0)])
    return LaneMarking(world=world, pixels=world.copy(),
                       color="white", kind="thin", confidence=0.75)


def test_a_35m_thin_edge_keeps_a_readable_near_field():
    """s36_live_r1 i=30: the line IS beside the car, the sampling hid it.

    ``_overlap_stations`` spreads 18 stations over the whole 35 m span
    (2.06 m step), so ``s <= 6.0`` kept one vertex and
    ``_boundary_near_lat`` returned ``None`` - which made
    ``_trusted_thin_single`` refuse a perfectly readable edge, dropping
    the frame to the LiDAR lane and ``perception-unavailable``.  The raw
    projection had 16 points inside 6 m; the refinement may reproduce
    that, not invent it.
    """
    from beamng_autopilot.lane.tracking import _boundary_near_lat

    debug = {}
    frame = pair_lane_markings([_long_thin_right(4.8, 35.0)],
                               np.zeros(3), 0.0, debug=debug)
    assert frame is not None and frame.right is not None
    lat = _boundary_near_lat(frame.right, np.zeros(3), 0.0)
    assert lat is not None, "near field must be readable on a 35 m edge"
    assert abs(lat - (-3.0)) < 0.2


def test_a_far_only_thin_edge_still_has_no_near_field():
    """A line that starts at 20 m must NOT gain a near-field reading.

    The refinement is gated on the raw projection already holding two
    points with real extent inside ``LANE_SINGLE_NEAR_REQUIRE_M``; a far
    line has none.  Upstream already refuses this shape outright, so the
    contract here is the one the pre-change code had: the refinement must
    never turn a far line into a steerable one.
    """
    from beamng_autopilot.lane.tracking import _boundary_near_lat

    frame = pair_lane_markings([_long_thin_right(20.0, 20.0)],
                               np.zeros(3), 0.0, debug={})
    if frame is not None and frame.right is not None:
        assert _boundary_near_lat(frame.right, np.zeros(3), 0.0) is None


def test_a_line_that_only_clips_the_near_boundary_gets_no_refinement():
    """Two raw points 0.2 m apart are a clip, not a near-field reading."""
    from beamng_autopilot.lane.constants import LANE_NEAR_STATION_MIN_EXTENT_M
    from beamng_autopilot.lane.pairing import (
        _overlap_stations, _with_near_stations)

    s = np.concatenate([[5.8, 5.8 + LANE_NEAR_STATION_MIN_EXTENT_M * 0.4],
                        np.linspace(6.0, 40.0, 20)])
    proj = np.column_stack([s, np.full(len(s), -3.0)])
    base = _overlap_stations(5.8, 40.0, 0.5, 18)
    assert np.array_equal(_with_near_stations(proj, base), base)


def test_the_near_grid_does_not_inherit_the_far_station_step():
    """A coarse far step must not coarsen the near band again.

    ``pair_lane_markings`` defaults to ``station_step=1.5`` and the
    station cap spreads 18 of them over the whole span, which is how the
    35 m edge lost its near band in the first place.  Refining with the
    caller's step would reproduce the bug for any span/step pair that
    lands one vertex inside 6 m, so the near grid has its own resolution.
    """
    from beamng_autopilot.lane.pairing import (
        _overlap_stations, _with_near_stations)

    s = np.concatenate([np.arange(4.8, 6.01, 0.08),
                        np.linspace(6.0, 39.8, 24)])
    proj = np.column_stack([s, np.full(len(s), -3.0)])
    base = _overlap_stations(4.8, 39.8, 1.5, 18)
    out = _with_near_stations(proj, base)
    near = out[out <= 6.0]
    assert len(near) >= 3, "near band must be denser than the far step"
    assert float(np.max(np.diff(near))) < 1.0


def test_one_near_vertex_is_not_enough_for_refinement():
    """A single raw point inside the window is a boundary clip, not evidence.

    Only the ``len(near) >= 2`` gate keeps this a reading; without it the
    refinement would tile a dense grid across a band the projection never
    sampled, inventing near-field support for a far line.
    """
    from beamng_autopilot.lane.pairing import (
        _overlap_stations, _with_near_stations)

    s = np.concatenate([[5.9], np.linspace(6.0, 40.0, 20)])
    proj = np.column_stack([s, np.full(len(s), -3.0)])
    base = _overlap_stations(5.9, 40.0, 0.5, 18)
    assert np.array_equal(_with_near_stations(proj, base), base)


def test_a_two_point_near_band_is_still_refined():
    """``len(near) - 1`` collapsed to 1 here and skipped the refinement.

    A sparse 35 m line whose near band is just ``[4.5, 5.8]`` left a single
    station inside 6 m, yet the skip test read "1 >= 1" as already dense
    and returned early - ``_boundary_near_lat`` then kept returning
    ``None``.  The floor is ``max(2, len(near) - 1)``.
    """
    from beamng_autopilot.lane.pairing import (
        _overlap_stations, _with_near_stations)

    s = np.concatenate([[4.5, 5.8], np.linspace(12.0, 40.0, 12)])
    proj = np.column_stack([s, np.full(len(s), -3.0)])
    base = _overlap_stations(4.5, 40.0, 1.5, 18)
    out = _with_near_stations(proj, base)
    near = out[(out >= 0.0) & (out <= 6.0)]
    assert len(near) >= 2, "a two-point near band must be refined"


def test_refinement_never_places_a_station_behind_the_ego():
    """The near window is ``0.0 <= s <= 6.0``, matching ``_overlap_stations``.

    Without the lower bound a projection starting behind the car
    (``s = [-3, -1, 12..40]``) would be tiled with stations under and
    behind the ego, and ``_boundary_near_lat`` would read that as valid
    near-field evidence for a line that is not in front of the car.

    ``_single_mirror_frame`` already starts ``_overlap_stations`` at
    ``max(0.0, ...)``, so the base grid is not the risk - the risk is the
    refinement adding points of its own below zero.  The base here starts
    at zero exactly as the real caller's does.
    """
    from beamng_autopilot.lane.pairing import (
        _overlap_stations, _with_near_stations)

    s = np.concatenate([[-3.0, -1.0], np.linspace(12.0, 40.0, 12)])
    proj = np.column_stack([s, np.full(len(s), -3.0)])
    base = _overlap_stations(0.0, 40.0, 1.5, 18)
    out = _with_near_stations(proj, base)
    assert not np.any(out < 0.0), "no station may sit behind the ego"
    assert float(np.min(out)) >= 0.0


# --- stage 37: pseudo-yellow takeover and the mirror contradiction guard ---

def test_a_real_yellow_centre_line_is_not_skipped_when_an_axis_exists():
    """``axes`` non-empty must not hide a real centre line in ``cands``.

    ``pair_lane_markings`` iterated ONLY ``axes`` whenever the straddle
    merge produced any axis, so an un-straddled yellow centre line was
    skipped outright.  s37_live_r1 i=23 had both: a real near yellow line
    (med +4.32, near_n=2, conf 0.82) and a far shoulder artefact
    (med +0.71, start_s 11.6, near_n=0, conf 0.59).
    """
    straddle_l = _line(0.10, x0=4.0, x1=40.0, kind="solid", color="white")
    straddle_r = _line(-0.10, x0=4.0, x1=40.0, kind="solid", color="white")
    yellow = _line(2.00, x0=4.0, x1=40.0, kind="solid", color="yellow")
    debug = {}
    pair_lane_markings([straddle_l, straddle_r, yellow], np.zeros(3), 0.0,
                       debug=debug)
    assert debug["mode"] in ("pair", "centre_line_own_lane"), (
        f"a real centre line must still be reachable, got {debug['mode']}")


def test_a_far_only_low_confidence_yellow_fragment_cannot_lead():
    """The s37 shoulder artefact: near_n=0, start_s 11.6, conf 0.59.

    Promoting that to ``paired=True`` dragged the car further onto the
    shoulder instead of back to the real line.
    """
    shoulder = _line(-4.60, x0=11.6, x1=22.9, kind="solid", color="yellow")
    shoulder.confidence = 0.59
    debug = {}
    frame = pair_lane_markings([shoulder], np.zeros(3), 0.0, debug=debug)
    assert debug.get("mode") != "centre_line_own_lane", (
        "a far-only 0.59-confidence yellow fragment is not the centre line")
    assert frame is None or not frame.paired


def test_a_far_but_typed_and_confident_yellow_still_leads():
    """The relaxation is for CONFIDENT explicit paint, not for artefacts."""
    far = _line(1.60, x0=11.6, x1=26.0, kind="solid", color="yellow")
    far.confidence = 0.82
    debug = {}
    frame = pair_lane_markings([far], np.zeros(3), 0.0, debug=debug)
    assert debug.get("mode") == "centre_line_own_lane"
    assert frame is not None and frame.paired is True


def test_a_right_mirror_is_not_rejected_just_because_centre_paint_exists():
    """``_mirror_contradicts_centre`` compared ``_m`` against itself.

    For ``side < 0`` that made every right mirror contradict, as long as
    ANY other yellow/dashed candidate was present, so the protected right
    edge never produced a frame.
    """
    right_edge = _line(-1.90, x0=4.0, x1=20.0, kind="solid", color="white")
    # a yellow centre line far to the LEFT, consistent with this mirror
    centre = _line(4.90, x0=4.0, x1=20.0, kind="solid", color="yellow")
    debug = {}
    frame = pair_lane_markings([right_edge, centre], np.zeros(3), 0.0,
                               debug=debug)
    assert "mirror_reject" not in debug, (
        "a right mirror cannot contradict a centre line 4.9 m to the left")
    assert frame is not None and frame.paired is False


def test_the_right_mirror_guard_still_fires_on_a_paint_inside_the_lane():
    """A same-side paint that the mirror lands beyond must still veto.

    This is the guard's original 2026-09-19 job and the only shape where
    it is reachable: a white right edge at -3.00 with the yellow centre
    line at -1.20 BETWEEN the car and that edge.  Mirroring the edge half
    a lane leftward puts the centre at -1.25, which is on the far side of
    the paint's own centre (-2.95) - the car would be centred across the
    centre line.
    """
    right_edge = _line(-3.00, x0=4.0, x1=20.0, kind="solid", color="white")
    centre = _line(-1.20, x0=4.0, x1=20.0, kind="solid", color="yellow")
    debug = {}
    frame = pair_lane_markings([right_edge, centre], np.zeros(3), 0.0,
                               debug=debug)
    assert debug.get("mirror_reject") == "centre_contradiction(side=-1)", \
        f"right guard did not fire: {debug.get('mirror_reject')}"
    assert frame is None


def test_a_left_mirror_is_not_vetoed_by_a_paint_on_the_other_side():
    """A paint on the far side of the car cannot contradict a mirror.

    Offline-validator shape: a white left edge at +1.75 beside a yellow at
    -0.40.  ``_m <= 0`` for a ``side > 0`` mirror means the paint is a
    separate claim on the OTHER side of the ego, not this mirror's
    divider.  Comparing centres without that domain check vetoed the
    healthy left mirror (678 / 678 scanned geometries) and broke the
    offline validator.
    """
    left_edge = _line(1.75, x0=4.0, x1=20.0, kind="solid", color="white")
    centre = _line(-0.40, x0=4.0, x1=20.0, kind="solid", color="yellow")
    debug = {}
    frame = pair_lane_markings([left_edge, centre], np.zeros(3), 0.0,
                               debug=debug)
    assert debug.get("mirror_reject") is None, (
        f"a paint on the other side of the car vetoed the mirror: "
        f"{debug.get('mirror_reject')}")
    assert frame is not None and frame.paired is False


def test_a_genuine_own_lane_left_mirror_is_not_rejected():
    """The same comparison must let the healthy case through.

    Paint at +2.60, left edge at +0.90 - the mirror centre
    ``c_mirror = -0.85`` sits RIGHT of ``c_paint = +0.85``, i.e. in the
    own lane, so the guard must stay silent.
    """
    left_edge = _line(0.90, x0=4.0, x1=20.0, kind="solid", color="white")
    centre = _line(2.60, x0=4.0, x1=20.0, kind="solid", color="yellow")
    debug = {}
    frame = pair_lane_markings([left_edge, centre], np.zeros(3), 0.0,
                               debug=debug)
    assert debug.get("mirror_reject") is None, (
        f"a mirror inside the own lane was vetoed: {debug.get('mirror_reject')}")
    assert frame is not None and frame.paired is False


def test_a_far_fragment_without_near_support_cannot_kill_the_mirror():
    """``_has_paint_evidence`` protects the guard from the pavement edge.

    Live shape from ``s37_live_r2`` i=58: a 0.45-confidence yellow at
    ``med_lat=-1.58`` starting 11.2 m out with no near-field point, beside
    a 1.00-confidence white edge at ``+0.71``.  Once the guard compares
    centres (``c_mirror > c_paint``) that fragment WOULD veto the real
    mirror, so the evidence floor is what keeps the car moving.
    """
    spurious = _line(-1.58, x0=11.2, x1=18.8, kind="solid", color="yellow")
    spurious.confidence = 0.45
    white_edge = _line(0.71, x0=3.5, x1=18.8, kind="solid", color="white")
    white_edge.confidence = 1.0
    debug = {}
    frame = pair_lane_markings([spurious, white_edge], np.zeros(3), 0.0,
                               debug=debug)
    assert debug.get("mirror_reject") is None, (
        "a 0.45-confidence far fragment vetoed the real edge")
    assert frame is not None


def test_a_curved_line_cannot_veto_itself_through_its_own_far_arc():
    """Both sides of the guard must come from the same lateral read.

    ``edge_med`` arrives as ``_cand_side`` (the NEAR-FIELD median) but the
    loop read the whole-line ``med_lat``.  On a bend the far arc swings the
    whole-line median past the 0.8 m "skip the mirrored edge" window, so
    the line stopped recognising itself and was checked against its own
    far half: near -1.80 against whole-line -2.70 gave
    ``centre_contradiction(side=-1)`` and NO frame - a self-inflicted stop
    on every bend.
    """
    xs = np.arange(3.0, 24.5, 0.5)
    t = np.clip((xs - 9.0) / 12.0, 0.0, 1.0)
    world = np.column_stack([xs, -1.80 - 2.4 * t])
    curved = LaneMarking(world=world, pixels=world.copy(),
                         color="yellow", kind="solid", confidence=0.9)
    debug = {}
    frame = pair_lane_markings([curved], np.zeros(3), 0.0, debug=debug)
    assert debug.get("mirror_reject") is None, (
        f"a single curved line vetoed itself: {debug.get('mirror_reject')}")
    assert frame is not None and debug.get("mode") == "mirror_right"


def test_the_left_guard_is_reachable_on_a_mixed_white_lane():
    """The left veto is NOT dead code - it fires on plain white markings.

    A white solid edge at +3.80 with a white dashed line at +1.30 (6.5 m
    out, so ``_centre_line_best``'s 1.2 m band skips it) makes +3.80 the
    mirrored left edge.  The comparison reduces to ``edge > paint + 0.3``
    (the width cancels), and +3.80 > +1.30 + 0.3 means that edge is
    already across the divider - mirroring it centres the car on the
    oncoming side.
    """
    left_edge = _line(3.80, x0=4.0, x1=20.0, kind="solid", color="white")
    left_edge.confidence = 1.0
    inner = _line(1.30, x0=6.5, x1=20.0, kind="dashed", color="white")
    debug = {}
    frame = pair_lane_markings([left_edge, inner], np.zeros(3), 0.0,
                               debug=debug)
    assert debug.get("mirror_reject") == "centre_contradiction(side=1)", \
        f"left guard did not fire: {debug.get('mirror_reject')}"
    assert frame is None


def test_a_straddled_white_line_still_reaches_the_axis_selector():
    """An AXIS carries no colour/kind of its own, so the colour gate must
    not eat it.

    ``_axis_candidates`` stamps ``kind="axis"`` / ``color="axis"`` on the
    midpoint of two self-consistent edges of one straddled line.  When
    ``_centre_line_best`` required yellow/dashed, EVERY axis was skipped -
    and the straddle is exactly the case where the merged axis is the only
    centre-paint evidence, so pairing fell through to a low-confidence
    mirror (measured here: conf 0.29, ``paired=False``) instead of the
    centre line it had just resolved.
    """
    # A white line whose two edges straddle the ego: neither edge is
    # yellow or dashed, so only the merged axis can define the lane.
    edge_a = _line(0.12, x0=4.0, x1=14.0, kind="solid", color="white")
    edge_b = _line(-0.12, x0=4.0, x1=14.0, kind="solid", color="white")
    debug = {}
    frame = pair_lane_markings([edge_a, edge_b], np.zeros(3), 0.0,
                               debug=debug)
    assert debug["mode"] == "centre_line_own_lane", (
        f"the merged axis was not offered to the selector: {debug['mode']}")
    assert debug["paired"] is True
    assert frame is not None and frame.paired is True
    assert frame.confidence >= 0.70


def _single_cand(lat_profile, kind="thin", color="white", span=11.9):
    """Build the ``_LineCandidate`` the single-edge selector consumes."""
    from beamng_autopilot.lane.pairing import _LineCandidate
    s = np.linspace(0.5, span, len(lat_profile))
    proj = np.column_stack([s, np.asarray(lat_profile, dtype=float)])
    return _LineCandidate(proj=proj, span=float(span), conf=1.0, kind=kind,
                          color=color, med_lat=float(np.median(proj[:, 1])),
                          score=1.0)


def test_one_noisy_vertex_does_not_discard_a_healthy_right_boundary():
    """单个近场顶点抖动不得整条否决（s41 r1 连丢 59 帧的真因）。

    实测：s41 r1 停住后视野里只有一条 conf=1.0、span≈11.9 m 的 ``thin``
    白线，近场中位 -1.28 m。它被 ``np.any(near[:, 1] >= 0.2)`` 逐点判据
    杀掉——一个顶点读 +0.21 就整条丢弃，而 +0.19 就通过，0.02 m 的差别在
    像素量化噪声量级上。融合层于是只剩 LiDAR 单边（strict 永不接受），
    连续 59 帧 ``perception-unavailable``，车停在路上不动。

    判据改成"多数点越界"：真横跨车体的 blob 仍然被拒（中位落在错误一侧
    或过半近场点越界），单个噪声顶点不再有否决权。
    """
    from beamng_autopilot.lane.pairing import _best_single_boundary

    base = [-1.30, -1.28, -1.27, -1.26, -1.25, -1.24]
    assert _best_single_boundary([_single_cand(base)], -1) is not None
    for noise in (0.19, 0.21, 0.5):
        prof = list(base)
        prof[1] = noise
        assert _best_single_boundary([_single_cand(prof)], -1) is not None, (
            f"one vertex at {noise} killed the whole boundary again")


def test_a_boundary_that_really_crosses_the_car_is_still_rejected():
    """真横跨仍要拒：多数近场点在车的另一侧。

    放宽"任何一点"不等于放弃防护——blob 横跨车体时多半数点会越界。
    """
    from beamng_autopilot.lane.pairing import _best_single_boundary

    crossed = [0.5, 0.6, 0.7, 0.8, 0.5, 0.4]
    assert _best_single_boundary([_single_cand(crossed)], -1) is None


def test_the_mirror_side_sticks_instead_of_snapping_back_to_the_right():
    """镜像侧要有跨帧记忆（s42 r3 实测互切 5 次）。

    无状态时回退路径每帧都"先右后左"：右手边那条线只要有一帧掉出候选
    门槛，参考就跳到左线的镜像上，约一个车道宽之外，下一帧再跳回来。
    记忆只是**偏好**——上一帧那一侧这一帧没有可用候选时，另一侧仍会试。
    """
    mem: dict = {}
    # frame 1: only the left edge is visible -> must establish mirror_left
    d1: dict = {}
    f1 = pair_lane_markings([_line(2.3)], np.zeros(3), 0.0, debug=d1,
                            memory=mem)
    assert f1 is not None and d1.get("mode") == "mirror_left"
    assert mem.get("mirror_side") == 1

    # frame 2: both edges available, and this combination does NOT pair
    # (pinned by the next test) - so the fallback really runs, and without
    # memory it takes the right edge.
    d2: dict = {}
    f2 = pair_lane_markings([_line(2.3), _line(-4.0)], np.zeros(3), 0.0,
                            debug=d2, memory=mem)
    assert f2 is not None
    assert d2.get("mode") == "mirror_left", (
        "左手边还看得见，就不该跳到右手边去")
    assert d2.get("mirror_sticky") == 1
    assert mem.get("mirror_side") == 1


def test_without_memory_the_default_order_is_unchanged():
    """不传 ``memory`` 的调用者行为完全不变（右侧优先）。"""
    d: dict = {}
    f = pair_lane_markings([_line(2.3), _line(-4.0)], np.zeros(3), 0.0,
                           debug=d)
    assert f is not None and d.get("mode") == "mirror_right"
    assert "mirror_sticky" not in d


def test_the_sticky_preference_yields_when_that_side_disappears():
    """记忆只是偏好：那一侧这一帧没有候选，必须回退到另一侧。"""
    mem = {"mirror_side": 1}
    d: dict = {}
    f = pair_lane_markings([_line(-4.0)], np.zeros(3), 0.0, debug=d,
                           memory=mem)
    assert f is not None and d.get("mode") == "mirror_right"
    assert mem.get("mirror_side") == -1


def test_the_sticky_preference_keeps_the_right_side_when_both_are_visible():
    """记忆对两侧必须对称：上一帧用的是右侧，本帧两侧都有线时仍应先试右侧。

    这正是写反的逻辑唯一会出错的情况（上一帧用左侧时，「把顺序整个颠倒」
    碰巧得到正确结果，所以原有的三条黏性测试全绿却抓不到它）：
    原实现条件一满足就 ``order.reverse()``，上一帧为右侧时反而先试左侧，
    只要左侧可用就把记忆改成左侧，此后再也回不到右侧。
    """
    mem = {"mirror_side": -1}
    d: dict = {}
    f = pair_lane_markings([_line(2.3), _line(-4.0)], np.zeros(3), 0.0,
                           debug=d, memory=mem)
    assert f is not None and d.get("mode") == "mirror_right", (
        "上一帧用的是右侧，本帧右侧仍可见，就不该跳到左侧去")
    assert d.get("mirror_sticky") == -1
    assert mem.get("mirror_side") == -1


def test_the_sticky_preference_yields_to_the_left_when_the_right_disappears():
    """对称的另一面：上一帧用右侧、本帧只有左侧，必须回退到左侧。"""
    mem = {"mirror_side": -1}
    d: dict = {}
    f = pair_lane_markings([_line(2.3)], np.zeros(3), 0.0, debug=d,
                           memory=mem)
    assert f is not None and d.get("mode") == "mirror_left"
    assert mem.get("mirror_side") == 1


def test_the_mirror_sticky_default_stays_off_until_beaten_live():
    """实车 A/B 判定：黏性默认必须关着（数据见 fsd_stack 里的注释）。

        sticky ON   里程 35.4 / 10.8 / 74.0 m   no drivable 62% / 85% / 48%
        sticky OFF  里程 73.7 / 75.3 / 70.0 m   no drivable 31% / 12% / 41%

    "不再来回切"和"钉死在了错的一侧"从外面看是同一个现象。0 次切换听
    起来是稳，实际是把参考钉偏了一个车道宽，停车帧翻倍、里程腰斩。
    这条测试是棘轮：要改回默认开，必须带着新的实车 A/B 数据来改它。
    """
    from beamng_autopilot import fsd_stack

    assert fsd_stack._PAIR_MIRROR_STICKY is False, (
        "镜像黏性默认开过，实车 A/B 判定它更差；见 fsd_stack 注释")
