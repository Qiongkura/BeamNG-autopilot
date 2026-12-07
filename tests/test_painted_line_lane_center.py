"""Unit tests for perception-only painted-line lane placement.

``painted_line_lane_center`` measures the painted line's lateral offset
from the semantic mask (left = +) and returns the world position that
puts the car 1.5 m to the RIGHT of that line - no map-centre / offset
constant.  The CV back-projection (``_mask_to_markings``) is faked here
so the tests exercise the selection / confidence / shift logic directly.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from beamng_autopilot.vision import lanes
from beamng_autopilot.vision.lanes import (
    LaneMarking,
    painted_lane_reference,
    painted_line_direction,
    painted_line_lane_center,
    polyline_dir_at,
)


class _Sem:
    def __init__(self, masks):
        self.masks = masks


def _fake_masks_to_markings(markings):
    def _inner(*_a, **_k):
        return markings
    return _inner


def _line(lat, pos=(10.0, 20.0), kind="solid", n=20):
    """One LaneMarking: a straight painted line at lateral ``lat`` (left=+)."""
    px, py = pos
    lon = np.linspace(2.0, 14.0, n)
    world = np.column_stack([px + lon, py + np.full(n, lat)])
    return LaneMarking(world=world, pixels=world.copy(), color="white",
                       kind=kind, confidence=0.9)


@pytest.fixture(autouse=True)
def _restore_mask_to_markings():
    """Put the real extractor back after every test in this file.

    The tests below assign ``lanes._mask_to_markings`` directly.  Nothing
    undid that, so the fake of whichever test ran last stayed in place for
    every later test in the process, and the first one to call the real
    extractor on a frame of its own read a line painted at (10, 20).
    """
    real = lanes._mask_to_markings
    yield
    lanes._mask_to_markings = real


def test_moves_car_into_own_lane_from_line():
    """Line 3 m left -> target 1.5 m right of the line (lane centre)."""
    lanes._mask_to_markings = _fake_masks_to_markings([_line(3.0)])
    tgt = painted_line_lane_center(_Sem({"line": np.zeros((8, 8), np.uint8)}),
                                   cam_model=None,
                                   pos=(10.0, 20.0, 1.5), heading=0.0)
    assert tgt is not None
    assert abs(tgt[0] - 10.0) < 1e-6
    assert abs(tgt[1] - 21.5) < 1e-6  # line 3 m left -> move right 1.5 m


def test_no_line_mask_returns_none():
    lanes._mask_to_markings = _fake_masks_to_markings([])
    assert painted_line_lane_center(_Sem({"road": np.zeros((8, 8), np.uint8)}),
                                    cam_model=None,
                                    pos=(10.0, 20.0, 1.5), heading=0.0) is None


def test_ambiguous_edges_on_both_sides_returns_none():
    """Edge lines on both sides cancel to a bogus centre; must bail out."""
    lanes._mask_to_markings = _fake_masks_to_markings(
        [_line(-2.0), _line(2.0)])
    assert painted_line_lane_center(_Sem({"line": np.zeros((8, 8), np.uint8)}),
                                    cam_model=None,
                                    pos=(10.0, 20.0, 1.5), heading=0.0) is None


def test_double_yellow_midpoint_places_ego_right():
    """Ego ON double paint (±0.3 m): centre=midpoint, target 1.5 m right."""
    lanes._mask_to_markings = _fake_masks_to_markings(
        [_line(-0.3), _line(0.3)])
    tgt = painted_line_lane_center(_Sem({"line": np.zeros((8, 8), np.uint8)}),
                                   cam_model=None,
                                   pos=(10.0, 20.0, 1.5), heading=0.0)
    assert tgt is not None
    # midpoint lat 0 -> shift +1.5 m right (heading 0, right = -y)
    assert abs(tgt[0] - 10.0) < 1e-6
    assert abs(tgt[1] - 18.5) < 1e-6


def test_yellow_rgb_unions_into_line_mask():
    """HSV yellow pixels join the LINE channel when rgb is provided."""
    from beamng_autopilot.vision.yellow_line_mask import yellow_line_mask

    h, w = 120, 160
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    # asphalt-ish background
    rgb[:] = (80, 80, 80)
    # yellow band in lower half (OpenCV HSV H~25, high S)
    rgb[h // 2:] = (200, 180, 20)
    ym = yellow_line_mask(rgb)
    assert ym.any()
    called = {}

    def _fake(markings):
        def _inner(mask, *a, **k):
            called["mask_sum"] = int(np.asarray(mask).sum())
            return markings
        return _inner

    lanes._mask_to_markings = _fake([_line(3.0)])
    tgt = painted_line_lane_center(
        _Sem({"line": np.zeros((h, w), np.uint8)}),
        cam_model=None, pos=(10.0, 20.0, 1.5), heading=0.0, rgb=rgb)
    assert tgt is not None
    assert called["mask_sum"] > 0


def test_already_in_lane_no_teleport():
    """Line 1.6 m left -> shift 0.1 m < deadband; return current pose."""
    lanes._mask_to_markings = _fake_masks_to_markings([_line(1.6)])
    tgt = painted_line_lane_center(_Sem({"line": np.zeros((8, 8), np.uint8)}),
                                   cam_model=None,
                                   pos=(10.0, 20.0, 1.5), heading=0.0)
    assert tgt is not None
    assert abs(tgt[0] - 10.0) < 1e-6
    assert abs(tgt[1] - 20.0) < 1e-6


def test_clamps_lateral_shift():
    lanes._mask_to_markings = _fake_masks_to_markings([_line(1.0)])
    tgt = painted_line_lane_center(
        _Sem({"line": np.zeros((8, 8), np.uint8)}),
        cam_model=None, pos=(10.0, 20.0, 1.5), heading=0.0,
        max_shift_m=0.5)
    assert tgt is not None
    assert abs(tgt[1] - 19.5) < 1e-6  # clamped to 0.5 m right


def test_ignores_non_line_kinds_and_far_lats():
    lanes._mask_to_markings = _fake_masks_to_markings([_line(1.0, kind="unknown")])
    assert painted_line_lane_center(_Sem({"line": np.zeros((8, 8), np.uint8)}),
                                    cam_model=None,
                                    pos=(10.0, 20.0, 1.5), heading=0.0) is None
    lanes._mask_to_markings = _fake_masks_to_markings([_line(4.5)])
    assert painted_line_lane_center(_Sem({"line": np.zeros((8, 8), np.uint8)}),
                                    cam_model=None,
                                    pos=(10.0, 20.0, 1.5), heading=0.0) is None


def _heading_line(angle_deg, lat, pos=(10.0, 20.0), n=24,
                  lon0=2.0, lon1=14.0):
    """A straight painted line at lateral ``lat`` rotated by ``angle_deg``."""
    a = math.radians(float(angle_deg))
    u = np.array([math.cos(a), math.sin(a)])
    lon = np.linspace(lon0, lon1, n)
    base = np.asarray(pos[:2], dtype=float) + np.array([0.0, lat])
    world = base[None, :] + lon[:, None] * u[None, :]
    return LaneMarking(world=world, pixels=world.copy(), color="white",
                       kind="solid", confidence=0.9)


def test_painted_line_direction_straight_ahead():
    """Line running straight ahead -> the stop ray points along travel."""
    lanes._mask_to_markings = _fake_masks_to_markings(
        [_heading_line(0.0, 1.0)])
    d = painted_line_direction(_Sem({"line": np.zeros((8, 8), np.uint8)}),
                               cam_model=None,
                               pos=(10.0, 20.0, 1.5), heading=0.0)
    assert d is not None
    assert abs(d[0] - 1.0) < 1e-6
    assert abs(d[1]) < 1e-6


def test_painted_line_direction_follows_bend():
    """Line bending 30 deg right -> direction carries that yaw."""
    lanes._mask_to_markings = _fake_masks_to_markings(
        [_heading_line(30.0, 1.0)])
    d = painted_line_direction(_Sem({"line": np.zeros((8, 8), np.uint8)}),
                               cam_model=None,
                               pos=(10.0, 20.0, 1.5), heading=0.0)
    assert d is not None
    assert abs(d[1] / max(1e-9, abs(d[0])) - math.tan(math.radians(30.0))) \
        < 0.05
    assert d[0] > 0.0


def test_painted_line_direction_no_line_returns_none():
    lanes._mask_to_markings = _fake_masks_to_markings([])
    assert painted_line_direction(_Sem({"road": np.zeros((8, 8), np.uint8)}),
                                  cam_model=None,
                                  pos=(10.0, 20.0, 1.5), heading=0.0) is None


def test_painted_line_direction_scattered_returns_none():
    """Dis-agreeing line points (no clear lane heading) must bail out."""
    lanes._mask_to_markings = _fake_masks_to_markings([_heading_line(
        90.0, 0.0, lon0=-4.0, lon1=4.0)])
    assert painted_line_direction(_Sem({"line": np.zeros((8, 8), np.uint8)}),
                                  cam_model=None,
                                  pos=(10.0, 20.0, 1.5), heading=0.0) is None


def test_polyline_dir_at_local_heading():
    """Nearest-segment heading of a lane centreline at the ego."""
    r = np.column_stack([
        np.linspace(0.0, 20.0, 21),
        np.full(21, 20.0),
    ])
    d = polyline_dir_at(r, (10.0, 20.0))
    assert d is not None
    assert abs(d[0] - 1.0) < 1e-9
    assert abs(d[1]) < 1e-9
    assert polyline_dir_at(r[:2], (10.0, 20.0)) is None


def test_two_same_side_lines_at_spawn_use_nearest_centre_line() -> None:
    """At a road-graph-node spawn the ego sits at the road centre and
    sees two same-road lines: nearest line is the centre line, farther
    line is the left edge.  Resolve the pair for perception-only lane
    placement instead of rejecting it as a straddle."""
    lanes._mask_to_markings = _fake_masks_to_markings(
        [_line(-0.35), _line(3.25)])
    tgt = painted_line_lane_center(
        _Sem({"line": np.zeros((8, 8), np.uint8)}),
        cam_model=None, pos=(10.0, 20.0, 1.5), heading=0.0)
    assert tgt is not None
    # heading 0 uses +left as -y in world; target is ~1.85m to the
    # right of the centre line (-0.35 -> -2.20 in this coordinate setup)
    assert tgt[1] < 19.0


# --- painted_lane_reference (strict perception-only lane reference) -----
def test_painted_lane_reference_converges_to_perceived_lane_centre():
    """Line 1.0 m left -> the reference tilts right toward the own lane."""
    lanes._mask_to_markings = _fake_masks_to_markings([_line(1.0)])
    ref = painted_lane_reference(
        _Sem({"line": np.zeros((8, 8), np.uint8)}),
        cam_model=None, pos=(10.0, 20.0, 1.5), heading=0.0)
    assert ref is not None
    assert ref.shape[1] == 2 and len(ref) >= 4
    # anchored at the ego
    assert np.allclose(ref[0], (10.0, 20.0), atol=1e-6)
    # forward along the perceived travel direction ...
    head = ref[1] - ref[0]
    assert head[0] > 0.0
    # ... tilted toward the perceived own-lane centre (right = -y here)
    assert head[1] < 0.0
    assert (np.diff(ref[:, 0]) > 0.0).all()


def test_painted_lane_reference_centred_ego_keeps_lane_direction():
    """Line 1.5 m left = already centred (lane-centre deadband) but the
    direction is still measurable: keep the offset and follow the line."""
    lanes._mask_to_markings = _fake_masks_to_markings([_line(1.5)])
    ref = painted_lane_reference(
        _Sem({"line": np.zeros((8, 8), np.uint8)}),
        cam_model=None, pos=(10.0, 20.0, 1.5), heading=0.0)
    assert ref is not None
    head = ref[1] - ref[0]
    assert abs(head[1]) < 1e-6            # no lateral pull when centred
    assert head[0] > 0.0


def test_painted_lane_reference_follows_bend():
    """A line bending 30 deg right carries that yaw into the reference."""
    lanes._mask_to_markings = _fake_masks_to_markings(
        [_heading_line(30.0, 1.0)])
    ref = painted_lane_reference(
        _Sem({"line": np.zeros((8, 8), np.uint8)}),
        cam_model=None, pos=(10.0, 20.0, 1.5), heading=0.0)
    assert ref is not None
    head = ref[3] - ref[0]
    assert head[0] > 0.0
    assert head[1] / head[0] > 0.3        # ~tan(30) plus the lane pull


def test_painted_lane_reference_none_without_line():
    lanes._mask_to_markings = _fake_masks_to_markings([])
    assert painted_lane_reference(
        _Sem({"road": np.zeros((8, 8), np.uint8)}),
        cam_model=None, pos=(10.0, 20.0, 1.5), heading=0.0) is None


def test_painted_lane_reference_none_when_direction_unmeasurable():
    """A line across the road (stop line) cannot define the travel
    direction; strict perception must degrade instead of guessing."""
    lanes._mask_to_markings = _fake_masks_to_markings([_heading_line(
        90.0, 0.0, lon0=-4.0, lon1=4.0)])
    assert painted_lane_reference(
        _Sem({"line": np.zeros((8, 8), np.uint8)}),
        cam_model=None, pos=(10.0, 20.0, 1.5), heading=0.0) is None


def test_straddle_dashed_paint_right_of_car_moves_right():
    """Car spawned LEFT of a dashed centre paint (teleport lands on the
    road node): the paint reads ~1.4 m to the RIGHT and a white edge
    further left.  The own lane is across the broken line to the right,
    so the placement target moves the car right past the paint."""
    left_edge = _line(3.9, kind="solid")             # road's left edge (inside max_lat 4.0)
    centre = _line(-1.44, kind="dashed")             # centre paint, right of ego
    tgt = painted_line_lane_center(
        _Sem({"line": np.zeros((8, 8), np.uint8)}), cam_model=None,
        pos=(10.0, 20.0, 1.5), heading=0.0,
        marks=[left_edge, centre])
    assert tgt is not None
    # shift is clipped at max_shift_m=2.5 to the right
    assert tgt[1] - 20.0 < -2.0


def test_straddle_solid_paint_right_of_car_still_refused():
    """A SOLID near line on the right is not a legal convergence: keep the
    refusal so placement never plans across a solid centre line."""
    left_edge = _line(3.9, kind="solid")
    centre = _line(-1.44, kind="solid")
    tgt = painted_line_lane_center(
        _Sem({"line": np.zeros((8, 8), np.uint8)}), cam_model=None,
        pos=(10.0, 20.0, 1.5), heading=0.0,
        marks=[left_edge, centre])
    assert tgt is None
