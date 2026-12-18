"""Offline tests for the FSD-style layered planner (planning/)."""

from __future__ import annotations

import math
import numpy as np
from pathlib import Path

import pytest

from beamng_autopilot.occupancy import OccupancyGrid
from beamng_autopilot.planning import (
    Constraints,
    CandidateSet,
    Scene,
    cost_collision,
    cost_curvature,
    cost_lane_align,
    corridor_free_band,
    sample_arc,
    sample_lane_shift,
    select_trajectory,
)
from beamng_autopilot.perception import Obstacle


def _scene(grid_origin=(0.0, 0.0), heading=0.0, route=None):
    grid = OccupancyGrid(60, 60, 0.5)
    grid.origin = grid_origin
    grid.heading = heading
    xs = np.linspace(0, 30, 31)
    if route is None:
        route = np.column_stack([xs, np.zeros_like(xs)])
    return Scene(pos=np.array([0.0, 0.0]), heading=heading,
                 grid=grid, route=route)


def test_arc_fan_produces_multiple_candidates() -> None:
    cs = sample_arc([0.0, 0.0], 0.0, speed=10.0, max_steer=0.5)
    assert len(cs) >= 5
    for c in cs.candidates:
        assert c.path.shape[0] >= 3
        assert c.path.shape[1] == 2
    # the middle (near-straight) candidate makes the full horizon
    straight = min(cs.candidates,
                   key=lambda c: abs(float(c.meta.get("steer", 0))))
    assert straight.path.shape[0] >= 20


def test_arc_curvature_signs_differ() -> None:
    cs = sample_arc([0.0, 0.0], 0.0, speed=10.0, max_steer=0.5, n_curv=7)
    ends = {float(c.path[-1, 1]) for c in cs.candidates}  # lateral endpoint
    assert any(e > 1.0 for e in ends) and any(e < -1.0 for e in ends)


def test_lane_shift_reference_rejoins_route() -> None:
    ref = np.column_stack([np.linspace(0, 30, 31), np.zeros(31)])
    cs = sample_lane_shift(ref, offsets=(2.0, -2.0), blend_m=6.0, ahead_m=20.0)
    assert len(cs) >= 2
    for c in cs.candidates:
        # the far end of the shifted path should be back near the route
        assert abs(float(c.path[-1, 1])) < 0.6, c.path[-1]


def test_cost_collision_free_and_blocked() -> None:
    sc = _scene()
    sc.grid.origin = (0.0, 0.0)
    sc.grid.mark_obstacle_region(6.0, 0.0, 1.0, 1.0)
    # clean path runs clear of the box (y = 3 m away)
    clean = np.column_stack([np.linspace(0, 10, 20), np.full(20, 3.0)])
    # blocked path runs straight through the box at (6, 0)
    through = np.column_stack([np.linspace(0, 10, 20), np.zeros(20)])
    assert cost_collision(sc, clean) < 0.5
    assert cost_collision(sc, through) >= 0.5


def test_cost_curvature_straight_low_curvy_high() -> None:
    straight = np.column_stack([np.linspace(0, 10, 20), np.zeros(20)])
    curve = np.column_stack([
        np.cos(np.linspace(0, np.pi / 2, 20)) * 10,
        np.sin(np.linspace(0, np.pi / 2, 20)) * 10])
    assert cost_curvature(straight) < cost_curvature(curve)


def test_cost_curvature_near_duplicate_vertex_is_not_a_hairpin() -> None:
    """A sampling artefact must not outrank a real bend.

    The reference line is re-anchored at the car, so the first two samples
    can land a few centimetres apart.  Dividing the turn angle by that
    short INCOMING edge made an 79 deg kink over 6.5 cm read as 21 rad/m:
    the measured lane-centre candidate paid 0.700 (w=0.5) on the 2026-11-29
    probe replay (i=36-38) and 21.45 at i=2, against a genuine hairpin
    paying far less.  The denominator must be the longer edge.
    """
    # 5 m of straight, then a 79 deg turn packed into a 7 cm edge, then
    # 2 m of straight: geometry that a path sampler, not a road, produces.
    art = np.array([
        [0.00, 0.00], [5.00, 0.00], [5.065, 0.00], [5.10, 0.71],
        [5.20, 1.60], [5.30, 2.50], [5.40, 3.40], [5.50, 4.30],
    ])
    # a genuine 90 deg bend with 1 m edges - real curvature
    real = np.array([
        [0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0],
        [3.0, 1.0], [3.0, 2.0], [3.0, 3.0], [3.0, 4.0],
    ])
    a = cost_curvature(art)
    r = cost_curvature(real)
    # The artefact bend IS geometrically sharp (79 deg over 0.71 m), so it
    # is legitimately comparable to a real bend - what it must not do is
    # cost 21 rad/m worth of the 5.0 collision weight.
    assert a < 1.0, f"artefact vertex still dominates: {a:.3f}"
    assert a < 4.0 * r, (
        f"artefact {a:.3f} dwarfs a real bend {r:.3f} "
        f"(ratio {a / r:.1f}x)")


def test_cost_curvature_is_invariant_to_vertex_subsampling() -> None:
    """Splitting a segment in two must not change the curvature estimate.

    The per-vertex cost is a rate (rad/m), so adding a collinear midpoint
    adds a zero-angle vertex and leaves the mean unchanged - but only when
    the angle is divided by a length that does not collapse with the new
    short edge.
    """
    base = np.column_stack([np.linspace(0, 6, 7), np.zeros(7)])
    densified = np.column_stack([np.linspace(0, 6, 13), np.zeros(13)])
    assert abs(cost_curvature(base) - cost_curvature(densified)) < 1e-9


def test_cost_lane_align_measures_deviation() -> None:
    sc = _scene()
    on_lane = np.column_stack([np.linspace(0, 20, 20), np.zeros(20)])
    off_lane = np.column_stack([np.linspace(0, 20, 20), np.full(20, 3.0)])
    assert cost_lane_align(sc, on_lane) < 0.5
    assert cost_lane_align(sc, off_lane) >= 2.5


def test_progress_cost_stops_growing_once_the_path_is_long_enough() -> None:
    """A long path must not be penalised for being long.

    ``+w_progress * length`` charged the 26 m lane centre 0.204 more than
    the 6 m arc, which decided frames 36/41/70 on the 2026-11-29 replay.
    The term is now a shortfall against ``progress_cap_m``, so past the cap
    it is flat: two paths that both reach the horizon cost the same.
    """
    sc = _scene()
    cons = Constraints(w_collision=0.0, w_curvature=0.0, w_lane_align=0.0,
                       w_progress=0.01)
    cap = cons.progress_cap_m
    short = np.column_stack([np.linspace(0, 6.0, 7), np.zeros(7)])
    at_cap = np.column_stack([np.linspace(0, cap, 21), np.zeros(21)])
    longer = np.column_stack([np.linspace(0, cap + 10.0, 31), np.zeros(31)])
    from beamng_autopilot.planning.trajectory import Candidate

    c_short, _ = cons.score(sc, Candidate(path=short))
    c_at, _ = cons.score(sc, Candidate(path=at_cap))
    c_long, _ = cons.score(sc, Candidate(path=longer))
    # short pays the 14 m it falls short; the two long ones pay nothing
    assert c_short > c_at, (c_short, c_at)
    assert abs(c_at - c_long) < 1e-9, (c_at, c_long)
    assert c_at < 0.05, c_at


def test_a_lane_centre_path_is_not_outbid_by_a_shorter_arc() -> None:
    """The measured failure: 6 m arc cheaper than a 26 m lane centre.

    At i=70 the lane-centre candidate cost 0.0014 before progress against
    the arc's 0.179, yet the arc won because it was 15.7 m instead of
    38.3 m.  Short-and-straight must not beat long-and-on-lane.
    """
    sc = _scene()
    sc.grid.origin = (0.0, 0.0)
    cons = Constraints(w_collision=0.0, w_curvature=0.0, w_lane_align=0.0,
                       w_progress=0.01)
    from beamng_autopilot.planning.trajectory import Candidate

    arc = np.column_stack([np.linspace(0, 6.0, 7), np.zeros(7)])
    lane = np.column_stack([np.linspace(0, 38.0, 39), np.zeros(39)])
    c_arc, _ = cons.score(sc, Candidate(path=arc))
    c_lane, _ = cons.score(sc, Candidate(path=lane))
    assert c_lane <= c_arc, (
        f"lane centre {c_lane:.4f} still loses to a 6 m arc {c_arc:.4f}")


def test_selector_picks_clear_path_over_blocked() -> None:
    sc = _scene()
    sc.grid.origin = (0.0, 0.0)
    # block straight ahead
    sc.grid.mark_obstacle_region(5.0, 0.0, 0.7, 1.5)
    arc = sample_arc([0.0, 0.0], 0.0, speed=8.0, max_steer=0.6, n_curv=9)
    cons = Constraints(w_collision=5.0, w_curvature=0.5, w_lane_align=0.0)
    best, meta = select_trajectory(sc, arc, cons)
    assert best is not None
    # the chosen path must avoid the occupied cell at (5, 0): no sample
    # of the selected path may land inside it
    from beamng_autopilot.planning.constraints import _path_infractions
    bad, _ = _path_infractions(sc, best)
    assert bad == 0, f"selected path hits obstacle: {bad} infractions"


def test_selector_full_blockage_returns_none() -> None:
    sc = _scene()
    sc.grid.origin = (0.0, 0.0)
    # an enormous wall covering the whole forward corridor (wider than the
    # fan's lateral reach and the grid itself) leaves no feasible path
    sc.grid.mark_obstacle_region(3.0, 0.0, 50.0, 50.0)
    arc = sample_arc([0.0, 0.0], 0.0, speed=8.0, max_steer=0.6, n_curv=9)
    cons = Constraints(w_lane_align=0.0)
    best, meta = select_trajectory(sc, arc, cons)
    assert best is None
    assert "no feasible" in meta["why"]


def test_selector_hold_heading_when_clutter_but_corridor_free() -> None:
    """All arcs blocked by side clutter; open band -> ego-anchored hold."""
    from beamng_autopilot.planning.trajectory import Candidate

    sc = _scene()
    cons = Constraints(w_lane_align=0.0)

    class _AllBad:
        def __init__(self):
            self.candidates = [
                Candidate(path=np.array([[0.0, 0.0], [1.0, 5.0],
                                         [2.0, 10.0]]))]

        def __len__(self):
            return 1

    # Make the only candidate infeasible via a custom scorer wrap
    class _Reject:
        def score(self, scene, cand):
            return 0.0, False

    best, meta = select_trajectory(sc, _AllBad(), _Reject())
    assert best is not None
    assert meta["why"] == "fallback_hold_heading"
    assert best.shape[0] >= 2
    assert abs(best[0, 0]) < 1e-9 and abs(best[0, 1]) < 1e-9


def test_selector_hold_heading_when_path_low_occupancy() -> None:
    """Corridor scan false-blocks, but hold path is clear -> still return."""
    from beamng_autopilot.planning.trajectory import Candidate

    sc = _scene()
    # Side walls that may close corridor bands but leave the +x lane open
    sc.grid.mark_obstacle_region(8.0, 4.0, 8.0, 1.0)
    sc.grid.mark_obstacle_region(8.0, -4.0, 8.0, 1.0)

    class _Reject:
        def score(self, scene, cand):
            return 0.0, False

    class _One:
        def __init__(self):
            self.candidates = [Candidate(path=np.array(
                [[0.0, 0.0], [5.0, 0.2], [10.0, 0.0]]))]

        def __len__(self):
            return 1

    best, meta = select_trajectory(sc, _One(), _Reject())
    assert best is not None
    assert meta["why"].startswith("fallback_hold_heading")
    assert meta.get("hold_occ_frac", 0.0) < 0.2


def test_selector_hold_heading_follows_sensor_lane_before_body_cross():
    """A curved sensor lane must beat a straight hold path at its edge."""
    from beamng_autopilot.planning.trajectory import Candidate
    from beamng_autopilot.planning.constraints import body_lane_cross_dist_m

    grid = OccupancyGrid(60, 60, 0.5)
    grid.drivable[:] = 1
    grid.observed[:] = 1
    lane = np.array([[0.0, 0.0], [3.0, 0.5], [6.0, 2.0],
                     [8.0, 4.0]], dtype=float)
    left = lane + np.array([0.0, 2.0])
    right = lane - np.array([0.0, 2.0])
    scene = Scene(pos=np.array([0.0, 0.0]), heading=0.0, grid=grid,
                  route=lane, lane_ref=lane, lane_left=left,
                  lane_right=right, lane_width=4.0,
                  strict_perception=True)

    class _Reject:
        def score(self, scene, cand):
            if cand.meta.get("kind") == "lane_center":
                return Constraints().score(scene, cand)
            return 0.0, False

    class _One:
        def __init__(self):
            self.candidates = [Candidate(path=np.array(
                [[0.0, 0.0], [1.0, 5.0], [2.0, 10.0]]))]

        def __len__(self):
            return 1

    best, meta = select_trajectory(scene, _One(), _Reject())
    assert best is not None, meta
    assert meta["kind"] == "hold_heading"
    assert body_lane_cross_dist_m(scene, best) == 0.0
    assert not np.allclose(best[-1], [8.0, 0.0])


def test_selector_strict_no_lane_skips_hold_heading() -> None:
    from beamng_autopilot.planning.trajectory import Candidate

    sc = _scene()
    sc.strict_perception = True
    sc.lane_ref = None

    class _Reject:
        def score(self, scene, cand):
            return 0.0, False

    class _One:
        def __init__(self):
            self.candidates = [Candidate(path=np.array(
                [[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]]))]

        def __len__(self):
            return 1

    best, meta = select_trajectory(sc, _One(), _Reject())
    assert best is None
    assert "no feasible" in meta["why"]


def _lane_scene() -> Scene:
    """Two-way road: left boundary y=+4, right boundary y=-4 (heading 0)."""
    grid = OccupancyGrid(60, 60, 0.5)
    left = np.array([[0, 4], [10, 4], [20, 4]], dtype=float)
    right = np.array([[0, -4], [10, -4], [20, -4]], dtype=float)
    return Scene(pos=np.array([0.0, 0.0]), heading=0.0, grid=grid,
                 route=np.array([[0, 0], [20, 0]], dtype=float),
                 lane_ref=np.array([[0, 0], [20, 0]], dtype=float),
                 lane_left=left, lane_right=right, lane_width=8.0)


def test_lane_cross_in_lane_is_clear() -> None:
    from beamng_autopilot.planning import lane_cross_dist_m
    sc = _lane_scene()
    stay = np.array([[0, 0], [5, 0.5], [10, 0], [15, -0.5], [20, 0]])
    assert lane_cross_dist_m(sc, stay) == 0.0


def test_lane_cross_left_boundary_rejected() -> None:
    """Crossing the left boundary (into oncoming traffic) is a hard
    no-cross: the candidate must be infeasible."""
    from beamng_autopilot.planning import lane_cross_dist_m
    from beamng_autopilot.planning.trajectory import Candidate
    sc = _lane_scene()
    cross = np.array([[0, 0], [5, 2], [10, 5], [15, 2], [20, 0]])
    assert lane_cross_dist_m(sc, cross) > 0.0
    cons = Constraints(w_lane_align=0.0, w_curvature=0.0, w_progress=0.0)
    cost, feasible = cons.score(sc, Candidate(path=cross))
    assert not feasible


def test_lane_cross_right_boundary_rejected() -> None:
    """Crossing the right boundary (off the road edge) is a hard no-cross
    too - including a crossing exactly at an interior vertex of the
    boundary polyline (vertex repro 2026-08-22)."""
    from beamng_autopilot.planning import lane_cross_dist_m
    from beamng_autopilot.planning.trajectory import Candidate
    sc = _lane_scene()
    cross = np.array([[0, 0], [5, 2], [10, -5], [15, 2], [20, 0]])
    assert lane_cross_dist_m(sc, cross) > 0.0
    cons = Constraints(w_lane_align=0.0, w_curvature=0.0, w_progress=0.0)
    cost, feasible = cons.score(sc, Candidate(path=cross))
    assert not feasible


def test_lane_cross_at_true_line_end_allowed() -> None:
    """A boundary that ends (paint stops at an intersection / lane
    change) is not a wall: turning at its true endpoint is legal."""
    from beamng_autopilot.planning import lane_cross_dist_m
    sc = _lane_scene()
    # path crosses the right boundary only beyond its far end (x=20)
    turn = np.array([[0, 0], [5, 0], [10, 0], [15, 0], [20, -5]])
    assert lane_cross_dist_m(sc, turn) == 0.0


def test_lane_cross_no_boundaries_clear() -> None:
    from beamng_autopilot.planning import lane_cross_dist_m
    sc = _scene()
    path = np.array([[0, 0], [5, 3], [10, 5], [15, 3], [20, 0]])
    assert lane_cross_dist_m(sc, path) == 0.0


def test_corridor_free_open() -> None:
    sc = _scene()
    sc.grid.origin = (0.0, 0.0)
    assert corridor_free_band(sc) is True


def test_corridor_blocked_full_wall() -> None:
    sc = _scene()
    sc.grid.origin = (0.0, 0.0)
    sc.grid.mark_obstacle_region(3.0, 0.0, 50.0, 50.0)
    assert corridor_free_band(sc, bands=6) is False


def test_corridor_scattered_cluster_still_free() -> None:
    """A row of roadside poles leaves an open lane between them: the
    corridor is NOT fully closed, so candidates stay feasible."""
    sc = _scene()
    sc.grid.origin = (0.0, 0.0)
    # poles at x=6, scattered across the lateral band (not full-span)
    for y in (-4.0, -2.0, 2.0, 4.0):
        sc.grid.mark_obstacle_region(6.0, y, 0.4, 0.4)
    assert corridor_free_band(sc, min_clear_m=2.0) is True


def test_selector_keeps_candidate_on_scattered_cluster() -> None:
    sc = _scene()
    sc.grid.origin = (0.0, 0.0)
    for y in (-3.0, 0.0, 3.0):
        sc.grid.mark_obstacle_region(5.0, y, 1.0, 1.0)
    arc = sample_arc([0.0, 0.0], 0.0, speed=6.0, max_steer=0.4, n_curv=9)
    cons = Constraints(w_collision=5.0, w_curvature=0.2, w_lane_align=0.0)
    # at least one feasible candidate exists (corridor not fully closed)
    best, meta = select_trajectory(sc, arc, cons)
    assert best is not None, meta

def test_out_of_grid_path_not_collision() -> None:
    """Collision cost counts only cells inside the sensor grid; a route
    that continues past the grid horizon is unknown, not a wall."""
    from beamng_autopilot.planning.constraints import cost_collision
    from beamng_autopilot.planning import Scene
    from beamng_autopilot.occupancy import OccupancyGrid
    grid = OccupancyGrid(60, 60, 0.5)
    grid.origin = (0.0, 0.0)
    grid.heading = 0.0
    xs = np.linspace(0, 80, 60)
    route = np.column_stack([xs, np.zeros_like(xs)])
    scene = Scene(pos=np.array([0.0, 0.0]), heading=0.0, grid=grid,
                  route=route, lane_ref=route)
    assert cost_collision(scene, route, max_frac=0.15) < 1.0


def test_forward_progress_rejects_far_anchor() -> None:
    """A candidate whose start sits > starts_near_m from the ego is a
    mis-anchored map prior, not a drivable path from where the car is."""
    sc = _scene()
    cons = Constraints()
    far = np.array([[4.5, 0.0], [7.0, 0.0], [10.0, 0.0]])
    assert cons._has_forward_progress(sc, far) is False


def test_forward_progress_rejects_backward_path() -> None:
    sc = _scene()
    cons = Constraints()
    back = np.array([[0.0, 0.0], [-2.0, 0.0], [-4.0, 0.0]])
    assert cons._has_forward_progress(sc, back) is False


def test_forward_progress_accepts_forward_path() -> None:
    sc = _scene()
    cons = Constraints()
    fwd = np.array([[0.0, 0.0], [1.5, 0.0], [4.0, 0.0]])
    assert cons._has_forward_progress(sc, fwd) is True


def test_score_rejects_far_anchor_candidate() -> None:
    """The progress gate runs inside Constraints.score, so a candidate
    anchored metres from the ego is infeasible regardless of lane cost."""
    from beamng_autopilot.planning.trajectory import Candidate
    sc = _scene()
    cons = Constraints()
    far = np.array([[5.0, 0.0], [8.0, 0.0], [11.0, 0.0]])
    cost, feasible = cons.score(sc, Candidate(path=far))
    assert not feasible
    assert cost >= 1e9


def test_score_rejects_fully_occupied_path_even_if_corridor_open() -> None:
    """A candidate whose samples are almost entirely inside occupied cells
    must be infeasible even when corridor_free_band reports an open lateral
    band - otherwise the planner picks a path through trees/walls and the
    FSD car crawls through them (town runs 2026-08-21)."""
    from beamng_autopilot.planning.trajectory import Candidate
    sc = _scene()
    sc.grid.origin = (0.0, 0.0)
    # fill a wide swath ahead so the straight path is fully occupied
    sc.grid.mark_obstacle_region(5.0, 0.0, 3.0, 8.0)
    sc.grid.mark_obstacle_region(12.0, 0.0, 3.0, 8.0)
    path = np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0],
                     [6.0, 0.0], [8.0, 0.0], [10.0, 0.0],
                     [12.0, 0.0], [14.0, 0.0]])
    cons = Constraints(w_lane_align=0.0, collision_fraction_stop=0.5)
    # sanity: corridor has an open lateral band so the old relaxation
    # would have kept the path feasible; the hard cap must reject it.
    assert corridor_free_band(sc) is True
    cost, feasible = cons.score(sc, Candidate(path=path))
    assert not feasible
    # collision-infeasible candidates still carry their collected labour
    # cost (existing convention) - feasibility is the hard gate.
    assert cost > 0.0


def test_corridor_free_band_ignores_rows_behind_ego() -> None:
    """A wall BEHIND the car must not close the forward corridor, and a
    wall ahead must (row-axis semantics pinned by the 2026-09-06 audit:
    the old window skipped the far-ahead horizon and counted the rear)."""
    from beamng_autopilot.occupancy import OccupancyGrid
    from beamng_autopilot.planning.constraints import corridor_free_band
    from beamng_autopilot.planning import Scene

    g = OccupancyGrid(60, 60, 0.5)
    scene = Scene(pos=np.array([0.0, 0.0]), heading=0.0, grid=g)
    # full wall over 3+ sampled bands AHEAD (sampled rows 0,7,14,21)
    g.obstacle[5:24, :] = 1
    assert corridor_free_band(scene) is False
    g.obstacle[5:24, :] = 0
    # the same wall BEHIND the ego (rows 36-55) must NOT close the
    # forward corridor - the old window counted the rear half
    g.obstacle[36:55, :] = 1
    assert corridor_free_band(scene) is True


def test_body_lane_cross_rejects_corner_even_when_center_inside() -> None:
    from beamng_autopilot.planning import body_lane_cross_dist_m
    sc = _lane_scene()
    # centre y=3.2 remains below left boundary y=4; the full 0.9 m body
    # crosses it, so the envelope must reject the path.
    path = np.array([[0.0, 0.0], [5.0, 3.2], [10.0, 3.2],
                     [15.0, 3.2]], dtype=float)
    assert body_lane_cross_dist_m(sc, path) > 0.0


def test_body_lane_cross_accepts_centered_straight_path() -> None:
    from beamng_autopilot.planning import body_lane_cross_dist_m
    sc = _lane_scene()
    path = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0],
                     [15.0, 0.0]], dtype=float)
    assert body_lane_cross_dist_m(sc, path) == 0.0


def test_body_pose_crosses_lane_catches_current_yawed_body() -> None:
    from beamng_autopilot.planning import body_pose_crosses_lane
    sc = _lane_scene()
    # Centre is 3.0 m below the left boundary, but a yawed front corner
    # reaches past y=4.0; current-pose check must catch it.
    assert body_pose_crosses_lane(sc, np.array([10.0, 3.0]),
                                  math.radians(18.0)) is True


def test_body_pose_crosses_lane_accepts_current_centred_body() -> None:
    from beamng_autopilot.planning import body_pose_crosses_lane
    sc = _lane_scene()
    assert body_pose_crosses_lane(sc, np.array([10.0, 0.0]), 0.0) is False


def test_cost_lane_align_strict_ignores_map_route() -> None:
    """Strict FSD realism: the nav route is intent, not lateral geometry.

    With no perception lane the alignment term must be unscoreable (0.0)
    rather than pulling the planner onto the map centre line; with a
    sensor lane present it measures against that lane.
    """
    sc = _scene()  # route runs along y = 0
    sc.strict_perception = True
    off_lane = np.column_stack([np.linspace(0, 20, 20), np.full(20, 3.0)])
    assert cost_lane_align(sc, off_lane) == 0.0
    sc.lane_ref = np.column_stack([np.linspace(0, 30, 31),
                                   np.full(31, 3.0)])
    assert cost_lane_align(sc, off_lane) < 0.5


def test_constraints_strict_without_lane_ref_declines_every_candidate() -> None:
    """Strict FSD realism: no perception lane means no lateral authority.

    The constraint layer - not each downstream consumer - owns the
    fail-closed decision, so even a raw kinematic arc (which carries no
    lane geometry at all) must be infeasible: publishing it would hand
    the runtime a steering trajectory while the stack has no idea where
    its own lane is.
    """
    from beamng_autopilot.planning.trajectory import Candidate, sample_arc
    sc = _scene()
    sc.strict_perception = True
    cons = Constraints()
    own_lane = np.column_stack([np.linspace(0, 20, 20), np.full(20, -1.8)])
    assert cons.score(sc, Candidate(path=own_lane))[1] is False
    for cand in sample_arc([0.0, 0.0], 0.0, speed=8.0, max_steer=0.5,
                           n_curv=5).candidates:
        assert cons.score(sc, cand)[1] is False


def test_constraints_strict_with_lane_ref_scores_the_same_path() -> None:
    """The same path is drivable once perception supplies the lane.

    The decline above is the missing lane reference, not the geometry -
    the align gate stays skipped (route-only) and the perception lane
    carries the lateral authority instead.
    """
    from beamng_autopilot.planning.trajectory import Candidate
    sc = _scene()
    sc.strict_perception = True
    sc.lane_ref = np.column_stack([np.linspace(0, 30, 31),
                                   np.full(31, -1.8)])
    # A real strict tick always has ROAD SURFACE evidence too (the same
    # semantic head produces the lane and the road); an empty drivable
    # layer is the 2026-09-19 14:31 pathology and is infeasible now.
    # A small patch beside the ego cannot establish pavement along the
    # lane. Supply actual coverage for the positive lateral-control case.
    sc.grid.observed[:] = 1.0
    sc.grid.drivable[:32, 28:37] = 1.0
    cons = Constraints()
    own_lane = np.column_stack([np.linspace(0, 20, 20), np.full(20, -1.8)])
    cost, feasible = cons.score(sc, Candidate(path=own_lane))
    assert feasible
    assert np.isfinite(cost)


def test_body_lane_cross_detail_reports_segment_and_side() -> None:
    """The scene-level crossing wrapper returns distance + provenance.

    The safety layer splits a near-field planned crossing (stop) from a
    far-field one (slow down and re-plan), and telemetry must be able to
    say WHERE on the path and against WHICH boundary it happens.
    """
    from beamng_autopilot.planning import body_lane_cross_detail_m
    left = np.array([[0.0, 0.5], [30.0, 0.5]])
    sc = _scene()
    sc.lane_left = left
    path = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    dist, index, side = body_lane_cross_detail_m(sc, path)
    assert 0.0 < dist < 5.0
    assert index == 0
    assert side == "left"
    # a clean path reports no crossing at all
    sc2 = _scene()
    sc2.lane_left = np.array([[0.0, 4.0], [30.0, 4.0]])
    assert body_lane_cross_detail_m(sc2, path) == (0.0, -1, "")


def test_no_planning_module_imports_the_lane_package():
    """Layering: planning must not depend on ``lane`` (T09).

    ``planning/hold_audit.py`` originally reached the stopping-margin model
    through ``lane.lateral_risk``.  That inversion showed up as a real
    ImportError when this round's commits were checked one by one (the
    planner commit landed before the lane commit), so the direction is
    pinned here: the model lives in ``obstacle_risk`` and planning imports
    it from there.
    """
    root = Path(__file__).resolve().parents[1] / "beamng_autopilot" / "planning"
    offenders = []
    for f in sorted(root.glob("*.py")):
        text = f.read_text(encoding="utf-8")
        if "beamng_autopilot.lane" in text or "from ..lane" in text \
                or "from .lane" in text:
            offenders.append(f.name)
    assert offenders == [], f"planning imports lane in {offenders}"
    from beamng_autopilot.planning import hold_audit
    assert hold_audit.stopping_margin_m is not None
    a = hold_audit.stopping_margin_m(10.0, latency_s=0.35, a_min_mps2=2.5)
    assert a[0] == pytest.approx(24.0, abs=1e-6)
