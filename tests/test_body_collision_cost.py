"""The planner must pay for candidates whose BODY sweeps into boxes."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from beamng_autopilot.occupancy import OccupancyGrid
from beamng_autopilot.planning import Scene
from beamng_autopilot.planning.constraints import (
    Constraints,
    _path_body_collision,
)


def _scene_with_wall(gap_clear: bool) -> Scene:
    """A straight road; an obstacle wall on the right from x=6 onward.

    ``gap_clear=False`` puts the wall face 0.4 m from the straight path
    (the body sweeps into it); ``True`` leaves 1.6 m of clearance.
    """
    grid = OccupancyGrid(n_rows=60, n_cols=60, res=0.5)
    # Straight path along world y=0 (ego at origin, +x forward).  Cells:
    # col c covers ego-ey in [15 - (c+1)*0.5, 15 - c*0.5]; world y maps to
    # ego ey = -y, so the body corner at world y=-0.9 lands in col 31.
    # tight: wall cells cover ey <= -1.0 (face 0.1 m from the corner);
    # clear: wall cells cover ey <= -2.0.
    c0 = 31 if not gap_clear else 34
    for r in range(60):
        ex = grid.extent - (r + 0.5) * grid.res      # forward metres
        if 5.0 <= ex <= 15.0:
            for c in (c0, c0 + 1):
                grid.obstacle[r, c] = 1
    return Scene(pos=np.array([0.0, 0.0, 0.0]), heading=0.0,
                 grid=grid, route=None, lane_ref=None,
                 strict_perception=False)


def _straight_path():
    return np.column_stack([np.linspace(0.0, 20.0, 41),
                            np.zeros(41)])


def test_body_collision_detects_the_sweep():
    scene = _scene_with_wall(gap_clear=False)
    bad, tot, near = _path_body_collision(scene, _straight_path())
    assert tot > 0 and bad > 0          # the body really enters the wall
    scene2 = _scene_with_wall(gap_clear=True)
    bad2, tot2, near2 = _path_body_collision(scene2, _straight_path())
    assert bad2 == 0 and near2 == 0     # clear wall never triggers


def test_cost_prefers_the_candidate_with_body_clearance():
    tight = Constraints(w_lane_align=0.0, w_curvature=0.0,
                        w_progress=0.0, w_collision=5.0)
    scene_tight = _scene_with_wall(gap_clear=False)
    scene_clear = _scene_with_wall(gap_clear=True)
    cand = SimpleNamespace(path=_straight_path(),
                           meta={"kind": "arc"})
    cost_tight, feas_tight = tight.score(scene_tight, cand)
    cost_clear, feas_clear = tight.score(scene_clear, cand)
    assert feas_tight and feas_clear    # soft cost, not a refusal
    assert cost_clear < cost_tight      # the clean one wins


def test_strict_with_an_empty_drivable_layer_is_infeasible():
    """Live 2026-09-19 14:31: the road mask vanished on a dirt shoulder
    (40 frames off the road on lane=sensor) because the off-drivable gate
    silently skips when the drivable layer carries no evidence.  Strict
    mode must fail closed: no road evidence -> no candidate."""
    scene = _scene_with_wall(gap_clear=True)
    scene.grid.drivable[:] = 0.0          # the mask vanished
    scene.strict_perception = True
    cand = SimpleNamespace(path=_straight_path(), meta={"kind": "arc"})
    cost, feas = Constraints().score(scene, cand)
    assert not feas and cost >= 1e8
    # the same scene WITH road evidence stays feasible
    scene2 = _scene_with_wall(gap_clear=True)
    scene2.grid.drivable[20:40, 26:34] = 1.0
    scene2.strict_perception = True
    scene2.lane_ref = _straight_path()    # a perception lane exists
    cost2, feas2 = Constraints(w_lane_align=0.0, w_curvature=0.0,
                               w_progress=0.0).score(scene2, cand)
    assert feas2


def test_body_collision_empty_sampling_window_preserves_three_values():
    scene = _scene_with_wall(gap_clear=True)
    path = np.array([[0.0, 0.0], [1.5, 0.0], [2.2, 0.0]])
    assert _path_body_collision(scene, path) == (0, 0, 0)
    assert _path_body_collision(scene, path[:1]) == (0, 0, 0)
    scene.grid = None
    assert _path_body_collision(scene, path) == (0, 0, 0)


def test_constraints_score_short_forward_candidate_without_unpack_error():
    scene = _scene_with_wall(gap_clear=True)
    path = np.array([[0.0, 0.0], [1.5, 0.0], [2.2, 0.0]])
    candidate = SimpleNamespace(path=path, meta={"kind": "arc"})
    cost, feasible = Constraints().score(scene, candidate)
    assert feasible and np.isfinite(cost)


# ---------------------------------------------------------------------------
# ``w_body_near``: roadside proximity is a tie-breaker, not a collision.
#
# Measured 2026-11-29 (s24s6 r3 i=31, runtime weights w_lane_align=1.0):
# the lane-centre candidate carried ``bad=0`` but ``near=5/11`` and paid
# 0.5 * 5.0 * (5/11) = 1.1364 in body alone - more than its own whole
# alignment weight (1.0 * 0.00 for a centred path) - so it totalled
# 1.9623 and lost to a straight arc(0) at 1.0334.  The same frame with
# the tie-breaker coefficient totals 0.9623 and wins.  The near miss is
# now worth ``w_body_near = 0.3`` - still enough to separate two
# otherwise equal candidates, never enough to outvote lane keeping.
# ---------------------------------------------------------------------------


def _roadside_scene() -> Scene:
    """A 3.5 m lane with a kerb/tree row just OUTSIDE the left paint.

    The obstacle cells start far enough out that no body corner ever
    lands IN one (``bad == 0``), but close enough that the outer corners
    come within a cell of them (``near > 0``).  That is exactly the
    ordinary-road geometry: a lane centre whose body merely passes
    beside roadside objects.

    The scene carries a ``lane_ref`` along world y=0: without a lateral
    reference ``cost_lane_align`` returns 0, so the alignment weight the
    near miss has to be weighed against would not even participate and
    the test would prove nothing.
    """
    grid = OccupancyGrid(n_rows=60, n_cols=60, res=0.5)
    # Ego on the road, +x forward.  World y maps to ego ey = -y, so the
    # LEFT side of travel is ego ey > 0 == grid column < 30.
    # Lane half width 0.9 m body + a 0.5 m shoulder puts a "near" hit at
    # ey >= 1.4 (col <= 27); the body corner reaches ey = +0.9 (col 28),
    # so the corner is never INSIDE these cells.
    for r in range(60):
        ex = grid.extent - (r + 0.5) * grid.res
        if 5.0 <= ex <= 15.0:
            for c in (25, 26, 27):
                grid.obstacle[r, c] = 1
    return Scene(pos=np.array([0.0, 0.0, 0.0]), heading=0.0,
                 grid=grid, route=None,
                 lane_ref=np.column_stack([np.linspace(0.0, 20.0, 41),
                                           np.zeros(41)]),
                 strict_perception=False)


def _offset_path(lat_m: float):
    return np.column_stack([np.linspace(0.0, 20.0, 41),
                            np.full(41, lat_m)])


def test_roadside_proximity_alone_never_outvotes_lane_keeping():
    """(a) A centred lane with roadside objects must not lose to an arc.

    This is the s24s6 r3 i=31 shape: ``lane_center`` has ``bad == 0`` and
    some ``near``, while a straight arc has neither but is laterally off.
    With the old 0.5 * w_body_collision coefficient the centred lane lost;
    it must now win.
    """
    scene = _roadside_scene()
    centred = SimpleNamespace(path=_offset_path(0.0),
                              meta={"kind": "lane_center", "offset": 0.0})
    # A straight arc 1.2 m to the right - the "keep driving straight"
    # candidate that used to win purely by grazing nothing.
    offset_arc = SimpleNamespace(path=_offset_path(-1.2),
                                 meta={"kind": "arc", "steer": 0.0})
    cons = Constraints()
    c_centred, ok_c = cons.score(scene, centred)
    c_arc, ok_a = cons.score(scene, offset_arc)
    assert ok_c and ok_a
    assert c_centred < c_arc, (
        f"centred lane paid {c_centred:.4f} vs arc {c_arc:.4f}: roadside "
        f"proximity still outvotes lane keeping")


def test_w_body_near_is_below_half_the_alignment_weight():
    """The tie-breaker must stay a tie-breaker."""
    cons = Constraints()
    assert cons.w_body_near < 0.5 * cons.w_lane_align


def test_a_real_body_collision_still_pays_the_full_collision_weight():
    """(b) Never soften a corner that really lands IN an obstacle.

    The ``near`` demotion must not leak into the ``bad`` branch: a
    candidate whose body enters a real box still pays ~the full
    ``w_body_collision``.
    """
    scene = _scene_with_wall(gap_clear=False)
    cand = SimpleNamespace(path=_straight_path(), meta={"kind": "arc"})
    cons = Constraints(w_lane_align=0.0, w_curvature=0.0, w_progress=0.0)
    cost, ok = cons.score(scene, cand)
    assert ok
    bad, _tot, _near = _path_body_collision(scene, _straight_path())
    assert bad > 0
    # The body hit alone must cost at least half the full collision weight.
    assert cost >= 0.5 * cons.w_body_collision, (
        f"a real body collision only cost {cost:.4f}")


def test_two_equal_candidates_still_prefer_the_one_clear_of_obstacles():
    """(c) The tie-breaker keeps its founding purpose (2026-09-19).

    Two candidates with identical alignment and curvature: the one whose
    body passes closer to the boxes must still pay more.
    """
    scene = _roadside_scene()
    cons = Constraints(w_lane_align=0.0, w_curvature=0.0, w_progress=0.0)
    # Both are pure +x straight lines; one hugs the kerb side.
    hugging = SimpleNamespace(path=_offset_path(0.6), meta={"kind": "arc"})
    clear = SimpleNamespace(path=_offset_path(-0.3), meta={"kind": "arc"})
    c_hug, ok_h = cons.score(scene, hugging)
    c_clear, ok_c = cons.score(scene, clear)
    assert ok_h and ok_c
    assert c_clear < c_hug, (
        f"the obstacle-hugging path ({c_hug:.4f}) did not lose to the "
        f"clear one ({c_clear:.4f})")
