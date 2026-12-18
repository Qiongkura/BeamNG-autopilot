"""Constraint / cost evaluation for candidate trajectories.

Each cost function rates one ``Candidate`` against the ``Scene`` and
returns a non-negative scalar; the selector sums weighted costs and
applies hard feasibility (collision / off-road) so infeasible
candidates are dropped before ranking.  All functions are pure and
game-free - they read only the Scene (occupancy grid, lane reference,
ego pose).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .geometry import polyline_point_distances
from .lateral_ref import lateral_reference
from ..vehicle_body import (
    HALF_LENGTH_M,
    HALF_WIDTH_M,
    forward_sweep_path,
    swept_grid_clearance_m,
    body_crosses_boundary_now,
    body_pose_cross_depth_m,
    boundary_lateral as _boundary_lateral,
    first_boundary_crossing_m,
    first_boundary_crossing_detail,
    footprint_corners,
    max_body_cross_depth_m,
)


# Existing near-field drivable horizon, measured from the ego centre.
# Clearance already accounts for the front overhang. The same stop region
# must apply when a held or post-processed path bypasses candidate scoring.
NEAR_PATH_M = 8.0
NEAR_BODY_TRAVEL_M = NEAR_PATH_M - HALF_LENGTH_M


def near_path_obstructed(grid, path, pos, heading) -> bool:
    if grid is None or not np.any(grid.obstacle):
        return False
    sweep = forward_sweep_path(path, pos)
    return math.isfinite(swept_grid_clearance_m(
        sweep, grid, start_heading=heading, max_dist=NEAR_BODY_TRAVEL_M))


@dataclass
class Constraints:
    """Weights and feasibility thresholds for trajectory scoring."""

    # Per-call rejection tally: reason -> count.  The selector clears it
    # before scoring a tick's candidates and publishes the result, so
    # "no drivable path" can be attributed to a gate instead of guessed.
    reject_counts: dict = field(default_factory=dict)

    w_collision: float = 5.0
    # Body-swept obstacle cost: the centreline collision fraction misses a
    # guardrail box that sits 0.4 m from the path - the cells are clear
    # but the 0.9 m half-width body contacts it (east_coast bend
    # 2026-09-19: two contact-and-relaunch stalls, closest_obs 1.2 m).
    # A candidate whose swept body overlaps obstacle cells pays the
    # collision weight scaled by the overlap fraction (25% of poses with
    # a corner inside a box -> full collision weight).
    w_body_collision: float = 5.0
    body_collision_full_frac: float = 0.25
    w_curvature: float = 1.0
    w_lane_align: float = 2.0
    w_progress: float = 0.01
    # The progress term is a SHORTFALL against this forward horizon, not a
    # per-metre reward.  ``+w_progress * length`` made a short path cheaper
    # than a long one, so a 6 m straight arc beat a 26 m lane centre purely
    # for being short: on the 2026-11-29 probe replay the lane-centre
    # candidate carried a systematic +0.204 handicap (median 26.4 m vs the
    # shortest arc's 6.0 m), and three frames (36, 41, 70) were decided by
    # it alone - at i=70 lane_center paid 0.0014 against the arc's 0.179
    # before progress, yet lost.  Charging ``max(0, cap - length)`` pays
    # only for falling short of a useful horizon and stops charging once
    # the path is long enough, so extra length neither wins nor loses.
    progress_cap_m: float = 20.0
    # Paths that CROSS a detected lane boundary (solid paint / map
    # boundary) are never drivable - a real stack never crosses the
    # centre line (wrong-way / 逆行 is not allowed, even for one
    # second).  Only paths that stay on the legal side of both
    # detected boundaries are feasible.
    lane_cross_max_m: float = 0.35
    # Paths whose sampled cells are > this fraction occupied are "blocked".
    collision_fraction_max: float = 0.15
    # A candidate is NEVER drivable when more than this fraction of its
    # samples lie inside occupied cells, even if a lateral corridor slice
    # is open.  The corridor-free-band relaxation only stops a scattered
    # roadside cluster from declaring "no drivable path"; it must not let
    # the planner pick a trajectory that is almost entirely inside
    # obstacles (town runs 2026-08-21: the planner chose a path with 100%
    # of its samples in trees and the car crawled at 1 m/s through them).
    collision_fraction_stop: float = 0.9
    # Paths that leave the nav route farther than this are rejected.
    lane_dev_max_m: float = 4.0
    # --- drivable-surface gate -----------------------------------------
    # A real FSD never leaves the drivable road surface.  Grass / terrain
    # is NOT an obstacle cell (the collision layer alone cannot see it),
    # so the camera/LiDAR drivable layer is the road-surface authority:
    # candidates whose samples mostly fall outside drivable cells are
    # infeasible, and one that leaves drivable within the next few metres
    # is rejected outright (town runs 2026-08-26: the car drove onto the
    # grass / terrain at the first hairpin because only obstacles were
    # enforced).  The gate only activates when the drivable layer has
    # real evidence (a missing road mask is "unknown", not "grass").
    off_drivable_fraction_max: float = 0.15
    # Reference candidates (lane centre / route / lane shift) are only
    # drivable as TRACKING paths when the lane they track points
    # forward of the ego.  The measured direction is the lane TANGENT
    # (first real lane segment), not the ego-anchor diagonal: at a
    # hairpin the lane legitimately turns far more than 50 deg right in
    # front of the car, and a car sitting at the road edge must be able
    # to converge back along its own lane.  Only a reference whose near
    # lane points backward (~180 deg) is rejected; the lane-boundary and
    # drivable-surface gates still stop a bad map-lane from cutting
    # across the road (mountain run 2026-08-27 run_fix29: the old
    # first-segment 50 deg gate rejected the lane centre at the hairpin
    # apex, the planner fell back to arcs, over-rotated onto the wrong
    # side and stalled at the right edge).
    ref_start_yaw_max_deg: float = 120.0
    off_drivable_near_fraction_max: float = 0.25
    off_drivable_near_m: float = NEAR_PATH_M
    off_drivable_min_evidence: float = 0.03
    # A candidate that runs mostly through UNOBSERVED cells is not a
    # drivable path: unknown space carries no collision/off-road
    # evidence, so a looping arc that leaves the sensor footprint
    # passes every other gate and is picked with full throttle -
    # that is the in-place spin (mountain runs 2026-08-27 run_fix22:
    # at (741.0,745.8) the only 'feasible' arc pointed 57 deg off the
    # nose into cells the sensors never saw and the car spun on the
    # grass).  A real vector-space stack treats unknown as 'do not
    # drive here' unless the path follows the known route/lane.
    known_min_frac: float = 0.35
    known_near_m: float = 10.0
    # Spatial-connectivity gate: a candidate is only fully infeasible when
    # the forward corridor keeps no free lateral band OF THIS WIDTH across
    # THIS MANY longitudinal bands.  Scattered roadside clusters must not
    # declare "no drivable path".
    corridor_clear_m: float = 3.0
    corridor_bands: int = 8
    # A trajectory that does not actually move the vehicle ahead is not a
    # drivable path - a mis-anchored map reference sitting behind/ beside
    # the ego used to stay feasible and push the car into a wall (town
    # runs 2026-08-21).  Require at least this much forward net progress
    # (metres of displacement along the ego heading).
    progress_min_m: float = 1.0
    # Ego-anchored reference candidates (own-lane centre, plan route,
    # lane shifts) get a lower bar.  At a hairpin apex the car can sit at
    # a large angle to its own lane: the first metres of the lane centre
    # still point sideways while the path curves back onto the road, and
    # a 1 m forward requirement rejects the correct rejoin path, leaving
    # only looping arcs (mountain run 2026-08-26 run_fix11: at
    # (725.3,755.2) heading -128 deg, lane_center/reference/lane_shift
    # were all prog-0.00 and the car circled off-road instead of turning
    # left into the hairpin).  0.35 m still rejects a reference that
    # points backward or sideways-away, which is what the gate exists for.
    progress_min_m_ref: float = 0.35
    # Candidate starts farther than this from the ego are considered
    # mis-anchored map priors (not drivable from where the car is).
    starts_near_m: float = 3.0
    # Candidate kinds that are derived from the ego-anchored lane/route
    # reference (not raw kinematic arcs) - they may use the relaxed
    # forward-progress bar above.
    ref_kinds: tuple = ("lane_center", "reference", "lane_shift")

    def _has_forward_progress(self, scene: Scene, path,
                              min_m: float | None = None) -> bool:
        path = np.asarray(path, dtype=float)[:, :2]
        pos = np.asarray(scene.pos[:2], dtype=float)
        ch = math.cos(float(scene.heading))
        sh = math.sin(float(scene.heading))
        d0 = math.hypot(path[0, 0] - pos[0], path[0, 1] - pos[1])
        if d0 > self.starts_near_m:
            return False
        # Maximum forward displacement over the FIRST HALF of the path.
        # A hairpin lane-shift / map-lane reference ENDS "behind" the ego
        # heading after the 90-degree bend, but it still drives forward
        # along the road; the old endpoint gate killed those candidates and
        # the planner was left with a single over-aggressive arc that cut
        # the corner and drove off-route (mountain run 2026-08-23,
        # run_fix7: t=5.7 n_eval=1 -> src=none stall at (720.2,743.8)).
        # Only the path's start is evidence that it is drivable from here.
        n = len(path)
        k = max(2, int(n * 0.5))
        rel = path[:k] - path[0]
        fwd = rel[:, 0] * ch + rel[:, 1] * sh
        return bool(float(fwd.max()) >= float(self.progress_min_m
                                              if min_m is None else min_m))

    def _count_reject(self, reason: str) -> None:
        """Tally one rejection without touching the returned cost.

        ``_reject`` both counts and returns ``(1e9, False)``; gates that
        already computed a real cost need the tally alone, so the count
        lives here and ``_reject`` reuses it.
        """
        self.reject_counts[reason] = self.reject_counts.get(reason, 0) + 1

    def _reject(self, reason: str) -> tuple[float, bool]:
        """Count one rejection and return the (cost, feasible) pair.

        The review's standing gap: every gate below returned ``1e9, False``
        and dropped the reason, so "no drivable path" could not be
        attributed to a boundary gate, a drivability gate or a blind-
        evidence gate.  The tally is per tick and reset by the selector.
        """
        self._count_reject(reason)
        return 1e9, False

    def _body_collision_cost(self, scene: Scene, path) -> float:
        cost = 0.0
        # Body-swept obstacle cost: a candidate whose full footprint
        # overlaps roadside boxes (guardrail / tree clusters) pays the
        # collision weight even when its centreline cells are clear - the
        # centreline-only fraction let the car brush a guardrail at
        # closest_obs 1.2 m twice in one live bend (2026-09-19).
        _bbad, _btot, _bnear = _path_body_collision(scene, path)
        if _btot:
            if _bbad:
                _bfrac = min(1.0, _bbad / max(1, _btot))
                cost += self.w_body_collision * min(
                    1.0, _bfrac / self.body_collision_full_frac)
            elif _bnear:
                # half weight: adjacent-cell proximity is the
                # wedged-against-the-box precursor
                cost += 0.5 * self.w_body_collision * min(
                    1.0, _bnear / max(1, _btot))
        return cost


    def score(self, scene: Scene, candidate) -> tuple[float, bool]:
        """Return (cost, feasible)."""
        path = candidate.path
        if path is None or len(path) < 2:
            return self._reject('no_path_geometry')
        # FSD realism: a strict scene with no perception lane has no
        # lateral authority at all.  Publishing ANY candidate - including
        # a raw kinematic arc, which carries no lane geometry - would hand
        # the runtime a steering trajectory while the stack does not know
        # where its own lane is.  The planner must decline here so the
        # single fail-closed decision lives in the constraint layer
        # instead of being re-derived by every consumer
        # (docs/fsd_realism.md §4).
        if getattr(scene, "strict_perception", False) \
                and not _has_lane_reference(scene):
            return self._reject('strict_no_perception_lane')
        # Strict mode also owns the ROAD SURFACE evidence: a tick whose
        # drivable layer is EMPTY has no road anywhere the sensors look
        # (measured live 2026-09-19 14:31 - the road mask vanished on a
        # dirt shoulder, the off-drivable gate silently skipped because
        # "no evidence != grass", and the car drove 40 frames off the
        # road on lane=sensor).  No road evidence -> no candidate, the
        # same fail-closed contract as the missing lane.
        if getattr(scene, "strict_perception", False):
            _drv = getattr(scene.grid, "drivable", None) \
                if scene.grid is not None else None
            if _drv is None or not bool((np.asarray(_drv) > 0).any()):
                return self._reject('strict_empty_drivable_layer')
        kind = str(candidate.meta.get("kind", ""))
        min_m = self.progress_min_m_ref if kind in self.ref_kinds \
            else self.progress_min_m
        if not self._has_forward_progress(scene, path, min_m):
            return self._reject('no_forward_progress')
        if kind in self.ref_kinds and len(path) >= 2:
            # Direction of the LANE just ahead of the ego, not the
            # ego-anchor diagonal.  References are re-anchored at the car
            # (path[0] == pos), so path[0]->path[1] is a cross-field line
            # to the nearest lane vertex - at a hairpin apex or with the
            # car sitting at the road edge that diagonal is 80-130 deg off
            # the nose even when the lane is correct.  Measuring it
            # rejected the lane centre exactly where the car had to turn,
            # leaving only arcs that over-rotated and drove off the road
            # (mountain run 2026-08-27 run_fix29: hairpin exit swung +30
            # deg wrong-way, then stalled at (741.2,746.0) on the right
            # edge).  The lane tangent (first real lane segment) is what
            # the reference actually tracks; a reference whose near lane
            # points backward still fails the same gate (~180 deg).
            if len(path) >= 3:
                _v = np.asarray(path[2], dtype=float)[:2] \
                    - np.asarray(path[1], dtype=float)[:2]
            else:
                _v = np.asarray(path[1], dtype=float)[:2] \
                    - np.asarray(path[0], dtype=float)[:2]
            _L = float(np.linalg.norm(_v))
            if _L > 1e-9:
                _a = math.degrees(math.atan2(_v[1], _v[0]))
                _d = (_a - math.degrees(float(scene.heading)) + 180.0) \
                    % 360.0 - 180.0
                if abs(_d) > self.ref_start_yaw_max_deg:
                    return self._reject('ref_start_yaw')
        if lane_cross_dist_m(scene, path, max_cross_m=self.lane_cross_max_m) > 0.0:
            return self._reject('lane_cross')
        # Hard body envelope: no candidate is allowed to place any ego
        # corner across a detected boundary, even when its centreline is
        # still inside (full-vehicle projection, not centre-point proxy).
        if body_lane_cross_dist_m(scene, path) > 0.0:
            return self._reject('body_cross')
        if getattr(scene, "strict_perception", False):
            road = path_surface_evidence(scene.grid, path, scene.pos)
            if road["state"] != "on_road":
                return self._reject("path_surface_" + road["state"])
            # A free interval elsewhere in a row cannot authorise this
            # candidate to intersect a pole, wall or alternating slits.
            sweep = forward_sweep_path(path, scene.pos)
            if math.isfinite(swept_grid_clearance_m(sweep, scene.grid, max_dist=15.)):
                return self._reject("swept_obstacle")
        # Hard drivable-surface gate: never leave the road (grass/terrain
        # is not an obstacle cell, so the collision layer cannot catch it).
        _bdrv, _tdrv, _nbdrv, _ntdrv = _path_off_drivable(
            scene, path, near_m=self.off_drivable_near_m,
            min_evidence=self.off_drivable_min_evidence)
        if _tdrv:
            if (_bdrv / _tdrv) > self.off_drivable_fraction_max:
                return self._reject('off_drivable_fraction')
            if _ntdrv >= 4 and \
                    (_nbdrv / _ntdrv) > self.off_drivable_near_fraction_max:
                return self._reject('off_drivable_near')
        # Driving blind is not allowed.  A path that mostly crosses cells
        # the sensors never saw is not drivable - it is the loop-arc /
        # grass-escape failure mode, not a road.  Map-prior candidates
        # (lane centre / route reference / lane shift) are KNOWN geometry
        # from the nav route, not blind guesses - only the kinematic arc
        # fan must prove it stays inside the sensor footprint (mountain
        # runs 2026-08-27: the lane-following candidate was rejected with
        # blind0/12 while the sparse camera footprint saw only ~10% of
        # the BEV, leaving a single off-road loop arc as the only
        # "feasible" path and the car swung onto the grass at the
        # switchback).  The gate is skipped when the observed layer is
        # missing/empty (offline unit scenes).
        _kn, _kt = _path_known(scene, path, near_m=self.known_near_m)
        if kind not in self.ref_kinds and _kt >= 4 \
                and (_kn / _kt) < self.known_min_frac:
            return self._reject('blind_path')
        feasible = True
        cost = 0.0
        col = cost_collision(scene, path, self.collision_fraction_max)
        # A path whose samples are mostly inside occupied cells is a
        # collision and is never drivable.  The corridor-free-band
        # relaxation below only protects a scattered roadside cluster from
        # declaring "no drivable path" - it must not let a candidate that
        # runs almost entirely through obstacles stay feasible.
        _bad, _tot = _path_infractions(scene, path)
        _frac = (_bad / _tot) if _tot else 0.0
        if _frac > self.collision_fraction_stop:
            feasible = False
        elif col >= 1.0 and not corridor_free_band(
                scene, min_clear_m=self.corridor_clear_m,
                bands=self.corridor_bands):
            feasible = False
        cost += self.w_collision * col
        cost += self._body_collision_cost(scene, path)
        cost += self.w_curvature * cost_curvature(path)
        if _has_lane_reference(scene):
            align = cost_lane_align(scene, path)
            if align > self.lane_dev_max_m:   # tally, no 1e9 (verdict stays)
                self._count_reject('lane_dev'); feasible = False
            _publish_lane_dev(candidate, align); cost += self.w_lane_align * align
        cost += self.w_progress * self._shortfall(path)
        return cost, feasible

    def _shortfall(self, path) -> float:
        """Metres this path falls short of ``progress_cap_m`` (>= 0).

        Progress is a shortfall, not a per-metre reward: a path long
        enough to reach the horizon is fully paid, so extra length never
        buys a cheaper score.  See ``progress_cap_m`` for the measurement.
        """
        return max(0.0, self.progress_cap_m - self._length(path))

    @staticmethod
    def _length(path) -> float:
        d = np.diff(np.asarray(path, dtype=float), axis=0)
        return float(np.sum(np.linalg.norm(d, axis=1))) if len(d) else 0.0




def _grid_cells(grid, xs, ys):
    """Vectorised world_to_cell for arrays, tolerant of duck-typed grids.

    Prefers ``OccupancyGrid.world_to_cells``; grids that only expose the
    scalar ``world_to_cell`` (test stubs) fall back to a per-point loop
    with identical results: returns ``(rows, cols, ok)`` with rows/cols
    meaningful only where ``ok``.
    """
    fn = getattr(grid, "world_to_cells", None)
    if fn is not None:
        return fn(xs, ys)
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    rows = np.full(len(xs), -1, dtype=np.int64)
    cols = np.full(len(xs), -1, dtype=np.int64)
    ok = np.zeros(len(xs), dtype=bool)
    w2c = grid.world_to_cell
    for i, (x, y) in enumerate(zip(xs, ys)):
        cell = w2c(float(x), float(y))
        if cell is not None:
            rows[i], cols[i] = cell
            ok[i] = True
    return rows, cols, ok


def path_surface_evidence(grid, path, pos, *, near_m=NEAR_PATH_M):
    """Measure continuous, observed pavement across the actual near path.

    The front camera may miss the bonnet. Require a supported strip starting
    within one body length of the ego centre, never the footprint underneath
    the car. A known negative is a veto even if other cells are unknown.
    Samples are spaced by grid resolution, independent of waypoint density.
    """
    answer = {"state": "unknown", "observed": 0, "off": 0, "unknown": 0,
              "supported_rows": 0, "supported_until_m": None}
    drv = getattr(grid, "drivable", None)
    seen = getattr(grid, "observed", None)
    if (drv is None or seen is None or seen.shape != drv.shape
            or path is None or len(path) < 2):
        return answer
    pts = forward_sweep_path(path, pos)
    step = float(grid.res)
    if len(pts) < 2 or not math.isfinite(step) or step <= 0:
        return answer
    segments = np.diff(pts, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    arc = np.r_[0., np.cumsum(lengths)]
    s = np.arange(HALF_LENGTH_M, min(near_m, arc[-1]) + 1e-8, step)
    if not len(s):
        return answer
    i = np.minimum(np.searchsorted(arc[1:], s, side="left"), len(segments) - 1)
    direction = segments[i] / lengths[i, None]
    centres = pts[i] + (s - arc[i])[:, None] * direction
    left = np.stack([-direction[:, 1], direction[:, 0]], axis=1)
    n = int(math.ceil(HALF_WIDTH_M / step))
    offsets = np.linspace(-HALF_WIDTH_M, HALF_WIDTH_M, 2 * n + 1)
    xy = centres[:, None, :] + offsets[None, :, None] * left[:, None, :]
    r, c, ok = _grid_cells(grid, *xy.reshape(-1, 2).T)
    known = np.zeros_like(ok, dtype=bool)
    road = np.zeros_like(known)
    values = seen[r[ok], c[ok]]
    known[ok] = np.isfinite(values) & (values > 0)
    values = drv[r[ok], c[ok]]
    road[ok] = np.isfinite(values) & (values > 0)
    # One cell cannot vote twice, even on a diagonal or folded polyline.
    key = r * drv.shape[1] + c
    answer.update(observed=int(np.unique(key[known]).size),
                  unknown=int(np.unique(key[ok & ~known]).size + (~ok).sum()),
                  off=int(np.unique(key[known & ~road]).size))
    full = (known & road).reshape(len(s), -1).all(axis=1)
    run = set()
    for dist, covered, cell in zip(s, full, key.reshape(len(s), -1)[:, n]):
        if not covered:
            if len(run) >= 3:
                break
            run.clear()
            continue
        if not run and dist > 2 * HALF_LENGTH_M:
            break
        run.add(int(cell))
        answer["supported_rows"] = max(len(run), answer["supported_rows"])
        if len(run) >= 3:
            answer["supported_until_m"] = float(dist)
    if answer["off"]:
        answer["state"] = "off_road"
    elif answer["supported_until_m"] is not None:
        answer["state"] = "on_road"
    return answer


def _path_infractions(scene: Scene, path, span: float = 2.0) -> list:
    """Sample the path (skip the car's own footprint) and return the
    fraction of samples inside an occupied grid cell.

    Vectorised: all sample distances and grid cells are computed at
    once (identical window + quantisation to the scalar loop).
    """
    path = np.asarray(path, dtype=float)[:, :2]
    if scene.grid is None or len(path) < 2:
        return []
    pos = np.asarray(scene.pos[:2], dtype=float)
    extent = float(getattr(scene.grid, "extent", 0.0) or 0.0)
    d = np.hypot(path[:, 0] - pos[0], path[:, 1] - pos[1])
    # Only cells inside the sensor grid carry collision evidence;
    # beyond the FOV horizon is unknown, not a wall.
    cand = (d >= 2.5) & ((extent <= 0.0) | (d <= extent))
    total = int(np.count_nonzero(cand))
    if total == 0:
        return [0, 0]
    r, c, ok = _grid_cells(scene.grid, path[cand, 0], path[cand, 1])
    bad = int(np.count_nonzero(ok & (scene.grid.obstacle[r, c] > 0)))
    return [bad, total]

def _path_body_collision(scene: Scene, path,
                         step_m: float = 0.6,
                         far_m: float = 16.0) -> tuple[int, int, int]:
    """Fraction of swept body poses with a corner inside an obstacle cell.

    The centreline collision check misses a roadside box that sits beside
    the path: its cells never touch the centreline, but the full 1.8 m
    wide vehicle sweeps into it.  Every pose along the path (skipping the
    car's own footprint, same convention as the other gates) places the
    authoritative footprint rectangle; a corner inside an occupied cell
    counts as a body collision pose.

    Returns ``(bad_poses, total_poses, near_poses)``; all zero without
    a grid or without poses in the sampling window.
    """
    path = np.asarray(path, dtype=float)[:, :2]
    if scene.grid is None or len(path) < 2:
        return 0, 0, 0
    pos = np.asarray(scene.pos[:2], dtype=float)
    extent = float(getattr(scene.grid, "extent", 0.0) or 0.0)

    seg = np.diff(path, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg_len)])
    poses: list[tuple[float, float, float]] = []
    s_cur = 0.0
    while s_cur <= arc[-1]:
        i = int(np.searchsorted(arc, s_cur, side="right")) - 1
        i = min(i, len(seg) - 1)
        t = (s_cur - arc[i]) / seg_len[i] if seg_len[i] > 1e-9 else 0.0
        px, py = path[i] + t * seg[i]
        d = math.hypot(px - pos[0], py - pos[1])
        if d >= 2.5 and ((extent <= 0.0) or (d <= min(extent, far_m))):
            _v = path[min(i + 1, len(path) - 1)] - path[i]
            _L = float(np.linalg.norm(_v))
            if _L > 1e-9:
                poses.append((px, py, math.atan2(_v[1], _v[0])))
        s_cur += step_m
    if not poses:
        return 0, 0, 0
    bad = 0
    near = 0
    obstacle = scene.grid.obstacle
    for px, py, th in poses:
        for cx, cy in footprint_corners(
                np.array([px, py]), th, HALF_LENGTH_M, HALF_WIDTH_M):
            cell = scene.grid.world_to_cell(float(cx), float(cy))
            if cell is None:
                continue
            r, c = cell
            if obstacle[r, c] > 0:
                bad += 1                     # corner inside the box
                break
            # corner in a cell ADJACENT to the box: the next control
            # burst or a 0.1 m perception error is contact (live: the
            # car wedged at closest_obs 1.0 m, throttle 0.65, no motion)
            if (obstacle[max(0, r - 1):r + 2, max(0, c - 1):c + 2] > 0).any():
                near += 1
                break
    return bad, len(poses), near


def _path_off_drivable(scene: Scene, path, near_m: float = 8.0,
                       min_evidence: float = 0.03) -> list:
    """Sample the path and count cells OUTSIDE the drivable road layer.

    Returns ``(bad, total, near_bad, near_total)``.  The drivable layer
    marks the road surface seen by the camera (semantic road mask lifted
    into BEV) / LiDAR corridor; a 0 cell is grass / terrain / unknown.
    The gate only activates when the layer actually saw a road
    (``drivable.sum() >= min_evidence * size``): a missing road mask
    means "unknown", not "grass", and must not park the car.
    """
    path = np.asarray(path, dtype=float)[:, :2]
    if scene.grid is None or len(path) < 2:
        return [0, 0, 0, 0]
    grid = scene.grid
    drv = getattr(grid, "drivable", None)
    if drv is None or drv.size == 0:
        return [0, 0, 0, 0]
    obs = getattr(grid, "observed", None)
    # Activation: the sensor must have SEEN enough of the world to tell
    # road from grass.  Unknown space (no observed evidence) is not
    # grass - a sparse camera footprint must not reject every candidate
    # (mountain run 2026-08-27 run_fix15: the drivable layer covered
    # only ~10% of the grid, so every straight-ahead path read "off
    # road" and the car never started).
    evid = obs if (obs is not None and obs.size == drv.size) else drv
    if float(np.asarray(evid).sum()) < float(min_evidence) * evid.size:
        return [0, 0, 0, 0]
    pos = np.asarray(scene.pos[:2], dtype=float)
    extent = float(getattr(grid, "extent", 0.0) or 0.0)
    fwd = np.array([math.cos(float(scene.heading)),
                    math.sin(float(scene.heading))])
    left = getattr(scene, "lane_left", None)
    right = getattr(scene, "lane_right", None)
    d = np.hypot(path[:, 0] - pos[0], path[:, 1] - pos[1])
    cand = (d >= 2.5) & ((extent <= 0.0) | (d <= extent))
    idx = np.flatnonzero(cand)
    total = len(idx)
    near_mask = d[idx] <= near_m
    near_total = int(np.count_nonzero(near_mask))
    bad = near_bad = 0
    if total:
        r, c, ok = _grid_cells(grid, path[idx, 0], path[idx, 1])
        for k, i in enumerate(idx):
            x, y = path[i]
            di = d[i]
            ri, ci, oki = r[k], c[k], bool(ok[k])
            if not oki or drv[ri, ci] > 0:
                continue
            # The camera road mask is partial/noisy; a cell the map-prior
            # lane corridor covers (between lane_left / lane_right) is
            # ROAD even when this frame's mask missed it - only a cell
            # OUTSIDE the corridor that the sensor saw as non-road counts
            # as grass/terrain (mountain corner runs 2026-08-27: a 2%
            # partial mask at (752.7,741.9) rejected every road-aligned
            # arc as "grass" and left only off-road looping arcs).
            if left is not None or right is not None:
                in_corr = True
                if left is not None:
                    ll, cl = _boundary_lateral(x, y, left, fwd)
                    if cl and ll > 0.35:
                        in_corr = False
                if right is not None:
                    lr, cr = _boundary_lateral(x, y, right, fwd)
                    if cr and lr < -0.35:
                        in_corr = False
                if in_corr:
                    continue
            # Only a cell the sensor actually SAW as non-road counts as
            # grass/terrain; unobserved cells are unknown, not a wall.
            if obs is not None and obs.size == drv.size and obs[ri, ci] <= 0:
                continue
            bad += 1
            if di <= near_m:
                near_bad += 1
    return [bad, total, near_bad, near_total]


# Activation floor for the ego road-surface check: the drivable layer must
# have seen at least this fraction of the grid before a non-drivable cell
# may be read as "off the road" (the same rule ``_path_off_drivable``
# uses - a sparse camera footprint is unknown, not grass).
EGO_ROAD_MIN_EVIDENCE = 0.03
# LOCAL activation radius (m): the drivable layer must mark road surface
# within this distance of the ego before "my footprint is off it" may be
# read as off-road.  The global floor above is not enough, because a layer
# can be large somewhere else and still say nothing about the car: the
# 2026-09-20 town runs marked a median of 12 cells (~3 m^2) about 4 m
# AHEAD of the car and overlapped the ego footprint on 0 of 197 frames, so
# a footprint check against it would have reported "off road" on every
# frame.  One car length is the smallest radius that still lets the layer
# answer the question it is being asked.
EGO_ROAD_LOCAL_RADIUS_M = HALF_LENGTH_M + HALF_WIDTH_M


def ego_drivable_coverage(scene: Scene,
                          min_evidence: float = EGO_ROAD_MIN_EVIDENCE,
                          local_radius_m: float = EGO_ROAD_LOCAL_RADIUS_M
                          ) -> float | None:
    """Fraction of the ego FOOTPRINT standing on the drivable road layer.

    Perception-only and boundary-INDEPENDENT: it answers "is the car on
    the pavement?" without needing a detected lane line.  That is exactly
    the state the 2026-09-20 town collision ended in - the car finished
    2.3 m off the pavement while ``lat_left`` / ``lat_right`` were both
    ``None``, so ``fsd_drive._perception_off_road_m`` reported 0.0 m
    ("unknown" read as "perfectly on road").

    ``None`` means there is no usable road-surface evidence:

    * no grid, no drivable layer, or a non-2-D layer;
    * the layer has seen less than ``min_evidence`` of the grid - the
      rule ``_path_off_drivable`` already uses, because the mountain run
      2026-08-27 never started when a 10% camera footprint made every
      position read "off road";
    * the layer marks NO road surface within ``local_radius_m`` of the
      ego.  This is the rule the 2026-09-20 town runs made necessary: the
      layer there holds a median of 12 cells about 4 m ahead of the car
      and never touches its footprint, so without a local activation a
      footprint check reads "off road" on every single frame.  A layer
      that says nothing about the car's own neighbourhood is UNKNOWN, not
      "grass".

    Callers must treat ``None`` as unknown - never as "on the road" and
    never as "off the road".

    The footprint is sampled at its four corners, the centre and the four
    mid-edge points, so a car half on the kerb reads ~0.5 instead of 0 or
    1.  Cells the sensor never observed, and cells beyond the sensor
    extent, are dropped from the denominator: they are unknown space, not
    grass.
    """
    grid = getattr(scene, "grid", None)
    if grid is None:
        return None
    drv = getattr(grid, "drivable", None)
    if drv is None or np.size(drv) == 0:
        return None
    drv = np.asarray(drv)
    if drv.ndim != 2:
        return None
    obs = getattr(grid, "observed", None)
    if obs is not None and np.size(obs) == drv.size:
        obs = np.asarray(obs)
    else:
        obs = None
    evid = obs if obs is not None else drv
    if float(evid.sum()) < float(min_evidence) * float(evid.size):
        return None
    pos = np.asarray(getattr(scene, "pos", None), dtype=float).ravel()[:2]
    if pos.size < 2 or not np.isfinite(pos).all():
        return None
    extent = float(getattr(grid, "extent", 0.0) or 0.0)
    # Local activation: is any marked road surface near the car?  Sampled
    # through the grid's own ``world_to_cell`` so the check needs nothing
    # but the public grid API.
    if float(local_radius_m) > 0.0:
        near_hit = False
        for radius in (0.5 * float(local_radius_m), float(local_radius_m)):
            for k in range(12):
                ang = (2.0 * math.pi * k) / 12.0
                qx = pos[0] + radius * math.cos(ang)
                qy = pos[1] + radius * math.sin(ang)
                cell = grid.world_to_cell(float(qx), float(qy))
                if cell is None:
                    continue
                r, c = int(cell[0]), int(cell[1])
                if not (0 <= r < drv.shape[0] and 0 <= c < drv.shape[1]):
                    continue
                if drv[r, c] > 0:
                    near_hit = True
                    break
            if near_hit:
                break
        if not near_hit:
            return None
    try:
        corners = footprint_corners(pos, float(scene.heading))
    except Exception:
        return None
    pts = [np.asarray(c, dtype=float)[:2] for c in corners]
    if len(pts) >= 4:
        centre = sum(pts[:4]) / 4.0
        edges = [(pts[i] + pts[(i + 1) % 4]) * 0.5 for i in range(4)]
        pts = pts[:4] + edges + [centre]
    total = 0
    inside = 0
    for p in pts:
        if extent > 0.0 and float(np.hypot(p[0] - pos[0],
                                           p[1] - pos[1])) > extent:
            continue
        cell = grid.world_to_cell(float(p[0]), float(p[1]))
        if cell is None:
            continue
        r, c = int(cell[0]), int(cell[1])
        if not (0 <= r < drv.shape[0] and 0 <= c < drv.shape[1]):
            continue
        if obs is not None and obs[r, c] <= 0:
            continue          # never observed: unknown, not grass
        total += 1
        inside += int(bool(drv[r, c] > 0))
    if total == 0:
        return None
    return float(inside) / float(total)


def _path_known(scene: Scene, path, near_m: float = 10.0) -> list:
    """Count near-window path samples inside sensor-observed cells.

    Returns ``[known, total]``.  ``total`` is the number of samples in the
    2.5..``near_m`` window; ``known`` are those that fall inside an
    ``observed`` (or drivable) cell.  A path that mostly runs through
    unobserved cells is driving blind - infeasible for a real stack.
    """
    path = np.asarray(path, dtype=float)[:, :2]
    if scene.grid is None or len(path) < 2:
        return [0, 0]
    grid = scene.grid
    obs = getattr(grid, "observed", None)
    drv = getattr(grid, "drivable", None)
    evid = None
    if obs is not None and obs.size > 0:
        evid = obs
    elif drv is not None and drv.size > 0:
        evid = drv
    if evid is None:
        return [1, 1]      # no evidence layer: gate not enforced
    if float(np.asarray(evid).sum()) < 0.03 * evid.size:
        return [1, 1]      # sparse footprint: unknown, gate not enforced
    pos = np.asarray(scene.pos[:2], dtype=float)
    d = np.hypot(path[:, 0] - pos[0], path[:, 1] - pos[1])
    cand = (d >= 2.5) & (d <= near_m)
    total = int(np.count_nonzero(cand))
    if total == 0:
        return [0, 0]
    r, c, ok = _grid_cells(grid, path[cand, 0], path[cand, 1])
    if obs is None or obs.size == 0:
        known = int(np.count_nonzero(ok))
    else:
        known = int(np.count_nonzero(ok & (obs[r, c] > 0)))
    return [known, total]



def _scene_boundaries(scene: Scene):
    """Detected lane boundaries of a scene (never a map fallback)."""
    left = getattr(scene, "lane_left", None)
    right = getattr(scene, "lane_right", None)
    if left is None and right is None:
        envelope = getattr(scene, "lane_envelope", None)
        if envelope is not None:
            left = getattr(envelope, "left", None)
            right = getattr(envelope, "right", None)
    return left, right


def _publish_lane_dev(candidate, align: float) -> None:
    """Record how far this candidate sits from the lane centre.

    ``Constraints.score`` already computes the deviation to price it; the
    value is republished on the candidate so the hysteresis layer can tell
    a hold that is merely "not yet re-scored" from one pinning an extreme
    candidate the lane gate would rather not drive (stage 31 U-31-4: a
    ``min_dwell`` hold kept a 2.86 m deviated candidate for a full tick
    while six better ones were already feasible, and the car kept
    accelerating along it).

    A candidate without a ``meta`` dict (a bare stub) is left alone.
    """
    meta = getattr(candidate, "meta", None)
    if isinstance(meta, dict):
        meta["lane_dev_m"] = float(align)


def _has_lane_reference(scene: Scene) -> bool:
    """Whether the scene carries any usable lateral lane reference.

    Delegates to the single lateral-reference policy
    (``planning.lateral_ref``): the nav route only counts in legacy
    (non-strict) mode, so a strict scene with no perception lane has no
    lateral reference at all.
    """
    return lateral_reference(scene)[0] is not None


def body_pose_crosses_lane(scene: Scene, pos, heading: float,
                           half_len: float = HALF_LENGTH_M,
                           half_width: float = HALF_WIDTH_M,
                           max_cross_m: float = 0.05) -> bool:
    """Whether the CURRENT full ego rectangle crosses a detected boundary.

    This is separate from :func:`body_lane_cross_dist_m`, which checks
    future candidate poses.  A car can already be half outside while its
    next path is harmless; the current four corners must still trigger an
    immediate stop.  Only boundaries present in ``scene`` are consulted -
    no map fallback is invented here.
    """
    left, right = _scene_boundaries(scene)
    return body_crosses_boundary_now(pos, float(heading), left, right,
                                     half_len, half_width, max_cross_m)


def body_lane_cross_recovery(scene: Scene, path,
                             half_len: float = HALF_LENGTH_M,
                             half_width: float = HALF_WIDTH_M,
                             margin_m: float = 0.05) -> bool:
    """Whether a path steers the CURRENT body crossing back into the lane.

    :func:`body_pose_crosses_lane` is a flag, so once the car sits across a
    boundary it refuses every path - including the one that brings it back
    - and the car freezes there for good (live east_coast 2026-09-18: the
    tick after the body-cross gate first fired the car was held at v=0
    with the lane still paired, then the stuck detector armed the reverse
    escape).  The centreline gate already carries an explicit convergence
    rule (:func:`lane_cross_dist_m`); this is the footprint equivalent.

    True only when the worst penetration along the swept path is strictly
    smaller than the current pose's, so a path that keeps or deepens the
    crossing is still refused.
    """
    left, right = _scene_boundaries(scene)
    if left is None and right is None:
        return False
    pos = getattr(scene, "pos", None)
    if pos is None:
        return False
    now = body_pose_cross_depth_m(pos, float(getattr(scene, "heading", 0.0)),
                                  left, right, half_len, half_width)
    if now <= 0.0:
        return False
    ahead = max_body_cross_depth_m(pos, path, left, right,
                                   half_len, half_width)
    return bool(ahead < now - max(0.0, float(margin_m)))


def body_lane_cross_dist_m(scene: Scene, path,
                           half_len: float = HALF_LENGTH_M,
                           half_width: float = HALF_WIDTH_M,
                           max_cross_m: float = 0.05) -> float:
    """First along-path distance where the FULL ego footprint crosses
    a detected lane boundary.

    The centreline-only gate is insufficient: a path can keep its centre
    inside the lane while a yawed car's front/rear corner crosses the
    line.  Each sampled path pose carries a rectangle aligned to the
    local path tangent; every corner is tested against both world-space
    boundaries.  Returns 0 when no corner crosses or no boundaries exist.
    """
    left, right = _scene_boundaries(scene)
    pos = getattr(scene, "pos", None)
    if pos is None:
        return 0.0
    return first_boundary_crossing_m(
        pos, path, left, right, half_len, half_width, max_cross_m)


def body_lane_cross_detail_m(scene: Scene, path,
                             half_len: float = HALF_LENGTH_M,
                             half_width: float = HALF_WIDTH_M,
                             max_cross_m: float = 0.05,
                             ) -> tuple[float, int, str]:
    """Return the first planned body crossing and its provenance.

    The tuple is ``(distance_m, path_index, side)``.  ``path_index`` is
    the segment containing the first sampled crossing and ``side`` is the
    detected ``"left"`` or ``"right"`` boundary.  A zero distance with
    ``-1``/``""`` means that no future body crossing was observed.
    """
    left, right = _scene_boundaries(scene)
    pos = getattr(scene, "pos", None)
    if pos is None:
        return 0.0, -1, ""
    return first_boundary_crossing_detail(
        pos, path, left, right, half_len, half_width, max_cross_m)


def lane_cross_dist_m(scene: Scene, path, max_cross_m: float = 0.35) -> float:
    """Distance along the path at which it first violates a lane boundary.

    Returns > 0 when the path violates a detected left/right boundary
    (``scene.lane_left`` / ``scene.lane_right``) - a hard no-cross rule.
    Returns 0 when no boundary is detected or no violation exists.
    Only samples within 2.5-15 m of the ego are checked (beyond the car
    footprint and within the sensor lane horizon); the boundary coverage
    flag (``_boundary_lateral``) ensures a path turning at a line ending
    at an intersection is not falsely rejected.

    Recovery: when the EGO already sits beyond a boundary (drifted onto
    the shoulder / past the centre line), a path that CONVERGES back into
    the lane is legal - a real stack eases back, it does not stand still.
    Only a path that keeps diverging farther outside, or that never
    returns inside the corridor, is a violation (mountain runs 2026-08-27
    run_fix22: the car started 3 m outside the right boundary and every
    road-aligned arc was rejected with cross=3.00 because its near
    samples were still outside, leaving only a looping arc that spun it
    on the grass).
    """
    left = getattr(scene, "lane_left", None)
    right = getattr(scene, "lane_right", None)
    if left is None and right is None:
        envelope = getattr(scene, "lane_envelope", None)
        if envelope is not None:
            left = getattr(envelope, "left", None)
            right = getattr(envelope, "right", None)
    if left is None and right is None:
        return 0.0
    # Speed-aware violation tolerance: the 0.35 m slack absorbs boundary
    # noise at crawl speed, but at cruise the tyres overshoot a
    # boundary-grazing path by over a metre (fsd_benchmark mountain
    # 2026-09-05: a +1.5 m lane shift allowed AT the right boundary at
    # 5.9 m/s ran the car 1.6 m off the road).  Shrink the tolerance as
    # the planned speed rises; low-speed behaviour is unchanged.
    if max_cross_m > 0.0:
        _tsp = float(getattr(scene, "target_speed", 0.0) or 0.0)
        max_cross_m = float(max_cross_m) * max(0.0, 1.0 - _tsp / 14.0)
    path = np.asarray(path, dtype=float)[:, :2]
    if len(path) < 2:
        return 0.0
    pos = np.asarray(scene.pos[:2], dtype=float)
    fwd = np.array([math.cos(float(scene.heading)),
                    math.sin(float(scene.heading))])

    def _ego_lat(bnd):
        if bnd is None:
            return None
        # Raw signed lateral of the ego, regardless of coverage: the
        # ego often sits beside the START of a windowed boundary (the
        # window cuts the line ~1 m behind the nearest road vertex), so
        # the nearest point is an endpoint and ``covered`` is False even
        # though the car is clearly outside the lane.  The convergence
        # rule below only requires re-entry when the boundary actually
        # covers the path samples, so a line that ends at an
        # intersection is never held against the car.
        return _boundary_lateral(float(pos[0]), float(pos[1]), bnd, fwd)[0]

    e_l = _ego_lat(left)
    e_r = _ego_lat(right)
    l_beyond = e_l is not None and e_l > max_cross_m
    r_beyond = e_r is not None and e_r < -max_cross_m
    l_seen = l_converged = False
    r_seen = r_converged = False
    cum = 0.0
    for i in range(len(path) - 1):
        ax, ay = path[i]
        bx, by = path[i + 1]
        seg = math.hypot(bx - ax, by - ay)
        if seg < 1e-9:
            continue
        n = max(2, int(seg / 0.5) + 1)
        for k in range(n):
            t = k / (n - 1) if n > 1 else 0.0
            px, py = ax + t * (bx - ax), ay + t * (by - ay)
            d0 = math.hypot(px - pos[0], py - pos[1])
            if d0 < 2.5 or d0 > 15.0:
                continue
            lat_l = cov_l = 0.0
            lat_r = cov_r = 0.0
            if left is not None:
                lat_l, cov_l = _boundary_lateral(px, py, left, fwd)
            if right is not None:
                lat_r, cov_r = _boundary_lateral(px, py, right, fwd)
            # Left boundary: legal lane lies right of it (lat <= 0);
            # crossing left into oncoming traffic is forbidden.  Right
            # boundary: legal lane lies left of it (lat >= 0); crossing
            # right off the road edge is forbidden.  Only a boundary that
            # actually extends to this sample (``covered``) can be
            # violated - a line ending at an intersection is not a wall
            # the turn must stop for.
            if left is not None and cov_l:
                l_seen = True
                if l_beyond:
                    # Ego already past the line: diverging farther is a
                    # violation, converging back is recovery.
                    if lat_l > e_l + 0.3:
                        return cum + t * seg
                    if lat_l <= max_cross_m:
                        l_converged = True
                elif lat_l > max_cross_m:
                    return cum + t * seg
            if right is not None and cov_r:
                r_seen = True
                if r_beyond:
                    if lat_r < e_r - 0.3:
                        return cum + t * seg
                    if lat_r >= -max_cross_m:
                        r_converged = True
                elif lat_r < -max_cross_m:
                    return cum + t * seg
        cum += seg
    # An off-corridor start must actually re-enter the lane within the
    # window; a path that drives parallel outside forever is a violation
    # (the drivable gate also rejects it when the camera sees the grass).
    if l_beyond and l_seen and not l_converged:
        return max(cum, 0.1)
    if r_beyond and r_seen and not r_converged:
        return max(cum, 0.1)
    return 0.0


def cost_collision(scene: Scene, path, max_frac: float = 0.15) -> float:
    """Collision cost: 0..1 scaled by how much of the path is inside an
    occupied cell (out-of-grid samples count as occupied = unknown)."""
    bad, total = _path_infractions(scene, path)
    if total == 0:
        return 0.0
    frac = bad / total
    if frac > max_frac:
        return 1.0
    return frac / max_frac


def corridor_free_band(scene: Scene, min_clear_m: float = 3.0,
                       bands: int = 8, max_blocked_bands: int = 3
                       ) -> bool:
    """True when the forward corridor keeps at least one laterally free
    band before the horizon.

    FSD plans over a drivable-space corridor, not just "does this one
    path hit a cell".  A horizontally scattered cluster of roadside
    obstacles still leaves an open lane between them; only a band whose
    occupied cells span the whole lateral width (or nearly all of it)
    actually blocks driving.  This is the spatial-connectivity gate that
    stops a transient LiDAR cluster from declaring "no drivable path":
    the corridor is only blocked when *several* consecutive longitudinal
    bands are fully closed.
    """
    grid = getattr(scene, "grid", None)
    if grid is None:
        return True
    occ = getattr(grid, "obstacle", None)
    if occ is None or occ.size == 0:
        return True
    n_rows = int(grid.n_rows)
    n_cols = int(grid.n_cols)
    if n_cols < 4:
        return True
    # Longitudinal bands AHEAD of the ego.  Row 0 is the most forward
    # row and the ego sits at row n_rows/2 (ego-centred grid), so the
    # scan covers rows 0..ego_row and skips the band right around the
    # ego (the car's own footprint + immediate bumper zone).  The old
    # window skipped rows 0..12% - the 13.5-15 m FAR AHEAD horizon -
    # and counted every row from 12 m ahead back to 14 m BEHIND the
    # car, so rear clutter closed a corridor that was open ahead
    # (found by the bug audit 2026-09-06).
    step = max(1, int(n_rows / bands))
    min_clear_cells = max(1, int(min_clear_m / max(1e-9, grid.res)))
    ego_row = int(n_rows / 2)
    ego_band = max(1, int(n_rows * 0.12))
    blocked = 0
    for r in range(0, ego_row, step):
        if ego_row - r <= ego_band:       # skip the ego's own band
            continue
        row = occ[r]
        # lateral free cells in this band
        free = int((row == 0).sum())
        if free < min_clear_cells:
            blocked += 1
    return blocked < max_blocked_bands


def cost_curvature(path, jerk_w: float = 0.0) -> float:
    """Mean curvature of the path (rad/m), a comfort cost.

    Vectorised turn-angle computation; per-vertex angle between the
    incoming/outgoing segments divided by the LONGER of the two segment
    lengths, zero-length segments skipped.

    Dividing by the incoming edge alone (the original form) makes the
    estimate blow up on near-duplicate vertices: a reference line carries
    consecutive samples a few centimetres apart, and a 30-80 deg kink over
    a 6.5 cm edge reads as 21 rad/m.  Measured on the 2026-11-29 probe
    replay, the lane-centre candidate paid 0.700 (i=36-38) and 21.45 (i=2)
    at ``w_curvature=0.5`` for geometry that is not a real bend - the
    short edge is a sampling artefact, not the curvature of the path.  The
    longer edge is the scale over which the turn actually happens, which
    is also what this docstring has always claimed.
    """
    path = np.asarray(path, dtype=float)[:, :2]
    if len(path) < 4:
        return 0.0
    v1 = path[1:-1] - path[:-2]
    v2 = path[2:] - path[1:-1]
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    ok = (n1 >= 1e-9) & (n2 >= 1e-9)
    if not ok.any():
        return 0.0
    cos_a = np.clip(
        np.sum(v1[ok] * v2[ok], axis=1) / (n1[ok] * n2[ok]), -1.0, 1.0)
    scale = np.maximum(np.maximum(n1[ok], n2[ok]), 1e-6)
    angles = np.arccos(cos_a) / scale
    return float(np.mean(np.abs(angles)))


def cost_lane_align(scene: Scene, path) -> float:
    """Median lateral distance of the path's near segment from the lane reference.

    The reference comes from the single lateral-reference policy
    (``planning.lateral_ref``): the sensor lane centre (vision/LiDAR
    pairing) - the correct centre of the ego lane, not the road
    centreline - with the nav route only as the legacy non-strict
    fallback.  In strict FSD realism the route is never a lateral
    reference, so with no perception lane the cost is 0.0
    ("unscoreable") and this term cannot pull the planner onto the map
    centre line.
    """
    ref, _src = lateral_reference(scene)
    if ref is None or path is None:
        return 0.0
    path = np.asarray(path, dtype=float)[:, :2]
    if len(path) < 2:
        return 0.0
    pos = np.asarray(scene.pos[:2], dtype=float)
    # only evaluate the near part of the path (0..25 m ahead)
    d0 = np.linalg.norm(path - pos, axis=1)
    near = path[d0 <= 25.0]
    if len(near) < 2:
        near = path[: min(4, len(path))]
    # median distance to the nearest route segment (vectorised)
    offs = polyline_point_distances(near, ref)
    return float(np.median(offs)) if len(offs) else 0.0
