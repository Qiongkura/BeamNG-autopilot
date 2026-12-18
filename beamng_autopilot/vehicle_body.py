"""Ego body geometry - one authoritative footprint for the whole stack.

The car's rectangle used to be spelled out in several places (the
candidate constraints, the safety monitor and the live drive loop each
had their own ``2.2 x 0.9``), so a change to the vehicle could leave one
gate checking a different body than the others.  Everything now comes
from :mod:`beamng_autopilot.config` and is projected here, once:
candidate feasibility, the safety monitor, the planner and the live loop
all test the SAME swept rectangle.

Pure geometry only.  Callers pass the detected lane boundaries (a
perception output) and get a crossing answer back - nothing in this
module reads a map route, a lane centre line or a lateral offset, per
the project rule that lateral reference may only come from perception.
"""

from __future__ import annotations

import math

import numpy as np

from beamng_autopilot import config

# Authoritative body halves (see config.EGO_HALF_*_M).
HALF_LENGTH_M = float(config.EGO_HALF_LENGTH_M)
HALF_WIDTH_M = float(config.EGO_HALF_WIDTH_M)

# Pose spacing of the swept-body check.  Consecutive path samples closer
# than this are checked as-is; wider gaps get interpolated poses so a
# yawed corner cannot slip through between two waypoints (the old check
# stamped the rectangle on the waypoints only).
SWEPT_STEP_M = HALF_LENGTH_M / 3.0

# Window (distance from the ego CENTRE) where the planned-path sweep
# looks.  The current pose is checked separately by
# :func:`body_crosses_boundary_now`, whose rectangle reaches exactly
# ``HALF_LENGTH_M`` ahead of the centre - so the sweep starts there and
# the union of the two checks covers the near field with no hole.  (It
# used to start at 2.5 m, which left the band just past the bumper,
# 2.2-2.5 m, unchecked until the car rolled into it.)
SWEEP_NEAR_M = HALF_LENGTH_M
SWEEP_FAR_M = 15.0

# How close to an interior vertex a projection must be for the vertex
# slack to apply.  The slack exists so a path cutting a boundary exactly
# at a bend is still punished; it must NOT apply to a point sitting on a
# segment's infinite extension metres past the paint.  Measured
# 2026-11-29 (STEP4 r3 i=68): the false positives sat 1.5-6.9 m from the
# nearest vertex while legitimate bend crossings sit within 1.1-1.5 m.
VERTEX_SLACK_M = 2.0

# Lateral detection margin added to the body half-width whenever a
# module asks "does this cell intrude into the corridor the car is
# about to drive through?".  The corridor is always a *superset* of the
# body rectangle and is derived here, so no module can invent a second
# size (the live loop used to spell 1.5 / 1.6 / 2.0 out by hand, each
# from a different idea of how wide the car is).
CORRIDOR_MARGIN_M = 0.7
CORRIDOR_HALF_WIDTH_M = HALF_WIDTH_M + CORRIDOR_MARGIN_M


def footprint_corners(centre, heading: float,
                      half_len: float = HALF_LENGTH_M,
                      half_width: float = HALF_WIDTH_M) -> np.ndarray:
    """Four world-space corners of the ego rectangle.

    Row order is front-left, front-right, rear-left, rear-right, relative
    to ``heading`` (the car's forward axis).
    """
    p = np.asarray(centre, dtype=float).ravel()[:2]
    fwd = np.array([math.cos(float(heading)), math.sin(float(heading))])
    lft = np.array([-fwd[1], fwd[0]])
    return np.asarray([
        p + half_len * fwd + half_width * lft,
        p + half_len * fwd - half_width * lft,
        p - half_len * fwd + half_width * lft,
        p - half_len * fwd - half_width * lft,
    ])


def _vertex_slack_applies(pts, best_k: int, best_t: float,
                          wx: float, wy: float) -> bool:
    """Whether the endpoint slack extends coverage past the best segment.

    Only the FIRST/LAST vertex of the whole polyline is a true line end
    (paint stops at an intersection / lane change); an *interior* vertex
    is just a bend of the same boundary, and a crossing exactly at that
    bend must be caught too - otherwise a path that cuts the line at a
    corner is not punished (``cross_right`` vertex repro 2026-08-22).

    Two things make this subtle, both measured on the 2026-11-29 STEP4
    replay:

    * ``best_t`` is the UNCLIPPED projection parameter, so it also fires
      for a point on the segment's infinite EXTENSION - t=32 and t=41
      read ``lat=-6.547`` / ``-7.004`` off a 0.13 m paint band, turning a
      stationary car on pavement into 6 m of "off road".  The slack
      means "hugging the vertex", so it is bounded by the DISTANCE to
      that vertex, not by ``t``.
    * an interior bend legitimately reads ``t`` a hair past 1 (measured
      1.0026-1.0078 at 0.3 m out of a 15 degree bend), so the band must
      not be clamped to ``t <= 1.0`` - doing that dropped every corner
      cutting a bend.

    Which vertex?  The NEAREST end of the best segment, MEASURED, not
    inferred from the sign of ``t``: a corner 0.2 m outside a bend
    projects onto the outgoing segment at t=0.001, and the vertex it
    hugs is that segment's start (the bend), 0.2 m away - not its far
    end 10 m away.
    """
    d_k = math.hypot(wx - pts[best_k][0], wy - pts[best_k][1])
    d_k1 = math.hypot(wx - pts[best_k + 1][0], wy - pts[best_k + 1][1])
    if min(d_k, d_k1) > VERTEX_SLACK_M:
        return False
    if best_t >= 0.98 and best_k < len(pts) - 2:
        return True
    return bool(best_t <= 0.02 and best_k > 0)


def boundary_lateral(wx, wy, ref, fwd):
    """Signed lateral offset of a world point from a boundary polyline.

    Returns ``(lat, covered)`` - ``covered`` is False when the nearest
    polyline point is an endpoint (the boundary simply does not extend
    to that location: a painted line ends at an intersection / a lane
    change, so a path turning there must not be punished as a
    crossing).  Positive lat = left of travel.
    """
    pts = np.asarray(ref[:, :2], dtype=float)
    best = float("inf")
    sign = 0.0
    covered = False
    best_k = None
    best_t = 0.0
    for k in range(len(pts) - 1):
        ax, ay = pts[k]
        bx, by = pts[k + 1]
        abx, aby = bx - ax, by - ay
        l2 = abx * abx + aby * aby
        if l2 < 1e-12:
            continue
        t = float(((wx - ax) * abx + (wy - ay) * aby) / l2)
        tc = min(1.0, max(0.0, t))
        cx, cy = ax + tc * abx, ay + tc * aby
        d = math.hypot(wx - cx, wy - cy)
        # cross product of ref tangent and point offset
        s = float((abx * (wy - ay) - aby * (wx - ax)) / math.sqrt(l2))
        if d < best:
            best = d
            sign = s
            covered = 0.02 < t < 0.98
            best_k = k
            best_t = t
    if best_k is not None and not covered:
        covered = _vertex_slack_applies(pts, best_k, best_t, wx, wy)
    # No fwd-based sign flip: the boundary polylines are stored in
    # their own travel direction (map prior near->far, sensor lanes
    # along the ego's forward at capture time).  A lane crossing is a
    # WORLD constraint - never into the oncoming lane, never off the
    # road edge - independent of which way the car happens to point at
    # a bend (hairpin repro 2026-08-22: the flip inverted every
    # in-lane candidate into a "crossing" at the apex, so the planner
    # only had cross-lot arcs left and drove off the road).
    return sign, covered


def corners_cross_boundaries(corners, left, right,
                             max_cross_m: float = 0.05) -> bool:
    """Whether any body corner lies beyond a detected boundary.

    ``left`` is the boundary the car must stay left-of (its lateral
    offset must stay positive), ``right`` the one it must stay right-of.
    """
    if left is not None:
        for c in corners:
            lat, covered = boundary_lateral(
                float(c[0]), float(c[1]), left, None)
            if covered and lat > max_cross_m:
                return True
    if right is not None:
        for c in corners:
            lat, covered = boundary_lateral(
                float(c[0]), float(c[1]), right, None)
            if covered and lat < -max_cross_m:
                return True
    return False


def corner_cross_depth(corners, left, right) -> float:
    """How far the deepest corner is beyond a detected boundary.

    Counterpart of :func:`corners_cross_boundaries` that returns the
    MAGNITUDE instead of a flag.  A car already outside its lane must be
    allowed to converge back, and telling a recovery apart from a
    worsening crossing needs the depth, not just "is over the line".
    """
    depth = 0.0
    if left is not None:
        for c in corners:
            lat, covered = boundary_lateral(
                float(c[0]), float(c[1]), left, None)
            if covered and lat > depth:
                depth = float(lat)
    if right is not None:
        for c in corners:
            lat, covered = boundary_lateral(
                float(c[0]), float(c[1]), right, None)
            if covered and -lat > depth:
                depth = float(-lat)
    return depth


def body_pose_cross_depth_m(pos, heading: float, left, right,
                            half_len: float = HALF_LENGTH_M,
                            half_width: float = HALF_WIDTH_M) -> float:
    """Penetration of the CURRENT body rectangle beyond the boundaries."""
    if left is None and right is None:
        return 0.0
    p = np.asarray(pos, dtype=float).ravel()
    if p.size < 2 or not np.isfinite(p[:2]).all():
        return 0.0
    return corner_cross_depth(
        footprint_corners(p[:2], float(heading), half_len, half_width),
        left, right)


def body_crosses_boundary_now(pos, heading: float, left, right,
                              half_len: float = HALF_LENGTH_M,
                              half_width: float = HALF_WIDTH_M,
                              max_cross_m: float = 0.05) -> bool:
    """Whether the CURRENT body rectangle crosses a detected boundary."""
    if left is None and right is None:
        return False
    p = np.asarray(pos, dtype=float).ravel()
    if p.size < 2 or not np.isfinite(p[:2]).all():
        return False
    corners = footprint_corners(p[:2], float(heading),
                                half_len, half_width)
    return corners_cross_boundaries(corners, left, right, max_cross_m)


def _vertex_tangents(pts: np.ndarray) -> np.ndarray:
    """Per-vertex path tangents (central difference, forward/back at ends)."""
    tv = np.empty_like(pts)
    tv[0] = pts[1] - pts[0]
    tv[-1] = pts[-1] - pts[-2]
    if len(pts) > 2:
        tv[1:-1] = pts[2:] - pts[:-2]
    return tv


def first_boundary_crossing_detail(pos, path, left=None, right=None,
                                   half_len: float = HALF_LENGTH_M,
                                   half_width: float = HALF_WIDTH_M,
                                   max_cross_m: float = 0.05,
                                   near_m: float = SWEEP_NEAR_M,
                                   far_m: float = SWEEP_FAR_M,
                                   step_m: float = SWEPT_STEP_M,
                                   ) -> tuple[float, int, str]:
    """Where the swept body FIRST crosses a boundary, with provenance.

    Same swept-pose sampling as :func:`first_boundary_crossing_m`, but it
    also reports WHICH path segment and WHICH detected boundary produced
    the first violation, so the safety layer can split a near-field
    crossing (act now) from a far-field one (slow down, re-plan) and
    telemetry can say where the crossing sits instead of only "crossed".

    Returns ``(distance_m, path_index, side)``: the along-path distance
    of the first crossing (same value :func:`first_boundary_crossing_m`
    returns), the index of the path SEGMENT it was found on (the pose
    between ``path[i]`` and ``path[i+1]``), and ``"left"`` / ``"right"``
    for the boundary that was crossed.  ``(0.0, -1, "")`` when no corner
    crosses or no boundaries exist.
    """
    if (left is None and right is None) or path is None:
        return 0.0, -1, ""
    pth = np.asarray(path, dtype=float)[:, :2]
    if len(pth) < 2:
        return 0.0, -1, ""
    origin = np.asarray(pos, dtype=float).ravel()[:2]
    tangents = _vertex_tangents(pth)
    step = float(step_m) if step_m and step_m > 0.0 else SWEPT_STEP_M
    cum = 0.0
    for i in range(len(pth) - 1):
        a, b = pth[i], pth[i + 1]
        seg = float(np.linalg.norm(b - a))
        if not np.isfinite(seg) or seg <= 1e-12:
            continue
        n = max(1, int(math.ceil(seg / step)))
        for k in range(1, n + 1):
            t = k / float(n)
            p = a + (b - a) * t
            d0 = float(np.linalg.norm(p - origin))
            if d0 < near_m or d0 > far_m:
                continue
            tv = (1.0 - t) * tangents[i] + t * tangents[i + 1]
            if float(np.linalg.norm(tv)) < 1e-9:
                tv = b - a
            heading = math.atan2(float(tv[1]), float(tv[0]))
            corners = footprint_corners(p, heading, half_len, half_width)
            if left is not None:
                for c in corners:
                    lat, covered = boundary_lateral(
                        float(c[0]), float(c[1]), left, None)
                    if covered and lat > max_cross_m:
                        return max(cum + t * seg, 0.1), i, "left"
            if right is not None:
                for c in corners:
                    lat, covered = boundary_lateral(
                        float(c[0]), float(c[1]), right, None)
                    if covered and lat < -max_cross_m:
                        return max(cum + t * seg, 0.1), i, "right"
        cum += seg
    return 0.0, -1, ""


def first_boundary_crossing_m(pos, path, left=None, right=None,
                              half_len: float = HALF_LENGTH_M,
                              half_width: float = HALF_WIDTH_M,
                              max_cross_m: float = 0.05,
                              near_m: float = SWEEP_NEAR_M,
                              far_m: float = SWEEP_FAR_M,
                              step_m: float = SWEPT_STEP_M) -> float:
    """First along-path distance where the swept body crosses a boundary.

    The centreline-only gate is insufficient: a path can keep its centre
    inside the lane while a yawed car's front/rear corner crosses the
    line.  Every path pose carries the same body rectangle as the safety
    monitor and the candidate feasibility gate, aligned to the local path
    tangent; poses are interpolated every ``step_m`` so a corner cannot
    hide between two waypoints.  Poses within ``near_m`` of the ego are
    skipped (the current body is checked by
    :func:`body_crosses_boundary_now`) and poses beyond ``far_m`` are
    outside the sensor lane horizon.

    Returns 0.0 when no corner crosses or no boundaries exist.  The
    segment/side provenance is available from
    :func:`first_boundary_crossing_detail`.
    """
    dist, _idx, _side = first_boundary_crossing_detail(
        pos, path, left, right, half_len, half_width, max_cross_m,
        near_m, far_m, step_m)
    return dist


def max_body_cross_depth_m(pos, path, left=None, right=None,
                           half_len: float = HALF_LENGTH_M,
                           half_width: float = HALF_WIDTH_M,
                           near_m: float = SWEEP_NEAR_M,
                           far_m: float = SWEEP_FAR_M,
                           step_m: float = SWEPT_STEP_M) -> float:
    """Deepest body penetration beyond a boundary along the swept path.

    Same swept-pose sampling as :func:`first_boundary_crossing_m`, but it
    keeps the WORST penetration over the whole window instead of the first
    violation.  Comparing it with the current pose's penetration is what
    decides whether a path is converging back into the lane or still
    driving deeper outside (a path that swings out and only then returns
    therefore does not count as a recovery).
    """
    if (left is None and right is None) or path is None:
        return 0.0
    pth = np.asarray(path, dtype=float)[:, :2]
    if len(pth) < 2:
        return 0.0
    origin = np.asarray(pos, dtype=float).ravel()[:2]
    tangents = _vertex_tangents(pth)
    step = float(step_m) if step_m and step_m > 0.0 else SWEPT_STEP_M
    worst = 0.0
    for i in range(len(pth) - 1):
        a, b = pth[i], pth[i + 1]
        seg = float(np.linalg.norm(b - a))
        if not np.isfinite(seg) or seg <= 1e-12:
            continue
        n = max(1, int(math.ceil(seg / step)))
        for k in range(1, n + 1):
            t = k / float(n)
            p = a + (b - a) * t
            d0 = float(np.linalg.norm(p - origin))
            if d0 < near_m or d0 > far_m:
                continue
            tv = (1.0 - t) * tangents[i] + t * tangents[i + 1]
            if float(np.linalg.norm(tv)) < 1e-9:
                tv = b - a
            heading = math.atan2(float(tv[1]), float(tv[0]))
            corners = footprint_corners(p, heading, half_len, half_width)
            worst = max(worst, corner_cross_depth(corners, left, right))
    return worst


def forward_sweep_path(path, pos) -> np.ndarray:
    """Connect this pose to the forward part of an ordered sensor path.

    Project onto *segments*. A nearest vertex can be behind the car on a
    sparse reference, making a spurious U-turn through its rear footprint.
    Include the approach to a path that starts ahead of the ego.
    """
    empty = np.empty((0, 2))
    pts, ego = np.asarray(path, dtype=float), np.asarray(pos, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 2 or ego.ndim != 1 or ego.size < 2:
        return empty
    pts, ego = pts[:, :2], ego[:2]
    if len(pts) < 2 or not np.isfinite(pts).all() or not np.isfinite(ego).all():
        return empty
    pts = pts[np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-8]]
    if len(pts) < 2:
        return empty
    segments = np.diff(pts, axis=0)
    denom = np.sum(segments ** 2, axis=1)
    fraction = np.clip(np.sum((ego - pts[:-1]) * segments, axis=1) / denom, 0., 1.)
    projected = pts[:-1] + fraction[:, None] * segments
    i = int(np.argmin(np.linalg.norm(projected - ego, axis=1)))
    result = np.vstack((ego, projected[i], pts[i + 1:]))
    return result[np.r_[True, np.linalg.norm(np.diff(result, axis=0), axis=1) > 1e-8]]


def _grid_contact(dx, dy, ux, uy, length, half_len, half_width, cell_half):
    """First contact of a translating oriented body and axis-aligned cells.

    On each separating axis the overlap is an interval of travel. Their
    intersection is exact for a straight segment, including cell faces.
    """
    ax, ay = abs(ux), abs(uy)
    cell_projection = cell_half * (ax + ay)
    front = dx * ux + dy * uy
    lateral = np.abs(dy * ux - dx * uy)
    reach = half_len + cell_projection
    possible = ((lateral <= half_width + cell_projection)
                & (front + reach >= 0.) & (front - reach <= length))
    if not np.any(possible):
        return math.inf
    front = front[possible]
    enter = np.maximum(0., front - reach)
    leave = np.minimum(length, front + reach)
    for delta, speed, span in (
            (dx[possible], ux, half_len * ax + half_width * ay + cell_half),
            (dy[possible], uy, half_len * ay + half_width * ax + cell_half)):
        if abs(speed) < 1e-12:
            leave[np.abs(delta) > span] = -1.
        else:
            a, b = (delta - span) / speed, (delta + span) / speed
            enter = np.maximum(enter, np.minimum(a, b))
            leave = np.minimum(leave, np.maximum(a, b))
    return float(np.min(enter[enter <= leave + 1e-9], initial=math.inf))


def swept_grid_clearance_m(path, grid, *, half_width=HALF_WIDTH_M,
                           half_len=HALF_LENGTH_M, max_dist=30., start_heading=None) -> float:
    """Travel remaining until first body contact, in metres from this pose.

    Work in grid axes, where each occupied pixel is an entire square.
    Consecutive segments meet at a vertex. Sweep the yaw change there too,
    with conservative padding for the maximum corner motion between poses.
    An occupied cell touching the current body is an immediate stop. The
    sensor pipeline already excludes self returns.
    """
    if path is None or grid is None or len(path) < 2:
        return math.inf
    points = np.asarray(path, dtype=float)[:, :2]
    if not np.isfinite(points).all() or not math.isfinite(float(grid.heading)):
        return 0.
    rows, cols = np.nonzero(grid.obstacle)
    if not len(rows):
        return math.inf
    ch, sh = math.cos(grid.heading), math.sin(grid.heading)
    points = (points - np.asarray(grid.origin)[:2]) @ np.array([[ch, -sh], [sh, ch]])
    x = grid.max_x - (rows + .5) * grid.res
    y = grid.max_y - (cols + .5) * grid.res
    h = .5 * grid.res
    radius = math.hypot(half_len, half_width)
    far = radius + math.sqrt(2.) * h
    travel = 0.
    previous = 0. if np.linalg.norm(points[0]) < 1e-6 else None
    if start_heading is not None:
        previous = float(start_heading) - float(grid.heading)
        if not math.isfinite(previous):
            return 0.
    for start, delta in zip(points, np.diff(points, axis=0)):
        length = math.hypot(*delta)
        if length <= 1e-9:
            continue
        ux, uy = delta / length
        length = min(length, max_dist - travel)
        yaw = math.atan2(uy, ux)
        change = 0. if previous is None else math.remainder(yaw - previous, math.tau)
        dx, dy = x - start[0], y - start[1]
        if abs(change) > 1e-8:
            near = (dx * dx + dy * dy <= far * far)
            if np.any(near):
                # Each midpoint covers an interval of yaw. Chord length
                # bounds how far any corner travels from its midpoint.
                n = int(math.ceil(abs(change) / math.radians(5.)))
                pad = 2. * radius * math.sin(abs(change) / (4. * n))
                for i in range(n):
                    angle = previous + change * (i + .5) / n
                    if _grid_contact(dx[near], dy[near], math.cos(angle), math.sin(angle),
                                     0., half_len + pad, half_width + pad, h) == 0.:
                        return travel
        hit = _grid_contact(dx, dy, ux, uy, length, half_len, half_width, h)
        if math.isfinite(hit):
            return travel + hit
        travel += length
        if travel >= max_dist:
            break
        previous = yaw
    return math.inf
