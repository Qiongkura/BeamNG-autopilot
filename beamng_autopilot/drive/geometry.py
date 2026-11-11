"""Pure path / heading geometry used by the FSD drive loop.

Extracted verbatim from ``fsd_drive.py`` on 2026-11-11.  Every function
here is stateless: it takes the path array (or scalar) it needs and returns
a value, with no reference to the session, the connector or module
constants from ``fsd_drive``.
"""

from __future__ import annotations

import math

import numpy as np

from beamng_autopilot.planning.arbiter import (
    bearing_diff_deg, polyline_bearing,
)


def _trim_backtrack(route):
    """Drop a terminal backtracking tail from a road-graph route.

    When the goal is NOT on the road network, ``route_with_edges`` appends
    a straight segment from the last road node to the off-road goal - the
    route doubles back against the road direction and the final ~2 m of
    centreline / edge data point the wrong way (the end-zone reference
    then aimed left and the car parked 1.4-1.7 m off the lane centre,
    opt35-38).  The end-zone reference must only use the real road part,
    so cut the route at the first terminal direction reversal.
    """
    r = np.asarray(route[:, :2], dtype=float)
    n = len(r)
    if n < 6:
        return r
    seg = np.diff(r, axis=0)
    ang = np.arctan2(seg[:, 1], seg[:, 0])
    for k in range(n - 3, 2, -1):
        a = ang[max(0, k - 4):k]
        b = ang[k:k + 2]
        if len(a) and len(b):
            da = np.arctan2(np.sin(a - b[0]), np.cos(a - b[0]))
            if float(np.median(np.abs(da))) > 2.0:
                return r[:k]
    return r


def _path_errors_steer_frame(path, pos, heading: float):
    """(lateral_error_m, heading_error_rad) in the STEER-feedback frame.

    Both are expressed as what the wheel should do: positive = steer
    right.  Lateral is positive when the ego sits left of the path;
    heading is positive when the nose must turn right (BeamNG heading
    decreases when steering right, so ``heading - path_dir`` already has
    that sign).  Measured against the trajectory the planner published -
    never a map line or an offset constant.
    """
    if path is None:
        return 0.0, 0.0
    pth = np.asarray(path, dtype=float)[:, :2]
    if len(pth) < 2:
        return 0.0, 0.0
    p = np.asarray(pos, dtype=float)[:2]
    a, b = pth[:-1], pth[1:]
    ab = b - a
    l2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
    t = np.clip(((p[None, :] - a) * ab).sum(axis=1) / l2, 0.0, 1.0)
    proj = a + t[:, None] * ab
    d = np.linalg.norm(proj - p[None, :], axis=1)
    j = int(np.argmin(d))
    seg = ab[j]
    length = float(np.linalg.norm(seg))
    if length < 1e-9:
        return 0.0, 0.0
    u = seg / length
    off = p - proj[j]
    # cross(u, off) > 0  <=>  the ego is LEFT of the path direction
    lat = float(u[0] * off[1] - u[1] * off[0])
    head = (float(heading) - float(math.atan2(u[1], u[0])) + math.pi)         % (2.0 * math.pi) - math.pi
    return lat, head


def _ref_bearing(ref, pos, min_m: float = 1.5, max_m: float = 20.0):
    """Bearing (deg) of the near-ahead part of a reference polyline."""
    if ref is None or len(ref) < 2:
        return None
    r = np.asarray(ref[:, :2], dtype=float)
    p = np.asarray(pos[:2], dtype=float)
    d = np.linalg.norm(r - p, axis=1)
    sel = np.flatnonzero((d >= min_m) & (d <= max_m))
    if len(sel) < 2:
        sel = np.flatnonzero(d >= min_m)
    if len(sel) < 2:
        return None
    i, j = int(sel[0]), int(sel[-1])
    v = r[j] - r[i]
    L = float(np.linalg.norm(v))
    if L < 1e-9:
        return None
    return round(float(math.degrees(math.atan2(v[1], v[0]))), 1)


def _path_radius_m(path, pos, heading, near_m: float = 1.5,
                   horizon_m: float = 20.0):
    """Smallest curve radius on the near-ahead path, or None.

    Same near-ahead window the curvature feed-forward uses; the radius
    comes from the standard three-point curvature
    ``2*|cross| / (n1*n2*(n1+n2))`` between consecutive path segments,
    which is independent of the sampling step.  ``None`` means "no
    measurable bend", which the longitudinal planner reads as "no
    curvature cap" - absent evidence must not invent a penalty.
    """
    if path is None:
        return None
    p = np.asarray(path, dtype=float)[:, :2]
    if len(p) < 3:
        return None
    pos2 = np.asarray(pos, dtype=float)[:2]
    d = np.linalg.norm(p - pos2, axis=1)
    i0 = int(np.argmin(d))
    fwd = np.array([math.cos(float(heading)), math.sin(float(heading))])
    arc = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    base = float(arc[i0])
    sel = [j for j in range(i0, len(p) - 1)
           if float(arc[j]) - base <= horizon_m
           and float((p[j] - pos2) @ fwd) >= near_m]
    if len(sel) < 3:
        return None
    seg = np.diff(p[sel[0]:sel[-1] + 1], axis=0)
    n1 = np.linalg.norm(seg, axis=1)
    n2 = n1[1:]
    cross = np.abs(seg[:-1, 0] * seg[1:, 1] - seg[:-1, 1] * seg[1:, 0])
    curv = 2.0 * cross / np.maximum(n1[:-1] * n2 * (n1[:-1] + n2), 1e-9)
    curv = curv[curv > 1e-6]
    if len(curv) == 0:
        return None
    return float(1.0 / float(np.max(curv)))


def _path_curvature_ff(path, pos, heading, near_m: float = 1.5,
                       horizon_m: float = 8.0, wheelbase: float = 2.9,
                       ratio: float = 0.6, max_ff: float = 0.40) -> float:
    """Feed-forward steering from the chosen path's near-ahead curvature.

    The ~1.4 s control loop only reacts to the PurePursuit target at the
    lookahead point, so at 2 m/s the car has already passed the entry of
    a hairpin before the pursuit asks for the turn (fix37-41 runs: the
    first -110 -> -24 deg bend was missed every time and the car ran
    straight past the apex).  A feed-forward term from the path curvature
    2-10 m ahead starts the turn as soon as the path bends.

    Returns a NORMALIZED steering input (negative = left), scaled by how
    aligned the ego heading is with the path so a sideways rejoin is not
    fought.  ``ratio`` is the rad-per-normalized-input steering ratio used
    by the pursuit conversion below.
    """
    if path is None or len(path) < 4:
        return 0.0
    p = np.asarray(path[:, :2], dtype=float)
    pos2 = np.asarray(pos[:2], dtype=float)
    n = len(p)
    d = np.linalg.norm(p - pos2, axis=1)
    i0 = int(np.argmin(d))
    arc = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    base = float(arc[i0])
    idxs = [i0]
    for tgt in (near_m, near_m + horizon_m):
        j = i0
        while j < n - 1 and float(arc[j]) - base < tgt:
            j += 1
        idxs.append(j)
    i1, i2 = idxs[1], idxs[2]
    if i2 - i1 < 2:
        return 0.0

    def _tangent(i: int) -> np.ndarray:
        a = max(0, i - 1)
        b = min(n - 1, i + 1)
        v = p[b] - p[a]
        L = float(np.linalg.norm(v))
        return (v / L) if L > 1e-9 else np.array([1.0, 0.0])

    t1 = _tangent(i1)
    t2 = _tangent(i2)
    th1 = math.atan2(float(t1[1]), float(t1[0]))
    th2 = math.atan2(float(t2[1]), float(t2[0]))
    dth = (th2 - th1 + math.pi) % (2.0 * math.pi) - math.pi
    ds = max(1e-3, float(arc[i2] - arc[i1]))
    kappa = dth / ds
    align = float(np.clip(
        math.cos(th1 - float(heading)), 0.0, 1.0))
    ff = -kappa * wheelbase / ratio   # left curve (kappa>0) -> negative input
    return float(np.clip(ff * (0.3 + 0.7 * align), -max_ff, max_ff))


def _snap_heading(nav_route, rx: float, ry: float, h_seg: float,
                  max_diff_deg: float = 45.0,
                  reference_heading: float | None = None,
                  reference_max_yaw_deg: float = 60.0) -> float:
    """Heading the spawn snap should face the car along.

    ``h_seg`` is the bearing of the route's FIRST interpolated segment
    (nearest vertex -> next vertex).  On a road-graph A* route that first
    segment can be a graph diagonal - the chain zigzags between nodes
    before settling onto the road - while the road itself runs a very
    different way.  The snap therefore faces the car along the route's
    near-ahead bearing (1.5-20 m window, which averages out the start
    zigzag) whenever the two disagree by more than ``max_diff_deg``.

    ``reference_heading`` is the current road-aligned heading.  When BOTH
    the route's first segment and its near-ahead bearing disagree with
    that road heading, the route is a backwards/U-turn route from this
    start (2026-09-18: goal (56,869) made the car spawn at 172 deg on a
    road whose local tangent was -108 deg; it immediately entered the
    obstacle/guardrail area).  In that case keep the road heading instead
    of turning the car across the lane.  The caller may then fail closed
    or choose a forward goal; it must never drive across the road just to
    satisfy a destination route.
    """
    b = polyline_bearing(np.asarray(nav_route, dtype=float)[:, :2],
                         np.array([rx, ry], dtype=float))
    if b is None:
        return (float(reference_heading) if reference_heading is not None
                else h_seg)
    if (reference_heading is not None
            and abs(bearing_diff_deg(b, reference_heading))
            > float(reference_max_yaw_deg)
            and abs(bearing_diff_deg(h_seg, reference_heading))
            > float(reference_max_yaw_deg)):
        return float(reference_heading)
    if abs(bearing_diff_deg(b, h_seg)) > max_diff_deg:
        return b
    return h_seg


def _climb_clearance_ok(fwd_clear_guarded: float,
                        min_clear_m: float = 3.0) -> bool:
    """True when guarded forward clearance exceeds min_clear_m (including +inf)."""
    c = float(fwd_clear_guarded)
    return not math.isnan(c) and c > float(min_clear_m)
