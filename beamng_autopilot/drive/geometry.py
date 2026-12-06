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


def _ff_window_indices(arc: np.ndarray, i0: int, near_m: float,
                       horizon_m: float) -> tuple[int, int]:
    """First vertex past the sampling gap, then ``horizon_m`` beyond it.

    A planning path starts at the ego and is then resampled on a uniform
    grid, but the FIRST segment is whatever the planner left between the
    ego and that grid: measured on s36_live_r1, 33 of 48 frames had a
    first step > 2 m (median 3.66, max 7.31) while the rest of the chain
    sat at ~1.56 m.  ``_path_curvature_ff``'s tangent differences
    neighbours, so an index pair straddling that hole compares two points
    on OPPOSITE sides of a gap the path never covered - the angle between
    them is the gap's, not the road's.  ``near_m = 1.5`` then lands on
    i0+1 by construction, putting the near sample exactly on the far side
    of the hole and shrinking the curvature denominator (ds 3.17-6.25 m
    instead of the designed 8.0) while inflating dtheta to 13.7-27.3 deg:
    s36 i=13 read kappa=0.1000 and saturated ff_steer at -0.400 to
    command a hard LEFT while ``ref_lat = -0.299`` asked for a slight
    RIGHT - the car was steered onto the centre line by a curvature that
    only existed in the gap.

    So a measurement window must not straddle a gap.  Walk to the first
    vertex more than ``near_m`` along, then reject it while the step that
    ENTERED it is far above the local sampling density.  That density has
    to be measured on the FAR side of the candidate step: a slice that
    still contains the hole returns the hole's own length as the median,
    which is how the first version of this guard failed to fire on
    s36 i=13, where the single preceding step WAS the 4.35 m gap.
    """
    n = len(arc)
    base = float(arc[i0])
    i_start = i0
    while i_start < n - 2 and float(arc[i_start]) - base < near_m:
        i_start += 1
    steps = np.diff(arc)
    if i_start > i0 and i_start + 1 < n:
        ahead = steps[i_start:min(len(steps), i_start + 4)]
        local = float(np.median(ahead)) if len(ahead) else 0.0
        if local > 1e-9 and float(steps[i_start - 1]) > 2.0 * local:
            i_start += 1
    i1 = int(min(i_start, n - 1))
    j = i1
    while j < n - 1 and float(arc[j]) - float(arc[i1]) < horizon_m:
        j += 1
    return i1, int(j)


#: Curvature below this gives no feed-forward steering.  1/60 means the path
#: has to bend tighter than a 60 m radius before the term reacts.
#:
#: Why (2026-12-06, docs §8.46-§8.47): the perceived lane centre is not a
#: smooth line.  Measured on the live runs, its direction changes by a median
#: of 3.7 deg between neighbouring samples about 1.5 m apart.  The term turned
#: that roughness into steering: on the live runs it pushed against the return
#: to the lane centre on 69% of the frames where it was active, and in the
#: closed-loop bench switching it off halved the swaying on a straight road.
#:
#: Why 1/60 is large enough.  The roughness does not step in the same
#: direction from one sample to the next, so over the ~8 m window most of it
#: cancels: the turn between the two window ends is a small fraction of the
#: 3.7 deg and, divided by the window length, lands well below 1/60.  (An
#: earlier comment divided 3.7 deg by the 1.5 m sample spacing, got "about
#: 1/23" and called 1/60 larger than it.  Both halves were wrong: 1/60 is
#: smaller than 1/23, and the term divides by the window length.)
#:
#: A dead band of 1/60 m keeps the term for every real bend (the bench shows
#: no change for R = 30 / 15 / 10 m) while removing the part that came from
#: roughness alone.
_FF_MIN_CURVATURE = 1.0 / 60.0

#: Shortest piece of path the term will read.  A window this short has only
#: three to five samples, and dividing the turn by two or three metres turns
#: a small kink into a full-size steering command.
_FF_MIN_WINDOW_M = 5.0

#: Shortest span a direction is measured over.  The lane line is sampled
#: 0.5 m apart near the car and 1.5 m apart further on, so a direction taken
#: from the two neighbouring samples can span well under a metre near the car
#: (median 1.07 m, smallest 0.69 m on the live runs) and follows one kink.
_FF_MIN_BASELINE_M = 2.5

#: Shortest distance allowed between the arc positions of the two directions;
#: the curvature is the turn between them divided by this.
_FF_MIN_SEPARATION_M = 3.0


def _ff_chord(p: np.ndarray, arc: np.ndarray, i: int, lo: int,
              hi: int) -> tuple[float, float] | None:
    """Direction of the path at sample ``i`` and the arc position it holds.

    The direction is that of the chord from ``p[a]`` to ``p[b]`` with
    ``a <= i <= b``, widened outwards from the neighbouring samples until the
    chord is at least ``_FF_MIN_BASELINE_M`` long.  The arc position is the
    middle of the chord: on a circle the direction of a chord is the direction
    of the arc at its middle.  ``None`` when the chord has no length.
    """
    a = max(lo, i - 1)
    b = min(hi, i + 1)
    while float(arc[b] - arc[a]) < _FF_MIN_BASELINE_M \
            and (a > lo or b < hi):
        if a > lo:
            a -= 1
        if b < hi and float(arc[b] - arc[a]) < _FF_MIN_BASELINE_M:
            b += 1
    v = p[b] - p[a]
    L = float(np.linalg.norm(v))
    if L < 1e-9:
        return None
    return (math.atan2(float(v[1]), float(v[0])),
            0.5 * float(arc[a] + arc[b]))


def _ff_window_curvature(p: np.ndarray, arc: np.ndarray, i0: int,
                         i1: int, i2: int, pos2: np.ndarray
                         ) -> tuple[float, float] | None:
    """Curvature of the path inside the window ``i1..i2`` and the direction of
    the path at the near end of the window, or ``None``.

    The direction is read at each end of the window (``_ff_chord``) and the
    turn between the two is divided by the distance between them.  Only the
    ends of the window enter, so a badly placed sample in the middle of it
    cannot set the result.

    The near direction must not reach back across the step from the ego
    point to the first sample of the line, which is not road.  The ego point
    is sample ``i0`` when the sample nearest to the car is the car itself.
    """
    _ego_is_p0 = float(np.linalg.norm(p[i0] - pos2)) < 1e-6
    _lo1 = i1 if (_ego_is_p0 and i1 == i0 + 1) else max(0, i1 - 1)
    near = _ff_chord(p, arc, i1, _lo1, len(p) - 1)
    far = _ff_chord(p, arc, i2, i1, len(p) - 1)
    if near is None or far is None:
        return None
    th1, s1 = near
    th2, s2 = far
    if s2 - s1 < _FF_MIN_SEPARATION_M:
        return None
    dth = (th2 - th1 + math.pi) % (2.0 * math.pi) - math.pi
    return dth / float(s2 - s1), th1


def _path_curvature_ff(path, pos, heading, near_m: float = 1.5,
                       horizon_m: float = 8.0, wheelbase: float = 2.9,
                       ratio: float = 0.6, max_ff: float = 0.40,
                       min_curvature: float = _FF_MIN_CURVATURE) -> float:
    """Feed-forward steering from the chosen path's near-ahead curvature.

    The ~1.4 s control loop only reacts to the PurePursuit target at the
    lookahead point, so at 2 m/s the car has already passed the entry of a
    hairpin before the pursuit asks for the turn (fix37-41 runs: the
    first -110 -> -24 deg bend was missed every time and the car ran
    straight past the apex).  A feed-forward term from the path curvature
    2-10 m ahead starts the turn as soon as the path bends.

    Returns a NORMALIZED steering input (negative = left), scaled by how
    aligned the ego heading is with the path so a sideways rejoin is not
    fought.  ``ratio`` is the rad-per-normalized-input steering ratio used
    by the pursuit conversion below.

    ``min_curvature`` is a dead band (see ``_FF_MIN_CURVATURE``); pass 0.0
    to get the term without it.

    How the curvature is read: see ``_ff_window_curvature``.  On a circle
    this gives the true curvature however the samples are spaced.

    Known limit: widening a span can reach one sample outside the window.  On
    a straight line with 1.5 m spacing, one sample moved 0.4 m sideways at
    the first sample inside either end still gives about 0.085; the samples
    before that (docs §8.49) read 0.0.
    """
    if path is None or len(path) < 4:
        return 0.0
    p = np.asarray(path[:, :2], dtype=float)
    pos2 = np.asarray(pos[:2], dtype=float)
    d = np.linalg.norm(p - pos2, axis=1)
    i0 = int(np.argmin(d))
    arc = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    i1, i2 = _ff_window_indices(arc, i0, near_m, horizon_m)
    if i1 - i0 < 0 or i2 - i1 < 2:
        return 0.0
    if float(arc[i2] - arc[i1]) < _FF_MIN_WINDOW_M:
        return 0.0
    read = _ff_window_curvature(p, arc, i0, i1, i2, pos2)
    if read is None:
        return 0.0
    kappa, th1 = read
    if abs(kappa) < float(min_curvature):
        return 0.0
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
