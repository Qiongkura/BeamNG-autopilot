"""Lane-edge geometry: legal-lane view, edge offsets and route agreement.

Extracted verbatim from ``planner/core.py`` on 2026-11-11.  Every function
here is pure geometry: it takes the route/edge/lane arrays plus the few
constants it needs, and never touches ``LocalPlanner``.  The planner keeps
the policy (which edge to trust, when to apply the correction) and calls
these with its own configured values.
"""

from __future__ import annotations

import math

import numpy as np

from .constants import (
    LANE_BOUNDARY_CLEAR_M, LANE_BOUNDARY_CORRECTION_MAX_M,
    LANE_BOUNDARY_MAX_M, LANE_EDGE_PULL_MAX_M, LANE_EDGE_RIGHT_MAX_DEV_M,
    LANE_WIDTH_DEFAULT_M, _MapLaneBoundary,
)
from .geometry import _point_lat_offset, _smoothstep

from beamng_autopilot.traffic import RoadRuleView, legal_lane_view


def map_legal_lane(road_rule: RoadRuleView | None):
    """Return (LegalLaneView|None, map no-cross boundary list)."""
    view = legal_lane_view(road_rule)
    boundaries: list[_MapLaneBoundary] = []
    if view is None or not view.legal or road_rule is None:
        return view, boundaries
    if not (road_rule.in_pos and road_rule.out_pos and road_rule.right_vec):
        return view, boundaries
    p1 = np.asarray(road_rule.in_pos[:2], dtype=float)
    p2 = np.asarray(road_rule.out_pos[:2], dtype=float)
    right = np.asarray(road_rule.right_vec[:2], dtype=float)
    rn = float(np.linalg.norm(right))
    if rn < 1e-9:
        return view, boundaries
    right = right / rn
    for offset_m, allowed_side in view.boundaries:
        a = p1 + right * offset_m
        b = p2 + right * offset_m
        boundaries.append(_MapLaneBoundary(
            np.vstack([a, b]), allowed_side))
    return view, boundaries


def boundary_path_offset(x: float, y: float, edge_pts, side: float,
                         lane_width: float,
                         corr_max: float
                         = LANE_BOUNDARY_CORRECTION_MAX_M
                         ) -> float | None:
    """Signed lateral shift that keeps a path point clear of an edge.

    ``side`` is -1.0 for a right boundary (painted line / wall /
    guardrail) and +1.0 for a left boundary.  The returned offset is
    positive to the right of the path tangent, matching
    ``_point_lat_offset``; ``None`` means the boundary is too far or
    not clearly on the expected side, so the caller keeps the nav
    route point.  The nav route is the lane centre: a far edge adds
    no correction at all.
    """
    edge_pts = np.asarray(edge_pts[:, :2], dtype=float)
    if len(edge_pts) < 2:
        return None
    lane_width = float(lane_width)
    if not math.isfinite(lane_width) or lane_width <= 0.0:
        lane_width = LANE_WIDTH_DEFAULT_M
    boundary_lat = _point_lat_offset(float(x), float(y), edge_pts)
    if not math.isfinite(boundary_lat):
        return None
    # A right boundary may be metres from the route (the route is
    # the road-centre line; real right wall measured 6.85 m).
    # A left boundary farther than a lane is another road and
    # must never pull the car toward it.
    if side < 0.0:
        if abs(boundary_lat) > LANE_EDGE_RIGHT_MAX_DEV_M:
            return None
    elif abs(boundary_lat) > LANE_BOUNDARY_MAX_M:
        return None
    # A right edge must sit to the right of the path point and a
    # left edge to the left: a "right" paint that is actually left
    # of the path (tracker locked onto the opposite line - run 53
    # t=47) would push the path *toward* the wrong-side edge and
    # drag the car off the road.  Contradictory geometry gets no
    # correction at all.
    if side < 0.0 and boundary_lat > 0.0:
        return None
    if side > 0.0 and boundary_lat < 0.0:
        return None
    # ``_point_lat_offset`` is positive to the right of the boundary.
    # A right edge has the road on its negative side, a left edge on
    # its positive side.  Only when the nav point is closer than the
    # car's clearance do we shift away from the edge; a route point
    # that already clears it stays untouched.
    clear = LANE_BOUNDARY_CLEAR_M
    # A LEFT boundary that sits more than ~1.5 m beyond the car's
    # clearance is normal road furniture (guardrail / kerb / wall
    # lining the OPPOSITE side of the road): it must never pull the
    # path toward the oncoming lane (run 33 weave).  A RIGHT
    # boundary is different: the nav route is anchored to the road
    # link centre, so on a two-way street the car's own lane's
    # right edge is 3-6 m right of the route.  Real ADAS drives the
    # lane centre = half an assumed lane width inside that edge;
    # ignoring it let the car ride the centre line / drift right
    # the whole run (1787130718: lat 0.7-3.8 m).  The right edge
    # therefore actively pulls the path back into its own lane.
    if side > 0.0 and abs(boundary_lat) > clear + 1.5:
        return 0.0
    if side < 0.0:
        # RIGHT boundary (painted line / wall / guardrail).
        if boundary_lat <= -clear:
            # Route clears the edge: pull toward the centre of the
            # lane this edge defines (half a lane width inside it).
            # boundary_lat < 0 (edge right of the route point), so
            # the centre offset is -(edge_lat + half_lane), a shift
            # to the RIGHT (positive = right of the route tangent).
            pull_max = float(LANE_EDGE_PULL_MAX_M)
            centre_off = -boundary_lat - lane_width * 0.5
            return max(-pull_max, min(pull_max, centre_off))
        # Edge intrudes into the route: push away with clearance.
        off = -boundary_lat - clear
    else:
        # LEFT boundary.  The car's legal lane lies to the RIGHT of
        # a left edge: it may only PUSH the path right (never pull
        # left toward the oncoming lane - one second of wrong-way
        # driving is not allowed).  When the route already clears
        # the left edge, it stays untouched.
        if boundary_lat >= clear:
            return 0.0
        off = clear - boundary_lat
    corr_max = max(0.0, float(corr_max))
    return max(-corr_max, min(corr_max, off))


def right_offset_path(pts, i0: int, heading: float, *,
                      right_offset: float, right_ramp_m: float,
                      offset: float | None = None):
    """Shift the planning window toward the right-hand side if asked.

    The default is no lateral offset (route centre).  When an offset is
    configured it ramps in over ``right_ramp_m`` so the car leaves the
    nav corridor smoothly instead of jumping sideways at the start.
    Each point is shifted along that point's local route right vector
    (perpendicular to the route tangent), so a bend keeps the offset
    on the same side of the road instead of pushing the path toward
    the outside of the corner.
    """
    target = right_offset if offset is None else float(offset)
    if abs(target) < 1e-9:
        return np.asarray(pts, dtype=float)
    src = np.asarray(pts, dtype=float)
    out = src.copy()
    d = np.linalg.norm(np.diff(out, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(d)])
    base = cum[i0]
    n = len(out)
    for i in range(i0, n):
        f = _smoothstep((cum[i] - base)
                        / max(1e-9, right_ramp_m))
        a = src[max(0, i - 2)]
        b = src[min(n - 1, i + 2)]
        tv = b - a
        tn = float(np.linalg.norm(tv))
        if tn < 1e-9:
            right = np.array([math.sin(heading), -math.cos(heading)])
        else:
            right = np.array([tv[1] / tn, -tv[0] / tn])
        out[i] = out[i] + right * (f * target)
    return out


def edge_clear(cand, edge_pts, edge_side: float,
               clearance: float = LANE_BOUNDARY_CLEAR_M) -> bool:
    """True when a candidate path keeps the car clear of one edge."""
    if edge_pts is None or edge_side == 0.0:
        return True
    edge = np.asarray(edge_pts[:, :2], dtype=float)
    if len(edge) < 2:
        return True
    d = edge[-1] - edge[0]
    dn = float(np.linalg.norm(d))
    if dn < 1e-9:
        return True
    d = d / dn
    lon = (edge - edge[0]) @ d
    lon_max = float(lon.max())
    for p in cand:
        p = np.asarray(p, dtype=float)[:2]
        if float((p - edge[0]) @ d) > lon_max + 2.0:
            continue
        lat = _point_lat_offset(float(p[0]), float(p[1]), edge)
        if not math.isfinite(lat):
            continue
        if edge_side < 0.0 and lat > -clearance:
            return False
        if edge_side > 0.0 and lat < clearance:
            return False
    return True


def single_edge_route_dev(edge, side: float, route, pos
                          ) -> float | None:
    """Median signed lateral offset of a single detected edge from
    the nav route near the car (positive = right of the route).

    A right edge (``side`` < 0) must sit to the right of the route
    and a left edge to the left.  An edge on the wrong side, or
    metres off the route, is a tracker lock onto the opposite line /
    another road's boundary (run 53: the "right" paint flipped to
    the left of the car and the push dragged the car off the road).
    Returns None when there is no reliable sample.
    """
    edge_xy = np.asarray(edge[:, :2], dtype=float)
    if len(edge_xy) < 2:
        return None
    route_xy = np.asarray(route[:, :2], dtype=float)
    if len(route_xy) < 2:
        return None
    pos = np.asarray(pos, dtype=float)[:2]
    d2 = np.sum((edge_xy - pos) ** 2, axis=1)
    near = edge_xy[d2 <= 30.0 ** 2]
    if len(near) < 2:
        return None
    offs = [_point_lat_offset(float(px), float(py), route_xy)
            for px, py in near]
    offs = [o for o in offs if math.isfinite(o)]
    if len(offs) < 2:
        return None
    return float(np.median(offs))


def sensor_nav_deviation(lane_center, route, pos) -> float | None:
    """Median lateral deviation of a sensor lane centre from the nav
    route in the near corridor ahead of the car.

    The paired lane is only trusted when it agrees with the route
    geometry: a wrong pairing (far lane's line, roadside paint, a
    guardrail shadow) shows up as a lane centre that sits metres off
    the route close to the car.  Returns None when there is no
    reliable sample (short lane / short route).
    """
    lane = np.asarray(lane_center[:, :2], dtype=float)
    if len(lane) < 2:
        return None
    route_xy = np.asarray(route[:, :2], dtype=float)
    if len(route_xy) < 2:
        return None
    pos = np.asarray(pos, dtype=float)[:2]
    d2 = np.sum((lane - pos) ** 2, axis=1)
    # Sample the lane where it is close to the car (0-30 m ahead /
    # behind).  A short lane (span ~4.5 m, a run 42/47/52 failure)
    # must still be checked: its centre can sit metres off the route
    # while all its points are "near", so require the whole lane here
    # instead of a 2-point near sample that returns None and skips
    # the trust guard.
    near = lane[d2 <= 30.0 ** 2]
    if len(near) < 2:
        return None
    offs = [_point_lat_offset(float(px), float(py), route_xy)
            for px, py in near]
    offs = [o for o in offs if math.isfinite(o)]
    if len(offs) < 2:
        return None
    return float(np.median(np.abs(offs)))
