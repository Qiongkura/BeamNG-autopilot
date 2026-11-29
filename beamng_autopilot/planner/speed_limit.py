"""Speed limit from path curvature and obstacles ahead.

Extracted verbatim from ``LocalPlanner.speed`` on 2026-11-11.  Two
distinct cases slow the car: a real blocker whose centre sits inside the
car's own track is approached with a kinematic braking curve, while a
tight pass-by only limits the speed to a crawl.  Roadside furniture 3 m
or more off the route triggers neither.

The function holds no planner state: the three ``last_*`` diagnostics it
computed are returned so the caller can publish them.
"""

from __future__ import annotations

import math

import numpy as np

from .constants import (
    CAR_HALF_WIDTH, DECEL_MPS2, PASS_BY_MIN_MPS, SPECK_PASS_BY_MIN_MPS,
    STOP_MARGIN_M,
)
from .geometry import (
    _point_route_pos_np, corner_angle_deg, corner_speed,
)
from .obstacles import (
    _obstacle_aabb, _obstacle_footprint_area, _obstacle_seg_dist,
    _vehicle_speed_along, is_sparse_raycast_speck,
)


def plan_speed(route: np.ndarray, obstacles, nearest: int, cruise: float,
               ahead_idx: int | None = None, *, corridor_half_w: float,
               sharp_angle_deg: float, sharp_corner_kph: float,
               is_roadside_wall, obstacle_route_profile):
    """Return (target_speed, nearest_obstacle_distance).

    The speed is the cruise speed limited by path curvature and by
    obstacles ahead.  Two distinct cases slow the car:

    * a real blocker - an obstacle whose centre sits inside the car's
      own track on the drive path (a parked car in the lane, a wall) -
      is approached with a kinematic braking curve, so the car eases
      off smoothly instead of charging at it and stops in front of it;
    * a tight pass-by - the (already deformed) path runs within
      ``corridor_half_w`` of the obstacle's own footprint (not inflated
      by the car width) - limits the speed so the car does not zip past
      something nearly scraping its mirrors.  A pass-by never pins the
      speed below ``PASS_BY_MIN_MPS`` (sparse raycast specks use the
      higher ``SPECK_PASS_BY_MIN_MPS``): the box is beside the path,
      not blocking it, so stopping every frame (stop-creep twitch) is
      wrong even when the box projects onto the route start.

    Roadside furniture 3 m or more off the route triggers neither, which
    keeps open roads fast.
    """
    last_corner = float(max(cruise, 0.0))
    last_obs_lim = None
    last_sharp = False
    pts = np.asarray(route[:, :2], dtype=float)
    n = len(pts)
    if n < 2:
        return (max(cruise, 0.0), 999.0,
            last_corner, last_obs_lim, last_sharp)
    if ahead_idx is not None:
        last_sharp = corner_angle_deg(
            pts, nearest, ahead_idx=ahead_idx) \
            >= sharp_angle_deg
    else:
        last_sharp = corner_angle_deg(
            pts, nearest) >= sharp_angle_deg
    v = corner_speed(
        pts, nearest, cruise,
        ahead_idx=(ahead_idx if ahead_idx is not None else 24),
        sharp_angle_deg=sharp_angle_deg,
        sharp_speed_mps=sharp_corner_kph / 3.6)
    last_corner = float(v)
    nearest_obs = 999.0

    # Only inspect obstacles up to ~40 m along the path.
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(d)])
    i_end = n - 1
    base = cum[min(nearest, n - 1)]
    for i in range(nearest + 1, len(cum)):
        if cum[i] - base > 40.0:
            i_end = i
            break
    window = slice(min(nearest, n - 1), i_end + 1)
    seg_pts = pts[window]
    if len(seg_pts) < 2:
        return (max(v, 0.0), nearest_obs,
            last_corner, last_obs_lim, last_sharp)
    win_x0 = float(seg_pts[:, 0].min()) - corridor_half_w
    win_x1 = float(seg_pts[:, 0].max()) + corridor_half_w
    win_y0 = float(seg_pts[:, 1].min()) - corridor_half_w
    win_y1 = float(seg_pts[:, 1].max()) + corridor_half_w

    for ob in obstacles:
        # Roadside walls are boundaries, not speed obstacles: a wall
        # lining the road 1-2 m off the route would otherwise pin the
        # speed to a crawl on every frame in town streets (the pass-by
        # corridor test), which is the "random braking" symptom.  A
        # wall that genuinely spans the corridor fails the one-side
        # test and keeps limiting the speed.  All obstacle geometry is
        # judged on the ~40 m window (seg_pts): projecting onto the
        # full nav route (950+ pts) for every obstacle took 400+ ms
        # per frame on long routes (run 49/50 plan=422ms).
        if is_roadside_wall(
                ob, obstacle_route_profile(
                    ob, seg_pts, 0, len(seg_pts) - 1), pts=seg_pts):
            continue
        bx0, by0, bx1, by1 = _obstacle_aabb(
            ob, corridor_half_w)
        if (bx1 < win_x0 or bx0 > win_x1
                or by1 < win_y0 or by0 > win_y1):
            continue            # Signed along-route position of the box centre relative to
        # the car.  The polyline projection clamps to the route start
        # (arc_c can never go negative), so also measure along the
        # first segment direction: an obstacle whose centre sits
        # clearly behind the car (roadside furniture we have already
        # passed) must not drag the speed to zero.
        arc_c, lat_c = _point_route_pos_np(ob.x, ob.y, seg_pts)
        u0x = seg_pts[1, 0] - seg_pts[0, 0]
        u0y = seg_pts[1, 1] - seg_pts[0, 1]
        n0 = math.hypot(u0x, u0y)
        rel0 = 0.0 if n0 < 1e-9 else (
            (ob.x - seg_pts[0, 0]) * u0x + (ob.y - seg_pts[0, 1]) * u0y) / n0
        if rel0 < -2.0 and arc_c <= 0.0:
            continue
        if arc_c >= 40.0:
            continue
        # A small roadside object whose centre sits clearly outside the
        # car's track cannot block the lane, no matter how its inflated
        # AABB pokes into the corridor window.  A pole / fence post
        # 3-5 m off the route would otherwise pin the speed to a crawl
        # on every frame (the pass-by corridor test uses the inflated
        # AABB), which is the "random braking on an empty road"
        # symptom.  Large obstacles still get the full treatment below.
        # Objects 2 m off the path still count as a tight pass-by and
        # keep the crawl limit; only clear roadside furniture (>= 3 m)
        # is ignored.
        if (abs(lat_c) >= CAR_HALF_WIDTH + 2.0
                and _obstacle_footprint_area(ob) <= 8.0):
            continue
        closest = 999.0
        lon = 0.0
        seg_k = 0
        for k in range(len(seg_pts) - 1):
            dd = _obstacle_seg_dist(
                ob, seg_pts[k, 0], seg_pts[k, 1],
                seg_pts[k + 1, 0], seg_pts[k + 1, 1])
            if dd < closest:
                closest = dd
                lon = cum[min(nearest, n - 1) + k] - base
                seg_k = k
            if dd < 1e-6:
                break
        if closest >= 999.0:
            continue
        nearest_obs = min(nearest_obs, closest)
        # The closest point can sit exactly on the window start (the
        # car) even when the box is really a few metres ahead (its
        # footprint reaches back to the car) or off to the side; a
        # bare "0 m" would slam the speed to zero for a box that is
        # still metres away.  Fall back to the box-centre projection
        # in that case.
        if lon <= 0.0:
            lon = max(0.0, arc_c - base)
        if lon >= 40.0:
            continue
        # A box whose centre sits inside the car's own track on the
        # drive path is a real lane blocker: it cannot be driven past,
        # so the kinematic braking curve (possibly down to a stop)
        # applies.  Anything further off the path is a pass-by: only
        # the tight-corridor limit applies and it never pins the speed
        # below a crawl - the car is beside (or will pass beside) the
        # box, so a zero-speed demand every frame is what caused the
        # stop/creep twitch when a roadside grove projected onto the
        # trimmed route start (lon = 0) while the detour ran around it.
        in_lane = abs(lat_c) < CAR_HALF_WIDTH + 0.3
        # A sparse raycast cluster's half-extents are a noise floor
        # (single/few hit points become a fixed 0.9 m box), not a real
        # footprint.  When its centre sits beyond the car half-width
        # (the detour has already routed around it), treating it as an
        # in-lane blocker pins the speed to zero on every frame, which
        # is the twitch/park regression on a roadside grove.  Only a
        # sparse cluster whose centre is truly inside the car's track
        # stays an in-lane blocker, so the car never charges a real
        # obstacle.
        if (in_lane and is_sparse_raycast_speck(ob)
                and abs(lat_c) >= CAR_HALF_WIDTH):
            in_lane = False
        if in_lane or closest < corridor_half_w:
            v_max = math.sqrt(
                _vehicle_speed_along(ob, seg_pts, seg_k) ** 2
                + 2.0 * DECEL_MPS2 * max(0.0, lon - STOP_MARGIN_M))
            if not in_lane:
                floor = (SPECK_PASS_BY_MIN_MPS
                         if is_sparse_raycast_speck(ob)
                         else PASS_BY_MIN_MPS)
                v_max = max(v_max, floor)
            # Only the obstacle that actually pins the speed may set
            # last_obs_lim; a far-away, higher limit must not mask the
            # creep trigger after a close obstacle already stopped us.
            if v_max < v:
                v = v_max
                last_obs_lim = float(v_max)
    return (max(v, 0.0), nearest_obs,
            last_corner, last_obs_lim, last_sharp)
