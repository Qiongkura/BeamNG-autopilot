"""Obstacle risk model: from "an obstacle exists" to "how urgent is it".

The occupancy grid answers WHERE obstacles are; it cannot say how urgent
one is.  A parked car beside the lane, a roadside tree and a vehicle
closing head-on at 12 m/s are three different situations, and the
improvement plan (phase C3) asks for them to be classified and graded
rather than treated as one "obstacle" flag:

* ``hard_collision``    - inside the contact band: act now, no waiting
  for confirmation (the plan's explicit no-wait case).
* ``braking_obstacle``  - in the corridor and either closing (TTC) or
  confirmed and inside the distance the car still needs to stop.
* ``roadside_clutter``  - outside the driven corridor: a lane bound, not
  a brake demand.
* ``unknown``           - inside the corridor but not yet confirmed
  (scattered LiDAR returns): no speed cap may be derived from it, which
  is the plan's C4 "do not brake on a single-frame speck" rule.

Deliberately conservative, like ``prediction.py``:

* the speed cap is the honest stopping-distance bound
  ``v <= sqrt(2*a*(gap - margin - closing*reaction))`` - never a TTC-only
  rule, because a STATIC obstacle has no TTC at all and must be graded by
  the distance the car still needs (the swept-envelope/occupancy gates
  stay the authority for the static case);
* a static obstacle never yields a cap below its gap allows, so a distant
  roadside-to-lane object cannot creep the car;
* ego velocity is taken as ``speed * heading`` - the monitor has no
  lateral velocity estimate, and assuming one would be invention.

Nothing here steers: it returns a verdict the safety monitor folds into
its target speed, exactly like the existing corridor ease band.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from beamng_autopilot.vehicle_body import (
    CORRIDOR_HALF_WIDTH_M,
    HALF_LENGTH_M,
    HALF_WIDTH_M,
)

# Margin around the ego rectangle for the "this is me" rejection, and the
# longitudinal half-window around the ego centre that counts as "under the
# car" (the path is anchored at the centre, so the bumper is
# HALF_LENGTH_M further on - see _inside_ego).
EGO_SELF_MARGIN_M = 0.3
EGO_SELF_ALONG_M = 1.0

RISK_HARD_COLLISION = "hard_collision"
RISK_BRAKING = "braking_obstacle"
RISK_ROADSIDE = "roadside_clutter"
RISK_UNKNOWN = "unknown"

# Inside this distance even an UNCONFIRMED return stops the car: "已经进入
# 近场车身包络" is one of the plan's explicit no-wait cases.
RISK_CONTACT_BAND_M = 3.0
# Time-to-collision below which a closing object demands a braking cap.
RISK_TTC_BRAKE_S = 3.0
# A scattered return needs this many consecutive observations before any
# speed cap may be derived from it (plan C4).
RISK_MIN_CONFIRM_FRAMES = 2
# Comfortable braking used to turn a gap into a speed cap.
RISK_BRAKE_DECEL_MPS2 = 2.5
# Reserve kept between the stop point and the obstacle.
RISK_STOP_MARGIN_M = 2.0
# Reaction time charged to the closing motion before the gap is used.
RISK_REACTION_S = 0.5
# Relative speed below this counts as "not closing".
RISK_MIN_CLOSING_MPS = 0.5
# Prediction horizon for "will it intrude into my corridor", and the step
# used to sample it (a crossing vehicle must be caught when it crosses,
# not only if the crossing lands exactly on the TTC instant).
RISK_PREDICT_HORIZON_S = 3.0
RISK_PREDICT_STEP_S = 0.5
# Speed ceiling applied to a contact-band return the fused occupancy
# contradicts: it may not stop the car, but it must not be ignored either.
CREEP_SPEED_CAP_MPS = 2.0
# An object moving faster than this is a real moving threat; the fused
# raster lags a vehicle, so such a track is never excused by "the grid
# says free".  Static terrain/vegetation returns carry tracker-noise
# velocities of a few tenths of a m/s.
RISK_STATIC_OBJ_MAX_MPS = 1.5


@dataclass
class ObstacleRisk:
    """One obstacle's graded risk against the ego's corridor."""

    track_id: int
    category: str
    kind: str
    distance_m: float            # along-path (or along-heading) distance
    lateral_m: float             # signed (+ left of travel)
    closing_speed_mps: float     # > 0 = the gap is shrinking
    ttc_s: float | None          # None when not closing
    in_corridor: bool
    predicted_intrusion: bool    # will enter the corridor within horizon
    frames_seen: int             # consecutive observations (tracker)
    confirmed: bool
    target_speed_cap: float      # inf when this obstacle caps nothing
    why: str = ""


@dataclass
class RiskVerdict:
    """Aggregate of every obstacle risk for one tick."""

    kind: str = RISK_UNKNOWN
    stop: bool = False
    target_speed_cap: float = float("inf")
    closest_m: float = float("inf")
    min_ttc_s: float | None = None
    n_braking: int = 0
    n_roadside: int = 0
    n_unknown: int = 0
    items: list[ObstacleRisk] = field(default_factory=list)

    def digest(self) -> dict:
        """JSON-safe summary for telemetry (no arrays, no objects)."""
        return {
            "kind": self.kind,
            "stop": int(bool(self.stop)),
            "cap_mps": (None if not math.isfinite(self.target_speed_cap)
                        else round(float(self.target_speed_cap), 2)),
            "closest_m": (None if not math.isfinite(self.closest_m)
                          else round(float(self.closest_m), 2)),
            "min_ttc_s": (None if self.min_ttc_s is None
                          else round(float(self.min_ttc_s), 2)),
            "n_braking": int(self.n_braking),
            "n_roadside": int(self.n_roadside),
            "n_unknown": int(self.n_unknown),
        }


def _project_to_path(points: np.ndarray, path: np.ndarray):
    """``(along, lateral, tangent)`` of each point against a polyline.

    ``along`` is arc length from the path start, ``lateral`` is signed
    (+ left of the local tangent) and ``tangent`` is the unit direction
    of the nearest segment.
    """
    a = path[:-1]
    b = path[1:]
    ab = b - a
    l2 = np.einsum("ij,ij->i", ab, ab)
    seg_len = np.sqrt(np.maximum(l2, 1e-12))
    arc0 = np.concatenate([[0.0], np.cumsum(seg_len)])[:-1]
    rel = points[:, None, :] - a[None, :, :]
    t = np.clip(np.einsum("ijk,jk->ij", rel, ab)
                / np.maximum(l2[None, :], 1e-12), 0.0, 1.0)
    proj = a[None, :, :] + t[..., None] * ab[None, :, :]
    d = np.linalg.norm(points[:, None, :] - proj, axis=2)
    j = np.argmin(d, axis=1)
    rows = np.arange(len(points))
    along = arc0[j] + t[rows, j] * seg_len[j]
    # signed lateral: cross product of segment direction and the offset
    seg = ab[j]
    off = points - proj[rows, j]
    cross = seg[:, 0] * off[:, 1] - seg[:, 1] * off[:, 0]
    lat = np.where(cross >= 0.0, 1.0, -1.0) * d[rows, j]
    tan = seg / np.maximum(seg_len[j], 1e-12)[:, None]
    return along, lat, tan


def stop_distance_m(speed_mps: float,
                    decel_mps2: float = RISK_BRAKE_DECEL_MPS2) -> float:
    """Distance needed to stop from ``speed_mps`` at ``decel_mps2``."""
    v = max(0.0, float(speed_mps))
    a = max(1e-3, float(decel_mps2))
    return v * v / (2.0 * a)


def stopping_margin_m(speed_mps: float, *, latency_s: float,
                      a_min_mps2: float | None,
                      extra_m: float = 0.5) -> tuple[float | None, str]:
    """Conservative distance to stop, or UNKNOWN.

    ``v*latency + v^2/(2*a_min) + extra`` - the plan's starting point.
    ``a_min_mps2`` must come from a measured/declared deceleration; when it
    is missing (or non-positive) the answer is UNKNOWN, because the formula
    without it is an assumption about the road and the brakes, not a
    measurement.  Slope, tyre grip, brake build-up and the swept curve are
    all outside this model and are named in the returned reason.

    This lives here (with ``stop_distance_m``), not in ``lane``: T09's hold
    audit needs it, and a planner module importing the lane package was a
    layering inversion - measured as a real ImportError while checking the
    round-7 commits one by one.
    """
    import math

    try:
        v = float(speed_mps)
        lat = float(latency_s)
    except (TypeError, ValueError):
        return None, "speed/latency unreadable"
    if not (math.isfinite(v) and math.isfinite(lat)) or v < 0.0 or lat < 0.0:
        return None, "speed/latency invalid"
    if a_min_mps2 is None:
        return None, "no declared minimum deceleration"
    try:
        a = float(a_min_mps2)
    except (TypeError, ValueError):
        return None, "deceleration unreadable"
    if not math.isfinite(a) or a <= 0.0:
        return None, "deceleration must be positive"
    declared = abs(a - RISK_BRAKE_DECEL_MPS2) < 1e-9
    dist = v * lat + stop_distance_m(v, a) + max(0.0, float(extra_m))
    return float(dist), (
        "flat ground, dry asphalt, no brake build-up; deceleration is a "
        "declared constant" if declared else
        "flat ground, dry asphalt, no brake build-up")


def ttc_speed_cap(gap_m: float, closing_mps: float = 0.0,
                  decel_mps2: float = RISK_BRAKE_DECEL_MPS2,
                  margin_m: float = RISK_STOP_MARGIN_M,
                  reaction_s: float = RISK_REACTION_S) -> float:
    """Highest ego speed that still stops before ``gap_m``.

    ``gap_m`` is the distance to the obstacle along the driven path,
    ``closing_mps`` the rate at which it is shrinking (obstacle closing
    on the ego).  The reaction term charges the closing motion before the
    usable gap is computed; a gap already inside the margin yields 0.0,
    which the caller reads as "stop".
    """
    usable = (float(gap_m) - max(0.0, float(margin_m))
              - max(0.0, float(closing_mps)) * max(0.0, float(reaction_s)))
    if not math.isfinite(usable) or usable <= 0.0:
        return 0.0
    return math.sqrt(2.0 * max(1e-3, float(decel_mps2)) * usable)


def _contact_distance_m(gap_m: float, lateral_m: float,
                        corridor_half_m: float) -> float:
    """Distance from an obstacle to the swept corridor, not along the path.

    ``gap_m`` is the ALONG-PATH projection and ``contact_band_m`` is a
    distance from the car: they are only the same number when the obstacle
    sits on the centreline.  Measured 2026-11-26 on xy6: every one of 12
    ``hard_collision`` gradings was 4.05-6.54 m off to the side while its
    along-projection was 0.29-2.84 m, so a tree 4.9 m outside a 1.6 m
    half-width corridor was graded "inside contact band" with ``cap=0.0``
    and the car was parked.  Comparing an along-path number against a
    distance threshold is a unit error, and it cannot be fixed by moving
    the threshold: enlarging the band would also let a real obstacle in
    front of the car through.

    Inside the corridor ``max(0, |lat| - half)`` is 0 and ``hypot(gap, 0)``
    returns ``|gap|`` unchanged, so in-corridor gradings are bit-for-bit
    what they were.  Outside it the result is strictly larger than ``gap``,
    so an obstacle can only become LESS urgent, never more.
    """
    beyond = max(0.0, abs(float(lateral_m)) - float(corridor_half_m))
    return math.hypot(float(gap_m), beyond)


def _predicts_intrusion(point, obs_vel, gap: float, ego_v: float,
                        horizon_s: float, *, pth, pos, fwd, left,
                        corridor_half_m: float) -> bool:
    """Will the obstacle reach the corridor while the ego is still there?

    Sampling only the TTC instant (the first version) missed a crossing
    vehicle that reaches the corridor slightly later: it stayed "roadside
    clutter" until it was already in the way.  The horizon is sampled in
    steps so the crossing is caught when it happens, not only if it
    happens to land on the TTC.

    The obstacle is extrapolated but the EGO IS NOT: sampling the full
    horizon in the ego's frame as if the car stood still asks "will it
    eventually cross my lane", not "will it cross while I am still here".
    Measured 2026-11-26 on xy6: self travelled 46.6 m in 30 s, an object
    0.93 m ahead at 3.2 m/s was passed 0.98 s later, yet a 3 s
    extrapolation still declared intrusion and the car stopped.  Samples
    where the ego's TAIL is already past the obstacle cannot collide.

    ``max(p_along, gap)`` keeps the obstacle's own forward progress (a
    vehicle pacing us is never passed) while stopping tracker noise that
    jumps backwards from satisfying the passed test early.
    """
    horizon = max(0.0, float(horizon_s))
    steps = np.arange(RISK_PREDICT_STEP_S, horizon + 1e-9,
                      RISK_PREDICT_STEP_S)
    if len(steps) == 0:
        steps = np.asarray([horizon])
    return bool(_predicts_intrusion_steps(
        np.asarray([point], dtype=float),
        np.asarray([obs_vel], dtype=float),
        np.asarray([gap], dtype=float), ego_v, steps,
        pth=pth, pos=pos, fwd=fwd, left=left,
        corridor_half_m=corridor_half_m)[0])


def _predicts_intrusion_steps(points: np.ndarray, obs_vels: np.ndarray,
                              gaps: np.ndarray, ego_v: float,
                              steps: np.ndarray, *, pth, pos, fwd, left,
                              corridor_half_m: float) -> np.ndarray:
    """Batched ``_predicts_intrusion`` over MANY points at once.

    ``points``/``obs_vels``/``gaps`` are ``(M, 2)`` / ``(M, 2)`` / ``(M,)``;
    the return is a boolean ``(M,)``.  Same predicate as the scalar version,
    evaluated for every (point, step) pair in one ``_project_to_path`` call
    instead of ``M * len(steps)`` calls.

    Equivalence argument: the scalar version answers "does ANY sampled step
    land inside the corridor while the ego's tail has not passed it", and
    every per-step quantity (``p_gap``, ``inside``) depends only on that
    point and that step - the ``continue`` only skips steps that cannot
    count, so testing the surviving steps in any order gives the same
    answer.  ``_project_to_path`` projects each ROW independently (its
    nearest-segment ``argmin`` is per row), so stacking rows changes nothing
    but the batch size.
    """
    m = len(points)
    if m == 0:
        return np.zeros(0, dtype=bool)
    k = len(steps)
    # (M, K, 2): every point extrapolated to every sampled instant.
    pred = points[:, None, :] + obs_vels[:, None, :] * steps[None, :, None]
    flat = pred.reshape(-1, 2)
    if pth is not None:
        p_along, p_lat, _ = _project_to_path(flat, pth)
        p_gap = p_along
        inside = np.abs(p_lat) <= float(corridor_half_m)
    else:
        rel = flat - np.asarray(pos, dtype=float).ravel()[:2][None, :]
        p_gap = rel @ np.asarray(fwd, dtype=float)
        inside = np.abs(rel @ np.asarray(left, dtype=float)) \
            <= float(corridor_half_m)
    p_gap = p_gap.reshape(m, k)
    inside = inside.reshape(m, k)
    # ``max(p_gap, gap) < ego_v*t - HALF_LENGTH`` marks a step the ego's
    # tail has already passed - it cannot collide there and is skipped.
    passed = np.maximum(p_gap, np.asarray(gaps, dtype=float)[:, None]) \
        < (float(ego_v) * steps[None, :] - HALF_LENGTH_M)
    return np.any(inside & ~passed, axis=1)


def _grade_intrusions(trs, xy, along, ego_speed_mps, horizon_s, *,
                      pth, pos, fwd, left, corridor_half_m) -> np.ndarray:
    """``predicted_intrusion`` for EVERY track, in one batched pass.

    The scalar alternative called ``_project_to_path`` ``len(steps)`` times
    per object: 150 tracks x 6 steps = 900 Python projections per grade,
    measured 35 ms per call with a 30-point path - which then repeated in
    ``rest`` (2-3 ``monitor.evaluate`` calls) and in every control
    sub-step.  Batching the independent (point, step) pairs takes it to
    4.2 ms, with the same predicate (``_predicts_intrusion_steps``).

    ``lost > 0`` tracks are NOT extrapolated (stage 15): their velocity is
    whatever the last observation implied, and predicting from a stale
    velocity invents geometry.
    """
    ok = np.array([int(getattr(t, "lost", 0) or 0) == 0 for t in trs],
                  dtype=bool)
    out = np.zeros(len(trs), dtype=bool)
    if not ok.any():
        return out
    horizon = max(0.0, float(horizon_s))
    steps = np.arange(RISK_PREDICT_STEP_S, horizon + 1e-9,
                      RISK_PREDICT_STEP_S)
    if len(steps) == 0:
        steps = np.asarray([horizon])
    vels = np.array([[float(getattr(t, "vx", 0.0) or 0.0),
                      float(getattr(t, "vy", 0.0) or 0.0)] for t in trs],
                    dtype=float)
    out[ok] = _predicts_intrusion_steps(
        xy[ok], vels[ok], np.asarray(along, dtype=float)[ok],
        max(0.0, float(ego_speed_mps)), steps,
        pth=pth, pos=pos, fwd=fwd, left=left,
        corridor_half_m=float(corridor_half_m))
    return out


def _inside_ego(track, pos, heading: float,
                along_m: float = EGO_SELF_ALONG_M,
                half_width: float = HALF_WIDTH_M,
                margin_m: float = EGO_SELF_MARGIN_M) -> bool:
    """True when a detection centre sits under the ego's own body.

    A LiDAR cluster or raycast return whose centre is essentially AT the
    car - inside its width, within ``EGO_SELF_ALONG_M`` of the ego centre
    along the heading - is not an object in front of it; it is the car's
    own body or the ground it stands on.  Grading it is how a car standing
    on an open road got a "hard collision at 0.02 m" verdict: measured
    2026-09-21 on the town route, 72-82 LiDAR + 17-20 raycast terrain
    returns per tick with the fused occupancy showing 13.5 m of clear path
    ahead - 37 of 55 frames stopped and the car could never move, so the
    speck never left the contact band.

    The window is deliberately much shorter than the car's own length: the
    path is anchored at the ego CENTRE, so the front bumper sits
    ``HALF_LENGTH_M`` ahead and anything beyond this window may be a real
    object just in front of the nose, which the contact band must still
    grade.  Objects from ``EGO_SELF_ALONG_M`` out are untouched.
    """
    x = float(getattr(track, "x", 0.0) or 0.0)
    y = float(getattr(track, "y", 0.0) or 0.0)
    if not (math.isfinite(x) and math.isfinite(y)):
        return False
    p = np.asarray(pos, dtype=float).ravel()[:2]
    fwd = np.array([math.cos(float(heading)), math.sin(float(heading))])
    left = np.array([-fwd[1], fwd[0]])
    rel = np.array([x, y]) - p
    return (abs(float(rel @ fwd)) <= float(along_m)
            and abs(float(rel @ left)) <= float(half_width) + float(margin_m))


def grid_has_evidence(grid) -> bool:
    """True when the fused occupancy actually detected SOMETHING.

    An all-zero grid is not evidence of free space: it is a grid that
    detected nothing (or a stub with no perception at all).  Only a grid
    that carries occupancy may contradict another sensor's contact return.
    """
    if grid is None:
        return False
    occ = getattr(grid, "obstacle", None)
    if occ is None or not getattr(occ, "size", 0):
        return False
    try:
        return bool((np.asarray(occ) > 0).any())
    except Exception:
        return False


def grid_occupied_at(grid, x: float, y: float) -> bool | None:
    """Is the fused occupancy occupied at (x, y)?  ``None`` = no evidence."""
    if grid is None:
        return None
    occ = getattr(grid, "obstacle", None)
    if occ is None or not getattr(occ, "size", 0):
        return None
    try:
        cell = grid.world_to_cell(float(x), float(y))
    except Exception:
        return None
    if cell is None:
        return None
    r, c = int(cell[0]), int(cell[1])
    if not (0 <= r < occ.shape[0] and 0 <= c < occ.shape[1]):
        return None
    return bool(occ[r, c] > 0)


def _finite_track_rows(tracks):
    """Return the tracks whose x/y can be projected, plus their coordinates.

    One non-finite coordinate must not blind the whole scan (2026-12-10):
    the caller grades the surviving rows instead of returning an empty
    verdict.  The row order is preserved.
    """
    trs = list(tracks or ())
    xy = np.array([[float(getattr(t, "x", 0.0) or 0.0),
                    float(getattr(t, "y", 0.0) or 0.0)] for t in trs],
                  dtype=float)
    keep = np.isfinite(xy).all(axis=1)
    if not keep.all():
        trs = [t for t, ok in zip(trs, keep) if ok]
        xy = xy[keep]
    return trs, xy


def assess_obstacles(tracks, pos, heading: float,
                     ego_speed_mps: float = 0.0, *,
                     corridor_half_m: float = CORRIDOR_HALF_WIDTH_M,
                     path=None,
                     grid=None,
                     contact_band_m: float = RISK_CONTACT_BAND_M,
                     ttc_brake_s: float = RISK_TTC_BRAKE_S,
                     min_confirm_frames: int = RISK_MIN_CONFIRM_FRAMES,
                     decel_mps2: float = RISK_BRAKE_DECEL_MPS2,
                     margin_m: float = RISK_STOP_MARGIN_M,
                     reaction_s: float = RISK_REACTION_S,
                     horizon_s: float = RISK_PREDICT_HORIZON_S,
                     ) -> RiskVerdict:
    """Grade every tracked obstacle against the ego's forward corridor.

    ``tracks`` are ``temporal.TrackedObject``-shaped (``x``/``y``/``vx``/
    ``vy``/``matches``/``lost``/``category``); ``path`` is the driven
    trajectory (the corridor follows it) and defaults to the straight
    heading axis when absent.  Tracks behind the ego contribute nothing.
    """
    out = RiskVerdict()
    trs = list(tracks or ())
    if not trs:
        return out
    p = np.asarray(pos, dtype=float).ravel()[:2]
    h = float(heading)
    fwd = np.array([math.cos(h), math.sin(h)])
    left = np.array([-fwd[1], fwd[0]])
    ego_vel = fwd * max(0.0, float(ego_speed_mps))

    trs, xy = _finite_track_rows(trs)
    if not trs:
        return out
    if path is not None:
        pth = np.asarray(path, dtype=float)[:, :2]
        valid = np.isfinite(pth).all(axis=1)
        pth = pth[valid]
        if len(pth) < 2:
            pth = None
    else:
        pth = None
    if pth is not None:
        along, lat, tan = _project_to_path(xy, pth)
    else:
        rel = xy - p[None, :]
        along = rel @ fwd
        lat = rel @ left
        tan = np.tile(fwd, (len(xy), 1))

    def _contradicted(track, idx: int) -> bool:
        """Contact-band return the fused occupancy calls free.

        The fused occupancy is the authority the PLANNER scored the path
        against and it is temporally filtered; a terrain/vegetation return
        standing inside the band while that raster shows the cell free is
        the failure this excludes (measured 2026-09-21: 72-82 LiDAR + 17-20
        raycast terrain returns per tick, 13.5 m of clear grid path, and 37
        of 55 frames stopped on one speck - the car could not move, so the
        speck never left the band).

        A FAST object is never contradicted: the raster lags a vehicle,
        and that is exactly what the track layer adds over it.  "Fast" is
        the object's OWN speed, not the approach rate - a static wall the
        car is driving at still closes at the ego speed and must not be
        excused by that.  A grid with no occupancy evidence at all cannot
        contradict anything.
        """
        if not grid_has_evidence(grid):
            return False
        obs_speed = float(math.hypot(
            float(getattr(track, "vx", 0.0) or 0.0),
            float(getattr(track, "vy", 0.0) or 0.0)))
        if obs_speed > RISK_STATIC_OBJ_MAX_MPS:
            return False           # moving threat: never contradicted
        return grid_occupied_at(grid, xy[idx, 0], xy[idx, 1]) is False

    worst_rank = -1
    ranks = {RISK_UNKNOWN: 0, RISK_ROADSIDE: 1,
             RISK_BRAKING: 2, RISK_HARD_COLLISION: 3}
    pred = _grade_intrusions(trs, xy, along, ego_speed_mps, horizon_s,
                             pth=pth, pos=p, fwd=fwd, left=left,
                             corridor_half_m=float(corridor_half_m))
    for i, tr in enumerate(trs):
        if _inside_ego(tr, p, h):
            # A detection centred inside the car's own rectangle is not an
            # object in front of it (own body / the ground under it).
            continue
        gap = float(along[i])
        if not math.isfinite(gap) or gap <= 0.0:
            continue          # behind the ego (or unusable projection)
        lateral = float(lat[i])
        in_corridor = abs(lateral) <= float(corridor_half_m)
        obs_vel = np.array([float(getattr(tr, "vx", 0.0) or 0.0),
                            float(getattr(tr, "vy", 0.0) or 0.0)])
        rel_vel = obs_vel - ego_vel
        closing = float(-(rel_vel @ tan[i]))
        # Corridor distance, not the along-path projection (see the band
        # below); the TTC branch uses the SAME unit, and in-corridor it is
        # |gap| bit-for-bit, so only tracks outside can read differently.
        contact_m = _contact_distance_m(gap, lateral, corridor_half_m)
        ttc = (contact_m / closing) if closing > RISK_MIN_CLOSING_MPS else None
        frames_seen = int(getattr(tr, "matches", 1) or 1)
        lost = int(getattr(tr, "lost", 0) or 0)
        confirmed = frames_seen >= int(min_confirm_frames) and lost == 0
        # See _predicts_intrusion: the ego's own motion decides whether a
        # crossing object can still matter (stage 14).
        #
        # A LOST track is not extrapolated (stage 15): ``vx``/``vy`` are
        # whatever the last observation implied, and predicting a future
        # from a stale velocity invents geometry.  Measured 2026-11-27 on
        # xy6: 7 of 8 hard_collision gradings used a track that had not
        # been re-observed for 1-4 frames; id=314 sat motionless (0.01 m
        # of world displacement over 13 calls) while its frozen 1.92 m/s
        # kept "crossing into the corridor" for 6 consecutive calls and
        # parked the car.  Everything else still grades a lost track -
        # in_corridor, the contact distance, hard_collision and braking
        # are unchanged; only the extrapolation is withheld.
        predicted_intrusion = bool(pred[i])

        cap = float("inf")
        why = ""
        # "Can the car still stop before it?" - the unconfirmed-return
        # gate (plan C4) only defers objects the car can still stop for;
        # "已经无法在剩余距离内刹停" is an explicit no-wait case.
        stop_gap_m = stop_distance_m(ego_speed_mps, decel_mps2) + margin_m
        treat_in_corridor = bool(in_corridor or predicted_intrusion)
        if not in_corridor and not predicted_intrusion:
            # Corridor gate FIRST, before even the contact band: a tree,
            # kerb or parked car BESIDE the lane is a lane bound, and a
            # town street has them within a couple of metres constantly.
            # Ordering the contact band ahead of this gate turned every
            # such object into an immediate collision: the 2026-09-20 town
            # baseline stopped on 144/144 frames ("obstacle contact risk",
            # hard_collision) with fwd_clear 16 m and the lane paired 136
            # frames - the car never moved.  Distance alone is not danger;
            # it is distance WITHIN the driven corridor that is.
            kind = RISK_ROADSIDE
            why = "outside the driven corridor"
        elif contact_m <= float(contact_band_m) and not _contradicted(tr, i):
            # Inside the corridor and this close: no confirmation wait and
            # no TTC needed.
            kind = RISK_HARD_COLLISION
            cap = 0.0
            why = "inside contact band"
        elif contact_m <= float(contact_band_m):
            # In the contact band, but a SINGLE-FRAME return the fused
            # occupancy shows as free.  Two evidence sources disagree at
            # contact distance - the grid path is clear while a speck
            # claims a collision - and the grid is the corroborated one
            # (its own clearance over this path reads tens of metres).
            # Stopping on the speck alone parks the car permanently: it
            # never moves, so the speck never leaves the band (measured
            # 2026-09-21: 37 of 55 frames stopped with path_occ_frac 0.0
            # and fwd_clear 13.5 m).  The speck still caps the speed to
            # the creep band, so an approach that becomes real on the
            # next frame is re-graded with confirmation.
            kind = RISK_UNKNOWN
            # Creep toward it, but never closer than the stop margin: the
            # same stopping-distance bound used everywhere else.  If the
            # object IS real and the raster simply has not fused it, the
            # car halts ~``margin_m`` short of it instead of hitting it;
            # if it is a terrain/vegetation return, the car keeps moving
            # instead of parking on a phantom.
            cap = min(float(cap), ttc_speed_cap(gap, 0.0, decel_mps2,
                                                margin_m, reaction_s))
            why = "contact-band return the fused occupancy calls free"
        elif not confirmed and gap > stop_gap_m:
            # Scattered / single-frame return that the car can still stop
            # for: no speed cap may be derived from it (plan C4).
            kind = RISK_UNKNOWN
            why = f"unconfirmed ({frames_seen} frame(s))"
        elif closing > RISK_MIN_CLOSING_MPS and ttc is not None \
                and ttc <= float(ttc_brake_s):
            kind = RISK_BRAKING
            cap = ttc_speed_cap(contact_m, closing, decel_mps2, margin_m,
                                reaction_s)
            why = f"closing, ttc {ttc:.2f}s"
        elif treat_in_corridor:
            # Corridor distance, same unit as the band above: this branch is
            # also reached by a track merely PREDICTED to intrude, which can
            # still sit far outside.  In-corridor keeps contact_m == gap.
            kind = RISK_BRAKING
            cap = ttc_speed_cap(contact_m, max(0.0, closing), decel_mps2,
                                margin_m, reaction_s)
            why = "stopping-distance bound"
        else:
            kind = RISK_ROADSIDE
            why = "outside the driven corridor"
        item = ObstacleRisk(
            track_id=int(getattr(tr, "track_id", -1) or -1),
            category=str(getattr(tr, "category", "object") or "object"),
            kind=kind, distance_m=gap, lateral_m=lateral,
            closing_speed_mps=closing, ttc_s=ttc,
            in_corridor=bool(in_corridor),
            predicted_intrusion=predicted_intrusion,
            frames_seen=frames_seen, confirmed=bool(confirmed),
            target_speed_cap=float(cap), why=why)
        out.items.append(item)
        out.closest_m = min(out.closest_m, gap)
        if ttc is not None:
            out.min_ttc_s = (ttc if out.min_ttc_s is None
                             else min(out.min_ttc_s, ttc))
        if kind == RISK_BRAKING:
            out.n_braking += 1
        elif kind == RISK_ROADSIDE:
            out.n_roadside += 1
        else:
            out.n_unknown += 1
        if kind == RISK_HARD_COLLISION:
            out.stop = True
        if ranks[kind] > worst_rank:
            worst_rank = ranks[kind]
            out.kind = kind
        # Only capped obstacles may lower the target: an UNKNOWN or
        # ROADSIDE item leaves it untouched.
        out.target_speed_cap = min(out.target_speed_cap, float(cap))
    return out


# ---------------------------------------------------------------------------
# Read-only forensics (stage 23B)
# ---------------------------------------------------------------------------
#
# ``assess_obstacles`` returns one ``ObstacleRisk`` per graded track, but the
# fields that decide WHY a ``RISK_BRAKING`` grade happened are not all in it:
# ``contact_m`` (recomputed), the track's raw ``vx``/``vy``, ``lost`` and the
# fused-occupancy answer at that cell are dropped.  ``RiskVerdict.closest_m``
# and ``min_ttc_s`` are also polluted by ``RISK_ROADSIDE`` (the ``min()`` at
# the call site does not filter by class), so a 0.02 m reading there is a
# roadside tree beside the door, not the graded obstacle.
#
# These helpers are DERIVED from a verdict that was already computed: they
# read the returned items and the input tracks, never re-grade, and nothing in
# ``assess_obstacles`` calls them.  A telemetry block that cannot change a
# decision is the only way to satisfy prereg F-V/G-V ("same log, same
# decision, before and after").


def _track_index(tracks) -> dict:
    """``track_id -> track`` for the debug lookup (last one wins)."""
    out = {}
    for tr in tracks or ():
        try:
            out[int(getattr(tr, "track_id", -1))] = tr
        except (TypeError, ValueError):
            continue
    return out


def threat_closest_m(verdict) -> float | None:
    """Nearest obstacle that is a THREAT, not merely nearby.

    ``RiskVerdict.closest_m`` minimises over every class including
    ``RISK_ROADSIDE``; on the 2026-11-28 ``xy6`` run it read 0.02 m on 22
    frames while the class that actually capped the speed was
    ``RISK_BRAKING``.  This counts ``RISK_BRAKING``/``RISK_HARD_COLLISION``
    only, so the two numbers being far apart is the measurement of that
    pollution rather than a second guess at it.

    ``None`` when nothing graded as a threat (the honest answer - there is no
    threat distance, not "inf").
    """
    best = None
    for it in getattr(verdict, "items", ()) or ():
        if it.kind not in (RISK_BRAKING, RISK_HARD_COLLISION):
            continue
        d = float(it.distance_m)
        if not math.isfinite(d):
            continue
        best = d if best is None else min(best, d)
    return best


def risk_debug_rows(verdict, tracks, pos, heading: float, *,
                    corridor_half_m: float = CORRIDOR_HALF_WIDTH_M,
                    grid=None, kinds=(RISK_BRAKING,)) -> list[dict]:
    """Per-obstacle forensics for the graded items, JSON-safe.

    One row per item whose ``kind`` is in ``kinds``, carrying the inputs that
    ``ObstacleRisk`` does not keep.  ``gap``/``lateral`` are the PATH-projected
    numbers the grader used (arc length from the path start, signed lateral);
    ``ego_along_m``/``ego_left_m`` are the same point in the ego frame
    (heading axis), which differ on a curved path - recording both is what
    lets stage 24 tell a corridor-geometry error from a projection error.

    ``grid_occ`` is ``grid_occupied_at``'s answer (``None`` = no evidence),
    i.e. whether the fused occupancy corroborates the return.
    """
    items = getattr(verdict, "items", ()) or ()
    wanted = tuple(kinds)
    if not items or not wanted:
        return []
    p = np.asarray(pos, dtype=float).ravel()[:2]
    h = float(heading)
    fwd = np.array([math.cos(h), math.sin(h)])
    left = np.array([-fwd[1], fwd[0]])
    by_id = _track_index(tracks)
    rows = []
    for it in items:
        if it.kind not in wanted:
            continue
        tr = by_id.get(int(it.track_id))
        gap = float(it.distance_m)
        lateral = float(it.lateral_m)
        # The obstacle's world point is the track's own (x, y); the item does
        # not carry it, and re-deriving it from gap/lateral would need the
        # path.  A missing track simply loses the ego-frame and grid columns.
        if tr is not None:
            wx = float(getattr(tr, "x", 0.0) or 0.0)
            wy = float(getattr(tr, "y", 0.0) or 0.0)
            rel = np.array([wx, wy]) - p
            ego_along = float(rel @ fwd)
            ego_left = float(rel @ left)
            occ = grid_occupied_at(grid, wx, wy)
            vx = float(getattr(tr, "vx", 0.0) or 0.0)
            vy = float(getattr(tr, "vy", 0.0) or 0.0)
            lost = int(getattr(tr, "lost", 0) or 0)
        else:
            wx = wy = None
            ego_along = ego_left = None
            occ = None
            vx = vy = None
            lost = None
        cap = float(it.target_speed_cap)
        rows.append({
            "track_id": int(it.track_id),
            "category": str(it.category),
            "kind": str(it.kind),
            # World position of the detection.  Without it a track's own
            # displacement cannot be measured: ``gap``/``lateral`` are path
            # projections and ``ego_along_m``/``ego_left_m`` are ego-frame,
            # and BOTH move when the ego moves.  Differencing them across
            # frames measures "object motion minus ego motion", not the
            # object's motion - so a static tree beside a moving car looks
            # like it is sliding backwards.  Stage 23B §8.5 needs the raw
            # position to test reported velocity against measured
            # displacement.
            "x": None if wx is None else round(wx, 3),
            "y": None if wy is None else round(wy, 3),
            "gap": round(gap, 3),
            "lateral": round(lateral, 3),
            "contact_m": round(_contact_distance_m(
                gap, lateral, float(corridor_half_m)), 3),
            "ego_along_m": (None if ego_along is None
                            else round(ego_along, 3)),
            "ego_left_m": (None if ego_left is None else round(ego_left, 3)),
            "in_corridor": int(bool(it.in_corridor)),
            "predicted_intrusion": int(bool(it.predicted_intrusion)),
            "frames_seen": int(it.frames_seen),
            "confirmed": int(bool(it.confirmed)),
            "lost": lost,
            "vx": None if vx is None else round(vx, 3),
            "vy": None if vy is None else round(vy, 3),
            "closing": round(float(it.closing_speed_mps), 3),
            "ttc": None if it.ttc_s is None else round(float(it.ttc_s), 3),
            "cap": None if not math.isfinite(cap) else round(cap, 3),
            "why": str(it.why),
            "grid_occ": None if occ is None else int(bool(occ)),
        })
    return rows
