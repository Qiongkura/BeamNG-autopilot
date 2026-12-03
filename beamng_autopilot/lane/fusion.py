from __future__ import annotations

import math
import os

import numpy as np

from .constants import (
    CENTRE_HOLD_MIN_SPEED_MPS,
    FUSION_WALL_SAFE_MARGIN_M,
    LANE_FAR_MIRROR_CONF_MAX,
    LANE_FAR_START_MAX_M,
    LANE_FUSION_AGREE_MAX_M,
    LANE_FUSION_CENTER_CONT_MAX_M,
    LANE_FUSION_HOLD_FRAMES,
    LANE_FUSION_HOLD_NONE_FRAMES,
    LANE_FUSION_PAIRED_CONF_MAX,
    LANE_FUSION_PAIRED_HOLD_FRAMES,
    LANE_FUSION_WIDTH_MAX_M,
    LANE_MIN_CONF,
    LANE_FRAME_MIN_SPAN_M,
    LANE_PAIRED_VISION_MIN_SPAN_M,
    LANE_PAIR_NEAR_CENTER_MAX_M,
    LANE_PAIR_OVERLAP_M,
    LANE_RIDING_LINE_MAX_M,
    LANE_SINGLE_NEAR_REQUIRE_M,
    LANE_THIN_TRUST_MIN_CONF,
    LANE_THIN_TRUST_MIN_SPAN_M,
    LANE_WIDTH_MIN_M,
    TRACK_STATION_M,
)
from .pairing import LaneFrame, _unit_fwd, _overlap_stations, _frame_from_stations
from .perception_guard import ROAD_SURFACE_OFF
from .tracking import (
    lane_frame_usable,
    _frame_near_lat,
    _boundary_near_lat,
    _mirror_near_ok,    _mirror_right_ok,
    _fusion_center_unstable,
    # 2026-10-20：这 5 个 helper 曾是 tracking.py 的逐字复制（AST 比对确认
    # 函数体完全相同）。同一模块里两份实现，改一份忘一份就会让"融合"和
    # "跟踪"对同一帧给出不同结论，所以只留 tracking 里的那份。
    _to_car_frame,
    _from_car_frame,
    _resample_rel,
    _weighted_median,
    _median_abs_diff,
)


def _vision_lidar_agree(vision_frame: LaneFrame, lidar_frame: LaneFrame,
                        pos, heading: float, fwd=None) -> bool:
    v = _frame_near_lat(vision_frame, pos, heading, fwd)
    l = _frame_near_lat(lidar_frame, pos, heading, fwd)
    return v is not None and l is not None \
        and abs(v - l) <= LANE_FUSION_AGREE_MAX_M



def _active_lidar_reference(state: dict | None,
                            lidar_frame: LaneFrame | None) -> bool:
    """True when the fusion state is currently holding a LiDAR read."""
    if state is None or lidar_frame is None:
        return False
    src = state.get("src")
    return isinstance(src, tuple) and len(src) > 0 \
        and str(src[0]) == "lidar"



def _vision_mirror_keeps_corridor(vision_frame: LaneFrame,
                                  lidar_frame: LaneFrame,
                                  pos, heading: float,
                                  fwd=None) -> bool:
    """A single-edge vision mirror must agree with an active LiDAR
    corridor before it may replace that corridor.

    A mirror assumes the lane width from one painted line.  When its
    inferred centre disagrees with the physical free-space corridor by
    more than a small tolerance, the read is usually a wrong line (the
    other lane's edge / a roadside line) and replacing the corridor with
    it makes the car jump sideways.  The LiDAR corridor stays primary
    until the camera mirror actually matches it.
    """
    if pos is None or lidar_frame is None:
        return True
    v = _frame_near_lat(vision_frame, pos, heading, fwd)
    l = _frame_near_lat(lidar_frame, pos, heading, fwd)
    return v is None or l is None \
        or abs(v - l) <= LANE_FUSION_CENTER_CONT_MAX_M



def _vision_mirror_keeps_reference(vision_frame: LaneFrame,
                                   lidar_frame: LaneFrame | None,
                                   last_frame: LaneFrame | None,
                                   pos, heading: float,
                                   fwd=None) -> bool:
    """A single-edge vision mirror must agree with the active lane read.

    The reference is the last frame the fusion state actually held (a
    LiDAR corridor survives its own short detection gaps) and, when that
    is unavailable, the current LiDAR frame.  A mirror whose inferred
    centre disagrees by more than a small tolerance must not replace
    that corridor, otherwise one wrong painted line yanks the car
    sideways across the road.
    """
    if pos is None:
        return True
    if last_frame is not None:
        last_lat = _frame_near_lat(last_frame, pos, heading, fwd)
        if last_lat is not None:
            v = _frame_near_lat(vision_frame, pos, heading, fwd)
            return v is None \
                or abs(v - last_lat) <= LANE_FUSION_CENTER_CONT_MAX_M
    return _vision_mirror_keeps_corridor(
        vision_frame, lidar_frame, pos, heading, fwd)



def _vision_edge_inside_lidar(vision_frame: LaneFrame | None,
                              lidar_frame: LaneFrame | None,
                              pos, heading: float,
                              fwd=None) -> bool:
    """True when a vision edge stays inside the same-side LiDAR wall.

    A painted line on the right must lie inside (on the road side of) the
    LiDAR right wall / guardrail; a line outside the wall is a far-road
    marking or a projection artefact and must not override the physical
    corridor.  The same applies to the left side.
    """
    if vision_frame is None or lidar_frame is None or pos is None:
        return True
    pos = np.asarray(pos, dtype=float)[:2]
    fwd = _unit_fwd(pos, heading, fwd)
    if vision_frame.right is not None and lidar_frame.right is not None:
        v = _boundary_near_lat(vision_frame.right, pos, heading, fwd)
        l = _boundary_near_lat(lidar_frame.right, pos, heading, fwd)
        if v is not None and l is not None \
                and v <= l + FUSION_WALL_SAFE_MARGIN_M:
            return False
    if vision_frame.left is not None and lidar_frame.left is not None:
        v = _boundary_near_lat(vision_frame.left, pos, heading, fwd)
        l = _boundary_near_lat(lidar_frame.left, pos, heading, fwd)
        if v is not None and l is not None \
                and v >= l - FUSION_WALL_SAFE_MARGIN_M:
            return False
    return True



def _trusted_thin_single(vision_frame: LaneFrame | None,
                         lidar_frame: LaneFrame | None,
                         vision_ok: bool, pos, heading: float,
                         fwd=None) -> bool:
    """Whether a LONG, CONFIDENT ``thin`` single edge may win fusion.

    ``thin`` is the skeleton of a painted line that segmentation resolved
    to one-pixel width: geometrically a real marking, but undistinguishable
    from the outline of a dark pavement patch on a SHORT or MARGINAL read.
    The plain single-edge branch therefore only whitelists ``solid`` and
    ``dashed``, and a thin frame falls through to ``lidar_ok`` - which is
    the wrong authority when the thin line is demonstrably a road marking
    (AGENTS.md「驾驶约束」: 标线 >> 路面边界 = 护墙 = 围栏).

    Every condition here is about the thin frame's OWN evidence, never
    about relaxing a downstream gate:

    * ``vision_ok`` and not paired - it must already have cleared
      ``lane_frame_usable`` at ``LANE_MIN_CONF``;
    * carries a real ``thin`` kind on one side (``solid``/``dashed`` are
      handled by the existing branch);
    * ``span_m >= LANE_THIN_TRUST_MIN_SPAN_M`` and
      ``confidence >= LANE_THIN_TRUST_MIN_CONF`` - both above the "short
      skeleton" regime the 2026-09-11 town measurement found worthless;
    * the LiDAR frame is absent or itself unpaired, so this never overrides
      a two-sided physical corridor;
    * the painted edge stays inside the same-side LiDAR wall when one
      exists (``_vision_edge_inside_lidar``) - a line OUTSIDE the wall is a
      far-road marking or a projection artefact.

    Runs r1 (no vision frame) and r3 (conf 0.29, ``vision_ok`` False) fail
    the first two conditions and keep their existing fail-closed behaviour,
    which the stage-33 audit verified is correct.
    """
    if not vision_ok or vision_frame is None:
        return False
    if bool(getattr(vision_frame, "paired", False)):
        return False
    if "vision" not in tuple(getattr(vision_frame, "sources", ()) or ()):
        return False
    kinds = (getattr(vision_frame, "left_kind", None),
             getattr(vision_frame, "right_kind", None))
    if "thin" not in kinds:
        return False
    # solid/dashed already have their own branch below; taking them here
    # too would silently change the order those frames are evaluated in.
    if "solid" in kinds or "dashed" in kinds:
        return False
    if float(getattr(vision_frame, "span_m", 0.0) or 0.0) < \
            LANE_THIN_TRUST_MIN_SPAN_M:
        return False
    if float(getattr(vision_frame, "confidence", 0.0) or 0.0) < \
            LANE_THIN_TRUST_MIN_CONF:
        return False
    if lidar_frame is not None and bool(
            getattr(lidar_frame, "paired", False)):
        return False
    # The painted edge must be MEASURABLE in the near field, not merely
    # "not proven to be outside": ``_vision_edge_inside_lidar`` passes when
    # ``_boundary_near_lat`` cannot read the edge at all (``v is None``),
    # which is correct for its original callers (a far-only line still
    # loses the right-mirror branch) but would let a thin line that starts
    # beyond the near band win here on no evidence.  Stage 33 measured
    # ``near_n=80`` on the r2 frames, so requiring a reading costs nothing
    # on the case this branch exists for.
    edge = (vision_frame.right if vision_frame.right is not None
            else vision_frame.left)
    if edge is not None and _boundary_near_lat(edge, pos, heading, fwd) is None:
        return False
    return _vision_edge_inside_lidar(
        vision_frame, lidar_frame, pos, heading, fwd)


def _pair_vision_lidar_edges(vision_frame: LaneFrame,
                             lidar_frame: LaneFrame,
                             pos, heading: float,
                             fwd=None) -> LaneFrame | None:
    """Build a two-sided lane from a painted line + a LiDAR edge.

    Under right-hand traffic the lane the car belongs to is bounded on
    the left by the centre line and on the right by the road edge / curb.
    When the camera sees only one painted line and the raycast fan sees a
    right-side boundary beyond it, pairing the two gives a real lane
    width and centre without assuming the line is a lane edge.  A painted
    line is classified by the side it actually sits on, so it only pairs
    with a LiDAR edge on the opposite side of the car.  A two-sided LiDAR
    corridor is accepted too: the side opposite the painted line is used
    as the second boundary, which lets a road-wide corridor pair with a
    detected centre line instead of being discarded.
    """
    if (vision_frame is None or lidar_frame is None
            or vision_frame.paired):
        return None
    pos = np.asarray(pos, dtype=float)[:2]
    fwd = _unit_fwd(pos, heading, fwd)
    vision_pts = vision_frame.left
    if vision_pts is None:
        vision_pts = vision_frame.right
    if vision_pts is None:
        return None
    vision_rel = _to_car_frame(np.asarray(vision_pts, dtype=float),
                               pos, fwd)
    if len(vision_rel) < 2:
        return None
    vision_near = vision_rel[vision_rel[:, 0] <= LANE_SINGLE_NEAR_REQUIRE_M]
    vision_kind = (vision_frame.left_kind
                   if vision_frame.left is not None
                   else vision_frame.right_kind)
    # A far ``thin`` line is usually the skeleton of a dark pavement
    # patch, not the current lane edge.  Pairing it with an opposite
    # LiDAR wall builds a phantom lane across the road.
    if len(vision_near) < 2 and vision_kind == "thin":
        return None
    vision_sample = vision_near if len(vision_near) >= 2 else vision_rel
    vision_lat = float(np.median(vision_sample[:, 1]))
    if not math.isfinite(vision_lat) or abs(vision_lat) <= 0.15:
        return None
    vision_side = 1 if vision_lat > 0.0 else -1
    # A right paint under the car is usually the centre line being
    # ridden, not the lane's right edge.  Pairing it with a left wall
    # would build a lane on the wrong side of the road.
    if vision_side < 0 and abs(vision_lat) <= LANE_RIDING_LINE_MAX_M:
        return None
    # Pick the LiDAR boundary on the opposite side of the painted line.
    if vision_side > 0:
        lidar_pts = lidar_frame.right
        if lidar_pts is None:
            lidar_pts = lidar_frame.left
    else:
        lidar_pts = lidar_frame.left
        if lidar_pts is None:
            lidar_pts = lidar_frame.right
    if lidar_pts is None:
        return None
    lidar_rel = _to_car_frame(np.asarray(lidar_pts, dtype=float),
                              pos, fwd)
    if len(lidar_rel) < 2:
        return None
    lidar_near = lidar_rel[lidar_rel[:, 0] <= LANE_SINGLE_NEAR_REQUIRE_M]
    lidar_sample = lidar_near if len(lidar_near) >= 2 else lidar_rel
    lidar_lat = float(np.median(lidar_sample[:, 1]))
    if not math.isfinite(lidar_lat):
        return None
    if not _vision_edge_inside_lidar(
            vision_frame, lidar_frame, pos, heading, fwd):
        return None
    if vision_side > 0 and lidar_lat >= -0.15:
        return None
    if vision_side < 0 and lidar_lat <= 0.15:
        return None
    if vision_side > 0:
        left_rel, right_rel = vision_rel, lidar_rel
    else:
        left_rel, right_rel = lidar_rel, vision_rel
    # Sample only the longitudinal overlap of the two real boundaries.
    # A right paint that starts several metres ahead still pairs with a
    # wall seen from the car, instead of being discarded for lacking a
    # near point.
    s_lo = max(0.0, float(np.min(left_rel[:, 0])),
               float(np.min(right_rel[:, 0])))
    s_hi = min(float(np.max(left_rel[:, 0])),
               float(np.max(right_rel[:, 0])))
    if s_hi - s_lo < LANE_PAIR_OVERLAP_M:
        return None
    stations = _overlap_stations(s_lo, s_hi, TRACK_STATION_M, 30)
    left_lat = _resample_rel(left_rel, stations)
    right_lat = _resample_rel(right_rel, stations)
    valid = ~(np.isnan(left_lat) | np.isnan(right_lat))
    if int(np.sum(valid)) < 3:
        return None
    width = float(np.median(left_lat[valid] - right_lat[valid]))
    if not (LANE_WIDTH_MIN_M <= width <= LANE_FUSION_WIDTH_MAX_M):
        return None
    span = float(stations[valid][-1] - stations[valid][0])
    # A short real overlap (a right paint that starts a few metres ahead
    # plus a wall seen from the car) is enough to build the two-sided lane;
    # refusing it sends the car back to the low-trust wall fallback.
    if span < LANE_PAIRED_VISION_MIN_SPAN_M:
        return None
    # The painted line is one real boundary and the opposite LiDAR edge
    # is the other: the lane centre is their midpoint.  A bogus pair
    # (near paint + far wall) is rejected below when that midpoint lies
    # too far from the car instead of being pinned to an assumed lane
    # width, which kept the car on the centre line (user case).
    center_lat = np.where(
        valid, 0.5 * (left_lat + right_lat), np.nan)
    # The painted line is the primary boundary, but a real opposite-side
    # wall / guardrail still defines the other edge: keep the fused
    # centre only when it stays close to the car, so a far wall cannot
    # drag the lane across the road.  A pair whose overlap only starts
    # ahead of the car is kept at low trust instead of being dropped.
    near_center = center_lat[np.isfinite(center_lat)
                             & (stations <= LANE_SINGLE_NEAR_REQUIRE_M)]
    if len(near_center):
        # A fused lane whose centre is far from the car is usually a
        # near paint paired with a wall outside the current lane (e.g. a
        # right line 0.2 m away plus a left wall 4.6 m away).  Reject it
        # even when the overlap only has two near stations: the old
        # three-point minimum let exactly that bogus pair through.
        if abs(float(np.median(near_center))) > LANE_PAIR_NEAR_CENTER_MAX_M:
            return None
    elif s_lo > LANE_FAR_START_MAX_M:
        return None
    center, lpts, rpts = _frame_from_stations(
        pos, fwd, stations, center_lat, left_lat, right_lat)
    conf = min(LANE_FUSION_PAIRED_CONF_MAX,
               0.55 + 0.15 * min(1.0, span / 14.0)
               + 0.08 * min(1.0, width / 3.5))
    if len(near_center) < 3:
        conf = min(conf, LANE_FAR_MIRROR_CONF_MAX)
    return LaneFrame(center=center[valid], left=lpts[valid],
                     right=rpts[valid], width=width, confidence=conf,
                     span_m=span, sources=("vision", "lidar"), paired=True)



def _select_lane_source(vision_frame, lidar_frame, vision_ok: bool,
                        lidar_ok: bool, pos, heading: float, fwd,
                        last_frame=None) -> "LaneFrame | None":
    """Pick this tick's lane source, strongest evidence first (no state).

    Split out of :func:`choose_sensor_lane` so the SOURCE ORDER and the
    anti-flicker hold state machine are two readable things instead of one
    190-line block.  Nothing here reads or writes ``state``; the caller
    owns the hold.

    Order:

    1. a two-sided vision pair;
    2. a vision+LiDAR fusion that pairs paint with an opposite wall;
    3. a single vision edge clear enough to mirror;
    4. a LONG, CONFIDENT ``thin`` single edge (stage 33);
    5. a strong single ``solid``/``dashed`` edge;
    6. the LiDAR corridor;
    7. nothing.
    """
    fused = None
    if (vision_frame is not None and lidar_frame is not None
            and pos is not None and not vision_frame.paired):
        fused = _pair_vision_lidar_edges(
            vision_frame, lidar_frame, pos, heading, fwd)
    if vision_ok and vision_frame.paired:
        return vision_frame
    if fused is not None:
        return fused
    if (vision_ok
            and (vision_frame.left is not None
                 or vision_frame.right is not None)
            and _mirror_near_ok(vision_frame, pos, heading, fwd)
            and _vision_mirror_keeps_reference(
                vision_frame, lidar_frame, last_frame, pos, heading, fwd)
            and (vision_frame.right is None
                 or (_mirror_right_ok(vision_frame, pos, heading, fwd)
                     and _vision_edge_inside_lidar(
                         vision_frame, lidar_frame, pos, heading, fwd)))):
        # As long as a painted lane line is visible it is the primary
        # boundary.  LiDAR only fills the missing opposite side; it must
        # never override a real marking just because the laser corridor
        # is also usable.
        return vision_frame
    if _trusted_thin_single(vision_frame, lidar_frame, vision_ok,
                            pos, heading, fwd):
        # Stage 33: a LONG, CONFIDENT ``thin`` edge is a real marking, and
        # it must beat an unpaired LiDAR corridor.  The branch below only
        # whitelists ``solid``/``dashed``, so a thin frame used to fall
        # through to the LiDAR frame - which strict reference selection
        # refuses (``_trusted_single_paint`` needs ``"vision"`` in
        # sources), publishing perception-unavailable while a 39.9 m
        # painted line at confidence 0.64 was in view.  Measured on s32
        # live run r2: 38 consecutive frames, all of that shape.
        #
        # No existing gate is relaxed: ``LANE_RIGHT_MIRROR_NEAR_M`` (3.0 m,
        # reverting an 8.0 m trial measured 2026-09-11) and
        # ``LANE_MIN_CONF`` are untouched.  Only WHICH source wins when a
        # long thin line and an unpaired LiDAR wall are both on offer
        # changes - the painted line is the authority (AGENTS.md:
        # 标线 >> 路面边界).
        return vision_frame
    if (vision_ok
            and not vision_frame.paired
            and "vision" in tuple(vision_frame.sources)
            and float(vision_frame.confidence) >= 0.35
            and (vision_frame.left_kind in ("solid", "dashed")
                 or vision_frame.right_kind in ("solid", "dashed"))
            and (lidar_frame is None
                 or not bool(getattr(lidar_frame, "paired", False)))):
        # A strong single painted edge is a valid strict perception fallback.
        # Prefer it over an unpaired LiDAR wall/corridor: the latter has no
        # lane identity and would be rejected by strict reference selection.
        return vision_frame
    if lidar_ok:
        return lidar_frame
    return None


def _vision_strict_usable(chosen) -> bool:
    """Whether strict reference selection would accept this candidate.

    The runtime's own gate for a single painted edge is
    ``_trusted_single_paint`` (``lane/reference.py``); it is imported rather
    than re-derived so the two can never drift.  Preempting a held lane is
    only allowed to admit something strict would already steer from - no
    extra bar is invented here, and no existing bar is lowered.

    Two attempts to add conditions on top were withdrawn:

    * a ``solid``/``dashed``/``thin`` kind whitelist.  Nothing in the data
      justified it; it was an invented bar on top of the runtime's.
    * a per-kind span floor.  This one looked supported by ``s36_live_r1``
      i=17 (a 1.8 m ``mirror_left`` read), but that reading was wrong:
      ``lane_frame_usable`` already rejects i=17 upstream
      (``span 1.76 < LANE_FRAME_MIN_SPAN_M = 3.0``, telemetry
      ``vision.usable = False``), so the frame never reaches this function
      at all.  The floor was guarding a candidate that cannot arrive - and
      i=17 is not even the own lane: the car was riding the yellow centre
      line (``line_lat = +0.011 m``) and the mirrored centre at +0.48 m
      lands in the oncoming lane.

    So the helper asks one question only: would strict steer from this?
    The span floor question is already answered upstream by
    ``lane_frame_usable``, which must not be loosened to "rescue" i=17.
    """
    if chosen is None:
        return False
    try:
        from .reference import _trusted_single_paint
    except ImportError:          # pragma: no cover - import cycle guard
        return False
    center = getattr(chosen, "center", None)
    return bool(_trusted_single_paint(
        chosen, center, sensor_paired=bool(getattr(chosen, "paired", False))))
    if chosen is None:
        return False
    try:
        from .reference import _trusted_single_paint
    except ImportError:          # pragma: no cover - import cycle guard
        return False
    center = getattr(chosen, "center", None)
    return bool(_trusted_single_paint(
        chosen, center, sensor_paired=bool(getattr(chosen, "paired", False))))


def _strict_rejects_active_but_candidate_is_usable(
        active_src, active_paired: bool, chosen) -> bool:
    """Whether the held lane is unusable under strict FSD while the new is not.

    Strict reference selection only accepts a PAINTED edge - either a
    two-sided measurement, or a single vision edge that clears
    ``_trusted_single_paint`` (which requires ``"vision"`` in ``sources``).
    An active lone-LiDAR lane matches NEITHER, so ``lane_sel`` reads
    ``perception-unavailable`` and the safety monitor has nothing to hold,
    which becomes ``no_drivable_path`` -> ``brake=1.00``.

    Holding the anti-flicker window on top of that state is what turned a
    recoverable perception gap into a stop on ``s36_live_r1``.  The
    candidate must be something strict would actually steer from; this only
    decides WHICH source wins, never how trustworthy a lane has to be - the
    candidate is admitted by the runtime's own gate, not by a new one.

    Measured on ``s36_live_r1`` i=30..40: 13 frames held an unpaired LiDAR
    edge (``sources=('lidar','right')``) while a ``mirror_right`` vision
    frame at confidence 0.64 carried ``sources=('vision',)`` - accepted by
    ``_trusted_single_paint`` - on the same tick.  ``lane_sel`` published
    ``perception-unavailable`` and the car braked from 0.93 m/s to 0.000
    for 13 consecutive frames (i=28..40, ``brake=1.00``, speed 0.000),
    while ``lane_side_off_m`` sat at a constant -1.663 m against a
    ``lane_side_limit_m`` of -0.2.  The stop ended the tick LiDAR moved
    back inside the limit (i=41, side_off -0.892 -> ``lane_sel=sensor``).
    """
    if active_src is None:
        return False
    try:
        head = str(tuple(active_src)[0])
    except (TypeError, IndexError, KeyError):
        return False
    if head != "lidar" or active_paired:
        return False
    if bool(getattr(chosen, "paired", False)):
        return True
    return _vision_strict_usable(chosen)


def _is_lone_centre(frame) -> bool:
    """A paired frame with only its LEFT boundary measured (US yellow)."""
    return (frame is not None
            and bool(getattr(frame, "paired", False))
            and getattr(frame, "left", None) is not None
            and getattr(frame, "right", None) is None)


def _coast_speed(ego_speed_mps) -> float:
    """Forward step speed for the centre-paint coast (1.0 when unmeasured).

    Unmeasured is not "stopped": the caller chose not to measure, so the
    historical 1.0 m/s step stands.  A measured non-positive value never
    reaches here - ``_centre_may_extend`` already refused it.
    """
    if ego_speed_mps is None:
        return 1.0
    try:
        speed = float(ego_speed_mps)
    except (TypeError, ValueError):
        return 1.0
    return speed if math.isfinite(speed) and speed > 0.0 else 1.0


def _centre_may_extend(ego_speed_mps, road_state, coast_n: int) -> bool:
    """Whether a lone centre-paint frame may be held / coasted this tick.

    The extended centre hold exists to bridge 5-17 frame yellow-paint
    dropouts while the car KEEPS MOVING along a lane it just measured.
    Two states make that extrapolation invalid:

    * ``ego_speed_mps`` ~ 0 - the car is stopped (possibly by this very
      degradation, or by a red light / queue).  Coasting a stationary
      car's old lane frame forward at the fallback speed keeps inventing
      metres of lane that were never measured, and spends the coast
      window while the car sits still.
    * ``road_state == "off_road"`` - perception itself says the car has
      left the pavement; a frame measured on the road it left must not
      be what steers it.

    ``road_state == "unknown"`` is NOT a veto: no road evidence is the
    normal state during a paint gap, so only a POSITIVE off-road reading
    terminates the extension.  Same rule for speed: ``None`` means the
    caller does not measure it (historical behaviour preserved), while a
    MEASURED ~0 m/s is a stop and always applies.
    """
    if int(coast_n) > 6:
        return False
    if ego_speed_mps is not None:
        try:
            speed = float(ego_speed_mps)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(speed) or speed < CENTRE_HOLD_MIN_SPEED_MPS:
            return False
    return str(road_state or "") != ROAD_SURFACE_OFF


def choose_sensor_lane(vision_frame: LaneFrame | None,
                       lidar_frame: LaneFrame | None,
                       pos=None, heading: float = 0.0,
                       fwd=None,
                       state: dict | None = None,
                       ego_speed_mps=None,
                       road_state=None) -> LaneFrame | None:
    """Fuse vision and LiDAR lanes, strongest evidence first.

    A two-sided vision pair is the best lane read.  Next, a vision +
    LiDAR fusion that pairs a painted line with an opposite-side wall /
    guardrail gives a real two-sided lane and wins over either source
    alone.  Then comes a trusted painted right edge: under right-hand
    traffic the right road marking is the boundary the car should follow
    first, so it beats a two-sided LiDAR corridor (a physical
    wall/guardrail corridor is only the fallback when no right marking
    is available).  A LiDAR single-edge fallback is the last resort and
    is deliberately kept as a small centring hint.

    ``state`` is an optional mutable dict used to hold the current fusion
    source across frames.  The key is the full sources tuple, so a LiDAR
    right-edge flip to the left edge is a new source.  A new source has
    to survive ``LANE_FUSION_HOLD_FRAMES`` consecutive frames before it
    may replace the active one, and a short detection gap keeps the last
    lane instead of dropping straight to None.
    """
    vision_ok = lane_frame_usable(vision_frame, LANE_MIN_CONF)
    lidar_ok = lane_frame_usable(lidar_frame, 0.35)
    chosen = _select_lane_source(
        vision_frame, lidar_frame, vision_ok, lidar_ok,
        pos, heading, fwd,
        last_frame=(state.get("last") if state is not None else None))
    if state is None:
        return chosen
    src = tuple(chosen.sources) if chosen is not None else None
    if src is None:
        misses = int(state.get("misses", 0)) + 1
        hold_limit = int(LANE_FUSION_HOLD_NONE_FRAMES)
        last = state.get("last")
        _lone_centre = _is_lone_centre(last)
        # Centre-paint (US yellow) paired frames flicker 5-17 ticks on
        # east_coast; the default 4-frame hold clears mid-gap and the
        # strict runtime stops.  Hold a lone painted centre longer, but
        # ONLY while the car is actually moving along that lane and
        # perception has not declared it off the road - a stopped car
        # cannot coast a measurement forward (see _centre_may_extend).
        # BEAMNG_CENTRE_HOLD=0 disables extended hold + coast (A/B).
        _centre_hold = (os.environ.get("BEAMNG_CENTRE_HOLD", "1") != "0"
                        and _lone_centre
                        and _centre_may_extend(ego_speed_mps, road_state,
                                               int(state.get("coast", 0))))
        if _centre_hold:
            # east_coast gaps measured up to ~17 frames
            hold_limit = max(hold_limit, 22)
        if misses > hold_limit:
            # Coast: after hold exhausts, project the last centre-paint
            # frame forward for a short window instead of dropping to
            # perception-unavailable (still no map lateral).
            coast_n = int(state.get("coast", 0)) + 1
            if (_centre_hold and last is not None
                    and getattr(last, "left", None) is not None
                    and pos is not None
                    and _centre_may_extend(ego_speed_mps, road_state,
                                           coast_n)):
                state["coast"] = coast_n
                state["misses"] = misses
                speed = _coast_speed(ego_speed_mps)
                dt = 0.15
                step = max(0.0, min(speed * dt, 1.2))
                fwd = _unit_fwd(np.asarray(pos[:2], float), heading, fwd)
                # Translate last centre polyline along heading
                import copy
                coast = copy.deepcopy(last)
                coast.center = np.asarray(coast.center, dtype=float) + \
                    np.outer(np.ones(len(coast.center)), fwd * step)
                if coast.left is not None:
                    coast.left = np.asarray(coast.left, dtype=float) + \
                        np.outer(np.ones(len(coast.left)), fwd * step)
                state["last"] = coast
                return coast
            state.clear()
            return None
        state["misses"] = misses
        return state.get("last")
    state["misses"] = 0
    state["coast"] = 0
    if state.get("src") == src:
        state["frames"] = int(state.get("frames", 0)) + 1
        state["last"] = chosen
        # The candidate streak is CONSECUTIVE, so serving the active source
        # has to break it.  Leaving it standing let a flickering rival
        # accumulate across gaps - s36_live_r1 i=42,43 built two frames,
        # i=46,47 dropped them, and the third sighting adopted early.
        state["cand_src"] = None
        state["cand_frames"] = 0
        return chosen
    if state.get("src") is None:
        state["src"] = src
        state["frames"] = 1
        state["last"] = chosen
        state["cand_src"] = None
        state["cand_frames"] = 0
        return chosen
    # A two-sided lane (real midpoint) is the best read; a one-sided
    # fallback must not flicker it away.  Unpaired alternatives need a
    # longer consecutive hold before they may replace an active paired
    # lane, while another paired read (e.g. a new fusion source) is
    # allowed to take over with the normal hold.
    active_src = state.get("src")
    active_paired = bool(state.get("last")) and getattr(
        state["last"], "paired", False)
    if (active_paired and not chosen.paired
            and _fusion_center_unstable(
                state.get("last"), pos, heading, fwd)):
        # The held "paired" lane is itself an unphysical fusion (centre
        # metres away from the car).  Do not let it survive the hold
        # window while the sensor read has already recovered.
        state["src"] = src
        state["frames"] = 1
        state["last"] = chosen
        return chosen
    if _strict_rejects_active_but_candidate_is_usable(
            active_src, active_paired, chosen):
        # The held lane is a source strict reference selection REFUSES
        # (a lone LiDAR edge has no lane identity - ``_trusted_single_paint``
        # needs "vision" in sources), so the car is being held in a state
        # that publishes ``perception-unavailable`` while a usable two-sided
        # vision pair is on offer.  Waiting out the anti-flicker hold there
        # is not stabilisation, it is a self-inflicted stop: measured on
        # s36_live_r1 i=30..40 and i=49..52, where 18 frames ran
        # ``effective_rule=no_drivable_path`` at ``brake=1.00`` while the
        # vision pair chain reported ``mode=pair`` (i=32/39/48).  A usable
        # paired read wins immediately; nothing is relaxed - the candidate
        # still has to be a REAL two-sided lane.
        state["src"] = src
        state["frames"] = 1
        state["last"] = chosen
        state["cand_frames"] = 0
        return chosen
    if not chosen.paired and active_paired:
        hold = LANE_FUSION_PAIRED_HOLD_FRAMES
    else:
        hold = LANE_FUSION_HOLD_FRAMES
    # Anti-flicker counts CONSECUTIVE frames of the CANDIDATE source.
    # The old code tested the ACTIVE source's tenure, which in steady
    # state is always >= hold, so any one-frame glitch adopted instantly
    # (bug audit 2026-09-06).
    if state.get("cand_src") == src:
        state["cand_frames"] = int(state.get("cand_frames", 0)) + 1
    else:
        state["cand_src"] = src
        state["cand_frames"] = 1
    if int(state.get("cand_frames", 0)) >= hold:
        state["src"] = src
        state["frames"] = 1
        state["last"] = chosen
        state["cand_frames"] = 0
        return chosen
    return state.get("last")
