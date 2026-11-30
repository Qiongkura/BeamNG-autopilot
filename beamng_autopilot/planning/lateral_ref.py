"""The single owner of the question "where is my lane?".

Real FSD splits *routing* ("where do I go") from *lane perception*
("where is the lane I am driving in").  The nav route is intent; it must
never place the car laterally.  This module is the one place that
answers the lateral question, so the policy cannot drift between
consumers - it used to be re-implemented in the safety monitor and in
the planner cost, and each copy had its own idea of when the map route
was allowed (that duplication is exactly how a route fallback survived
into the strict FSD path, docs/fsd_realism.md §2/§4).

Precedence, highest first:

* ``sensor``   - ``scene.lane_ref``, the own-lane centreline the stack
  derived from painted lines / LiDAR pairing.  The FSD reference.
* ``envelope`` - ``scene.lane_envelope.center``, the same geometry
  published as the canonical sensor contract.
* ``route``    - LEGACY ONLY.  ``scene.route`` is the nav polyline; it
  is allowed purely to keep the old rule stack (``lane_mode="map"``,
  ``strict_perception=False``) working.  Strict scenes never get it.
* ``none``     - nothing to steer on; the consumer must degrade
  (stop / hold heading), never fall back to map geometry.
"""

from __future__ import annotations

import math

import numpy as np

REF_SENSOR = "sensor"
REF_ENVELOPE = "envelope"
REF_ROUTE = "route"
REF_NONE = "none"

# Perceptual sources - what a strict FSD run is allowed to align to.
REF_PERCEPTION = (REF_SENSOR, REF_ENVELOPE)


def _as_ref(value):
    """Normalise a candidate reference to an ``(N, 2)`` float array.

    Returns ``None`` for anything that cannot be used as a polyline
    (wrong shape, non-finite samples), so a malformed perception payload
    degrades instead of raising inside a control tick.
    """
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return None
    arr = arr[:, :2]
    if not np.isfinite(arr).all():
        return None
    return arr


def lateral_reference(scene) -> tuple[np.ndarray | None, str]:
    """Answer "where is my lane" for one planning tick.

    Returns ``(reference, source)`` where ``source`` is one of
    ``REF_SENSOR`` / ``REF_ENVELOPE`` / ``REF_ROUTE`` / ``REF_NONE``.
    ``reference`` is an ``(N, 2)`` world polyline or ``None``.
    """
    ref = _as_ref(getattr(scene, "lane_ref", None))
    if ref is not None:
        return ref, REF_SENSOR
    if getattr(scene, "strict_perception", False):
        # FSD mode: no map geometry may become the lane.
        #
        # The envelope centre is checked HERE, not after it: it is the
        # same polyline the lane gate just rejected.  When perception
        # pairs the whole-road corridor its centre IS the road centre
        # line, so falling through to it put the car straight back on
        # the centre line with a different label - measured 2026-09-20,
        # lane_src read perception-unavailable while this function
        # still returned y=0.060 and best_path sat at y=0.060, i.e. the
        # gate changed a tag and nothing else.
        #
        # The envelope still supplies hard BOUNDARIES elsewhere; only
        # its centre is refused as a steering reference.
        return None, REF_NONE
    envelope = getattr(scene, "lane_envelope", None)
    ref = _as_ref(getattr(envelope, "center", None)
                  if envelope is not None else None)
    if ref is not None:
        return ref, REF_ENVELOPE
    ref = _as_ref(getattr(scene, "route", None))
    if ref is not None:
        return ref, REF_ROUTE
    return None, REF_NONE


def perception_reference(scene) -> tuple[np.ndarray | None, str]:
    """Perception-only reference: the route is never returned."""
    ref, src = lateral_reference(scene)
    if src in REF_PERCEPTION:
        return ref, src
    return None, REF_NONE


# --- bounded tick-to-tick slew of the accepted reference --------------------
# The own-lane reference must not teleport sideways between ticks.  On the
# 2026-09-11 town runs (dashed recovery on) the accepted sensor reference's
# near-field lateral offset jumped up to 2.20 m between consecutive ticks
# (p50 0.23, p90 0.38, 5.3% of ticks > 1.0 m) while the envelope reference
# moved at most 0.41 m - the SELECTION was unstable, not the car, and the
# control loop followed the step into off-road frames.  A disagreement
# larger than ``LANE_REF_SLEW_MAX_M`` keeps the previous reference, but
# only for ``LANE_REF_SLEW_HOLD_MAX_S``: a persistent disagreement is a
# real change (junction, new lane) and must not be blocked forever.
LANE_REF_SLEW_MAX_M = 0.8
LANE_REF_SLEW_HOLD_MAX_S = 2.0


def near_lat(ref, pos, heading: float, within_m: float = 20.0
             ) -> float | None:
    """Mean lateral offset (left = +) of ``ref`` beside the ego, or None.

    Measured at the CURRENT pose, so normal forward motion does not read
    as a lateral step when two references are compared.
    """
    arr = _as_ref(ref)
    if arr is None:
        return None
    p = np.asarray(pos, dtype=float)[:2]
    if p.size < 2 or not np.isfinite(p).all():
        return None
    rel = arr - p
    near = arr[np.linalg.norm(rel, axis=1) <= float(within_m)]
    if len(near) == 0:
        return None
    fwd = np.array([np.cos(float(heading)), np.sin(float(heading))])
    left = np.array([-fwd[1], fwd[0]])
    return float(((near - p) @ left).mean())


def _reanchor_at_ego(ref, pos, heading: float):
    """Re-anchor a HELD reference at the current ego pose.

    A held reference was published on an earlier tick, so as the car
    advances its first vertex falls BEHIND it.  ``_has_forward_progress``
    declines any candidate whose first point is further than
    ``starts_near_m`` (3 m), so a stale anchor kills an otherwise valid
    20 m lane (s25 r1: 3.47 / 3.73 / 7.16 m behind, ``lane_center`
    infeasible, hysteresis held an arc, the car drifted out of lane).
    Vertices behind the car are dropped; a surviving first vertex still
    beyond ``starts_near_m`` gets the ego prepended.  ``None`` means fewer
    than 2 vertices survive - release the hold, do not publish a stub.
    """
    arr = np.asarray(ref, dtype=float)[:, :2]
    p = np.asarray(pos, dtype=float)[:2]
    if len(arr) < 2 or p.size < 2 or not np.isfinite(p).all():
        return None
    h = float(heading)
    fwd = np.array([math.cos(h), math.sin(h)])
    keep = (arr - p) @ fwd >= -0.5
    trimmed = arr[keep]
    if len(trimmed) < 2:
        return None
    # The prepend threshold tracks Constraints.starts_near_m (3.0):
    # a first vertex beyond it is declined outright, so anything that
    # close already passes and needs no extra vertex (which would also
    # change the geometry other consumers compare against).
    if np.linalg.norm(trimmed[0] - p) > 3.0:
        return np.vstack([p, trimmed])
    return trimmed


def _held_geometry(prev_ref, new_ref, pos, heading, hold_t, jump_m=None):
    """The held reference re-anchored at the ego, or new_ref if the
    trim leaves fewer than two vertices (a one-vertex line is unscoreable,
    so releasing the hold beats publishing it).

    ``jump_m`` is the lateral disagreement between ``new_ref`` and
    ``prev_ref`` that triggered the hold (``abs(near_lat(new) -
    near_lat(prev))``).  When the re-anchored hold is FURTHER from the new
    observation than ``prev_ref`` itself was, holding has made the
    reference worse than the jump it was meant to damp - release it.

    Measured 2026-11-30 (stage 30, s28 r3 i=5): the fresh paired read sat
    1.262 m right of the ego, the previous tick's mirror read sat 2.062 m
    right, so the 0.8004 m disagreement barely crossed the 0.8 m bound and
    started a hold.  Re-anchoring that held polyline after an 8.74 deg yaw
    put its first vertex 1.893 m right while the ego advanced 2.85 m, so
    the published reference disagreed with the live observation by
    0.9605 m - 0.16 m WORSE than the jump being suppressed.  The
    controller chased it with +0.307 steer, left the pavement and stopped.
    """
    held = _reanchor_at_ego(prev_ref, pos, heading)
    if held is None:
        return new_ref, 0.0
    if jump_m is not None:
        new_lat = near_lat(new_ref, pos, heading)
        held_lat = near_lat(held, pos, heading)
        if (new_lat is not None and held_lat is not None
                and abs(new_lat - held_lat) > float(jump_m)):
            return new_ref, 0.0
    return held, float(hold_t)


def limit_reference_slew(prev, prev_hold_t: float, new, now: float,
                         pos, heading: float,
                         max_jump_m: float = LANE_REF_SLEW_MAX_M,
                         hold_max_s: float = LANE_REF_SLEW_HOLD_MAX_S
                         ) -> tuple[np.ndarray | None, float]:
    """Return ``(reference_to_publish, hold_started_at)``.

    ``prev`` is the previously published reference, ``prev_hold_t`` when its
    hold started.  A new reference that disagrees laterally with it by more
    than ``max_jump_m`` at the current pose keeps ``prev`` until ``hold_max_s`
    elapses, after which the new one is a real change and is accepted.  A
    held ``prev`` is re-anchored at the ego (see ``_held_geometry``): the
    decision to hold is unchanged, only the published GEOMETRY moves.
    """
    new_ref = _as_ref(new)
    if new_ref is None:
        return None, 0.0
    prev_ref = _as_ref(prev)
    if prev_ref is None:
        return new_ref, 0.0
    jump = near_lat(new_ref, pos, heading), near_lat(prev_ref, pos, heading)
    if jump[0] is None or jump[1] is None:
        return new_ref, 0.0
    if abs(jump[0] - jump[1]) <= float(max_jump_m):
        return new_ref, 0.0
    if not prev_hold_t or (float(now) - float(prev_hold_t)) <= float(hold_max_s):
        return _held_geometry(prev_ref, new_ref, pos, heading,
                              prev_hold_t or now,
                              jump_m=abs(jump[0] - jump[1]))
    return new_ref, 0.0

