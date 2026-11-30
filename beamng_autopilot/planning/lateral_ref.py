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

    A held reference is the polyline published on an earlier tick, so as
    the car advances its first vertex falls BEHIND the car.  Every
    downstream consumer expects a reference that starts at (or just
    ahead of) the ego: ``Constraints._has_forward_progress`` declines a
    candidate whose first point is further than ``starts_near_m`` (3 m)
    from the car, so a stale anchor kills an otherwise valid 20 m lane
    (live s25 r1: first vertices 3.47 / 3.73 / 7.16 m behind the car
    turned ``lane_center`` infeasible, the hysteresis then held a
    kinematic arc and the car drifted out of its lane).

    Vertices behind the car (``(p - pos) @ fwd < -0.5``) are dropped; if
    the surviving first vertex is still more than 2 m away, the ego
    position itself is prepended so the polyline starts at the car.
    Returns ``None`` when fewer than 2 vertices survive - the caller must
    then release the hold instead of publishing an unscoreable line.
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
    if np.linalg.norm(trimmed[0] - p) > 2.0:
        return np.vstack([p, trimmed])
    return trimmed


def _held_geometry(prev_ref, new_ref, pos, heading, hold_t):
    """The held reference re-anchored at the ego, or new_ref if the
    trim leaves fewer than two vertices (a one-vertex line is unscoreable,
    so releasing the hold beats publishing it)."""
    held = _reanchor_at_ego(prev_ref, pos, heading)
    return (new_ref, 0.0) if held is None else (held, float(hold_t))


def limit_reference_slew(prev, prev_hold_t: float, new, now: float,
                         pos, heading: float,
                         max_jump_m: float = LANE_REF_SLEW_MAX_M,
                         hold_max_s: float = LANE_REF_SLEW_HOLD_MAX_S
                         ) -> tuple[np.ndarray | None, float]:
    """Return ``(reference_to_publish, hold_started_at)``.

    ``prev`` is the previously published reference and ``prev_hold_t`` the
    time the current hold started (0.0 when not holding).  A new reference
    that disagrees laterally with the previous one by more than
    ``max_jump_m`` at the current pose is rejected in favour of ``prev``
    until ``hold_max_s`` has elapsed, after which the new one is accepted
    (a real change).  ``prev`` None (first tick / after a reset) accepts.

    A held ``prev`` is re-anchored at the ego pose (see ``_held_geometry``):
    the decision to hold is unchanged, only the GEOMETRY published starts
    at the car.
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
                              prev_hold_t or now)
    return new_ref, 0.0

