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
#: Once the hold window expires the new reference is a REAL change and must
#: be accepted - but accepting it in ONE frame publishes the whole step.
#: Measured on s36_live_r1: i=41..44 held the maximum 2.0 s and then let a
#: 1.899 m lateral step through on i=45; i=70 released a 1.098 m step the
#: same way.  The controller cannot follow a 1-1.9 m reference jump at
#: 5 m/s with 0.15 rad of authority, so the car swings across the lane and
#: then brakes.  The release therefore walks the published reference toward
#: the observation, at most this far per PUBLISHED TICK.
#:
#: Per tick, not per second: the loop's own tick interval measured
#: 0.401-0.772 s on s36_live_r1 (median 0.547), so a m/s rate multiplied by
#: the inter-tick gap would hand back the very jump it is meant to bound -
#: 2.0 m/s x 0.55 s = 1.10 m, i.e. the whole i=70 step in one frame.  Every
#: other bound in this module (``LANE_REF_SLEW_MAX_M``) is per-tick for the
#: same reason.  At 0.4 m/tick the recorded 1.899 m release takes 5 ticks
#: (~2.7 s) and the 1.098 m release 3 ticks (~1.6 s), while the 3 m/s and
#: 5 m/s runs cover 1.6 and 2.7 m in that time - both absorbable with the
#: 0.15 rad authority that used to saturate.  It stays strictly below
#: ``LANE_REF_SLEW_MAX_M`` so a release step can never itself read as a new
#: jump and restart the hold.
LANE_REF_RELEASE_MAX_M = 0.4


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


def _held_geometry(prev_ref, new_ref, pos, heading, hold_t, jump_m=None,
                   max_jump_m=None):
    """The held reference re-anchored at the ego, or new_ref if the trim
    leaves fewer than two vertices (a one-vertex line is unscoreable).

    ``jump_m`` is the lateral disagreement between ``new_ref`` and
    ``prev_ref`` that triggered the hold.  Re-anchoring is not
    lateral-motion-free: trimming the behind-car tail and prepending the
    ego changes which vertices the window average sees, so the held
    polyline can end up FURTHER from the observation than ``prev_ref`` was.
    Holding that unchanged violates V-30-3 (the published geometry must not
    disagree with the observation by more than the jump it damps).

    How to handle it depends on the jump size; see ``_pay_drift``:

    * ``<= LANE_REF_SLEW_MAX_M + LANE_REF_RELEASE_MAX_M`` - release (the
      recorded s28 r3 i=5 shape: 0.8004 m jump, 0.16 m drift; no bounded
      step can satisfy V-30-3 there and the controller absorbs it).
    * larger - a whole-lane flip (``s37_live_r1`` i=41->42: 2.5542 m jump,
      5 mm drift).  Releasing publishes the teleport in one frame, so the
      drift is paid off one bounded step at a time and the hold continues.
    """
    held = _reanchor_at_ego(prev_ref, pos, heading)
    if held is None:
        return new_ref, 0.0
    if jump_m is not None:
        paid = _pay_drift(held, new_ref, pos, heading, jump_m, max_jump_m)
        if paid is _RELEASE:
            return new_ref, 0.0
        if paid is not _KEEP:
            return paid, float(hold_t)
    return held, float(hold_t)


_KEEP = object()
_RELEASE = object()


def _pay_drift(held, new_ref, pos, heading, jump_m, max_jump_m=None):
    """Compensate a re-anchor artefact, or ``_KEEP`` / ``_RELEASE``.

    ``_KEEP`` when re-anchoring did not amplify the jump, ``_RELEASE`` when
    the jump is small enough that releasing beats a bounded step, and
    otherwise the held polyline shifted at most ``LANE_REF_RELEASE_MAX_M``
    toward the observation.  The amplification test carries the same
    ``1e-12`` slack as ``_ramped_release``: ``near_lat`` is a mean, so an
    unamplified re-anchor can land one ulp past ``jump_m`` and would
    otherwise take ``_RELEASE`` on rounding alone.
    """
    new_lat = near_lat(new_ref, pos, heading)
    held_lat = near_lat(held, pos, heading)
    if new_lat is None or held_lat is None:
        return _KEEP
    gap = float(new_lat) - float(held_lat)
    if abs(gap) <= float(jump_m) + 1e-12:
        return _KEEP
    if not _whole_lane_flip(jump_m, max_jump_m):
        return _RELEASE                     # small flip: releasing is safe
    step = min(abs(gap) - float(jump_m), float(LANE_REF_RELEASE_MAX_M))
    return _shift_lateral(held, heading, math.copysign(step, gap))


def _shift_lateral(ref, heading: float, dlat: float) -> np.ndarray:
    """Translate a polyline ``dlat`` metres along the ego's left normal."""
    h = float(heading)
    shift = np.array([-math.sin(h), math.cos(h)]) * float(dlat)
    return np.asarray(ref, dtype=float) + shift


def _ramped_release(prev_ref, new_ref, pos, heading: float,
                    prev_hold_t: float, jump_m: float,
                    max_jump_m=None):
    """Walk a HELD reference toward the observation instead of teleporting.

    Reached only when the hold window has expired: the new reference is a
    real change and IS accepted, but one frame must not publish the whole
    step.  ``s36_live_r1`` released 1.899 m (i=45) and 1.098 m (i=70) in
    single frames after holding the full 2.0 s; at 5 m/s with 0.15 rad of
    authority the controller cannot absorb that, swings over the lane and
    brakes.

    The step is a lateral shift of the re-anchored previous polyline, at
    most ``LANE_REF_RELEASE_MAX_M`` per tick.  A re-anchor amplification
    releases the hold only when the jump is small; a whole-lane flip
    (``_whole_lane_flip``) keeps the hold and climbs one bounded step per
    tick, because releasing IT is the teleport this function prevents.
    See ``_held_geometry`` for the measured s37 r1 geometry.
    """
    held = _reanchor_at_ego(prev_ref, pos, heading)
    new_lat = near_lat(new_ref, pos, heading)
    held_lat = None if held is None else near_lat(held, pos, heading)
    if held_lat is None or new_lat is None:
        return new_ref, 0.0
    gap = float(new_lat) - float(held_lat)
    jump = float(jump_m) + 1e-12
    if (abs(gap) > jump and not _whole_lane_flip(jump_m, max_jump_m)) \
            or float(LANE_REF_RELEASE_MAX_M) >= abs(gap):
        return new_ref, 0.0
    step = float(LANE_REF_RELEASE_MAX_M)
    return _shift_lateral(held, heading, math.copysign(step, gap)), \
        float(prev_hold_t)


def _whole_lane_flip(jump_m, max_jump_m=None) -> bool:
    """Whether the jump is too big to release in one frame.

    ``max_jump_m`` mirrors ``limit_reference_slew``'s override: the
    threshold is "this call's hold window plus one bounded release step",
    not the module defaults, so a caller that tightens (or widens) the
    slew limit cannot end up classifying against a bound it is not using.
    """
    base = float(LANE_REF_SLEW_MAX_M if max_jump_m is None
                 else max_jump_m)
    return float(jump_m) > (base + float(LANE_REF_RELEASE_MAX_M))


def limit_reference_slew(prev, prev_hold_t: float, new, now: float,
                         pos, heading: float,
                         max_jump_m: float = LANE_REF_SLEW_MAX_M,
                         hold_max_s: float = LANE_REF_SLEW_HOLD_MAX_S
                         ) -> tuple[np.ndarray | None, float]:
    """Return ``(reference_to_publish, hold_started_at)``.

    ``prev`` is the previously published reference, ``prev_hold_t`` when
    its hold started.  A new reference that disagrees with it by more than
    ``max_jump_m`` at the current pose keeps ``prev`` until ``hold_max_s``
    elapses, after which the new one is a real change and is accepted.  A
    held ``prev`` is re-anchored at the ego (see ``_held_geometry``): the
    hold decision is unchanged, only the published GEOMETRY moves.  Expiry
    does NOT hand the whole step over in one frame: see ``_ramped_release``.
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
    gap = abs(jump[0] - jump[1])
    if gap <= float(max_jump_m):
        return new_ref, 0.0
    if not prev_hold_t or (float(now) - float(prev_hold_t)) <= float(hold_max_s):
        return _held_geometry(prev_ref, new_ref, pos, heading,
                              prev_hold_t or now, jump_m=gap,
                              max_jump_m=max_jump_m)
    return _ramped_release(prev_ref, new_ref, pos, heading, prev_hold_t,
                           jump_m=gap, max_jump_m=max_jump_m)


