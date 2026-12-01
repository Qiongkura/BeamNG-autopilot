"""Longitudinal target composition (plan phase D4), opt-in and reversible.

The plan lists what the longitudinal plan must consider together - road
curvature, lateral acceleration, obstacle TTC, road-boundary confidence,
lane-marking confidence - plus the shape of the resulting speed: bounded
acceleration AND bounded jerk, so the speed profile is as driveable as
the steering one.

Pieces of that already exist and are NOT re-implemented here: the
curvature profile and its look-ahead brake band live in
``planning.speed_profile`` (this module reuses its ``COMFORT_LAT``
constant), the obstacle TTC bound lives in ``obstacle_risk`` (reused via
``ttc_speed_cap``), and the per-tick target intersection (monitor cap,
plan, cruise) stays in the drive loop.  What was missing is the layer
that composes them and shapes the result:

* ``compose()`` - pure: the tightest of the plan / curvature / obstacle
  caps, scaled DOWN by a perception-confidence factor (never up: low
  confidence is a reason to go slower, never faster);
* ``update()`` - stateful: moves a reference speed toward that target
  with bounded acceleration, bounded deceleration and a bounded JERK
  (the rate at which the acceleration itself may change), so the pedal
  demand ramps instead of stepping.

Unknown inputs are treated as UNRESTRICTING, not as untrusted: a missing
radius, gap or confidence means "no evidence to slow for", because
inventing a penalty for absent data would park the car on every frame
that lacks a lane envelope.  Nothing here reads a map, a route or an
offset constant.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from beamng_autopilot.obstacle_risk import (
    RISK_BRAKE_DECEL_MPS2, ttc_speed_cap)
from beamng_autopilot.planning.speed_profile import COMFORT_LAT

LONG_MAX_ACCEL_MPS2 = 1.2
LONG_MAX_DECEL_MPS2 = 3.0
# The rate at which the acceleration may change (m/s^3).  The plan asks
# for a longitudinal jerk bound; 2.5 reaches full braking in ~1.2 s, which
# is the "ramp the pedal, don't step it" behaviour the comfort metrics
# measure.
LONG_MAX_JERK_MPS3 = 2.5
# Response time of the reference toward its target (a first-order pull).
LONG_RESPONSE_TAU_S = 0.6
# Speed scale at ZERO confidence (low confidence slows, it never stops on
# its own - the safety monitor owns stopping).
LONG_CONFIDENCE_FLOOR = 0.6

# Horizon speed cap (stage 28, D8): the latency and extra margin are the
# SAME numbers the hold audit charges in ``stopping_margin_m``.  They live
# here as defaults rather than being re-declared so the two cannot drift:
# the audit decides "is there room to stop at THE CURRENT speed", this cap
# decides "what is the highest speed that still has room".  One formula,
# inverted - see ``horizon_speed_cap``.
HORIZON_LATENCY_S = 0.35
HORIZON_EXTRA_MARGIN_M = 0.5

# --- lateral-error speed cap (stage 33) ------------------------------------
# The three curvature mechanisms already in the stack (the route profile,
# the ``+gov`` hairpin cap and the BEV ``perception_curve_speed``) all take
# their input from ROAD GEOMETRY.  Measured on s32 live runs, the two
# high-speed departures had nothing wrong with the road: the route's own
# curvature was a gentle R=24-32 m bend, which ``sqrt(1.3*R)`` correctly
# answers with 5.6-6.4 m/s.  What failed was that the lateral reference
# moved 1.0-1.2 m per control tick at 5.7-6.5 m/s, and the car needs
# ``v^2 / COMFORT_LAT`` metres of radius to absorb that:
#
#   run        |ref_lat| after  v (m/s)  R needed = v^2/2.0   executable
#   r1 i=15    1.408 m         6.02      18.1 m              no (8.8 m)
#   r2 i=12    1.013 m         5.67      16.1 m              no
#   r2 i=13    2.111 m         6.54      21.4 m              no
#   r3 i=8     0.808 m         2.44       3.0 m              YES
#
# r3 had the highest per-tick lateral rate of the four (2.53 m/s) and did
# NOT depart, because it was slow enough that the available steering could
# still absorb it.  So the quantity that predicts a departure is not the
# curvature ahead and not the error alone - it is the error the car has to
# recover WITHIN ONE TICK, against the speed it is carrying.
#
# The cap is derived from a first-order lateral-recovery model: closing a
# lateral error at rate ``e_dot`` while travelling at ``v`` needs a lateral
# acceleration of roughly ``2 * e_dot * v / T`` to complete in ``T``
# seconds, and the tyres can only supply ``LAT_ERR_RECOVER_LAT_MPS2``.
# Inverting gives the speed at which the correction is still executable.
# Everything is a pure function of measured perception quantities; nothing
# here reads a map, a route or a fixed offset.
LAT_ERR_DEADBAND_M = 0.45
LAT_ERR_RECOVER_T_S = 1.5
LAT_ERR_RECOVER_LAT_MPS2 = 2.0
# Below this the cap is not worth engaging: it is the speed at which the
# documented 0.55 steering authority (an ~8.8 m radius) can still hold
# ``LAT_ERR_RECOVER_LAT_MPS2``.
LAT_ERR_MIN_CAP_MPS = 1.5
# Hard ceiling on how much the cap may remove in one tick, so a single
# mis-measured lateral sample cannot command a full brake.
LAT_ERR_MAX_REMOVAL_MPS = 3.0


@dataclass(frozen=True)
class LatErr:
    """One measurement of the lateral error, as perception delivers it.

    Grouped because the three travel together: a caller that knows the
    error knows its sign and its rate, and a caller that does not must
    pass ``None`` for all of them (``lateral_error_speed_cap`` treats any
    missing piece as UNRESTRICTING).
    """

    err_m: float | None = None
    rate_mps: float | None = None
    speed_mps: float | None = None


@dataclass(frozen=True)
class LatErrTuning:
    """The lateral cap's five bounds, grouped so the call site stays short.

    Defaults are the module constants above.  A test or an A/B run can
    substitute one field without restating the other four.
    """

    deadband_m: float = LAT_ERR_DEADBAND_M
    recover_t_s: float = LAT_ERR_RECOVER_T_S
    recover_lat_mps2: float = LAT_ERR_RECOVER_LAT_MPS2
    min_cap_mps: float = LAT_ERR_MIN_CAP_MPS
    max_removal_mps: float = LAT_ERR_MAX_REMOVAL_MPS


def _lat_cap_inputs(lat_err_m, lat_rate_mps, deadband_m, recover_t_s,
                    recover_lat_mps2, min_cap_mps, max_removal_mps) -> tuple | None:
    """Sanitise the lateral cap's inputs; ``None`` when they are unusable.

    ``lat_err_m`` is required (no error measured = no cap).  The rate is
    optional: a caller with only a magnitude still gets the magnitude term.
    Every scalar must be finite; a broken one is treated as absent rather
    than as zero (zero would silently disable a bound).
    """
    if lat_err_m is None:
        return None
    try:
        err = abs(float(lat_err_m))
        deadband = max(0.0, float(deadband_m))
        horizon = max(1e-3, float(recover_t_s))
        lat_acc = max(1e-3, float(recover_lat_mps2))
        floor = max(0.0, float(min_cap_mps))
        removal = max(0.0, float(max_removal_mps))
    except (TypeError, ValueError):
        return None
    if not all(map(math.isfinite,
                   (err, deadband, horizon, lat_acc, floor, removal))):
        return None
    rate = None
    if lat_rate_mps is not None:
        try:
            rate = abs(float(lat_rate_mps))
        except (TypeError, ValueError):
            rate = None
        if rate is not None and not math.isfinite(rate):
            rate = None
    return err, rate, deadband, horizon, lat_acc, floor, removal


def _lat_cap_clamp(cap: float, speed_mps, floor: float,
                   removal: float) -> float:
    """Keep a proposed lateral cap inside the two bounds that matter.

    ``cap`` is a CEILING on the speed at which the measured lateral error
    can still be absorbed; it is not a command and it is not a verdict.
    Two bounds, in this order: never more than ``removal`` below the
    current speed (one bad lateral sample must not command a full brake),
    and never below ``floor`` (a lateral nudge should not crawl the car to
    a standstill).

    Two further clamps used to sit here - ``cap = min(cap, v)`` and
    ``min(floor, v)`` - on the reading that "a cap which raises the speed
    is not a cap".  That duty belongs to the CALLER (``compose`` takes
    ``plan_speed`` and ``min()``s it in as its own term; the drive loop
    takes the final ``min()`` over every source), and repeating it here
    destroyed the ceiling: for any ``v <= floor`` the two clamps pinned
    the result to ``v``, so a stopped car with a 0.94 m lateral error
    published a 0.001 m/s cap where the physical model says 9.2 m/s, and
    the ``min()`` downstream read it as "may not accelerate this frame".
    Measured on the three s35 runs: 36/37/45 of the frames that carried
    a cap had ``cap == speed``, and the drive loop's target was pinned by
    it on 29/34/36 frames.

    Removing them makes this term mean the same thing as ``curvature``
    (``sqrt(a_lat * R)``), ``ttc_speed_cap`` and ``horizon_speed_cap``: the
    highest speed the CURRENT geometry allows, regardless of what the car
    happens to be doing.  ``max_removal_mps`` still protects a high-speed
    single-frame jump downward, and ``min_cap_mps`` still stops a lateral
    correction from becoming a stop.
    """
    v = None
    if speed_mps is not None:
        try:
            v = float(speed_mps)
        except (TypeError, ValueError):
            v = None
        if v is not None and not (math.isfinite(v) and v >= 0.0):
            v = None
    if v is None:
        return float(max(cap, floor))
    cap = max(cap, v - removal)
    return float(max(cap, floor))


def _lat_cap_need(err: float, rate: float | None, deadband: float,
                  horizon: float) -> float | None:
    """Lateral speed (m/s) the car must generate, or ``None`` if none.

    ``None`` covers both "inside the deadband and not sliding outwards" and
    "the computed need is zero": in either case there is nothing to absorb,
    so the caller must not invent a cap.
    """
    excess = err - deadband
    if excess <= 0.0 and (rate is None or rate <= deadband / horizon):
        return None
    need_mps = max(0.0, excess) / horizon
    if rate is not None:
        need_mps = max(need_mps, rate / 2.0)
    return need_mps if need_mps > 0.0 else None


def _lat_cap_value(inputs: tuple, speed_mps) -> float | None:
    """Turn sanitised inputs into a cap, or ``None`` when nothing is owed.

    Kept separate from :func:`lateral_error_speed_cap` so the public entry
    point reads as "sanitise, then compute" instead of one long block.
    """
    err, rate, deadband, horizon, lat_acc, floor, removal = inputs
    need_mps = _lat_cap_need(err, rate, deadband, horizon)
    if need_mps is None:
        return None
    # ``v * need / horizon`` is the lateral acceleration demanded at speed
    # ``v``; solve for the ``v`` that spends exactly ``lat_acc``.
    return _lat_cap_clamp(lat_acc * horizon / need_mps, speed_mps,
                          floor, removal)


def _lat_cap_or_inf(lat: "LatErr | None") -> float:
    """The lateral term for ``compose``: the cap, or ``inf`` when unmeasured."""
    if lat is None:
        return float("inf")
    cap = lateral_error_speed_cap(lat.err_m, lat_rate_mps=lat.rate_mps,
                                  speed_mps=lat.speed_mps)
    return float("inf") if cap is None else float(cap)


def _lat_cap_tuple(lat: "LatErr | None") -> tuple:
    """Unpack ``LatErr`` for the internal helpers (``None`` stays ``None``)."""
    if lat is None:
        return (None, None, None)
    return (lat.err_m, lat.rate_mps, lat.speed_mps)


def lateral_error_speed_cap(lat_err_m: float | None, *,
                            lat_rate_mps: float | None = None,
                            speed_mps: float | None = None,
                            tuning: "LatErrTuning | None" = None
                            ) -> float | None:
    """Highest speed at which the current lateral error can still be absorbed.

    Stage 33.  ``lat_err_m`` is the measured distance from the ego lane
    centre (``ref_lat_m`` / ``lane_dev_m``), ``lat_rate_mps`` its rate of
    change and ``speed_mps`` the speed the cap is measured against.  Both
    the error MAGNITUDE and its RATE cost lateral acceleration; the tighter
    of the two inversions wins (see the ``LAT_ERR_*`` block above for the
    four live measurements behind the constants).

    ``None`` means UNRESTRICTING: no measured error, an error inside the
    deadband, or unusable inputs.  A frame with no lane read is not
    evidence to slow.  The result is a CEILING - the highest speed the
    measured error can still be absorbed at - and it may sit ABOVE
    ``speed_mps`` when the car happens to be going slower than the
    geometry forbids.  It never falls more than ``max_removal_mps`` below
    ``speed_mps`` and never below ``min_cap_mps``; this proposes a cap -
    the caller owns the minimum, the safety monitor still owns stopping.

    It used to be clamped to ``speed_mps`` as well, on the reading that a
    cap which raises the speed is not a cap.  That duty already belongs to
    ``compose`` (which takes ``plan_speed`` as its own term) and to the
    drive loop's final ``min()``; repeating it here pinned the value to
    the current speed for every ``speed_mps <= min_cap_mps`` and turned
    the term into "may not accelerate this frame" - see
    :func:`_lat_cap_clamp`.
    """
    if lat_err_m is None:
        return None
    tune = tuning if tuning is not None else LatErrTuning()
    inputs = _lat_cap_inputs(lat_err_m, lat_rate_mps, tune.deadband_m,
                             tune.recover_t_s, tune.recover_lat_mps2,
                             tune.min_cap_mps, tune.max_removal_mps)
    if inputs is None:
        return None
    return _lat_cap_value(inputs, speed_mps)


def horizon_speed_cap(remaining_arc_m: float | None, *,
                      latency_s: float = HORIZON_LATENCY_S,
                      a_min_mps2: float | None = None,
                      extra_margin_m: float = HORIZON_EXTRA_MARGIN_M
                      ) -> float | None:
    """Highest speed whose stopping margin still fits ``remaining_arc_m``.

    Exact inverse of :func:`obstacle_risk.stopping_margin_m` (``v*lat +
    v^2/(2a) + extra``): ``v = -a*lat + sqrt((a*lat)^2 + 2*a*room)`` where
    ``room = max(0, arc - extra)``.  Stage 28 D8.  ``None`` = UNKNOWN, so
    callers must not invent a cap; ``arc <= extra`` gives 0.0 (stop).
    NOT ``ttc_speed_cap``: it omits the latency term and charges
    ``RISK_STOP_MARGIN_M`` instead (Antigravity 2026-11-30).
    """
    if remaining_arc_m is None:
        return None
    try:
        arc = float(remaining_arc_m)
        lat = float(latency_s)
        extra = max(0.0, float(extra_margin_m))
        a = (RISK_BRAKE_DECEL_MPS2 if a_min_mps2 is None
             else float(a_min_mps2))
    except (TypeError, ValueError):
        return None
    if not all(map(math.isfinite, (arc, lat, extra, a))) \
            or a <= 0.0 or lat < 0.0:
        return None
    room = arc - extra
    if room <= 0.0:
        return 0.0
    b = a * lat
    return float(-b + math.sqrt(b * b + 2.0 * a * room))


@dataclass
class LongitudinalTerms:
    """Every term of one longitudinal step (telemetry + tests)."""

    plan: float = 0.0
    curvature: float = float("inf")
    obstacle: float = float("inf")
    lateral: float = float("inf")
    confidence: float = 1.0
    target: float = 0.0
    reference: float = 0.0
    accel: float = 0.0
    jerk: float = 0.0

    def digest(self) -> dict:
        """JSON-safe summary (inf is reported as None)."""
        def _f(v: float):
            return (None if not math.isfinite(float(v))
                    else round(float(v), 3))
        return {
            "plan": _f(self.plan),
            "curve": _f(self.curvature),
            "obs": _f(self.obstacle),
            "lat": _f(self.lateral),
            "conf": round(float(self.confidence), 3),
            "target": _f(self.target),
            "ref": _f(self.reference),
            "accel": round(float(self.accel), 3),
            "jerk": round(float(self.jerk), 3),
        }


@dataclass
class LongitudinalPlanner:
    """Compose the longitudinal target, then shape the reference speed."""

    max_accel_mps2: float = LONG_MAX_ACCEL_MPS2
    max_decel_mps2: float = LONG_MAX_DECEL_MPS2
    max_jerk_mps3: float = LONG_MAX_JERK_MPS3
    tau_s: float = LONG_RESPONSE_TAU_S
    confidence_floor: float = LONG_CONFIDENCE_FLOOR
    comfort_lat_mps2: float = COMFORT_LAT
    accel: float = 0.0
    started: bool = False

    # ------------------------------------------------------------------
    def compose(self, *, plan_speed: float, radius_m: float | None = None,
                gap_m: float | None = None, ttc_s: float | None = None,
                road_conf: float | None = None,
                line_conf: float | None = None,
                lat: "LatErr | None" = None) -> LongitudinalTerms:
        """The tightest cap, scaled down by perception confidence."""
        terms = LongitudinalTerms(plan=max(0.0, float(plan_speed)))
        if radius_m is not None:
            r = float(radius_m)
            if math.isfinite(r) and r > 0.0:
                terms.curvature = math.sqrt(
                    max(0.0, float(self.comfort_lat_mps2)) * r)
        if gap_m is not None:
            gap = float(gap_m)
            closing = 0.0
            if ttc_s is not None and float(ttc_s) > 1e-6 and gap > 0.0:
                closing = gap / float(ttc_s)
            terms.obstacle = ttc_speed_cap(gap, closing)
        # Stage 33: the lateral error the car has to absorb THIS tick is a
        # speed limit of its own.  Unknown leaves the term at inf - absent
        # evidence never slows the car on its own.
        terms.lateral = _lat_cap_or_inf(lat)
        confs = [float(c) for c in (road_conf, line_conf) if c is not None]
        if confs:
            conf = float(np.clip(min(confs), 0.0, 1.0))
            terms.confidence = (self.confidence_floor
                                + (1.0 - self.confidence_floor) * conf)
        terms.target = (min(terms.plan, terms.curvature, terms.obstacle,
                            terms.lateral)
                        * terms.confidence)
        return terms

    # ------------------------------------------------------------------
    def update(self, *, speed_mps: float, dt: float, plan_speed: float,
               radius_m: float | None = None, gap_m: float | None = None,
               ttc_s: float | None = None, road_conf: float | None = None,
               line_conf: float | None = None, lat: "LatErr | None" = None
               ) -> LongitudinalTerms:
        """One limited step of the reference speed toward the target.

        Bounded by accel, decel and JERK; ``dt`` is sanitized so a bad
        period cannot emit NaN into a speed command.
        """
        terms = self.compose(plan_speed=plan_speed, radius_m=radius_m,
                             gap_m=gap_m, ttc_s=ttc_s, road_conf=road_conf,
                             line_conf=line_conf, lat=lat)
        dt = float(dt)
        if not np.isfinite(dt):
            dt = 0.05
        dt = float(np.clip(dt, 1e-3, 0.5))
        v = max(0.0, float(speed_mps))
        err = terms.target - v
        want_a = float(np.clip(err / max(1e-3, float(self.tau_s)),
                               -self.max_decel_mps2, self.max_accel_mps2))
        prev_a = float(self.accel) if self.started else 0.0
        max_da = self.max_jerk_mps3 * dt
        a = prev_a + float(np.clip(want_a - prev_a, -max_da, max_da))
        a = float(np.clip(a, -self.max_decel_mps2, self.max_accel_mps2))
        terms.accel = a
        terms.jerk = (a - prev_a) / dt
        # approach the target without overshooting it
        lo, hi = min(v, terms.target), max(v, terms.target)
        terms.reference = max(0.0, float(np.clip(v + a * dt, lo, hi)))
        self.accel = a
        self.started = True
        return terms

    def reset(self) -> None:
        self.accel = 0.0
        self.started = False
