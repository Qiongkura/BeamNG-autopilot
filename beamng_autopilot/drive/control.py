"""Target-speed and final-pedal primitives for the drive loop.

Extracted verbatim from ``fsd_drive.py`` on 2026-11-11.  Both are pure:
they map a requested speed / pedal pair onto the values actually sent,
without reading the session.
"""

from __future__ import annotations

import math


def final_target_speed(reference: float, plan_speed: float,
                       hard_cap: float, *, force_stop: bool = False
                       ) -> float:
    """The last word of the speed chain: never above the hard cap.

    Plan P2.3.  ``hard_cap`` is the value the safety monitor and the
    emergency branches already agreed on (``target`` in the drive loop,
    which is ``min(verd.target_speed, plan_speed, args.speed)`` and then
    lowered further).  Everything downstream of it - the longitudinal
    planner, the ramp, the corner governor - shapes how the car GETS to a
    speed.  None of them may choose a higher one.

    The long-planner branch used to clamp only against ``plan_speed``, so
    a comfort-shaped reference above a monitor-imposed cap was published
    as the target.  That is the "hard constraint raised by a later
    branch" shape: the monitor said 3.3 m/s and the shaper was free to
    answer 6.0 because the plan allowed it.

    ``force_stop`` bypasses shaping entirely, as the loop already does.
    """
    if force_stop:
        return 0.0
    try:
        hi = float(hard_cap)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(hi):
        return 0.0
    for value in (reference, plan_speed):
        try:
            candidate = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(candidate):
            hi = min(hi, candidate)
    return hi


def open_loop_yaw_cap_mps(steer_mag: float, work_s: float, *,
                          period_s: float, dpsi_max_deg: float = 6.0,
                          yaw_gain: float = 12.87) -> float:
    """Speed ceiling for a frame whose work outlasted the control period.

    While a frame computes, the car executes the previous command.  If
    the work takes longer than ``period_s`` no sub-step runs, so that
    command - in a launch frame, the throttle and the large steering of
    the frame before - stays in force for the whole frame.  The yaw it
    builds is about ``dpsi = v * steer * k * work_s``, hence

        v_cap = dpsi_max_deg / (yaw_gain * steer_mag * work_s)

    ``steer_mag``: magnitude of the steering in force in the frame;
    ``work_s``: the frame's work time, start to send.  Returns ``inf``
    (the caller's ``min`` is then a no-op) unless the frame overran its
    period with the wheel turned; it never raises a target.  The cap
    bounds the speed a LATER frame holds - it cannot undo the yaw an
    overrunning frame has already built up.
    """
    vals = (steer_mag, work_s, period_s, dpsi_max_deg, yaw_gain)
    try:
        steer_mag, work_s, period_s, dpsi_max_deg, yaw_gain = (
            float(x) for x in vals)
    except (TypeError, ValueError):
        return float("inf")
    if not all(math.isfinite(x) for x in (steer_mag, work_s, period_s)):
        return float("inf")
    if work_s <= period_s or steer_mag <= 1e-3:
        return float("inf")
    if not (math.isfinite(dpsi_max_deg) and dpsi_max_deg > 0.0
            and math.isfinite(yaw_gain) and yaw_gain > 0.0):
        return float("inf")
    return dpsi_max_deg / (yaw_gain * steer_mag * work_s)


def _final_stop_controls(throttle: float, brake: float, steering: float,
                         parkingbrake: float, *, stop: bool, speed: float
                         ) -> tuple[float, float, float, float]:
    """Reassert hard stops after recovery overrides and pedal shaping."""
    if stop:
        return 0.0, 1.0, 0.0, (1.0 if speed < 0.6 else parkingbrake)
    return throttle, brake, steering, parkingbrake
