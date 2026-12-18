"""Provenance, freshness and verdict primitives for the drive loop.

Extracted verbatim from ``fsd_drive.py`` on 2026-11-11.  They turn sensor
timestamps, scheduler records and watchdog state into the values the
telemetry row and the shadow recorder publish.  No session state.
"""

from __future__ import annotations

import math


def _checked_age(value) -> float:
    """Reject an invalid modality before max() can hide it behind another one."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return math.inf
    try:
        return float(value) if value >= 0 and math.isfinite(value) else math.inf
    except OverflowError:
        return math.inf


def _perception_age_s(out, keys) -> float | None:
    """Oldest age (s) among the named freshness keys, or None if unknown.

    The forward-clearance layer is derived from FUSED perception, so its
    reading is only as fresh as the oldest modality that feeds it: a grid
    path clearance built from a 60 s old LiDAR sweep is not fresh
    clearance just because the BEV was rebuilt this tick.  ``None`` means
    the age is unknown - the clearance guard treats that as "no usable
    evidence", never as fresh.
    """
    fresh = (getattr(out, "meta", None) or {}).get("snapshot") or {}
    fresh = fresh.get("freshness") or {}
    ages = []
    for k in keys:
        v = _checked_age(fresh.get(k))
        if not math.isfinite(v):
            return None
        ages.append(v)
    return max(ages) if ages else None


def _sensor_snapshot_age(out) -> float:
    """Max age of road-driving modalities used by one FSD tick.

    The canonical snapshot also reports throttled optional heads (object /
    traffic / topology) and reusable range age.  Those remain visible in
    snapshot freshness telemetry, but they must not park a fresh semantic
    lane/BEV stack; range has its own reuse horizon in SafetyMonitor.
    """
    if out is None:
        return float("inf")
    snapshot = getattr(out, "snapshot", None)
    if snapshot is not None:
        # The canonical perception snapshot is the freshness contract.
        # Legacy tick fields remain only for stubs that predate it.
        if not bool(getattr(snapshot, "valid", False)):
            return float("inf")
        ages: list[float] = []
        heads = getattr(snapshot, "head_age_s", {}) or {}
        if heads:
            semantic_age = heads.get("semantic")
            if semantic_age is None:
                return float("inf")
            ages.append(_checked_age(semantic_age))
        if getattr(snapshot, "bev_age_s", None) is not None:
            ages.append(_checked_age(snapshot.bev_age_s))
        envelope = getattr(snapshot, "lane_envelope", None)
        if envelope is not None:
            lane_age = getattr(envelope, "age_s", None)
            if lane_age is None:
                return float("inf")
            ages.append(_checked_age(lane_age))
        if not ages:
            return 0.0
        age = max(ages)
        return age if math.isfinite(age) else float("inf")
    meta = getattr(out, "meta", {}) or {}
    raw_heads = meta.get("head_age_s", {}) or {}
    ages: list[float] = []
    if raw_heads:
        semantic_age = raw_heads.get("semantic")
        if semantic_age is None:
            return float("inf")
        ages.append(_checked_age(semantic_age))
    if meta.get("bev_age_s") is not None:
        ages.append(_checked_age(meta["bev_age_s"]))
    envelope = getattr(out, "lane_envelope", None)
    if envelope is not None:
        lane_age = getattr(envelope, "age_s", None)
        if lane_age is None:
            return float("inf")
        ages.append(_checked_age(lane_age))
    # A tick with no frame and no head outputs has no fresh camera evidence.
    if getattr(out, "frame", None) is None\
            and not getattr(out, "head_outputs", None):
        return float("inf")
    return max([0.0] + ages)


def consumed_from_head_sched(head_sched, cmd_t):
    """Per head: which result this command acted on (plan P1, consumer side).

    ``head_sched`` is what fsd_stack published this tick; ``cmd_t`` is when
    the command left.  The age recorded is the age AT COMMAND TIME - the one
    that actually mattered - not the age at publish time.

    This is what makes the two failure shapes visible instead of identical:

    * a head that published but never appears here -> published, not consumed;
    * a head whose ``result_seq`` here trails the published one -> the tick
      acted on an older version.

    Source age includes inference and publication latency.  Publication age
    is a separate measurement; neither is known without a published result.
    """
    def _age(start):
        try:
            elapsed = float(cmd_t) - float(start)
        except (TypeError, ValueError):
            return None
        return (round(elapsed, 3)
                if math.isfinite(elapsed) and elapsed >= 0.0 else None)

    out_: dict[str, dict] = {}
    for name, rec in (head_sched or {}).items():
        if not isinstance(rec, dict):
            continue
        published = (rec.get("result_seq") is not None
                     and rec.get("publish_t") is not None)
        publish_age = _age(rec.get("publish_t")) if published else None
        out_[name] = {
            "result_seq": rec.get("result_seq"),
            "source_seq": rec.get("source_seq"),
            "age_s": (_age(rec.get("source_t"))
                      if publish_age is not None else None),
            "publish_age_s": publish_age,
        }
    return out_


def vis_should_write(*, on_flag: bool, every: int, control_every: int,
                      frame: int, flagged: bool) -> str | None:
    """Which overlay frame (if any) this tick should render.

    ``"flag"`` for a tick that claims a crossing / off-pavement,
    ``"ctrl"`` for a control sample of unflagged ticks (so false negatives
    are checkable), ``"tick"`` for the fixed cadence, ``None`` for nothing.
    Extracted from the drive loop because the naming and the cadence rules
    are exactly what a truth-audit depends on - and they were wrong once:
    a filename index is not a telemetry row index.
    """
    if on_flag:
        if flagged:
            return "flag"
        if control_every > 0 and (frame % control_every) == 0:
            return "ctrl"
        return None
    if every > 0 and (frame % every) == 0:
        return "tick"
    return None


def substep_digest(requested_hz: float, interval_s, executed: int,
                   skip_reason: str = "") -> dict:
    """Nominal sub-step rate versus what actually ran (plan P3).

    ``FSD_CONTROL_SUBSTEP_HZ`` is a REQUEST, not an achievement.  The
    profile measures the achieved control interval at 0.666 s (1.5 Hz)
    against a nominal 15 Hz, so the two have to be reported separately or
    the log claims a control rate that never happened.
    """
    try:
        hz, interval = float(requested_hz), float(interval_s)
        if not (math.isfinite(hz) and hz >= 0.0
                and math.isfinite(interval) and interval >= 0.0):
            raise ValueError("invalid control interval")
        expected = int(round(hz * interval))
    except (TypeError, ValueError, OverflowError):
        return {"expected": None, "executed": int(executed),
                "shortfall": None, "skip_reason": skip_reason or None,
                "note": "interval not measured"}
    done = int(executed)
    return {"expected": expected, "executed": done,
            "shortfall": max(0, expected - done),
            "skip_reason": skip_reason or None}


def watchdog_verdict(now_t, last_cmd_t, max_gap_s: float) -> dict:
    """Has too long passed since the last command actually went out?

    The caller uses a monotonic clock and checks before EVERY send.  This
    detects a missed deadline when Python resumes; the game-side watchdog
    remains responsible for braking while Python is blocked.

    It returns a verdict, it does not brake: the caller owns the actuator.
    ``last_cmd_t`` None means nothing has been sent yet, not "on time".
    """
    try:
        gap = None if (now_t is None or last_cmd_t is None) else (
            float(now_t) - float(last_cmd_t))
    except (TypeError, ValueError):
        return {"action": "unknown", "gap_s": None, "due": False,
                "reason": "unreadable timestamps"}
    if gap is None:
        return {"action": "unknown", "gap_s": None, "due": False,
                "reason": "no command sent yet"}
    if gap < 0.0:
        return {"action": "unknown", "gap_s": gap, "due": False,
                "reason": "time went backwards"}
    try:
        bound = float(max_gap_s)
    except (TypeError, ValueError):
        bound = float("nan")
    if not math.isfinite(gap) or not math.isfinite(bound) or bound <= 0.0:
        return {"action": "unknown", "gap_s": None, "due": False,
                "reason": "invalid clock or deadline"}
    due = gap > bound
    return {"action": "brake" if due else "ok", "gap_s": round(gap, 3),
            "due": due,
            "reason": (f"no command for {gap:.3f}s > {bound:.3f}s"
                       if due else "")}


def build_fsd_shadow_provenance(
    *,
    runtime: str,
    map_name: str | None,
    vehicle: str | None,
    speed_arg: float,
    strict: bool,
    e2e_weights: str | None = None,
    bc_weights: str | None = None,
    dqn_weights: str | None = None,
    dqn_contract: str = "disabled",
    dqn_contract_warning: str | None = None,
) -> dict:
    """Episode provenance for ShadowRecorder.

    Map/vehicle must come from the live connector — never hardcode italy
    (multi-map experiments mislabeled every east_coast episode).
    """
    return {
        "source": "fsd_drive",
        "runtime": str(runtime),
        "map": str(map_name or "unknown"),
        "vehicle": str(vehicle or "unknown"),
        "speed_arg": float(speed_arg),
        "strict": bool(strict),
        "e2e_weights": e2e_weights,
        "bc_weights": bc_weights,
        "dqn_weights": dqn_weights,
        "dqn_contract": dqn_contract,
        "dqn_contract_warning": dqn_contract_warning,
    }
