"""Stage 28 V-28-2 replay over the frozen stage-26/27 frames.

Reads the three stage-26 live logs (219 frames) plus the stage-27 log
(73 frames), rebuilds each frame's horizon cap from the recorded
telemetry, and checks the frozen V-28-2 criteria in
docs/T16_STAGE28_PREREG_20261130.md.

This is a REPLAY of the recorded audits, not of the drive loop: it feeds
``audit.remaining_arc_m`` and the recorded ``plan_speed`` through the
same production functions the loop calls, so the arithmetic and the
provenance rule are the real ones.  It cannot simulate the closed-loop
effect of a capped target on vehicle speed - that is V-28-4's job.

Run:  .venv/Scripts/python.exe scripts/s28_horizon_replay.py
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

sys.path.insert(0, ".")

from beamng_autopilot.fsd_drive import (  # noqa: E402
    _horizon_cap, _horizon_target)
from beamng_autopilot.obstacle_risk import (  # noqa: E402
    RISK_BRAKE_DECEL_MPS2, stopping_margin_m)
from beamng_autopilot.planning.longitudinal import (  # noqa: E402
    HORIZON_EXTRA_MARGIN_M, HORIZON_LATENCY_S, horizon_speed_cap)

LOGS = [("s26_r1", "logs/stage16/s26_verify_r1"),
        ("s26_r2", "logs/stage16/s26_verify_r2"),
        ("s26_r3", "logs/stage16/s26_verify_r3"),
        ("s27_r1", "logs/stage16/s27_verify_r1")]


def _probe(frame):
    return frame.get("geometry_probe") or {}


def _paths(frame):
    """(chosen, audited) as the drive loop would have seen them."""
    probe = _probe(frame)
    return probe.get("selected_path"), probe.get("planner_path")


class _Audit:
    """The recorded audit, shaped like ``HoldAudit`` for the production
    functions (they only read ``remaining_arc_m`` and ``failed``)."""

    def __init__(self, d: dict):
        self.remaining_arc_m = d.get("remaining_arc_m")
        self.required_stop_m = d.get("required_stop_m")
        self.failed = list(d.get("failed") or ())
        self.unknown = list(d.get("unknown") or ())


def main() -> int:
    totals = {
        "frames": 0, "with_audit": 0,
        "capped": 0, "abstained": 0, "mismatch": 0, "no_path": 0,
        "non_shrink": 0,            # V-28-2(a)
        "raised": 0,                # cap > target (must never be applied)
        "c3_violations": 0,         # V-28-2(c3) inverse error > 1e-12
        "long_path_capped": 0,      # V-28-2(b): arc >= 20 and cap < 8
    }
    per_run: dict[str, dict] = {}
    rows: list[tuple] = []

    for tag, path in LOGS:
        rec = per_run.setdefault(tag, {"frames": 0, "capped": 0,
                                       "abstained": 0, "mismatch": 0,
                                       "no_path": 0, "c3_bad": 0})
        with open(path, encoding="utf-8") as fh:
            frames = json.load(fh)
        for i, frame in enumerate(frames):
            totals["frames"] += 1
            rec["frames"] += 1
            audit_d = frame.get("hold_audit")
            if not isinstance(audit_d, dict):
                continue
            totals["with_audit"] += 1
            audit = _Audit(audit_d)
            chosen, audited = _paths(frame)
            target = frame.get("plan_speed")
            if target is None or not math.isfinite(float(target)):
                continue

            meta: dict = {}
            got = _horizon_target(float(target), chosen, audited, audit, meta)

            # V-28-2(a): pure shrink, unconditionally.
            if float(got) > float(target) + 1e-12:
                totals["non_shrink"] += 1
                rows.append((tag, i, "NON_SHRINK", float(target), float(got)))

            cap = _horizon_cap(chosen, audited, audit, {})
            if cap is None:
                totals["abstained"] += 1
                rec["abstained"] += 1
                if chosen is None:
                    # No selected path: there is nothing to drive, so there
                    # is nothing to cap.  Abstaining is the ONLY correct
                    # answer - the no-feasible-candidate branch owns the
                    # stop.  This is not a provenance failure.
                    totals["no_path"] += 1
                    rec["no_path"] += 1
                elif audit.remaining_arc_m is not None:
                    # A real mismatch: a path was handed back, the audit
                    # describes a different polyline.
                    totals["mismatch"] += 1
                    rec["mismatch"] += 1
                continue

            totals["capped"] += 1
            rec["capped"] += 1
            if cap > float(target) + 1e-12:
                totals["raised"] += 1

            # V-28-2(c3): the cap must invert the audit's own formula.
            if audit.remaining_arc_m is not None:
                dist, _ = stopping_margin_m(
                    cap, latency_s=HORIZON_LATENCY_S,
                    a_min_mps2=RISK_BRAKE_DECEL_MPS2,
                    extra_m=HORIZON_EXTRA_MARGIN_M)
                if dist is None or not math.isfinite(float(dist)):
                    totals["c3_violations"] += 1
                    rec["c3_bad"] += 1
                elif float(audit.remaining_arc_m) > HORIZON_EXTRA_MARGIN_M:
                    rel = abs(dist - float(audit.remaining_arc_m)) \
                        / max(1e-9, abs(float(audit.remaining_arc_m)))
                    if rel > 1e-12:
                        totals["c3_violations"] += 1
                        rec["c3_bad"] += 1
                        rows.append((tag, i, "C3", float(audit.remaining_arc_m),
                                     round(rel, 12)))

            # V-28-2(b): a long path must not cap a cruise.
            if (audit.remaining_arc_m is not None
                    and float(audit.remaining_arc_m) >= 20.0 and cap < 8.0):
                totals["long_path_capped"] += 1

    print("=" * 72)
    print("V-28-2 replay: stage-26 (219) + stage-27 (73) frozen frames")
    print("=" * 72)
    print(f"frames read            {totals['frames']}")
    print(f"frames with an audit   {totals['with_audit']}")
    print(f"cap applied (shrink)   {totals['capped']}")
    print(f"cap abstained          {totals['abstained']}"
          f"   (no selected path: {totals['no_path']},"
          f" real provenance mismatch: {totals['mismatch']})")
    print("-" * 72)
    a_ok = totals["non_shrink"] == 0
    c3_ok = totals["c3_violations"] == 0
    b_ok = totals["long_path_capped"] == 0
    print(f"V-28-2(a) pure shrink      : "
          f"{'PASS' if a_ok else 'FAIL'}  "
          f"(raised above target: {totals['non_shrink']})")
    print(f"V-28-2(b) long path >=8m/s : "
          f"{'PASS' if b_ok else 'FAIL'}  "
          f"(arc>=20 capped below 8: {totals['long_path_capped']})")
    print(f"V-28-2(c3) exact inverse   : "
          f"{'PASS' if c3_ok else 'FAIL'}  "
          f"(rel_err > 1e-12: {totals['c3_violations']})")
    print("-" * 72)
    for tag, r in per_run.items():
        print(f"  {tag:8s} frames {r['frames']:3d}  capped {r['capped']:3d}  "
              f"abstained {r['abstained']:3d}  no_path {r['no_path']:3d}  "
              f"mismatch {r['mismatch']:3d}  c3_bad {r['c3_bad']:d}")
    if rows:
        print("-" * 72)
        print("first rows:")
        for r in rows[:10]:
            print("  ", r)

    # V-28-2(c1): the three r3 frames must cap BELOW plan_speed.
    print("-" * 72)
    with open("logs/stage16/s26_verify_r3", encoding="utf-8") as fh:
        r3 = json.load(fh)
    c1_ok = True
    for i in (25, 26, 27):
        fr = r3[i]
        cap = _horizon_cap(_probe(fr).get("selected_path"),
                           _probe(fr).get("planner_path"),
                           _Audit(fr["hold_audit"]), {})
        plan = float(fr["plan_speed"])
        ok = cap is not None and cap < plan
        c1_ok &= ok
        print(f"  V-28-2(c1) i={i}: plan_speed {plan:.2f}  cap "
              f"{cap if cap is None else round(cap, 3)}  "
              f"-> {'PASS' if ok else 'FAIL'}")
    print(f"V-28-2(c1) 3 frames early  : {'PASS' if c1_ok else 'FAIL'}")

    c2_ok = True
    fr = r3[28]
    cap = _horizon_cap(_probe(fr).get("selected_path"),
                       _probe(fr).get("planner_path"),
                       _Audit(fr["hold_audit"]), {})
    v = float(fr["speed"])
    c2_ok = cap is not None and cap < v
    print(f"  V-28-2(c2) i=28: v {v:.2f}  cap "
          f"{cap if cap is None else round(cap, 3)}  "
          f"-> {'PASS' if c2_ok else 'FAIL'}")
    print(f"V-28-2(c2) caps below v    : {'PASS' if c2_ok else 'FAIL'}")

    ok = a_ok and b_ok and c3_ok and c1_ok and c2_ok
    print("=" * 72)
    print(f"RESULT: {'ALL PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
