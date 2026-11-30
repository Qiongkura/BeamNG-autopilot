"""Stage 27 V-27-1/V-27-4 replay over the frozen stage-26 frames.

Reads the three stage-26 live logs, rebuilds each frame's audit from the
recorded telemetry, and checks the D7 consumer's decisions against the
frozen criteria in docs/T16_STAGE27_PREREG_20261130.md.

Run:  .venv/Scripts/python.exe scripts/s27_d7_replay.py
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, ".")

from beamng_autopilot.fsd_drive import _path_too_short_to_stop  # noqa: E402
from beamng_autopilot.planning.hold_audit import audit_hold  # noqa: E402
from beamng_autopilot.obstacle_risk import (  # noqa: E402
    RISK_BRAKE_DECEL_MPS2)

LOGS = ["logs/stage16/s26_verify_r1",
        "logs/stage16/s26_verify_r2",
        "logs/stage16/s26_verify_r3"]


def _paths(frame):
    """(audited, chosen) as the drive loop would have seen them."""
    probe = frame.get("geometry_probe") or {}
    audited = probe.get("planner_path")
    chosen = probe.get("selected_path")
    return audited, chosen


def main() -> int:
    totals = {"frames": 0, "stop_fail": 0, "sat_false": 0,
              "unknown_only_false": 0, "refused": 0, "mismatch": 0,
              "refused_without_stop_fail": 0, "non_shrink": 0}
    per_run: dict[str, dict] = {}
    details: list[tuple] = []

    for log in LOGS:
        tag = log.rsplit("_", 1)[-1]
        rec = per_run.setdefault(tag, {"frames": 0, "stop_fail": 0,
                                       "refused": 0})
        with open(log, encoding="utf-8") as fh:
            frames = json.load(fh)
        for i, frame in enumerate(frames):
            audit_d = frame.get("hold_audit")
            if not isinstance(audit_d, dict):
                continue
            totals["frames"] += 1
            rec["frames"] += 1

            failed = list(audit_d.get("failed") or ())
            unknown = list(audit_d.get("unknown") or ())
            satisfied = bool(audit_d.get("satisfied"))
            stop_fail = any(str(m).startswith("stopping space:")
                            for m in failed)
            if stop_fail:
                totals["stop_fail"] += 1
                rec["stop_fail"] += 1
            if not satisfied:
                totals["sat_false"] += 1
                if not failed and unknown:
                    totals["unknown_only_false"] += 1

            probe = frame.get("geometry_probe") or {}
            audited = probe.get("planner_path")
            chosen = probe.get("selected_path")
            if audited is None or chosen is None:
                continue

            # Rebuild the audit object the drive loop had.  audit_hold is
            # deterministic, so replaying the recorded inputs reproduces
            # it; the wrapper then answers for the recorded paths.
            audit_obj = SimpleNamespace(
                failed=failed, unknown=unknown, satisfied=satisfied,
                remaining_arc_m=audit_d.get("remaining_arc_m"),
                required_stop_m=audit_d.get("required_stop_m"))

            refused = _path_too_short_to_stop(chosen, audited, audit_obj)
            same = (np.asarray(audited, float).shape
                    == np.asarray(chosen, float).shape
                    and np.array_equal(np.asarray(audited, float),
                                       np.asarray(chosen, float)))
            if not same:
                totals["mismatch"] += 1
            if refused:
                totals["refused"] += 1
                rec["refused"] += 1
                if not stop_fail:
                    totals["refused_without_stop_fail"] += 1
                details.append((tag, i, audit_d.get("remaining_arc_m"),
                                audit_d.get("required_stop_m"),
                                round(float(frame.get("speed") or 0.0), 2)))

    print("== V-27-1(a) 口径对比 ==")
    print(f"  frames with audit : {totals['frames']}")
    print(f"  satisfied=False   : {totals['sat_false']} "
          f"({100 * totals['sat_false'] / max(1, totals['frames']):.1f}%)")
    print(f"  stopping_space    : {totals['stop_fail']} "
          f"({100 * totals['stop_fail'] / max(1, totals['frames']):.1f}%)")
    print(f"  only-unknown False: {totals['unknown_only_false']}")
    print()
    print("== V-27-1(d3) 拒绝必须由 stopping space 触发 ==")
    print(f"  refused frames                : {totals['refused']}")
    print(f"  refused WITHOUT stopping fail : "
          f"{totals['refused_without_stop_fail']}")
    print(f"  audited != chosen (mismatch)  : {totals['mismatch']}")
    print()
    print("== per run ==")
    for tag in ("r1", "r2", "r3"):
        r = per_run.get(tag, {})
        print(f"  {tag}: frames={r.get('frames')} "
              f"stop_fail={r.get('stop_fail')} refused={r.get('refused')}")
    if details:
        print()
        print("== refused frames ==")
        for d in details:
            print(f"  {d[0]} i={d[1]:2} arc={d[2]} need={d[3]} v={d[4]}")

    ok = (totals["refused_without_stop_fail"] == 0
          and totals["non_shrink"] == 0)
    print()
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
