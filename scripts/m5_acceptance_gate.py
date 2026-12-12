"""One command that decides whether a run PASSES the acceptance gates.

The stage-37 report (docs/T16_STAGE37_LIVE_20261202.md §6/§7) records six
gates that were applied by hand, and the s38 r1 sentinel showed why that
is not enough: **all six passed while the car drove 2.93 m laterally
across its lane and onto the grass**.  Two of the gates were blind by
construction:

* ``road_off`` is PERCEPTION-derived and reads 0.0 whenever no boundary
  is published - i.e. exactly the degraded frames the gate was meant to
  catch;
* nothing checked whether a segmentation model was loaded at all, so a
  classic-CV-only run (no road evidence, ``road_mask_valid=False``) could
  be scored as a model result (docs/T16_SEG_DEPLOY_AUDIT_20261201.md).

This script re-derives every gate from the run JSON + its session sidecar
so the verdict is reproducible, and adds the two measurements that were
missing: ``segmentation.loaded`` and ``max(edge_over)``.  ``edge_over`` is
map-truth geometry and cannot be zero-by-absence, so it is the one gate
that would have caught s38 r1.

Usage::

    .venv\\Scripts\\python.exe scripts\\m5_acceptance_gate.py \\
        logs/experiments/s38_live_r1.json [--min-distance-m 60]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: An excursion past the map's own pavement edge counts as off-road.
#: Mirrors beamng_autopilot.eval.EDGE_OVER_M so there is one definition.
EDGE_OVER_M = 0.10


def _load(path: Path):
    hist = json.loads(path.read_text(encoding="utf-8"))
    side = Path(str(path) + ".session.json")
    session = (json.loads(side.read_text(encoding="utf-8"))
               if side.exists() else None)
    return hist, session


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _max_field(hist, name):
    """Max only when every frame carries a numeric value.

    Partial coverage is UNKNOWN, not the max of whichever frames happened
    to have the column: a run that stopped writing ``edge_over`` halfway
    through must not pass on the early frames.
    """
    if not hist:
        return None
    vals = [row.get(name) for row in hist]
    if any(not _num(v) for v in vals):
        return None
    return max(float(v) for v in vals)


def _count_true(hist, name) -> int | None:
    """Count true frames; None when the column is absent or partial."""
    if not hist:
        return None
    vals = [row.get(name) for row in hist]
    if any(not _num(v) for v in vals):
        return None
    return sum(1 for v in vals if bool(v))


def _travelled_m(hist) -> float | None:
    """Distance driven, integrated from consecutive ``pos`` samples.

    The telemetry carries no odometer column, and the straight-line
    start-to-end displacement is NOT the distance travelled on a curved
    road (it under-reports).  Returns None when there are fewer than two
    usable positions - a run whose distance cannot be measured FAILS the
    gate rather than passing with an assumed value.
    """
    pts = []
    for row in hist:
        p = row.get("pos")
        if (isinstance(p, (list, tuple)) and len(p) >= 2
                and _num(p[0]) and _num(p[1])):
            pts.append((float(p[0]), float(p[1])))
    if len(pts) < 2:
        return None
    total = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        total += ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    return round(total, 2)


def gate_report(hist, session, *, min_distance_m: float = 60.0,
                edge_over_m: float = EDGE_OVER_M) -> dict:
    """Compute every acceptance gate.  ``None`` = could not be measured.

    A gate that cannot be measured is reported as ``None`` and FAILS: an
    unverified claim is not a pass.  This is the whole point of the
    rewrite - the old table printed 0 for unmeasured frames.
    """
    gates: dict = {}

    def add(name, value, ok, note=""):
        gates[name] = {"value": value, "pass": ok, "note": note}

    # 1) damage
    dmg = _max_field(hist, "damage_total")
    add("damage_total", dmg, dmg is not None and float(dmg) == 0.0,
        "no damage" if dmg is not None else "column missing")

    # 2) perception off-road (kept, but explicitly NOT sufficient: it is
    #    0 by absence when no boundary is published).
    ro = _max_field(hist, "road_off")
    add("road_off", ro, ro is not None and float(ro) == 0.0,
        "perception-derived; blind without a boundary")

    # 3) body across a perceived boundary.  The column can be absent or
    #    partial: that is UNKNOWN and fails, not "zero crossings".
    bc_l = _count_true(hist, "body_cross_l")
    bc_r = _count_true(hist, "body_cross_r")
    bc = (None if bc_l is None or bc_r is None else bc_l + bc_r)
    add("body_cross", bc, bc == 0,
        "published boundary crossed"
        if bc is not None else "column missing/partial -> UNKNOWN")

    # 4) body across PAINT.  Same missing-column rule.
    pc = _count_true(hist, "painted_body_cross")
    add("painted_cross", pc, pc == 0,
        "painted line crossed" if pc is not None
        else "column missing/partial -> UNKNOWN")

    # 5) reference side stability.  The stage-37 ordinance says "no
    #    geometry jump beyond LANE_REF_SLEW_MAX_M inside a
    #    limit_reference_slew window".  The only per-frame lateral the
    #    telemetry carries is ``ref_lat_m``, and that is
    #    ``near_reference_lat``: a CAR-FRAME mean over whichever reference
    #    points are currently within NEAR_WINDOW_M.  Normal forward motion
    #    swaps which points are in that window and any heading change
    #    rotates the frame, so consecutive-frame differences of it are NOT
    #    a geometry jump - measuring one that way reports the car turning.
    #    The quantity with the intended meaning is the reference flipping
    #    to the other side of the ego, which ``stability.py`` tracks
    #    explicitly (``ref_flip`` / ``ref_side_flips``).
    flips = _count_true(hist, "ref_flip")
    worst_flips = _max_field(hist, "ref_side_flips")
    add("ref_side_flips", flips, flips == 0,
        ("reference flipped to the other side of the ego"
         + (f" (cumulative max {worst_flips})"
            if worst_flips is not None else ""))
        if flips is not None else "column missing/partial -> UNKNOWN")

    # 6) distance
    dist = _travelled_m(hist)
    add("distance_m", dist,
        dist is not None and float(dist) >= float(min_distance_m),
        f">= {min_distance_m} m (path length from pos)")

    # 7) NEW: did a segmentation model actually load?
    seg = (session or {}).get("segmentation") or {}
    loaded = seg.get("loaded")
    add("segmentation_loaded", loaded, loaded is True,
        f"kind={seg.get('kind')} "
        f"reason={seg.get('reason') or seg.get('path') or '-'}")

    # 8) NEW: map-truth lateral excursion.  Cannot be zero by absence:
    #    when the run carries no map geometry this is None -> FAIL.
    eo = _max_field(hist, "edge_over")
    add("max_edge_over_m", eo,
        eo is not None and float(eo) <= float(edge_over_m),
        f"<= {edge_over_m} m past the pavement edge")

    # 9) NEW: the same map-truth excursion for the BODY corners, not just
    #    the centre point.  Independent of the perception boundary columns
    #    above; absence is UNKNOWN.
    beo = _max_field(hist, "body_edge_over")
    add("max_body_edge_over_m", beo,
        beo is not None and float(beo) <= float(edge_over_m),
        f"<= {edge_over_m} m past the pavement edge (body corners)"
        if beo is not None else "column missing/partial -> UNKNOWN")

    # 10) A run is not accepted merely because no exception was recorded.
    termination = (session or {}).get("termination")
    exit_code = (session or {}).get("exit_code")
    add("termination", termination, termination == "completed",
        "session reached the normal completed path")
    add("exit_code", exit_code,
        _num(exit_code) and int(exit_code) == 0,
        "controller exit code 0")

    # 11) One-controller evidence must be present in the sidecar.  A
    #     missing psutil / failed enumeration is "unknown" and fails.
    exc = (session or {}).get("exclusivity") or {}
    exc_status = exc.get("status")
    add("exclusivity", exc_status,
        exc.get("ok") is True and exc_status == "ok",
        f"status={exc_status or 'missing'} "
        f"others={len(exc.get('others') or [])} "
        f"{exc.get('reason') or ''}".strip())

    unknown = [name for name, g in gates.items() if g["value"] is None]
    passed = all(g["pass"] for g in gates.values())
    return {"pass": passed, "gates": gates, "unknown": unknown,
            "frames": len(hist), "termination": termination,
            "exit_code": exit_code}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("hist", nargs="+", help="m5_fsd_drive --out JSON")
    ap.add_argument("--min-distance-m", type=float, default=60.0)
    ap.add_argument("--edge-over-m", type=float, default=EDGE_OVER_M)
    ap.add_argument("--json", action="store_true", help="machine output")
    args = ap.parse_args(argv)

    rc = 0
    reports = {}
    for p in args.hist:
        path = Path(p)
        if not path.exists():
            print(f"[gate] MISSING {path}")
            rc = 2
            continue
        hist, session = _load(path)
        rep = gate_report(hist, session,
                          min_distance_m=args.min_distance_m,
                          edge_over_m=args.edge_over_m)
        reports[str(path)] = rep
        if not rep["pass"]:
            rc = max(rc, 1)

    if args.json:
        print(json.dumps(reports, ensure_ascii=False, indent=1))
        return rc

    for name, rep in reports.items():
        status = "PASS" if rep["pass"] else "FAIL"
        print(f"\n[gate] {status}  {name}")
        print(f"       frames={rep['frames']} "
              f"termination={rep['termination']} exit={rep['exit_code']}")
        for gate, g in rep["gates"].items():
            mark = "ok  " if g["pass"] else "FAIL"
            value = "?" if g["value"] is None else g["value"]
            print(f"       {mark} {gate:22s} {str(value):>8s}   {g['note']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
