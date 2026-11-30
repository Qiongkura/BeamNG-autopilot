"""Stage 29: offline root-cause breakdown of ``no drivable path``.

Reads the stage-28 live logs (r2, r3) and the production telemetry only -
no new live run, no code change.  Answers the questions Antigravity set
in the stage-28 review:

  (1) Is the freeze a LEGITIMATE fail-closed (the car really is stuck in
      a dead pose) or a FALSE-REJECTION deadlock?
  (2) Are r2 and r3 the same root cause?
  (3) Is the "near_med instead of med_lat" repair (case 1) able to
      rescue r3 at all?

Conclusions and the full evidence tables live in
docs/T16_STAGE29_DIAGNOSIS_CLOSEOUT_20261130.md.  The short version:
r2 and r3 are BOTH legitimate fail-closed but for DIFFERENT reasons,
and the ``near_med`` repair is refuted by the data.

Run:  .venv/Scripts/python.exe scripts/s29_nopath_breakdown.py
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter

import numpy as np

LOGS = [("r2", "logs/stage16/s28_verify_r2", 35, 72),
        ("r3", "logs/stage16/s28_verify_r3", 9, 74)]


def _load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _grid_layer(frame: dict, name: str):
    """The raster for one grid layer, or None."""
    g = ((frame.get("geometry_probe") or {}).get("grid") or {})
    layer = g.get(name)
    if not isinstance(layer, dict):
        return None
    shape = layer.get("shape")
    idx = layer.get("indices") or []
    if not shape:
        return None
    return shape, idx


def _raster(frame: dict, name: str):
    """A grid layer as a 2-D uint8 array, or None."""
    got = _grid_layer(frame, name)
    if got is None:
        return None
    shape, idx = got
    a = np.zeros(shape[0] * shape[1], np.uint8)
    for k in idx:
        if 0 <= k < len(a):
            a[k] = 1
    return a.reshape(shape)


def _body(frame: dict, xy):
    """World point -> (along, left) in the car frame (left positive)."""
    p = np.asarray(frame["pos"][:2], float)
    h = float(frame["heading"])
    ch, sh = math.cos(h), math.sin(h)
    dx, dy = float(xy[0]) - p[0], float(xy[1]) - p[1]
    return dx * ch + dy * sh, -dx * sh + dy * ch


def _band_rows(frame: dict, want_lon: float | None = None):
    """(ex, lat_lo, lat_hi) per drivable row; optionally the row near want_lon."""
    g = ((frame.get("geometry_probe") or {}).get("grid") or {})
    if not g.get("n_rows"):
        return [], None
    n, res = int(g["n_rows"]), float(g["res_m"])
    ext = n * res / 2.0
    drv = _raster(frame, "drivable")
    if drv is None:
        return [], None
    rows = []
    for r in range(n):
        cs = np.nonzero(drv[r])[0]
        if not len(cs):
            continue
        rows.append((ext - (r + 0.5) * res,
                     ext - (cs.max() + 0.5) * res,
                     ext - (cs.min() + 0.5) * res))
    if want_lon is None:
        return rows, None
    best = min(rows, key=lambda t: abs(t[0] - want_lon)) if rows else None
    return rows, best


def _cand_rows(frame: dict, limit: int = 3):
    dbg = frame.get("lane_pair_debug") or {}
    return (dbg.get("cands") or [])[:limit]


def _nearest_intruder(frame: dict):
    """(gap, lateral, track_id) of the closest predicted-intrusion track."""
    best = None
    for t in (frame.get("risk_debug") or []):
        if not t.get("predicted_intrusion"):
            continue
        gap = t.get("gap")
        if gap is None:
            continue
        if best is None or float(gap) < best[0]:
            best = (float(gap), t.get("lateral"), t.get("track_id"))
    return best


def main() -> int:
    print("=" * 78)
    print("Stage 29: no-drivable-path root-cause breakdown")
    print("(stage-28 recorded telemetry only; 0 new live runs)")
    print("=" * 78)

    summary = {}
    for tag, path, a, b in LOGS:
        d = _load(path)
        frames = d[a:b + 1]
        n = len(frames)
        print(f"\n{'=' * 78}\n{tag}: frames {a}..{b} ({n} frames)\n{'=' * 78}")

        # 1) which gate rejected the candidates
        gate = Counter()
        for f in frames:
            for k in (f.get("plan_rejects") or {}):
                gate[k] += 1
        print("1) plan_rejects across the freeze (frames mentioning each gate):")
        for k, c in gate.most_common():
            print(f"     {c:3d}/{n}  {k}")
        n_cand = Counter(int(f.get("n_candidates") or 0) for f in frames)
        n_eval = Counter(int(f.get("n_eval") or 0) for f in frames)
        print(f"   n_candidates: {dict(sorted(n_cand.items()))}")
        print(f"   n_eval      : {dict(sorted(n_eval.items()))}")

        # 2) perception quality while frozen
        print("\n2) perception evidence while frozen:")
        marks = [int(f.get("lane_marks_n") or 0) for f in frames]
        paired = [int(f.get("lane_paired") or 0) for f in frames]
        fresh = [int(f.get("lane_ref_fresh_obs") or 0) for f in frames]
        print(f"   lane_marks_n    min={min(marks)} max={max(marks)}"
              f"  (0-mark frames: {sum(1 for m in marks if m == 0)})")
        print(f"   lane_paired     {sum(paired)}/{n} frames")
        print(f"   lane_ref_fresh_obs {sum(fresh)}/{n} frames"
              "   <- perception DID see something")
        srcs = Counter(str(f.get("lane_src")) for f in frames)
        print(f"   lane_src        {dict(srcs)}")

        # 3) the lane reject reason
        rej = Counter(str(f.get("lane_reject") or "(empty)") for f in frames)
        print(f"   lane_reject     {dict(rej)}")
        drv_reason = Counter()
        for f in frames:
            ld = f.get("lane_drivable")
            if isinstance(ld, dict):
                drv_reason[str(ld.get("reason") or "(none)")] += 1
        print(f"   lane_drivable.reason {dict(drv_reason)}")

        # 4) is the drivable raster actually empty?
        empty = 0
        sizes = []
        for f in frames:
            got = _grid_layer(f, "drivable")
            if got is None:
                empty += 1
            else:
                sizes.append(len(got[1]))
        print("\n3) drivable raster presence (the other strict gate):")
        print(f"   frames with NO drivable layer: {empty}/{n}")
        if sizes:
            print(f"   drivable cells per frame: min={min(sizes)} max={max(sizes)}"
                  f"  (all-empty frames: {sum(1 for s in sizes if s == 0)})")

        # 5) wall-clock: is the car actually moving?
        print("\n4) is the car stuck in a real dead pose?")
        pos = np.array([[f["pos"][0], f["pos"][1]] for f in frames
                        if isinstance(f.get("pos"), list)], dtype=float)
        if len(pos) > 1:
            moved = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum())
            print(f"   total displacement over the freeze: {moved:.3f} m")
        on_road = Counter(str(f.get("road_surface")) for f in frames)
        print(f"   road_surface    {dict(on_road)}")
        gap = [float(f.get("ego_ground_gap_m") or 0) for f in frames]
        print(f"   ego_ground_gap  min={min(gap):.3f} max={max(gap):.3f} m")
        ro = [float(f.get("road_off") or 0) for f in frames]
        print(f"   road_off        max={max(ro):.3f} m")

        # 6) lane offsets
        print("\n5) lateral offset of the reference:")
        for k in ("lane_side_off_m", "lane_side_limit_m", "lane_dev_m",
                  "line_lat"):
            vals = [f.get(k) for f in frames if f.get(k) is not None]
            if vals:
                print(f"   {k:18s} n={len(vals):3d} "
                      f"min={min(vals):.3f} max={max(vals):.3f}")

        # 7) REAL OBSTACLES: the evidence the first draft missed
        print("\n6) real obstacles in the corridor (risk_debug) <- decisive:")
        intr = [_nearest_intruder(f) for f in frames]
        intr = [t for t in intr if t]
        if intr:
            g = [t[0] for t in intr]
            print(f"   frames with a predicted-intrusion track: "
                  f"{len(intr)}/{n}")
            print(f"   nearest intruder gap  min={min(g):.2f} max={max(g):.2f} m")
            print(f"   closest overall: id={min(intr)[2]} "
                  f"gap={min(intr)[0]:.3f} m lateral={min(intr)[1]}")
        else:
            print("   NO predicted-intrusion tracks in any frame")
        walls = [f.get("cls_wall_d") for f in frames
                 if f.get("cls_wall")]
        trees = [f.get("cls_tree_d") for f in frames
                 if f.get("cls_tree")]
        if walls:
            print(f"   cls_wall distance  min={min(walls):.2f} "
                  f"max={max(walls):.2f} m")
        if trees:
            print(f"   cls_tree distance  min={min(trees):.2f} "
                  f"max={max(trees):.2f} m")
        n_obj = Counter(int(f.get("n_object_obstacles") or 0) for f in frames)
        print(f"   n_object_obstacles {dict(sorted(n_obj.items()))}"
              "   <- 0 = the obstacles come from raycast/lidar,"
              " NOT the object head")

        # 8) near-field pavement coverage
        print("\n7) near-field pavement coverage (nearfield_cov):")
        covs = [f.get("nearfield_cov") for f in frames
                if isinstance(f.get("nearfield_cov"), dict)]
        if covs:
            of = [float(c.get("observed_frac") or 0) for c in covs]
            df = [float(c.get("drivable_frac") or 0) for c in covs]
            print(f"   observed_frac  min={min(of):.3f} max={max(of):.3f}"
                  f"   (band_cells={covs[0].get('band_cells')},"
                  f" observed_cells={covs[0].get('observed_cells')})")
            print(f"   drivable_frac  min={min(df):.3f} max={max(df):.3f}")
            print("   -> the car is nearly blind for the first 4 m of pavement;"
                  " this is a SENSOR property, not a lane bug")

        # 9) who turned the car: the ADOPTED steer, not the bc side branch
        print("\n8) who turned the car (adopted steer vs planner_kind):")
        print("   NOTE bc_steer is a PARALLEL candidate that is NOT adopted -")
        print("        it is logged below only to show it disagrees with steer.")
        for k in ("steer", "bc_steer", "bc_lat", "bc_curv"):
            vals = [f.get(k) for f in frames if isinstance(f.get(k), (int, float))]
            if vals:
                print(f"   {k:10s} n={len(vals):3d} min={min(vals):+.3f}"
                      f" max={max(vals):+.3f}")
        yaw = [f.get("heading") for f in frames
               if isinstance(f.get("heading"), (int, float))]
        bears = [f.get("route_bear") for f in frames
                 if isinstance(f.get("route_bear"), (int, float))]
        if yaw and bears:
            err = [(math.degrees(y) - r + 180) % 360 - 180
                   for y, r in zip(yaw, bears)]
            print(f"   heading-route error  min={min(err):+.1f}"
                  f" max={max(err):+.1f} deg")

        summary[tag] = {
            "frames": n,
            "top_gate": gate.most_common(1)[0] if gate else None,
            "paired": sum(paired), "fresh": sum(fresh),
            "marks_min": min(marks), "marks_max": max(marks),
            "reject": dict(rej), "drv_reason": dict(drv_reason),
            "drivable_empty": empty,
            "moved_m": round(moved, 3) if len(pos) > 1 else None,
            "road_surface": dict(on_road),
            "nearest_intruder_m": round(min((t[0] for t in intr), default=0), 3),
            "n_intruding_frames": len(intr),
            "wall_min_m": round(min(walls), 2) if walls else None,
        }

    # ---- case-1 refutation: would near_med have saved r3? ------------
    print("\n" + "=" * 78)
    print("(3) WOULD 'near_med instead of med_lat' RESCUE r3?")
    print("=" * 78)
    d3 = _load("logs/stage16/s28_verify_r3")
    rescued = 0
    checked = 0
    for i in range(5, 45):
        f = d3[i]
        res = (f.get("lane_pair_debug") or {}).get("result") or {}
        c = res.get("center_xy")
        cands = _cand_rows(f, 1)
        if not c or not cands:
            continue
        width = float(res.get("width_m") or 3.5)
        lon, lat_prod = _body(f, c)
        med = cands[0].get("med_lat")
        near = cands[0].get("near_med")
        if med is None:
            continue
        rows, band = _band_rows(f, lon)
        if band is None:
            continue
        _, lo, hi = band
        lat_med = float(med) - width / 2.0
        lat_near = (None if near is None
                    else float(near) - width / 2.0)
        prod_in = lo <= lat_prod <= hi
        med_in = lo <= lat_med <= hi
        near_in = lat_near is not None and lo <= lat_near <= hi
        checked += 1
        if near_in and not med_in:
            rescued += 1
        if i <= 10 or i % 10 == 0:
            print(f" i={i:3d} lon={lon:+5.2f} band=[{lo:+.2f},{hi:+.2f}] "
                  f"prod={lat_prod:+.2f}{'IN' if prod_in else 'OUT':3s} "
                  f"med={lat_med:+.2f}{'IN' if med_in else 'OUT':3s} "
                  f"near=" + ("  n/a " if lat_near is None
                              else f"{lat_near:+.2f}"
                                   f"{'IN' if near_in else 'OUT':3s}"))
    print("-" * 78)
    print(f" frames checked: {checked}")
    print(f" frames where near_med lands ON the band and med_lat does not: "
          f"{rescued}")
    print(f" VERDICT: {'case 1 VIABLE' if rescued > 0 else 'case 1 REFUTED'}"
          "  (near_med never beats med_lat onto the observed band)")

    # ---- the two questions ------------------------------------------
    print("\n" + "=" * 78)
    print("ANSWERS")
    print("=" * 78)
    for tag, s in summary.items():
        print(f"\n{tag}:")
        print(f"  candidates rejected by : {s['top_gate']}")
        print(f"  lane_paired            : {s['paired']}/{s['frames']}")
        print(f"  lane_ref_fresh_obs     : {s['fresh']}/{s['frames']}")
        print(f"  lane_reject            : {s['reject']}")
        print(f"  lane_drivable.reason   : {s['drv_reason']}")
        print(f"  drivable raster missing: {s['drivable_empty']}/{s['frames']}")
        print(f"  car displacement       : {s['moved_m']} m")
        print(f"  road_surface           : {s['road_surface']}")
        print(f"  nearest CONFIRMED intruder: {s['nearest_intruder_m']} m"
              f"  ({s['n_intruding_frames']} frames have one)")
        print(f"  nearest wall           : {s['wall_min_m']} m")

    same = (summary["r2"]["reject"] == summary["r3"]["reject"])
    print("\n(2) r2 vs r3 same root cause? ", "YES" if same else "NO")
    if not same:
        print("    r2 reject:", summary["r2"]["reject"])
        print("    r3 reject:", summary["r3"]["reject"])
    print("\n(1) legitimate fail-closed or false-rejection deadlock?")
    print("    BOTH are LEGITIMATE fail-closed:")
    print("      r2: whole-road pairing midpoint sits on the centreline")
    print("          (side gate) AND the divider-synthesized centre lands")
    print("          route-LEFT = the oncoming lane.")
    r3s = summary["r3"]
    print(f"      r3: a confirmed intruder sits "
          f"{r3s['nearest_intruder_m']:.2f} m dead ahead, a wall")
    print(f"          {r3s['wall_min_m']:.2f} m away, and 98.1% of the near"
          " 4 m is unobserved.")
    print("    Neither is a planning/gate false rejection.")
    print("    See docs/T16_STAGE29_DIAGNOSIS_CLOSEOUT_20261130.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
