"""Read-only diagnostics for the frozen native536 Round-2 three-seed result.

The frozen evaluation is complete and ``promotion_pass=false``.  This tool
does not change any criterion, threshold, checkpoint or frozen measurement;
it produces the three offline tables requested after the Round-2 review:

1. ``P_fold`` split into ``noon_clear`` and ``night_clear`` for deployed and
   the three Round-2 ``checkpoint_last.pt`` candidates, including the full
   3x3 confusion table and the background->asphalt pixel count.  The split
   tables are summed and checked against the frozen Round-2 ``P_fold``
   class counts, so a drifted replay fails closed instead of producing a
   new-looking number.
2. Archive/validation of the frozen 17 C2 failure overlays and coordinates
   from ``logs/experiments/native536_round2_3seed/eval_20261215_155243``.
   The images are hashed and inventoried; this tool does not re-classify
   their pixels.
3. The moving ``s51_x236`` 69-frame sequence replayed through the production
   ``SemanticHead`` -> ``pair_lane_markings`` -> ``lane_frame_usable`` path
   for deployed and the three Round-2 lasts.  The paired lane centre is run
   through the production on-pavement gate ``_drivable_fraction`` on two
   grids built from ``road`` (c1) versus ``road | line`` (c12), at the raw
   recorded pose.  The evidence accumulator is measured both off (primary,
   matching the offline pairing replay) and on (sensitivity).  Both the
   production projection plane (``geometry.projection_ground_z``, legacy
   ego-origin plane by default) and the road plane used by the frozen
   C1/C2 evaluation (``pos[2] - 0.17``) are reported.
4. Read-only re-derivation of the ``s57_async2v2_*`` timing split
   (frame_ms parts/gap, tick_ms.plan by ``plan_src``, and every
   ``source == "refused_short_stop"`` frame), cross-checked against the
   existing ``logs/experiments/shadow_fix/s57_offline_decomp.json``.

This is a diagnostic only: no training, no game connection, no checkpoint
write, and no promotion decision.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for path in (str(ROOT), str(SCRIPTS)):
    if path not in sys.path:
        sys.path.insert(0, path)

import m5_native536_3seed_eval as ev  # noqa: E402

ROUND2_BASE = ROOT / "logs" / "experiments" / "native536_round2_3seed"
DEFAULT_EVAL_DIR = ROUND2_BASE / "eval_20261215_155243"
DEFAULT_OUT = ROOT / "logs" / "experiments" / "native536_round2_diagnostics"
S51_DIR = ROOT / "logs" / "experiments" / "s51_x236_frames"
S51_TRACE = (ROOT / "logs" / "stage16" / "s51_x236_frames_trace"
             / "track_trace.jsonl")
S57_STAGE = ROOT / "logs" / "stage16"
S57_REF = (ROOT / "logs" / "experiments" / "shadow_fix"
           / "s57_offline_decomp.json")
S57_TRIPS = ("off_r1", "on_r1", "off_r2", "on_r2")
P_SPLIT_COUNTS = {"noon_clear": 10, "night_clear": 3}
EXPECTED_P_FRAMES = sum(P_SPLIT_COUNTS.values())
EXPECTED_S51_FRAMES = ev.EXPECTED_TRIP_FRAMES
EXPECTED_C2_OVERLAYS = 17

C3_IOU_MIN_DELTA = -0.03
C3_BG_ASPHALT_MAX_DELTA = 0.02
TOL = ev.TOL
DRIVABLE_MIN_FRAC = 0.6           # DIVIDER_DRIVABLE_MIN_FRAC
GROUND_GAP_M = 0.17               # EGO_ORIGIN_GROUND_GAP_M

S57_LATENCY_S = 0.35              # fsd_drive.py audit_hold(latency_s=0.35)
S57_DECEL_MPS2 = 2.5              # RISK_BRAKE_DECEL_MPS2
S57_EXTRA_M = 0.5                 # hold_audit default
S57_SPEED_MODEL = "v*0.35 + v^2/(2*2.5) + 0.5"


# ---------------------------------------------------------------------------
# Identity and small validation helpers
# ---------------------------------------------------------------------------

def round2_models(base: Path = ROUND2_BASE) -> dict[str, Path]:
    out = {"deployed": ev.DEPLOYED}
    for seed in ev.SEEDS:
        out[f"s{seed}_last"] = base / f"seed{seed}" / "checkpoint_last.pt"
    return out


def repo_relative(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(Path(path).resolve())


def file_identity(paths: list[Path]) -> dict:
    entries = []
    for path in paths:
        entries.append((repo_relative(path), ev.sha256_file(path)))
    entries.sort()
    text = "".join(f"{name}\t{digest}\n" for name, digest in entries)
    return {"frames": len(entries),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "files": [{"path": name, "sha256": digest}
                      for name, digest in entries]}


def source_identity() -> dict:
    paths = {
        "diagnostics_script": Path(__file__).resolve(),
        "eval_script": SCRIPTS / "m5_native536_3seed_eval.py",
        "segmentation": ROOT / "beamng_autopilot/vision/segmentation.py",
        "semantic": ROOT / "beamng_autopilot/vision/heads/semantic.py",
        "line_scope": ROOT / "beamng_autopilot/vision/line_scope.py",
        "pairing": ROOT / "beamng_autopilot/lane/pairing.py",
        "tracking": ROOT / "beamng_autopilot/lane/tracking.py",
        "reference": ROOT / "beamng_autopilot/lane/reference.py",
        "occupancy": ROOT / "beamng_autopilot/occupancy.py",
        "geometry": ROOT / "beamng_autopilot/geometry.py",
    }
    return {name: ev.sha256_file(path) for name, path in paths.items()}


def environment_flags() -> dict:
    return {key: value for key, value in sorted(os.environ.items())
            if key.startswith("BEAMNG_")}


def identity_record(summary: dict) -> dict:
    """Keep immutable run identity separate from mutable result/status keys."""
    keep = ("diagnostic_only", "promotion_eligible", "no_criterion_changes",
            "created", "argv", "source_sha256", "environment", "models",
            "inputs")
    return {key: summary[key] for key in keep if key in summary}


# ---------------------------------------------------------------------------
# 1. P_fold split
# ---------------------------------------------------------------------------

def metrics_from_table(table, frames: int) -> dict:
    """Same arithmetic as ``ev.class_counts_for`` from a confusion table."""
    arr = np.asarray(table)
    if arr.shape != (3, 3) or not np.issubdtype(arr.dtype, np.integer):
        raise ev.EvalIncomplete("confusion table must be an integer 3x3")
    if (arr < 0).any() or int(frames) <= 0:
        raise ev.EvalIncomplete("confusion table/frames must be positive")
    arr = arr.astype(np.int64)
    iou = []
    for cls in range(3):
        denominator = (arr[cls, :].sum() + arr[:, cls].sum()
                       - arr[cls, cls])
        iou.append(float(arr[cls, cls] / denominator)
                   if denominator else 0.0)
    called = arr[:, 1].sum()
    really = arr[1, :].sum()
    out = {
        "frames": int(frames),
        "table_true_rows_predicted_columns": arr.tolist(),
        "iou_background_asphalt_line": iou,
        "miou": float(np.mean(iou)),
        "pixel_accuracy": float(np.trace(arr) / max(1, arr.sum())),
        "asphalt_precision": (float(arr[1, 1] / called) if called else 0.0),
        "asphalt_recall": (float(arr[1, 1] / really) if really else 0.0),
        "background_called_asphalt": (
            float(arr[0, 1] / arr[0, :].sum())
            if arr[0, :].sum() else 0.0),
    }
    for key in ev.CLASS_NUMERIC:
        if not ev.finite(out[key]):
            raise ev.EvalIncomplete(f"class counts produced non-finite {key}")
    return out


def split_criteria(candidate: dict, deployed: dict) -> dict:
    """Apply the frozen C3 thresholds to one P_fold split (diagnostic)."""
    row = {}
    ok = True
    for index, label in enumerate(("background_iou", "asphalt_iou",
                                   "line_iou")):
        value = candidate["iou_background_asphalt_line"][index]
        delta = value - deployed["iou_background_asphalt_line"][index]
        passed = delta >= C3_IOU_MIN_DELTA - TOL
        row[label] = {"value": value, "delta": delta, "pass": passed}
        ok &= passed
    for key in ("miou", "asphalt_precision"):
        value = candidate[key]
        delta = value - deployed[key]
        passed = delta >= C3_IOU_MIN_DELTA - TOL
        row[key] = {"value": value, "delta": delta, "pass": passed}
        ok &= passed
    value = candidate["background_called_asphalt"]
    delta = value - deployed["background_called_asphalt"]
    passed = delta <= C3_BG_ASPHALT_MAX_DELTA + TOL
    row["background_called_asphalt"] = {
        "value": value, "delta": delta, "pass": passed}
    ok &= passed
    return {"pass": bool(ok), "items": row}


def compare_class_counts(computed: dict, frozen: dict, label: str) -> list[str]:
    """Compare a replayed P_fold aggregate with the frozen eval summary."""
    mismatches = []
    if not isinstance(frozen, dict):
        return [f"{label}: missing frozen class counts"]
    if computed.get("frames") != frozen.get("frames"):
        mismatches.append(
            f"{label}: frames {computed.get('frames')} != {frozen.get('frames')}")
    if computed.get("table_true_rows_predicted_columns") != \
            frozen.get("table_true_rows_predicted_columns"):
        mismatches.append(f"{label}: confusion table differs")
    for key in ev.CLASS_NUMERIC:
        a, b = computed.get(key), frozen.get(key)
        if not ev.finite(a) or not ev.finite(b) or abs(float(a) - float(b)) > 1e-9:
            mismatches.append(f"{label}: {key} {a!r} != {b!r}")
    return mismatches


def p_fold_split_counts(seg, split_counts: dict | None = None) -> dict:
    split_counts = P_SPLIT_COUNTS if split_counts is None else split_counts
    out = {}
    for name, expected in split_counts.items():
        runs = [d for d in ev.P_FOLD if d.name == name]
        if len(runs) != 1:
            raise ev.EvalIncomplete(
                f"P_fold split {name}: found {len(runs)} directories")
        counts = ev.class_counts_for(seg, runs)
        if counts["frames"] != expected:
            raise ev.EvalIncomplete(
                f"P_fold split {name}: {counts['frames']} frames, "
                f"expected {expected}")
        metric = metrics_from_table(
            counts["table_true_rows_predicted_columns"], counts["frames"])
        # The split table must reproduce the eval arithmetic exactly.
        for key in ("frames", "iou_background_asphalt_line", "miou",
                    "pixel_accuracy", "asphalt_precision", "asphalt_recall",
                    "background_called_asphalt"):
            a, b = metric[key], counts[key]
            if isinstance(a, list):
                if any(abs(float(x) - float(y)) > 1e-12
                       for x, y in zip(a, b)):
                    raise ev.EvalIncomplete(f"{name}: {key} arithmetic drift")
            elif isinstance(a, float):
                if abs(a - float(b)) > 1e-12:
                    raise ev.EvalIncomplete(f"{name}: {key} arithmetic drift")
            elif a != b:
                raise ev.EvalIncomplete(f"{name}: {key} arithmetic drift")
        table = counts["table_true_rows_predicted_columns"]
        out[name] = {
            **counts,
            "bg_to_asphalt_px": int(table[0][1]),
            "bg_px": int(sum(table[0])),
            "asphalt_px": int(sum(table[1])),
            "line_px": int(sum(table[2])),
        }
    return out


# ---------------------------------------------------------------------------
# 2. C2 archive
# ---------------------------------------------------------------------------

def archive_c2_evidence(eval_summary: dict, eval_dir: Path) -> dict:
    """Validate the frozen C2 evidence inventory and hash every overlay."""
    if not eval_summary.get("evaluation_completed"):
        raise ev.EvalIncomplete("frozen Round-2 evaluation is not completed")
    primary = list(eval_summary.get("primary_models") or [])
    if not primary:
        raise ev.EvalIncomplete("frozen evaluation has no primary_models")
    c2 = eval_summary.get("c2_fail_evidence")
    if not isinstance(c2, dict) or not c2:
        raise ev.EvalIncomplete("frozen evaluation has no C2 failure evidence")
    records = []
    expected_overlays = set()
    for model in primary:
        rows = c2.get(model) or []
        criteria = (eval_summary.get("criteria") or {}).get(model) or {}
        bad = (criteria.get("2") or {}).get("bad") or {}
        if sorted(int(k) for k in bad) != sorted(int(r["frame"]) for r in rows):
            raise ev.EvalIncomplete(
                f"C2 evidence frames differ from criterion 2 for {model}")
        bad_map = {int(k): v for k, v in bad.items()}
        seen = set()
        for row in rows:
            frame = int(row["frame"])
            if frame in seen or frame not in bad_map:
                raise ev.EvalIncomplete(
                    f"duplicate/unknown C2 evidence frame {model} f{frame}")
            seen.add(frame)
            verdict = bad_map[frame]
            if (int(row["cells"]) != int(verdict["cells"])
                    or int(row["deployed_cells"]) != int(verdict["deployed_cells"])):
                raise ev.EvalIncomplete(
                    f"C2 cell count differs from criterion 2: {model} f{frame}")
            missing = row.get("missing_vs_deployed_cells") or []
            if int(row.get("missing_vs_deployed_count", -1)) != len(missing):
                raise ev.EvalIncomplete(
                    f"C2 missing count mismatch: {model} f{frame}")
            # NOTE: len(missing) is not generally deployed_cells - cells:
            # a candidate can both lose deployed cells and gain another
            # cell elsewhere in the band (Round-2 f13 is such a frame).
            coords = []
            for cell in missing:
                fwd, lat = float(cell["fwd"]), float(cell["lat"])
                if not (5.0 <= fwd < 10.0 and abs(lat) <= 1.5):
                    raise ev.EvalIncomplete(
                        f"C2 cell outside the 60-cell band: "
                        f"{model} f{frame} ({fwd}, {lat})")
                coords.append({"row": int(cell["row"]),
                               "col": int(cell["col"]),
                               "fwd": fwd, "lat": lat})
            expected_rel = f"c2_fail_overlays/{model}_f{frame}.png"
            if row.get("overlay") != expected_rel:
                raise ev.EvalIncomplete(
                    f"C2 overlay path unexpected: {row.get('overlay')!r}")
            path = eval_dir / expected_rel
            if not path.is_file() or path.stat().st_size <= 0:
                raise ev.EvalIncomplete(f"missing C2 overlay: {path}")
            expected_overlays.add(f"{model}_f{frame}.png")
            records.append({
                "model": model,
                "frame": frame,
                "frame_npz": row.get("frame_npz"),
                "cells": int(row["cells"]),
                "deployed_cells": int(row["deployed_cells"]),
                "reason": row.get("reason"),
                "missing_vs_deployed_count": len(missing),
                "missing_vs_deployed_cells": coords,
                "overlay": expected_rel,
                "overlay_bytes": int(path.stat().st_size),
                "overlay_sha256": ev.sha256_file(path),
            })
    overlay_dir = eval_dir / "c2_fail_overlays"
    actual_overlays = {p.name for p in overlay_dir.glob("*.png")} \
        if overlay_dir.is_dir() else set()
    if actual_overlays != expected_overlays:
        raise ev.EvalIncomplete(
            f"C2 overlay inventory differs: "
            f"extra={sorted(actual_overlays - expected_overlays)}, "
            f"missing={sorted(expected_overlays - actual_overlays)}")
    records.sort(key=lambda r: (r["model"], r["frame"]))
    return {
        "eval_dir": repo_relative(eval_dir),
        "eval_summary_sha256": ev.sha256_file(eval_dir / "summary.json"),
        "promotion_pass": bool(eval_summary.get("promotion_pass")),
        "promotion_failures": list(
            eval_summary.get("promotion_failures") or []),
        "primary_models": primary,
        "overlay_count": len(records),
        "all_overlays_present": True,
        "records": records,
        "review_note": ("overlay inventory/hash validation only; the script "
                        "does not re-classify image pixels - visual review "
                        "is external"),
    }


# ---------------------------------------------------------------------------
# 3. s51 moving-sequence replay
# ---------------------------------------------------------------------------

def s51_frame_paths(frame_dir: Path = S51_DIR,
                    expected: int = EXPECTED_S51_FRAMES) -> tuple[list[Path], list[str]]:
    if not frame_dir.is_dir():
        raise ev.EvalIncomplete(f"missing s51 frame directory: {frame_dir}")
    paths = [frame_dir / f"frame_d{index + 1:05d}.npz"
             for index in range(expected)]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise ev.EvalIncomplete(f"s51 missing frames: {missing[:5]}...")
    extra_d = sorted(p.name for p in frame_dir.glob("frame_d*.npz")
                     if p not in set(paths))
    if extra_d:
        raise ev.EvalIncomplete(f"s51 unexpected frame_d files: {extra_d}")
    ignored = sorted(p.name for p in frame_dir.glob("*.npz")
                     if p not in set(paths))
    return paths, ignored


def load_s51_frames(paths: list[Path]) -> list[dict]:
    frames = []
    for index, path in enumerate(paths, start=1):
        with np.load(path, allow_pickle=True) as data:
            rgb = np.asarray(data["frame"], dtype=np.uint8)
            pos = np.asarray(data["pos"], dtype=float).ravel()
            heading = float(data["heading"])
            cam_raw = data["cam"]
            cam = cam_raw.item() if getattr(cam_raw, "shape", ()) == () \
                else cam_raw[0]
            timestamp = float(data["t"])
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ev.EvalIncomplete(f"s51 bad frame shape: {path.name}")
        if pos.shape != (3,) or not np.isfinite(pos).all():
            raise ev.EvalIncomplete(f"s51 bad pose: {path.name}")
        if not math.isfinite(heading) or not math.isfinite(timestamp):
            raise ev.EvalIncomplete(f"s51 bad heading/time: {path.name}")
        frames.append({"frame": rgb, "pos": pos, "heading": heading,
                       "cam": cam, "timestamp": timestamp, "seq": index,
                       "filename": path.name})
    return frames


def _stats(values: list[float]) -> dict:
    vals = [float(v) for v in values if v is not None
            and math.isfinite(float(v))]
    if not vals:
        return {"mean": None, "median": None, "min": None, "max": None}
    arr = np.asarray(vals, dtype=float)
    return {"mean": round(float(arr.mean()), 6),
            "median": round(float(np.median(arr)), 6),
            "min": round(float(arr.min()), 6),
            "max": round(float(arr.max()), 6)}


def _drivable_gate(frac: float | None, n: int,
                   cells: int | None = None) -> dict:
    checked = bool(n >= 3)
    passed = bool(checked and frac is not None and frac >= DRIVABLE_MIN_FRAC)
    return {"frac": (round(float(frac), 6) if frac is not None else None),
            "n": int(n), "checked": checked, "pass": passed,
            "reject": bool(checked and not passed),
            "grid_cells": (int(cells) if cells is not None else None)}


def _replay_drivable(grid_cls, project_fn, drivable_fraction,
                     masks: list[tuple[np.ndarray, np.ndarray]],
                     center, pos, heading, cam, ground_z, ignore_obstacle,
                     frac_fn_min_frac=None) -> dict:
    """Project c1 and c12 masks at one ground plane and gate the centre."""
    results = {}
    for label, mask in masks:
        grid = grid_cls(n_rows=60, n_cols=60, res=0.5,
                        origin=tuple(pos[:2]), heading=heading)
        project_fn(grid, mask, cam, pos, heading, step=4,
                   ground_z=ground_z)
        frac, n = drivable_fraction(
            center, grid, pos=pos,
            ignore_obstacle=ignore_obstacle)
        results[label] = (frac, n, grid)
    return results


def replay_s51_model(seg, frames: list[dict], *, enable_evidence: bool) -> dict:
    """Replay one checkpoint over s51; returns summary + per-frame rows."""
    from beamng_autopilot.lane.constants import (
        LANE_WIDTH_DEFAULT_M, LANE_WIDTH_MIN_M,
        LANE_OFF_CENTER_WIDTH_MAX_M)
    from beamng_autopilot.lane.pairing import pair_lane_markings
    from beamng_autopilot.lane.reference import (
        LANE_PAVEMENT_GATE_NO_OCC, _drivable_fraction)
    from beamng_autopilot.lane.tracking import lane_frame_usable
    from beamng_autopilot.occupancy import (
        OccupancyGrid, project_road_mask_to_grid)
    from beamng_autopilot.vision.heads.semantic import SemanticHead
    from beamng_autopilot.vision.hydra import FrameContext
    from beamng_autopilot import geometry

    head = SemanticHead(segmenter=seg, enable_evidence=enable_evidence)
    head.reset()
    observed_width = float(LANE_WIDTH_DEFAULT_M)
    rows = []
    for item in frames:
        rgb = item["frame"]
        pos = item["pos"]
        heading = item["heading"]
        cam = item["cam"]
        ground_z_road = float(pos[2]) - GROUND_GAP_M
        ground_z_prod = float(geometry.projection_ground_z(pos))
        ctx = FrameContext(
            frame_rgb=rgb, cam=cam, pos=pos, heading=heading,
            ground_z=ground_z_road, role="front_main",
            timestamp=item["timestamp"], seq=item["seq"])
        out = head.run(ctx)
        if not out.meta.get("road_mask_valid", False):
            raise ev.EvalIncomplete(
                f"semantic prediction failed at s51 {item['filename']}")
        road = np.asarray(out.masks["road"], dtype=bool)
        line = np.asarray(out.masks["line"], dtype=bool)
        marks = list(out.meta.get("markings") or [])
        dbg: dict = {}
        lane = pair_lane_markings(
            marks, pos, heading, lane_width=observed_width, debug=dbg)
        if lane is not None and lane.two_sided_measured:
            w = float(lane.width)
            if (math.isfinite(w)
                    and LANE_WIDTH_MIN_M <= w <= LANE_OFF_CENTER_WIDTH_MAX_M):
                observed_width = float(0.8 * observed_width + 0.2 * w)
        usable = bool(lane_frame_usable(lane))
        row = {
            "frame": int(item["seq"] - 1),
            "filename": item["filename"],
            "x": round(float(pos[0]), 4),
            "speed": None,
            "markings_count": len(marks),
            "markings_present": bool(marks),
            "frame_present": lane is not None,
            "paired": bool(lane is not None and lane.paired),
            "two_sided": bool(lane is not None and lane.two_sided_measured),
            "inferred": bool(lane is not None and getattr(
                lane, "inferred", False)),
            "usable": usable,
            "mode": dbg.get("mode"),
            "span_m": (round(float(lane.span_m), 4)
                       if lane is not None else None),
            "width_m": (round(float(lane.width), 4)
                        if lane is not None else None),
            "confidence": (round(float(lane.confidence), 4)
                           if lane is not None else None),
            "center_n": int(len(lane.center)) if lane is not None else 0,
            "left_kind": getattr(lane, "left_kind", None),
            "right_kind": getattr(lane, "right_kind", None),
            "road_mask_valid": bool(out.meta.get("road_mask_valid")),
            "road_px": int(np.count_nonzero(road)),
            "line_px": int(np.count_nonzero(line)),
            "line_only_px": int(np.count_nonzero(line & ~road)),
            "drivable": {
                "production_plane": {
                    "ground_z": round(ground_z_prod, 4),
                    "c1": _drivable_gate(None, 0),
                    "c12": _drivable_gate(None, 0),
                },
                "road_plane_eval": {
                    "ground_z": round(ground_z_road, 4),
                    "c1": _drivable_gate(None, 0),
                    "c12": _drivable_gate(None, 0),
                },
            },
        }
        if lane is not None:
            center = np.asarray(lane.center, dtype=float)
            masks = {"c1": road, "c12": road | line}
            for plane_name, gz in (
                    ("production_plane", ground_z_prod),
                    ("road_plane_eval", ground_z_road)):
                projected = _replay_drivable(
                    OccupancyGrid, project_road_mask_to_grid,
                    _drivable_fraction,
                    list(masks.items()), center, pos, heading, cam, gz,
                    LANE_PAVEMENT_GATE_NO_OCC)
                for key in ("c1", "c12"):
                    frac, n, grid = projected[key]
                    cells = int(np.count_nonzero(grid.drivable > 0))
                    row["drivable"][plane_name][key] = _drivable_gate(
                        frac, n, cells)
        rows.append(row)
    del head
    return {"rows": rows, "summary": summarize_s51_rows(rows)}


def _subset_drivable(rows: list[dict], plane: str) -> dict:
    c1_checked = [r for r in rows
                  if r["frame_present"]
                  and r["drivable"][plane]["c1"]["checked"]]
    c12_checked = [r for r in rows
                   if r["frame_present"]
                   and r["drivable"][plane]["c12"]["checked"]]
    both = [r for r in rows if r["frame_present"]
            and r["drivable"][plane]["c1"]["checked"]
            and r["drivable"][plane]["c12"]["checked"]]
    c1_pass = [r for r in c1_checked if r["drivable"][plane]["c1"]["pass"]]
    c12_pass = [r for r in c12_checked if r["drivable"][plane]["c12"]["pass"]]
    f2p = [r["frame"] for r in both
           if not r["drivable"][plane]["c1"]["pass"]
           and r["drivable"][plane]["c12"]["pass"]]
    p2f = [r["frame"] for r in both
           if r["drivable"][plane]["c1"]["pass"]
           and not r["drivable"][plane]["c12"]["pass"]]
    both_pass = sum(1 for r in both
                    if r["drivable"][plane]["c1"]["pass"]
                    and r["drivable"][plane]["c12"]["pass"])
    both_fail = sum(1 for r in both
                    if not r["drivable"][plane]["c1"]["pass"]
                    and not r["drivable"][plane]["c12"]["pass"])
    deltas = [r["drivable"][plane]["c12"]["frac"]
              - r["drivable"][plane]["c1"]["frac"] for r in both]
    cell_pairs = []
    for r in both:
        a = r["drivable"][plane]["c1"].get("grid_cells")
        b = r["drivable"][plane]["c12"].get("grid_cells")
        if a is not None and b is not None:
            cell_pairs.append((int(a), int(b)))
    grid_delta = [b - a for a, b in cell_pairs]
    grid_differ = sum(1 for a, b in cell_pairs if a != b)
    return {
        "n_rows": len(rows),
        "c1": {
            "checked_frames": len(c1_checked),
            "pass_frames": len(c1_pass),
            "reject_frames": len(c1_checked) - len(c1_pass),
            "mean_frac": _stats([r["drivable"][plane]["c1"]["frac"]
                                 for r in c1_checked])["mean"],
            "median_frac": _stats([r["drivable"][plane]["c1"]["frac"]
                                   for r in c1_checked])["median"],
        },
        "c12": {
            "checked_frames": len(c12_checked),
            "pass_frames": len(c12_pass),
            "reject_frames": len(c12_checked) - len(c12_pass),
            "mean_frac": _stats([r["drivable"][plane]["c12"]["frac"]
                                 for r in c12_checked])["mean"],
            "median_frac": _stats([r["drivable"][plane]["c12"]["frac"]
                                   for r in c12_checked])["median"],
        },
        "both_checked_frames": len(both),
        "mean_frac_delta_c12_minus_c1": (
            round(float(np.mean(deltas)), 6) if deltas else None),
        "median_frac_delta_c12_minus_c1": (
            round(float(np.median(deltas)), 6) if deltas else None),
        "frames_with_drivable_grid_delta": grid_differ,
        "mean_grid_cells_delta_c12_minus_c1": (
            round(float(np.mean(grid_delta)), 4) if grid_delta else None),
        "fail_to_pass_flips": len(f2p),
        "fail_to_pass_frames": sorted(f2p),
        "pass_to_fail_flips": len(p2f),
        "pass_to_fail_frames": sorted(p2f),
        "both_pass": int(both_pass),
        "both_fail": int(both_fail),
    }


def summarize_s51_rows(rows: list[dict]) -> dict:
    frame_rows = [r for r in rows if r["frame_present"]]
    modes = {}
    for row in rows:
        key = str(row.get("mode"))
        modes[key] = modes.get(key, 0) + 1
    out = {
        "frames": len(rows),
        "markings_present_frames": sum(1 for r in rows
                                       if r["markings_present"]),
        "frame_present_frames": len(frame_rows),
        "paired_frames": sum(1 for r in frame_rows if r["paired"]),
        "two_sided_frames": sum(1 for r in frame_rows if r["two_sided"]),
        "usable_frames": sum(1 for r in rows if r["usable"]),
        "mode_counts": dict(sorted(modes.items())),
        "span_m": _stats([r["span_m"] for r in frame_rows]),
        "width_m": _stats([r["width_m"] for r in frame_rows]),
        "confidence": _stats([r["confidence"] for r in frame_rows]),
        "line_only_px": _stats([r.get("line_only_px") for r in rows]),
        "drivable": {},
        "subsets": {},
    }
    for plane in ("production_plane", "road_plane_eval"):
        out["drivable"][plane] = _subset_drivable(rows, plane)
        out["subsets"][plane] = {
            "frame_present": _subset_drivable(frame_rows, plane),
            "paired": _subset_drivable(
                [r for r in rows if r["paired"]], plane),
            "two_sided": _subset_drivable(
                [r for r in rows if r["two_sided"]], plane),
            "usable": _subset_drivable(
                [r for r in rows if r["usable"]], plane),
        }
    return out


# ---------------------------------------------------------------------------
# 4. s57 decomposition
# ---------------------------------------------------------------------------

def _med(values) -> float:
    vals = [float(v) for v in values]
    if not vals:
        return float("nan")
    return float(np.median(np.asarray(vals, dtype=float)))


def _pct(values, q: float) -> float:
    vals = sorted(float(v) for v in values)
    if not vals:
        return float("nan")
    return vals[min(len(vals) - 1, int(round(q * (len(vals) - 1))))]


def speed_for_arc(arc_m: float) -> float:
    """Highest v with v*lat + v^2/(2a) + extra <= arc (same model)."""
    b = S57_LATENCY_S
    c = S57_EXTRA_M - float(arc_m)
    disc = b * b - 2.0 * c / S57_DECEL_MPS2
    if disc <= 0.0:
        return 0.0
    return max(0.0, (-b + math.sqrt(disc)) * (2.0 * S57_DECEL_MPS2) / 2.0)


def decompose_trip_frames(frames: list[dict], trip: str,
                          name: str | None = None) -> dict:
    if not frames:
        raise ev.EvalIncomplete(f"s57 {trip}: no frames")
    comp = {k: [] for k in ("local", "tick", "grid_mon", "rest",
                            "total", "gap")}
    tick = {k: [] for k in ("ring", "range", "plan", "total")}
    plan_by_src: dict[str, list] = {}
    refused = []
    for frame in frames:
        fm = frame.get("frame_ms") or {}
        tm = frame.get("tick_ms") or {}
        parts = {k: float(fm.get(k) or 0.0)
                 for k in ("local", "tick", "grid_mon", "rest")}
        total = sum(parts.values())
        for key, value in parts.items():
            comp[key].append(value)
        comp["total"].append(total)
        comp["gap"].append(total - float(tm.get("total") or 0.0))
        for key in ("ring", "range", "plan", "total"):
            tick[key].append(float(tm.get(key) or 0.0))
        src = str(frame.get("plan_src") or "?")
        plan_by_src.setdefault(src, []).append(
            (float(tm.get("plan") or 0.0),
             float(frame.get("n_candidates") or 0),
             float(frame.get("n_eval") or 0)))
        if frame.get("source") == "refused_short_stop":
            audit = frame.get("hold_audit") or {}
            arc = audit.get("remaining_arc_m")
            need = audit.get("required_stop_m")
            speed = float(frame.get("speed") or 0.0)
            deficit = (float(need) - float(arc)
                       if arc is not None and need is not None else None)
            refused.append({
                "trip": trip, "t": frame.get("t"),
                "x": (frame.get("pos") or [None])[0],
                "speed_mps": round(speed, 3),
                "plan_speed": frame.get("plan_speed"),
                "remaining_arc_m": arc, "required_stop_m": need,
                "deficit_m": (round(deficit, 3)
                              if deficit is not None else None),
                "max_stoppable_mps": (
                    round(speed_for_arc(float(arc)), 3)
                    if arc is not None else None),
                "plan_src": frame.get("plan_src"),
                "plan_rejects": frame.get("plan_rejects"),
                "reason": frame.get("reason"),
            })
    return {
        "trip": name or f"s57_async2v2_{trip}",
        "frames": len(frames),
        "frame_ms": {key: {"median": round(_med(vals), 2),
                           "p90": round(_pct(vals, 0.90), 2),
                           "max": round(max(vals), 2)}
                     for key, vals in comp.items()},
        "tick_ms": {key: {"median": round(_med(vals), 2),
                          "p90": round(_pct(vals, 0.90), 2),
                          "max": round(max(vals), 2)}
                    for key, vals in tick.items()},
        "plan_by_src": {
            src: {"frames": len(rows),
                  "plan_med": round(_med([r[0] for r in rows]), 2),
                  "n_cand_med": round(_med([r[1] for r in rows]), 1),
                  "n_eval_med": round(_med([r[2] for r in rows]), 1)}
            for src, rows in sorted(plan_by_src.items())},
        "refused_short_stop": refused,
        "speed_model": S57_SPEED_MODEL,
    }


def s57_decomposition(stage: Path = S57_STAGE) -> dict:
    trips = []
    identities = {}
    for trip in S57_TRIPS:
        path = stage / f"s57_async2v2_{trip}"
        if not path.is_file():
            raise ev.EvalIncomplete(f"missing s57 telemetry: {path}")
        frames = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(frames, list):
            raise ev.EvalIncomplete(f"s57 telemetry is not a frame list: {path}")
        trips.append(decompose_trip_frames(frames, trip))
        identities[trip] = {"path": repo_relative(path),
                            "sha256": ev.sha256_file(path),
                            "frames": len(frames)}
    return {"trips": trips, "inputs": identities}


def compare_s57(computed: dict, reference: list) -> dict:
    out = {"reference_present": False, "matches_existing": None,
           "mismatches": []}
    if not isinstance(reference, list):
        out["mismatches"].append("reference is not a list")
        out["matches_existing"] = False
        return out
    out["reference_present"] = True
    ref_by_trip = {row.get("trip"): row for row in reference
                   if isinstance(row, dict)}
    computed_by_trip = {row["trip"]: row for row in computed.get("trips", [])}
    mismatches = []
    if len(ref_by_trip) != len(reference) or len(reference) != len(computed_by_trip):
        mismatches.append(
            f"trip count computed={len(computed_by_trip)} "
            f"reference={len(reference)}")
    for trip, row in computed_by_trip.items():
        ref = ref_by_trip.get(trip)
        if ref is None:
            mismatches.append(f"{trip}: missing in reference")
            continue
        for key in ("frames", "frame_ms", "tick_ms", "plan_by_src",
                    "refused_short_stop"):
            if ref.get(key) != row[key]:
                mismatches.append(f"{trip}.{key}")
    out["mismatches"] = mismatches
    out["matches_existing"] = not mismatches
    return out


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------

def _fmt(value, spec=".4f"):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "PASS" if value else "FAIL"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return format(float(value), spec)


def render(summary: dict) -> str:
    lines = [
        "# native536 Round-2 diagnostics (read-only)",
        "",
        "- diagnostic only; no criterion, threshold or checkpoint was changed",
        "- no training, no game connection, no promotion decision",
        f"- completed: **{summary.get('completed')}**",
        f"- deployed SHA256: `{(summary.get('models') or {}).get('deployed')}`",
        "",
        "## 1. P_fold split (C3 diagnostic, frozen thresholds)",
        "",
        "The split tables are summed to the frozen 13-frame P_fold table and",
        "checked against the Round-2 evaluation summary before reporting.",
        "",
        "| model | set | frames | bg IoU | asphalt IoU | line IoU | mIoU "
        "| asphalt prec | bg->asphalt | bg->asphalt px | split C3 |",
        "|---|---|---:|---|---|---|---|---|---|---:|---|",
    ]
    p_fold = summary.get("p_fold_split") or {}
    for model, data in p_fold.items():
        for split, counts in (data.get("sets") or {}).items():
            crit = (data.get("criteria") or {}).get(split) or {}
            items = crit.get("items") or {}
            iou = counts["iou_background_asphalt_line"]
            lines.append(
                f"| {model} | {split} | {counts['frames']} "
                f"| {iou[0]:.4f} | {iou[1]:.4f} | {iou[2]:.4f} "
                f"| {counts['miou']:.4f} | {counts['asphalt_precision']:.4f} "
                f"| {counts['background_called_asphalt']:.4f} "
                f"| {counts['bg_to_asphalt_px']} "
                f"| {_fmt(crit.get('pass'))} |")
    lines += [
        "",
        "Per-item split deltas versus deployed (C3 bounds: IoU/mIoU/precision",
        "delta >= -0.03; background_called_asphalt delta <= +0.02):",
        "",
        "| model | set | bg IoU Δ | asphalt IoU Δ | line IoU Δ | mIoU Δ "
        "| asphalt prec Δ | bg->asphalt Δ | bg->asphalt px Δ vs dep |",
        "|---|---|---|---|---|---|---|---|---:|",
    ]
    dep_sets = (p_fold.get("deployed") or {}).get("sets") or {}
    for model, data in p_fold.items():
        for split in ("noon_clear", "night_clear"):
            crit = (data.get("criteria") or {}).get(split) or {}
            items = crit.get("items") or {}
            if not items:
                continue
            dep_px = (dep_sets.get(split) or {}).get("bg_to_asphalt_px")
            cand_px = ((data.get("sets") or {}).get(split) or {}).get(
                "bg_to_asphalt_px")
            px_delta = (None if dep_px is None or cand_px is None
                        else int(cand_px) - int(dep_px))
            lines.append(
                f"| {model} | {split} "
                f"| {items['background_iou']['delta']:+.4f} "
                f"| {items['asphalt_iou']['delta']:+.4f} "
                f"| {items['line_iou']['delta']:+.4f} "
                f"| {items['miou']['delta']:+.4f} "
                f"| {items['asphalt_precision']['delta']:+.4f} "
                f"| {items['background_called_asphalt']['delta']:+.4f} "
                f"| {px_delta:+d} |" if px_delta is not None else
                f"| {model} | {split} | — | — | — | — | — | — | — |")
    lines += [
        "",
        "## 2. C2 failure evidence archive (17 overlays, frozen result)",
        "",
        "| model | frame | frame npz | cells | deployed cells | missing "
        "| fwd/lat of cells missing vs deployed | overlay | sha256 |",
        "|---|---:|---|---:|---:|---:|---|---|---|",
    ]
    c2 = summary.get("c2_evidence") or {}
    for row in c2.get("records") or []:
        coords = ", ".join(
            f"({c['fwd']:.2f},{c['lat']:+.2f})"
            for c in row["missing_vs_deployed_cells"])
        lines.append(
            f"| {row['model']} | {row['frame']} | {row['frame_npz']} "
            f"| {row['cells']} | {row['deployed_cells']} "
            f"| {row['missing_vs_deployed_count']} | {coords} "
            f"| `{row['overlay']}` | `{row['overlay_sha256'][:12]}` |")
    lines += [
        "",
        f"- overlay count: **{c2.get('overlay_count')}**; "
        f"all present: **{c2.get('all_overlays_present')}**",
        f"- note: {c2.get('review_note')}",
        "",
        "## 3. s51_x236 moving-frame replay (69 frames, raw pose)",
        "",
        "`SemanticHead` masks are projected at the recorded pose; c1 = road,",
        "c12 = road | line.  `lane_frame_usable` uses the production gate.",
        "`road_plane_eval` is `pos[2] - 0.17` (frozen C1/C2 convention);",
        "`production_plane` is `geometry.projection_ground_z` (legacy",
        "ego-origin plane by default).  Semantic-head back-projection uses",
        "the road plane (matching the frozen C1/C2 evaluator).  Evidence off",
        "is primary (matching the offline pairing protocol); evidence on is",
        "the sensitivity arm.",
        "",
        "| model | evidence | frames | markings | paired | two-sided "
        "| usable | span med m | width med m | c1 checked/pass "
        "| c12 checked/pass | c1 reject | c12 reject | fail->pass flips |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|",
    ]
    s51 = summary.get("s51_x236") or {}
    for model, arms in s51.items():
        for arm_name, data in arms.items():
            sm = data.get("summary") or {}
            d = (sm.get("drivable") or {}).get("road_plane_eval") or {}
            c1 = d.get("c1") or {}
            c12 = d.get("c12") or {}
            lines.append(
                f"| {model} | {arm_name} | {sm.get('frames')} "
                f"| {sm.get('markings_present_frames')} "
                f"| {sm.get('paired_frames')} "
                f"| {sm.get('two_sided_frames')} "
                f"| {sm.get('usable_frames')} "
                f"| {_fmt((sm.get('span_m') or {}).get('median'), '.2f')} "
                f"| {_fmt((sm.get('width_m') or {}).get('median'), '.2f')} "
                f"| {c1.get('checked_frames')}/{c1.get('pass_frames')} "
                f"| {c12.get('checked_frames')}/{c12.get('pass_frames')} "
                f"| {c1.get('reject_frames')} | {c12.get('reject_frames')} "
                f"| {d.get('fail_to_pass_flips')} |")
    lines += [
        "",
        "c1 vs c12 gate effect: see `drivable.*.fail_to_pass_flips` and",
        "`frames_with_drivable_grid_delta` per model/arm in `summary.json`.",
        "",
        "### production_plane sensitivity (same rows, same masks)",
        "",
        "| model | evidence | c1 checked/pass | c12 checked/pass "
        "| c1 reject | c12 reject | fail->pass flips | mean Δ frac (c12-c1) |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for model, arms in s51.items():
        for arm_name, data in arms.items():
            sm = data.get("summary") or {}
            d = (sm.get("drivable") or {}).get("production_plane") or {}
            c1 = d.get("c1") or {}
            c12 = d.get("c12") or {}
            lines.append(
                f"| {model} | {arm_name} "
                f"| {c1.get('checked_frames')}/{c1.get('pass_frames')} "
                f"| {c12.get('checked_frames')}/{c12.get('pass_frames')} "
                f"| {c1.get('reject_frames')} | {c12.get('reject_frames')} "
                f"| {d.get('fail_to_pass_flips')} "
                f"| {_fmt(d.get('mean_frac_delta_c12_minus_c1'), '+.4f')} |")
    lines += [
        "",
        "## 4. s57_async2v2 offline decomposition (re-derived)",
        "",
        "| trip | frames | local med | tick med | grid_mon med | rest med "
        "| frame total med | tick.total med | gap med | gap p90 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    s57 = summary.get("s57_async2v2") or {}
    for row in s57.get("trips") or []:
        fm, tm = row["frame_ms"], row["tick_ms"]
        lines.append(
            f"| {row['trip'].replace('s57_async2v2_', '')} "
            f"| {row['frames']} | {fm['local']['median']} "
            f"| {fm['tick']['median']} | {fm['grid_mon']['median']} "
            f"| {fm['rest']['median']} | {fm['total']['median']} "
            f"| {tm['total']['median']} | {fm['gap']['median']} "
            f"| {fm['gap']['p90']} |")
    lines += [
        "",
        "### tick_ms.plan by plan_src",
        "",
        "| trip | plan_src | frames | plan med | n_cand med | n_eval med |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in s57.get("trips") or []:
        for src, group in (row.get("plan_by_src") or {}).items():
            lines.append(
                f"| {row['trip'].replace('s57_async2v2_', '')} | {src} "
                f"| {group['frames']} | {group['plan_med']} "
                f"| {group['n_cand_med']} | {group['n_eval_med']} |")
    lines += [
        "",
        "### refused_short_stop frames",
        "",
        "| trip | t | x | v | remaining | required | deficit "
        "| max stoppable v | plan_src |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in s57.get("trips") or []:
        for entry in row.get("refused_short_stop") or []:
            lines.append(
                f"| {entry['trip'].replace('s57_async2v2_', '')} "
                f"| {entry['t']} | {entry['x']:.1f} | {entry['speed_mps']} "
                f"| {entry['remaining_arc_m']} | {entry['required_stop_m']} "
                f"| {entry['deficit_m']} | {entry['max_stoppable_mps']} "
                f"| {entry['plan_src']} |")
    comparison = s57.get("comparison") or {}
    lines += [
        "",
        f"- speed model: `{S57_SPEED_MODEL}`",
        f"- existing reference `{repo_relative(S57_REF)}`: "
        f"present={comparison.get('reference_present')}, "
        f"matches={comparison.get('matches_existing')}",
    ]
    if comparison.get("mismatches"):
        lines.append("- mismatches: " + ", ".join(comparison["mismatches"]))
    lines += [
        "",
        "Run identity and SHA256 of the re-derivation inputs are in",
        "`diagnostics.json` / `run_identity.json`.",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    ap.add_argument("--base-dir", type=Path, default=ROUND2_BASE)
    args = ap.parse_args(argv)
    stamp = time.strftime("diagnostics_%Y%m%d_%H%M%S", time.localtime())
    out_dir = args.out_dir or (DEFAULT_OUT / stamp)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} already holds files")
    out_dir.mkdir(parents=True, exist_ok=True)

    ev.check_quiet_environment()
    eval_dir = args.eval_dir if args.eval_dir.is_absolute() \
        else (ROOT / args.eval_dir)
    base_dir = args.base_dir if args.base_dir.is_absolute() \
        else (ROOT / args.base_dir)
    summary_path = eval_dir / "summary.json"
    if not summary_path.is_file():
        raise SystemExit(f"missing frozen Round-2 eval summary: {summary_path}")
    frozen_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not frozen_summary.get("evaluation_completed"):
        raise SystemExit("frozen Round-2 eval is not completed")
    if ev.sha256_file(ev.DEPLOYED) != ev.DEPLOYED_SHA:
        raise SystemExit("deployed weights SHA256 changed")

    paths = round2_models(base_dir)
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise SystemExit(f"missing Round-2 checkpoints: {missing}")
    model_sha = {name: ev.sha256_file(path) for name, path in paths.items()}
    frozen_sha = frozen_summary.get("model_sha256") or {}
    for name, digest in model_sha.items():
        if frozen_sha.get(name) != digest:
            raise SystemExit(
                f"{name} checkpoint SHA256 differs from frozen eval summary")

    c2_evidence = archive_c2_evidence(frozen_summary, eval_dir)
    if c2_evidence["overlay_count"] != EXPECTED_C2_OVERLAYS:
        raise SystemExit(
            f"C2 overlay count {c2_evidence['overlay_count']} != "
            f"{EXPECTED_C2_OVERLAYS}")

    s57 = s57_decomposition()
    if S57_REF.is_file():
        ref = json.loads(S57_REF.read_text(encoding="utf-8"))
        s57["comparison"] = compare_s57(s57, ref)
        s57["comparison"]["reference_path"] = repo_relative(S57_REF)
        s57["comparison"]["reference_sha256"] = ev.sha256_file(S57_REF)
    else:
        s57["comparison"] = {
            "reference_present": False, "matches_existing": None,
            "mismatches": []}

    s51_paths, s51_ignored = s51_frame_paths()
    s51_identity = file_identity(s51_paths)
    s51_frames = load_s51_frames(s51_paths)
    if not S51_TRACE.is_file():
        raise SystemExit(f"missing s51 trace: {S51_TRACE}")
    trace_rows = [json.loads(line) for line in
                  S51_TRACE.read_text(encoding="utf-8").splitlines()
                  if line.strip()]
    if len(trace_rows) != EXPECTED_S51_FRAMES:
        raise SystemExit(
            f"s51 trace rows {len(trace_rows)} != {EXPECTED_S51_FRAMES}")

    p_fold_dirs = {name: [d for d in ev.P_FOLD if d.name == name]
                   for name in P_SPLIT_COUNTS}
    summary = {
        "completed": False,
        "diagnostic_only": True,
        "promotion_eligible": False,
        "no_criterion_changes": True,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv,
        "source_sha256": source_identity(),
        "environment": environment_flags(),
        "models": model_sha,
        "inputs": {
            "round2_eval": {
                "path": repo_relative(eval_dir),
                "summary_sha256": ev.sha256_file(summary_path),
            },
            "p_fold": {
                name: {"path": repo_relative(dirs[0]),
                       "frames": P_SPLIT_COUNTS[name]}
                for name, dirs in p_fold_dirs.items()
            },
            "s51_x236": {
                **s51_identity,
                "ignored_files": s51_ignored,
                "trace_path": repo_relative(S51_TRACE),
                "trace_rows": len(trace_rows),
                "trace_sha256": (ev.sha256_file(S51_TRACE)
                                 if S51_TRACE.is_file() else None),
                "pose_x_min": round(float(min(f["pos"][0]
                                              for f in s51_frames)), 4),
                "pose_x_max": round(float(max(f["pos"][0]
                                              for f in s51_frames)), 4),
            },
            "s57_async2v2": s57["inputs"],
        },
        "p_fold_split": {},
        "c2_evidence": c2_evidence,
        "s51_x236": {},
        "s57_async2v2": s57,
    }
    ev.write_json(out_dir / "summary.json", summary)
    ev.write_json(out_dir / "run_identity.json", identity_record(summary))

    from beamng_autopilot.vision.segmentation import Segmenter

    try:
        deployed_split = None
        for name, path in paths.items():
            print(f"[round2-diag] {name}: {path}", flush=True)
            seg = Segmenter(model_path=str(path))
            splits = p_fold_split_counts(seg)
            split_table = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
            for split_name, counts in splits.items():
                table = counts["table_true_rows_predicted_columns"]
                for r in range(3):
                    for c in range(3):
                        split_table[r][c] += int(table[r][c])
            combined = metrics_from_table(split_table, EXPECTED_P_FRAMES)
            frozen_counts = ((frozen_summary.get("class_counts") or {})
                             .get(name) or {}).get("sets", {}).get("P_fold")
            mismatches = compare_class_counts(
                combined, frozen_counts, f"{name} combined P_fold")
            if mismatches:
                raise ev.EvalIncomplete("; ".join(mismatches))
            if deployed_split is None:
                if name != "deployed":
                    raise ev.EvalIncomplete(
                        "deployed must be processed before candidates")
                deployed_split = splits
            criteria = {}
            split_pass = {}
            for split_name in P_SPLIT_COUNTS:
                result = split_criteria(splits[split_name],
                                        deployed_split[split_name])
                criteria[split_name] = result
                split_pass[split_name] = bool(result["pass"])
                dep_px = deployed_split[split_name]["bg_to_asphalt_px"]
                splits[split_name]["bg_to_asphalt_px_vs_deployed"] = int(
                    splits[split_name]["bg_to_asphalt_px"] - dep_px)
            summary["p_fold_split"][name] = {
                "sets": splits,
                "criteria": criteria,
                "split_c3_pass": split_pass,
                "combined_reproduced_frozen_P_fold": True,
            }
            for arm_name, evidence_on in (("evidence_off", False),
                                          ("evidence_on", True)):
                replay = replay_s51_model(
                    seg, s51_frames, enable_evidence=evidence_on)
                summary["s51_x236"].setdefault(name, {})[arm_name] = replay
                sm = replay["summary"]
                d = (sm.get("drivable") or {}).get("road_plane_eval") or {}
                print(
                    f"[round2-diag] {name} {arm_name}: paired="
                    f"{sm['paired_frames']} usable={sm['usable_frames']} "
                    f"c1 pass={d['c1']['pass_frames']}/{d['c1']['checked_frames']} "
                    f"c12 pass={d['c12']['pass_frames']}/{d['c12']['checked_frames']} "
                    f"flips={d['fail_to_pass_flips']}", flush=True)
            ev.write_json(out_dir / "summary.json", summary)
            del seg
    except (OSError, ValueError, RuntimeError) as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        ev.write_json(out_dir / "summary.json", summary)
        print(f"[round2-diag] INCOMPLETE: {exc}", file=sys.stderr)
        return 2

    summary["completed"] = True
    ev.write_json(out_dir / "summary.json", summary)
    (out_dir / "diagnostics.md").write_text(render(summary),
                                            encoding="utf-8")
    print(render(summary), flush=True)
    print(f"[round2-diag] written {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
