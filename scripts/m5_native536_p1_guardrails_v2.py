"""Versioned P1 scaleup guardrails v2 (frozen scripts remain untouched).

Adds the review-mandated hard gates on top of the frozen Pilot-2 truth
quality and lane-pose helpers:

* ``drive_in_lane=false`` routes require per-frame ``line_px_lower == 0``;
* any frame with ``line_px_lower > 0`` is checked against
  ``center_straddle_frac <= 0.25`` even when total ``line_px < 300`` and the
  value is always reported;
* single-centerline wrong-way gate: ``line_px_left == 0`` and
  ``line_lower_x_median > 0.58`` is a hard failure;
* half-road ``ROAD=0`` truncation diagnostic based on foreground-center road
  mask coverage, plus an offline frame scanner.

The module reuses the frozen ``v2`` metric/truth-quality functions without
modifying them, so old preregistrations and dataset bytes stay unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import m5_native536_p1_pilot_collect_v2 as v2  # noqa: E402

SCHEMA = "native536-p1-guardrails-v2"
LINE_CENTER_MAX_FRAC = 0.25
WRONG_WAY_LINE_LEFT_MAX_PX = 0
WRONG_WAY_LOWER_X_MEDIAN_GT = 0.58
LINE_LOWER_PRESENT_REASON = "line_lower_present_on_lane_off_route"
WRONG_WAY_REASON = "wrong_way_centerline_right_of_vehicle"
CENTER_STRADDLE_REASON = "centerline_straddle"

ROAD0_FOREGROUND_Y_START_FRAC = 0.72
ROAD0_FOREGROUND_X0_FRAC = 0.20
ROAD0_FOREGROUND_X1_FRAC = 0.80
ROAD0_MIN_FOREGROUND_CENTER_ROAD_FRAC = 0.60
ROAD0_LOWER_Y_START_FRAC = 0.55


def _float_or_none(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _safe_frac(mask: np.ndarray) -> float:
    return round(float(mask.mean()), 6) if mask.size else 0.0


def _add_reason(reasons: list[str], reason: str) -> None:
    if reason not in reasons:
        reasons.append(reason)


def evaluate_frame_guardrails(metrics: dict, mode: str,
                              headlights_verified: bool, *,
                              drive_in_lane: bool) -> dict:
    """Frozen truth quality plus the versioned per-frame hard gates."""
    base = v2.evaluate_truth_quality(metrics, mode, bool(headlights_verified))
    quality = dict(base)
    reasons = list(base.get("reasons") or [])
    line_lower = int(metrics.get("line_px_lower") or 0)
    line_left = int(metrics.get("line_px_left") or 0)
    lower_x = _float_or_none(metrics.get("line_lower_x_median"))
    straddle_raw = _float_or_none(metrics.get("center_straddle_frac"))
    straddle = straddle_raw if straddle_raw is not None else (
        1.0 if line_lower > 0 else 0.0)

    straddle_applied = line_lower > 0
    straddle_exceeded = bool(
        straddle_applied and straddle > LINE_CENTER_MAX_FRAC)
    if straddle_exceeded:
        _add_reason(reasons, CENTER_STRADDLE_REASON)

    wrong_way = bool(
        line_lower > 0
        and line_left <= WRONG_WAY_LINE_LEFT_MAX_PX
        and lower_x is not None
        and lower_x > WRONG_WAY_LOWER_X_MEDIAN_GT)
    if wrong_way:
        _add_reason(reasons, WRONG_WAY_REASON)

    no_line_ok = True
    if not bool(drive_in_lane):
        no_line_ok = line_lower == 0
        if not no_line_ok:
            _add_reason(reasons, LINE_LOWER_PRESENT_REASON)

    quality.update({
        "ok": not reasons,
        "reasons": reasons,
        "center_straddle_frac": round(float(straddle), 6),
        "line_px_lower": line_lower,
        "straddle_gate": {
            "applied": bool(straddle_applied),
            "threshold_max": LINE_CENTER_MAX_FRAC,
            "center_straddle_frac": round(float(straddle), 6),
            "exceeded": straddle_exceeded,
        },
        "wrong_way_gate": {
            "checked": bool(line_lower > 0),
            "rule": ("line_px_left == 0 and "
                     "line_lower_x_median > 0.58"),
            "line_px_left": line_left,
            "line_lower_x_median": lower_x,
            "threshold_gt": WRONG_WAY_LOWER_X_MEDIAN_GT,
            "flagged": wrong_way,
        },
        "lane_line_gate": {
            "drive_in_lane": bool(drive_in_lane),
            "checked": not bool(drive_in_lane),
            "rule": "line_px_lower == 0 when drive_in_lane=false",
            "line_px_lower": line_lower,
            "required_max": 0,
            "passed": bool(no_line_ok),
        },
        "guardrails_version": SCHEMA,
    })
    return quality


def evaluate_line_pose_guardrails(metrics: dict, drive_in_lane: bool,
                                  allow_no_line: bool = False) -> dict:
    """Frozen lane-pose gate plus the versioned straddle/wrong-way gates."""
    base = v2.evaluate_line_pose(
        metrics, bool(drive_in_lane), allow_no_line=allow_no_line)
    gate = dict(base)
    reasons = list(base.get("reasons") or [])
    line_lower = int(metrics.get("line_px_lower") or 0)
    line_left = int(metrics.get("line_px_left") or 0)
    lower_x = _float_or_none(metrics.get("line_lower_x_median"))
    straddle_raw = _float_or_none(metrics.get("center_straddle_frac"))
    straddle = straddle_raw if straddle_raw is not None else (
        1.0 if line_lower > 0 else 0.0)
    straddle_applied = line_lower > 0
    straddle_exceeded = bool(
        straddle_applied and straddle > LINE_CENTER_MAX_FRAC)
    if straddle_exceeded:
        _add_reason(reasons, CENTER_STRADDLE_REASON)
    wrong_way = bool(
        line_lower > 0
        and line_left <= WRONG_WAY_LINE_LEFT_MAX_PX
        and lower_x is not None
        and lower_x > WRONG_WAY_LOWER_X_MEDIAN_GT)
    if wrong_way:
        _add_reason(reasons, WRONG_WAY_REASON)
    gate.update({
        "ok": not reasons,
        "reasons": reasons,
        "center_straddle_frac": round(float(straddle), 6),
        "line_px_lower": line_lower,
        "straddle_gate": {
            "applied": bool(straddle_applied),
            "threshold_max": LINE_CENTER_MAX_FRAC,
            "center_straddle_frac": round(float(straddle), 6),
            "exceeded": straddle_exceeded,
        },
        "wrong_way_gate": {
            "checked": bool(line_lower > 0),
            "rule": ("line_px_left == 0 and "
                     "line_lower_x_median > 0.58"),
            "line_px_left": line_left,
            "line_lower_x_median": lower_x,
            "threshold_gt": WRONG_WAY_LOWER_X_MEDIAN_GT,
            "flagged": wrong_way,
        },
        "guardrails_version": SCHEMA,
    })
    return gate


def evaluate_lane_pose_sequence_guardrails(samples: list[dict],
                                           drive_in_lane: bool) -> dict:
    results = []
    reasons = []
    for i, metrics in enumerate(samples or []):
        gate = evaluate_line_pose_guardrails(
            metrics, bool(drive_in_lane),
            allow_no_line=not bool(drive_in_lane))
        if gate["reasons"]:
            reasons.extend(f"sample_{i}:{r}" for r in gate["reasons"])
        results.append(gate)
    if not results:
        reasons.append("no_lane_samples")
    return {
        "ok": not reasons,
        "reasons": reasons,
        "drive_in_lane": bool(drive_in_lane),
        "samples": results,
        "count": len(results),
        "guardrails_version": SCHEMA,
    }


def diagnose_road0_truncation(colour, label) -> dict:
    """Diagnostic for half-road ``ROAD=0`` truncation in the foreground view.

    The primary trigger is low ROAD coverage in the foreground center window
    (y >= 0.72h, x in [0.20w, 0.80w]), where a camera mounted on the vehicle
    normally sees the driven road surface.  Coarse lower-band geometry and
    left/right split fractions are reported as supporting evidence.
    """
    lab = np.asarray(label)
    if lab.ndim != 2:
        raise ValueError(f"label must be 2-D, got shape {lab.shape}")
    h, w = lab.shape
    y0 = int(h * ROAD0_LOWER_Y_START_FRAC)
    lower = lab[y0:, :]
    road = (lower == 1)
    xmid = w // 2
    left_frac = _safe_frac(lower[:, :xmid] == 1)
    right_frac = _safe_frac(lower[:, xmid:] == 1)
    lower_road_frac = _safe_frac(road)

    fy0 = int(h * ROAD0_FOREGROUND_Y_START_FRAC)
    fx0 = int(w * ROAD0_FOREGROUND_X0_FRAC)
    fx1 = int(w * ROAD0_FOREGROUND_X1_FRAC)
    foreground = lab[fy0:, fx0:fx1]
    foreground_frac = _safe_frac(foreground == 1)

    grid = []
    rows = 3
    cols = 4
    lh, lw = road.shape
    for r in range(rows):
        row = []
        ry0 = r * lh // rows
        ry1 = (r + 1) * lh // rows
        for c in range(cols):
            cx0 = c * lw // cols
            cx1 = (c + 1) * lw // cols
            row.append(_safe_frac(road[ry0:ry1, cx0:cx1]))
        grid.append(row)

    half_split_asymmetry = bool(
        abs(left_frac - right_frac) >= 0.50
        and max(left_frac, right_frac) >= 0.60
        and min(left_frac, right_frac) <= 0.25)
    low_foreground = bool(
        foreground_frac < ROAD0_MIN_FOREGROUND_CENTER_ROAD_FRAC)
    colour_arr = np.asarray(colour)
    return {
        "schema": SCHEMA,
        "label_shape": [int(h), int(w)],
        "colour_shape": list(colour_arr.shape),
        "foreground_center_road_frac": foreground_frac,
        "lower_band_road_frac": lower_road_frac,
        "lower_left_road_frac": left_frac,
        "lower_right_road_frac": right_frac,
        "half_split_asymmetry": half_split_asymmetry,
        "coarse_lower_grid_3x4_road_frac": grid,
        "thresholds": {
            "lower_y_start_frac": ROAD0_LOWER_Y_START_FRAC,
            "foreground_y_start_frac": ROAD0_FOREGROUND_Y_START_FRAC,
            "foreground_x_frac": [ROAD0_FOREGROUND_X0_FRAC,
                                  ROAD0_FOREGROUND_X1_FRAC],
            "min_foreground_center_road_frac":
                ROAD0_MIN_FOREGROUND_CENTER_ROAD_FRAC,
        },
        "low_foreground_road_coverage": low_foreground,
        "suspect_road0_truncation": low_foreground,
    }


def scan_road0_truncation(frame_paths: list[Path]) -> dict:
    """Offline diagnostic scan over explicit npz frame paths."""
    rows = []
    flagged = []
    for path in frame_paths:
        path = Path(path)
        with np.load(path, allow_pickle=True) as z:
            colour = np.asarray(z["colour"], dtype=np.uint8)
            label = np.asarray(z["label"], dtype=np.uint8)
        diag = diagnose_road0_truncation(colour, label)
        rows.append({
            "path": path.as_posix(),
            "foreground_center_road_frac":
                diag["foreground_center_road_frac"],
            "lower_band_road_frac": diag["lower_band_road_frac"],
            "suspect_road0_truncation":
                diag["suspect_road0_truncation"],
        })
        if diag["suspect_road0_truncation"]:
            flagged.append(path.as_posix())
    return {
        "schema": SCHEMA,
        "mode": "offline_road0_truncation_scan",
        "frames_total": len(rows),
        "frames_flagged": len(flagged),
        "flagged_paths": flagged,
        "thresholds": {
            "foreground_y_start_frac": ROAD0_FOREGROUND_Y_START_FRAC,
            "foreground_x_frac": [ROAD0_FOREGROUND_X0_FRAC,
                                  ROAD0_FOREGROUND_X1_FRAC],
            "min_foreground_center_road_frac":
                ROAD0_MIN_FOREGROUND_CENTER_ROAD_FRAC,
        },
        "frames": rows,
    }


def _collect_npz(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file() and p.suffix.lower() == ".npz":
            out.append(p)
        elif p.is_dir():
            out.extend(sorted(p.rglob("frame_*.npz")))
        else:
            raise FileNotFoundError(f"not a frame or directory: {p}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--paths", nargs="+", type=Path, required=True,
                    help="explicit frame .npz files or frame directories")
    ap.add_argument("--out", type=Path, default=None,
                    help="optional new JSON output path (refuses overwrite)")
    args = ap.parse_args(argv)
    try:
        frames = _collect_npz(args.paths)
        report = scan_road0_truncation(frames)
        print(f"[guardrails-v2] frames={report['frames_total']} "
              f"flagged={report['frames_flagged']}")
        if args.out is not None:
            out = args.out.resolve()
            if out.exists():
                raise RuntimeError(f"refusing to overwrite {out}")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps(report, indent=1, ensure_ascii=False) + "\n",
                encoding="utf-8")
            print(f"[guardrails-v2] wrote {out}")
    except Exception as exc:                      # noqa: BLE001
        print(f"[guardrails-v2] ERROR: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
