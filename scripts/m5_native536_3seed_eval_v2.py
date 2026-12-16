"""Versioned native-536 three-seed evaluator v2 (C2 independent-truth gate).

Protocol: ``docs/T16_NATIVE536_C2_V2_GATE_PREREG_20261216.md``.

The frozen ``scripts/m5_native536_3seed_eval.py`` and all Round-1/Round-2
artifacts are never modified.  This versioned successor keeps C1, C3, C4
and the C2 absolute floor ``|C_i^{road}| >= 36/60`` unchanged, and replaces
only the legacy "relative to deployed class-1 cells" C2 promotion decision
with the independent engine-truth gate:

* ``T_i`` comes from the frozen ``DecalRoad`` geometry snapshot (same
  deterministic construction audited in ``audit_20261215_193254``);
* ``C_i^{paved} = class 1|2`` after ``strip_soil_from_road`` projection;
* ``mean(paved_coverage) >= 0.98``, ``min(paved_coverage) >= 0.90``,
  ``truth_missing_total <= 20``, ``paved_outside_total <= 370``,
  ``paved_outside_max <= 30``, ``unknown_frames == 0``;
* out-of-band f56/grass linkage stays frozen: ``f56 grass <= 0.14`` and
  ``grass_max <= 0.18``;
* legacy relative-C2 columns remain in the report as read-only history.

``--calibrate-deployed`` runs one read-only calibration self-check with only
the deployed checkpoint and verifies exact per-frame equality with the
frozen truth audit summary.  It never evaluates new candidates, never
trains, and never changes Round-1/Round-2 verdicts.  Missing frames, NaNs,
non-finite values, changed frozen files or truth UNKNOWN fail closed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for _path in (str(ROOT), str(SCRIPTS)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import m5_native536_3seed_eval as ev  # noqa: E402
import m5_native536_c2_truth_audit as ta  # noqa: E402

V2_PREREG_DOC = (ROOT / "docs"
                 / "T16_NATIVE536_C2_V2_GATE_PREREG_20261216.md")
TRUTH_AUDIT_DIR = (ROOT / "logs" / "experiments"
                   / "native536_c2_truth_audit" / "audit_20261215_193254")
TRUTH_AUDIT_SUMMARY = TRUTH_AUDIT_DIR / "summary.json"
TRUTH_AUDIT_SUMMARY_SHA = (
    "15910091455e1fe96ce87512c344c5b7037d169850ee46a513df28946e5b38c0")
TRUTH_AUDIT_MANIFEST = TRUTH_AUDIT_DIR / "truth_manifest.json"
TRUTH_AUDIT_MANIFEST_SHA = (
    "174bdc521a16e9a83377948b0b33f0e527cfae8b0192d56bef6ecd26d91ba84b")
TRUTH_AUDIT_RUN_IDENTITY = TRUTH_AUDIT_DIR / "run_identity.json"
TRUTH_AUDIT_RUN_IDENTITY_SHA = (
    "1bbbd514f057d31d05f3c9aeaa53c1155e22a674d784da9a14a539e9c1a150c7")
GEOMETRY_SNAPSHOT = (ROOT / "logs" / "experiments" / "native536_c2_truth"
                     / "road_geometry_east_coast_usa.json")
GEOMETRY_SHA = (
    "8b2941523128c32858f58258d771df71aee0d22a0e68569b39e4a42ad3c0f003")
OLD_EVAL_SCRIPT = ROOT / "scripts" / "m5_native536_3seed_eval.py"
OLD_EVAL_SHA = (
    "da52666864631d82531cd4cf54fbb829a7c44840f99a7c479ec3633b7c168f09")
TRUTH_AUDIT_SCRIPT = ROOT / "scripts" / "m5_native536_c2_truth_audit.py"
TRUTH_AUDIT_SHA = (
    "9009317044363ae081a47781bdcafc63968ea0d3f17985ac0b1d49d6c989861e")
CALIBRATION_BASE = (ROOT / "logs" / "experiments"
                    / "native536_c2_v2_calibration")

# Frozen C2 v2 gate thresholds (see prereg doc; never relaxed after results).
C2_V2_TRUTH_FRAMES = len(ev.C2_FRAMES)
C2_V2_UNKNOWN_FRAMES_MAX = 0
C2_V2_MEAN_PAVED_COVERAGE_MIN = 0.98
C2_V2_MIN_PAVED_COVERAGE_MIN = 0.90
C2_V2_TRUTH_MISSING_TOTAL_MAX = 20
C2_V2_PAVED_OUTSIDE_TOTAL_MAX = 370
C2_V2_PAVED_OUTSIDE_MAX_MAX = 30
C2_V2_F56_GRASS_MAX = 0.14
C2_V2_GRASS_MAX_MAX = 0.18
C2_V2_ROAD_CELLS_MIN = 36
TOL = 1e-9

C2_V2_THRESHOLDS = {
    "unknown_frames_max": C2_V2_UNKNOWN_FRAMES_MAX,
    "road_cells_min_per_frame": C2_V2_ROAD_CELLS_MIN,
    "mean_paved_coverage_min": C2_V2_MEAN_PAVED_COVERAGE_MIN,
    "min_paved_coverage_min": C2_V2_MIN_PAVED_COVERAGE_MIN,
    "truth_missing_total_max": C2_V2_TRUTH_MISSING_TOTAL_MAX,
    "paved_outside_total_max": C2_V2_PAVED_OUTSIDE_TOTAL_MAX,
    "paved_outside_max_max": C2_V2_PAVED_OUTSIDE_MAX_MAX,
    "f56_grass_max": C2_V2_F56_GRASS_MAX,
    "grass_max_max": C2_V2_GRASS_MAX_MAX,
}
C2_ROW_NUMERIC = (
    "truth_cells", "road_cells", "paved_cells", "road_coverage",
    "paved_coverage", "road_outside", "paved_outside", "truth_missing",
    "road_precision_vs_truth", "paved_precision_vs_truth",
)


class EvalV2Incomplete(RuntimeError):
    """Measurement cannot be trusted; fail closed (never looks like a pass)."""


def sha256_file(path: Path) -> str:
    return ev.sha256_file(path)


def require_frozen_file(path: Path, expected_sha: str, label: str) -> None:
    if not Path(path).is_file():
        raise EvalV2Incomplete(f"missing frozen {label}: {path}")
    digest = sha256_file(Path(path))
    if digest != expected_sha:
        raise EvalV2Incomplete(
            f"frozen {label} SHA256 changed: {digest} != {expected_sha}")


def require_frozen_dependencies() -> dict:
    require_frozen_file(OLD_EVAL_SCRIPT, OLD_EVAL_SHA, "legacy evaluator")
    require_frozen_file(TRUTH_AUDIT_SCRIPT, TRUTH_AUDIT_SHA,
                        "truth audit script")
    require_frozen_file(GEOMETRY_SNAPSHOT, GEOMETRY_SHA,
                        "road geometry snapshot")
    require_frozen_file(TRUTH_AUDIT_SUMMARY, TRUTH_AUDIT_SUMMARY_SHA,
                        "truth audit summary")
    require_frozen_file(TRUTH_AUDIT_MANIFEST, TRUTH_AUDIT_MANIFEST_SHA,
                        "truth audit manifest")
    require_frozen_file(TRUTH_AUDIT_RUN_IDENTITY,
                        TRUTH_AUDIT_RUN_IDENTITY_SHA,
                        "truth audit run identity")
    return {
        "legacy_evaluator_sha256": OLD_EVAL_SHA,
        "truth_audit_script_sha256": TRUTH_AUDIT_SHA,
        "geometry_sha256": GEOMETRY_SHA,
        "truth_audit_summary_sha256": TRUTH_AUDIT_SUMMARY_SHA,
        "truth_audit_manifest_sha256": TRUTH_AUDIT_MANIFEST_SHA,
        "truth_audit_run_identity_sha256": TRUTH_AUDIT_RUN_IDENTITY_SHA,
    }


def _finite_number(value: object) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _finite_float(value: object, label: str) -> float:
    if not _finite_number(value):
        raise EvalV2Incomplete(f"{label} is non-finite: {value!r}")
    return float(value)


def _finite_int(value: object, label: str) -> int:
    if isinstance(value, bool):
        raise EvalV2Incomplete(f"{label} must be an integer: {value!r}")
    if isinstance(value, float):
        if not math.isfinite(value) or abs(value - round(value)) > 1e-9:
            raise EvalV2Incomplete(f"{label} is not an integer: {value!r}")
        value = int(round(value))
    if not isinstance(value, int):
        raise EvalV2Incomplete(f"{label} is not an integer: {value!r}")
    return value


def _normalize_c2_rows(rows: object) -> dict[int, dict]:
    if isinstance(rows, dict):
        raw = {}
        for key, row in rows.items():
            try:
                index = int(key)
            except (TypeError, ValueError) as exc:
                raise EvalV2Incomplete(
                    f"C2 v2 row key is not an integer: {key!r}") from exc
            if index in raw:
                raise EvalV2Incomplete(f"duplicate C2 v2 frame {index}")
            raw[index] = row
    elif isinstance(rows, list):
        raw = {}
        for row in rows:
            if not isinstance(row, dict):
                raise EvalV2Incomplete("C2 v2 row is not an object")
            index = _finite_int(row.get("frame"), "C2 v2 frame")
            if index in raw:
                raise EvalV2Incomplete(f"duplicate C2 v2 frame {index}")
            raw[index] = row
    else:
        raise EvalV2Incomplete("C2 v2 rows must be a dict or list")
    expected = set(ev.C2_FRAMES)
    if set(raw) != expected:
        missing = sorted(expected - set(raw))
        extra = sorted(set(raw) - expected)
        raise EvalV2Incomplete(
            f"C2 v2 frames mismatch; missing={missing}, extra={extra}")
    out: dict[int, dict] = {}
    for index in ev.C2_FRAMES:
        row = raw[index]
        if not isinstance(row, dict):
            raise EvalV2Incomplete(f"C2 v2 frame {index} row is not an object")
        out[index] = row
    return out


def _extract_f56(f56: object) -> tuple[float, float]:
    if not isinstance(f56, dict):
        raise EvalV2Incomplete("f56 summary is missing/not an object")
    f56_frame = f56.get("f56")
    if not isinstance(f56_frame, dict):
        raise EvalV2Incomplete("f56 frame 56 row is missing")
    grass_f56 = _finite_float(f56_frame.get("grass"), "f56 frame 56 grass")
    grass_max = _finite_float(f56.get("grass_max"), "grass_max")
    if grass_f56 < 0.0 or grass_max < 0.0:
        raise EvalV2Incomplete("f56 grass metrics must be non-negative")
    return grass_f56, grass_max


def c2_v2_gate(rows: object, unknown_frames: int, f56: object) -> dict:
    """Apply the frozen C2 v2 gate; return metrics, thresholds, failures."""
    normalized = _normalize_c2_rows(rows)
    unknown = _finite_int(unknown_frames, "unknown_frames")
    if unknown < 0:
        raise EvalV2Incomplete("unknown_frames must be non-negative")
    if unknown > C2_V2_TRUTH_FRAMES:
        raise EvalV2Incomplete(
            f"unknown_frames={unknown} exceeds {C2_V2_TRUTH_FRAMES}")
    grass_f56, grass_max = _extract_f56(f56)

    road_cells = {}
    paved_coverage = {}
    truth_missing = {}
    paved_outside = {}
    for index in ev.C2_FRAMES:
        row = normalized[index]
        road = _finite_int(row.get("road_cells"),
                           f"frame {index} road_cells")
        if not 0 <= road <= 60:
            raise EvalV2Incomplete(f"frame {index} road_cells={road} "
                                   "outside [0,60]")
        cov = _finite_float(row.get("paved_coverage"),
                            f"frame {index} paved_coverage")
        if not 0.0 <= cov <= 1.0:
            raise EvalV2Incomplete(f"frame {index} paved_coverage={cov} "
                                   "outside [0,1]")
        missing = _finite_int(row.get("truth_missing"),
                              f"frame {index} truth_missing")
        outside = _finite_int(row.get("paved_outside"),
                              f"frame {index} paved_outside")
        if not 0 <= missing <= 60 or not 0 <= outside <= 60:
            raise EvalV2Incomplete(
                f"frame {index} truth_missing/paved_outside out of [0,60]")
        road_cells[index] = road
        paved_coverage[index] = cov
        truth_missing[index] = missing
        paved_outside[index] = outside

    mean_cov = float(np.mean([paved_coverage[i] for i in ev.C2_FRAMES]))
    min_cov = float(np.min([paved_coverage[i] for i in ev.C2_FRAMES]))
    if not (_finite_number(mean_cov) and _finite_number(min_cov)):
        raise EvalV2Incomplete("computed non-finite paved coverage")
    missing_total = int(sum(truth_missing.values()))
    outside_total = int(sum(paved_outside.values()))
    outside_max = int(max(paved_outside.values()))
    road_min = int(min(road_cells.values()))
    below_floor = [i for i in ev.C2_FRAMES
                   if road_cells[i] < C2_V2_ROAD_CELLS_MIN]

    failures = []
    if unknown != C2_V2_UNKNOWN_FRAMES_MAX:
        failures.append(
            f"unknown_frames={unknown} != {C2_V2_UNKNOWN_FRAMES_MAX}")
    if below_floor:
        failures.append(
            f"road_cells_below_{C2_V2_ROAD_CELLS_MIN}: {below_floor}")
    if mean_cov < C2_V2_MEAN_PAVED_COVERAGE_MIN - TOL:
        failures.append(
            f"mean_paved_coverage={mean_cov:.6f} < "
            f"{C2_V2_MEAN_PAVED_COVERAGE_MIN}")
    if min_cov < C2_V2_MIN_PAVED_COVERAGE_MIN - TOL:
        failures.append(
            f"min_paved_coverage={min_cov:.6f} < "
            f"{C2_V2_MIN_PAVED_COVERAGE_MIN}")
    if missing_total > C2_V2_TRUTH_MISSING_TOTAL_MAX:
        failures.append(
            f"truth_missing_total={missing_total} > "
            f"{C2_V2_TRUTH_MISSING_TOTAL_MAX}")
    if outside_total > C2_V2_PAVED_OUTSIDE_TOTAL_MAX:
        failures.append(
            f"paved_outside_total={outside_total} > "
            f"{C2_V2_PAVED_OUTSIDE_TOTAL_MAX}")
    if outside_max > C2_V2_PAVED_OUTSIDE_MAX_MAX:
        failures.append(
            f"paved_outside_max={outside_max} > "
            f"{C2_V2_PAVED_OUTSIDE_MAX_MAX}")
    if grass_f56 > C2_V2_F56_GRASS_MAX + TOL:
        failures.append(
            f"f56_grass={grass_f56:.6f} > {C2_V2_F56_GRASS_MAX}")
    if grass_max > C2_V2_GRASS_MAX_MAX + TOL:
        failures.append(
            f"grass_max={grass_max:.6f} > {C2_V2_GRASS_MAX_MAX}")

    return {
        "pass": not failures,
        "failures": failures,
        "thresholds": dict(C2_V2_THRESHOLDS),
        "metrics": {
            "frames": len(ev.C2_FRAMES),
            "unknown_frames": unknown,
            "road_cells_min": road_min,
            "road_cells_below_floor_frames": below_floor,
            "mean_paved_coverage": mean_cov,
            "min_paved_coverage": min_cov,
            "truth_missing_total": missing_total,
            "paved_outside_total": outside_total,
            "paved_outside_max": outside_max,
            "f56_grass": grass_f56,
            "grass_max": grass_max,
        },
    }


def legacy_c2_read_only(rows: object, deployed_rows: object) -> dict:
    """Read-only legacy relative-to-deployed C2 comparison (not a gate)."""
    normalized = _normalize_c2_rows(rows)
    deployed = _normalize_c2_rows(deployed_rows)
    cells = {}
    deployed_cells = {}
    for index in ev.C2_FRAMES:
        cells[index] = _finite_int(
            normalized[index].get("road_cells"),
            f"frame {index} road_cells")
        deployed_cells[index] = _finite_int(
            deployed[index].get("road_cells"),
            f"frame {index} deployed road_cells")
    bad = ta.legacy_c2_bad(cells, deployed_cells)
    return {
        "pass": not bad,
        "bad": bad,
        "note": ("legacy relative-to-deployed C2 is kept read-only; "
                 "it does not decide the v2 promotion verdict"),
    }


def promotion_verdict_v2(criteria: dict) -> tuple[bool, list[str]]:
    """Only the three primary ``checkpoint_last`` models decide promotion."""
    failures = []
    for seed in ev.SEEDS:
        name = f"s{seed}_last"
        for criterion in ("1", "2", "3"):
            if not criteria[name][criterion]["pass"]:
                failures.append(f"{name} C{criterion} FAIL")
    if not criteria["_c4"]["pass"]:
        for pair, row in criteria["_c4"]["pairs"].items():
            if not row["pass"]:
                failures.append(
                    f"last C4 {pair} |diff|={row['abs_diff']:.6f}")
    return not failures, failures


def aggregate_c2(rows: object) -> dict:
    normalized = _normalize_c2_rows(rows)
    paved_cov = [float(normalized[i]["paved_coverage"])
                 for i in ev.C2_FRAMES]
    road_cov = [float(normalized[i]["road_coverage"])
                for i in ev.C2_FRAMES]
    out = {
        "frames": len(ev.C2_FRAMES),
        "paved_coverage_mean": float(np.mean(paved_cov)),
        "paved_coverage_min": float(np.min(paved_cov)),
        "paved_coverage_max": float(np.max(paved_cov)),
        "road_coverage_mean": float(np.mean(road_cov)),
        "road_coverage_min": float(np.min(road_cov)),
        "paved_outside_total": int(sum(
            int(normalized[i]["paved_outside"]) for i in ev.C2_FRAMES)),
        "paved_outside_max": int(max(
            int(normalized[i]["paved_outside"]) for i in ev.C2_FRAMES)),
        "road_outside_total": int(sum(
            int(normalized[i]["road_outside"]) for i in ev.C2_FRAMES)),
        "road_outside_max": int(max(
            int(normalized[i]["road_outside"]) for i in ev.C2_FRAMES)),
        "truth_missing_total": int(sum(
            int(normalized[i]["truth_missing"]) for i in ev.C2_FRAMES)),
        "road_cells_min": int(min(
            int(normalized[i]["road_cells"]) for i in ev.C2_FRAMES)),
        "road_cells_max": int(max(
            int(normalized[i]["road_cells"]) for i in ev.C2_FRAMES)),
        "paved_cells_min": int(min(
            int(normalized[i]["paved_cells"]) for i in ev.C2_FRAMES)),
        "paved_cells_max": int(max(
            int(normalized[i]["paved_cells"]) for i in ev.C2_FRAMES)),
    }
    for key, value in out.items():
        if key != "frames" and not _finite_number(value):
            raise EvalV2Incomplete(f"non-finite aggregate {key}")
    return out


# ---------------------------------------------------------------------------
# Frozen truth / model projection
# ---------------------------------------------------------------------------

def _load_truth_audit() -> tuple[dict, dict]:
    summary = json.loads(TRUTH_AUDIT_SUMMARY.read_text(encoding="utf-8"))
    manifest = json.loads(TRUTH_AUDIT_MANIFEST.read_text(encoding="utf-8"))
    if summary.get("diagnostic_only") is not True or \
            summary.get("promotion_eligible") is not False:
        raise EvalV2Incomplete("truth audit summary flags changed")
    if summary.get("geometry", {}).get("sha256") != GEOMETRY_SHA:
        raise EvalV2Incomplete("truth audit summary geometry SHA differs")
    expected_frames = summary.get("inputs", {}).get("frames_43", {}) \
        .get("sha256")
    if expected_frames != ta.C2_43_IDENTITY_SHA:
        raise EvalV2Incomplete("truth audit summary 43-frame identity differs")
    if summary.get("inputs", {}).get("s51_69_identity_sha256") != \
            ta.S51_69_IDENTITY_SHA:
        raise EvalV2Incomplete("truth audit summary 69-frame identity differs")
    return summary, manifest


def build_frozen_truth(frames: list[dict], parsed: dict,
                       audit_summary: dict,
                       audit_manifest: dict) -> dict[int, dict]:
    """Deterministic T_i for all C2 frames, cross-checked against audit."""
    manifest_frames = {
        int(row["frame"]): row
        for row in (audit_manifest.get("truth_frames") or [])}
    if set(manifest_frames) != set(ev.C2_FRAMES):
        raise EvalV2Incomplete("truth manifest frames mismatch")
    truth_by_frame: dict[int, dict] = {}
    for sample in frames:
        index = int(sample["frame_index"])
        pos = np.asarray(sample["pos"], dtype=float)
        heading = float(sample["heading"])
        first = ta.compute_truth_grid(parsed, pos, heading)
        second = ta.compute_truth_grid(parsed, pos, heading)
        if not np.array_equal(first["truth_grid"], second["truth_grid"]) or \
                not np.array_equal(first["truth_band"],
                                   second["truth_band"]):
            raise EvalV2Incomplete(
                f"non-deterministic truth grid at frame {index}")
        entries = ta.cell_entries(first["truth_band"], first["grid"])
        if len(entries) != first["truth_cells"]:
            raise EvalV2Incomplete(f"truth cell count mismatch f{index}")
        digest = ta.truth_band_hash(entries)
        manifest_row = manifest_frames[index]
        if int(manifest_row.get("truth_cells", -1)) != first["truth_cells"]:
            raise EvalV2Incomplete(
                f"truth cells differ from frozen manifest at f{index}")
        if manifest_row.get("truth_band_sha256") != digest:
            raise EvalV2Incomplete(
                f"truth band SHA differs from frozen manifest at f{index}")
        frozen_row = (audit_summary.get("models", {})
                      .get("deployed", {}).get("c2", {})
                      .get(str(index), {}))
        if int(frozen_row.get("truth_cells", -1)) != first["truth_cells"]:
            raise EvalV2Incomplete(
                f"truth cells differ from frozen audit at f{index}")
        truth_by_frame[index] = first
    return truth_by_frame


def evaluate_c2_model(seg, frames: list[dict],
                      truth_by_frame: dict[int, dict],
                      keep_masks_for: set[int] | None = None) -> tuple[dict, dict]:
    """Compute per-frame C2 v2 metrics for one Segmenter.

    Returns ``(rows, masks)`` where rows use the frozen band_metrics fields
    and masks optionally retain truth/paved/missing/outside masks for
    overlays.
    """
    rows: dict[int, dict] = {}
    masks: dict[int, dict] = {}
    keep = set(keep_masks_for or ())
    for sample in frames:
        index = int(sample["frame_index"])
        frame = sample["frame"]
        pos = np.asarray(sample["pos"], dtype=float)
        heading = float(sample["heading"])
        road_mask, paved_mask = ta.model_prediction_masks(seg, frame)
        road_grid = ta.project_mask(road_mask, sample["cam"], pos, heading)
        paved_grid = ta.project_mask(paved_mask, sample["cam"], pos, heading)
        truth_band = truth_by_frame[index]["truth_band"]
        band = truth_by_frame[index]["band"]
        metrics = ta.band_metrics(truth_band, road_grid, paved_grid, band)
        missing_mask = metrics.pop("missing_mask")
        paved_cells_band = ((np.asarray(paved_grid.drivable) > 0) & band)
        outside_mask = (paved_cells_band & ~truth_band.astype(bool))
        rows[index] = metrics
        if index in keep:
            masks[index] = {
                "truth_band": truth_band.copy(),
                "band": band.copy(),
                "paved_band": paved_cells_band.copy(),
                "missing_in_truth": missing_mask.copy(),
                "paved_outside": outside_mask.copy(),
            }
    return rows, masks


# ---------------------------------------------------------------------------
# Overlay rendering (fixed RGB -> BGR conversion for cv2.imwrite)
# ---------------------------------------------------------------------------

COLOR_BG = (24, 24, 24)
COLOR_TRUTH = (0, 200, 70)
COLOR_CANDIDATE = (40, 120, 255)
COLOR_MISSING = (235, 35, 35)
COLOR_OUTSIDE = (255, 140, 0)
COLOR_BAND = (255, 220, 0)
CELL_PX = 5
PANEL_SIZE = 403
GRID_PX = 60 * CELL_PX
GRID_OX = (PANEL_SIZE - GRID_PX) // 2
GRID_OY = (PANEL_SIZE - GRID_PX) // 2 + 8
TITLE_BAR = 24


def _fill_cells(canvas: np.ndarray, mask: np.ndarray | None,
                colour: tuple[int, int, int]) -> None:
    if mask is None:
        return
    arr = np.asarray(mask, dtype=bool)
    if arr.shape != (60, 60):
        raise EvalV2Incomplete(
            f"BEV overlay mask shape {arr.shape} != (60,60)")
    for row, col in zip(*np.nonzero(arr)):
        x0 = GRID_OX + int(col) * CELL_PX
        y0 = GRID_OY + int(row) * CELL_PX
        canvas[y0:y0 + CELL_PX, x0:x0 + CELL_PX] = colour


def bev_panel_rgb(*, truth: np.ndarray | None = None,
                  candidate: np.ndarray | None = None,
                  missing_in_truth: np.ndarray | None = None,
                  outside_truth: np.ndarray | None = None,
                  title: str = "") -> np.ndarray:
    """Render a 60x60 BEV panel in RGB channel order."""
    from PIL import Image, ImageDraw
    canvas = np.zeros((PANEL_SIZE, PANEL_SIZE, 3), dtype=np.uint8)
    canvas[:, :] = COLOR_BG
    _fill_cells(canvas, truth, COLOR_TRUTH)
    _fill_cells(canvas, candidate, COLOR_CANDIDATE)
    _fill_cells(canvas, missing_in_truth, COLOR_MISSING)
    _fill_cells(canvas, outside_truth, COLOR_OUTSIDE)
    # Frozen band rectangle: rows 10..19, cols 27..32 in the 60x60 grid.
    x0 = GRID_OX + 27 * CELL_PX
    x1 = GRID_OX + 33 * CELL_PX - 1
    y0 = GRID_OY + 10 * CELL_PX
    y1 = GRID_OY + 20 * CELL_PX - 1
    canvas[y0:y0 + 1, x0:x1 + 1] = COLOR_BAND
    canvas[y1:y1 + 1, x0:x1 + 1] = COLOR_BAND
    canvas[y0:y1 + 1, x0:x0 + 1] = COLOR_BAND
    canvas[y0:y1 + 1, x1:x1 + 1] = COLOR_BAND
    if title:
        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, PANEL_SIZE, TITLE_BAR), fill=(0, 0, 0))
        draw.text((6, 5), title, fill=(235, 235, 235))
        canvas = np.asarray(img, dtype=np.uint8).copy()
    return canvas


def render_c2_v2_overlay(frame: np.ndarray, truth_band: np.ndarray,
                         candidate_paved_band: np.ndarray,
                         missing_in_truth: np.ndarray,
                         outside_truth: np.ndarray,
                         title: str = "") -> np.ndarray:
    """Return a 2x2 RGB overlay: original, truth, candidate, differences."""
    from PIL import Image, ImageDraw
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or \
            frame.shape[2] != 3:
        raise EvalV2Incomplete("overlay frame must be HxWx3 RGB")
    h, w = frame.shape[:2]
    original = Image.fromarray(np.ascontiguousarray(frame, dtype=np.uint8))
    draw = ImageDraw.Draw(original)
    draw.rectangle((0, 0, w, TITLE_BAR), fill=(0, 0, 0))
    draw.text((6, 5), title or "original", fill=(235, 235, 235))
    panels = [
        np.asarray(original, dtype=np.uint8),
        bev_panel_rgb(truth=truth_band, title="truth T_i (green)"),
        bev_panel_rgb(candidate=candidate_paved_band,
                      title="candidate C_paved (blue)"),
        bev_panel_rgb(truth=truth_band, missing_in_truth=missing_in_truth,
                      outside_truth=outside_truth,
                      title="missing red / outside orange"),
    ]
    # Pad original panel to 403x403 so the 2x2 canvas is rectangular.
    if panels[0].shape[:2] != (PANEL_SIZE, PANEL_SIZE):
        padded = np.zeros((PANEL_SIZE, PANEL_SIZE, 3), dtype=np.uint8)
        padded[:, :] = COLOR_BG
        hh = min(h, PANEL_SIZE)
        ww = min(w, PANEL_SIZE)
        padded[:hh, :ww] = panels[0][:hh, :ww]
        panels[0] = padded
    top = np.hstack(panels[:2])
    bottom = np.hstack(panels[2:])
    return np.vstack([top, bottom])


def write_c2_v2_overlay(path: Path, frame: np.ndarray,
                        truth_band: np.ndarray,
                        candidate_paved_band: np.ndarray,
                        missing_in_truth: np.ndarray,
                        outside_truth: np.ndarray,
                        title: str = "") -> str:
    """Write RGB-correct overlay by explicitly converting RGB->BGR for cv2."""
    import cv2
    canvas = render_c2_v2_overlay(
        frame, truth_band, candidate_paved_band, missing_in_truth,
        outside_truth, title=title)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)):
        raise EvalV2Incomplete(f"failed to write C2 v2 overlay: {path}")
    return sha256_file(path)


# ---------------------------------------------------------------------------
# Calibration and exact comparison
# ---------------------------------------------------------------------------

def _compare_exact(got: object, ref: object, label: str,
                   max_diff: list[float]) -> int:
    """Recursively compare ints/floats/lists/dicts; return field count."""
    count = 0
    if isinstance(ref, dict):
        if not isinstance(got, dict):
            raise EvalV2Incomplete(f"{label}: expected object")
        if set(got) != set(ref):
            raise EvalV2Incomplete(
                f"{label}: keys differ: got {sorted(got)}, "
                f"ref {sorted(ref)}")
        for key in ref:
            count += _compare_exact(got[key], ref[key],
                                    f"{label}.{key}", max_diff)
        return count
    if isinstance(ref, list):
        if not isinstance(got, list) or len(got) != len(ref):
            raise EvalV2Incomplete(f"{label}: list differs")
        for i, (a, b) in enumerate(zip(got, ref)):
            count += _compare_exact(a, b, f"{label}[{i}]", max_diff)
        return count
    if isinstance(ref, bool) or ref is None or isinstance(ref, str):
        if got != ref:
            raise EvalV2Incomplete(
                f"{label}: got {got!r}, expected {ref!r}")
        return 1
    if not _finite_number(ref):
        raise EvalV2Incomplete(f"{label}: reference is not finite")
    if not _finite_number(got):
        raise EvalV2Incomplete(f"{label}: measured value is not finite")
    if isinstance(ref, int) and not isinstance(got, int):
        raise EvalV2Incomplete(f"{label}: expected int, got {got!r}")
    if got != ref:
        raise EvalV2Incomplete(
            f"{label}: got {got!r}, expected {ref!r} (exact match required)")
    max_diff.append(abs(float(got) - float(ref)))
    return 1


def _load_frozen_dependency_summary() -> dict:
    require_frozen_dependencies()
    audit_summary, audit_manifest = _load_truth_audit()
    run_identity = json.loads(TRUTH_AUDIT_RUN_IDENTITY.read_text(
        encoding="utf-8"))
    if run_identity.get("geometry", {}).get("sha256") != GEOMETRY_SHA:
        raise EvalV2Incomplete("truth audit run identity geometry differs")
    return audit_summary, audit_manifest, run_identity


def calibrate_deployed(out_dir: Path | None = None,
                       geometry_path: Path = GEOMETRY_SNAPSHOT) -> dict:
    """Read-only calibration: deployed only, exact match vs audit summary."""
    if sha256_file(Path(geometry_path)) != GEOMETRY_SHA:
        raise EvalV2Incomplete("calibration geometry snapshot SHA changed")
    deps = require_frozen_dependencies()
    audit_summary, audit_manifest, audit_identity = \
        _load_frozen_dependency_summary()
    expected_frames = audit_summary["inputs"]["frames_43"]["sha256"]
    if expected_frames != ta.C2_43_IDENTITY_SHA:
        raise EvalV2Incomplete("audit 43-frame identity mismatch")
    if sha256_file(ev.DEPLOYED) != ev.DEPLOYED_SHA:
        raise EvalV2Incomplete("deployed weights SHA256 changed")
    if audit_summary.get("inputs", {}).get("models", {}).get("deployed") \
            != ev.DEPLOYED_SHA:
        raise EvalV2Incomplete("audit summary deployed SHA differs")
    if out_dir is None:
        stamp = time.strftime("calibration_%Y%m%d_%H%M%S",
                              time.localtime())
        candidate = CALIBRATION_BASE / stamp
        suffix = 1
        while candidate.exists():
            candidate = CALIBRATION_BASE / f"{stamp}_{suffix}"
            suffix += 1
        out_dir = candidate
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise EvalV2Incomplete(f"calibration out_dir is not empty: {out_dir}")

    blob = ta.load_geometry_snapshot(Path(geometry_path))
    parsed = ta.parse_road_quads(blob)
    frames, identity43, identity69 = ta._load_frames()
    if identity43["sha256"] != expected_frames:
        raise EvalV2Incomplete("43-frame identity differs from frozen audit")
    if identity69["sha256"] != audit_summary["inputs"][
            "s51_69_identity_sha256"]:
        raise EvalV2Incomplete("69-frame identity differs from frozen audit")
    if audit_identity.get("inputs", {}).get("frames_43", {}) \
            .get("sha256") != expected_frames:
        raise EvalV2Incomplete("audit run identity 43-frame SHA differs")
    if audit_summary.get("inputs", {}).get("s51_69_identity_sha256") != \
            ta.S51_69_IDENTITY_SHA:
        raise EvalV2Incomplete("69-frame identity mismatch in audit summary")

    truth_by_frame = build_frozen_truth(frames, parsed, audit_summary,
                                        audit_manifest)

    from beamng_autopilot.vision.segmentation import Segmenter
    seg = Segmenter(model_path=str(ev.DEPLOYED))
    sample_indices = {0}
    rows, masks = evaluate_c2_model(seg, frames, truth_by_frame,
                                    keep_masks_for=sample_indices)
    bands_rows = ev.bands_for(seg)
    del seg
    if sha256_file(ev.DEPLOYED) != ev.DEPLOYED_SHA:
        raise EvalV2Incomplete("deployed weights SHA256 changed during "
                               "calibration")

    frozen_model = audit_summary["models"]["deployed"]
    frozen_c2 = frozen_model["c2"]
    max_diff: list[float] = []
    compared_fields = 0
    for index in ev.C2_FRAMES:
        if str(index) not in frozen_c2:
            raise EvalV2Incomplete(
                f"frozen audit missing deployed frame {index}")
        compared_fields += _compare_exact(
            rows[index], frozen_c2[str(index)],
            f"deployed.c2.{index}", max_diff)
    aggregate = aggregate_c2(rows)
    compared_fields += _compare_exact(
        aggregate, frozen_model["aggregate"], "deployed.aggregate", max_diff)
    f56 = ta.f56_summary(bands_rows)
    compared_fields += _compare_exact(
        f56, frozen_model["f56"], "deployed.f56", max_diff)
    legacy = legacy_c2_read_only(rows, rows)
    compared_fields += _compare_exact(
        legacy["bad"], frozen_model.get("legacy_c2_bad", {}),
        "deployed.legacy_c2_bad", max_diff)
    if audit_summary.get("legacy_check", {}) \
            .get("all_match_frozen") is not True:
        raise EvalV2Incomplete("frozen audit legacy check flag differs")
    if any(d > 0.0 for d in max_diff):
        raise EvalV2Incomplete("calibration max_abs_diff is non-zero")

    gate = c2_v2_gate(rows, unknown_frames=0, f56=f56)
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = out_dir / "c2_v2_overlays" / "deployed_f0.png"
    m0 = masks[0]
    overlay_sha = write_c2_v2_overlay(
        overlay_path, frames[0]["frame"], m0["truth_band"],
        m0["paved_band"], m0["missing_in_truth"], m0["paved_outside"],
        title="deployed f0: truth/candidate/missing-outside (RGB-correct)")

    generated = datetime.now(timezone.utc).isoformat()
    source_sha = {
        "evaluator_v2_script": sha256_file(Path(__file__).resolve()),
        **deps,
        "deployed_weights": ev.DEPLOYED_SHA,
    }
    identity = {
        "schema": "native536-c2-v2-calibration-identity-v1",
        "diagnostic_only": True,
        "promotion_eligible": False,
        "calibration_only": True,
        "created": generated,
        "argv": sys.argv,
        "prereg_doc": {
            "path": ev.repo_relative(V2_PREREG_DOC),
            "sha256": sha256_file(V2_PREREG_DOC),
        },
        "truth_audit_summary": {
            "path": ev.repo_relative(TRUTH_AUDIT_SUMMARY),
            "sha256": TRUTH_AUDIT_SUMMARY_SHA,
        },
        "frames_43_identity_sha256": identity43["sha256"],
        "frames_69_identity_sha256": identity69["sha256"],
        "geometry": {
            "path": ev.repo_relative(Path(geometry_path)),
            "sha256": GEOMETRY_SHA,
        },
        "source_sha256": source_sha,
    }
    summary = {
        "schema": "native536-c2-v2-calibration-v1",
        "generated_at_utc": generated,
        "diagnostic_only": True,
        "promotion_eligible": False,
        "calibration_only": True,
        "models_evaluated": ["deployed"],
        "candidate_models_evaluated": [],
        "round4_training_started": False,
        "exact_match": True,
        "max_abs_diff": float(max(max_diff, default=0.0)),
        "compared_fields": compared_fields,
        "checks": {
            "all_frozen_dependencies_match": True,
            "frames_identity_matches_audit": True,
            "geometry_truth_matches_audit_manifest": True,
            "deployed_per_frame_c2_exact_match": True,
            "deployed_aggregate_exact_match": True,
            "deployed_f56_exact_match": True,
            "deployed_legacy_c2_exact_match": True,
            "deployed_weights_unchanged": True,
        },
        "inputs": {
            "frames_43_identity_sha256": identity43["sha256"],
            "frames_69_identity_sha256": identity69["sha256"],
            "audit_summary": {
                "path": ev.repo_relative(TRUTH_AUDIT_SUMMARY),
                "sha256": TRUTH_AUDIT_SUMMARY_SHA,
            },
            "geometry": {
                "path": ev.repo_relative(Path(geometry_path)),
                "sha256": GEOMETRY_SHA,
            },
            "truth_audit": {
                "total_frames": len(truth_by_frame),
                "unknown_frames": 0,
                "truth_cells_min": int(min(
                    truth_by_frame[i]["truth_cells"]
                    for i in truth_by_frame)),
                "truth_cells_max": int(max(
                    truth_by_frame[i]["truth_cells"]
                    for i in truth_by_frame)),
            },
        },
        "aggregate": aggregate,
        "f56": f56,
        "per_frame": {str(i): rows[i] for i in ev.C2_FRAMES},
        "legacy_c2_read_only": legacy,
        "v2_gate_result_for_deployed_baseline": gate,
        "overlay_sample": {
            "path": ev.repo_relative(overlay_path),
            "sha256": overlay_sha,
        },
        "source_sha256": source_sha,
        "scope_notes": [
            "calibration only: only the deployed checkpoint was loaded",
            "exact per-frame equality with audit_20261215_193254 verified",
            "no new candidate evaluated; no training; no deploy",
            "Round-1/Round-2 verdicts and frozen artifacts unchanged",
            "deployed v2 gate result is baseline fact, not a candidate verdict",
        ],
    }
    ev.write_json(out_dir / "run_identity.json", identity)
    ev.write_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(
        render_calibration_md(summary), encoding="utf-8")
    print(f"[eval-v2] calibration written {out_dir}", flush=True)
    return summary


def render_calibration_md(summary: dict) -> str:
    gate = summary["v2_gate_result_for_deployed_baseline"]
    lines = [
        "# native536 C2 v2 evaluator: read-only deployed calibration",
        "",
        "- diagnostic_only: **true**; calibration_only: **true**; "
        "promotion_eligible: **false**",
        "- models_evaluated: `deployed` only",
        f"- exact_match: **{summary['exact_match']}** "
        f"(compared fields {summary['compared_fields']}, "
        f"max_abs_diff {summary['max_abs_diff']:.3g})",
        f"- audit summary SHA256: `{summary['inputs']['audit_summary']['sha256']}`",
        f"- geometry SHA256: `{summary['inputs']['geometry']['sha256']}`",
        f"- frames_43 identity SHA256: "
        f"`{summary['inputs']['frames_43_identity_sha256']}`",
        "",
        "## Checks",
        "",
    ]
    for key, value in summary["checks"].items():
        lines.append(f"- {key}: **{value}**")
    agg = summary["aggregate"]
    lines += [
        "",
        "## Deployed read-only baseline (must equal audit_20261215_193254)",
        "",
        f"- paved_coverage mean/min: {agg['paved_coverage_mean']:.6f} / "
        f"{agg['paved_coverage_min']:.6f}",
        f"- truth_missing_total: {agg['truth_missing_total']}",
        f"- paved_outside total/max: {agg['paved_outside_total']} / "
        f"{agg['paved_outside_max']}",
        f"- road_cells min/max: {agg['road_cells_min']} / "
        f"{agg['road_cells_max']}",
        f"- f56 grass: {summary['f56']['f56']['grass']:.4f}; "
        f"grass_max: {summary['f56']['grass_max']:.4f}",
        "",
        "## C2 v2 gate result for the deployed baseline (read-only fact)",
        "",
        f"- pass: **{gate['pass']}**",
        f"- metrics: `{json.dumps(gate['metrics'], ensure_ascii=False)}`",
    ]
    if gate["failures"]:
        lines += ["- failures (expected for historical deployed baseline; "
                  "not a candidate verdict):"]
        lines += [f"  - {item}" for item in gate["failures"]]
    lines += [
        "",
        "## Scope",
        "",
        "- Only deployed was loaded for numerical calibration; no candidate, "
        "no training, no deploy.",
        "- Round-1/Round-2 verdicts and all frozen artifacts are unchanged.",
        "- Overlay written through explicit RGB->BGR conversion; sample: "
        f"`{summary['overlay_sample']['path']}`",
        "",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Full v2 evaluation for a future round (3 primary last checkpoints)
# ---------------------------------------------------------------------------

def evaluate(out_dir: Path, base_dir: Path = ev.BASE,
             prereg_doc: Path = V2_PREREG_DOC,
             geometry_path: Path = GEOMETRY_SNAPSHOT) -> dict:
    """Full future-round evaluation with frozen C1/C3/C4 and C2 v2 gate."""
    out_dir = ev.resolve_repo_path(out_dir)
    base_dir = ev.resolve_repo_path(base_dir)
    prereg_doc = ev.resolve_repo_path(prereg_doc)
    geometry_path = ev.resolve_repo_path(geometry_path)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ev.EvalIncomplete(f"{out_dir} already holds files")
    deps = require_frozen_dependencies()
    if sha256_file(geometry_path) != GEOMETRY_SHA:
        raise ev.EvalIncomplete("geometry snapshot SHA256 changed")
    ev.require_file(V2_PREREG_DOC)
    ev.require_file(prereg_doc)
    if sha256_file(ev.DEPLOYED) != ev.DEPLOYED_SHA:
        raise ev.EvalIncomplete("deployed weights SHA256 changed")
    ev.check_quiet_environment()

    train, val = ev.train_tool.curate_dirs()
    manifest = ev.train_tool.build_input_manifest(train, val)
    errors = ev.train_tool.verify_input_manifest(manifest)
    identity = ev.train_tool.verify_dataset_identity(train, val)
    errors += identity["errors"]
    if errors:
        raise ev.EvalIncomplete("input identity failed: " + "; ".join(errors))
    paths = ev.models(base_dir)
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise ev.EvalIncomplete(f"missing checkpoints: {missing}")
    hashes = {name: sha256_file(path) for name, path in paths.items()}
    training_summary = ev.check_training_summary(paths, base_dir, prereg_doc)
    ref_lane = ev.reference_lane()
    ref_classes = ev.reference_classes()
    ref_bands = ev.reference_bands()
    audit_summary, audit_manifest, _ = _load_frozen_dependency_summary()

    blob = ta.load_geometry_snapshot(geometry_path)
    parsed = ta.parse_road_quads(blob)
    frames, identity43, identity69 = ta._load_frames()
    if identity43["sha256"] != audit_summary["inputs"]["frames_43"]["sha256"]:
        raise ev.EvalIncomplete("C2 frames identity differs from audit")
    truth_by_frame = build_frozen_truth(frames, parsed, audit_summary,
                                        audit_manifest)

    out_dir.mkdir(parents=True, exist_ok=True)
    identity_blob = {
        "protocol": ev.repo_relative(prereg_doc),
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_id": ev.train_tool.DATASET_ID,
        "input_manifest": {
            "train_sha256": manifest["train"]["sha256"],
            "val_sha256": manifest["val"]["sha256"],
            "combined_sha256": manifest["combined_sha256"]},
        "model_sha256": hashes,
        "trainer_sha256": sha256_file(ROOT / "scripts" / "m5_train_seg.py"),
        "training_summary_sha256": sha256_file(
            base_dir / "run_summary.json"),
        "lane_reference_sha256": sha256_file(ev.LANE_REF),
        "class_reference_sha256": sha256_file(ev.CLASS_REF),
        "band_reference_sha256": sha256_file(ev.BANDS_REF),
        "holdout_list_sha256": sha256_file(ev.HOLDOUT_JSON),
        "truth_audit_summary_sha256": TRUTH_AUDIT_SUMMARY_SHA,
        "geometry_sha256": GEOMETRY_SHA,
        "c2_v2_prereg_doc": {
            "path": ev.repo_relative(V2_PREREG_DOC),
            "sha256": sha256_file(V2_PREREG_DOC),
        },
        "dependencies": deps,
        "argv": sys.argv,
    }
    identity_blob.update(ev.source_identity(prereg_doc))
    identity_blob["evaluator_v2_sha256"] = sha256_file(
        Path(__file__).resolve())
    ev.write_json(out_dir / "run_identity.json", identity_blob)

    m1 = ev._matrix_env(paths, "v2_run1", out_dir)
    m2 = ev._matrix_env(paths, "v2_run2", out_dir)
    mm1 = ev.validate_matrix(m1, list(paths))
    mm2 = ev.validate_matrix(m2, list(paths))
    for name in paths:
        for part in ("frozen", "dev"):
            ev._compare_numeric(mm1[part][name], mm2[part][name],
                                ev.MATRIX_NUMERIC,
                                f"matrix repeat {part} {name}")

    from beamng_autopilot.vision.segmentation import Segmenter
    lanes, counts, bands = {}, {}, {}
    c2_rows, c2_masks = {}, {}
    for name, path in paths.items():
        print(f"[eval-v2] {name}: loading {path}", flush=True)
        seg = Segmenter(model_path=str(path))
        lanes[name] = ev.trip_metrics(seg)
        all_counts: dict[str, dict] = {}
        for set_name, set_runs, expected in (
                ("holdout_west_clean", ev.holdout_runs(),
                 ev.EXPECTED_HOLDOUT_FRAMES),
                ("P_fold", ev.P_FOLD, ev.EXPECTED_P_FRAMES)):
            rows = ev.class_counts_for(seg, set_runs)
            if rows["frames"] != expected:
                raise ev.EvalIncomplete(
                    f"{name} {set_name}: {rows['frames']} frames")
            all_counts[set_name] = rows
        counts[name] = {"model": str(path), "model_sha256": hashes[name],
                        "sets": all_counts}
        bands[name] = ev.bands_for(seg)
        keep = set(ev.C2_FRAMES)
        model_rows, model_masks = evaluate_c2_model(
            seg, frames, truth_by_frame, keep_masks_for=keep)
        c2_rows[name] = model_rows
        c2_masks[name] = model_masks
        ev.write_json(out_dir / f"metrics_{name}.json", {
            "lane_ahead": lanes[name],
            "class_counts": counts[name],
            "bands": bands[name],
            "c2_v2": {str(i): model_rows[i] for i in ev.C2_FRAMES},
        })
        print(f"[eval-v2] {name}: lane/class/band/C2 v2 done", flush=True)

    ev.verify_deployed_lane_reference(lanes["deployed"], ref_lane)
    ev.verify_deployed_class_reference(counts["deployed"])
    ev.verify_deployed_band_reference(bands["deployed"], ref_bands)

    criteria: dict[str, dict] = {}
    f56_by_model = {name: ta.f56_summary(bands[name]) for name in paths}
    for name in paths:
        legacy = legacy_c2_read_only(c2_rows[name], c2_rows["deployed"])
        criteria[name] = {
            "1": ev.criteria_c1(lanes[name]),
            "2": c2_v2_gate(c2_rows[name], 0, f56_by_model[name]),
            "3": ev.criteria_c3(counts[name], counts["deployed"]),
            "legacy_c2_read_only": legacy,
            "trip_mean_46_68": ev.trip_mean_46_68(lanes[name]),
            "trip_min_46_68": min(
                float(row["asphalt_share"])
                for row in ev.frame_map(lanes[name], ev.EXPECTED_TRIP_FRAMES,
                                        "lane ahead").values()
                if row["frame"] in ev.C4_FRAMES),
        }
    criteria["_c4"] = ev.criteria_c4(lanes)
    promotion, failures = promotion_verdict_v2(criteria)
    if sha256_file(ev.DEPLOYED) != ev.DEPLOYED_SHA:
        raise ev.EvalIncomplete("deployed weights changed during eval")

    overlay_records = {}
    for name in ev.primary_models(base_dir):
        records = []
        for index in ev.C2_FRAMES:
            row = c2_rows[name][index]
            if int(row["road_cells"]) < C2_V2_ROAD_CELLS_MIN:
                if index not in c2_masks[name]:
                    # Recompute masks only if needed; never during normal
                    # calibrated cases (floor failures are rare).
                    raise ev.EvalIncomplete(
                        f"{name}: missing overlay masks for f{index}")
                m = c2_masks[name][index]
                sample = next(s for s in frames
                              if int(s["frame_index"]) == index)
                path = (out_dir / "c2_v2_overlays"
                        / f"{name}_f{index}.png")
                digest = write_c2_v2_overlay(
                    path, sample["frame"], m["truth_band"], m["paved_band"],
                    m["missing_in_truth"], m["paved_outside"],
                    title=f"{name} f{index}")
                records.append({"frame": index,
                                "overlay": ev.repo_relative(path),
                                "overlay_sha256": digest})
        if records:
            overlay_records[name] = records

    report = {
        "evaluation_completed": True,
        "evaluation_version": "v2",
        "promotion_pass": promotion,
        "promotion_failures": failures,
        "primary_models": sorted(ev.primary_models(base_dir)),
        "dataset_id": ev.train_tool.DATASET_ID,
        "model_sha256": hashes,
        "c2_v2_prereg_doc_sha256": sha256_file(V2_PREREG_DOC),
        "c2_v2_truth": {
            "audit_summary_sha256": TRUTH_AUDIT_SUMMARY_SHA,
            "geometry_sha256": GEOMETRY_SHA,
            "frames_43_identity_sha256": identity43["sha256"],
        },
        "matrix": {
            name: {
                "frozen": {key: mm1["frozen"][name].get(key)
                           for key in ("n_frames", *ev.MATRIX_NUMERIC)},
                "dev": {key: mm1["dev"][name].get(key)
                        for key in ("n_frames", *ev.MATRIX_NUMERIC)},
                "latency_ms": {
                    "p50": min(float(mm1["frozen"][name]["inference_ms_p50"]),
                               float(mm2["frozen"][name]["inference_ms_p50"])),
                    "p95": min(float(mm1["frozen"][name]["inference_ms_p95"]),
                               float(mm2["frozen"][name]["inference_ms_p95"])),
                },
            } for name in paths},
        "criteria": criteria,
        "c2_v2_per_frame": {name: {str(i): c2_rows[name][i]
                                    for i in ev.C2_FRAMES}
                             for name in paths},
        "c2_v2_overlays": overlay_records,
        "lane_ahead": lanes,
        "class_counts": counts,
        "bands": bands,
        "f56": f56_by_model,
        "training": {
            "last_sha256": {f"s{seed}": training_summary["seeds"][
                f"seed{seed}"]["last_sha256"] for seed in ev.SEEDS},
        },
    }
    ev.write_json(out_dir / "summary.json", report)
    (out_dir / "summary.md").write_text(
        render_eval_md(report), encoding="utf-8")
    return report


def render_eval_md(report: dict) -> str:
    lines = [
        "# native536 three-seed evaluation v2 (independent-truth C2)",
        "",
        f"- evaluation_completed: **{report['evaluation_completed']}**",
        f"- promotion_pass: **{report['promotion_pass']}**",
        f"- dataset_id: `{report['dataset_id']}`",
        f"- C2 v2 truth audit summary SHA256: "
        f"`{report['c2_v2_truth']['audit_summary_sha256']}`",
        "",
        "| model | trip mean | min | C1 | C2 v2 | C3 | legacy C2 (read-only) |"
        " holdout line IoU | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in report["model_sha256"]:
        c = report["criteria"][name]
        m = report["matrix"][name]
        legacy = c["legacy_c2_read_only"]
        lines.append(
            f"| {name} | {ev._fmt(c['trip_mean_46_68'])} | "
            f"{ev._fmt(c['trip_min_46_68'])} | "
            f"{'PASS' if c['1']['pass'] else 'FAIL'} | "
            f"{'PASS' if c['2']['pass'] else 'FAIL'} | "
            f"{'PASS' if c['3']['pass'] else 'FAIL'} | "
            f"{'PASS' if legacy['pass'] else 'FAIL'} | "
            f"{ev._fmt(m['frozen']['line_iou'])} | "
            f"{m['latency_ms']['p50']:.2f} | "
            f"{m['latency_ms']['p95']:.2f} |")
    lines += ["", "## C2 v2 gate details", ""]
    for name in report["model_sha256"]:
        gate = report["criteria"][name]["2"]
        met = gate["metrics"]
        lines.append(
            f"- {name}: {'PASS' if gate['pass'] else 'FAIL'}; "
            f"mean={met['mean_paved_coverage']:.4f}, "
            f"min={met['min_paved_coverage']:.4f}, "
            f"missing={met['truth_missing_total']}, "
            f"outside={met['paved_outside_total']}/"
            f"{met['paved_outside_max']}, "
            f"road_min={met['road_cells_min']}, "
            f"f56={met['f56_grass']:.4f}, grass_max={met['grass_max']:.4f}"
            + (f"; failures={gate['failures']}" if gate["failures"] else ""))
    lines += ["", "## Criterion 4 (checkpoint_last only)", ""]
    for pair, row in report["criteria"]["_c4"]["pairs"].items():
        lines.append(f"- {pair}: |diff|={row['abs_diff']:.6f} -> "
                     f"{'PASS' if row['pass'] else 'FAIL'}")
    lines += ["", "## Promotion failures", ""]
    lines += ([f"- {item}" for item in report["promotion_failures"]]
              if report["promotion_failures"] else ["- none"])
    lines += [
        "",
        "## Scope",
        "",
        "- Legacy relative-to-deployed C2 is printed read-only and does not "
        "decide the v2 verdict.",
        "- C1/C3/C4 and the C2 absolute floor |C_road|>=36 remain frozen.",
        "- Missing frames, non-finite values, truth UNKNOWN and changed "
        "frozen inputs fail closed.",
        "",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--base-dir", type=Path, default=ev.BASE)
    ap.add_argument("--prereg-doc", type=Path, default=V2_PREREG_DOC)
    ap.add_argument("--geometry", type=Path, default=GEOMETRY_SNAPSHOT)
    ap.add_argument("--calibrate-deployed", action="store_true",
                    help="run the read-only deployed-only calibration "
                         "self-check and exit")
    ap.add_argument("--gate", action="store_true",
                    help="return 1 when evaluation completes but promotion "
                         "fails")
    args = ap.parse_args(argv)
    if args.calibrate_deployed:
        try:
            summary = calibrate_deployed(args.out_dir, args.geometry)
        except EvalV2Incomplete as exc:
            print(f"[eval-v2] CALIBRATION INCOMPLETE: {exc}",
                  file=sys.stderr)
            return 2
        print(render_calibration_md(summary), flush=True)
        return 0
    stamp = time.strftime("eval_v2_%Y%m%d_%H%M%S", time.localtime())
    out_dir = args.out_dir or (ev.resolve_repo_path(args.base_dir) / stamp)
    try:
        report = evaluate(out_dir, args.base_dir, args.prereg_doc,
                          args.geometry)
    except (ev.EvalIncomplete, EvalV2Incomplete) as exc:
        out_dir.mkdir(parents=True, exist_ok=True)
        ev.write_json(out_dir / "summary.json", {
            "evaluation_completed": False,
            "promotion_pass": False,
            "evaluation_version": "v2",
            "error": str(exc),
        })
        print(f"[eval-v2] INCOMPLETE: {exc}", file=sys.stderr)
        return 2
    print(render_eval_md(report), flush=True)
    print(f"[eval-v2] written {out_dir / 'summary.json'}", flush=True)
    if args.gate and not report["promotion_pass"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
