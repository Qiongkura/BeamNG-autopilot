"""Read-only C2 independent engine-truth audit for the 43 frozen C2 frames.

Protocol: ``docs/T16_NATIVE536_C2_TRUTH_AUDIT_PREREG_20261215.md``.

This tool builds deterministic pavement truth ``T_i`` from a frozen
BeamNG.tech ``DecalRoad`` geometry snapshot (no model output is read while
building truth), then measures the deployed model and the three frozen
Round-2 ``checkpoint_last.pt`` models in the fixed 60-cell C2 band.

It is strictly diagnostic:

* no criterion, threshold, checkpoint, frozen Round-1/Round-2 result or
  evaluator is modified;
* the old C2 per-frame bad set/cells/missing coordinates are recomputed
  with the frozen production projection and compared against the frozen
  Round-2 evaluation summary; any mismatch fails closed;
* truth coverage/outside/missing use ``C_i^{paved} = class 1|2`` while
  ``|C_i^{road}| >= 36`` and the legacy columns stay read-only;
* f56/grass bands are reported alongside the in-band outside expansion;
* outputs go to a fresh directory, never to a training pool, and the tool
  does not claim any promotion verdict.

Usage::

    .venv\\Scripts\\python.exe scripts\\m5_extract_road_geometry.py
    .venv\\Scripts\\python.exe scripts\\m5_native536_c2_truth_audit.py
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
for path in (str(ROOT), str(SCRIPTS)):
    if path not in sys.path:
        sys.path.insert(0, path)

import m5_native536_3seed_eval as ev  # noqa: E402

DEFAULT_OUT_BASE = ROOT / "logs" / "experiments" / "native536_c2_truth_audit"
DEFAULT_GEOMETRY = (ROOT / "logs" / "experiments" / "native536_c2_truth"
                    / "road_geometry_east_coast_usa.json")
PREREG_DOC = (ROOT / "docs"
              / "T16_NATIVE536_C2_TRUTH_AUDIT_PREREG_20261215.md")
SNAPSHOT_SCHEMA = "native536-road-geometry-v1"
MAP_NAME = "east_coast_usa"
N_ROWS, N_COLS, RES = 60, 60, 0.5
BAND_FWD = (5.0, 10.0)
BAND_LAT = 1.5
BAND_CELLS = 60
MIN_TRUTH_CELLS = 1
GEOMETRY_GAP_M = 0.17

C2_43_IDENTITY_SHA = (
    "8327aac36622b5de6a846cb649e16d8444c516971c96f1ceb36c044044ed0795")
S51_69_IDENTITY_SHA = (
    "e29c0ff71c92db3df4d9707d1900df52aceba192af3d7e9fb7624e6af5618e31")
ROUND2_EVAL_SUMMARY_SHA = (
    "8a733f91ef5ce7f45b480d8731a7011033ca4ca2ff24b772609eed2dc2970cc6")
ROUND2_EVAL_DIR = (ROOT / "logs" / "experiments" / "native536_round2_3seed"
                   / "eval_20261215_155243")
ROUND2_EVAL_SUMMARY = ROUND2_EVAL_DIR / "summary.json"

MODELS = {
    "deployed": (ROOT / "logs" / "m5_seg" / "seg_model" / "best.pt",
                 "fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22"),
    "s42_last": (
        ROOT / "logs" / "experiments" / "native536_round2_3seed"
        / "seed42" / "checkpoint_last.pt",
        "8112a1b08fb18c17ced94b6f80f86abc42035c655ad68dd7bfc7f0b6eaf35125"),
    "s1337_last": (
        ROOT / "logs" / "experiments" / "native536_round2_3seed"
        / "seed1337" / "checkpoint_last.pt",
        "222444ec428cb2bbca03b58db09f9449e38a1c922f91e958bce531e698ae20fd"),
    "s2026_last": (
        ROOT / "logs" / "experiments" / "native536_round2_3seed"
        / "seed2026" / "checkpoint_last.pt",
        "020d02258769ae86a866f071faf1e06b73d402e9f0f493de33e26faed5f7be2e"),
}
EXPECTED_LEGACY_BAD = {
    "deployed": {},
    "s42_last": {
        "6": {"cells": 53, "deployed_cells": 56,
              "reason": "drops 3 cells vs deployed"},
        "13": {"cells": 52, "deployed_cells": 55,
               "reason": "drops 3 cells vs deployed"},
        "14": {"cells": 52, "deployed_cells": 55,
               "reason": "drops 3 cells vs deployed"},
        "15": {"cells": 56, "deployed_cells": 60,
               "reason": "drops 4 cells vs deployed"},
    },
    "s1337_last": {
        "6": {"cells": 53, "deployed_cells": 56,
              "reason": "drops 3 cells vs deployed"},
        "8": {"cells": 49, "deployed_cells": 52,
              "reason": "drops 3 cells vs deployed"},
        "11": {"cells": 53, "deployed_cells": 56,
               "reason": "drops 3 cells vs deployed"},
        "12": {"cells": 53, "deployed_cells": 56,
               "reason": "drops 3 cells vs deployed"},
        "13": {"cells": 51, "deployed_cells": 55,
               "reason": "drops 4 cells vs deployed"},
        "14": {"cells": 51, "deployed_cells": 55,
               "reason": "drops 4 cells vs deployed"},
        "15": {"cells": 57, "deployed_cells": 60,
               "reason": "drops 3 cells vs deployed"},
    },
    "s2026_last": {
        "6": {"cells": 53, "deployed_cells": 56,
              "reason": "drops 3 cells vs deployed"},
        "8": {"cells": 49, "deployed_cells": 52,
              "reason": "drops 3 cells vs deployed"},
        "11": {"cells": 53, "deployed_cells": 56,
               "reason": "drops 3 cells vs deployed"},
        "12": {"cells": 53, "deployed_cells": 56,
               "reason": "drops 3 cells vs deployed"},
        "13": {"cells": 51, "deployed_cells": 55,
               "reason": "drops 4 cells vs deployed"},
        "15": {"cells": 57, "deployed_cells": 60,
               "reason": "drops 3 cells vs deployed"},
    },
}
EXPECTED_C2_BAD_COUNT = 17


class AuditIncomplete(RuntimeError):
    """The measurement cannot be trusted; no complete summary is written."""


# ---------------------------------------------------------------------------
# Identity / file helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    return ev.sha256_file(path)


def repo_relative(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(Path(path).resolve())


def file_identity(paths: list[Path]) -> dict:
    entries = sorted(
        (repo_relative(path), sha256_file(path)) for path in paths)
    text = "".join(f"{name}\t{digest}\n" for name, digest in entries)
    return {"frames": len(entries),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "files": [{"path": name, "sha256": digest}
                      for name, digest in entries]}


def _finite_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _finite_xy(value) -> tuple[float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    try:
        x, y = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return (x, y)


def _finite_xyz(value, default_z: float) -> tuple[float, float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    try:
        x, y = float(value[0]), float(value[1])
        z = float(value[2]) if len(value) >= 3 and value[2] is not None \
            else float(default_z)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x, y, z)):
        return None
    return (x, y, z)


# ---------------------------------------------------------------------------
# Geometry snapshot and deterministic truth
# ---------------------------------------------------------------------------

def load_geometry_snapshot(path: Path) -> dict:
    if not path.is_file():
        raise AuditIncomplete(f"missing road geometry snapshot: {path}")
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:                 # noqa: BLE001
        raise AuditIncomplete(f"invalid geometry JSON: {exc}") from exc
    if not isinstance(blob, dict):
        raise AuditIncomplete("geometry snapshot is not an object")
    if blob.get("schema") != SNAPSHOT_SCHEMA:
        raise AuditIncomplete(
            f"geometry schema {blob.get('schema')!r} != {SNAPSHOT_SCHEMA!r}")
    if blob.get("map") != MAP_NAME:
        raise AuditIncomplete(
            f"geometry map {blob.get('map')!r} != {MAP_NAME!r}")
    roads = blob.get("roads")
    if not isinstance(roads, dict) or not roads:
        raise AuditIncomplete("geometry snapshot has no roads")
    return blob


def _polygon_area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1))
                           - np.dot(y, np.roll(x, -1))))


def parse_road_quads(blob: dict) -> dict:
    """Parse all consecutive DecalRoad edge pairs into world-xy quads.

    Returns arrays ``quads`` (Q,4,2), ``bbox_min``/``bbox_max`` (Q,2),
    ``road_ids`` (list[str]) and parse statistics.  Non-finite or missing
    left/right rows split the chain and are counted; zero-area quads are
    skipped and counted.
    """
    roads = blob.get("roads")
    if not isinstance(roads, dict) or not roads:
        raise AuditIncomplete("geometry snapshot has no roads")
    quad_list: list[np.ndarray] = []
    road_ids: list[str] = []
    skipped_rows = 0
    skipped_degenerate = 0
    chains = 0
    roads_with_quads = 0
    for rid, meta in roads.items():
        if not isinstance(meta, dict):
            skipped_rows += 1
            continue
        edges = meta.get("edges")
        if not isinstance(edges, list):
            continue
        row_chain: list[tuple[np.ndarray, np.ndarray]] = []
        had_quad = False

        def flush() -> None:
            nonlocal skipped_degenerate, had_quad
            if len(row_chain) < 2:
                return
            for idx in range(len(row_chain) - 1):
                a_l, a_r = row_chain[idx]
                b_l, b_r = row_chain[idx + 1]
                pts = np.array([a_l, b_l, b_r, a_r], dtype=float)
                unique = np.unique(np.round(pts, 12), axis=0)
                if len(unique) < 3 or _polygon_area(pts) <= 1e-9:
                    skipped_degenerate += 1
                    continue
                quad_list.append(pts)
                road_ids.append(str(rid))
                had_quad = True

        for row in edges:
            if not isinstance(row, dict):
                skipped_rows += 1
                flush()
                row_chain = []
                continue
            left = _finite_xy(row.get("left"))
            right = _finite_xy(row.get("right"))
            if left is None or right is None:
                skipped_rows += 1
                flush()
                row_chain = []
                continue
            row_chain.append((np.asarray(left, dtype=float),
                              np.asarray(right, dtype=float)))
        if row_chain:
            chains += 1
            flush()
        if had_quad:
            roads_with_quads += 1
    if not quad_list:
        raise AuditIncomplete("geometry snapshot has no valid pavement quads")
    quads = np.stack(quad_list)
    return {
        "quads": quads,
        "bbox_min": quads.min(axis=1),
        "bbox_max": quads.max(axis=1),
        "road_ids": road_ids,
        "stats": {
            "input_roads": len(roads),
            "roads_with_quads": roads_with_quads,
            "valid_quads": int(len(quad_list)),
            "skipped_rows": skipped_rows,
            "skipped_degenerate": skipped_degenerate,
            "chains": chains,
        },
    }


def points_in_quad(points: np.ndarray, quad: np.ndarray,
                   tol: float = 1e-9) -> np.ndarray:
    """Vectorised even-odd point-in-polygon with inclusive boundary."""
    pts = np.asarray(points, dtype=float)
    poly = np.asarray(quad, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise AuditIncomplete("points must have shape (N,2)")
    if poly.shape != (4, 2):
        raise AuditIncomplete("quad must have shape (4,2)")
    x = pts[:, 0]
    y = pts[:, 1]
    inside = np.zeros(len(pts), dtype=bool)
    on_edge = np.zeros(len(pts), dtype=bool)
    for i in range(4):
        x1, y1 = float(poly[i, 0]), float(poly[i, 1])
        x2, y2 = float(poly[(i + 1) % 4, 0]), float(poly[(i + 1) % 4, 1])
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        seg_len = math.hypot(x2 - x1, y2 - y1)
        near_line = np.abs(cross) <= tol * max(1.0, seg_len)
        within = ((x >= min(x1, x2) - tol) & (x <= max(x1, x2) + tol)
                  & (y >= min(y1, y2) - tol) & (y <= max(y1, y2) + tol))
        on_edge |= near_line & within
        cond = (y1 > y) != (y2 > y)
        if y2 != y1:
            x_int = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            inside ^= cond & (x < x_int)
    return inside | on_edge


def band_mask_from_grid(grid) -> np.ndarray:
    fwd = grid.extent - (np.arange(grid.n_rows) + 0.5) * grid.res
    lat = grid.extent - (np.arange(grid.n_cols) + 0.5) * grid.res
    return ((fwd[:, None] >= BAND_FWD[0]) & (fwd[:, None] < BAND_FWD[1])
            & (np.abs(lat)[None, :] <= BAND_LAT))


def _grid_world_centers(pos: np.ndarray, heading: float) -> tuple:
    from beamng_autopilot.occupancy import OccupancyGrid
    grid = OccupancyGrid(n_rows=N_ROWS, n_cols=N_COLS, res=RES,
                         origin=(float(pos[0]), float(pos[1])),
                         heading=float(heading))
    fwd = grid.extent - (np.arange(N_ROWS) + 0.5) * grid.res
    lat = grid.extent - (np.arange(N_COLS) + 0.5) * grid.res
    ch, sh = math.cos(heading), math.sin(heading)
    fwd_g = fwd[:, None] * np.ones((1, N_COLS))
    lat_g = np.ones((N_ROWS, 1)) * lat[None, :]
    wx = float(pos[0]) + fwd_g * ch - lat_g * sh
    wy = float(pos[1]) + fwd_g * sh + lat_g * ch
    return grid, wx, wy


def compute_truth_grid(parsed: dict, pos, heading: float) -> dict:
    """Compute the deterministic 60x60 truth grid and the 60-cell band T_i."""
    pos = np.asarray(pos, dtype=float)
    if pos.shape != (3,) or not np.all(np.isfinite(pos)):
        raise AuditIncomplete("non-finite frame pos")
    if not math.isfinite(float(heading)):
        raise AuditIncomplete("non-finite frame heading")
    grid, wx, wy = _grid_world_centers(pos, float(heading))
    band = band_mask_from_grid(grid)
    if int(band.sum()) != BAND_CELLS:
        raise AuditIncomplete(
            f"band has {int(band.sum())} cells, expected {BAND_CELLS}")
    points = np.column_stack([wx.ravel(), wy.ravel()])
    g_min = points.min(axis=0)
    g_max = points.max(axis=0)
    overlaps = np.all(parsed["bbox_min"] <= g_max + 1e-9, axis=1) \
        & np.all(parsed["bbox_max"] >= g_min - 1e-9, axis=1)
    truth = np.zeros((N_ROWS, N_COLS), dtype=bool)
    contributing: set[str] = set()
    quads = parsed["quads"]
    road_ids = parsed["road_ids"]
    for qi in np.nonzero(overlaps)[0]:
        inside = points_in_quad(points, quads[qi])
        if inside.any():
            truth |= inside.reshape(N_ROWS, N_COLS)
            contributing.add(road_ids[qi])
    truth_band = truth & band
    n_truth = int(truth_band.sum())
    if n_truth < MIN_TRUTH_CELLS or n_truth > BAND_CELLS:
        raise AuditIncomplete(
            f"UNKNOWN truth frame: |T_i|={n_truth} outside "
            f"[{MIN_TRUTH_CELLS},{BAND_CELLS}]")
    return {
        "truth_grid": truth,
        "band": band,
        "truth_band": truth_band,
        "truth_cells": n_truth,
        "contributing_roads": sorted(contributing),
        "grid": grid,
    }


def cell_entries(mask: np.ndarray, grid) -> list[dict]:
    fwd = grid.extent - (np.arange(N_ROWS) + 0.5) * grid.res
    lat = grid.extent - (np.arange(N_COLS) + 0.5) * grid.res
    rows, cols = np.nonzero(mask)
    return [{"row": int(r), "col": int(c),
             "fwd": round(float(fwd[r]), 3),
             "lat": round(float(lat[c]), 3)}
            for r, c in zip(rows, cols)]


def truth_band_hash(entries: list[dict]) -> str:
    text = json.dumps(entries, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Model projection and band metrics
# ---------------------------------------------------------------------------

def project_mask(mask: np.ndarray, cam, pos, heading: float):
    from beamng_autopilot.occupancy import (OccupancyGrid,
                                            project_road_mask_to_grid)
    grid = OccupancyGrid(n_rows=N_ROWS, n_cols=N_COLS, res=RES,
                         origin=(float(pos[0]), float(pos[1])),
                         heading=float(heading))
    project_road_mask_to_grid(
        grid, mask, cam, pos, heading, step=4,
        ground_z=float(pos[2]) - GEOMETRY_GAP_M)
    return grid


def model_prediction_masks(seg, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from beamng_autopilot.vision.segmentation import strip_soil_from_road
    probs = seg.probability_maps_small(frame)
    pred = probs.argmax(axis=0)
    road = strip_soil_from_road(pred == 1, frame)
    paved = strip_soil_from_road((pred == 1) | (pred == 2), frame)
    return road, paved


def band_metrics(truth_band: np.ndarray, road_grid, paved_grid,
                 band: np.ndarray) -> dict:
    if truth_band.shape != (N_ROWS, N_COLS) or band.shape != (N_ROWS, N_COLS):
        raise AuditIncomplete("band/truth grid shape mismatch")
    if int((truth_band & ~band).sum()) != 0:
        raise AuditIncomplete("truth_band has cells outside the band")
    road = (np.asarray(road_grid.drivable) > 0) & band
    paved = (np.asarray(paved_grid.drivable) > 0) & band
    truth = truth_band.astype(bool)
    n_truth = int(truth.sum())
    if n_truth <= 0:
        raise AuditIncomplete("empty truth_band")
    n_road = int(road.sum())
    n_paved = int(paved.sum())
    road_inter = int((road & truth).sum())
    paved_inter = int((paved & truth).sum())
    road_outside = int((road & ~truth).sum())
    paved_outside = int((paved & ~truth).sum())
    truth_missing_mask = truth & ~paved
    n_missing = int(truth_missing_mask.sum())
    out = {
        "truth_cells": n_truth,
        "road_cells": n_road,
        "paved_cells": n_paved,
        "road_coverage": road_inter / n_truth,
        "paved_coverage": paved_inter / n_truth,
        "road_outside": road_outside,
        "paved_outside": paved_outside,
        "truth_missing": n_missing,
        "road_precision_vs_truth": (road_inter / n_road) if n_road else 0.0,
        "paved_precision_vs_truth": (paved_inter / n_paved) if n_paved else 0.0,
        "missing_mask": truth_missing_mask,
    }
    for key in ("road_coverage", "paved_coverage",
                "road_precision_vs_truth", "paved_precision_vs_truth"):
        if not _finite_number(out[key]):
            raise AuditIncomplete(f"non-finite metric {key}")
    return out


def legacy_c2_bad(cells_by_frame: dict[int, int],
                  ref_cells_by_frame: dict[int, int]) -> dict[str, dict]:
    bad: dict[str, dict] = {}
    for index in ev.C2_FRAMES:
        cells = int(cells_by_frame[index])
        ref_cells = int(ref_cells_by_frame[index])
        reasons = []
        if cells < ev.C2_MIN_CELLS:
            reasons.append("below 0.6")
        if cells <= ref_cells - ev.C2_MAX_DROP_CELLS:
            reasons.append(f"drops {ref_cells - cells} cells vs deployed")
        if reasons:
            bad[str(index)] = {"cells": cells, "deployed_cells": ref_cells,
                               "reason": "; ".join(reasons)}
    return bad


def missing_vs_deployed(deployed_grid, candidate_grid,
                        band: np.ndarray) -> list[dict]:
    missing = ((np.asarray(deployed_grid.drivable) > 0)
               & ~(np.asarray(candidate_grid.drivable) > 0) & band)
    entries = []
    fwd = 15.0 - (np.arange(N_ROWS) + 0.5) * RES
    lat = 15.0 - (np.arange(N_COLS) + 0.5) * RES
    rows, cols = np.nonzero(missing)
    for row, col in zip(rows, cols):
        entries.append({"row": int(row), "col": int(col),
                        "fwd": round(float(fwd[row]), 3),
                        "lat": round(float(lat[col]), 3)})
    return entries


# ---------------------------------------------------------------------------
# f56 linkage
# ---------------------------------------------------------------------------

def f56_summary(rows: list[dict]) -> dict:
    if len(rows) != len(ev.BAND_FRAMES):
        raise AuditIncomplete(
            f"band rows {len(rows)} != {len(ev.BAND_FRAMES)}")
    frame = next((row for row in rows if int(row["frame"]) == 56), None)
    if frame is None:
        raise AuditIncomplete("f56 band frame missing")
    own_median = float(np.median([float(r["own"]) for r in rows]))
    right_median = float(np.median([float(r["right_half"]) for r in rows]))
    out = {
        "frames": len(rows),
        "own_median": round(own_median, 6),
        "right_half_median": round(right_median, 6),
        "grass_max": max(float(r["grass"]) for r in rows),
        "f56": frame,
    }
    for key in ("own_median", "right_half_median", "grass_max"):
        if not _finite_number(out[key]):
            raise AuditIncomplete(f"non-finite f56 metric {key}")
    return out


# ---------------------------------------------------------------------------
# Overlays
# ---------------------------------------------------------------------------

def _road_segments(blob: dict) -> dict:
    """Pre-extract world-3D left/right road segments for image overlays."""
    left_list, right_list = [], []
    for rid, meta in (blob.get("roads") or {}).items():
        if not isinstance(meta, dict):
            continue
        edges = meta.get("edges")
        if not isinstance(edges, list):
            continue
        chain: list[tuple[tuple[float, float, float],
                          tuple[float, float, float]]] = []
        for row in edges:
            if not isinstance(row, dict):
                continue
            mid = row.get("middle")
            mid_z = (float(mid[2]) if isinstance(mid, (list, tuple))
                     and len(mid) >= 3 and _finite_number(mid[2]) else 0.0)
            left = _finite_xyz(row.get("left"), mid_z)
            right = _finite_xyz(row.get("right"), mid_z)
            if left is None or right is None:
                if len(chain) >= 2:
                    for idx in range(len(chain) - 1):
                        left_list.append([chain[idx][0], chain[idx + 1][0]])
                        right_list.append([chain[idx][1],
                                           chain[idx + 1][1]])
                chain = []
                continue
            chain.append((left, right))
        if len(chain) >= 2:
            for idx in range(len(chain) - 1):
                left_list.append([chain[idx][0], chain[idx + 1][0]])
                right_list.append([chain[idx][1], chain[idx + 1][1]])
    if not left_list:
        return {"left": np.zeros((0, 2, 3)), "right": np.zeros((0, 2, 3)),
                "bmin": np.zeros((0, 2)), "bmax": np.zeros((0, 2))}
    left = np.asarray(left_list, dtype=float)
    right = np.asarray(right_list, dtype=float)
    all_xy = np.concatenate([left[:, :, :2], right[:, :, :2]], axis=1)
    return {"left": left, "right": right,
            "bmin": all_xy.min(axis=1), "bmax": all_xy.max(axis=1)}


def draw_image_edges(frame: np.ndarray, sample: dict, segments: dict,
                     max_dist_m: float = 40.0) -> np.ndarray:
    import cv2

    out = np.ascontiguousarray(frame.copy())
    pos = np.asarray(sample["pos"], dtype=float)
    heading = float(sample["heading"])
    cam = sample["cam"]
    if len(segments["left"]) == 0:
        return out
    bmin = pos[:2] - max_dist_m
    bmax = pos[:2] + max_dist_m
    near = np.all(segments["bmin"] <= bmax, axis=1) \
        & np.all(segments["bmax"] >= bmin, axis=1)
    h, w = out.shape[:2]
    for idx in np.nonzero(near)[0]:
        for key, color in (("left", (0, 220, 0)),
                           ("right", (255, 220, 0))):
            pts = segments[key][idx]
            if np.hypot(*(pts[0, :2] - pos[:2])) > max_dist_m and \
                    np.hypot(*(pts[1, :2] - pos[:2])) > max_dist_m:
                continue
            u, v, valid = cam.project(pts, pos, heading)
            if not (valid[0] and valid[1]):
                continue
            if not (all(math.isfinite(z) for z in (u[0], v[0], u[1], v[1]))):
                continue
            x1, y1, x2, y2 = (int(round(float(u[0]))), int(round(float(v[0]))),
                              int(round(float(u[1]))), int(round(float(v[1]))))
            margin = 200
            if max(x1, x2) < -margin or min(x1, x2) > w + margin \
                    or max(y1, y2) < -margin or min(y1, y2) > h + margin:
                continue
            cv2.line(out, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    return out


def _bev_panel(truth: np.ndarray | None = None,
               candidate: np.ndarray | None = None,
               missing_in_truth: np.ndarray | None = None,
               missing_outside: np.ndarray | None = None,
               title: str = "") -> np.ndarray:
    import cv2

    size = 403
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    cell = 5
    grid_px = N_ROWS * cell
    ox = (size - grid_px) // 2
    oy = (size - grid_px) // 2 + 8

    def fill(mask, color, alpha=0.75):
        if mask is None:
            return
        for row, col in zip(*np.nonzero(np.asarray(mask, dtype=bool))):
            x0 = ox + int(col) * cell
            y0 = oy + int(row) * cell
            cv2.rectangle(canvas, (x0, y0), (x0 + cell - 1, y0 + cell - 1),
                          color, -1)

    # subtle grid border
    cv2.rectangle(canvas, (ox - 1, oy - 1),
                  (ox + grid_px, oy + grid_px), (70, 70, 70), 1)
    fill(truth, (0, 170, 0))
    fill(candidate, (220, 120, 0))
    fill(missing_in_truth, (0, 0, 255))
    fill(missing_outside, (0, 165, 255))
    # frozen band rectangle (rows 10..19, cols 27..32)
    fwd = 15.0 - (np.arange(N_ROWS) + 0.5) * RES
    lat = 15.0 - (np.arange(N_COLS) + 0.5) * RES
    rr = np.nonzero((fwd >= BAND_FWD[0]) & (fwd < BAND_FWD[1]))[0]
    cc = np.nonzero(np.abs(lat) <= BAND_LAT)[0]
    if len(rr) and len(cc):
        cv2.rectangle(canvas,
                      (ox + int(cc.min()) * cell,
                       oy + int(rr.min()) * cell),
                      (ox + (int(cc.max()) + 1) * cell - 1,
                       oy + (int(rr.max()) + 1) * cell - 1),
                      (0, 255, 255), 1)
    if title:
        cv2.putText(canvas, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (230, 230, 230), 1, cv2.LINE_AA)
    return canvas


def write_truth_overlay(path: Path, sample: dict, segments: dict,
                        truth_band: np.ndarray, truth_cells: int) -> str:
    import cv2

    image = draw_image_edges(sample["frame"], sample, segments)
    cv2.putText(image, f"frame={int(sample['frame_index'])} "
                       f"|T_i|={truth_cells}", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                cv2.LINE_AA)
    bev = _bev_panel(truth=truth_band,
                     title=f"truth T_i (green) band=cyan |T|={truth_cells}")
    combined = np.hstack([image, bev])
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), combined):
        raise AuditIncomplete(f"failed to write overlay: {path}")
    return sha256_file(path)


def write_failure_overlay(path: Path, sample: dict, segments: dict,
                          truth_band: np.ndarray,
                          candidate_band: np.ndarray,
                          missing_in_truth: np.ndarray,
                          missing_outside: np.ndarray) -> str:
    import cv2

    image = draw_image_edges(sample["frame"], sample, segments)
    cv2.putText(image, f"frame={int(sample['frame_index'])} "
                       "legacy C2 failure truth check", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                cv2.LINE_AA)
    bev_truth = _bev_panel(truth=truth_band, title="truth T_i (green)")
    bev_cand = _bev_panel(candidate=candidate_band,
                          title="candidate C_road (blue)")
    bev_diff = _bev_panel(truth=truth_band,
                          missing_in_truth=missing_in_truth,
                          missing_outside=missing_outside,
                          title="red=missing in truth orange=outside truth")
    h_img, w_img = image.shape[:2]
    h_p, w_p = bev_truth.shape[:2]
    canvas = np.zeros((max(h_img, h_p) * 2 - 0, w_img + w_p, 3),
                      dtype=np.uint8)
    canvas[0:h_img, 0:w_img] = image
    canvas[0:h_p, w_img:w_img + w_p] = bev_truth
    y2 = max(h_img, h_p)
    if y2 + h_p > canvas.shape[0]:
        canvas = np.pad(canvas, ((0, y2 + h_p - canvas.shape[0]), (0, 0),
                                 (0, 0)))
    canvas[y2:y2 + h_p, 0:w_p] = bev_cand
    x_diff = min(w_p, canvas.shape[1] - w_p)
    canvas[y2:y2 + h_p, x_diff:x_diff + w_p] = bev_diff
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas):
        raise AuditIncomplete(f"failed to write failure overlay: {path}")
    return sha256_file(path)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_summary_md(summary: dict) -> str:
    lines = [
        "# Native-536 C2 independent engine-truth audit (read-only)",
        "",
        "- **diagnostic_only**: true",
        "- **promotion_eligible**: false (no pass/fail verdict here)",
        "- **no_criterion_changes**: true (Round-1/Round-2 results unchanged)",
        f"- protocol: `{summary['prereg']['path']}`",
        f"- geometry snapshot: `{summary['geometry']['path']}` "
        f"SHA256 `{summary['geometry']['sha256']}`",
        f"- C2 frames: {summary['inputs']['frames_43']['frames']} "
        f"identity SHA256 `{summary['inputs']['frames_43']['sha256']}`",
        f"- legacy C2 replay matches frozen Round-2: "
        f"**{summary['legacy_check']['all_match_frozen']}**",
        "",
        "## 1. Deterministic truth T_i (43 frames)",
        "",
        f"- truth cells in fixed 60-cell band: min "
        f"**{summary['truth']['min']}**, median "
        f"**{summary['truth']['median']}**, max "
        f"**{summary['truth']['max']}**, mean "
        f"**{summary['truth']['mean']:.3f}**",
        f"- valid quads: {summary['geometry']['parse']['valid_quads']} "
        f"(skipped rows {summary['geometry']['parse']['skipped_rows']}, "
        f"degenerate {summary['geometry']['parse']['skipped_degenerate']})",
        "",
        "## 2. Historical model read-only baseline (43 frames, band B)",
        "",
        "| model | truth_cov mean/min | road_cov mean | paved_outside "
        "total/max | road_outside total | truth_missing total | "
        "road_cells min/max | legacy C2 bad |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for name in ("deployed", "s42_last", "s1337_last", "s2026_last"):
        m = summary["models"][name]
        agg = m["aggregate"]
        lines.append(
            f"| {name} | {agg['paved_coverage_mean']:.4f} / "
            f"{agg['paved_coverage_min']:.4f} | "
            f"{agg['road_coverage_mean']:.4f} | "
            f"{agg['paved_outside_total']} / "
            f"{agg['paved_outside_max']} | "
            f"{agg['road_outside_total']} | "
            f"{agg['truth_missing_total']} | "
            f"{agg['road_cells_min']} / {agg['road_cells_max']} | "
            f"{len(m['legacy_c2_bad'])} |")
    lines += [
        "",
        "All values are facts only; no new C2 threshold or pass/fail gate",
        "is defined by this audit.",
        "",
        "## 3. Legacy C2 failure-frame truth verification (17 records)",
        "",
        "| model | frame | cells/deployed | missing | in truth | "
        "outside truth |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for name in ("s42_last", "s1337_last", "s2026_last"):
        for row in summary["models"][name]["failure_verification"]:
            lines.append(
                f"| {name} | {row['frame']} | "
                f"{row['cells']}/{row['deployed_cells']} | "
                f"{row['missing_cells']} | {row['missing_in_truth']} | "
                f"{row['missing_outside_truth']} |")
    lines += [
        "",
        f"- total legacy records: "
        f"{summary['legacy_check']['failure_records']} "
        f"(expected {EXPECTED_C2_BAD_COUNT})",
        "",
        "## 4. f56 / grass linkage (44-68 band)",
        "",
        "| model | own_median | right_half_median | grass_max | "
        "f56 own/right/grass | paved_outside total/max |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for name in ("deployed", "s42_last", "s1337_last", "s2026_last"):
        m = summary["models"][name]
        f56 = m["f56"]
        ff = f56["f56"]
        agg = m["aggregate"]
        lines.append(
            f"| {name} | {f56['own_median']:.4f} | "
            f"{f56['right_half_median']:.4f} | {f56['grass_max']:.4f} | "
            f"{ff['own']:.4f}/{ff['right_half']:.4f}/{ff['grass']:.4f} | "
            f"{agg['paved_outside_total']}/{agg['paved_outside_max']} |")
    lines += [
        "",
        "## 5. Scope notes",
        "",
        "- This is a read-only baseline audit on historical models only;",
        "  it does not change Round-1/Round-2 verdicts or deploy weights.",
        "- C2 frames and truth overlays are evaluation/audit artifacts and",
        "  must never enter training or neighborhood frame repair.",
        "- Truth construction is independent of deployed/candidate masks;",
        "  f56/grass is reported so out-of-band expansion is not hidden.",
        "- No dynamic closed-loop or physical-vehicle capability is claimed.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Audit driver
# ---------------------------------------------------------------------------

def _source_sha() -> dict:
    return {
        "audit_script": sha256_file(Path(__file__).resolve()),
        "extract_script": sha256_file(SCRIPTS / "m5_extract_road_geometry.py"),
        "eval_script": sha256_file(SCRIPTS / "m5_native536_3seed_eval.py"),
        "occupancy": sha256_file(ROOT / "beamng_autopilot" / "occupancy.py"),
        "segmentation": sha256_file(
            ROOT / "beamng_autopilot" / "vision" / "segmentation.py"),
    }


def _load_frames() -> tuple[list[dict], dict, dict]:
    frames = []
    for index in ev.C2_FRAMES:
        sample = ev.load_trip_frame(index)
        path = ev.trip_frame_path(index)
        sample["frame_index"] = index
        sample["frame_path"] = path
        sample["frame_sha256"] = sha256_file(path)
        frames.append(sample)
    if len(frames) != len(ev.C2_FRAMES):
        raise AuditIncomplete("C2 frame count changed")
    identity = file_identity([f["frame_path"] for f in frames])
    if identity["sha256"] != C2_43_IDENTITY_SHA:
        raise AuditIncomplete(
            f"C2 43-frame identity {identity['sha256']} != frozen")
    full = file_identity([ev.trip_frame_path(i)
                          for i in range(ev.EXPECTED_TRIP_FRAMES)])
    if full["sha256"] != S51_69_IDENTITY_SHA:
        raise AuditIncomplete(
            f"s51 69-frame identity {full['sha256']} != frozen")
    return frames, identity, full


def _check_models() -> dict[str, str]:
    out = {}
    for name, (path, expected) in MODELS.items():
        if not path.is_file():
            raise AuditIncomplete(f"missing model {name}: {path}")
        digest = sha256_file(path)
        if digest != expected:
            raise AuditIncomplete(
                f"model {name} SHA256 changed: {digest} != {expected}")
        out[name] = digest
    return out


def _load_frozen_eval() -> dict:
    if not ROUND2_EVAL_SUMMARY.is_file():
        raise AuditIncomplete(f"missing frozen eval: {ROUND2_EVAL_SUMMARY}")
    digest = sha256_file(ROUND2_EVAL_SUMMARY)
    if digest != ROUND2_EVAL_SUMMARY_SHA:
        raise AuditIncomplete(
            f"frozen Round-2 summary SHA changed: {digest}")
    try:
        return json.loads(ROUND2_EVAL_SUMMARY.read_text(encoding="utf-8"))
    except Exception as exc:                 # noqa: BLE001
        raise AuditIncomplete(f"invalid frozen summary JSON: {exc}") from exc


def _aggregate(c2_rows: dict[int, dict]) -> dict:
    paved_cov = [row["paved_coverage"] for row in c2_rows.values()]
    road_cov = [row["road_coverage"] for row in c2_rows.values()]
    out = {
        "frames": len(c2_rows),
        "paved_coverage_mean": float(np.mean(paved_cov)),
        "paved_coverage_min": float(np.min(paved_cov)),
        "paved_coverage_max": float(np.max(paved_cov)),
        "road_coverage_mean": float(np.mean(road_cov)),
        "road_coverage_min": float(np.min(road_cov)),
        "paved_outside_total": int(sum(row["paved_outside"]
                                       for row in c2_rows.values())),
        "paved_outside_max": int(max(row["paved_outside"]
                                     for row in c2_rows.values())),
        "road_outside_total": int(sum(row["road_outside"]
                                      for row in c2_rows.values())),
        "road_outside_max": int(max(row["road_outside"]
                                    for row in c2_rows.values())),
        "truth_missing_total": int(sum(row["truth_missing"]
                                       for row in c2_rows.values())),
        "road_cells_min": int(min(row["road_cells"]
                                  for row in c2_rows.values())),
        "road_cells_max": int(max(row["road_cells"]
                                  for row in c2_rows.values())),
        "paved_cells_min": int(min(row["paved_cells"]
                                   for row in c2_rows.values())),
        "paved_cells_max": int(max(row["paved_cells"]
                                   for row in c2_rows.values())),
    }
    for key, value in out.items():
        if key != "frames" and not _finite_number(value):
            raise AuditIncomplete(f"non-finite aggregate {key}")
    return out


def run_audit(geometry_path: Path, out_base: Path) -> tuple[Path, dict]:
    created = datetime.now(timezone.utc).isoformat()
    if ROUND2_EVAL_SUMMARY.is_file() and \
            sha256_file(ROUND2_EVAL_SUMMARY) != ROUND2_EVAL_SUMMARY_SHA:
        raise AuditIncomplete("frozen Round-2 eval summary changed")
    model_shas_before = _check_models()
    frozen_summary = _load_frozen_eval()
    geometry = load_geometry_snapshot(geometry_path)
    geometry_sha = sha256_file(geometry_path)
    parsed = parse_road_quads(geometry)
    segments = _road_segments(geometry)
    frames, identity43, identity69 = _load_frames()

    # 1. deterministic truth for all 43 frames (recomputed twice)
    truth_by_frame: dict[int, dict] = {}
    truth_manifest_frames = []
    for sample in frames:
        index = int(sample["frame_index"])
        pos = np.asarray(sample["pos"], dtype=float)
        heading = float(sample["heading"])
        first = compute_truth_grid(parsed, pos, heading)
        second = compute_truth_grid(parsed, pos, heading)
        if not np.array_equal(first["truth_grid"], second["truth_grid"]):
            raise AuditIncomplete(f"non-deterministic truth at frame {index}")
        if not np.array_equal(first["truth_band"], second["truth_band"]):
            raise AuditIncomplete(f"non-deterministic truth band at frame {index}")
        entries = cell_entries(first["truth_band"], first["grid"])
        if len(entries) != first["truth_cells"]:
            raise AuditIncomplete(f"truth cell count mismatch at frame {index}")
        truth_by_frame[index] = first
        truth_manifest_frames.append({
            "frame": index,
            "frame_npz": sample["filename"],
            "frame_sha256": sample["frame_sha256"],
            "truth_cells": first["truth_cells"],
            "truth_band_sha256": truth_band_hash(entries),
            "cells": entries,
            "contributing_roads": first["contributing_roads"],
        })

    # 2. historical models: C2 band metrics + legacy reproduction + f56
    model_records: dict[str, dict] = {}
    road_grids: dict[str, dict[int, object]] = {}
    paved_grids: dict[str, dict[int, object]] = {}
    for name in ("deployed", "s42_last", "s1337_last", "s2026_last"):
        path = MODELS[name][0]
        print(f"[truth-audit] loading {name}: {path}", flush=True)
        from beamng_autopilot.vision.segmentation import Segmenter
        seg = Segmenter(model_path=str(path))
        c2_rows: dict[int, dict] = {}
        road_grids[name] = {}
        paved_grids[name] = {}
        for sample in frames:
            index = int(sample["frame_index"])
            frame = sample["frame"]
            pos = np.asarray(sample["pos"], dtype=float)
            heading = float(sample["heading"])
            road_mask, paved_mask = model_prediction_masks(seg, frame)
            road_grid = project_mask(road_mask, sample["cam"], pos, heading)
            paved_grid = project_mask(paved_mask, sample["cam"], pos, heading)
            truth_band = truth_by_frame[index]["truth_band"]
            band = truth_by_frame[index]["band"]
            metrics = band_metrics(truth_band, road_grid, paved_grid, band)
            metrics.pop("missing_mask")
            c2_rows[index] = metrics
            road_grids[name][index] = road_grid
            paved_grids[name][index] = paved_grid
        bands_rows = ev.bands_for(seg)
        if name == "deployed":
            ev.verify_deployed_band_reference(
                bands_rows, ev.reference_bands())
        f56 = f56_summary(bands_rows)
        del seg
        model_records[name] = {
            "path": repo_relative(path),
            "sha256": model_shas_before[name],
            "c2": {str(index): row for index, row in sorted(c2_rows.items())},
            "aggregate": _aggregate(c2_rows),
            "f56": f56,
            "failure_verification": [],
        }
        print(f"[truth-audit] {name}: paved_cov mean="
              f"{model_records[name]['aggregate']['paved_coverage_mean']:.4f} "
              f"outside_total="
              f"{model_records[name]['aggregate']['paved_outside_total']}",
              flush=True)

    # 3. legacy C2 reproduction (fail closed on any difference)
    dep_cells = {int(k): int(v["road_cells"])
                 for k, v in model_records["deployed"]["c2"].items()}
    legacy_check_rows = {}
    failure_count = 0
    for name in ("deployed", "s42_last", "s1337_last", "s2026_last"):
        cells = {int(k): int(v["road_cells"])
                 for k, v in model_records[name]["c2"].items()}
        bad = legacy_c2_bad(cells, dep_cells)
        expected = EXPECTED_LEGACY_BAD[name]
        frozen_bad = ((frozen_summary.get("criteria") or {}).get(name) or {}
                      ).get("2", {}).get("bad", {})
        normalized_frozen = {str(k): v for k, v in frozen_bad.items()}
        if bad != expected or normalized_frozen != expected:
            raise AuditIncomplete(
                f"legacy C2 mismatch for {name}: computed={bad}, "
                f"frozen={normalized_frozen}, expected={expected}")
        model_records[name]["legacy_c2_bad"] = bad
        legacy_check_rows[name] = {
            "bad_frames": sorted(int(k) for k in bad),
            "matches_frozen_round2": True,
        }
        failure_count += len(bad)
    if failure_count != EXPECTED_C2_BAD_COUNT:
        raise AuditIncomplete(
            f"legacy failure count {failure_count} != {EXPECTED_C2_BAD_COUNT}")

    # 4. per-failure truth verification + overlays
    out_dir = None
    stamp = time.strftime("audit_%Y%m%d_%H%M%S", time.localtime())
    out_base.mkdir(parents=True, exist_ok=True)
    candidate = out_base / stamp
    suffix = 1
    while candidate.exists():
        candidate = out_base / f"{stamp}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=False, exist_ok=False)
    out_dir = candidate

    truth_overlay_dir = out_dir / "truth_overlays"
    fail_overlay_dir = out_dir / "c2_fail_truth_overlays"
    sample_by_frame = {int(s["frame_index"]): s for s in frames}

    # truth overlays (43)
    for entry in truth_manifest_frames:
        index = int(entry["frame"])
        path = truth_overlay_dir / f"frame_d{index + 1:05d}.png"
        digest = write_truth_overlay(
            path, sample_by_frame[index], segments,
            truth_by_frame[index]["truth_band"], entry["truth_cells"])
        entry["overlay"] = repo_relative(path)
        entry["overlay_sha256"] = digest

    # 17 failure records
    frozen_evidence = frozen_summary.get("c2_fail_evidence") or {}
    for name in ("s42_last", "s1337_last", "s2026_last"):
        bad = model_records[name]["legacy_c2_bad"]
        frozen_rows = {int(r["frame"]): r
                       for r in (frozen_evidence.get(name) or [])}
        if set(frozen_rows) != {int(k) for k in bad}:
            raise AuditIncomplete(
                f"frozen failure evidence frames differ for {name}")
        records = []
        for frame_key in sorted(bad, key=int):
            index = int(frame_key)
            sample = sample_by_frame[index]
            truth_entry = next(e for e in truth_manifest_frames
                               if e["frame"] == index)
            truth_band = truth_by_frame[index]["truth_band"]
            band = truth_by_frame[index]["band"]
            missing = missing_vs_deployed(
                road_grids["deployed"][index], road_grids[name][index], band)
            frozen_missing = (
                frozen_rows[index].get("missing_vs_deployed_cells") or [])
            norm = lambda rows: sorted(
                (int(r["row"]), int(r["col"]), round(float(r["fwd"]), 3),
                 round(float(r["lat"]), 3)) for r in rows)
            if norm(missing) != norm(frozen_missing):
                raise AuditIncomplete(
                    f"missing-cell coordinates differ for {name} f{index}")
            if int(frozen_rows[index].get("missing_vs_deployed_count", -1)) \
                    != len(missing):
                raise AuditIncomplete(
                    f"frozen missing count differs for {name} f{index}")
            if int(frozen_rows[index].get("cells", -1)) != \
                    int(bad[frame_key]["cells"]) or \
                    int(frozen_rows[index].get("deployed_cells", -1)) != \
                    int(bad[frame_key]["deployed_cells"]):
                raise AuditIncomplete(
                    f"frozen failure cells differ for {name} f{index}")
            missing_in = np.zeros((N_ROWS, N_COLS), dtype=bool)
            missing_out = np.zeros((N_ROWS, N_COLS), dtype=bool)
            cells_detail = []
            for item in missing:
                in_truth = bool(truth_band[item["row"], item["col"]])
                row = {**item, "in_truth": in_truth}
                cells_detail.append(row)
                if in_truth:
                    missing_in[item["row"], item["col"]] = True
                else:
                    missing_out[item["row"], item["col"]] = True
            overlay_path = (fail_overlay_dir
                            / f"{name}_f{index}.png")
            candidate_band = ((np.asarray(road_grids[name][index].drivable)
                               > 0) & band)
            overlay_sha = write_failure_overlay(
                overlay_path, sample, segments, truth_band,
                candidate_band, missing_in, missing_out)
            records.append({
                "frame": index,
                "frame_npz": sample["filename"],
                "cells": int(bad[frame_key]["cells"]),
                "deployed_cells": int(bad[frame_key]["deployed_cells"]),
                "reason": bad[frame_key]["reason"],
                "missing_cells": len(missing),
                "missing_in_truth": int(missing_in.sum()),
                "missing_outside_truth": int(missing_out.sum()),
                "missing_cells_detail": cells_detail,
                "overlay": repo_relative(overlay_path),
                "overlay_sha256": overlay_sha,
                "truth_band_sha256": truth_entry["truth_band_sha256"],
            })
        model_records[name]["failure_verification"] = records

    # 5. identity checks after run
    if _check_models() != model_shas_before:
        raise AuditIncomplete("model hashes changed during audit")
    if sha256_file(ROUND2_EVAL_SUMMARY) != ROUND2_EVAL_SUMMARY_SHA:
        raise AuditIncomplete("frozen Round-2 summary changed during audit")

    truth_counts = [e["truth_cells"] for e in truth_manifest_frames]
    summary = {
        "diagnostic_only": True,
        "promotion_eligible": False,
        "no_criterion_changes": True,
        "created": created,
        "argv": sys.argv,
        "prereg": {
            "path": repo_relative(PREREG_DOC),
            "sha256": sha256_file(PREREG_DOC),
        },
        "source_sha256": _source_sha(),
        "environment": {k: v for k, v in sorted(os.environ.items())
                        if k.startswith("BEAMNG_")},
        "geometry": {
            "path": repo_relative(geometry_path),
            "sha256": geometry_sha,
            "schema": geometry.get("schema"),
            "map": geometry.get("map"),
            "source": geometry.get("source"),
            "map_source": geometry.get("map_source"),
            "extracted_at_utc": geometry.get("extracted_at_utc"),
            "beamngpy_version": geometry.get("beamngpy_version"),
            "beamng_home_name": geometry.get("beamng_home_name"),
            "snapshot_content_sha256": geometry.get("snapshot_content_sha256"),
            "summary": geometry.get("summary"),
            "sanitize": geometry.get("sanitize"),
            "parse": parsed["stats"],
        },
        "inputs": {
            "frames_43": identity43,
            "s51_69_identity_sha256": identity69["sha256"],
            "models": model_shas_before,
            "frozen_eval_summary": {
                "path": repo_relative(ROUND2_EVAL_SUMMARY),
                "sha256": ROUND2_EVAL_SUMMARY_SHA,
            },
        },
        "truth": {
            "frames": len(truth_counts),
            "min": int(min(truth_counts)),
            "max": int(max(truth_counts)),
            "median": float(np.median(truth_counts)),
            "mean": float(np.mean(truth_counts)),
            "manifest": repo_relative(out_dir / "truth_manifest.json"),
        },
        "legacy_check": {
            "all_match_frozen": True,
            "failure_records": failure_count,
            "expected_failure_records": EXPECTED_C2_BAD_COUNT,
            "models": legacy_check_rows,
        },
        "models": model_records,
        "scope_notes": [
            "diagnostic_only; no new C2 threshold or pass/fail verdict",
            "historical models only; no training or candidate selection",
            "Round-1/Round-2 verdicts and deployed weights unchanged",
            "truth/overlays are audit artifacts, never training data",
            "no dynamic closed-loop or physical-vehicle claim",
        ],
    }

    # 6. write artifacts atomically-ish (new directory)
    run_identity = {
        "diagnostic_only": True,
        "promotion_eligible": False,
        "no_criterion_changes": True,
        "created": created,
        "argv": sys.argv,
        "prereg": summary["prereg"],
        "source_sha256": summary["source_sha256"],
        "environment": summary["environment"],
        "geometry": summary["geometry"],
        "inputs": summary["inputs"],
    }
    truth_manifest = {
        "diagnostic_only": True,
        "geometry_sha256": geometry_sha,
        "truth_frames": truth_manifest_frames,
        "manifest_sha256": hashlib.sha256(json.dumps(
            truth_manifest_frames, ensure_ascii=False, sort_keys=True,
            separators=(",", ":")).encode("utf-8")).hexdigest(),
    }
    (out_dir / "run_identity.json").write_text(
        json.dumps(run_identity, ensure_ascii=False, indent=1),
        encoding="utf-8")
    (out_dir / "truth_manifest.json").write_text(
        json.dumps(truth_manifest, ensure_ascii=False, indent=1),
        encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1),
        encoding="utf-8")
    (out_dir / "summary.md").write_text(
        render_summary_md(summary), encoding="utf-8")
    print(f"[truth-audit] written {out_dir}", flush=True)
    return out_dir, summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
    ap.add_argument("--out-base", type=Path, default=DEFAULT_OUT_BASE)
    args = ap.parse_args(argv)
    try:
        run_audit(args.geometry, args.out_base)
    except AuditIncomplete as exc:
        raise SystemExit(f"[truth-audit] INCOMPLETE: {exc}") from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
