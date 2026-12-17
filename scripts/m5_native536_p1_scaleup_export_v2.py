"""Guardrails-v2 clean export for the P1 scaleup collection (frozen v1 untouched).

Reads one or more ``native536-p1-scaleup-collect-v2`` collection run
directories, verifies every guard/provenance record and recomputes the guarded
brightness/truth-quality gate from each saved npz using
``m5_native536_p1_guardrails_v2``, then writes independent curated run
directories with only eligible frames plus per-directory ``annotation.json``
(truth_contract v1, label_source engine_verified) and ``meta.json``.

Guardrails-v2 export behaviour:

* ``drive_in_lane=false`` collections drop any frame with ``line_px_lower != 0``;
* any frame with ``line_px_lower > 0`` is checked against
  ``center_straddle_frac <= 0.25`` regardless of total line pixels;
* single-centerline wrong-way frames (``line_px_left == 0`` and
  ``line_lower_x_median > 0.58``) are dropped;
* half-road ``ROAD=0`` truncation diagnostic is recomputed and compared with
  the collector record; suspect frames are dropped with
  ``road0_truncation_suspect`` and a per-cell <=5% hard cap applies.

The aligned ``road_truth_quality`` check remains an explicit per-frame filter:
an eligible frame with ``rtq.bad`` is dropped with
``road_truth_quality:<reason>`` recorded, subject to a per-cell <=5% hard cap on
the eligible drop rate; an unverifiable palette/annotation
(``sky_checked=False``), a contradiction, registry-hash mismatch, incomplete
cell, leakage against the exclusion registry, quota failure, or credential
failure are fail-closed errors and no partial curated directory is written.

Quota enforcement is fail-closed and requires an explicit caller-supplied
quota spec; no unreviewed post-hoc quota numbers are embedded in this script.

The export also records each route's LINE annotation behaviour from the
aligned engine annotation/label arrays: lower-half line pixel bands, right
lower-band LINE=2 presence, and per-line-class pixel counts from the live
palette.  This is a factual annotation summary; visual confirmation that a
particular visible white edge line is/is not marked LINE=2 remains a separate
agent review with ``human_line_signoff=false``.

No existing dataset, model, registry, plan, or frozen Pilot artifact is
modified.  Output directories are new and may be marked OS read-only for
files after writing.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import stat
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import m5_native536_p1_guardrails_v2 as guardrails
import m5_native536_p1_pilot_collect_v2 as v2
from beamng_autopilot.experiments.auto_truth import road_truth_quality
from beamng_autopilot.experiments.credentials import (
    folder_road_credential,
    truth_verified,
)
from beamng_autopilot_tech.annotations import to_label

W, H = v2.W, v2.H
COLLECT_SCHEMA = "native536-p1-scaleup-collect-v2"
PLAN_SCHEMA = "native536-p1-scaleup-plan-v2"
REGISTRY_SCHEMA = "native536-p1-exclusion-registry-v2"
META_SCHEMA = "native536-p1-scaleup-curated-meta-v2"
REPORT_SCHEMA = "native536-p1-scaleup-export-v2"
EXPORT_VERSION = "native536_p1_scaleup_export_v2"
QUOTA_SPEC_SCHEMA = "native536-p1-curated-quota-spec-v1"
MIN_DIST_M = 500.0
MAX_ELIGIBLE_RTQ_DROP_FRAC = 0.05
MAX_ELIGIBLE_ROAD0_DROP_FRAC = 0.05
GAME_VERSION = "BeamNG.tech 0.38.5.0"
RENDERER_VERSION = "beamngpy 1.35.1"
CAMERA_NAME = "p1_scaleup_cam"
CAMERA_CONFIG = {
    "name": CAMERA_NAME,
    "resolution": [1076, 806],
    "width": W,
    "height": H,
    "pos": [0.0, -1.216, 1.386],
    "dir": [0.0, -0.99994, -0.0112],
    "up": [0.0, -0.0112, 0.99994],
    "field_of_view_y": 65.0,
    "near_far_planes": [0.05, 150.0],
}
LINE_LOWER_Y_FRAC = 0.55
LINE_LEFT_CUTOFF_X = 0.48
LINE_CENTER_BAND = (0.42, 0.58)
LINE_RIGHT_CUTOFF_X = 0.58

ASSET_POLICY = {
    "A": {
        "asset_role": "asset_a_eval_only_holdout",
        "label_usage": "evaluation_only",
        "allowed_use": (
            "Round-4 final confirmation only after explicit human and "
            "Antigravity authorization; locked before scaleup collection"),
        "forbidden_uses": [
            "training",
            "validation_or_model_selection",
            "exploratory_eval_before_round4_final_confirmation",
            "round4_consumption_without_authorization",
        ],
        "cell_assets": ("A", "L2"),
    },
    "B": {
        "asset_role": "asset_b_training_expansion",
        "label_usage": "training_expansion_only",
        "allowed_use": (
            "training expansion only after unified review authorization; "
            "not an evaluation/holdout set"),
        "forbidden_uses": [
            "final_holdout_or_validation",
            "training_without_review_authorization",
        ],
        "cell_assets": ("B",),
    },
}


class ExportError(RuntimeError):
    """Fail-closed export/validation error; no curated frames are written."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rid_norm(value) -> str:
    return v2.rid_norm(value)


def _rel(path: Path, root: Path = ROOT) -> str:
    try:
        return str(Path(path).resolve().relative_to(root.resolve()))
    except (OSError, ValueError):
        return str(Path(path))


def _resolve_recorded_path(value: str) -> Path:
    p = Path(str(value))
    return p if p.is_absolute() else ROOT / p


def _read_json(path: Path) -> dict:
    try:
        blob = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ExportError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(blob, dict):
        raise ExportError(f"JSON root must be an object: {path}")
    return blob


def slugify(text: str) -> str:
    out = []
    prev_us = False
    for ch in str(text).lower():
        if ch.isalnum():
            out.append(ch)
            prev_us = False
        elif not prev_us:
            out.append("_")
            prev_us = True
    return "".join(out).strip("_")


def run_dir_name(cell_name: str) -> str:
    slug = slugify(cell_name)
    if not slug:
        raise ExportError(f"cell name has no usable characters: {cell_name!r}")
    return f"run_{slug}"


def load_registry(path: Path, expected_sha: str) -> tuple[dict, str]:
    if not path.is_file():
        raise ExportError(f"registry not found: {path}")
    actual = sha256_file(path)
    if not expected_sha or actual.lower() != str(expected_sha).strip().lower():
        raise ExportError(
            f"registry SHA256 mismatch: expected {expected_sha!r}, "
            f"got {actual}")
    registry = _read_json(path)
    if registry.get("schema") != REGISTRY_SCHEMA:
        raise ExportError(
            f"unexpected registry schema {registry.get('schema')!r}")
    reserved = registry.get("reserved_targets")
    if not isinstance(reserved, dict):
        raise ExportError("registry missing reserved_targets")
    if reserved.get("status") != "locked":
        raise ExportError(
            f"reserved_targets.status is not locked: "
            f"{reserved.get('status')!r}")
    validation = reserved.get("validation")
    if not isinstance(validation, dict) or validation.get("passed") is not True:
        raise ExportError("registry reserved_targets.validation.passed is not true")
    targets = reserved.get("targets")
    if not isinstance(targets, list) or not targets:
        raise ExportError("registry has no reserved targets")
    return registry, actual


def registry_index(registry: dict) -> dict:
    content, files, labels = set(), set(), set()
    roads: dict[str, set[str]] = {}
    positions: dict[str, list[list[float]]] = {}
    record_count = 0
    for payload in (registry.get("sets") or {}).values():
        if not isinstance(payload, dict):
            continue
        for rec in payload.get("records") or []:
            if not isinstance(rec, dict):
                continue
            record_count += 1
            if rec.get("image_sha"):
                content.add(str(rec["image_sha"]))
            if rec.get("file_sha256"):
                files.add(str(rec["file_sha256"]))
            if rec.get("label_sha"):
                labels.add(str(rec["label_sha"]))
            mp = str(rec.get("map") or "")
            if rec.get("road_id") and mp:
                roads.setdefault(mp, set()).add(rid_norm(rec["road_id"]))
            pos = rec.get("pos")
            if (mp and isinstance(pos, (list, tuple)) and len(pos) >= 2):
                try:
                    x, y = float(pos[0]), float(pos[1])
                except (TypeError, ValueError):
                    continue
                if np.isfinite(x) and np.isfinite(y):
                    positions.setdefault(mp, []).append([x, y])
    return {
        "content_hashes": content,
        "file_hashes": files,
        "label_hashes": labels,
        "roads_by_map": roads,
        "positions_by_map": positions,
        "record_count": record_count,
    }


def _target_map(registry: dict) -> dict:
    out = {}
    for t in (registry.get("reserved_targets") or {}).get("targets") or []:
        if isinstance(t, dict) and t.get("id"):
            out[str(t["id"])] = t
    if not out:
        raise ExportError("registry reserved target list is empty")
    return out


def line_annotation_behavior(label, annotation, annotation_meta: dict) -> dict:
    """Factual LINE==2 distribution from the aligned engine label/annotation."""
    lab = np.asarray(label)
    ann = np.asarray(annotation)
    if lab.ndim != 2 or ann.shape[:2] != lab.shape:
        raise ExportError("label/annotation shape mismatch in line behavior")
    h, w = lab.shape
    line = lab == 2
    lower = line[int(h * LINE_LOWER_Y_FRAC):, :]
    xs = (np.arange(w, dtype=np.float64) + 0.5) / float(w)
    left_mask = xs < LINE_LEFT_CUTOFF_X
    center_mask = ((xs >= LINE_CENTER_BAND[0]) &
                   (xs <= LINE_CENTER_BAND[1]))
    right_mask = xs > LINE_RIGHT_CUTOFF_X
    lower_px = int(lower.sum())
    right_px = int(lower[:, right_mask].sum())
    hist10 = [0.0] * 10
    if lower_px:
        _ys, x_idx = np.where(lower)
        xn = (x_idx.astype(np.float64) + 0.5) / float(w)
        counts, _edges = np.histogram(
            np.clip(xn, 0.0, 1.0), bins=10, range=(0.0, 1.0))
        hist10 = [round(float(c) / float(lower_px), 6) for c in counts]

    palette = annotation_meta.get("palette") if isinstance(
        annotation_meta, dict) else None
    line_colors = []
    if isinstance(palette, dict):
        line_colors = [tuple(int(v) for v in c)
                       for c in (palette.get("line") or [])]
    line_color_set = set(line_colors)
    classes = annotation_meta.get("annotation_classes") if isinstance(
        annotation_meta, dict) else {}
    class_stats = {}
    for name, color in (classes or {}).items():
        try:
            rgb = tuple(int(v) for v in color)
        except (TypeError, ValueError):
            continue
        if rgb not in line_color_set:
            continue
        match = (ann[:, :, :3] == np.asarray(rgb, dtype=np.uint8)).all(axis=2)
        full = int(match.sum())
        low = match[int(h * LINE_LOWER_Y_FRAC):, :]
        class_stats[str(name)] = {
            "color": list(rgb),
            "px_full": full,
            "px_lower": int(low.sum()),
            "px_left_lower": int(low[:, left_mask].sum()),
            "px_center_lower": int(low[:, center_mask].sum()),
            "px_right_lower": int(low[:, right_mask].sum()),
        }
    return {
        "line_px_full": int(line.sum()),
        "line_px_lower": lower_px,
        "line_px_left_lower": int(lower[:, left_mask].sum()),
        "line_px_center_lower": int(lower[:, center_mask].sum()),
        "line_px_right_lower": right_px,
        "line_lower_x_hist10": hist10,
        "has_any_line": bool(line.any()),
        "has_right_lower_line": bool(right_px > 0),
        "line_classes_px": class_stats,
    }


def summarize_line_behavior(behaviors: list[dict]) -> dict:
    n = len(behaviors)
    if not n:
        raise ExportError("cannot summarize empty line behavior list")

    def nums(key):
        return [int(b.get(key) or 0) for b in behaviors]

    def stats(values):
        arr = np.asarray(values, dtype=float)
        return {
            "min": int(arr.min()),
            "median": round(float(np.median(arr)), 3),
            "mean": round(float(arr.mean()), 3),
            "max": int(arr.max()),
            "total": int(arr.sum()),
        }

    hist_means = []
    for i in range(10):
        vals = [float((b.get("line_lower_x_hist10") or [0.0] * 10)[i])
                for b in behaviors]
        hist_means.append(round(float(np.mean(vals)), 6))
    class_totals: dict[str, dict] = {}
    for b in behaviors:
        for name, row in (b.get("line_classes_px") or {}).items():
            cur = class_totals.setdefault(name, {
                "color": row.get("color"),
                "px_full_total": 0,
                "px_lower_total": 0,
                "px_right_lower_total": 0,
                "frames_with_any": 0,
            })
            cur["px_full_total"] += int(row.get("px_full") or 0)
            cur["px_lower_total"] += int(row.get("px_lower") or 0)
            cur["px_right_lower_total"] += int(
                row.get("px_right_lower") or 0)
            if int(row.get("px_full") or 0) > 0:
                cur["frames_with_any"] += 1
    any_frames = sum(1 for b in behaviors if b.get("has_any_line"))
    right_frames = sum(1 for b in behaviors if b.get("has_right_lower_line"))
    lower_frames = sum(1 for b in behaviors
                       if int(b.get("line_px_lower") or 0) > 0)
    left_frames = sum(1 for b in behaviors
                      if int(b.get("line_px_left_lower") or 0) > 0)
    return {
        "definition": {
            "lower_y_frac": LINE_LOWER_Y_FRAC,
            "left_cutoff_x": LINE_LEFT_CUTOFF_X,
            "center_band": list(LINE_CENTER_BAND),
            "right_cutoff_x": LINE_RIGHT_CUTOFF_X,
            "line_class": 2,
            "note": (
                "right_lower_line2_detected is a label/palette fact; whether "
                "a visible right white edge line is marked LINE=2 requires "
                "the separate visual review record (human_line_signoff=false)"),
        },
        "frames_total": n,
        "frames_with_any_line": any_frames,
        "frames_without_line": n - any_frames,
        "frames_with_lower_line": lower_frames,
        "frames_with_left_lower_line": left_frames,
        "frames_with_right_lower_line": right_frames,
        "line_px_full": stats(nums("line_px_full")),
        "line_px_lower": stats(nums("line_px_lower")),
        "line_px_left_lower": stats(nums("line_px_left_lower")),
        "line_px_center_lower": stats(nums("line_px_center_lower")),
        "line_px_right_lower": stats(nums("line_px_right_lower")),
        "mean_line_lower_x_hist10": hist_means,
        "annotation_line_class_px": class_totals,
        "right_lower_line2_detected": bool(right_frames > 0),
    }


def _cell_frame_records(cell_rec: dict, frames: list[dict]) -> list[dict]:
    name = str(cell_rec["cell"])
    out = [f for f in frames if str(f.get("cell")) == name]
    indices = []
    for f in out:
        try:
            indices.append(int(f.get("i")))
        except (TypeError, ValueError) as exc:
            raise ExportError(f"cell {name}: frame index invalid") from exc
    expected = list(range(int(cell_rec.get("frames_saved") or 0)))
    if sorted(indices) != expected:
        raise ExportError(
            f"cell {name}: frame indices {sorted(indices)[:8]}... do not "
            f"match 0..{len(expected) - 1}")
    return sorted(out, key=lambda f: int(f["i"]))


def _validate_collection_cell(
        collection_dir: Path, meta: dict, meta_sha: str, cell_rec: dict,
        asset: str, registry: dict, targets: dict, registry_sha: str,
        policy: dict) -> dict:
    name = str(cell_rec.get("cell") or "")
    if not name:
        raise ExportError("cell record missing cell name")
    cell_asset = str(cell_rec.get("asset") or "")
    if cell_asset not in policy["cell_assets"]:
        raise ExportError(
            f"cell {name}: asset {cell_asset!r} not allowed for Asset {asset}")
    target_id = str(cell_rec.get("registry_target_id") or "")
    target = targets.get(target_id)
    if target is None:
        raise ExportError(f"cell {name}: unknown reserved target {target_id!r}")
    if str(target.get("asset") or "") != asset:
        raise ExportError(
            f"cell {name}: target asset {target.get('asset')!r} != Asset {asset}")
    mp = str(cell_rec.get("map") or "")
    if mp != str(meta.get("map") or "") or mp != str(target.get("map") or ""):
        raise ExportError(
            f"cell {name}: map mismatch cell={mp!r} meta={meta.get('map')!r} "
            f"target={target.get('map')!r}")
    road_id = rid_norm(cell_rec.get("road_id"))
    if road_id != rid_norm(target.get("road_id")):
        raise ExportError(
            f"cell {name}: road_id {road_id!r} != target "
            f"{target.get('road_id')!r}")
    req = cell_rec.get("requested")
    if not isinstance(req, dict):
        raise ExportError(f"cell {name}: missing requested block")
    try:
        requested_frames = int(req.get("frames"))
    except (TypeError, ValueError) as exc:
        raise ExportError(f"cell {name}: invalid requested frames") from exc
    if requested_frames <= 0 or requested_frames > 120:
        raise ExportError(
            f"cell {name}: requested frames {requested_frames} outside 1..120")
    if str(cell_rec.get("status")) != "collected":
        raise ExportError(
            f"cell {name}: status is {cell_rec.get('status')!r}, not collected")
    if int(cell_rec.get("frames_saved") or 0) != requested_frames:
        raise ExportError(
            f"cell {name}: frames_saved {cell_rec.get('frames_saved')} != "
            f"requested {requested_frames}")
    if cell_rec.get("headlights_verified") is not True:
        raise ExportError(f"cell {name}: headlights_verified is not true")
    env = cell_rec.get("environment")
    if not isinstance(env, dict) or env.get("valid") is not True:
        raise ExportError(f"cell {name}: environment readback invalid")
    if not isinstance(req.get("drive_in_lane"), bool):
        raise ExportError(
            f"cell {name}: requested drive_in_lane must be boolean")
    probe = cell_rec.get("pose_probe")
    if not isinstance(probe, dict) or probe.get("ok") is not True:
        raise ExportError(f"cell {name}: pose_probe not ok")
    if probe.get("guardrails_version") != guardrails.SCHEMA:
        raise ExportError(
            f"cell {name}: pose_probe guardrails_version "
            f"{probe.get('guardrails_version')!r} != {guardrails.SCHEMA!r}")
    if bool(probe.get("drive_in_lane")) != bool(req.get("drive_in_lane")):
        raise ExportError(f"cell {name}: pose_probe drive_in_lane mismatch")
    if cell_rec.get("driving_state_issues"):
        raise ExportError(
            f"cell {name}: driving_state_issues "
            f"{cell_rec.get('driving_state_issues')!r}")
    try:
        warmup_moved = float(cell_rec.get("warmup_moved_m"))
    except (TypeError, ValueError) as exc:
        raise ExportError(f"cell {name}: invalid warmup_moved_m") from exc
    if not np.isfinite(warmup_moved) or warmup_moved < v2.MIN_WARMUP_MOVED_M:
        raise ExportError(
            f"cell {name}: warmup_moved_m {warmup_moved} < "
            f"{v2.MIN_WARMUP_MOVED_M}")
    if (int(req.get("headlights") or 0) >= 1
            and str(req.get("quality_mode")) == "lowlight"):
        effect = cell_rec.get("headlight_effect")
        if not isinstance(effect, dict) or effect.get("ok") is not True:
            raise ExportError(
                f"cell {name}: lowlight headlight_effect is not ok")
    _ = (collection_dir, meta, meta_sha, registry, registry_sha)
    return {
        "cell": name,
        "asset": cell_asset,
        "target_id": target_id,
        "stratum": str(cell_rec.get("stratum") or ""),
        "map": mp,
        "road_id": road_id,
        "requested": req,
        "cell_record": cell_rec,
    }


def _inspect_frame(collection_dir: Path, meta: dict, frame_rec: dict,
                   cell: dict, annotation_meta: dict) -> dict:
    rel_path = str(frame_rec.get("path") or "")
    if not rel_path:
        raise ExportError(f"cell {cell['cell']}: frame record missing path")
    p = Path(rel_path)
    if p.is_absolute() or ".." in p.parts:
        raise ExportError(
            f"cell {cell['cell']}: unsafe frame path {rel_path!r}")
    src = collection_dir / p
    if not src.is_file():
        raise ExportError(f"cell {cell['cell']}: missing frame {src}")
    raw = src.read_bytes()
    file_sha = sha256_bytes(raw)
    try:
        with np.load(io.BytesIO(raw), allow_pickle=True) as z:
            files = set(z.files)
            required = {"colour", "label", "annotation", "annotation_raw",
                        "label_source", "palette_version"}
            missing = sorted(required - files)
            if missing:
                raise ExportError(
                    f"cell {cell['cell']}: frame {src.name} missing keys "
                    f"{missing}")
            colour = np.ascontiguousarray(z["colour"], dtype=np.uint8)
            label = np.ascontiguousarray(z["label"], dtype=np.uint8)
            annotation = np.ascontiguousarray(z["annotation"], dtype=np.uint8)
            annotation_raw = np.ascontiguousarray(
                z["annotation_raw"], dtype=np.uint8)
            label_source = str(np.asarray(z["label_source"]).item())
            palette_version = str(
                np.asarray(z["palette_version"]).item())
    except ExportError:
        raise
    except Exception as exc:                      # noqa: BLE001
        raise ExportError(f"cannot read frame {src}: {exc}") from exc

    if colour.shape != (H, W, 3):
        raise ExportError(
            f"cell {cell['cell']}: frame {src.name} colour shape "
            f"{colour.shape} != {(H, W, 3)}")
    if label.shape != (H, W):
        raise ExportError(
            f"cell {cell['cell']}: frame {src.name} label shape "
            f"{label.shape} != {(H, W)}")
    if annotation.shape[:2] != (H, W) or annotation.ndim != 3:
        raise ExportError(
            f"cell {cell['cell']}: frame {src.name} annotation shape "
            f"{annotation.shape} != {(H, W, 3)}")
    if annotation_raw.ndim != 3 or annotation_raw.shape[2] < 3:
        raise ExportError(
            f"cell {cell['cell']}: frame {src.name} annotation_raw invalid")
    if label_source != "beamng_tech_annotation":
        raise ExportError(
            f"cell {cell['cell']}: frame {src.name} label_source "
            f"{label_source!r}")
    if palette_version != str(meta.get("palette_version") or ""):
        raise ExportError(
            f"cell {cell['cell']}: frame {src.name} palette_version "
            f"{palette_version!r} != meta")

    ann_meta = meta.get("annotation")
    palette = ann_meta.get("palette") if isinstance(ann_meta, dict) else None
    if not isinstance(palette, dict):
        raise ExportError("collection meta missing annotation.palette")
    road_colors = [tuple(int(v) for v in c)
                   for c in (palette.get("road") or [])]
    line_colors = [tuple(int(v) for v in c)
                   for c in (palette.get("line") or [])]
    if not road_colors or not line_colors:
        raise ExportError("collection meta palette missing road/line colors")
    expected_label = to_label(annotation, road_colors=road_colors,
                              line_colors=line_colors)
    if not np.array_equal(expected_label, label):
        raise ExportError(
            f"cell {cell['cell']}: frame {src.name} label does not match "
            f"palette-resolved annotation")

    image_sha = sha256_bytes(colour.tobytes())
    label_sha = sha256_bytes(label.tobytes())
    road_px = int(np.count_nonzero(label == 1))
    line_px = int(np.count_nonzero(label == 2))
    bg_px = int(np.count_nonzero(label == 0))
    if frame_rec.get("road_pixels") != road_px:
        raise ExportError(
            f"cell {cell['cell']}: frame {src.name} road_pixels mismatch")
    if frame_rec.get("line_pixels") != line_px:
        raise ExportError(
            f"cell {cell['cell']}: frame {src.name} line_pixels mismatch")
    if frame_rec.get("background_or_unmapped_pixels") != bg_px:
        raise ExportError(
            f"cell {cell['cell']}: frame {src.name} background pixels mismatch")
    if bool(frame_rec.get("needs_line_review")) != bool(line_px == 0):
        raise ExportError(
            f"cell {cell['cell']}: frame {src.name} needs_line_review mismatch")

    metrics = v2.brightness_metrics(colour, label)
    if frame_rec.get("brightness") != metrics:
        raise ExportError(
            f"cell {cell['cell']}: frame {src.name} brightness metrics "
            f"contradict recomputation")
    road0_diag = guardrails.diagnose_road0_truncation(colour, label)
    if frame_rec.get("road0_diagnostic") != road0_diag:
        raise ExportError(
            f"cell {cell['cell']}: frame {src.name} road0_diagnostic "
            f"contradicts recomputation")
    quality_mode = str(cell["requested"].get("quality_mode"))
    drive_in_lane = bool(cell["requested"].get("drive_in_lane"))
    route_ok = bool(frame_rec.get("route_road_id_ok"))
    if rid_norm(frame_rec.get("road_id_target")) != cell["road_id"]:
        raise ExportError(
            f"cell {cell['cell']}: frame {src.name} road_id_target mismatch")
    live_rid = rid_norm(frame_rec.get("road_id_live"))
    if live_rid != cell["road_id"]:
        route_ok = False
    recomputed = guardrails.evaluate_frame_guardrails(
        metrics, quality_mode, bool(cell["cell_record"]["headlights_verified"]),
        drive_in_lane=drive_in_lane)
    expected_q = dict(recomputed)
    expected_q["reasons"] = list(recomputed.get("reasons") or [])
    if not route_ok:
        expected_q["ok"] = False
        expected_q["reasons"].append("route_road_id_mismatch")
    if frame_rec.get("truth_quality") != expected_q:
        raise ExportError(
            f"cell {cell['cell']}: frame {src.name} truth_quality "
            f"contradicts recomputation")
    expected_eligible = bool(expected_q["ok"] and route_ok)
    if bool(frame_rec.get("eligible")) != expected_eligible:
        raise ExportError(
            f"cell {cell['cell']}: frame {src.name} eligible flag "
            f"contradicts recomputation")
    if frame_rec.get("road_id_live") and route_ok != (
            live_rid == cell["road_id"]):
        raise ExportError(
            f"cell {cell['cell']}: frame {src.name} route_road_id_ok mismatch")

    classes = ann_meta.get("annotation_classes") or {}
    palette_for_quality = {"version": palette_version,
                           "classes": classes}
    rtq = road_truth_quality(label, annotation,
                             palette=palette_for_quality)
    if not rtq.get("sky_checked"):
        raise ExportError(
            f"cell {cell['cell']}: frame {src.name} road truth quality "
            f"sky check failed: {rtq}")
    rtq_bad = [str(reason) for reason in (rtq.get("bad") or [])]

    behavior = line_annotation_behavior(label, annotation, ann_meta)
    pos = frame_rec.get("pos")
    if not (isinstance(pos, (list, tuple)) and len(pos) >= 2):
        raise ExportError(f"cell {cell['cell']}: frame {src.name} missing pos")
    try:
        px, py = float(pos[0]), float(pos[1])
        heading = float(frame_rec.get("heading"))
    except (TypeError, ValueError) as exc:
        raise ExportError(
            f"cell {cell['cell']}: frame {src.name} invalid pose") from exc
    if not (np.isfinite(px) and np.isfinite(py) and np.isfinite(heading)):
        raise ExportError(f"cell {cell['cell']}: frame {src.name} nonfinite pose")
    road0_suspect = bool(road0_diag["suspect_road0_truncation"])
    drop_reasons = []
    if not expected_eligible:
        drop_reasons = list(expected_q["reasons"])
        if not route_ok and "route_road_id_mismatch" not in drop_reasons:
            drop_reasons.append("route_road_id_mismatch")
    if road0_suspect and "road0_truncation_suspect" not in drop_reasons:
        drop_reasons.append("road0_truncation_suspect")
    for reason in rtq_bad:
        tag = f"road_truth_quality:{reason}"
        if tag not in drop_reasons:
            drop_reasons.append(tag)
    return {
        "cell": cell["cell"],
        "source_frame_index": int(frame_rec["i"]),
        "source_path": _rel(src),
        "source_rel_path": rel_path,
        "source_file_sha256": file_sha,
        "image_sha": image_sha,
        "label_sha": label_sha,
        "pos": [round(px, 3), round(py, 3)],
        "pos_raw": [px, py],
        "heading": round(heading, 6),
        "t_wall": frame_rec.get("t_wall"),
        "brightness": metrics,
        "truth_quality": expected_q,
        "eligible": expected_eligible,
        "road0_diagnostic": road0_diag,
        "road0_suspect": road0_suspect,
        "rtq_bad": rtq_bad,
        "drop_reasons": drop_reasons,
        "line_behavior": behavior,
        "road_truth_quality": rtq,
    }


def inspect_collection(collection_dir: Path, asset: str, registry: dict,
                       registry_sha: str, targets: dict,
                       policy: dict) -> dict:
    collection_dir = Path(collection_dir)
    meta_path = collection_dir / "meta.json"
    if not meta_path.is_file():
        raise ExportError(f"collection meta not found: {meta_path}")
    meta_sha = sha256_file(meta_path)
    meta = _read_json(meta_path)
    if meta.get("schema") != COLLECT_SCHEMA:
        raise ExportError(
            f"{collection_dir}: unexpected collector schema "
            f"{meta.get('schema')!r}")
    meta_guardrails = meta.get("guardrails")
    if not isinstance(meta_guardrails, dict) or \
            meta_guardrails.get("version") != guardrails.SCHEMA:
        raise ExportError(
            f"{collection_dir}: collection guardrails version "
            f"{(meta_guardrails or {}).get('version')!r} != "
            f"{guardrails.SCHEMA!r}")
    reg = meta.get("registry")
    if not isinstance(reg, dict) or \
            str(reg.get("sha256") or "").lower() != registry_sha.lower():
        raise ExportError(
            f"{collection_dir}: collector registry SHA {reg!r} != "
            f"{registry_sha}")
    if reg.get("path"):
        recorded_reg = _resolve_recorded_path(str(reg["path"]))
        if recorded_reg.is_file() and sha256_file(recorded_reg) != registry_sha:
            raise ExportError(
                f"{collection_dir}: recorded registry file hash mismatch")
    plan_ref = meta.get("plan")
    if not isinstance(plan_ref, dict) or not plan_ref.get("path"):
        raise ExportError(f"{collection_dir}: meta missing plan reference")
    plan_path = _resolve_recorded_path(str(plan_ref["path"]))
    if not plan_path.is_file():
        raise ExportError(f"{collection_dir}: plan file not found: {plan_path}")
    plan_sha = sha256_file(plan_path)
    if plan_sha != str(plan_ref.get("sha256") or ""):
        raise ExportError(
            f"{collection_dir}: plan SHA mismatch recorded "
            f"{plan_ref.get('sha256')!r} actual {plan_sha}")
    plan = _read_json(plan_path)
    if plan.get("schema") != PLAN_SCHEMA:
        raise ExportError(
            f"{collection_dir}: unexpected plan schema {plan.get('schema')!r}")
    if str(plan.get("map") or "") != str(meta.get("map") or ""):
        raise ExportError(f"{collection_dir}: plan map != meta map")
    script_ref = meta.get("script")
    if not isinstance(script_ref, dict) or not script_ref.get("sha256"):
        raise ExportError(f"{collection_dir}: meta missing collector script sha")
    script_path = _resolve_recorded_path(str(script_ref.get("path") or ""))
    if not script_path.is_file():
        raise ExportError(
            f"{collection_dir}: collector script not found: {script_path}")
    if sha256_file(script_path) != str(script_ref["sha256"]):
        raise ExportError(
            f"{collection_dir}: collector script SHA mismatch")
    if not meta.get("map_name_source"):
        raise ExportError(f"{collection_dir}: meta missing map_name_source")
    if not isinstance(meta.get("annotation"), dict):
        raise ExportError(f"{collection_dir}: meta missing annotation block")
    cells = meta.get("cells")
    if not isinstance(cells, list) or not cells:
        raise ExportError(f"{collection_dir}: meta has no cells")
    meta_cell_names = [str(c.get("cell")) for c in cells
                       if isinstance(c, dict)]
    plan_cell_names = [str(c.get("cell")) for c in (plan.get("cells") or [])
                       if isinstance(c, dict)]
    if sorted(meta_cell_names) != sorted(plan_cell_names):
        raise ExportError(
            f"{collection_dir}: plan cells {plan_cell_names} != meta cells "
            f"{meta_cell_names}")
    meta_frames = meta.get("frames")
    if not isinstance(meta_frames, list):
        raise ExportError(f"{collection_dir}: meta frames list missing")
    out_cells = []
    for cell_rec in cells:
        if not isinstance(cell_rec, dict):
            raise ExportError(f"{collection_dir}: non-object cell record")
        cell = _validate_collection_cell(
            collection_dir, meta, meta_sha, cell_rec, asset, registry,
            targets, registry_sha, policy)
        frame_recs = _cell_frame_records(cell_rec, meta_frames)
        if len(frame_recs) != int(cell_rec["frames_saved"]):
            raise ExportError(
                f"cell {cell['cell']}: frame list count "
                f"{len(frame_recs)} != frames_saved "
                f"{cell_rec['frames_saved']}")
        inspected = []
        for fr in frame_recs:
            inspected.append(_inspect_frame(
                collection_dir, meta, fr, cell, meta["annotation"]))
        guard_eligible = [f for f in inspected if f["eligible"]]
        if not guard_eligible:
            raise ExportError(
                f"cell {cell['cell']}: zero eligible frames after "
                f"guardrails-v2 recomputation")
        road0_dropped = [f for f in guard_eligible if f["road0_suspect"]]
        road0_drop_frac = (
            len(road0_dropped) / float(len(guard_eligible)))
        if road0_drop_frac > MAX_ELIGIBLE_ROAD0_DROP_FRAC:
            raise ExportError(
                f"cell {cell['cell']}: eligible road0 truncation drop rate "
                f"{len(road0_dropped)}/{len(guard_eligible)} = "
                f"{road0_drop_frac:.4f} exceeds "
                f"{MAX_ELIGIBLE_ROAD0_DROP_FRAC:.2f}")
        eligible_before_rtq = [
            f for f in guard_eligible if not f["road0_suspect"]]
        if not eligible_before_rtq:
            raise ExportError(
                f"cell {cell['cell']}: zero eligible frames after "
                f"road0 truncation filter")
        rtq_dropped = [f for f in eligible_before_rtq if f["rtq_bad"]]
        eligible = [f for f in eligible_before_rtq if not f["rtq_bad"]]
        ineligible = [f for f in inspected if not f["eligible"]]
        dropped = [f for f in inspected
                   if not (f["eligible"] and f["road0_suspect"] is False
                           and not f["rtq_bad"])]
        rtq_drop_frac = len(rtq_dropped) / float(len(eligible_before_rtq))
        if rtq_drop_frac > MAX_ELIGIBLE_RTQ_DROP_FRAC:
            raise ExportError(
                f"cell {cell['cell']}: eligible road_truth_quality drop rate "
                f"{len(rtq_dropped)}/{len(eligible_before_rtq)} = "
                f"{rtq_drop_frac:.4f} exceeds "
                f"{MAX_ELIGIBLE_RTQ_DROP_FRAC:.2f}")
        if not eligible:
            raise ExportError(
                f"cell {cell['cell']}: zero eligible frames after "
                f"road_truth_quality filter")

        def _rtq_detail(fr: dict) -> dict:
            return {
                "source_frame_index": fr["source_frame_index"],
                "source_rel_path": fr["source_rel_path"],
                "source_file_sha256": fr["source_file_sha256"],
                "collector_eligible": bool(fr["eligible"]),
                "road_truth_quality": fr["road_truth_quality"],
                "drop_reasons": list(fr["drop_reasons"]),
            }

        eligible_rtq_details = [_rtq_detail(f) for f in rtq_dropped]
        road0_details = [{
            "source_frame_index": f["source_frame_index"],
            "source_rel_path": f["source_rel_path"],
            "source_file_sha256": f["source_file_sha256"],
            "foreground_center_road_frac":
                f["road0_diagnostic"]["foreground_center_road_frac"],
            "half_split_asymmetry":
                f["road0_diagnostic"]["half_split_asymmetry"],
            "drop_reasons": list(f["drop_reasons"]),
        } for f in road0_dropped]
        ineligible_rtq_bad = [f for f in ineligible if f["rtq_bad"]]
        ineligible_rtq_bad_details = [
            _rtq_detail(f) for f in ineligible_rtq_bad]
        drop_count: dict[str, int] = {}
        for d in dropped:
            for reason in (d["drop_reasons"] or ["unknown"]):
                drop_count[reason] = drop_count.get(reason, 0) + 1
        out_cells.append({
            **cell,
            "collection_dir": collection_dir,
            "collection_meta": meta,
            "collection_meta_sha": meta_sha,
            "plan_path": _rel(plan_path),
            "plan_sha": plan_sha,
            "collector_script": script_ref,
            "source_frames": inspected,
            "guard_eligible_frames": guard_eligible,
            "eligible_before_rtq_frames": eligible_before_rtq,
            "eligible_frames": eligible,
            "road0_dropped_frames": road0_dropped,
            "rtq_dropped_frames": rtq_dropped,
            "dropped_frames": dropped,
            "drop_reason_counts": drop_count,
            "road0_drop_frac": road0_drop_frac,
            "road0_dropped_details": road0_details,
            "rtq_drop_frac": rtq_drop_frac,
            "eligible_rtq_details": eligible_rtq_details,
            "ineligible_rtq_bad_details": ineligible_rtq_bad_details,
        })
    return {
        "collection_dir": collection_dir,
        "meta": meta,
        "meta_sha": meta_sha,
        "plan_path": _rel(plan_path),
        "plan_sha": plan_sha,
        "collector_script": script_ref,
        "cells": out_cells,
    }


def check_leakage(cell_bundle: dict, index: dict, targets: dict,
                  target_id: str) -> dict:
    mp = cell_bundle["map"]
    rid = cell_bundle["road_id"]
    roads = set(index["roads_by_map"].get(mp) or set())
    positions = index["positions_by_map"].get(mp) or []
    has_exclusions = bool(roads or positions)
    road_hit = rid in roads
    target = targets.get(target_id) or {}
    target_match = (str(target.get("map") or "") == mp and
                    rid_norm(target.get("road_id")) == rid)
    rows = []
    worst_dist = None
    any_content = any_file = any_label = any_road = False
    any_dist_fail = False
    for fr in cell_bundle["eligible_frames"]:
        content_hit = fr["image_sha"] in index["content_hashes"]
        file_hit = fr["source_file_sha256"] in index["file_hashes"]
        label_hit = fr["label_sha"] in index["label_hashes"]
        if not has_exclusions:
            dist = None
            no_excl = True
            dist_ok = True
        elif not positions:
            dist = None
            no_excl = False
            dist_ok = False
        else:
            arr = np.asarray(positions, dtype=float)
            d = np.hypot(arr[:, 0] - fr["pos_raw"][0],
                         arr[:, 1] - fr["pos_raw"][1])
            dist = round(float(d.min()), 3)
            no_excl = False
            dist_ok = bool(dist >= MIN_DIST_M)
            worst_dist = dist if worst_dist is None else min(worst_dist, dist)
        if not dist_ok:
            any_dist_fail = True
        any_content |= content_hit
        any_file |= file_hit
        any_label |= label_hit
        any_road |= road_hit
        if content_hit or file_hit or label_hit or road_hit or not dist_ok:
            rows.append({
                "source_frame_index": fr["source_frame_index"],
                "content_hash_collision": bool(content_hit),
                "file_hash_collision": bool(file_hit),
                "label_hash_collision": bool(label_hit),
                "road_id_overlap": bool(road_hit),
                "min_distance_to_exclusions_m": dist,
                "distance_ok": bool(dist_ok),
            })
    result = {
        "cell": cell_bundle["cell"],
        "target_id": target_id,
        "map": mp,
        "road_id": rid,
        "frames_checked": len(cell_bundle["eligible_frames"]),
        "content_hash_collisions": int(any_content),
        "file_hash_collisions": int(any_file),
        "label_hash_collisions": int(any_label),
        "road_id_overlap": bool(road_hit),
        "no_same_map_exclusions": bool(not has_exclusions),
        "min_distance_to_exclusions_m": (
            None if not has_exclusions else worst_dist),
        "min_distance_required_m": MIN_DIST_M,
        "distance_ok": bool(not any_dist_fail),
        "matches_reserved_target": bool(target_match),
        "ok": bool(
            not any_content and not any_file and not any_label and
            not any_road and not any_dist_fail and target_match),
        "violations": rows[:20],
    }
    if not result["ok"]:
        raise ExportError(
            f"leakage/exclusion check failed for cell {cell_bundle['cell']}: "
            f"{json.dumps(result, ensure_ascii=False)[:1200]}")
    return result


def _camera_sha() -> str:
    payload = json.dumps(CAMERA_CONFIG, sort_keys=True, separators=(",", ":"))
    return sha256_bytes(payload.encode("utf-8"))[:16]


def _labels_sha(frame_records: list[dict]) -> str:
    h = hashlib.sha256()
    for rec in frame_records:
        h.update(rec["label_sha"].encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def _source_image_sha(frame_records: list[dict]) -> str:
    h = hashlib.sha256()
    for rec in frame_records:
        h.update(rec["image_sha"].encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def _build_annotation(cell_bundle: dict, route_behavior: dict,
                      asset: str, policy: dict, exported_frames: list[dict],
                      run_name: str) -> dict:
    meta = cell_bundle["collection_meta"]
    gen_sha = sha256_file(Path(__file__).resolve())
    label_sha = _labels_sha(exported_frames)
    validation_payload = {
        "cell": cell_bundle["cell"],
        "target_id": cell_bundle["target_id"],
        "exported_frames": len(exported_frames),
        "source_meta_sha": cell_bundle["collection_meta_sha"],
        "labels_sha": label_sha,
        "behavior": summarize_line_behavior(
            [f["line_behavior"] for f in exported_frames]),
    }
    test_report_sha = sha256_bytes(json.dumps(
        validation_payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"))
    annotation_frames = []
    for out_i, f in enumerate(exported_frames):
        b = f["line_behavior"]
        annotation_frames.append({
            "frame_id": out_i,
            "source_frame_index": f["source_frame_index"],
            "source_path": f["source_path"],
            "source_image_sha": f["image_sha"],
            "label_sha": f["label_sha"],
            "file_sha256": f["source_file_sha256"],
            "pos": f["pos"],
            "heading": f["heading"],
            "t_wall": f["t_wall"],
            "road_frac": f["road_truth_quality"]["road_frac"],
            "line_px": b["line_px_full"],
            "line_px_lower": b["line_px_lower"],
            "line_px_right_lower": b["line_px_right_lower"],
            "line_lower_x_hist10": b["line_lower_x_hist10"],
            "center_straddle_frac": f["brightness"].get(
                "center_straddle_frac"),
            "foreground_center_road_frac":
                f["road0_diagnostic"]["foreground_center_road_frac"],
            "road0_suspect": bool(f["road0_suspect"]),
            "truth_quality": f["truth_quality"],
            "road_truth_quality": f["road_truth_quality"],
            "class": str(cell_bundle["requested"].get("weather_preset") or ""),
        })
    channels = {
        "ROAD": {
            "status": "measured",
            "why": (
                "every exported frame: LIVE palette-resolved annotation equals "
                "label; road_truth_quality bad=[] with sky_checked=true on the "
                "aligned annotation; frozen quality recomputed"),
        },
        "LINE": {
            "status": "measured",
            "why": (
                "every exported frame: label=2 equals palette-resolved line "
                "classes on the aligned engine annotation; per-route LINE "
                "behaviour recorded (visual edge-line sign-off still pending, "
                "human_line_signoff=false)"),
        },
        "SHOULDER": {"status": "unknown"},
        "ROLE": {"status": "unknown"},
    }
    annotation = {
        "label_source": "engine_verified",
        "label_usage": policy["label_usage"],
        "truth_contract": "v1",
        "asset_role": policy["asset_role"],
        "allowed_use": policy["allowed_use"],
        "forbidden_uses": list(policy["forbidden_uses"]),
        "human_line_signoff": False,
        "visual_review_required": True,
        "truth_provenance": {
            "generator": {
                "name": Path(__file__).name,
                "version": EXPORT_VERSION,
                "sha": gen_sha,
            },
            "asset": {
                "map": cell_bundle["map"],
                "segment": cell_bundle["target_id"],
                "cell": cell_bundle["cell"],
                "sha": cell_bundle["collection_meta_sha"],
            },
            "run": {
                "id": run_name,
                "scene_seed": None,
                "game_version": GAME_VERSION,
                "renderer": RENDERER_VERSION,
                "collection_meta": _rel(
                    cell_bundle["collection_dir"] / "meta.json"),
                "collection_meta_sha256": cell_bundle["collection_meta_sha"],
                "plan": cell_bundle["plan_path"],
                "plan_sha256": cell_bundle["plan_sha"],
                "collector_script": cell_bundle["collector_script"],
                "collection_args": meta.get("collection_args"),
                "pose_dedup": meta.get("pose_dedup"),
            },
            "camera": {
                "name": CAMERA_NAME,
                "calibration_sha": _camera_sha(),
                "config": CAMERA_CONFIG,
                "frame_ids": [i for i in range(len(exported_frames))],
            },
            "labels": {
                "source_image_sha": _source_image_sha(exported_frames),
                "label_sha": label_sha,
                "channel_valid_area": {
                    "ROAD": "measured",
                    "LINE": "measured",
                    "SHOULDER": "unknown",
                    "ROLE": "unknown",
                },
                "unknown_reason": "SHOULDER/ROLE not claimed",
                "truth_kind": "engine_annotation",
                "line_free_evidence": {
                    "frames_without_line": sum(
                        1 for f in exported_frames
                        if not f["line_behavior"]["has_any_line"]),
                    "frames_total": len(exported_frames),
                    "note": (
                        "zero LINE=2 pixels is a valid no-line negative where "
                        "the route contract is drive_in_lane=false"),
                },
            },
            "report": {
                "test_report_sha": test_report_sha,
                "verifier_version": EXPORT_VERSION,
                "verified": True,
            },
        },
        "channels": channels,
        "unknown_reason": "SHOULDER/ROLE not claimed",
        "line_annotation_behavior": summarize_line_behavior(
            [f["line_behavior"] for f in exported_frames]),
        "route_line_annotation_behavior": route_behavior,
        "frames": annotation_frames,
    }
    if not truth_verified(annotation):
        raise ExportError(
            f"cell {cell_bundle['cell']}: generated annotation does not "
            f"satisfy truth_verified(v1)")
    return annotation


def _build_meta(cell_bundle: dict, asset: str, policy: dict,
                exported_frames: list[dict], run_name: str) -> dict:
    meta_in = cell_bundle["collection_meta"]
    source_id = f"p1_scaleup_20261216_{cell_bundle['target_id']}"
    frames = []
    for out_i, f in enumerate(exported_frames):
        frames.append({
            "frame_id": out_i,
            "source_frame_index": f["source_frame_index"],
            "path": f"{run_name}/frame_{out_i:05d}.npz",
            "pos": f["pos"],
            "heading": f["heading"],
            "t_wall": f["t_wall"],
            "exposure": None,
            "source_path": f["source_path"],
            "source_file_sha256": f["source_file_sha256"],
            "source_image_sha": f["image_sha"],
            "label_sha": f["label_sha"],
        })
    cell_rec = cell_bundle["cell_record"]
    return {
        "schema": META_SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "asset": asset,
        "asset_role": policy["asset_role"],
        "usage_policy": {
            "label_usage": policy["label_usage"],
            "allowed_use": policy["allowed_use"],
            "forbidden_uses": list(policy["forbidden_uses"]),
        },
        "target_id": cell_bundle["target_id"],
        "cell": cell_bundle["cell"],
        "stratum": cell_bundle["stratum"],
        "map_name": cell_bundle["map"],
        "map_name_source": meta_in.get("map_name_source"),
        "requested_map": cell_bundle["map"],
        "source_id": source_id,
        "road_id": cell_bundle["road_id"],
        "label_source": "engine_verified",
        "label_usage": policy["label_usage"],
        "truth_contract": "v1",
        "w": W,
        "h": H,
        "width": W,
        "height": H,
        "classes": ["background", "asphalt", "line"],
        "annotation": meta_in.get("annotation"),
        "palette_version": meta_in.get("palette_version"),
        "frames": frames,
        "source_collection": {
            "collection_dir": _rel(cell_bundle["collection_dir"]),
            "meta_sha256": cell_bundle["collection_meta_sha"],
            "collector_script": cell_bundle["collector_script"],
            "plan": cell_bundle["plan_path"],
            "plan_sha256": cell_bundle["plan_sha"],
            "registry": meta_in.get("registry"),
            "guardrails": meta_in.get("guardrails"),
            "collection_args": meta_in.get("collection_args"),
            "pose_dedup": meta_in.get("pose_dedup"),
            "start": {
                "node_index": cell_rec.get("start_node_index"),
                "direction": cell_rec.get("start_direction"),
                "heading": cell_rec.get("start_heading"),
                "source": cell_rec.get("start_source"),
            },
            "environment": cell_rec.get("environment"),
            "warmup_moved_m": cell_rec.get("warmup_moved_m"),
            "headlights_verified": cell_rec.get("headlights_verified"),
            "headlight_effect": cell_rec.get("headlight_effect"),
            "pose_probe": cell_rec.get("pose_probe"),
        },
    }


def _range_check(name: str, actual: int, low: int,
                 high: int | None = None) -> dict:
    if high is None:
        ok = int(actual) >= int(low)
        expected = f">={int(low)}"
        bounds = {"min": int(low)}
    else:
        ok = int(low) <= int(actual) <= int(high)
        expected = f"{int(low)}..{int(high)}"
        bounds = {"min": int(low), "max": int(high)}
    return {"name": name, "actual": int(actual), "expected": expected,
            "bounds": bounds, "ok": bool(ok)}


def _int_bound(value, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ExportError(f"quota spec {name} must be an integer")
    if value < minimum:
        raise ExportError(f"quota spec {name} must be >= {minimum}")
    return value


def check_prereg_quotas(asset: str, cells: list[dict],
                        quota_spec: dict | None = None) -> dict:
    """Enforce an explicit, frozen caller-supplied quota spec.

    No quota numbers are embedded here: the next preregistration is not yet
    frozen, so enforcement without a valid spec is a fail-closed error.
    """
    if asset not in ASSET_POLICY:
        raise ExportError(f"unknown asset {asset!r} for quota check")
    if not isinstance(quota_spec, dict):
        raise ExportError(
            "enforce_prereg_quotas requires an explicit quota_spec; "
            "new prereg quotas are not frozen in this script")
    if quota_spec.get("schema") != QUOTA_SPEC_SCHEMA:
        raise ExportError(
            f"unexpected quota spec schema {quota_spec.get('schema')!r}")
    if str(quota_spec.get("asset") or "") != asset:
        raise ExportError(
            f"quota spec asset {quota_spec.get('asset')!r} != {asset!r}")
    allowed = {
        "schema", "asset", "strata", "total", "routes_min", "maps_min",
        "required_maps_in_stratum", "note",
    }
    unknown = sorted(set(quota_spec) - allowed)
    if unknown:
        raise ExportError(f"quota spec has unknown keys {unknown}")
    rows = [{
        "cell": cell["cell"],
        "stratum": str(cell["stratum"]),
        "map": str(cell["map"]),
        "target_id": str(cell["target_id"]),
        "non_blocking": bool(cell["requested"].get("non_blocking")),
        "exported": len(cell["eligible_frames"]),
    } for cell in cells]
    total = sum(r["exported"] for r in rows)
    checks = []

    def _bounds(name: str, actual: int, bounds: dict) -> None:
        if not isinstance(bounds, dict) or "min" not in bounds:
            raise ExportError(f"quota spec {name} bounds require min")
        unknown_b = sorted(set(bounds) - {"min", "max"})
        if unknown_b:
            raise ExportError(
                f"quota spec {name} bounds unknown keys {unknown_b}")
        low = _int_bound(bounds["min"], f"{name}.min")
        high = (None if bounds.get("max") is None
                else _int_bound(bounds["max"], f"{name}.max"))
        if high is not None and high < low:
            raise ExportError(f"quota spec {name} max < min")
        checks.append(_range_check(name, actual, low, high))

    strata_spec = quota_spec.get("strata") or {}
    if not isinstance(strata_spec, dict):
        raise ExportError("quota spec strata must be an object")
    strata_frames: dict[str, int] = {}
    for stratum, bounds in strata_spec.items():
        actual = sum(r["exported"] for r in rows
                     if r["stratum"] == str(stratum))
        strata_frames[str(stratum)] = actual
        _bounds(f"stratum:{stratum}", actual, bounds)
    if "total" not in quota_spec:
        raise ExportError("quota spec missing total bounds")
    _bounds("total", total, quota_spec["total"])
    routes = sorted({r["target_id"] for r in rows if r["exported"] > 0})
    maps = sorted({r["map"] for r in rows if r["exported"] > 0})
    if "routes_min" in quota_spec:
        checks.append(_range_check(
            "routes", len(routes),
            _int_bound(quota_spec["routes_min"], "routes_min", 1)))
    if "maps_min" in quota_spec:
        checks.append(_range_check(
            "maps", len(maps),
            _int_bound(quota_spec["maps_min"], "maps_min", 1)))
    req_maps = quota_spec.get("required_maps_in_stratum") or {}
    if not isinstance(req_maps, dict):
        raise ExportError("quota spec required_maps_in_stratum must be object")
    required_maps_detail = {}
    for stratum, wanted in req_maps.items():
        if not isinstance(wanted, list) or not wanted:
            raise ExportError(
                f"quota spec required_maps_in_stratum[{stratum!r}] "
                "must be a non-empty list")
        present = sorted({r["map"] for r in rows
                          if r["stratum"] == str(stratum)
                          and r["exported"] > 0})
        required_maps_detail[str(stratum)] = present
        for mp in wanted:
            mp_s = str(mp)
            checks.append({
                "name": f"stratum_map:{stratum}:{mp_s}",
                "actual": present,
                "expected": f"contains {mp_s}",
                "bounds": {"contains": mp_s},
                "ok": bool(mp_s in present),
            })
    failed = [c for c in checks if not c["ok"]]
    if failed:
        msg = "; ".join(
            f"{c['name']} actual={c['actual']} expected={c['expected']}"
            for c in failed)
        raise ExportError(f"Asset {asset} prereg quota check failed: {msg}")
    return {
        "enforced": True,
        "asset": asset,
        "ok": True,
        "total_exported_frames": total,
        "checks": checks,
        "strata_frames": strata_frames,
        "routes": routes,
        "maps": maps,
        "required_maps_in_stratum_present": required_maps_detail,
        "quota_spec_note": quota_spec.get("note"),
    }


def export_asset(asset: str, collection_dirs: list[Path], out_dir: Path,
                 registry_path: Path, expected_registry_sha: str, *,
                 report_out: Path | None = None,
                 mark_read_only: bool = False,
                 require_extra: dict | None = None,
                 enforce_prereg_quotas: bool = False,
                 quota_spec: dict | None = None,
                 min_cell_export_frames: dict[str, int] | None = None) -> dict:
    if asset not in ASSET_POLICY:
        raise ExportError(f"unknown asset {asset!r}")
    policy = ASSET_POLICY[asset]
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise ExportError(f"refusing to overwrite out dir: {out_dir}")
    if not collection_dirs:
        raise ExportError("at least one collection dir is required")
    registry, registry_sha = load_registry(
        Path(registry_path), expected_registry_sha)
    index = registry_index(registry)
    targets = _target_map(registry)

    collections = []
    seen_cells = set()
    seen_runs = set()
    for cd in collection_dirs:
        bundle = inspect_collection(
            Path(cd), asset, registry, registry_sha, targets, policy)
        for cell in bundle["cells"]:
            key = (cell["map"], cell["cell"])
            if key in seen_cells:
                raise ExportError(f"duplicate cell {key} across collections")
            seen_cells.add(key)
            rn = run_dir_name(cell["cell"])
            if rn in seen_runs:
                raise ExportError(f"duplicate curated run dir name {rn}")
            seen_runs.add(rn)
            cell["run_name"] = rn
        collections.append(bundle)

    cells = [c for b in collections for c in b["cells"]]
    if require_extra:
        # Optional caller-supplied review metadata is not used to alter checks.
        _ = require_extra
    by_target: dict[str, list[dict]] = {}
    for cell in cells:
        by_target.setdefault(cell["target_id"], []).append(cell)
    route_behaviors = {}
    route_stats = {}
    for target_id, group in by_target.items():
        all_behaviors = []
        all_frames = []
        for cell in group:
            all_behaviors.extend(
                f["line_behavior"] for f in cell["eligible_frames"])
            all_frames.extend(cell["eligible_frames"])
        behavior = summarize_line_behavior(all_behaviors)
        route_behaviors[target_id] = behavior
        route_stats[target_id] = {
            "asset": asset,
            "target_id": target_id,
            "map": group[0]["map"],
            "road_id": group[0]["road_id"],
            "stratum": group[0]["stratum"],
            "cells": [c["cell"] for c in group],
            "frames_exported": len(all_frames),
            "line_annotation_behavior": behavior,
        }

    if min_cell_export_frames:
        known_cells = {cell["cell"] for cell in cells}
        unknown = sorted(set(min_cell_export_frames) - known_cells)
        if unknown:
            raise ExportError(
                f"min_cell_export_frames references unknown cells {unknown}")
        for cell in cells:
            if cell["cell"] not in min_cell_export_frames:
                continue
            try:
                need = int(min_cell_export_frames[cell["cell"]])
            except (TypeError, ValueError) as exc:
                raise ExportError(
                    f"cell {cell['cell']}: invalid min export frames value"
                ) from exc
            if need < 1:
                raise ExportError(
                    f"cell {cell['cell']}: min export frames must be >=1")
            got = len(cell["eligible_frames"])
            if got < need:
                raise ExportError(
                    f"cell {cell['cell']}: {got} exported frames < required "
                    f"cell minimum {need}")

    leakage_rows = []
    for cell in cells:
        cell["leakage"] = check_leakage(
            cell, index, targets, cell["target_id"])
        leakage_rows.append(cell["leakage"])

    prereg_quota_report = None
    if enforce_prereg_quotas:
        prereg_quota_report = check_prereg_quotas(asset, cells, quota_spec)

    # All validation and leakage checks passed; now write the new directory.
    out_dir.mkdir(parents=True, exist_ok=False)
    run_rows = []
    totals_source = totals_exported = totals_dropped = 0
    totals_guard_eligible = totals_road0_dropped = 0
    totals_eligible_before_rtq = totals_eligible_rtq_dropped = 0
    totals_ineligible_rtq_bad = 0
    dropped_by_reason: dict[str, int] = {}
    for cell in cells:
        rn = cell["run_name"]
        run_path = out_dir / rn
        run_path.mkdir(parents=False, exist_ok=False)
        exported_services = []
        for out_i, f in enumerate(cell["eligible_frames"]):
            src = _resolve_recorded_path(f["source_path"])
            if not src.is_file():
                src = cell["collection_dir"] / f["source_rel_path"]
            dst = run_path / f"frame_{out_i:05d}.npz"
            shutil.copyfile(src, dst)
            if sha256_file(dst) != f["source_file_sha256"]:
                raise ExportError(
                    f"copied frame hash mismatch: {dst}")
            exported_services.append(f)
        route_behavior = route_behaviors[cell["target_id"]]
        annotation = _build_annotation(
            cell, route_behavior, asset, policy, exported_services, rn)
        meta = _build_meta(cell, asset, policy, exported_services, rn)
        annotation_path = run_path / "annotation.json"
        meta_path = run_path / "meta.json"
        annotation_path.write_text(
            json.dumps(annotation, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8")
        meta_path.write_text(
            json.dumps(meta, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8")
        if not truth_verified(_read_json(annotation_path)):
            raise ExportError(
                f"{annotation_path}: written credential fails truth_verified")
        cred = folder_road_credential(run_path)
        if not cred.get("has_credential") or cred.get("status") != "measured":
            raise ExportError(
                f"{run_path}: folder_road_credential is {cred!r}")
        totals_source += len(cell["source_frames"])
        totals_exported += len(exported_services)
        totals_dropped += len(cell["dropped_frames"])
        totals_guard_eligible += len(cell["guard_eligible_frames"])
        totals_road0_dropped += len(cell["road0_dropped_frames"])
        totals_eligible_before_rtq += len(
            cell["eligible_before_rtq_frames"])
        totals_eligible_rtq_dropped += len(cell["rtq_dropped_frames"])
        totals_ineligible_rtq_bad += len(
            cell["ineligible_rtq_bad_details"])
        for reason, count in (cell["drop_reason_counts"] or {}).items():
            dropped_by_reason[reason] = (
                dropped_by_reason.get(reason, 0) + int(count))
        frame_behaviors = [f["line_behavior"] for f in exported_services]
        cell_behavior = summarize_line_behavior(frame_behaviors)
        straddles = [float(f["brightness"].get("center_straddle_frac") or 0.0)
                     for f in exported_services]
        line_lower_frames = [
            f for f in exported_services
            if int(f["brightness"].get("line_px_lower") or 0) > 0]
        wrong_way_flagged = [
            f for f in exported_services
            if f["truth_quality"]["wrong_way_gate"]["flagged"]]
        left_zero_medians = [
            float(f["truth_quality"]["wrong_way_gate"]["line_lower_x_median"])
            for f in exported_services
            if int(f["truth_quality"]["wrong_way_gate"]["line_px_left"]) == 0
            and f["truth_quality"]["wrong_way_gate"]["line_lower_x_median"]
            is not None]
        road0_fg = [
            float(f["road0_diagnostic"]["foreground_center_road_frac"])
            for f in exported_services]
        drive_in_lane = bool(cell["requested"].get("drive_in_lane"))
        run_rows.append({
            "cell": cell["cell"],
            "curated_run": rn,
            "curated_dir": _rel(run_path),
            "target_id": cell["target_id"],
            "asset": asset,
            "asset_role": policy["asset_role"],
            "stratum": cell["stratum"],
            "map": cell["map"],
            "road_id": cell["road_id"],
            "requested_frames": int(cell["requested"]["frames"]),
            "source_frames_saved": len(cell["source_frames"]),
            "guard_eligible_frames": len(cell["guard_eligible_frames"]),
            "road0_dropped": len(cell["road0_dropped_frames"]),
            "road0_drop_frac": round(
                float(cell["road0_drop_frac"]), 6),
            "eligible_frames_before_rtq_filter": len(
                cell["eligible_before_rtq_frames"]),
            "eligible_rtq_dropped": len(cell["rtq_dropped_frames"]),
            "eligible_rtq_drop_frac": round(
                float(cell["rtq_drop_frac"]), 6),
            "eligible_frames_exported": len(exported_services),
            "dropped_frames": len(cell["dropped_frames"]),
            "dropped_by_reason": cell["drop_reason_counts"],
            "guardrails": {
                "version": guardrails.SCHEMA,
                "drive_in_lane": drive_in_lane,
                "line_center_max_frac": guardrails.LINE_CENTER_MAX_FRAC,
                "wrong_way_lower_x_median_gt":
                    guardrails.WRONG_WAY_LOWER_X_MEDIAN_GT,
                "road0_min_foreground_center_road_frac":
                    guardrails.ROAD0_MIN_FOREGROUND_CENTER_ROAD_FRAC,
                "recomputed_eligibility_matches_collector": True,
            },
            "road0_filter": {
                "rule": (
                    "guardrails_v2 foreground-center ROAD coverage "
                    "diagnostic: suspect frames dropped with "
                    "road0_truncation_suspect; eligible drop rate must be "
                    "<= max_allowed_eligible_drop_frac"),
                "max_allowed_eligible_drop_frac": (
                    MAX_ELIGIBLE_ROAD0_DROP_FRAC),
                "guard_ok": True,
                "guard_eligible_frames": len(cell["guard_eligible_frames"]),
                "road0_dropped": len(cell["road0_dropped_frames"]),
                "road0_drop_frac": round(
                    float(cell["road0_drop_frac"]), 6),
                "road0_dropped_details": cell["road0_dropped_details"],
            },
            "rtq_filter": {
                "rule": (
                    "aligned road_truth_quality: sky_checked must be true "
                    "else ExportError; rtq.bad is a per-frame drop with "
                    "drop_reasons road_truth_quality:<bad>; eligible drop "
                    "rate must be <= max_allowed_eligible_drop_frac"),
                "max_allowed_eligible_drop_frac": (
                    MAX_ELIGIBLE_RTQ_DROP_FRAC),
                "guard_ok": True,
                "eligible_frames_before_rtq": len(
                    cell["eligible_before_rtq_frames"]),
                "eligible_rtq_dropped": len(cell["rtq_dropped_frames"]),
                "eligible_rtq_drop_frac": round(
                    float(cell["rtq_drop_frac"]), 6),
                "ineligible_frames_with_rtq_bad": len(
                    cell["ineligible_rtq_bad_details"]),
                "eligible_rtq_dropped_details": (
                    cell["eligible_rtq_details"]),
                "ineligible_rtq_bad_details": (
                    cell["ineligible_rtq_bad_details"]),
            },
            "source_frame_indices_exported": [
                f["source_frame_index"] for f in exported_services],
            "source_frame_indices_dropped": [
                f["source_frame_index"] for f in cell["dropped_frames"]],
            "line_annotation_behavior": cell_behavior,
            "route_line_annotation_behavior": route_behavior,
            "straddle_evidence": {
                "max_center_straddle_frac": round(max(straddles), 6),
                "frames_above_0_25": int(sum(1 for v in straddles
                                             if v > 0.25)),
                "frames_with_line_px_lower_gt_0": len(line_lower_frames),
                "straddle_gate_applied_frames": int(sum(
                    1 for f in exported_services
                    if f["truth_quality"]["straddle_gate"]["applied"])),
                "gate": "guardrails_v2 center_straddle_frac <= 0.25 for "
                        "every frame with line_px_lower > 0 regardless of "
                        "total line_px; all exported frames passed",
            },
            "wrong_way_evidence": {
                "rule": "line_px_left == 0 and line_lower_x_median > 0.58",
                "frames_flagged_exported": len(wrong_way_flagged),
                "frames_line_px_left_zero":
                    sum(1 for f in exported_services
                        if int(f["truth_quality"]["wrong_way_gate"][
                            "line_px_left"]) == 0),
                "max_line_lower_x_median_when_line_px_left_zero": (
                    round(max(left_zero_medians), 6)
                    if left_zero_medians else None),
                "gate": "guardrails_v2 hard gate; all exported frames passed",
            },
            "lane_line_evidence": {
                "drive_in_lane": drive_in_lane,
                "rule": "line_px_lower == 0 required per frame when "
                        "drive_in_lane=false",
                "frames_line_px_lower_gt_0_exported": len(line_lower_frames),
                "all_exported_passed": True,
            },
            "road0_evidence": {
                "min_foreground_center_road_frac": round(min(road0_fg), 6),
                "max_foreground_center_road_frac": round(max(road0_fg), 6),
                "frames_suspect_exported": 0,
                "gate": "guardrails_v2 foreground-center ROAD coverage "
                        ">= 0.60 required; suspect frames dropped",
            },
            "leakage": cell["leakage"],
            "meta_sha256": sha256_file(meta_path),
            "annotation_sha256": sha256_file(annotation_path),
            "truth_verified": True,
            "folder_road_credential": cred,
            "collection_dir": _rel(cell["collection_dir"]),
            "collection_meta_sha256": cell["collection_meta_sha"],
            "plan": cell["plan_path"],
            "plan_sha256": cell["plan_sha"],
            "collector_script": cell["collector_script"],
        })

    report = {
        "schema": REPORT_SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "exporter": {
            "path": _rel(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
            "verifier_version": EXPORT_VERSION,
        },
        "asset": asset,
        "guardrails": {
            "version": guardrails.SCHEMA,
            "line_center_max_frac": guardrails.LINE_CENTER_MAX_FRAC,
            "wrong_way_rule": "line_px_left == 0 and "
                              "line_lower_x_median > 0.58",
            "lane_off_rule": "line_px_lower == 0 per frame when "
                             "drive_in_lane=false",
            "road0_rule": "foreground_center_road_frac >= 0.60",
        },
        "policy": {
            "asset_role": policy["asset_role"],
            "label_usage": policy["label_usage"],
            "allowed_use": policy["allowed_use"],
            "forbidden_uses": list(policy["forbidden_uses"]),
        },
        "registry": {
            "path": _rel(Path(registry_path)),
            "sha256": registry_sha,
            "reserved_targets_status": "locked",
            "reserved_targets_validation_passed": True,
            "set_records_indexed": index["record_count"],
        },
        "inputs": [{
            "collection_dir": _rel(b["collection_dir"]),
            "meta_sha256": b["meta_sha"],
            "plan": b["plan_path"],
            "plan_sha256": b["plan_sha"],
            "collector_script": b["collector_script"],
            "map": b["meta"].get("map"),
            "cells": [c["cell"] for c in b["cells"]],
        } for b in collections],
        "cells": run_rows,
        "routes": route_stats,
        "leakage": {
            "policy": {
                "min_distance_m": MIN_DIST_M,
                "same_map_exclusions_vacuous_when_absent": True,
                "checks": [
                    "content image_sha vs exclusion union",
                    "file sha256 vs exclusion union",
                    "label sha vs exclusion union",
                    "road_id overlap on same map",
                    "per-frame min distance >= 500 m on maps with "
                    "exclusion positions",
                    "matches locked reserved target",
                ],
            },
            "cells": leakage_rows,
            "all_ok": all(r.get("ok") for r in leakage_rows),
        },
        "totals": {
            "cells": len(run_rows),
            "routes": len(route_stats),
            "source_frames_saved": totals_source,
            "guard_eligible_frames": totals_guard_eligible,
            "road0_dropped_frames": totals_road0_dropped,
            "eligible_frames_before_rtq_filter": totals_eligible_before_rtq,
            "eligible_rtq_dropped_frames": totals_eligible_rtq_dropped,
            "ineligible_frames_with_rtq_bad": totals_ineligible_rtq_bad,
            "eligible_frames_exported": totals_exported,
            "dropped_frames": totals_dropped,
            "dropped_by_reason": dropped_by_reason,
        },
        "prereg_quotas": prereg_quota_report,
        "all_checks_passed": True,
        "human_line_signoff": False,
        "notes": [
            "Exported frames passed guardrails-v2 recomputation (per-frame "
            "no-line gate when drive_in_lane=false, center_straddle_frac "
            "<= 0.25 for any line_px_lower > 0, single-centerline wrong-way "
            "gate, and road0 truncation diagnostic) and road_truth_quality "
            "(sky_checked=true, bad=[]); all dropped frames and reasons are "
            "recorded per cell.",
            "Line behaviour is computed from the aligned engine label and "
            "palette classes; visible right white edge LINE=2 confirmation "
            "is a separate agent visual review with human_line_signoff=false.",
            "Asset A is eval-only and must not be used for training, "
            "validation, model selection, or exploratory evaluation before "
            "Round-4 final confirmation.",
        ],
    }
    if report_out is None:
        report_path = out_dir / "export_report.json"
    else:
        report_path = Path(report_out)
        report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")
    if mark_read_only:
        for path in sorted(out_dir.rglob("*")):
            if path.is_file():
                os.chmod(path, stat.S_IREAD)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--asset", choices=("A", "B"), required=True)
    ap.add_argument("--collection", action="append", required=True,
                    help="collection run dir containing meta.json (repeatable)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--registry", type=Path,
                    default=ROOT / "logs/experiments/native536_p1/"
                                "exclusion_registry_v6.json")
    ap.add_argument("--registry-sha256", required=True)
    ap.add_argument("--report-out", type=Path, default=None)
    ap.add_argument("--mark-read-only", action="store_true")
    ap.add_argument("--enforce-prereg-quotas", action="store_true",
                    help="enforce quotas from an explicit --quota-spec")
    ap.add_argument("--quota-spec", type=Path, default=None,
                    help="explicit frozen quota spec JSON "
                         f"({QUOTA_SPEC_SCHEMA})")
    ap.add_argument("--min-cell-frames", action="append", default=[],
                    metavar="CELL=MIN",
                    help="optional explicit per-cell minimum exported frames")
    args = ap.parse_args(argv)
    min_cell_frames: dict[str, int] = {}
    for item in args.min_cell_frames:
        if "=" not in item:
            ap.error(f"--min-cell-frames expects CELL=MIN, got {item!r}")
        cell_name, raw_min = item.rsplit("=", 1)
        try:
            min_cell_frames[cell_name] = int(raw_min)
        except ValueError:
            ap.error(f"--min-cell-frames invalid integer in {item!r}")
    quota_spec = None
    if args.quota_spec is not None:
        try:
            quota_spec = json.loads(
                args.quota_spec.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"[scaleup-export] REFUSED: cannot read quota spec: {exc}",
                  file=sys.stderr)
            return 2
    try:
        report = export_asset(
            args.asset,
            [Path(p) for p in args.collection],
            args.out_dir,
            args.registry,
            args.registry_sha256,
            report_out=args.report_out,
            mark_read_only=args.mark_read_only,
            enforce_prereg_quotas=args.enforce_prereg_quotas,
            quota_spec=quota_spec,
            min_cell_export_frames=min_cell_frames or None,
        )
    except ExportError as exc:
        print(f"[scaleup-export] REFUSED: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:                      # noqa: BLE001
        print(f"[scaleup-export] ERROR: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 2
    t = report["totals"]
    print(f"[scaleup-export] asset={args.asset} cells={t['cells']} "
          f"routes={t['routes']} exported={t['eligible_frames_exported']} "
          f"dropped={t['dropped_frames']} "
          f"road0_dropped={t['road0_dropped_frames']} "
          f"eligible_rtq_dropped={t['eligible_rtq_dropped_frames']} "
          f"prereg_quotas="
          f"{'ok' if (report.get('prereg_quotas') or {}).get('ok') else 'not_enforced'}")
    for row in report["cells"]:
        beh = row["line_annotation_behavior"]
        print(f"[scaleup-export] {row['curated_run']}: "
              f"exported={row['eligible_frames_exported']}/"
              f"{row['requested_frames']} "
              f"lines_frames={beh['frames_with_any_line']} "
              f"right_lower_line_frames="
              f"{beh['frames_with_right_lower_line']} "
              f"leak_ok={row['leakage']['ok']} truth_verified=True")
    for tid, st in report["routes"].items():
        beh = st["line_annotation_behavior"]
        print(f"[scaleup-export] route {tid}: frames={st['frames_exported']} "
              f"any_line={beh['frames_with_any_line']} "
              f"right_lower_line={beh['frames_with_right_lower_line']} "
              f"right_lower_line2_detected="
              f"{beh['right_lower_line2_detected']}")
    print(f"[scaleup-export] wrote {args.out_dir} report="
          f"{args.report_out or (args.out_dir / 'export_report.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
