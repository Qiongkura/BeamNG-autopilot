"""Read-only multi-map route prescreen for P1 Pilot-2.

This tool never writes dataset frames.  It scans installed official maps,
saves road-network snapshots and one preview PNG per candidate/probe, and
records geometry/exclusion/annotation/drivability/drive/headlight evidence.
It is split into:

* discovery mode: find candidate roads on one or more maps and preview them;
* probe-spec mode: re-probe an explicit shortlist (including lowlight
  headlight off/on effects and sustained drive checks);
* finalize mode: combine the probe report with a visual-review JSON, enforce
  all five hard gates, and emit the frozen ``exclusion_registry_v2`` target
  spec.  Visual review is recorded separately by the reviewing agent; it is
  never a human LINE sign-off.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import m5_native536_p1_pilot_collect as v1
import m5_native536_p1_pilot_collect_v2 as v2
from m5_native536_p1_exclusion_registry import map_key, rid_norm

W, H = v1.W, v1.H
SCHEMA = "native536-p1-prescreen-v1"
PROBE_SPEC_SCHEMA = "native536-p1-prescreen-probes-v1"
VISUAL_REVIEW_SCHEMA = "native536-p1-prescreen-visual-review-v1"
FINAL_SCHEMA = "native536-p1-prescreen-report-v1"
DEFAULT_MAPS = (
    "west_coast_usa", "east_coast_usa", "utah", "italy",
    "hirochi_raceway", "johnson_valley", "jungle_rock_island",
    "small_island", "industrial", "glow_city",
)
MIN_ROAD_LENGTH_M = 500.0
MIN_EXCLUSION_DIST_M = 500.0
MIN_ROAD_FRAC = 0.15
MIN_DRIVABILITY = 0.5
MIN_WARMUP_MOVED_M = 10.0
MIN_STEP_DISP_M = 8.0
# Cover the full Pilot route after warmup: at least 8 consecutive steps of
# >=8 m each (>=64 m), checking every step against the lane-pose contract.
MIN_STEP_COUNT = 8
MIN_TOTAL_STEP_DIST_M = MIN_STEP_COUNT * MIN_STEP_DISP_M
ROAD_OVERLAP_DIST_M = 5.0
ROAD_OVERLAP_FRACTION = 0.10
GLARE_BG_P90_ADVISORY = 200.0
NON_PAVED_MATERIAL_TOKENS = (
    "invisible", "dirt", "gravel", "sand", "grass", "rock", "mud",
    "snow", "water", "offroad", "forest",
)
HEADLIGHTS = (0, 1, 2)
QUALITY_MODES = ("day", "lowlight", "diagnostic")


class PrescreenError(RuntimeError):
    """Prescreen input/session failure; nothing is written silently."""


def _finite_pair(value):
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) >= 2:
        try:
            x, y = float(value[0]), float(value[1])
        except (TypeError, ValueError):
            return None
        if math.isfinite(x) and math.isfinite(y):
            return [round(x, 3), round(y, 3)]
    return None


def rel_posix(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def write_json(path: Path, blob: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(blob, ensure_ascii=False, indent=1,
                              allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def exclusion_index(registry: dict) -> tuple[dict[str, set[str]],
                                              dict[str, list[list[float]]]]:
    roads: dict[str, set[str]] = {}
    positions: dict[str, list[list[float]]] = {}
    for payload in (registry.get("sets") or {}).values():
        for map_name, ids in (payload.get("road_ids_by_map") or {}).items():
            key = map_key(map_name)
            roads.setdefault(key, set()).update(
                rid_norm(i) for i in ids if rid_norm(i))
        for map_name, pts in (payload.get("positions_by_map") or {}).items():
            key = map_key(map_name)
            bucket = positions.setdefault(key, [])
            for pos in pts or []:
                pair = _finite_pair(pos)
                if pair:
                    bucket.append(pair)
    return roads, positions


def road_groups_from_node_roads(node_roads) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for idx, raw in enumerate(node_roads or []):
        rid = rid_norm(raw)
        if rid:
            groups.setdefault(rid, []).append(int(idx))
    return groups


def build_overlap_trees(groups: dict[str, list[int]],
                        nodes) -> dict[str, cKDTree]:
    arr = np.asarray(nodes, dtype=float)
    out = {}
    for rid, indices in groups.items():
        if len(indices) >= 1:
            out[rid] = cKDTree(arr[indices])
    return out


def overlap_hits(points, trees: dict[str, cKDTree], *,
                 exclude_rid: str,
                 dist_m: float = ROAD_OVERLAP_DIST_M,
                 min_fraction: float = ROAD_OVERLAP_FRACTION) -> list[dict]:
    arr = np.asarray(points, dtype=float).reshape(-1, 2)
    if not len(arr):
        return []
    hits = []
    for other_rid, tree in sorted(trees.items()):
        if other_rid == exclude_rid:
            continue
        dists, _ = tree.query(arr, k=1)
        fraction = float(np.mean(dists < dist_m))
        if fraction >= min_fraction:
            hits.append({
                "road_id": other_rid,
                "fraction_nodes_within_5m": round(fraction, 6),
                "min_distance_m": round(float(np.min(dists)), 3),
            })
    hits.sort(key=lambda h: (-h["fraction_nodes_within_5m"], h["road_id"]))
    return hits


def start_pose_at(nodes, heights, indices, node_index: int,
                  direction: int) -> tuple[dict | None, list[str]]:
    idx = int(node_index)
    direction = int(direction)
    if direction not in (1, -1):
        return None, [f"start_direction must be +1/-1, got {direction}"]
    matches = list(indices or [])
    if idx not in matches:
        return None, [f"start_node_index {idx} not on target road"]
    nbr = idx + direction
    kind = "adjacent"
    if nbr not in matches:
        cands = [i for i in matches if i != idx]
        if not cands:
            return None, [f"road has no neighbour for start node {idx}"]
        arr = np.asarray(nodes, dtype=float)
        nbr = min(cands, key=lambda i: float(np.linalg.norm(
            arr[i] - arr[idx])))
        kind = "nearest_fallback"
    xy = _finite_pair(nodes[idx])
    nbr_xy = _finite_pair(nodes[nbr])
    if xy is None or nbr_xy is None:
        return None, [f"invalid start coordinates at node {idx}"]
    dx = nbr_xy[0] - xy[0]
    dy = nbr_xy[1] - xy[1]
    if math.hypot(dx, dy) <= 1e-9:
        return None, [f"degenerate start edge at node {idx}"]
    z = None
    if heights is not None and idx < len(heights):
        try:
            val = float(heights[idx])
            z = round(val, 3) if math.isfinite(val) else None
        except (TypeError, ValueError):
            z = None
    return {
        "start_node_index": idx,
        "start_direction": direction,
        "start_node_xy": xy,
        "start_z": z,
        "start_heading": round(float(math.atan2(dy, dx)), 6),
        "start_edge_neighbor_index": int(nbr),
        "start_edge_kind": kind,
    }, []


def choose_start_pose(nodes, heights, indices, direction: int = 1
                      ) -> tuple[dict | None, list[str]]:
    if direction not in (1, -1):
        return None, [f"start_direction must be +1/-1, got {direction}"]
    idxs = list(indices or [])
    if len(idxs) < 2:
        return None, ["road_has_fewer_than_2_nodes"]
    cands = [k for k in range(len(idxs) - 1) if idxs[k + 1] == idxs[k] + 1]
    if not cands:
        return None, ["no_adjacent_node_pair"]
    k0 = len(idxs) // 2
    k = min(cands, key=lambda k: abs(k - k0))
    if direction == 1:
        idx, nbr = idxs[k], idxs[k + 1]
    else:
        idx, nbr = idxs[k + 1], idxs[k]
    return start_pose_at(nodes, heights, idxs, idx, direction)


def _float_or_none(value):
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def material_is_suspect(material: str) -> bool:
    text = str(material or "").lower()
    return any(tok in text for tok in NON_PAVED_MATERIAL_TOKENS)


def evaluate_road_geometry(*, map_name: str, rid: str, nodes, heights,
                           indices: list[int],
                           trees: dict[str, cKDTree],
                           ex_roads: set[str], ex_positions,
                           raw_meta: dict | None = None) -> dict:
    rid = rid_norm(rid)
    mkey = map_key(map_name)
    arr = np.asarray(nodes, dtype=float)
    pts = arr[np.asarray(indices, dtype=int)] if len(indices) else np.zeros((0, 2))
    failures = []
    if mkey == "gridmap_v2":
        failures.append("map_gridmap_v2_excluded")
    if len(pts) < 2:
        failures.append("road_has_fewer_than_2_nodes")
        return {
            "map": mkey, "road_id": rid, "node_count": len(pts),
            "geometry_ok": False, "failures": failures,
        }
    length = sum(float(np.linalg.norm(pts[i] - pts[i - 1]))
                 for i in range(1, len(pts)))
    center = [round(float(pts[:, 0].mean()), 3),
              round(float(pts[:, 1].mean()), 3)]
    bounds = [round(float(pts[:, 0].min()), 3),
              round(float(pts[:, 1].min()), 3),
              round(float(pts[:, 0].max()), 3),
              round(float(pts[:, 1].max()), 3)]
    radius = float(np.max(np.hypot(pts[:, 0] - center[0],
                                   pts[:, 1] - center[1])))
    if length < MIN_ROAD_LENGTH_M:
        failures.append(f"length_below_{MIN_ROAD_LENGTH_M:g}m")
    ex = np.asarray(ex_positions, dtype=float).reshape(-1, 2) \
        if ex_positions is not None and len(ex_positions) else np.zeros((0, 2))
    min_dist = None
    if len(ex):
        dists, _ = cKDTree(ex).query(pts, k=1)
        min_dist = float(np.min(dists))
        if min_dist < MIN_EXCLUSION_DIST_M:
            failures.append(f"min_dist_below_{MIN_EXCLUSION_DIST_M:g}m")
    elif rid in ex_roads:
        failures.append("road_id_overlap_exclusion_without_positions")
    road_id_overlap = rid in ex_roads
    if road_id_overlap:
        failures.append("road_id_overlap_exclusion")
    overlaps = overlap_hits(pts, trees, exclude_rid=rid)
    if overlaps:
        failures.append("overlapping_decalroad")
    meta = raw_meta or {}
    driv = _float_or_none(meta.get("drivability"))
    if driv is None or driv < MIN_DRIVABILITY:
        failures.append("drivability_missing_or_below_gate")
    material = str(meta.get("material") or "")
    material_suspect = material_is_suspect(material)
    start, start_errs = choose_start_pose(nodes, heights, indices)
    failures.extend(start_errs)
    return {
        "map": mkey,
        "road_id": rid,
        "node_count": len(indices),
        "polyline_length_m": round(length, 3),
        "center": center,
        "radius_m": round(radius, 3),
        "bounds": bounds,
        "min_distance_to_exclusions_m": (
            round(min_dist, 3) if min_dist is not None else None),
        "no_same_map_exclusions": min_dist is None and not ex_roads,
        "road_id_overlap": road_id_overlap,
        "overlapping_decalroads": overlaps,
        "drivability": driv,
        "material": material,
        "material_suspect_advisory": material_suspect,
        "lanes_left": meta.get("lanesLeft"),
        "lanes_right": meta.get("lanesRight"),
        "one_way": meta.get("oneWay"),
        "annotation": meta.get("annotation"),
        "render_priority": meta.get("renderPriority"),
        "start": start,
        "start_errors": start_errs,
        "failures": failures,
        "geometry_ok": not failures,
    }


def select_candidates(records: list[dict], max_candidates: int,
                      min_sep_m: float = 150.0) -> list[dict]:
    eligible = [r for r in records if r.get("geometry_ok")]
    eligible.sort(key=lambda r: (-float(r.get("polyline_length_m") or 0.0),
                                 str(r.get("road_id") or "")))
    chosen = []
    for rec in eligible:
        center = rec.get("center") or [0.0, 0.0]
        if all(math.hypot(center[0] - c["center"][0],
                          center[1] - c["center"][1]) >= min_sep_m
               for c in chosen):
            chosen.append(rec)
        if len(chosen) >= max_candidates:
            break
    return chosen


def visual_extra_metrics(colour, label) -> dict:
    rgb = np.asarray(colour)[..., :3].astype(np.float32)
    lab = np.asarray(label)
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    road = lab == 1
    bg = lab == 0
    h, w = lab.shape
    right = np.zeros_like(lab, dtype=bool)
    right[int(h * 0.50):, int(w * 0.75):] = True
    rb = right & bg
    rr = right & road

    def mean_rgb(mask):
        return ([round(float(rgb[..., c][mask].mean()), 3)
                 for c in range(3)] if mask.any() else None)

    road_mean = float(luma[road].mean()) if road.any() else None
    return {
        "road_luma_mean": round(road_mean, 3) if road_mean is not None else None,
        "road_luma_std": (round(float(luma[road].std()), 3)
                          if road.any() else None),
        "road_rgb_mean": mean_rgb(road),
        "bg_rgb_mean": mean_rgb(bg),
        "right_band_bg_frac": (round(float(rb.sum()) / float(right.sum()), 6)
                               if right.any() else None),
        "right_band_road_frac": (round(float(rr.sum()) / float(right.sum()), 6)
                                 if right.any() else None),
        "right_band_bg_rgb_mean": mean_rgb(rb),
    }


def compact_lane_samples(lane_samples: list[dict],
                         lane_gate: dict | None) -> list[dict]:
    """Merge per-sample stage metadata with evaluated lane-pose gates."""
    if not lane_gate or not lane_samples:
        return []
    return [
        dict(stage=sample.get("stage"),
             displacement_m=sample.get("displacement_m"),
             **gate_sample)
        for sample, gate_sample in zip(
            lane_samples, lane_gate.get("samples") or [])]


def evaluate_drive_gate(warmup_moved_m, displacements_m) -> dict:
    moved = _float_or_none(warmup_moved_m)
    disps = [float(d) for d in (displacements_m or [])
             if _float_or_none(d) is not None]
    reasons = []
    if moved is None or moved < MIN_WARMUP_MOVED_M:
        reasons.append(f"warmup_moved_below_{MIN_WARMUP_MOVED_M:g}m")
    good = [d for d in disps if d >= MIN_STEP_DISP_M]
    if len(good) < MIN_STEP_COUNT:
        reasons.append(f"displacements_below_{MIN_STEP_DISP_M:g}m_count_below_{MIN_STEP_COUNT}")
    elif len(good) != len(disps):
        reasons.append(f"displacement_below_{MIN_STEP_DISP_M:g}m")
    return {"ok": not reasons, "reasons": reasons,
            "warmup_moved_m": moved,
            "displacements_ge_min_m": [round(d, 3) for d in good],
            "min_warmup_moved_m": MIN_WARMUP_MOVED_M,
            "min_step_disp_m": MIN_STEP_DISP_M,
            "min_step_count": MIN_STEP_COUNT,
            "min_total_step_dist_m": MIN_TOTAL_STEP_DIST_M}


def evaluate_probe_gates(road: dict, metrics: dict, quality_mode: str,
                         headlights_verified: bool, *,
                         drive_result: dict | None = None,
                         headlight_effect: dict | None = None,
                         lane_samples: list[dict] | None = None,
                         drive_in_lane: bool | None = None) -> dict:
    reasons = []
    if not road.get("geometry_ok"):
        reasons.append("geometry_gate_failed")
    road_frac = _float_or_none(metrics.get("road_frac"))
    if road_frac is None or road_frac < MIN_ROAD_FRAC:
        reasons.append(f"annotation_road_frac_below_{MIN_ROAD_FRAC:g}")
    quality = v2.evaluate_truth_quality(
        metrics, quality_mode, bool(headlights_verified))
    if not quality.get("ok"):
        reasons.extend(f"truth_quality:{r}" for r in quality.get("reasons") or [])
    drive_gate = None
    if drive_result is not None:
        if drive_result.get("error"):
            reasons.append("drive_error")
        if drive_result.get("setup_error"):
            reasons.append("drive_setup_error")
        drive_gate = evaluate_drive_gate(
            drive_result.get("warmup_moved_m"),
            drive_result.get("displacements_m"))
        if not drive_gate["ok"]:
            reasons.extend(f"drive:{r}" for r in drive_gate["reasons"])
        if drive_result.get("route_road_id_ok") is False:
            reasons.append("drive:route_road_id_mismatch")
        for issue in drive_result.get("driving_state_issues") or []:
            reasons.append(f"driving_state:{issue}")
    lane_gate = None
    if lane_samples is not None:
        step_samples = [
            s for s in lane_samples
            if str(s.get("stage") or "").startswith("step_")]
        lane_gate = v2.evaluate_lane_pose_sequence(
            lane_samples, bool(drive_in_lane))
        if len(step_samples) < MIN_STEP_COUNT:
            lane_gate["ok"] = False
            lane_gate["reasons"] = list(
                lane_gate.get("reasons") or []) + [
                    f"full_route_samples_below_{MIN_STEP_COUNT}"]
        if not lane_gate["ok"]:
            reasons.extend(f"lane:{r}" for r in lane_gate["reasons"])
    effect_ok = None
    if headlight_effect is not None:
        effect_ok = bool(headlight_effect.get("ok"))
        if not effect_ok:
            reasons.append("headlight_effect_failed")
    advisory = []
    bg_p90 = _float_or_none(metrics.get("bg_luma_p90"))
    if quality_mode == "lowlight" and bg_p90 is not None \
            and bg_p90 > GLARE_BG_P90_ADVISORY:
        advisory.append(f"bg_luma_p90_above_{GLARE_BG_P90_ADVISORY:g}_check_glare")
    return {
        "ok": not reasons,
        "reasons": reasons,
        "advisory": advisory,
        "annotation_road_frac_ok": bool(
            road_frac is not None and road_frac >= MIN_ROAD_FRAC),
        "truth_quality": quality,
        "drive_gate": drive_gate,
        "lane_gate": lane_gate,
        "headlight_effect_ok": effect_ok,
    }


def cross_target_failures(targets: list[dict]) -> list[str]:
    failures = []
    prepared = []
    for t in targets:
        pts = np.asarray(t.get("points") or [], dtype=float).reshape(-1, 2)
        prepared.append((t, pts))
        if len(pts) < 2:
            failures.append(f"{t.get('id')}: fewer than 2 road points")
    for i, (a, pa) in enumerate(prepared):
        for b, pb in prepared[i + 1:]:
            if a.get("map") != b.get("map"):
                continue
            if rid_norm(a.get("road_id")) == rid_norm(b.get("road_id")):
                failures.append(
                    f"{a.get('id')} vs {b.get('id')}: duplicate reserved "
                    f"road_id {rid_norm(a.get('road_id'))} on {a.get('map')}")
                continue
            if len(pa) == 0 or len(pb) == 0:
                continue
            dists, _ = cKDTree(pb).query(pa, k=1)
            dist = float(np.min(dists))
            if dist < MIN_EXCLUSION_DIST_M:
                failures.append(
                    f"{a.get('id')} vs {b.get('id')}: distance {dist:.1f} "
                    f"< {MIN_EXCLUSION_DIST_M:g}")
    return failures


def validate_probe_spec(spec: dict) -> list[dict]:
    if not isinstance(spec, dict) or spec.get("schema") != PROBE_SPEC_SCHEMA:
        raise PrescreenError("unexpected probe spec schema")
    probes = spec.get("probes")
    if not isinstance(probes, list) or not probes:
        raise PrescreenError("probe spec must contain a non-empty probes list")
    seen = set()
    out = []
    for raw in probes:
        if not isinstance(raw, dict):
            raise PrescreenError("probe must be an object")
        pid = str(raw.get("probe_id") or "")
        if not pid or pid in seen:
            raise PrescreenError(f"duplicate/empty probe_id: {pid!r}")
        seen.add(pid)
        map_name = str(raw.get("map") or "")
        rid = rid_norm(raw.get("road_id"))
        if not map_name or not rid:
            raise PrescreenError(f"{pid}: map and road_id are required")
        tod = str(raw.get("tod") or "12:00")
        if v1.tod_seconds(tod) is None:
            raise PrescreenError(f"{pid}: invalid tod {tod!r}")
        weather = str(raw.get("weather_preset") or "sunny").strip()
        if not weather:
            raise PrescreenError(f"{pid}: weather_preset is required")
        try:
            headlights = int(raw.get("headlights", 0))
        except (TypeError, ValueError):
            raise PrescreenError(f"{pid}: invalid headlights")
        if headlights not in HEADLIGHTS:
            raise PrescreenError(f"{pid}: headlights must be 0/1/2")
        qmode = str(raw.get("quality_mode") or "day")
        if qmode not in QUALITY_MODES:
            raise PrescreenError(f"{pid}: invalid quality_mode {qmode!r}")
        if not isinstance(raw.get("drive_in_lane"), bool):
            raise PrescreenError(
                f"{pid}: explicit boolean drive_in_lane is required")
        item = dict(raw)
        item.update({
            "probe_id": pid,
            "target_id": str(raw.get("target_id") or pid),
            "stratum": str(raw.get("stratum") or ""),
            "asset": str(raw.get("asset") or ""),
            "map": map_key(map_name),
            "road_id": rid,
            "tod": tod,
            "weather_preset": weather,
            "headlights": headlights,
            "quality_mode": qmode,
            "drive_in_lane": bool(raw["drive_in_lane"]),
            "drive_check": bool(raw.get("drive_check", True)),
            "headlight_effect": bool(raw.get("headlight_effect", False)),
            "save_preview": bool(raw.get("save_preview", True)),
            "selected": bool(raw.get("selected", False)),
        })
        for key in ("start_node_index", "start_direction"):
            if raw.get(key) is not None:
                try:
                    item[key] = int(raw[key])
                except (TypeError, ValueError):
                    raise PrescreenError(f"{pid}: invalid {key}")
        out.append(item)
    return out


def _random_map_note():
    return "read-only prescreen; preview PNGs are not training/eval frames"


def make_mosaic(items: list[tuple[str, Path]], out_path: Path, *,
                tile_w: int = 320, tile_h: int = 240, cols: int = 3) -> str:
    if not items:
        return ""
    rows = math.ceil(len(items) / cols)
    header_h = 24
    canvas = Image.new("RGB", (cols * tile_w, rows * (tile_h + header_h)),
                       (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, (label, img_path) in enumerate(items):
        r, c = divmod(i, cols)
        x0 = c * tile_w
        y0 = r * (tile_h + header_h)
        draw.text((x0 + 4, y0 + 4), str(label)[:52], fill=(0, 0, 0))
        try:
            with Image.open(img_path) as img:
                tile = img.convert("RGB")
                tile.thumbnail((tile_w, tile_h))
                canvas.paste(tile, (x0, y0 + header_h))
        except Exception as exc:                  # noqa: BLE001
            draw.text((x0 + 4, y0 + header_h + 4),
                      f"image error: {exc}"[:48], fill=(180, 0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return v1.sha256_file(out_path)


def _save_preview(colour, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(colour, dtype=np.uint8)[..., :3]).save(path)
    return v1.sha256_file(path)


def _capture(ctx):
    from beamng_autopilot.labeling.tech_annotation import (
        prepare_annotation_sample)
    with ctx["conn"].io_lock:
        data = ctx["cam"].poll()
    sample, _audit = prepare_annotation_sample(
        data.get("colour"), data.get("annotation"),
        width=W, height=H, palette=ctx["palette"])
    colour = np.asarray(sample["colour"], dtype=np.uint8)
    label = np.asarray(sample["label"], dtype=np.uint8)
    metrics = v2.brightness_metrics(colour, label)
    extra = visual_extra_metrics(colour, label)
    return colour, label, metrics, extra


def _raw_meta_map(raw_roads: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for raw_id, meta in (raw_roads or {}).items():
        rid = rid_norm(raw_id)
        if rid and isinstance(meta, dict) and rid not in out:
            out[rid] = meta
    return out


def _snapshot_roadnet(roadnet, map_name: str, session_map: str,
                      out_dir: Path) -> dict:
    path = out_dir / "roadnet" / f"roadnet_{map_key(map_name)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    heights = None
    if getattr(roadnet, "heights", None) is not None:
        heights = [round(float(v), 6) if math.isfinite(float(v)) else None
                   for v in roadnet.heights]
    blob = {
        "schema": "native536-p1-roadnet-snapshot-v1",
        "map": map_key(map_name),
        "session_map": session_map,
        "info": str(getattr(roadnet, "info", "")),
        "source": ("scenario.get_road_network(include_edges=True, "
                   "drivable_only=True) via RoadNetwork.build"),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "nodes": [[round(float(x), 6), round(float(y), 6)]
                  for x, y in np.asarray(roadnet.nodes, dtype=float)],
        "heights": heights,
        "node_roads": [str(r) for r in roadnet.node_roads],
    }
    if path.exists():
        raise PrescreenError(f"refusing to overwrite snapshot: {path}")
    write_json(path, blob)
    return {"path": rel_posix(path), "sha256": v1.sha256_file(path),
            "node_count": len(blob["nodes"])}


def _wait_port_closed(conn, timeout_s: float = 30.0) -> None:
    """Wait for our own simulator port to close before launching another map."""
    bng = getattr(conn, "bng", None)
    if bng is None:
        return
    host = getattr(bng, "host", "127.0.0.1")
    port = getattr(bng, "port", None)
    if not port:
        return
    import socket
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with socket.create_connection((host, int(port)), timeout=0.5):
                pass
        except OSError:
            return
        time.sleep(0.5)


@contextlib.contextmanager
def map_session(map_name: str, args):
    from beamngpy.sensors import Camera, Electrics
    from beamng_autopilot import config
    from beamng_autopilot.connector import BeamNGConnector
    from beamng_autopilot.roadnet import RoadNetwork
    from beamng_autopilot.labeling.tech_annotation import annotation_metadata
    from beamng_autopilot_tech.annotations import annotation_palette
    from beamng_autopilot_tech.providers import (
        CAMERA_POS, CAMERA_DIR, CAMERA_UP, CAMERA_FOV_DEG)
    import m5_collect_seg as native

    conn = BeamNGConnector(
        map_name, args.vehicle,
        port=(args.port or config.runtime_port(args.runtime)),
        home=config.runtime_home(args.runtime))
    cam = None
    elec = None
    ctx = None
    try:
        conn.open(launch=True)
        try:
            conn.attach_vehicle(already_open=True)
        except Exception as attach_exc:           # noqa: BLE001
            print(f"[prescreen] attach failed ({attach_exc}); "
                  f"loading scenario {map_name}", flush=True)
            conn.map_name = map_name
            conn.load_scenario()
        session_map, map_source = native.session_map_name(conn.bng, "")
        if map_key(session_map) != map_key(map_name):
            raise PrescreenError(
                f"session map {session_map!r} != requested {map_name!r} "
                f"({map_source})")
        with conn.io_lock:
            try:
                tech_annotations = conn.bng.get_annotations()
            except Exception:                     # noqa: BLE001
                tech_annotations = None
        palette = annotation_palette(tech_annotations)
        roadnet = RoadNetwork()
        t0 = time.time()
        while not roadnet.ready and time.time() - t0 < 120.0:
            with conn.io_lock:
                if roadnet.build(conn.bng):
                    break
            time.sleep(1.0)
        if not roadnet.ready:
            raise PrescreenError(f"roadnet not ready: {roadnet.info}")
        raw_roads = None
        last = None
        for _attempt in range(3):
            try:
                with conn.io_lock:
                    raw_roads = conn.bng.scenario.get_road_network(
                        include_edges=True, drivable_only=True)
                if isinstance(raw_roads, dict) and raw_roads:
                    break
                last = "empty road network"
            except Exception as exc:              # noqa: BLE001
                last = exc
            time.sleep(1.0)
        if not isinstance(raw_roads, dict) or not raw_roads:
            raise PrescreenError(f"raw road network query failed: {last}")
        cam = Camera("p1_prescreen_cam", conn.bng, conn.vehicle,
                     requested_update_time=0.05, pos=CAMERA_POS,
                     dir=CAMERA_DIR, up=CAMERA_UP, resolution=(1076, 806),
                     field_of_view_y=CAMERA_FOV_DEG,
                     near_far_planes=(0.05, 150.0),
                     is_using_shared_memory=True, is_render_colours=True,
                     is_render_annotations=True, is_render_instance=False,
                     is_render_depth=False, is_visualised=False)
        try:
            elec = Electrics()
            conn.vehicle.attach_sensor("p1_prescreen_electrics", elec)
        except Exception:                         # noqa: BLE001
            elec = None
        ctx = {
            "conn": conn, "cam": cam, "elec": elec, "palette": palette,
            "roadnet": roadnet, "raw_roads": raw_roads,
            "raw_meta": _raw_meta_map(raw_roads),
            "session_map": session_map, "map_source": map_source,
            "annotation": annotation_metadata(tech_annotations),
            "palette_version": palette.get("version"),
            "native": native,
        }
        yield ctx
    finally:
        if ctx is not None:
            conn = ctx["conn"]
            try:
                if getattr(conn, "vehicle", None) is not None:
                    with conn.io_lock:
                        try:
                            conn.vehicle.ai.set_mode("disabled")
                        except Exception:             # noqa: BLE001
                            pass
                        try:
                            lane = getattr(conn.vehicle.ai, "drive_in_lane",
                                           None)
                            if callable(lane):
                                lane(False)
                        except Exception:             # noqa: BLE001
                            pass
                    if ctx.get("elec") is not None:
                        try:
                            conn.vehicle.detach_sensor(
                                "p1_prescreen_electrics")
                        except Exception:             # noqa: BLE001
                            pass
            finally:
                try:
                    if ctx.get("cam") is not None:
                        with conn.io_lock:
                            ctx["cam"].remove()
                finally:
                    try:
                        conn.close()
                    except Exception:             # noqa: BLE001
                        pass
                    _wait_port_closed(conn)
        elif conn is not None:
            try:
                conn.close()
            except Exception:                     # noqa: BLE001
                pass
            _wait_port_closed(conn)


def _probe_map_group(ctx, road: dict, probe: dict, out_dir: Path,
                     args, env_cache: dict) -> dict:
    conn = ctx["conn"]
    native = ctx["native"]
    start = road.get("start")
    rec = {
        "probe_id": probe["probe_id"],
        "target_id": probe.get("target_id") or probe["probe_id"],
        "probe_index": probe.get("probe_index", 0),
        "asset": probe.get("asset", ""),
        "stratum": probe.get("stratum", ""),
        "map": road.get("map") or map_key(probe["map"]),
        "road_id": rid_norm(probe["road_id"]),
        "requested": {
            "tod": probe["tod"],
            "weather_preset": probe["weather_preset"],
            "headlights": int(probe["headlights"]),
            "quality_mode": probe["quality_mode"],
            "drive_in_lane": bool(probe["drive_in_lane"]),
            "drive_check": bool(probe.get("drive_check", True)),
            "headlight_effect": bool(probe.get("headlight_effect", False)),
        },
        "reference_metrics": {},
    }
    if not start:
        rec["status"] = "start_pose_missing"
        rec["gates"] = evaluate_probe_gates(
            road, {}, probe["quality_mode"], False)
        return rec
    try:
        with conn.io_lock:
            try:
                conn.vehicle.ai.set_mode("disabled")
            except Exception:                     # noqa: BLE001
                pass
            try:
                lane = getattr(conn.vehicle.ai, "drive_in_lane", None)
                if callable(lane):
                    lane(False)
            except Exception:                     # noqa: BLE001
                pass
        env = v1.apply_environment(conn, probe["tod"], probe["weather_preset"])
        env_cache[(probe["tod"], probe["weather_preset"])] = env
        rec["environment"] = env
        if not env.get("valid"):
            rec["status"] = "env_invalid"
            rec["gates"] = evaluate_probe_gates(
                road, {}, probe["quality_mode"], False)
            return rec
        # Hold the vehicle with both brake and parking brake while teleporting
        # and capturing static headlight evidence, otherwise slope rollback
        # can start the AI drive in reverse.
        conn.control(throttle=0.0, steering=0.0, brake=1.0, parkingbrake=1.0)
        conn.vehicle.set_lights(headlights=0)
        native._teleport_to(
            conn, (start["start_node_xy"][0], start["start_node_xy"][1],
                   start["start_z"] if start["start_z"] is not None else 0.0),
            start["start_heading"], no_step=False)
        # Teleport may clear controls; re-apply brakes and settle before any
        # static headlight capture so the vehicle cannot roll on a slope.
        conn.control(throttle=0.0, steering=0.0, brake=1.0, parkingbrake=1.0)
        conn.step(10)
        rec["start"] = dict(start)
        hl = int(probe["headlights"])
        effect = None
        static_colour = None
        static_metrics = None
        static_extra = None
        if probe.get("headlight_effect"):
            time.sleep(0.3)
            off_colour, _ol, off_metrics, off_extra = _capture(ctx)
            static_colour = off_colour
            static_metrics = off_metrics
            static_extra = off_extra
            if probe.get("save_preview"):
                off_path = (out_dir / "previews" / rec["map"]
                            / f"{probe['probe_id']}_off.png")
                rec["preview_off"] = {
                    "path": rel_posix(off_path),
                    "sha256": _save_preview(off_colour, off_path),
                }
            conn.vehicle.set_lights(headlights=hl)
            # set_lights sends a control packet that clears brake inputs;
            # re-assert both brakes so the car cannot roll while waiting.
            conn.control(throttle=0.0, steering=0.0, brake=1.0,
                         parkingbrake=1.0)
            time.sleep(0.5)
            on_colour, _onl, on_metrics, on_extra = _capture(ctx)
            static_colour = on_colour
            static_metrics = on_metrics
            static_extra = on_extra
            effect = v2.evaluate_headlight_effect(off_metrics, on_metrics)
            rec["headlight_effect"] = effect
        else:
            conn.vehicle.set_lights(headlights=hl)
            conn.control(throttle=0.0, steering=0.0, brake=1.0,
                         parkingbrake=1.0)
            time.sleep(0.3)
        time.sleep(0.2)
        rec["lights_initial"] = v1.read_electrics(conn, ctx["elec"])
        drive_result = None
        colour = None
        metrics = None
        extra = None
        capture_after = None
        desired_lane = bool(probe["drive_in_lane"])
        rec["drive_in_lane"] = desired_lane
        lane_samples = None
        if probe.get("drive_check", True):
            # Configure the AI while the brakes still hold, then release the
            # brakes immediately before warmup so the car cannot roll on the
            # slope during the AI setup round trip.
            setup_error = None
            drive_in_lane = desired_lane
            try:
                with conn.io_lock:
                    lane = getattr(conn.vehicle.ai, "drive_in_lane", None)
                    if not callable(lane):
                        raise RuntimeError(
                            "vehicle AI has no drive_in_lane control")
                    # Set per-cell lane mode before entering span mode so the
                    # AI builds the legal-lane edge graph for marked roads.
                    lane(desired_lane)
                    conn.vehicle.ai.set_speed(args.speed, mode="limit")
                    conn.vehicle.ai.set_mode("span")
            except Exception as exc:              # noqa: BLE001
                setup_error = f"{type(exc).__name__}: {exc}"
            rec["drive_in_lane"] = drive_in_lane
            pb_error = None
            try:
                conn.control(throttle=0.0, steering=0.0, brake=0.0,
                             parkingbrake=0.0)
            except Exception as exc:              # noqa: BLE001
                pb_error = f"{type(exc).__name__}: {exc}"
            rec["parkingbrake_release"] = {
                "sent": pb_error is None, "error": pb_error}
            if setup_error is not None or pb_error is not None:
                drive_result = {
                    "ok": False, "setup_error": setup_error or pb_error,
                    "warmup_moved_m": None, "displacements_m": [],
                    "attempts": 0,
                }
                conn.step(10)
                colour, _lab, metrics, extra = _capture(ctx)
                capture_after = "static_after_setup_error"
            else:
                route_checks = []

                def _record_road(stage, pos_xyz):
                    live = rid_norm(native._road_id_at(
                        ctx["roadnet"], pos_xyz[:2]))
                    route_checks.append({
                        "stage": stage,
                        "road_id_live": live,
                        "ok": live == rid_norm(probe["road_id"]),
                    })
                    return live == rid_norm(probe["road_id"])

                st0 = conn.get_state()
                route_ok = _record_road("start", st0.pos)
                warm_sh, warm_moved = native._warmup(
                    conn, args.warmup_s, False)
                st1 = conn.get_state()
                route_ok = (
                    _record_road("after_warmup", st1.pos) and route_ok)
                lights_driving = v1.read_electrics(conn, ctx["elec"])
                rec["lights_driving"] = lights_driving
                issues = v2.driving_state_issues(
                    lights_driving, warm_moved, hl,
                    min_moved=MIN_WARMUP_MOVED_M)
                rec["driving_state_issues"] = issues
                colour, _lab, metrics, extra = _capture(ctx)
                capture_after = "after_warmup"
                lane_samples = [dict(
                    metrics, stage="after_warmup", displacement_m=0.0)]
                last_xy = np.asarray(st1.pos[:2], dtype=float)
                disps = []
                attempts = 0
                target_samples = max(MIN_STEP_COUNT, int(args.drive_samples))
                while attempts < int(args.max_step_attempts) \
                        and len(disps) < target_samples:
                    attempts += 1
                    conn.step(int(args.step_ticks))
                    st2 = conn.get_state()
                    xy = np.asarray(st2.pos[:2], dtype=float)
                    route_ok = (
                        _record_road(f"step_{attempts}", st2.pos)
                        and route_ok)
                    d = float(np.hypot(*(xy - last_xy)))
                    if d >= MIN_STEP_DISP_M:
                        disps.append(round(d, 2))
                        last_xy = xy
                        _s_colour, _s_label, s_metrics, _s_extra = _capture(ctx)
                        lane_samples.append(dict(
                            s_metrics, stage=f"step_{len(disps)}",
                            displacement_m=round(d, 2)))
                st_final = conn.get_state()
                route_ok = (
                    _record_road("final", st_final.pos) and route_ok)
                gate = evaluate_drive_gate(warm_moved, disps)
                drive_result = {
                    "ok": bool(gate["ok"] and not issues and route_ok),
                    "route_road_id_ok": bool(route_ok),
                    "route_road_checks": route_checks,
                    "warmup_s": round(float(warm_sh), 3),
                    "warmup_moved_m": round(float(warm_moved), 2),
                    "displacements_m": disps,
                    "attempts": attempts,
                    "max_attempts": int(args.max_step_attempts),
                    "step_ticks": int(args.step_ticks),
                    "driving_state_issues": issues,
                    "drive_gate": gate,
                    "gear": (lights_driving or {}).get("gear"),
                    "parkingbrake": (lights_driving or {}).get(
                        "parkingbrake"),
                    "pos_start": [round(float(v), 2) for v in st0.pos],
                    "pos_after_warmup": [round(float(v), 2) for v in st1.pos],
                    "pos_final": [round(float(v), 2)
                                  for v in st_final.pos],
                }
        else:
            conn.control(throttle=0.0, steering=0.0, brake=0.0,
                         parkingbrake=0.0)
            conn.step(10)
            colour, _lab, metrics, extra = _capture(ctx)
            capture_after = "static_no_drive"
            rec["lights_driving"] = v1.read_electrics(conn, ctx["elec"])
        if colour is None:
            if static_colour is not None:
                colour, metrics, extra = static_colour, static_metrics, \
                    static_extra
            elif probe.get("headlight_effect"):
                colour, _lab, metrics, extra = _capture(ctx)
            else:
                colour, _lab, metrics, extra = _capture(ctx)
            capture_after = capture_after or "fallback_capture"
        rec["capture_after"] = capture_after
        rec["metrics"] = metrics
        rec["extra_metrics"] = extra
        lights = rec.get("lights_driving") or rec.get("lights_initial")
        hl_ok = v1.headlights_verified(lights, hl)
        rec["headlights_verified"] = bool(hl_ok)
        rec["lights_readback"] = lights
        rec["gates"] = evaluate_probe_gates(
            road, metrics, probe["quality_mode"], hl_ok,
            drive_result=drive_result if probe.get("drive_check", True)
            else None,
            headlight_effect=effect,
            lane_samples=lane_samples,
            drive_in_lane=desired_lane)
        lane_gate = rec["gates"].get("lane_gate")
        if lane_gate is not None and lane_samples:
            rec["drive_lane_samples"] = compact_lane_samples(
                lane_samples, lane_gate)
        rec["drive_result"] = drive_result
        rec["status"] = "probed"
        if probe.get("save_preview"):
            path = (out_dir / "previews" / rec["map"]
                    / f"{probe['probe_id']}.png")
            rec["preview"] = {
                "path": rel_posix(path),
                "sha256": _save_preview(colour, path),
            }
        try:
            if getattr(conn, "vehicle", None) is not None:
                with conn.io_lock:
                    conn.vehicle.ai.set_mode("disabled")
                    lane = getattr(conn.vehicle.ai, "drive_in_lane", None)
                    if callable(lane):
                        lane(False)
                conn.control(throttle=0.0, steering=0.0, brake=1.0,
                             parkingbrake=1.0)
        except Exception:                         # noqa: BLE001
            pass
    except Exception as exc:                      # noqa: BLE001
        rec["status"] = "probe_error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["gates"] = {"ok": False, "reasons": ["probe_exception"],
                        "error": rec["error"]}
    return rec


def _map_common(ctx, map_name: str, out_dir: Path) -> tuple[dict, dict, dict]:
    roadnet = ctx["roadnet"]
    snap = _snapshot_roadnet(roadnet, map_name, ctx["session_map"], out_dir)
    groups = road_groups_from_node_roads(roadnet.node_roads)
    nodes = np.asarray(roadnet.nodes, dtype=float)
    heights = (roadnet.heights if getattr(roadnet, "heights", None)
               is not None else None)
    trees = build_overlap_trees(groups, nodes)
    return snap, groups, {"nodes": nodes, "heights": heights,
                          "trees": trees}


def _write_map_mosaic(probes: list[dict], out_dir: Path,
                      map_name: str) -> dict | None:
    items = []
    for rec in probes:
        prev = rec.get("preview") or {}
        path = rec.get("preview_path_obj")
        if path is None and prev.get("path"):
            path = ROOT / prev["path"]
        if path is not None and Path(path).is_file():
            m = rec.get("metrics") or {}
            label = (f"{rec['probe_id']} {rec['road_id']} "
                     f"rf={m.get('road_frac')} rp50={m.get('road_luma_p50')} "
                     f"bp50={m.get('bg_luma_p50')} "
                     f"ok={rec.get('gates', {}).get('ok')}")
            items.append((label, Path(path)))
    if not items:
        return None
    path = out_dir / f"mosaic_{map_key(map_name)}.png"
    sha = make_mosaic(items, path)
    return {"path": rel_posix(path), "sha256": sha, "tiles": len(items)}


def run_discovery(args) -> dict:
    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"[prescreen] refusing to overwrite non-empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    registry_path = args.registry.resolve()
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if registry.get("schema") not in (
            "native536-p1-exclusion-registry-v1",
            "native536-p1-exclusion-registry-v2"):
        raise SystemExit("[prescreen] unexpected registry schema")
    sidecar = registry_path.with_suffix(".sha256")
    reg_sha = v1.sha256_file(registry_path)
    if sidecar.is_file():
        side = sidecar.read_text(encoding="utf-8").strip().split()[0]
        if side != reg_sha:
            raise SystemExit("[prescreen] registry sidecar SHA mismatch")
    ex_roads, ex_positions = exclusion_index(registry)
    maps_out = []
    all_probes = []
    for map_name in args.maps:
        print(f"[prescreen] map={map_name} discovery start", flush=True)
        entry = {"map": map_key(map_name), "requested_map": map_name,
                 "status": "started", "probes": []}
        maps_out.append(entry)
        try:
            with map_session(map_name, args) as ctx:
                snap, groups, data = _map_common(ctx, map_name, out_dir)
                entry["roadnet_snapshot"] = snap
                entry["map_source"] = ctx["map_source"]
                entry["session_map"] = ctx["session_map"]
                entry["annotation"] = ctx["annotation"]
                mkey = map_key(map_name)
                ex_r = ex_roads.get(mkey, set())
                ex_p = ex_positions.get(mkey, [])
                record_by_rid = {}
                for rid, indices in groups.items():
                    record_by_rid[rid] = evaluate_road_geometry(
                        map_name=mkey, rid=rid, nodes=data["nodes"],
                        heights=data["heights"], indices=indices,
                        trees=data["trees"], ex_roads=ex_r,
                        ex_positions=ex_p,
                        raw_meta=ctx["raw_meta"].get(rid))
                entry["roads_total"] = len(record_by_rid)
                entry["roads_geometry_ok"] = sum(
                    1 for r in record_by_rid.values() if r["geometry_ok"])
                materials = {}
                for r in record_by_rid.values():
                    mat = str(r.get("material") or "")
                    materials[mat] = materials.get(mat, 0) + 1
                entry["material_counts"] = materials
                fail_counts: dict[str, int] = {}
                for r in record_by_rid.values():
                    for fail in r.get("failures") or []:
                        key = (fail.split("_below_")[0]
                               if "_below_" in fail else fail.split("_at_node")[0])
                        fail_counts[key] = fail_counts.get(key, 0) + 1
                entry["failure_counts"] = fail_counts
                chosen = select_candidates(
                    list(record_by_rid.values()),
                    args.max_candidates_per_map,
                    args.min_center_separation_m)
                entry["roads"] = {r["road_id"]: r for r in chosen}
                entry["rejected_summary"] = {
                    "geometry_failed": sum(
                        1 for r in record_by_rid.values()
                        if not r["geometry_ok"]),
                    "length_below_gate": sum(
                        1 for r in record_by_rid.values()
                        if "length_below_500m" in r.get("failures", [])),
                    "overlap_decalroad": sum(
                        1 for r in record_by_rid.values()
                        if "overlapping_decalroad" in r.get("failures", [])),
                    "material_suspect_advisory": sum(
                        1 for r in record_by_rid.values()
                        if r.get("material_suspect_advisory")),
                }
                env_cache = {}
                probes = []
                for ci, road in enumerate(chosen):
                    probe = {
                        "probe_id": f"disc_{mkey}_{road['road_id']}",
                        "target_id": f"disc_{mkey}_{road['road_id']}",
                        "map": mkey, "road_id": road["road_id"],
                        "asset": "", "stratum": "discovery",
                        "tod": "12:00", "weather_preset": "sunny",
                        "headlights": 0, "quality_mode": "day",
                        "drive_in_lane": False,
                        "drive_check": True, "headlight_effect": False,
                        "save_preview": True, "probe_index": ci,
                    }
                    print(f"[prescreen] {mkey} probe {ci + 1}/{len(chosen)} "
                          f"road={road['road_id']} len={road['polyline_length_m']}",
                          flush=True)
                    rec = _probe_map_group(ctx, road, probe, out_dir,
                                           args, env_cache)
                    rec["probe_index"] = ci
                    probes.append(rec)
                    all_probes.append(rec)
                    if rec.get("preview"):
                        rec["preview_path_obj"] = ROOT / rec["preview"]["path"]
                entry["probes"] = probes
                entry["preview_mosaic"] = _write_map_mosaic(
                    probes, out_dir, map_name)
                entry["status"] = "completed"
                print(f"[prescreen] {mkey} completed: "
                      f"candidates={len(chosen)} "
                      f"gates_ok={sum(1 for p in probes if (p.get('gates') or {}).get('ok'))}",
                      flush=True)
        except Exception as exc:                  # noqa: BLE001
            entry["status"] = "error"
            entry["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[prescreen] map={map_name} ERROR: {entry['error']}",
                  flush=True)
        for rec in entry.get("probes") or []:
            rec.pop("preview_path_obj", None)
        report = {
            "schema": SCHEMA,
            "mode": "discovery",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "script": {"path": rel_posix(Path(__file__)),
                       "sha256": v1.sha256_file(Path(__file__))},
            "registry": {"path": rel_posix(registry_path),
                         "sha256": reg_sha},
            "note": _random_map_note(),
            "maps": maps_out,
        }
        write_json(out_dir / "discovery_report.json", report)
    print(f"[prescreen] wrote {out_dir / 'discovery_report.json'}",
          flush=True)
    return report


def _probe_spec_maps(probes: list[dict]) -> list[str]:
    seen = []
    for p in probes:
        if p["map"] not in seen:
            seen.append(p["map"])
    return seen


def run_probe_spec(args) -> dict:
    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"[prescreen] refusing to overwrite non-empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = args.probe_spec.resolve()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    probes_in = validate_probe_spec(spec)
    registry_path = args.registry.resolve()
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    ex_roads, ex_positions = exclusion_index(registry)
    maps_out = []
    all_probes = []
    target_points: dict[str, dict] = {}
    target_meta: dict[str, dict] = {}
    for map_name in _probe_spec_maps(probes_in):
        print(f"[prescreen] map={map_name} probe-spec start", flush=True)
        entry = {"map": map_key(map_name), "status": "started",
                 "probes": [], "roads": {}}
        maps_out.append(entry)
        try:
            with map_session(map_name, args) as ctx:
                snap, groups, data = _map_common(ctx, map_name, out_dir)
                entry["roadnet_snapshot"] = snap
                entry["map_source"] = ctx["map_source"]
                entry["session_map"] = ctx["session_map"]
                entry["annotation"] = ctx["annotation"]
                mkey = map_key(map_name)
                ex_r = ex_roads.get(mkey, set())
                ex_p = ex_positions.get(mkey, [])
                map_probes = [p for p in probes_in if p["map"] == mkey]
                road_cache = {}
                for probe in map_probes:
                    rid = probe["road_id"]
                    if rid not in road_cache:
                        indices = groups.get(rid)
                        if not indices:
                            road_rec = {
                                "map": mkey, "road_id": rid,
                                "geometry_ok": False,
                                "failures": ["road_not_in_live_roadnet"],
                                "start": None,
                            }
                        else:
                            road_rec = evaluate_road_geometry(
                                map_name=mkey, rid=rid, nodes=data["nodes"],
                                heights=data["heights"], indices=indices,
                                trees=data["trees"], ex_roads=ex_r,
                                ex_positions=ex_p,
                                raw_meta=ctx["raw_meta"].get(rid))
                        road_cache[rid] = road_rec
                    road = dict(road_cache[rid])
                    if probe.get("start_node_index") is not None:
                        indices = groups.get(rid) or []
                        if indices:
                            direction = int(probe.get("start_direction")
                                            or 1)
                            start, errs = start_pose_at(
                                data["nodes"], data["heights"], indices,
                                int(probe["start_node_index"]), direction)
                            road["start"] = start
                            road["start_errors"] = errs
                            if errs:
                                road["geometry_ok"] = False
                                road["failures"] = list(
                                    road.get("failures") or []) + errs
                    entry["roads"][rid] = road
                    target_id = probe.get("target_id") or probe["probe_id"]
                    target_meta.setdefault(target_id, {
                        "id": target_id, "asset": probe.get("asset", ""),
                        "stratum": probe.get("stratum", ""),
                        "map": mkey, "road_id": rid,
                    })
                    if rid in groups and not road.get(
                            "road_points_registered"):
                        road["road_points_registered"] = True
                        pts = data["nodes"][np.asarray(groups[rid], dtype=int)]
                        target_points[target_id] = {
                            "id": target_id, "map": mkey, "road_id": rid,
                            "points": pts.tolist(),
                        }
                env_cache = {}
                probes = []
                for ci, probe in enumerate(map_probes):
                    road = entry["roads"][probe["road_id"]]
                    print(f"[prescreen] {mkey} probe {probe['probe_id']} "
                          f"road={probe['road_id']} tod={probe['tod']} "
                          f"hl={probe['headlights']}", flush=True)
                    rec = _probe_map_group(ctx, road, probe, out_dir,
                                           args, env_cache)
                    rec["probe_index"] = ci
                    rec["selected"] = bool(probe.get("selected"))
                    probes.append(rec)
                    all_probes.append(rec)
                    if rec.get("preview"):
                        rec["preview_path_obj"] = ROOT / rec["preview"]["path"]
                entry["probes"] = probes
                entry["preview_mosaic"] = _write_map_mosaic(
                    probes, out_dir, map_name)
                entry["status"] = "completed"
                print(f"[prescreen] {mkey} probe-spec completed probes={len(probes)}",
                      flush=True)
        except Exception as exc:                  # noqa: BLE001
            entry["status"] = "error"
            entry["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[prescreen] map={map_name} ERROR: {entry['error']}",
                  flush=True)
        for rec in entry.get("probes") or []:
            rec.pop("preview_path_obj", None)
        # persist progress after every map
        progress = {
            "schema": SCHEMA, "mode": "probe_spec",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "script": {"path": rel_posix(Path(__file__)),
                       "sha256": v1.sha256_file(Path(__file__))},
            "registry": {"path": rel_posix(registry_path),
                         "sha256": v1.sha256_file(registry_path)},
            "probe_spec": {"path": rel_posix(spec_path),
                           "sha256": v1.sha256_file(spec_path)},
            "maps": maps_out,
        }
        write_json(out_dir / "probes_report.partial.json", progress)
    # drop duplicate road points helper key before serialization
    for entry in maps_out:
        for road in (entry.get("roads") or {}).values():
            road.pop("road_points_registered", None)
    cross_failures = cross_target_failures(list(target_points.values()))
    cross = {
        "passed": not cross_failures,
        "failures": cross_failures,
        "min_distance_m": MIN_EXCLUSION_DIST_M,
        "targets": sorted(target_meta),
    }
    report = {
        "schema": SCHEMA,
        "mode": "probe_spec",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": {"path": rel_posix(Path(__file__)),
                   "sha256": v1.sha256_file(Path(__file__))},
        "registry": {"path": rel_posix(registry_path),
                     "sha256": v1.sha256_file(registry_path)},
        "probe_spec": {"path": rel_posix(spec_path),
                       "sha256": v1.sha256_file(spec_path)},
        "note": _random_map_note(),
        "maps": maps_out,
        "targets": [target_meta[k] for k in sorted(target_meta)],
        "cross_target_validation": cross,
    }
    name = args.report_name or "probes_report.json"
    write_json(out_dir / name, report)
    print(f"[prescreen] wrote {out_dir / name}", flush=True)
    return report


def _load_visual_reviews(path: Path) -> dict[str, dict]:
    blob = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(blob, dict) or \
            blob.get("schema") != VISUAL_REVIEW_SCHEMA:
        raise PrescreenError("unexpected visual review schema")
    out = {}
    for row in blob.get("reviews") or []:
        tid = str(row.get("target_id") or "")
        if not tid or tid in out:
            raise PrescreenError(f"duplicate/empty review target_id: {tid!r}")
        out[tid] = row
    return out


def finalize_selection(args) -> dict:
    verify_path = args.finalize_verify.resolve()
    verify = json.loads(verify_path.read_text(encoding="utf-8"))
    if verify.get("schema") != SCHEMA or verify.get("mode") != "probe_spec":
        raise SystemExit("[prescreen] finalize requires a probe-spec report")
    reviews_path = args.visual_review.resolve()
    reviews = _load_visual_reviews(reviews_path)
    if not verify.get("cross_target_validation", {}).get("passed"):
        raise SystemExit("[prescreen] cross-target validation did not pass")
    probes = []
    for entry in verify.get("maps") or []:
        for rec in entry.get("probes") or []:
            probes.append(rec)
    target_ids = sorted({p.get("target_id") for p in probes
                         if p.get("target_id")})
    failures = []
    selected = {}
    for tid in target_ids:
        if tid not in reviews:
            failures.append(f"{tid}: missing visual review")
            continue
        review = reviews[tid]
        if not review.get("visual_ok") or not review.get("stratum_match"):
            failures.append(f"{tid}: visual review did not pass")
        candidates = [p for p in probes
                      if p.get("target_id") == tid and p.get("selected")]
        if len(candidates) != 1:
            failures.append(
                f"{tid}: exactly one selected probe required, got "
                f"{len(candidates)}")
            continue
        rec = candidates[0]
        gates = rec.get("gates") or {}
        if rec.get("status") != "probed":
            failures.append(f"{tid}: selected probe status={rec.get('status')}")
        if not gates.get("ok"):
            failures.append(
                f"{tid}: selected probe gates failed: {gates.get('reasons')}")
        drive = rec.get("drive_result") or {}
        disps = [d for d in (drive.get("displacements_m") or [])
                 if _float_or_none(d) is not None]
        sample_steps = [
            s for s in (rec.get("drive_lane_samples") or [])
            if str(s.get("stage") or "").startswith("step_")]
        if len(disps) < MIN_STEP_COUNT or any(
                float(d) < MIN_STEP_DISP_M for d in disps):
            failures.append(
                f"{tid}: full-route drive coverage requires >="
                f"{MIN_STEP_COUNT} steps each >={MIN_STEP_DISP_M:g}m")
        if len(sample_steps) < MIN_STEP_COUNT or not all(
                bool(s.get("ok")) for s in rec.get("drive_lane_samples") or []):
            failures.append(
                f"{tid}: full-route lane-pose samples incomplete or failed")
        if rec.get("stratum") != (reviews[tid].get("stratum") or rec.get("stratum")):
            # reviews may repeat stratum; mismatch is recorded only if provided
            if reviews[tid].get("stratum") and \
                    reviews[tid]["stratum"] != rec.get("stratum"):
                failures.append(f"{tid}: visual review stratum mismatch")
        if not (rec.get("preview") or {}).get("sha256"):
            failures.append(f"{tid}: selected probe preview missing")
        selected[tid] = rec
    if failures:
        raise SystemExit("[prescreen] finalize failed: " + "; ".join(failures))
    # don't mutate the input verify report; write a new frozen report
    report = dict(verify)
    report["mode"] = "final_selection"
    report["finalized_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["source_probes_report"] = {
        "path": rel_posix(verify_path),
        "sha256": v1.sha256_file(verify_path),
    }
    report["visual_review"] = {
        "path": rel_posix(reviews_path),
        "sha256": v1.sha256_file(reviews_path),
        "reviews": reviews,
    }
    report["selection"] = [
        {
            "id": tid, "map": selected[tid]["map"],
            "road_id": selected[tid]["road_id"],
            "probe_id": selected[tid]["probe_id"],
            "stratum": selected[tid].get("stratum"),
            "gates_ok": True,
            "visual_review": reviews[tid],
        }
        for tid in target_ids
    ]
    final_path = args.final_out.resolve()
    if final_path.exists():
        raise SystemExit(f"[prescreen] refusing to overwrite {final_path}")
    write_json(final_path, report)
    final_sha = v1.sha256_file(final_path)
    spec_targets = []
    for tid in sorted(selected, key=lambda k: (selected[k].get("asset", ""),
                                               k)):
        rec = selected[tid]
        road = ((next((e for e in report.get("maps") or []
                       if e.get("map") == rec["map"]), {})
                 .get("roads") or {}).get(rec["road_id"]) or {})
        start = rec.get("start") or road.get("start") or {}
        metrics = rec.get("metrics") or {}
        probe = next((p for p in probes if p.get("probe_id")
                      == rec.get("probe_id")), {})
        spec_targets.append({
            "id": tid,
            "asset": rec.get("asset", ""),
            "stratum": rec.get("stratum", ""),
            "map": rec.get("map"),
            "road_id": rec.get("road_id"),
            "start_node_index": start.get("start_node_index"),
            "start_direction": start.get("start_direction"),
            "prescreen_report": rel_posix(final_path),
            "prescreen_sha256": final_sha,
            "preview": (rec.get("preview") or {}).get("path"),
            "preview_sha256": (rec.get("preview") or {}).get("sha256"),
            "prescreen": {
                "probe_id": rec.get("probe_id"),
                "tod": (rec.get("requested") or {}).get("tod"),
                "weather_preset": (rec.get("requested") or {}).get(
                    "weather_preset"),
                "headlights": (rec.get("requested") or {}).get("headlights"),
                "quality_mode": (rec.get("requested") or {}).get(
                    "quality_mode"),
                "drive_in_lane": (rec.get("requested") or {}).get(
                    "drive_in_lane"),
                "start_heading": start.get("start_heading"),
                "road_frac": metrics.get("road_frac"),
                "road_luma_p50": metrics.get("road_luma_p50"),
                "bg_luma_p50": metrics.get("bg_luma_p50"),
                "bg_luma_p90": metrics.get("bg_luma_p90"),
                "line_px": metrics.get("line_px"),
                "center_straddle_frac": metrics.get("center_straddle_frac"),
                "drive_lane_samples": rec.get("drive_lane_samples"),
                "drive_result": rec.get("drive_result"),
                "headlight_effect": rec.get("headlight_effect"),
                "gates": rec.get("gates"),
                "notes": probe.get("notes", ""),
            },
            "notes": str(reviews[tid].get("notes") or ""),
        })
    spec_blob = {
        "schema": "native536-p1-reserved-targets-v2",
        "locked_before_pilot": True,
        "note": ("P1 pilot replacement targets selected by read-only multi-map "
                 "prescreen; all five hard gates, lane-pose samples and visual "
                 "review are pinned in prescreen_report SHA."),
        "targets": spec_targets,
    }
    spec_path = args.reserved_spec_out.resolve()
    if spec_path.exists():
        raise SystemExit(f"[prescreen] refusing to overwrite {spec_path}")
    write_json(spec_path, spec_blob)
    print(f"[prescreen] wrote {final_path} sha256={final_sha}")
    print(f"[prescreen] wrote {spec_path} targets={len(spec_targets)}")
    return report


def merge_probe_reports(report_paths: list[Path], probe_spec_path: Path,
                        out_dir: Path) -> dict:
    """Merge per-map probe-spec reports into one verified report.

    Each report is produced by a fresh game session (one map per process),
    which avoids stale-handshake hangs when walking several maps.  The
    merged report preserves every per-map entry byte-for-byte (including
    preview paths) and recomputes cross-target validation from the saved
    roadnet snapshots.
    """
    report_paths = [Path(p).resolve() for p in report_paths]
    probe_spec_path = Path(probe_spec_path).resolve()
    out_dir = Path(out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"[prescreen] refusing to overwrite non-empty: {out_dir}")
    spec = json.loads(probe_spec_path.read_text(encoding="utf-8"))
    probes_in = validate_probe_spec(spec)
    reports = []
    for rp in report_paths:
        blob = json.loads(rp.read_text(encoding="utf-8"))
        if blob.get("schema") != SCHEMA or blob.get("mode") != "probe_spec":
            raise PrescreenError(f"not a probe-spec report: {rp}")
        reports.append(blob)
    reg_ref = (reports[0].get("registry") or {}).get("sha256")
    maps_out = []
    seen_maps = set()
    target_points: dict[str, dict] = {}
    target_meta: dict[str, dict] = {}
    for rp, report in zip(report_paths, reports):
        if (report.get("registry") or {}).get("sha256") != reg_ref:
            raise PrescreenError("per-map reports used different registries")
        for entry in report.get("maps") or []:
            mkey = map_key(entry.get("map"))
            if mkey in seen_maps:
                raise PrescreenError(f"duplicate map in merge: {mkey}")
            if entry.get("status") != "completed":
                raise PrescreenError(
                    f"map {mkey} did not complete: {entry.get('status')}")
            seen_maps.add(mkey)
            maps_out.append(entry)
            snap = entry.get("roadnet_snapshot") or {}
            snap_rel = snap.get("path")
            if not snap_rel:
                raise PrescreenError(f"{mkey}: roadnet snapshot missing")
            snap_path = Path(snap_rel)
            if not snap_path.is_absolute():
                snap_path = ROOT / snap_path
            blob = json.loads(snap_path.read_text(encoding="utf-8"))
            groups = road_groups_from_node_roads(blob.get("node_roads") or [])
            nodes = np.asarray(blob.get("nodes") or [], dtype=float)
            for probe in entry.get("probes") or []:
                tid = probe.get("target_id") or probe.get("probe_id")
                rid = rid_norm(probe.get("road_id"))
                target_meta.setdefault(tid, {
                    "id": tid, "asset": probe.get("asset", ""),
                    "stratum": probe.get("stratum", ""),
                    "map": mkey, "road_id": rid,
                })
                if tid not in target_points:
                    indices = groups.get(rid) or []
                    pts = (nodes[np.asarray(indices, dtype=int)]
                           if len(indices) and len(nodes) else [])
                    target_points[tid] = {
                        "id": tid, "map": mkey, "road_id": rid,
                        "points": pts.tolist() if len(pts) else [],
                    }
    # Every spec probe target must appear and be represented by a snapshot.
    spec_targets = sorted({p.get("target_id") or p["probe_id"]
                           for p in probes_in})
    if sorted(target_meta) != spec_targets:
        raise PrescreenError(
            f"merged targets {sorted(target_meta)} != spec {spec_targets}")
    failures = cross_target_failures(list(target_points.values()))
    cross = {
        "passed": not failures,
        "failures": failures,
        "min_distance_m": MIN_EXCLUSION_DIST_M,
        "targets": sorted(target_meta),
    }
    out_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": SCHEMA,
        "mode": "probe_spec",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": {"path": rel_posix(Path(__file__)),
                   "sha256": v1.sha256_file(Path(__file__))},
        "registry": reports[0].get("registry"),
        "probe_spec": {"path": rel_posix(probe_spec_path),
                       "sha256": v1.sha256_file(probe_spec_path)},
        "note": _random_map_note(),
        "merged_from": [
            {"path": rel_posix(rp), "sha256": v1.sha256_file(rp)}
            for rp in report_paths],
        "maps": maps_out,
        "targets": [target_meta[k] for k in sorted(target_meta)],
        "cross_target_validation": cross,
    }
    write_json(out_dir / "probes_report.json", report)
    print(f"[prescreen] merged {len(report_paths)} reports -> "
          f"{out_dir / 'probes_report.json'}", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registry", type=Path,
                    default=ROOT / "logs/experiments/native536_p1/"
                                "exclusion_registry.json")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--probe-spec", type=Path, default=None)
    ap.add_argument("--merge-reports", nargs="+", type=Path, default=None)
    ap.add_argument("--maps", nargs="+", default=list(DEFAULT_MAPS))
    ap.add_argument("--max-candidates-per-map", type=int, default=10)
    ap.add_argument("--min-center-separation-m", type=float, default=150.0)
    ap.add_argument("--vehicle", default="etk800")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--runtime", choices=("auto", "steam", "tech"),
                    default="tech")
    ap.add_argument("--warmup-s", type=float, default=5.0)
    ap.add_argument("--speed", type=float, default=8.0)
    ap.add_argument("--step-ticks", type=int, default=10)
    ap.add_argument("--max-step-attempts", type=int, default=120,
                    help="max step attempts to collect full-route samples "
                         "(default 120; enough for >=8 steps of >=8 m)")
    ap.add_argument("--drive-samples", type=int, default=8,
                    help="minimum per-step lane-pose samples after warmup "
                         "(>=8; default 8, each >=8 m)")
    ap.add_argument("--report-name", default=None)
    ap.add_argument("--finalize-verify", type=Path, default=None)
    ap.add_argument("--visual-review", type=Path, default=None)
    ap.add_argument("--reserved-spec-out", type=Path, default=None)
    ap.add_argument("--final-out", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.drive_samples < MIN_STEP_COUNT:
        ap.error(f"--drive-samples must be >= {MIN_STEP_COUNT}")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                             # noqa: BLE001
        pass
    try:
        if args.finalize_verify is not None:
            if not all((args.visual_review, args.reserved_spec_out,
                        args.final_out)):
                ap.error("finalize requires --visual-review, "
                         "--reserved-spec-out and --final-out")
            finalize_selection(args)
            return 0
        if args.out_dir is None:
            ap.error("--out-dir is required for live prescreen modes")
        if args.merge_reports:
            if args.probe_spec is None:
                ap.error("--merge-reports requires --probe-spec")
            merge_probe_reports(args.merge_reports, args.probe_spec,
                                args.out_dir)
            return 0
        if args.probe_spec is not None:
            if args.visual_review or args.reserved_spec_out or args.final_out:
                ap.error("finalize args cannot be combined with live mode")
            run_probe_spec(args)
        else:
            run_discovery(args)
    except PrescreenError as exc:
        print(f"[prescreen] ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
