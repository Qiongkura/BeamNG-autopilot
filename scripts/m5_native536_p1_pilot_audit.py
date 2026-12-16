"""Read-only audit for the small P1 pilot collection.

Verifies provenance/SHAs, locked reserved routes, registry leak/space
isolation, environment and headlight readbacks, per-frame route identity,
and recomputes the frozen brightness/truth-quality gate from each saved npz.
Writes an immutable audit directory with summary.json, summary.md, manifest
JSON and contact-sheet / lowlight-mosaic PNGs.  Never modifies pilot frames,
the registry, or any frozen dataset/evaluation artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

SCHEMA = "native536-p1-pilot-audit-v1"
MIN_DIST_M = 500.0


class AuditError(RuntimeError):
    pass


def _load_collector():
    path = ROOT / "scripts" / "m5_native536_p1_pilot_collect_v2.py"
    spec = importlib.util.spec_from_file_location("_p1_pilot_collect_v2_a", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_p1_pilot_collect_v2_a"] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rid_norm(value) -> str:
    match = __import__("re").search(r"\d+", str(value or ""))
    return match.group(0) if match else str(value or "").strip()


def inspect_frame(path: Path) -> dict:
    raw = path.read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=True) as z:
        files = set(z.files)
        key = next((k for k in ("colour", "rgb", "frame") if k in files), None)
        if key is None:
            raise AuditError(f"no image array in {path}")
        image = np.ascontiguousarray(z[key], dtype=np.uint8).tobytes()
        label = (np.ascontiguousarray(z["label"], dtype=np.uint8).tobytes()
                 if "label" in files else None)
        colour = z[key]
        lab = z["label"] if "label" in files else None
        label_source = None
        if "label_source" in files:
            label_source = str(np.asarray(z["label_source"]).item())
    return {
        "file_sha256": sha256_bytes(raw),
        "image_sha": sha256_bytes(image),
        "label_sha": (sha256_bytes(label) if label is not None else None),
        "label_source": label_source,
        "colour": colour,
        "label": lab,
    }


def registry_index(registry: dict) -> dict:
    sets = registry.get("sets") or {}
    content = set()
    files = set()
    roads: dict[str, set[str]] = defaultdict(set)
    positions: dict[str, list] = defaultdict(list)
    for payload in sets.values():
        for rec in payload.get("records") or []:
            if rec.get("image_sha"):
                content.add(rec["image_sha"])
            if rec.get("file_sha256"):
                files.add(rec["file_sha256"])
            if rec.get("road_id"):
                roads[rec.get("map")].add(str(rec["road_id"]))
            pos = rec.get("pos")
            if (isinstance(pos, (list, tuple)) and len(pos) >= 2
                    and rec.get("map")):
                positions[rec["map"]].append([float(pos[0]), float(pos[1])])
    return {"content_hashes": content, "file_hashes": files,
            "roads_by_map": {k: sorted(v) for k, v in roads.items()},
            "positions_by_map": {k: v for k, v in positions.items()}}


def min_distance_to_map(pos, map_name: str, index: dict) -> float | None:
    if not (isinstance(pos, (list, tuple)) and len(pos) >= 2):
        return None
    pts = index["positions_by_map"].get(map_name) or []
    if not pts:
        return None
    arr = np.asarray(pts, dtype=float)
    d = np.hypot(arr[:, 0] - float(pos[0]), arr[:, 1] - float(pos[1]))
    return round(float(d.min()), 3)


def check_frame_isolation(frame_rec: dict, hashes: dict, registry: dict,
                          index: dict) -> dict:
    map_name = str(frame_rec.get("map") or "")
    rid = str(frame_rec.get("road_id") or "")
    content_hit = hashes["image_sha"] in index["content_hashes"]
    file_hit = hashes["file_sha256"] in index["file_hashes"]
    roads_set = set(index["roads_by_map"].get(map_name) or [])
    positions = index["positions_by_map"].get(map_name) or []
    has_map_exclusions = bool(roads_set or positions)
    road_hit = rid in roads_set
    dist = min_distance_to_map(frame_rec.get("pos"), map_name, index)
    no_same_map_exclusions = not has_map_exclusions
    if no_same_map_exclusions:
        distance_ok = True
    elif dist is None:
        # map has exclusion metadata but no positions -> fail closed
        distance_ok = False
    else:
        distance_ok = dist >= MIN_DIST_M
    reserved = registry.get("reserved_targets") or {}
    target_match = any(
        t.get("map") == map_name and str(t.get("road_id")) == rid
        for t in (reserved.get("targets") or []))
    ok = (not content_hit and not file_hit and not road_hit
          and distance_ok and target_match)
    return {
        "content_hash_collision": content_hit,
        "file_hash_collision": file_hit,
        "road_id_overlap": road_hit,
        "min_distance_to_exclusions_m": dist,
        "no_same_map_exclusions": no_same_map_exclusions,
        "distance_ok": distance_ok,
        "matches_reserved_target": target_match,
        "ok": bool(ok),
    }


def _overlay(colour: np.ndarray, label: np.ndarray) -> np.ndarray:
    arr = np.asarray(colour)[..., :3].astype(np.float32).copy()
    road = label == 1
    line = label == 2
    arr[road] = 0.55 * arr[road] + 0.45 * np.array([0, 220, 120])
    arr[line] = 0.30 * arr[line] + 0.70 * np.array([255, 40, 40])
    return np.clip(arr, 0, 255).astype(np.uint8)


HIST_PLOT_LEFT = 10
HIST_PLOT_RIGHT_PAD = 10
HIST_PLOT_TOP = 34
HIST_PLOT_BOTTOM_PAD = 24


def _hist_x(value: float, width: int) -> float:
    """Map luma 0..255 to the shared histogram plot x coordinate."""
    left = float(HIST_PLOT_LEFT)
    right = float(width - HIST_PLOT_RIGHT_PAD)
    return left + (float(value) / 255.0) * (right - left)


def _hist_image(colour: np.ndarray, label: np.ndarray, collector,
                width: int = 300, height: int = 225):
    from PIL import Image, ImageDraw
    metrics = collector.brightness_metrics(colour, label)
    rgb = np.asarray(colour)[..., :3].astype(np.float32)
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    img = Image.new("RGB", (width, height), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    hist_top = HIST_PLOT_TOP
    hist_bottom = height - HIST_PLOT_BOTTOM_PAD
    x_left = HIST_PLOT_LEFT
    x_right = width - HIST_PLOT_RIGHT_PAD
    bins = 64
    series = []
    for name, mask, color in (
            ("road", label == 1, (0, 140, 80)),
            ("bg", label == 0, (110, 110, 110)),
            ("line", label == 2, (220, 40, 40))):
        vals = luma[mask]
        if vals.size:
            hist, edges = np.histogram(np.clip(vals, 0, 255), bins=bins,
                                       range=(0, 255))
            frac = hist.astype(float) / max(1.0, float(vals.size))
            centers = 0.5 * (edges[:-1] + edges[1:])
            series.append((name, centers, frac, color))
    max_frac = max([float(s[2].max()) for s in series] + [1e-9])
    # plot frame and shared 0..255 axis
    draw.rectangle([x_left, hist_top, x_right, hist_bottom],
                   outline=(190, 190, 190))
    for name, centers, frac, color in series:
        pts = []
        prev_y = float(hist_bottom)
        for c, f in zip(centers, frac):
            x = _hist_x(c, width)
            y = hist_bottom - float(f) / max_frac * (hist_bottom - hist_top)
            pts.append((x, y))
            # thin step-like fill under the curve for readability
            draw.line([(x, hist_bottom), (x, y)], fill=color, width=1)
            if prev_y >= y:
                pass
            prev_y = y
        if len(pts) >= 2:
            draw.line(pts, fill=color, width=2)
    # reference lines must use the same shared x mapping as the curves
    for value, color in ((20, (0, 0, 0)), (120, (120, 120, 255))):
        x = int(round(_hist_x(value, width)))
        draw.line([(x, hist_top), (x, hist_bottom)], fill=color, width=1)
    road50 = metrics.get("road_luma_p50")
    bg50 = metrics.get("bg_luma_p50")
    line50 = metrics.get("line_luma_p50")
    text = (f"road p50={road50} bg p50={bg50} line p50={line50}\n"
            f"road_px={metrics.get('road_px')} line_px={metrics.get('line_px')}")
    draw.text((4, 2), text, fill=(0, 0, 0))
    legend = (("road", (0, 140, 80)), ("bg", (110, 110, 110)),
              ("line", (220, 40, 40)))
    lx = 4
    for name, color in legend:
        draw.line([(lx, 29), (lx + 10, 29)], fill=color, width=2)
        draw.text((lx + 13, 23), name, fill=(0, 0, 0))
        lx += 48
    draw.text((x_left, hist_bottom + 4), "0", fill=(60, 60, 60))
    draw.text((int(round(_hist_x(20, width))) - 5, hist_bottom + 4), "20",
              fill=(0, 0, 0))
    draw.text((int(round(_hist_x(120, width))) - 7, hist_bottom + 4), "120",
              fill=(0, 0, 190))
    draw.text((x_right - 18, hist_bottom + 4), "255", fill=(60, 60, 60))
    draw.text((x_left, hist_bottom + 14),
              "shared luma 0..255 (black=20, blue=120)", fill=(60, 60, 60))
    return img


def _tile(colour: np.ndarray, label: np.ndarray, collector,
          size=(300, 225)):
    from PIL import Image
    orig = Image.fromarray(np.asarray(colour)[..., :3].astype(np.uint8))
    over = Image.fromarray(_overlay(colour, label))
    hist = _hist_image(colour, label, collector, width=size[0],
                       height=size[1])
    return [orig.resize(size), over.resize(size), hist]


def _sheet(rows: list[tuple[str, list]], path: Path) -> str:
    from PIL import Image, ImageDraw
    if not rows:
        return ""
    tile_w, tile_h = 300, 225
    header_h = 24
    width = tile_w * 3
    height = sum(header_h + tile_h + 4 for _ in rows)
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    y = 0
    for label_text, tiles in rows:
        draw.text((4, y + 4), label_text, fill=(0, 0, 0))
        y += header_h
        for ti, tile in enumerate(tiles[:3]):
            canvas.paste(tile, (ti * tile_w, y))
        y += tile_h + 4
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return sha256_file(path)


def _verify_headlight_evidence(pilot_dir: Path, effect: dict,
                              collector) -> tuple[bool, str]:
    if not isinstance(effect, dict):
        return False, "headlight_effect missing"
    if not effect.get("ok"):
        return False, "headlight_effect not ok"
    try:
        delta = float(effect.get("road_luma_p50_delta"))
    except (TypeError, ValueError):
        return False, "headlight delta unreadable"
    if delta < 2.0:
        return False, f"headlight delta {delta} < 2.0"
    ev = effect.get("evidence") or {}
    off50 = None
    on50 = None
    for key in ("off", "on"):
        rec = ev.get(key) or {}
        rel = rec.get("path")
        sha = rec.get("sha256")
        if not rel or not sha:
            return False, f"missing {key} evidence record"
        fpath = pilot_dir / rel
        if not fpath.is_file():
            return False, f"missing {key} evidence file {rel}"
        if sha256_file(fpath) != sha:
            return False, f"{key} evidence sha mismatch"
        try:
            with np.load(fpath) as data:
                colour = data["colour"]
                label = data["label"]
            metrics = collector.brightness_metrics(colour, label)
        except Exception as exc:              # noqa: BLE001
            return False, f"{key} evidence unreadable: {exc}"
        stored = effect.get(key) or {}
        for k in ("road_px", "line_px", "bg_px"):
            if int(metrics.get(k) or 0) != int(stored.get(k) or 0):
                return False, f"{key} evidence {k} mismatch"
        for k in ("road_luma_p50", "bg_luma_p50", "line_luma_p50"):
            a = metrics.get(k)
            b = stored.get(k)
            if (a is None) != (b is None):
                return False, f"{key} evidence {k} presence mismatch"
            if a is not None and abs(float(a) - float(b)) > 1e-6:
                return False, f"{key} evidence {k} mismatch"
        if key == "off":
            off50 = metrics.get("road_luma_p50")
        else:
            on50 = metrics.get("road_luma_p50")
    if off50 is None or on50 is None:
        return False, "headlight evidence road_luma_p50 missing"
    recomputed = round(float(on50) - float(off50), 3)
    if abs(recomputed - float(effect.get("road_luma_p50_delta"))) > 1e-3:
        return False, "headlight delta does not match evidence"
    if recomputed < 2.0:
        return False, f"recomputed headlight delta {recomputed} < 2.0"
    return True, ""


def build_audit(pilot_dir: Path, registry_path: Path, plan_path: Path,
                out_dir: Path) -> dict:
    collector = _load_collector()
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    meta_path = pilot_dir / "meta.json"
    if not meta_path.is_file():
        raise AuditError(f"pilot meta.json missing: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_sha = sha256_file(meta_path)
    registry_sha = sha256_file(registry_path)
    plan_sha = sha256_file(plan_path)
    index = registry_index(registry)

    is_v2 = meta.get("schema") == "native536-p1-pilot-collect-v2"
    checks = {
        "schema_ok": meta.get("schema") in (
            "native536-p1-pilot-collect-v1",
            "native536-p1-pilot-collect-v2"),
        "registry_schema_ok": registry.get("schema") in (
            "native536-p1-exclusion-registry-v1",
            "native536-p1-exclusion-registry-v2"),
        "locked_registry_ok": True,
        "registry_sha_matches_meta": (
            (meta.get("registry") or {}).get("sha256") == registry_sha),
        "plan_sha_matches_meta": (
            (meta.get("plan") or {}).get("sha256") == plan_sha),
        "collector_sha_matches_file": False,
        "label_source_ok": (
            (meta.get("annotation") or {}).get("label_source")
            == "beamng_tech_annotation"),
        "plan_cells_match": True,
        "fail_closed_skips_clean": True,
        "env_readback_ok": True,
        "headlights_verified_ok": True,
        "driving_state_ok": True,
        "start_pose_ok": True,
        "headlight_effect_ok": True,
        "route_road_id_ok": True,
        "isolation_ok": True,
        "truth_recompute_ok": True,
        "centerline_straddle_ok": True,
        "drive_in_lane_ok": True,
        "blocking_cells_complete": True,
        "blocking_cells_eligible_complete": True,
    }
    if is_v2:
        reserved_meta = registry.get("reserved_targets") or {}
        checks["locked_registry_ok"] = bool(
            reserved_meta.get("status") == "locked"
            and (reserved_meta.get("validation") or {}).get("passed"))
    script_rec = meta.get("script") or {}
    script_rel = script_rec.get("path")
    if script_rel:
        sp = ROOT / str(script_rel)
        if sp.is_file():
            checks["collector_sha_matches_file"] = (
                sha256_file(sp) == script_rec.get("sha256"))
    plan_by = {c["cell"]: c for c in plan.get("cells") or []}
    meta_cells = {c["cell"]: c for c in meta.get("cells") or []}
    if set(plan_by) != set(meta_cells):
        checks["plan_cells_match"] = False
    def _headlight_contract(plan_cell: dict, mrec: dict) -> dict:
        hl_req = int(plan_cell.get("headlights") or 0)
        readback = mrec.get("lights_readback_driving")
        recomputed = bool(collector.headlights_verified(readback, hl_req))
        meta_val = mrec.get("headlights_verified")
        contract_ok = (
            isinstance(meta_val, bool) and bool(meta_val) == recomputed)
        return {
            "requested": hl_req,
            "meta": meta_val,
            "recomputed": recomputed,
            "contract_ok": bool(contract_ok),
        }

    frames_out = []
    frame_by_cell: dict[str, list] = defaultdict(list)
    for frame_rec in meta.get("frames") or []:
        cid = frame_rec.get("cell")
        rel = frame_rec.get("path")
        if not cid or not rel:
            checks["truth_recompute_ok"] = False
            continue
        pcell = plan_by.get(cid) or {}
        mrec = meta_cells.get(cid) or {}
        hl_contract = _headlight_contract(pcell, mrec)
        if not hl_contract["contract_ok"]:
            checks["headlights_verified_ok"] = False
        fpath = pilot_dir / rel
        if not fpath.is_file():
            checks["truth_recompute_ok"] = False
            continue
        insp = inspect_frame(fpath)
        colour = insp.pop("colour")
        label = insp.pop("label")
        metrics = collector.brightness_metrics(colour, label)
        pid = pcell.get("registry_target_id")
        target = next((t for t in (registry.get("reserved_targets") or {}).get(
            "targets") or [] if t.get("id") == pid), {})
        cell_lookup = dict(frame_rec)
        cell_lookup["map"] = target.get("map") or meta.get("map")
        cell_lookup["road_id"] = mrec.get("road_id")
        iso = check_frame_isolation(cell_lookup, insp, registry, index)
        if not iso["ok"]:
            checks["isolation_ok"] = False
        quality_re = collector.evaluate_truth_quality(
            metrics, pcell.get("quality_mode", "day"),
            hl_contract["recomputed"])
        meta_q = frame_rec.get("truth_quality") or {}
        match_quality = (
            bool(meta_q.get("ok")) == bool(quality_re.get("ok"))
            and list(meta_q.get("reasons") or []) == quality_re["reasons"])
        if not match_quality:
            checks["truth_recompute_ok"] = False
        straddle_raw = metrics.get("center_straddle_frac")
        straddle_frac = (float(straddle_raw)
                         if straddle_raw is not None else None)
        straddle_ok = not (
            int(metrics.get("line_px") or 0) >= collector.LINE_CHECK_MIN_PX
            and (straddle_frac is None
                 or straddle_frac > collector.LINE_CENTER_MAX_FRAC))
        if "centerline_straddle" in (quality_re.get("reasons") or []):
            straddle_ok = False
        if not straddle_ok:
            checks["centerline_straddle_ok"] = False
        route_ok = bool(frame_rec.get("route_road_id_ok"))
        if not route_ok:
            checks["route_road_id_ok"] = False
        if insp.get("label_source") not in (None, "beamng_tech_annotation"):
            checks["label_source_ok"] = False
        eligible = bool(quality_re.get("ok") and route_ok and iso["ok"])
        out = dict(frame_rec)
        out.update({
            "cell": cid,
            "file_sha256": insp["file_sha256"],
            "image_sha": insp["image_sha"],
            "label_sha": insp["label_sha"],
            "brightness_recomputed": metrics,
            "truth_quality_recomputed": quality_re,
            "quality_recompute_matches_meta": match_quality,
            "centerline_straddle_ok": bool(straddle_ok),
            "headlights_verified_meta": hl_contract["meta"],
            "headlights_verified_recomputed": hl_contract["recomputed"],
            "headlights_verified_contract_ok": hl_contract["contract_ok"],
            "isolation": iso,
            "eligible_audited": eligible,
        })
        frames_out.append(out)
        frame_by_cell[cid].append({
            "rec": out, "colour": colour, "label": label,
        })

    cells_out = []
    for cell in plan.get("cells") or []:
        cid = cell["cell"]
        mrec = meta_cells.get(cid) or {}
        cell_frames = [f for f in frames_out if f["cell"] == cid]
        saved = len(cell_frames)
        if not cell.get("non_blocking") and saved != int(cell.get("frames") or 0):
            checks["blocking_cells_complete"] = False
        eligible = sum(1 for f in cell_frames if f["eligible_audited"])
        failed = sum(1 for f in cell_frames
                     if not (f.get("truth_quality_recomputed") or {}).get("ok"))
        env = mrec.get("environment") or {}
        hl_req = int(cell.get("headlights") or 0)
        hl_contract = _headlight_contract(cell, mrec)
        hl_ok = bool(hl_contract["recomputed"])
        if saved > 0 and not env.get("valid"):
            checks["env_readback_ok"] = False
        if saved > 0 and not hl_contract["contract_ok"]:
            checks["headlights_verified_ok"] = False
        if saved > 0 and hl_req >= 1 and not hl_ok:
            checks["headlights_verified_ok"] = False
        target = next((t for t in (registry.get("reserved_targets") or {}).get(
            "targets") or [] if t.get("id") == cell.get("registry_target_id")),
            {})
        plan_lane = cell.get("drive_in_lane")
        meta_lane = mrec.get("drive_in_lane")
        probe = mrec.get("pose_probe") or {}
        drive_lane_ok = True
        straddle_vals = [
            float((f.get("brightness_recomputed") or {}).get(
                "center_straddle_frac") or 0.0)
            for f in cell_frames
        ]
        straddle_max = max(straddle_vals) if straddle_vals else None
        centerline_cell_ok = all(
            bool(f.get("centerline_straddle_ok")) for f in cell_frames)
        if saved > 0:
            if not isinstance(plan_lane, bool) or not isinstance(meta_lane, bool):
                drive_lane_ok = False
            elif bool(plan_lane) != bool(meta_lane):
                drive_lane_ok = False
            if probe.get("ok") is not True:
                drive_lane_ok = False
            probe_mode = probe.get("drive_in_lane")
            if isinstance(probe_mode, bool) and isinstance(plan_lane, bool) \
                    and probe_mode != plan_lane:
                drive_lane_ok = False
            if plan_lane is True:
                left_px = int(probe.get("line_px_left") or 0)
                left_x = probe.get("line_left_x_median")
                p_straddle = probe.get("center_straddle_frac")
                if left_px < collector.POSE_MIN_LINE_PX:
                    drive_lane_ok = False
                if not isinstance(left_x, (int, float)) or not (
                        collector.POSE_LINE_MIN_X <= float(left_x)
                        < collector.POSE_LINE_MAX_X):
                    drive_lane_ok = False
                if not isinstance(p_straddle, (int, float)) or \
                        float(p_straddle) > collector.LINE_CENTER_MAX_FRAC:
                    drive_lane_ok = False
            elif plan_lane is False:
                probe_lower = probe.get("line_px_lower")
                if probe_lower is None:
                    probe_lower = probe.get("line_px_all")
                if not isinstance(probe_lower, (int, float)) \
                        or int(probe_lower) != 0:
                    drive_lane_ok = False
                for f in cell_frames:
                    b = f.get("brightness_recomputed") or {}
                    if int(b.get("line_px") or 0) != 0 \
                            or int(b.get("line_px_lower") or 0) != 0:
                        drive_lane_ok = False
        if not drive_lane_ok:
            checks["drive_in_lane_ok"] = False
        if not centerline_cell_ok:
            checks["centerline_straddle_ok"] = False
        if is_v2 and saved > 0:
            if (mrec.get("start_node_index") != target.get("start_node_index")
                    or int(mrec.get("start_direction") or 0)
                    != int(target.get("start_direction") or 0)):
                checks["start_pose_ok"] = False
            issues = mrec.get("driving_state_issues")
            if not isinstance(issues, list) or issues:
                checks["driving_state_ok"] = False
            warm = mrec.get("warmup_moved_m")
            if not isinstance(warm, (int, float)) or float(warm) < 5.0:
                checks["driving_state_ok"] = False
            rel = mrec.get("parkingbrake_release") or {}
            if not rel.get("sent") or rel.get("error"):
                checks["driving_state_ok"] = False
            readback = mrec.get("lights_readback_driving")
            if not isinstance(readback, dict):
                checks["driving_state_ok"] = False
            else:
                pb = readback.get("parkingbrake")
                try:
                    if pb is None or float(pb) > 0.5:
                        checks["driving_state_ok"] = False
                except (TypeError, ValueError):
                    checks["driving_state_ok"] = False
                gear = str(readback.get("gear") or "").strip().upper()
                if gear in ("", "N", "P", "R"):
                    checks["driving_state_ok"] = False
                if hl_req >= 1 and not collector.headlights_verified(
                        readback, hl_req):
                    checks["driving_state_ok"] = False
            if cell.get("quality_mode") == "lowlight" and hl_req >= 1:
                ev_ok, ev_reason = _verify_headlight_evidence(
                    pilot_dir, mrec.get("headlight_effect") or {}, collector)
                if not ev_ok:
                    checks["headlight_effect_ok"] = False
                    if not mrec.get("headlight_effect_error"):
                        mrec["headlight_effect_error"] = ev_reason
        if not cell.get("non_blocking") and saved == int(cell.get("frames") or 0):
            if eligible != saved:
                checks["blocking_cells_eligible_complete"] = False
        if saved == 0 and mrec.get("status") in (
                "env_invalid", "headlights_unverified", "pose_probe_failed",
                "pilot_error", "runtime_error"):
            # fail-closed skip must leave the cell dir empty
            cell_dir = pilot_dir / cid
            if cell_dir.is_dir() and any(cell_dir.glob("*.npz")):
                checks["fail_closed_skips_clean"] = False
        cells_out.append({
            "cell": cid,
            "asset": cell.get("asset"),
            "stratum": cell.get("stratum"),
            "registry_target_id": cell.get("registry_target_id"),
            "map": cell.get("map"),
            "road_id": cell.get("road_id"),
            "requested": {
                "tod": cell.get("tod"),
                "weather_preset": cell.get("weather_preset"),
                "headlights": hl_req,
                "frames": cell.get("frames"),
                "quality_mode": cell.get("quality_mode"),
                "drive_in_lane": plan_lane,
                "non_blocking": bool(cell.get("non_blocking")),
            },
            "status": mrec.get("status"),
            "frames_saved": saved,
            "eligible": eligible,
            "quality_fail": failed,
            "environment": env,
            "lights_readback": mrec.get("lights_readback"),
            "lights_sent": mrec.get("lights_sent"),
            "headlights_verified": hl_contract["meta"],
            "headlights_verified_meta": hl_contract["meta"],
            "headlights_verified_recomputed": hl_contract["recomputed"],
            "headlights_verified_contract_ok": hl_contract["contract_ok"],
            "pose_probe": probe,
            "attempts": mrec.get("attempts"),
            "start_node_index": mrec.get("start_node_index"),
            "start_direction": mrec.get("start_direction"),
            "warmup_s": mrec.get("warmup_s"),
            "warmup_moved_m": mrec.get("warmup_moved_m"),
            "drive_in_lane": meta_lane,
            "drive_in_lane_requested": plan_lane,
            "drive_in_lane_ok": bool(drive_lane_ok),
            "centerline_straddle_ok": bool(centerline_cell_ok),
            "centerline_straddle_max": straddle_max,
            "driving_state_issues": mrec.get("driving_state_issues"),
            "driving_state": mrec.get("driving_state"),
            "lights_readback_driving": mrec.get("lights_readback_driving"),
            "headlight_effect": mrec.get("headlight_effect"),
            "headlight_effect_error": mrec.get("headlight_effect_error"),
            "parkingbrake_release": mrec.get("parkingbrake_release"),
            "stationary_brake": mrec.get("stationary_brake"),
            "ai_error": mrec.get("ai_error"),
            "error": mrec.get("error"),
        })

    # contact-sheet and lowlight mosaic
    out_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    low_rows = []
    for cell in cells_out:
        cid = cell["cell"]
        items = frame_by_cell.get(cid) or []
        if not items:
            continue
        chosen = sorted(items, key=lambda x: (
            not bool(x["rec"].get("eligible_audited")), x["rec"].get("i", 0)))
        mode = cell["requested"]["quality_mode"]
        for item in chosen[:2]:
            rec = item["rec"]
            tiles = _tile(item["colour"], item["label"], collector)
            q = rec.get("truth_quality_recomputed") or {}
            text = (f"{cid} f{rec.get('i', 0):05d} "
                    f"eligible={rec.get('eligible_audited')} "
                    f"quality_ok={q.get('ok')} reasons={q.get('reasons')}")
            rows.append((text, tiles))
            if mode in ("lowlight", "diagnostic") or cid.startswith("L2_"):
                low_rows.append((text, tiles))
    contact_sha = _sheet(rows, out_dir / "contact_sheet.png")
    low_sha = _sheet(low_rows, out_dir / "lowlight_mosaic.png")
    checks["pilot_integrity_pass"] = all(
        v for k, v in checks.items() if k not in ("truth_recompute_ok",)) and (
        checks["truth_recompute_ok"])

    total_saved = len(frames_out)
    audit = {
        "schema": SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "pilot_dir": str(pilot_dir),
            "pilot_meta_sha256": meta_sha,
            "registry": {"path": str(registry_path),
                         "sha256": registry_sha},
            "plan": {"path": str(plan_path), "sha256": plan_sha},
            "collector_script": script_rec,
        },
        "checks": checks,
        "totals": {
            "cells_planned": len(plan.get("cells") or []),
            "cells_with_frames": sum(1 for c in cells_out
                                     if c["frames_saved"] > 0),
            "frames_saved": total_saved,
            "frames_eligible": sum(1 for f in frames_out
                                   if f["eligible_audited"]),
            "frames_quality_fail": sum(
                1 for f in frames_out
                if not (f.get("truth_quality_recomputed") or {}).get("ok")),
        },
        "cells": cells_out,
        "frames": frames_out,
        "mosaics": {
            "contact_sheet": {
                "path": str(out_dir / "contact_sheet.png"),
                "sha256": contact_sha},
            "lowlight_mosaic": {
                "path": str(out_dir / "lowlight_mosaic.png"),
                "sha256": low_sha},
        },
    }
    return audit


def build_multi_audit(runs: list[tuple[Path, Path]], registry_path: Path,
                      out_dir: Path) -> dict:
    """Audit several per-map Pilot runs and emit one combined audit."""
    if not runs:
        raise AuditError("no pilot runs supplied")
    out_dir.mkdir(parents=True, exist_ok=False)
    sub = []
    for idx, (pilot_dir, plan_path) in enumerate(runs):
        pilot_dir = Path(pilot_dir)
        plan_path = Path(plan_path)
        run_id = pilot_dir.name or f"run{idx + 1}"
        sub_out = out_dir / "runs" / run_id
        sub_out.parent.mkdir(parents=True, exist_ok=True)
        audit = build_audit(pilot_dir, registry_path, plan_path, sub_out)
        sub.append({
            "run_id": run_id,
            "pilot_dir": str(pilot_dir),
            "plan_path": str(plan_path),
            "out_dir": str(sub_out),
            "audit": audit,
        })
    keys = set()
    for rec in sub:
        keys |= set(rec["audit"]["checks"])
    checks = {}
    for key in sorted(keys):
        checks[key] = all(
            bool(rec["audit"]["checks"].get(key, False)) for rec in sub)
    checks["all_runs_integrity_pass"] = all(
        bool(rec["audit"]["checks"].get("pilot_integrity_pass"))
        for rec in sub)
    registry_blob = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    reserved_ids = {
        str(t.get("id")) for t in
        (registry_blob.get("reserved_targets") or {}).get("targets") or []
        if t.get("id")
    }
    planned_blocking_targets = {
        str(c.get("registry_target_id"))
        for rec in sub for c in rec["audit"]["cells"]
        if not (c.get("requested") or {}).get("non_blocking")
    }
    checks["all_reserved_targets_have_blocking_cell"] = bool(
        reserved_ids and reserved_ids <= planned_blocking_targets)
    cells = []
    frames = []
    for rec in sub:
        rid = rec["run_id"]
        for cell in rec["audit"]["cells"]:
            item = dict(cell)
            item["run"] = rid
            cells.append(item)
        for frame in rec["audit"]["frames"]:
            item = dict(frame)
            item["run"] = rid
            frames.append(item)

    def _sum(key):
        return sum(int((rec["audit"]["totals"].get(key) or 0))
                   for rec in sub)

    totals = {k: _sum(k) for k in (
        "cells_planned", "cells_with_frames", "frames_saved",
        "frames_eligible", "frames_quality_fail")}

    def _stack_mosaics(key: str, out_name: str) -> dict:
        from PIL import Image, ImageDraw
        loaded = []
        for rec in sub:
            info = (rec["audit"].get("mosaics") or {}).get(key) or {}
            p = info.get("path")
            if p and Path(p).is_file():
                loaded.append((rec["run_id"], Image.open(p).convert("RGB")))
        out_path = out_dir / out_name
        if not loaded:
            return {"path": str(out_path), "sha256": ""}
        width = max(im.width for _, im in loaded)
        header_h = 24
        height = sum(header_h + im.height for _, im in loaded)
        canvas = Image.new("RGB", (width, height), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        y = 0
        for run_id, im in loaded:
            draw.text((4, y + 4), f"run={run_id}", fill=(0, 0, 0))
            y += header_h
            canvas.paste(im, (0, y))
            y += im.height
        canvas.save(out_path)
        return {"path": str(out_path), "sha256": sha256_file(out_path)}

    contact = _stack_mosaics("contact_sheet", "contact_sheet.png")
    lowlight = _stack_mosaics("lowlight_mosaic", "lowlight_mosaic.png")
    registry_sha = sha256_file(registry_path)
    first_script = (sub[0]["audit"].get("inputs") or {}).get(
        "collector_script")
    audit = {
        "schema": SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "multi_run": True,
        "inputs": {
            "pilot_dir": str(out_dir),
            "pilot_meta_sha256": None,
            "registry": {"path": str(registry_path), "sha256": registry_sha},
            "plan": {"path": "multiple_plans",
                     "sha256": None},
            "collector_script": first_script,
            "runs": [{
                "run_id": rec["run_id"],
                "pilot_dir": rec["pilot_dir"],
                "plan_path": rec["plan_path"],
                "plan_sha256": sha256_file(Path(rec["plan_path"])),
                "audit_dir": rec["out_dir"],
                "pilot_meta_sha256": (
                    rec["audit"].get("inputs") or {}).get(
                        "pilot_meta_sha256"),
                "checks": rec["audit"]["checks"],
                "totals": rec["audit"]["totals"],
            } for rec in sub],
        },
        "checks": checks,
        "totals": totals,
        "cells": cells,
        "frames": frames,
        "mosaics": {
            "contact_sheet": contact,
            "lowlight_mosaic": lowlight,
        },
    }
    return audit


def render_summary_md(audit: dict) -> str:
    inputs = audit.get("inputs") or {}
    plan_rec = inputs.get("plan") or {}
    generated = str(audit.get("generated_at_utc") or "")
    day = generated[:10] if len(generated) >= 10 else ""
    multi = bool(audit.get("multi_run"))
    title = ("# T16 原生 536×403 P1 "
             + ("多 run " if multi else "")
             + "Pilot 审计结果")
    lines = [title, ""]
    if day:
        lines.append(f"> 生成时间（UTC）：{day}")
    lines += [
        "> 状态：只读 pilot 审计；不构成晋级、训练、放量采集或实车/部署依据。",
        "> 预注册依据：具体 run 的预注册文档与冻结 inputs SHA 见审计调用记录。",
        "",
        "## 1. 输入与整体状态",
        "",
        f"- Registry: `{(inputs.get('registry') or {}).get('path')}` "
        f"SHA256 `{(inputs.get('registry') or {}).get('sha256')}`",
        f"- Collector script: "
        f"`{(inputs.get('collector_script') or {}).get('path')}` "
        f"SHA256 `{(inputs.get('collector_script') or {}).get('sha256')}`",
        f"- Totals: cells={audit['totals']['cells_planned']}, "
        f"with_frames={audit['totals']['cells_with_frames']}, "
        f"saved={audit['totals']['frames_saved']}, "
        f"eligible={audit['totals']['frames_eligible']}, "
        f"quality_fail={audit['totals']['frames_quality_fail']}",
        f"- Integrity checks: `{audit['checks']}`",
    ]
    if multi:
        runs = inputs.get("runs") or []
        lines.append(f"- Runs: `{len(runs)}`")
        for run in runs:
            lines.append(
                f"  - `{run.get('run_id')}` pilot=`{run.get('pilot_dir')}` "
                f"meta=`{run.get('pilot_meta_sha256')}` "
                f"plan=`{run.get('plan_path')}` "
                f"sha256=`{run.get('plan_sha256')}` "
                f"audit_dir=`{run.get('audit_dir')}`")
    else:
        lines.append(f"- Pilot meta SHA256: `{inputs.get('pilot_meta_sha256')}`")
        lines.append(f"- Plan: `{plan_rec.get('path')}` "
                     f"SHA256 `{plan_rec.get('sha256')}`")
    lines += [
        "",
        "## 2. 逐格状态与可得性",
        "",
        "| cell | asset | target | status | saved | eligible | fail | env | "
        "lights meta/recomp/contract | drive_lane req/act/ok | straddle_max |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | --- | ---: |",
    ]
    for c in audit["cells"]:
        env = c.get("environment") or {}
        lights = (f"{c.get('headlights_verified_meta')}/"
                  f"{c.get('headlights_verified_recomputed')}/"
                  f"{c.get('headlights_verified_contract_ok')}")
        lane = (f"{c.get('drive_in_lane_requested')}/"
                f"{c.get('drive_in_lane')}/{c.get('drive_in_lane_ok')}")
        lines.append(
            f"| `{c['cell']}` | {c['asset']} | {c['registry_target_id']} | "
            f"{c['status']} | {c['frames_saved']} | {c['eligible']} | "
            f"{c['quality_fail']} | "
            f"valid={env.get('valid')} wx={env.get('weather_after')} "
            f"tod={env.get('tod_after')} | {lights} | {lane} | "
            f"{c.get('centerline_straddle_max')} |")
    lines += ["", "## 3. 逐帧亮度/骑线与真值质量重算", "",
              "| cell | frame | mode | road_p50 | bg_p50 | road_near_black | "
              "line_p50 | local_road_p50 | straddle | road_px | eligible | "
              "quality reasons |",
              "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | "
              "---: | --- | --- |"]
    for f in audit["frames"]:
        b = f.get("brightness_recomputed") or {}
        q = f.get("truth_quality_recomputed") or {}
        lines.append(
            f"| `{f['cell']}` | {f.get('i')} | {q.get('mode')} | "
            f"{b.get('road_luma_p50')} | {b.get('bg_luma_p50')} | "
            f"{b.get('road_near_black_frac')} | {b.get('line_luma_p50')} | "
            f"{b.get('line_local_road_luma_p50')} | "
            f"{b.get('center_straddle_frac')} | {b.get('road_px')} | "
            f"{f.get('eligible_audited')} | {q.get('reasons')} |")
    lines += ["", "## 4. 逐格失败/部分原因（原样留档）", "",
              "| cell | status | saved/req | probe | warmup m | attempts | error |",
              "| --- | --- | ---: | --- | ---: | ---: | --- |"]
    for c in audit["cells"]:
        if c["status"] == "collected":
            continue
        probe = c.get("pose_probe") or {}
        req = c["requested"]["frames"]
        lines.append(
            f"| `{c['cell']}` | {c['status']} | {c['frames_saved']}/{req} | "
            f"ok={probe.get('ok')} road_frac={probe.get('road_frac')} "
            f"line_px={probe.get('line_px')} "
            f"straddle={probe.get('center_straddle_frac')} | "
            f"{c.get('warmup_moved_m')} | {c.get('attempts')} | "
            f"{c.get('error')} |")
    lines += [
        "", "## 5. 隔离与目检产物", "",
        f"- 逐帧 registry 泄漏复核（content/file hash 零碰撞、road_id 零重叠、"
        f"同图 ≥500 m、属于 locked 目标）：`isolation_ok={audit['checks']['isolation_ok']}`",
        f"- 拼图：`{audit['mosaics']['contact_sheet']['path']}` "
        f"SHA256 `{audit['mosaics']['contact_sheet']['sha256']}`",
        f"- 低光拼图：`{audit['mosaics']['lowlight_mosaic']['path']}` "
        f"SHA256 `{audit['mosaics']['lowlight_mosaic']['sha256']}`",
        "",
        "## 6. 解释与边界",
        "",
        "- 本审计只回答 pilot 路线/环境/灯光控制/车道位姿/亮度与真值质量"
        "可得性；`eligible=false` 帧不计入任何资产 A/B 冻结帧数，不补采、"
        "不放宽阈值。",
        "- 环境/车灯读回、车灯契约交叉核对、路线 road_id、隔离、防骑线硬门"
        "或重算一致性任一失败即完整性失败；L2 雨/雾为诊断层，非阻塞。",
        "- 低光帧的线-路对比度按线周局部铺装邻域重算（白天仍用全局阈值）；"
        "有标线路段 `drive_in_lane=true`、无标线铺装允许 `false`。",
        "- 本结果不改变任何旧冻结预注册/结论，不授权放量采集、训练、Round-4、"
        "部署或实车/在线驾驶；代理目检不构成人工 LINE 签认。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot-dir", type=Path, action="append", required=True)
    ap.add_argument("--registry", type=Path, required=True)
    ap.add_argument("--plan", type=Path, action="append", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    if len(args.pilot_dir) != len(args.plan):
        raise SystemExit("[audit] --pilot-dir and --plan counts must match")
    if len(args.pilot_dir) == 1:
        audit = build_audit(args.pilot_dir[0], args.registry, args.plan[0],
                            args.out_dir)
    else:
        audit = build_multi_audit(list(zip(args.pilot_dir, args.plan)),
                                  args.registry, args.out_dir)
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(audit, ensure_ascii=False, indent=1,
                                       allow_nan=False), encoding="utf-8")
    md_path = args.out_dir / "summary.md"
    md_path.write_text(render_summary_md(audit), encoding="utf-8")
    print(f"[audit] wrote {summary_path} sha256={sha256_file(summary_path)}")
    print(f"[audit] wrote {md_path} sha256={sha256_file(md_path)}")
    print(f"[audit] frames={audit['totals']['frames_saved']} "
          f"eligible={audit['totals']['frames_eligible']} "
          f"integrity_pass={audit['checks']['pilot_integrity_pass']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
