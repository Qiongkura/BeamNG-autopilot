"""Small-batch P1 pilot collector with explicit TOD/weather/headlight guards.

This is a NEW, versioned script; it does not modify the frozen
``scripts/m5_collect_seg.py`` or any existing dataset/evaluation artifact.
It reads the locked exclusion registry, requires every planned route to be a
reserved asset A/B target, applies explicit environment + headlight state,
records engine readbacks and per-frame road/line brightness, and marks any
frame failing the frozen pilot quality gate as ineligible.  Lowlight cells
fail closed when headlights cannot be verified from electrics.  A hard cap
limits the collector to a small pilot batch (<=8 cells, <=8 frames/cell,
<=64 frames total); it cannot be used for large-scale collection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

W, H = 536, 403
SCHEMA = "native536-p1-pilot-collect-v1"
MAX_CELLS = 8
MAX_FRAMES_PER_CELL = 8
MAX_TOTAL_FRAMES = 64
ROAD_MIN_PX = 21600          # 10% of 536x403
ROAD_MIN_LUMA_P50 = 20.0
ROAD_MAX_NEAR_BLACK_FRAC = 0.50
NEAR_BLACK_LUMA = 8.0
LOWLIGHT_MAX_BG_LUMA_P50 = 120.0
LINE_CHECK_MIN_PX = 300
LINE_MIN_LUMA_P50 = 18.0
LINE_MIN_CONTRAST = 2.0
TOD_TOLERANCE_S = 3.0


class PilotError(RuntimeError):
    """Preflight/guard failure; no unverified frames are written."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rid_norm(value) -> str:
    match = re.search(r"\d+", str(value or ""))
    return match.group(0) if match else str(value or "").strip()


def tod_seconds(value) -> int | None:
    if not isinstance(value, str):
        return None
    parts = value.strip().split(":")
    if len(parts) not in (2, 3) or any(not p.isdigit() for p in parts):
        return None
    h, m = int(parts[0]), int(parts[1])
    s = int(parts[2]) if len(parts) == 3 else 0
    if not (0 <= h < 24 and 0 <= m < 60 and 0 <= s < 60):
        return None
    return h * 3600 + m * 60 + s


def tod_matches(requested, observed, tolerance_s: float = TOD_TOLERANCE_S
                ) -> bool | None:
    a, b = tod_seconds(requested), tod_seconds(observed)
    if a is None or b is None:
        return None
    diff = abs(a - b)
    return min(diff, 86400 - diff) <= tolerance_s


def brightness_metrics(colour, label) -> dict:
    rgb = np.asarray(colour)[..., :3].astype(np.float32)
    lab = np.asarray(label)
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    road = lab == 1
    line = lab == 2
    bg = lab == 0

    def pct(values, q):
        return round(float(np.percentile(values, q)), 3) if values.size else None

    road_vals = luma[road]
    bg_vals = luma[bg]
    line_vals = luma[line]
    road_px = int(road_vals.size)
    return {
        "road_px": road_px,
        "line_px": int(line_vals.size),
        "bg_px": int(bg_vals.size),
        "road_frac": round(road_px / float(lab.size), 6) if lab.size else 0.0,
        "road_luma_p10": pct(road_vals, 10),
        "road_luma_p50": pct(road_vals, 50),
        "road_luma_p90": pct(road_vals, 90),
        "road_near_black_frac": (
            round(float((road_vals < NEAR_BLACK_LUMA).mean()), 6)
            if road_px else None),
        "bg_luma_p10": pct(bg_vals, 10),
        "bg_luma_p50": pct(bg_vals, 50),
        "bg_luma_p90": pct(bg_vals, 90),
        "line_luma_p10": pct(line_vals, 10),
        "line_luma_p50": pct(line_vals, 50),
        "line_luma_p90": pct(line_vals, 90),
    }


def evaluate_truth_quality(metrics: dict, mode: str,
                           headlights_verified: bool) -> dict:
    reasons = []
    if mode not in ("day", "lowlight", "diagnostic"):
        raise PilotError(f"unknown quality mode: {mode!r}")
    if int(metrics.get("road_px") or 0) < ROAD_MIN_PX:
        reasons.append(f"road_px_below_{ROAD_MIN_PX}")
    rp50 = metrics.get("road_luma_p50")
    if rp50 is None or rp50 < ROAD_MIN_LUMA_P50:
        reasons.append(f"road_luma_p50_below_{ROAD_MIN_LUMA_P50:g}")
    black = metrics.get("road_near_black_frac")
    if black is None or black > ROAD_MAX_NEAR_BLACK_FRAC:
        reasons.append(f"road_near_black_frac_above_{ROAD_MAX_NEAR_BLACK_FRAC:g}")
    line_px = int(metrics.get("line_px") or 0)
    if line_px >= LINE_CHECK_MIN_PX:
        lp50 = metrics.get("line_luma_p50")
        if lp50 is None or lp50 < LINE_MIN_LUMA_P50:
            reasons.append(f"line_luma_p50_below_{LINE_MIN_LUMA_P50:g}")
        elif rp50 is not None and lp50 < rp50 + LINE_MIN_CONTRAST:
            reasons.append(f"line_contrast_below_{LINE_MIN_CONTRAST:g}")
    if mode == "lowlight":
        bp50 = metrics.get("bg_luma_p50")
        if bp50 is None or bp50 > LOWLIGHT_MAX_BG_LUMA_P50:
            reasons.append(f"bg_luma_p50_above_{LOWLIGHT_MAX_BG_LUMA_P50:g}")
        if not headlights_verified:
            reasons.append("headlights_unverified")
    return {"ok": not reasons, "reasons": reasons, "mode": mode,
            "headlights_verified": bool(headlights_verified)}


def validate_registry(registry_path: Path, expected_sha: str | None = None
                      ) -> tuple[dict, str]:
    raw = registry_path.read_bytes()
    digest = sha256_bytes(raw)
    if expected_sha and digest != expected_sha:
        raise PilotError(
            f"registry SHA mismatch: {digest} != {expected_sha}")
    blob = json.loads(raw.decode("utf-8"))
    if blob.get("schema") != "native536-p1-exclusion-registry-v1":
        raise PilotError("unexpected registry schema")
    reserved = blob.get("reserved_targets") or {}
    if reserved.get("status") != "locked":
        raise PilotError("registry reserved_targets is not locked")
    if not (reserved.get("validation") or {}).get("passed"):
        raise PilotError("registry reserved_targets validation did not pass")
    return blob, digest


def validate_plan(plan: dict, registry: dict) -> list[dict]:
    if plan.get("schema") != "native536-p1-pilot-plan-v1":
        raise PilotError("unexpected pilot plan schema")
    cells = plan.get("cells") or []
    if not cells or len(cells) > MAX_CELLS:
        raise PilotError(f"pilot cells must be 1..{MAX_CELLS}")
    targets = {t["id"]: t for t in
               (registry.get("reserved_targets") or {}).get("targets") or []}
    seen = set()
    total = 0
    out = []
    for cell in cells:
        cid = str(cell.get("cell") or "")
        if not cid or cid in seen:
            raise PilotError(f"duplicate/empty cell id: {cid!r}")
        seen.add(cid)
        tid = cell.get("registry_target_id")
        if tid not in targets:
            raise PilotError(f"{cid}: target {tid!r} not reserved in registry")
        target = targets[tid]
        if cell.get("map") != target.get("map"):
            raise PilotError(f"{cid}: map does not match reserved target")
        if rid_norm(cell.get("road_id")) != rid_norm(target.get("road_id")):
            raise PilotError(f"{cid}: road_id does not match reserved target")
        n = int(cell.get("frames") or 0)
        if n < 1 or n > MAX_FRAMES_PER_CELL:
            raise PilotError(f"{cid}: frames must be 1..{MAX_FRAMES_PER_CELL}")
        total += n
        hl = int(cell.get("headlights", 0))
        if hl not in (0, 1, 2):
            raise PilotError(f"{cid}: headlights must be 0/1/2")
        if not trod_ok(cell.get("tod")):
            raise PilotError(f"{cid}: invalid tod {cell.get('tod')!r}")
        if not str(cell.get("weather_preset") or "").strip():
            raise PilotError(f"{cid}: weather_preset is required")
        if cell.get("quality_mode") not in ("day", "lowlight", "diagnostic"):
            raise PilotError(f"{cid}: bad quality_mode")
        item = dict(cell)
        item["frames"] = n
        item["headlights"] = hl
        item["non_blocking"] = bool(cell.get("non_blocking", False))
        out.append(item)
    if total > MAX_TOTAL_FRAMES:
        raise PilotError(f"pilot total frames {total} > {MAX_TOTAL_FRAMES}")
    return out


def trod_ok(value) -> bool:
    return tod_seconds(value) is not None


def _weather_readback(conn) -> str | None:
    resp = conn.bng.control.queue_lua_command(
        "return tostring(extensions.core_weather"
        ".getCurrentWeatherPreset())", response=True)
    text = str(resp) if resp is not None else ""
    return None if text in ("", "nil") else text


def _settle_weather(conn, preset: str, deadline_s: float = 20.0,
                    poll_s: float = 0.5) -> str | None:
    deadline = time.monotonic() + deadline_s
    readback = _weather_readback(conn)
    while readback != preset and time.monotonic() < deadline:
        time.sleep(poll_s)
        readback = _weather_readback(conn)
    return readback


def apply_environment(conn, tod: str, weather_preset: str) -> dict:
    rec = {"tod_requested": tod, "weather_requested": weather_preset,
           "weather_after": None, "tod_after": None,
           "weather_matches": False, "tod_matches": None, "valid": False}
    try:
        conn.bng.env.set_weather_preset(weather_preset)
        rec["weather_after"] = _settle_weather(conn, weather_preset)
        rec["weather_matches"] = rec["weather_after"] == weather_preset
        parts = str(tod).split(":")
        hms = (f"{int(parts[0]):02d}:"
               f"{int(parts[1]) if len(parts) > 1 else 0:02d}:00")
        deadline = time.monotonic() + 10.0
        while True:
            conn.bng.env.set_tod(tod=hms)
            time.sleep(0.25)
            info = conn.bng.env.get_tod() or {}
            rec["tod_after"] = str(info.get("timeStr") or "") or None
            rec["tod_matches"] = tod_matches(tod, rec["tod_after"])
            if rec["tod_matches"] is True or time.monotonic() >= deadline:
                break
        rec["valid"] = bool(rec["weather_matches"]
                            and rec["tod_matches"] is True)
    except Exception as exc:                      # noqa: BLE001
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def read_electrics(conn, sensor) -> dict | None:
    if sensor is None:
        return None
    try:
        with conn.io_lock:
            conn.vehicle.sensors.poll()
        data = sensor.data or {}
        keys = ("headlights", "lowbeam", "highbeam", "lights",
                "engine_running", "gear", "parkingbrake")
        return {k: data.get(k) for k in keys}
    except Exception:                             # noqa: BLE001
        return None


def headlights_verified(lights: dict | None, requested: int) -> bool:
    if requested == 0:
        return True
    if not isinstance(lights, dict):
        return False
    vals = []
    for key in ("lowbeam", "lights", "headlights", "highbeam"):
        try:
            vals.append(int(lights.get(key) or 0))
        except (TypeError, ValueError):
            continue
    return any(v >= 1 for v in vals)


def _select_road_node(roadnet, target: dict):
    rid = rid_norm(target["road_id"])
    center = np.asarray(target.get("center") or [0.0, 0.0], dtype=float)
    nodes = np.asarray(roadnet.nodes, dtype=float)
    raw_rids = list(roadnet.node_roads or [])
    matches = [i for i, r in enumerate(raw_rids) if rid_norm(r) == rid]
    if not matches:
        raise PilotError(f"no roadnet nodes for reserved road {rid}")
    idx = min(matches, key=lambda i: float(np.hypot(
        nodes[i, 0] - center[0], nodes[i, 1] - center[1])))
    xy = nodes[idx]
    z = (float(roadnet.heights[idx])
         if getattr(roadnet, "heights", None) is not None else 0.0)
    heading = float(roadnet.road_heading_at(xy))
    return float(xy[0]), float(xy[1]), z, heading, int(idx)


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, blob: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(blob, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registry", type=Path,
                    default=ROOT / "logs/experiments/native536_p1/"
                                "exclusion_registry.json")
    ap.add_argument("--registry-sha256", default=None)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--map", default="italy")
    ap.add_argument("--launch", action="store_true")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--runtime", choices=("auto", "steam", "tech"),
                    default="tech")
    ap.add_argument("--warmup-s", type=float, default=3.0)
    ap.add_argument("--speed", type=float, default=8.0)
    ap.add_argument("--rate", type=float, default=4.0)
    ap.add_argument("--min-dist-m", type=float, default=8.0)
    args = ap.parse_args(argv)
    if args.out_dir.exists():
        raise SystemExit(f"[pilot] refusing to overwrite out dir: {args.out_dir}")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                             # noqa: BLE001
        pass

    from beamngpy.sensors import Camera, Electrics
    from beamng_autopilot import config
    from beamng_autopilot.connector import BeamNGConnector
    from beamng_autopilot.roadnet import RoadNetwork
    from beamng_autopilot.labeling.tech_annotation import (
        annotation_metadata, prepare_annotation_sample)
    from beamng_autopilot_tech.annotations import annotation_palette
    from beamng_autopilot_tech.providers import (
        CAMERA_POS, CAMERA_DIR, CAMERA_UP, CAMERA_FOV_DEG)
    import m5_collect_seg as native

    registry, registry_sha = validate_registry(args.registry,
                                               args.registry_sha256)
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    cells = validate_plan(plan, registry)
    targets = {t["id"]: t for t in registry["reserved_targets"]["targets"]}
    args.out_dir.mkdir(parents=True, exist_ok=False)
    for cell in cells:
        (args.out_dir / cell["cell"]).mkdir(parents=True, exist_ok=False)

    conn = BeamNGConnector(
        str(args.map), "etk800",
        port=(args.port or config.runtime_port(args.runtime)),
        home=config.runtime_home(args.runtime))
    meta = {
        "schema": SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": {"path": _rel(Path(__file__).resolve(), ROOT),
                   "sha256": sha256_file(Path(__file__).resolve())},
        "registry": {"path": _rel(args.registry.resolve(), ROOT),
                     "sha256": registry_sha},
        "plan": {"path": _rel(args.plan.resolve(), ROOT),
                 "sha256": sha256_file(args.plan.resolve())},
        "map": str(args.map), "cells": [], "frames": [],
        "annotation": None,
    }
    cam = None
    elec = None
    roadnet = None
    try:
        conn.open(launch=args.launch)
        try:
            conn.attach_vehicle(already_open=True)
        except Exception:                         # noqa: BLE001
            conn.map_name = str(args.map)
            conn.load_scenario()
            conn.step(60)
        session_map, map_source = native.session_map_name(conn.bng, "")
        if session_map != str(args.map):
            raise PilotError(
                f"session map {session_map!r} != requested {args.map!r} "
                f"({map_source})")
        try:
            with conn.io_lock:
                tech_annotations = conn.bng.get_annotations()
        except Exception:                         # noqa: BLE001
            tech_annotations = None
        palette = annotation_palette(tech_annotations)
        meta["annotation"] = annotation_metadata(tech_annotations)
        meta["palette_version"] = palette.get("version")
        meta["map_name_source"] = map_source
        roadnet = RoadNetwork()
        t0 = time.time()
        while not roadnet.ready and time.time() - t0 < 120.0:
            with conn.io_lock:
                if roadnet.build(conn.bng):
                    break
            time.sleep(1.0)
        if not roadnet.ready:
            raise PilotError(f"roadnet not ready: {roadnet.info}")
        cam = Camera("p1_pilot_cam", conn.bng, conn.vehicle,
                     requested_update_time=0.05, pos=CAMERA_POS,
                     dir=CAMERA_DIR, up=CAMERA_UP, resolution=(1076, 806),
                     field_of_view_y=CAMERA_FOV_DEG,
                     near_far_planes=(0.05, 150.0),
                     is_using_shared_memory=True, is_render_colours=True,
                     is_render_annotations=True, is_render_instance=False,
                     is_render_depth=False, is_visualised=False)
        try:
            elec = Electrics()
            conn.vehicle.attach_sensor("p1_pilot_electrics", elec)
        except Exception:                         # noqa: BLE001
            elec = None

        for cell in cells:
            target = targets[cell["registry_target_id"]]
            cell_rec = {
                "cell": cell["cell"], "asset": cell.get("asset"),
                "stratum": cell.get("stratum"),
                "registry_target_id": target["id"],
                "map": cell["map"], "road_id": rid_norm(cell["road_id"]),
                "requested": {
                    "tod": cell["tod"], "weather_preset": cell["weather_preset"],
                    "headlights": cell["headlights"],
                    "quality_mode": cell["quality_mode"],
                    "frames": cell["frames"],
                    "non_blocking": cell["non_blocking"],
                },
                "status": "started", "frames_saved": 0,
            }
            meta["cells"].append(cell_rec)
            try:
                env = apply_environment(conn, cell["tod"],
                                        cell["weather_preset"])
                cell_rec["environment"] = env
                if not env.get("valid"):
                    cell_rec["status"] = "env_invalid"
                    if not cell["non_blocking"]:
                        continue
                    continue
                try:
                    conn.vehicle.set_lights(headlights=int(cell["headlights"]))
                    lights_sent = True
                except Exception as exc:          # noqa: BLE001
                    lights_sent = False
                    cell_rec["lights_error"] = f"{type(exc).__name__}: {exc}"
                time.sleep(0.3)
                lights = read_electrics(conn, elec)
                hl_ok = bool(lights_sent and headlights_verified(
                    lights, int(cell["headlights"])))
                cell_rec["lights_sent"] = lights_sent
                cell_rec["lights_readback"] = lights
                cell_rec["headlights_verified"] = hl_ok
                if int(cell["headlights"]) >= 1 and not hl_ok:
                    cell_rec["status"] = "headlights_unverified"
                    continue

                x, y, z, heading, node_idx = _select_road_node(roadnet, target)
                cell_rec["start_node_index"] = node_idx
                native._teleport_to(conn, (x, y, z), heading,
                                    no_step=False)
                with conn.io_lock:
                    try:
                        conn.vehicle.ai.set_mode("span")
                        conn.vehicle.ai.set_speed(args.speed, mode="limit")
                        lane = getattr(conn.vehicle.ai, "drive_in_lane", None)
                        if callable(lane):
                            lane(True)
                        cell_rec["drive_in_lane"] = callable(lane)
                    except Exception as exc:      # noqa: BLE001
                        cell_rec["ai_error"] = f"{type(exc).__name__}: {exc}"
                if args.warmup_s > 0:
                    w_s, w_m = native._warmup(conn, args.warmup_s, False)
                    cell_rec["warmup_s"] = round(w_s, 3)
                    cell_rec["warmup_moved_m"] = round(w_m, 2)
                probe = native._pose_probe(conn, cam, palette, False,
                                           allow_no_line=True)
                cell_rec["pose_probe"] = probe
                if not probe.get("ok"):
                    cell_rec["status"] = "pose_probe_failed"
                    continue

                saved = 0
                attempts = 0
                last_xy = None
                max_attempts = max(4, cell["frames"] * 6)
                while saved < cell["frames"] and attempts < max_attempts:
                    attempts += 1
                    conn.step(10)
                    st = conn.get_state()
                    xy = np.asarray(st.pos[:2], dtype=float)
                    if not native._moved_far_enough(last_xy, xy,
                                                    args.min_dist_m):
                        time.sleep(0.1)
                        continue
                    with conn.io_lock:
                        data = cam.poll()
                    sample, audit = prepare_annotation_sample(
                        data.get("colour"), data.get("annotation"),
                        width=W, height=H, palette=palette)
                    metrics = brightness_metrics(sample["colour"],
                                                 sample["label"])
                    live_rid = native._road_id_at(roadnet, xy)
                    route_ok = rid_norm(live_rid) == rid_norm(cell["road_id"])
                    quality = evaluate_truth_quality(
                        metrics, cell["quality_mode"], hl_ok)
                    if not route_ok:
                        quality["ok"] = False
                        quality["reasons"].append("route_road_id_mismatch")
                    frame_i = saved
                    fpath = args.out_dir / cell["cell"] / (
                        f"frame_{frame_i:05d}.npz")
                    np.savez_compressed(fpath, **sample)
                    frame_rec = {
                        "cell": cell["cell"], "i": frame_i,
                        "path": _rel(fpath, args.out_dir),
                        "pos": [round(float(v), 2) for v in st.pos],
                        "heading": round(float(st.heading), 4),
                        "t_wall": round(float(time.time()), 3),
                        "road_id_live": rid_norm(live_rid),
                        "road_id_target": rid_norm(cell["road_id"]),
                        "route_road_id_ok": bool(route_ok),
                        "brightness": metrics,
                        "truth_quality": quality,
                        "eligible": bool(quality["ok"] and route_ok),
                        **audit,
                    }
                    meta["frames"].append(frame_rec)
                    cell_rec["frames_saved"] += 1
                    saved += 1
                    last_xy = xy
                    rem = 1.0 / args.rate - 0.0
                    if rem > 0:
                        time.sleep(rem)
                cell_rec["attempts"] = attempts
                cell_rec["status"] = (
                    "collected" if saved == cell["frames"]
                    else f"partial_{saved}_of_{cell['frames']}")
            except PilotError as exc:
                cell_rec["status"] = "pilot_error"
                cell_rec["error"] = str(exc)
            except Exception as exc:              # noqa: BLE001
                cell_rec["status"] = "runtime_error"
                cell_rec["error"] = f"{type(exc).__name__}: {exc}"
            _write_json(args.out_dir / "meta.json", meta)
    finally:
        try:
            if conn is not None and getattr(conn, "vehicle", None) is not None:
                with conn.io_lock:
                    try:
                        conn.vehicle.ai.set_mode("disabled")
                    except Exception:             # noqa: BLE001
                        pass
                if elec is not None:
                    try:
                        conn.vehicle.detach_sensor("p1_pilot_electrics")
                    except Exception:             # noqa: BLE001
                        pass
        finally:
            try:
                if cam is not None:
                    with conn.io_lock:
                        cam.remove()
            finally:
                try:
                    conn.close()
                finally:
                    _write_json(args.out_dir / "meta.json", meta)
    print(f"[pilot] wrote {args.out_dir} frames={len(meta['frames'])} "
          f"cells={len(meta['cells'])}")
    for rec in meta["cells"]:
        print(f"[pilot] {rec['cell']}: {rec['status']} "
              f"saved={rec['frames_saved']} "
              f"env={'OK' if (rec.get('environment') or {}).get('valid') else 'FAIL'} "
              f"headlights={rec.get('headlights_verified')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
