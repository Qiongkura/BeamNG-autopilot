"""Guarded P1 pilot collector v2.

Versioned successor to the frozen Pilot-1 collector.  It reuses the same
frozen brightness/truth-quality thresholds and environment helpers from
``m5_native536_p1_pilot_collect.py`` while adding the Pilot-1 review fixes:
locked start node/direction from the prescreened registry, explicit parking
brake release, a hard warmup movement gate (no stationary frame 0), a second
electrics readback while driving, and measured off/on headlight effect for
lowlight cells.  Small-batch caps remain <=8 cells, <=8 frames/cell, <=64.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import m5_native536_p1_pilot_collect as v1

W, H = v1.W, v1.H
SCHEMA = "native536-p1-pilot-collect-v2"
MAX_CELLS = v1.MAX_CELLS
MAX_FRAMES_PER_CELL = v1.MAX_FRAMES_PER_CELL
MAX_TOTAL_FRAMES = v1.MAX_TOTAL_FRAMES
MIN_WARMUP_MOVED_M = 5.0
HEADLIGHT_MIN_ROAD_LUMA_DELTA = 2.0
PilotError = v1.PilotError
brightness_metrics = v1.brightness_metrics
evaluate_truth_quality = v1.evaluate_truth_quality
apply_environment = v1.apply_environment
read_electrics = v1.read_electrics
headlights_verified = v1.headlights_verified
sha256_file = v1.sha256_file
sha256_bytes = v1.sha256_bytes
rid_norm = v1.rid_norm
tod_seconds = v1.tod_seconds
tod_matches = v1.tod_matches


def validate_registry_v2(registry_path: Path,
                         expected_sha: str | None = None
                         ) -> tuple[dict, str]:
    raw = registry_path.read_bytes()
    digest = sha256_bytes(raw)
    if expected_sha and digest != expected_sha:
        raise PilotError(
            f"registry SHA mismatch: {digest} != {expected_sha}")
    blob = json.loads(raw.decode("utf-8"))
    if blob.get("schema") not in (
            "native536-p1-exclusion-registry-v1",
            "native536-p1-exclusion-registry-v2"):
        raise PilotError("unexpected registry schema")
    reserved = blob.get("reserved_targets") or {}
    if reserved.get("status") != "locked":
        raise PilotError("registry reserved_targets is not locked")
    if not (reserved.get("validation") or {}).get("passed"):
        raise PilotError("registry reserved_targets validation did not pass")
    return blob, digest


def validate_plan_v2(plan: dict, registry: dict) -> list[dict]:
    if plan.get("schema") != "native536-p1-pilot-plan-v2":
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
        if not tod_seconds(cell.get("tod")):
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


def _same_road_indices(roadnet, rid: str) -> list[int]:
    rid = rid_norm(rid)
    return [i for i, r in enumerate(roadnet.node_roads or [])
            if rid_norm(r) == rid]


def select_start_node(roadnet, target: dict) -> dict:
    """Return locked start pose plus movement direction on target road."""
    rid = rid_norm(target["road_id"])
    matches = _same_road_indices(roadnet, rid)
    if not matches:
        raise PilotError(f"no roadnet nodes for reserved road {rid}")
    nodes = np.asarray(roadnet.nodes, dtype=float)
    heights = (np.asarray(roadnet.heights, dtype=float)
               if getattr(roadnet, "heights", None) is not None else None)
    idx = target.get("start_node_index")
    direction = int(target.get("start_direction") or 1)
    if direction not in (1, -1):
        raise PilotError(f"bad start_direction {direction}")
    if idx is None or int(idx) not in matches:
        center = np.asarray(target.get("center") or [0.0, 0.0], dtype=float)
        idx = int(min(matches, key=lambda i: float(np.hypot(
            nodes[i, 0] - center[0], nodes[i, 1] - center[1]))))
        # choose heading from roadnet helper when no locked start is given
        heading = float(roadnet.road_heading_at(nodes[idx]))
        return {"node_index": int(idx), "direction": direction,
                "x": float(nodes[idx, 0]), "y": float(nodes[idx, 1]),
                "z": float(heights[idx]) if heights is not None else 0.0,
                "heading": heading}
    idx = int(idx)
    nbr = idx + direction
    if nbr not in matches:
        # fall back to the nearest neighbour on the same road
        cands = [i for i in matches if i != idx]
        if not cands:
            raise PilotError(f"road {rid} has no neighbour for start {idx}")
        nbr = min(cands, key=lambda i: float(np.linalg.norm(
            nodes[i] - nodes[idx])))
    d = nodes[nbr] - nodes[idx]
    if float(np.linalg.norm(d)) <= 1e-9:
        raise PilotError(f"degenerate start edge at node {idx}")
    heading = float(np.arctan2(d[1], d[0]))
    return {"node_index": idx, "direction": direction,
            "x": float(nodes[idx, 0]), "y": float(nodes[idx, 1]),
            "z": float(heights[idx]) if heights is not None else 0.0,
            "heading": heading}


def driving_state_issues(lights: dict | None, warmup_moved_m: float | None,
                         requested_headlights: int,
                         min_moved: float = MIN_WARMUP_MOVED_M) -> list[str]:
    issues = []
    if warmup_moved_m is None or float(warmup_moved_m) < float(min_moved):
        issues.append(f"warmup_moved_below_{float(min_moved):g}")
    if not isinstance(lights, dict):
        issues.append("electrics_missing")
        return issues
    if int(requested_headlights) >= 1 and not headlights_verified(
            lights, int(requested_headlights)):
        issues.append("headlights_unverified_driving")
    pb = lights.get("parkingbrake")
    try:
        if pb is None or float(pb) > 0.5:
            issues.append("parkingbrake_still_on")
    except (TypeError, ValueError):
        issues.append("parkingbrake_unreadable")
    gear = lights.get("gear")
    if gear is not None:
        g = str(gear).strip().upper()
        if g in ("", "N", "P", "R"):
            issues.append(f"gear_not_in_drive:{g or 'empty'}")
    return issues


def evaluate_headlight_effect(off_metrics: dict,
                              on_metrics: dict) -> dict:
    off50 = off_metrics.get("road_luma_p50")
    on50 = on_metrics.get("road_luma_p50")
    off_bg = off_metrics.get("bg_luma_p50")
    on_bg = on_metrics.get("bg_luma_p50")
    delta = (round(float(on50) - float(off50), 3)
             if on50 is not None and off50 is not None else None)
    delta_bg = (round(float(on_bg) - float(off_bg), 3)
                if on_bg is not None and off_bg is not None else None)
    ok = (delta is not None
          and delta >= HEADLIGHT_MIN_ROAD_LUMA_DELTA
          and int(on_metrics.get("road_px") or 0) > 0
          and int(off_metrics.get("road_px") or 0) > 0)
    return {
        "ok": bool(ok),
        "road_luma_p50_delta": delta,
        "bg_luma_p50_delta": delta_bg,
        "min_road_delta": HEADLIGHT_MIN_ROAD_LUMA_DELTA,
        "off": off_metrics,
        "on": on_metrics,
    }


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


def _capture_metrics(conn, cam, palette):
    from beamng_autopilot.labeling.tech_annotation import (
        prepare_annotation_sample)
    with conn.io_lock:
        data = cam.poll()
    sample, _audit = prepare_annotation_sample(
        data.get("colour"), data.get("annotation"),
        width=W, height=H, palette=palette)
    return sample, brightness_metrics(sample["colour"], sample["label"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registry", type=Path,
                    default=ROOT / "logs/experiments/native536_p1/"
                                "exclusion_registry_v2.json")
    ap.add_argument("--registry-sha256", default=None)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--map", default=None)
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
        raise SystemExit(f"[pilot2] refusing to overwrite out dir: {args.out_dir}")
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

    registry, registry_sha = validate_registry_v2(args.registry,
                                                  args.registry_sha256)
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    cells = validate_plan_v2(plan, registry)
    targets = {t["id"]: t for t in registry["reserved_targets"]["targets"]}
    maps = {c["map"] for c in cells}
    if len(maps) != 1:
        raise SystemExit(f"[pilot2] one map per run required, got {sorted(maps)}")
    map_name = str(args.map or next(iter(maps)))
    if map_name not in maps:
        raise SystemExit(f"[pilot2] --map {map_name!r} not in plan maps {maps}")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    for cell in cells:
        (args.out_dir / cell["cell"]).mkdir(parents=True, exist_ok=False)

    conn = BeamNGConnector(
        map_name, "etk800",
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
        "map": map_name, "cells": [], "frames": [], "annotation": None,
    }
    cam = None
    elec = None
    try:
        conn.open(launch=args.launch)
        try:
            conn.attach_vehicle(already_open=True)
        except Exception:                         # noqa: BLE001
            conn.map_name = map_name
            conn.load_scenario()
            conn.step(60)
        session_map, map_source = native.session_map_name(conn.bng, "")
        if session_map != map_name:
            raise PilotError(
                f"session map {session_map!r} != requested {map_name!r} "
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
        cam = Camera("p1_pilot2_cam", conn.bng, conn.vehicle,
                     requested_update_time=0.05, pos=CAMERA_POS,
                     dir=CAMERA_DIR, up=CAMERA_UP, resolution=(1076, 806),
                     field_of_view_y=CAMERA_FOV_DEG,
                     near_far_planes=(0.05, 150.0),
                     is_using_shared_memory=True, is_render_colours=True,
                     is_render_annotations=True, is_render_instance=False,
                     is_render_depth=False, is_visualised=False)
        try:
            elec = Electrics()
            conn.vehicle.attach_sensor("p1_pilot2_electrics", elec)
        except Exception:                         # noqa: BLE001
            elec = None

        for cell in cells:
            cell_rec = {
                "cell": cell["cell"], "asset": cell.get("asset"),
                "stratum": cell.get("stratum"),
                "registry_target_id": cell["registry_target_id"],
                "map": cell["map"],
                "road_id": rid_norm(cell["road_id"]),
                "requested": {
                    "tod": cell["tod"],
                    "weather_preset": cell["weather_preset"],
                    "headlights": cell["headlights"],
                    "quality_mode": cell["quality_mode"],
                    "frames": cell["frames"],
                    "non_blocking": cell["non_blocking"],
                },
                "status": "started", "frames_saved": 0,
            }
            meta["cells"].append(cell_rec)
            try:
                if cell["map"] != map_name:
                    raise PilotError(
                        f"cell map {cell['map']!r} != session map {map_name!r}")
                target = targets[cell["registry_target_id"]]
                # Always stop AI and clear the lane flag before changing
                # environment / teleporting for this cell.
                with conn.io_lock:
                    try:
                        conn.vehicle.ai.set_mode("disabled")
                    except Exception:             # noqa: BLE001
                        pass
                    try:
                        lane = getattr(conn.vehicle.ai, "drive_in_lane", None)
                        if callable(lane):
                            lane(False)
                    except Exception:             # noqa: BLE001
                        pass
                env = apply_environment(conn, cell["tod"],
                                        cell["weather_preset"])
                cell_rec["environment"] = env
                if not env.get("valid"):
                    cell_rec["status"] = "env_invalid"
                    continue
                start = select_start_node(roadnet, target)
                cell_rec["start_node_index"] = start["node_index"]
                cell_rec["start_direction"] = start["direction"]
                cell_rec["start_heading"] = round(start["heading"], 6)
                # lights off, teleport, then measure off/on headlight effect
                try:
                    conn.vehicle.set_lights(headlights=0)
                    lights_sent = True
                except Exception as exc:          # noqa: BLE001
                    lights_sent = False
                    cell_rec["lights_error"] = f"{type(exc).__name__}: {exc}"
                cell_rec["lights_sent"] = lights_sent
                # Hold the car on both brakes while teleporting and capturing
                # stationary headlight evidence; release explicitly only
                # right before the AI drive.
                try:
                    conn.control(throttle=0.0, steering=0.0, brake=1.0,
                                 parkingbrake=1.0)
                    cell_rec["stationary_brake"] = {"sent": True, "error": None}
                except Exception as exc:          # noqa: BLE001
                    cell_rec["stationary_brake"] = {
                        "sent": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    cell_rec["status"] = "brake_setup_failed"
                    continue
                native._teleport_to(
                    conn, (start["x"], start["y"], start["z"]),
                    start["heading"], no_step=False)
                # Re-apply brakes after teleport (teleport may clear controls)
                # and settle on the slope before static headlight captures.
                conn.control(throttle=0.0, steering=0.0, brake=1.0,
                             parkingbrake=1.0)
                conn.step(10)
                if cell["quality_mode"] == "lowlight" and cell["headlights"] >= 1:
                    try:
                        time.sleep(0.3)
                        off_sample, off_metrics = _capture_metrics(
                            conn, cam, palette)
                        conn.vehicle.set_lights(
                            headlights=int(cell["headlights"]))
                        # set_lights sends a control packet that clears the
                        # brake inputs; re-assert both brakes so the car
                        # cannot roll on a slope during the static captures.
                        conn.control(throttle=0.0, steering=0.0, brake=1.0,
                                     parkingbrake=1.0)
                        time.sleep(0.5)
                        on_sample, on_metrics = _capture_metrics(
                            conn, cam, palette)
                        ev_dir = args.out_dir / "evidence" / cell["cell"]
                        ev_dir.mkdir(parents=True, exist_ok=True)
                        off_path = ev_dir / "headlight_off.npz"
                        on_path = ev_dir / "headlight_on.npz"
                        np.savez_compressed(off_path, **off_sample)
                        np.savez_compressed(on_path, **on_sample)
                        effect = evaluate_headlight_effect(off_metrics,
                                                           on_metrics)
                        effect["evidence"] = {
                            "off": {"path": _rel(off_path, args.out_dir),
                                    "sha256": sha256_file(off_path)},
                            "on": {"path": _rel(on_path, args.out_dir),
                                   "sha256": sha256_file(on_path)},
                        }
                        cell_rec["headlight_effect"] = effect
                        if not effect["ok"]:
                            cell_rec["status"] = "headlight_effect_failed"
                            continue
                    except Exception as exc:      # noqa: BLE001
                        cell_rec["status"] = "headlight_effect_error"
                        cell_rec["error"] = f"{type(exc).__name__}: {exc}"
                        continue
                else:
                    try:
                        conn.vehicle.set_lights(
                            headlights=int(cell["headlights"]))
                    except Exception as exc:      # noqa: BLE001
                        cell_rec["lights_error"] = (
                            f"{type(exc).__name__}: {exc}")
                    try:
                        conn.control(throttle=0.0, steering=0.0, brake=1.0,
                                     parkingbrake=1.0)
                    except Exception:             # noqa: BLE001
                        pass
                time.sleep(0.3)
                lights_initial = read_electrics(conn, elec)
                cell_rec["lights_readback"] = lights_initial
                # Configure the AI while the brakes still hold, then release
                # the brakes immediately before warmup so the vehicle cannot
                # roll backward on a slope during the AI setup round trip.
                ai_error = None
                try:
                    with conn.io_lock:
                        # Keep drive_in_lane OFF before entering span mode.
                        # The AI builds edgeDict on the first span update
                        # frame; enabling lane mode on maps without directed
                        # legal-lane data yields an empty edgeDict and the AI
                        # disables itself ("No available target"), leaving
                        # gear N.  With lane mode off, edgeDict is
                        # bidirectional and spanMap follows the forward road
                        # graph from the vehicle heading (penalizing the node
                        # behind it).
                        lane = getattr(conn.vehicle.ai, "drive_in_lane", None)
                        if callable(lane):
                            lane(False)
                        conn.vehicle.ai.set_speed(args.speed, mode="limit")
                        conn.vehicle.ai.set_mode("span")
                        cell_rec["drive_in_lane"] = False
                except Exception as exc:          # noqa: BLE001
                    ai_error = f"{type(exc).__name__}: {exc}"
                    cell_rec["ai_error"] = ai_error
                if ai_error is not None:
                    cell_rec["status"] = "ai_setup_failed"
                    continue
                pb_error = None
                try:
                    conn.control(throttle=0.0, steering=0.0, brake=0.0,
                                 parkingbrake=0.0)
                except Exception as exc:          # noqa: BLE001
                    pb_error = f"{type(exc).__name__}: {exc}"
                cell_rec["parkingbrake_release"] = {
                    "sent": pb_error is None, "error": pb_error}
                if pb_error is not None:
                    cell_rec["status"] = "ai_setup_failed"
                    continue
                st_before = conn.get_state()
                warm_sh, warm_moved = native._warmup(
                    conn, args.warmup_s, False)
                cell_rec["warmup_s"] = round(warm_sh, 3)
                cell_rec["warmup_moved_m"] = round(warm_moved, 2)
                st_after = conn.get_state()
                lights_driving = read_electrics(conn, elec)
                cell_rec["lights_readback_driving"] = lights_driving
                issues = driving_state_issues(
                    lights_driving, warm_moved, int(cell["headlights"]))
                cell_rec["driving_state_issues"] = issues
                cell_rec["driving_state"] = {
                    "pos_before": [round(float(v), 2)
                                   for v in st_before.pos],
                    "pos_after_warmup": [round(float(v), 2)
                                         for v in st_after.pos],
                    "gear": (lights_driving or {}).get("gear"),
                    "parkingbrake": (lights_driving or {}).get("parkingbrake"),
                }
                if issues:
                    if any(i.startswith("warmup_moved") for i in issues):
                        cell_rec["status"] = "ai_stalled"
                    elif "headlights_unverified_driving" in issues:
                        cell_rec["status"] = "headlights_unverified"
                    else:
                        cell_rec["status"] = "driving_state_invalid"
                    continue
                if int(cell["headlights"]) >= 1 and not headlights_verified(
                        lights_driving, int(cell["headlights"])):
                    cell_rec["status"] = "headlights_unverified"
                    continue
                probe = native._pose_probe(conn, cam, palette, False,
                                           allow_no_line=True)
                cell_rec["pose_probe"] = probe
                if not probe.get("ok"):
                    cell_rec["status"] = "pose_probe_failed"
                    continue
                saved = 0
                attempts = 0
                last_xy = np.asarray(st_after.pos[:2], dtype=float)
                max_attempts = max(4, cell["frames"] * 6)
                hl_ok = headlights_verified(lights_driving,
                                            int(cell["headlights"]))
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
                    rem = 1.0 / args.rate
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
                    try:
                        lane = getattr(conn.vehicle.ai, "drive_in_lane", None)
                        if callable(lane):
                            lane(False)
                    except Exception:             # noqa: BLE001
                        pass
                if elec is not None:
                    try:
                        conn.vehicle.detach_sensor("p1_pilot2_electrics")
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
    print(f"[pilot2] wrote {args.out_dir} frames={len(meta['frames'])} "
          f"cells={len(meta['cells'])}")
    for rec in meta["cells"]:
        print(f"[pilot2] {rec['cell']}: {rec['status']} "
              f"saved={rec['frames_saved']} "
              f"env={'OK' if (rec.get('environment') or {}).get('valid') else 'FAIL'} "
              f"warmup={rec.get('warmup_moved_m')} "
              f"lights={rec.get('headlights_verified')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
