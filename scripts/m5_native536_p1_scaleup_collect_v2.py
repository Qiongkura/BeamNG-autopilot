"""Guardrails-v2 P1 scaleup collector (frozen v1 script remains untouched).

Versioned successor to the frozen scaleup collector.  Every frame is judged
by ``m5_native536_p1_guardrails_v2``:

* ``drive_in_lane=false`` routes require per-frame ``line_px_lower == 0``;
* any frame with ``line_px_lower > 0`` gets the ``center_straddle_frac <=
  0.25`` gate even below 300 total line pixels;
* single-centerline wrong-way gate (``line_px_left == 0`` and
  ``line_lower_x_median > 0.58``);
* half-road ``ROAD=0`` truncation diagnostic is recorded for every frame.

It preserves every Pilot-4 guard by reusing the frozen ``v1``/``v2`` helper
implementations (environment readback, light verification, stationary
headlight evidence, locked start pose, warmup movement, driving-state checks,
pose probe, truth quality and route road_id checks) while lifting only the
pilot batch caps:

* ``MAX_FRAMES_PER_CELL = 120`` (pilot v2 was 8);
* ``MAX_TOTAL_FRAMES = 400`` per run (pilot v2 was 64);
* ``MAX_CELLS = 32`` sequential cells per map run;
* cells may lock an explicit start node on their reserved target road
  (``start_node_index``/``start_direction`` in the frozen plan) to support
  multi-segment/multi-start collection;
* pose dedup uses the frozen scaleup rule: a candidate frame is skipped only
  when it is within ``min_dist_m`` (default 0.5 m) AND within
  ``min_heading_deg`` (default 2 deg) of the last kept frame.

The plan is fail-closed validated against a locked registry target:
map/road_id must match, ``drive_in_lane`` must equal the prescreen contract,
and blocking cells must additionally match the target prescreen
tod/weather/headlights/quality_mode.  Non-blocking diagnostic cells may vary
those conditions but remain bound to the same road and lane contract.

No repository/frozen artifact is modified by collection; every output goes
to a brand-new directory.
"""
from __future__ import annotations

import argparse
import json
import math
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

W, H = v2.W, v2.H
PLAN_SCHEMA = "native536-p1-scaleup-plan-v2"
META_SCHEMA = "native536-p1-scaleup-collect-v2"
MAX_CELLS = 32
MAX_FRAMES_PER_CELL = 120
MAX_TOTAL_FRAMES = 400
MIN_WARMUP_MOVED_M = v2.MIN_WARMUP_MOVED_M
DEFAULT_MIN_DIST_M = 0.5
DEFAULT_MIN_HEADING_DEG = 2.0

PilotError = v2.PilotError
apply_environment = v2.apply_environment
read_electrics = v2.read_electrics
sha256_file = v2.sha256_file
sha256_bytes = v2.sha256_bytes
rid_norm = v2.rid_norm
tod_seconds = v2.tod_seconds
brightness_metrics = v2.brightness_metrics
driving_state_issues = v2.driving_state_issues
evaluate_headlight_effect = v2.evaluate_headlight_effect
record_headlights_verified = v2.record_headlights_verified
_write_json = v2._write_json
_rel = v2._rel


def evaluate_truth_quality(metrics: dict, mode: str,
                           headlights_verified: bool, *,
                           drive_in_lane: bool) -> dict:
    """Per-frame truth-quality gate with guardrails-v2 hard gates."""
    return guardrails.evaluate_frame_guardrails(
        metrics, mode, headlights_verified,
        drive_in_lane=bool(drive_in_lane))


def _pose_probe(conn, cam, palette, allow_no_line: bool,
                drive_in_lane: bool) -> dict:
    """Guarded post-warmup single-frame lane-pose probe."""
    from beamng_autopilot.labeling.tech_annotation import (
        prepare_annotation_sample)
    conn.step(10)
    try:
        with conn.io_lock:
            data = cam.poll()
        sample, _audit = prepare_annotation_sample(
            data.get("colour"), data.get("annotation"),
            width=W, height=H, palette=palette)
        metrics = brightness_metrics(sample["colour"], sample["label"])
    except Exception as exc:                         # noqa: BLE001
        return {
            "ok": False, "reasons": [f"probe_poll_failed:{type(exc).__name__}"],
            "drive_in_lane": bool(drive_in_lane), "road_frac": 0.0,
            "line_px": 0, "line_px_all": 0, "line_x": None,
            "line_px_left": 0, "line_px_lower": 0,
            "line_left_x_median": None, "line_lower_x_median": None,
            "center_straddle_frac": 0.0, "line_lower_x_hist10": [0.0] * 10,
            "guardrails_version": guardrails.SCHEMA,
        }
    gate = guardrails.evaluate_line_pose_guardrails(
        metrics, bool(drive_in_lane),
        allow_no_line=bool(allow_no_line))
    gate.update({
        "line_px": gate["line_px_left"],
        "line_px_all": gate["line_px_lower"],
        "line_x": gate["line_left_x_median"],
    })
    return gate


def _validate_positive(value, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise PilotError(f"{name} must be numeric")
    if not math.isfinite(out) or out <= 0.0:
        raise PilotError(f"{name} must be positive finite, got {value!r}")
    return out


def heading_delta_deg(a, b) -> float:
    """Absolute shortest angular difference in degrees on the unit circle."""
    try:
        aa = float(a)
        bb = float(b)
    except (TypeError, ValueError):
        raise PilotError("heading must be numeric")
    if not (math.isfinite(aa) and math.isfinite(bb)):
        raise PilotError("heading must be finite")
    d = (aa - bb + math.pi) % (2.0 * math.pi) - math.pi
    return abs(math.degrees(d))


def pose_is_duplicate(last_pos, last_heading, pos, heading,
                      min_dist_m: float = DEFAULT_MIN_DIST_M,
                      min_heading_deg: float = DEFAULT_MIN_HEADING_DEG
                      ) -> bool:
    """Scaleup pose dedup: duplicate iff close in position AND heading."""
    min_dist = _validate_positive(min_dist_m, "min_dist_m")
    min_head = _validate_positive(min_heading_deg, "min_heading_deg")
    if last_pos is None or last_heading is None:
        return False
    try:
        p = np.asarray(pos, dtype=float).reshape(-1)
        q = np.asarray(last_pos, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        raise PilotError("pose position must be numeric")
    if len(p) < 2 or len(q) < 2 or not (
            np.all(np.isfinite(p[:2])) and np.all(np.isfinite(q[:2]))):
        raise PilotError("pose position must contain finite x/y")
    dist = float(np.hypot(*(p[:2] - q[:2])))
    return bool(dist < min_dist
                and heading_delta_deg(heading, last_heading) < min_head)


def validate_registry_v2(registry_path: Path,
                         expected_sha: str | None = None
                         ) -> tuple[dict, str]:
    return v2.validate_registry_v2(registry_path, expected_sha)


def _target_contract_issues(cell: dict, target: dict) -> list[str]:
    prescreen = target.get("prescreen")
    if not isinstance(prescreen, dict):
        return ["target_missing_prescreen_contract"]
    out = []
    for key in ("tod", "weather_preset", "headlights", "quality_mode",
                "drive_in_lane"):
        if key not in prescreen:
            out.append(f"prescreen_missing_{key}")
    if out:
        return out
    if bool(cell["drive_in_lane"]) != bool(prescreen["drive_in_lane"]):
        out.append(
            f"drive_in_lane {cell['drive_in_lane']} != target contract "
            f"{bool(prescreen['drive_in_lane'])}")
    if not cell["non_blocking"]:
        if int(cell["headlights"]) != int(prescreen["headlights"]):
            out.append(
                f"blocking headlights {cell['headlights']} != prescreen "
                f"{int(prescreen['headlights'])}")
        if cell["quality_mode"] != prescreen["quality_mode"]:
            out.append(
                f"blocking quality_mode {cell['quality_mode']!r} != "
                f"prescreen {prescreen['quality_mode']!r}")
        cell_tod = tod_seconds(cell["tod"])
        req_tod = tod_seconds(prescreen["tod"])
        if cell_tod is None or req_tod is None or cell_tod != req_tod:
            out.append(
                f"blocking tod {cell['tod']!r} != prescreen "
                f"{prescreen['tod']!r}")
        if cell["weather_preset"] != str(prescreen["weather_preset"]):
            out.append(
                f"blocking weather_preset {cell['weather_preset']!r} != "
                f"prescreen {prescreen['weather_preset']!r}")
    return out


def validate_plan_scaleup(plan: dict, registry: dict,
                          registry_sha: str | None = None
                          ) -> list[dict]:
    if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA:
        raise PilotError("unexpected scaleup plan schema")
    if registry_sha is not None:
        plan_reg = plan.get("registry") or {}
        if not isinstance(plan_reg, dict) or \
                str(plan_reg.get("sha256") or "") != str(registry_sha):
            raise PilotError("plan registry SHA mismatch")
    cells = plan.get("cells") or []
    if not isinstance(cells, list) or not cells:
        raise PilotError(f"scaleup cells must be 1..{MAX_CELLS}")
    if len(cells) > MAX_CELLS:
        raise PilotError(f"scaleup cells > {MAX_CELLS}")
    targets = {t["id"]: t for t in
               (registry.get("reserved_targets") or {}).get("targets") or []}
    seen = set()
    total = 0
    maps = set()
    out = []
    for cell in cells:
        if not isinstance(cell, dict):
            raise PilotError("scaleup cell must be an object")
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
        try:
            n = int(cell.get("frames") or 0)
        except (TypeError, ValueError):
            raise PilotError(f"{cid}: invalid frames")
        if n < 1 or n > MAX_FRAMES_PER_CELL:
            raise PilotError(
                f"{cid}: frames must be 1..{MAX_FRAMES_PER_CELL}")
        total += n
        try:
            hl = int(cell.get("headlights", 0))
        except (TypeError, ValueError):
            raise PilotError(f"{cid}: invalid headlights")
        if hl not in (0, 1, 2):
            raise PilotError(f"{cid}: headlights must be 0/1/2")
        if tod_seconds(cell.get("tod")) is None:
            raise PilotError(f"{cid}: invalid tod {cell.get('tod')!r}")
        weather = str(cell.get("weather_preset") or "").strip()
        if not weather:
            raise PilotError(f"{cid}: weather_preset is required")
        if cell.get("quality_mode") not in ("day", "lowlight", "diagnostic"):
            raise PilotError(f"{cid}: bad quality_mode")
        if not isinstance(cell.get("drive_in_lane"), bool):
            raise PilotError(
                f"{cid}: explicit boolean drive_in_lane is required")
        if "non_blocking" in cell and not isinstance(
                cell["non_blocking"], bool):
            raise PilotError(f"{cid}: non_blocking must be boolean")
        item = dict(cell)
        item["frames"] = n
        item["headlights"] = hl
        item["weather_preset"] = weather
        item["drive_in_lane"] = bool(cell["drive_in_lane"])
        item["non_blocking"] = bool(cell.get("non_blocking", False))
        has_start = "start_node_index" in cell or \
            "start_direction" in cell
        if has_start:
            if "start_node_index" not in cell or \
                    "start_direction" not in cell:
                raise PilotError(
                    f"{cid}: start override requires both start_node_index "
                    "and start_direction")
            idx = cell["start_node_index"]
            direction = cell["start_direction"]
            if isinstance(idx, bool) or isinstance(direction, bool):
                raise PilotError(f"{cid}: start override must be integer")
            try:
                idx = int(idx)
                direction = int(direction)
            except (TypeError, ValueError):
                raise PilotError(f"{cid}: invalid start override")
            if direction not in (1, -1):
                raise PilotError(f"{cid}: start_direction must be +1/-1")
            item["start_node_index"] = idx
            item["start_direction"] = direction
        contract_issues = _target_contract_issues(item, target)
        if contract_issues:
            raise PilotError(
                f"{cid}: target contract mismatch: " +
                "; ".join(contract_issues))
        maps.add(str(item["map"]))
        out.append(item)
    if total > MAX_TOTAL_FRAMES:
        raise PilotError(
            f"scaleup total frames {total} > {MAX_TOTAL_FRAMES}")
    if len(maps) != 1:
        raise PilotError(f"scaleup plan must target one map, got {sorted(maps)}")
    if plan.get("map") is not None and str(plan["map"]) not in maps:
        raise PilotError("plan map does not match cell maps")
    return out


def select_cell_start(roadnet, target: dict, cell: dict) -> dict:
    """Return locked start, or validated cell start override on target road."""
    if "start_node_index" not in cell:
        out = v2.select_start_node(roadnet, target)
        out["start_source"] = "registry_target"
        out["start_override"] = False
        return out
    rid = rid_norm(target["road_id"])
    matches = v2._same_road_indices(roadnet, rid)
    if not matches:
        raise PilotError(f"no roadnet nodes for reserved road {rid}")
    idx = int(cell["start_node_index"])
    direction = int(cell["start_direction"])
    if direction not in (1, -1):
        raise PilotError(f"bad start_direction {direction}")
    if idx not in matches:
        raise PilotError(
            f"start override node {idx} is not on reserved road {rid}")
    nodes = np.asarray(roadnet.nodes, dtype=float)
    if idx < 0 or idx >= len(nodes):
        raise PilotError(f"start override node out of range: {idx}")
    nbr = idx + direction
    if nbr not in matches:
        cands = [i for i in matches if i != idx]
        if not cands:
            raise PilotError(f"road {rid} has no neighbour for start {idx}")
        nbr = min(cands, key=lambda i: float(np.linalg.norm(
            nodes[i] - nodes[idx])))
    d = nodes[nbr] - nodes[idx]
    if float(np.linalg.norm(d)) <= 1e-9:
        raise PilotError(f"degenerate start edge at node {idx}")
    heights = (np.asarray(roadnet.heights, dtype=float)
               if getattr(roadnet, "heights", None) is not None else None)
    z = (float(heights[idx])
         if heights is not None and idx < len(heights) else 0.0)
    return {
        "node_index": idx,
        "direction": direction,
        "x": float(nodes[idx, 0]),
        "y": float(nodes[idx, 1]),
        "z": z,
        "heading": float(math.atan2(d[1], d[0])),
        "start_source": "cell_override",
        "start_override": True,
        "target_locked_start_node_index": target.get("start_node_index"),
        "target_locked_start_direction": target.get("start_direction"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registry", type=Path,
                    default=ROOT / "logs/experiments/native536_p1/"
                                "exclusion_registry_v5.json")
    ap.add_argument("--registry-sha256", default=None)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--map", default=None)
    ap.add_argument("--launch", action="store_true")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--runtime", choices=("auto", "steam", "tech"),
                    default="tech")
    ap.add_argument("--warmup-s", type=float, default=8.0)
    ap.add_argument("--speed", type=float, default=8.0)
    ap.add_argument("--rate", type=float, default=4.0)
    ap.add_argument("--min-dist-m", type=float, default=DEFAULT_MIN_DIST_M)
    ap.add_argument("--min-heading-deg", type=float,
                    default=DEFAULT_MIN_HEADING_DEG)
    args = ap.parse_args(argv)
    if args.out_dir.exists():
        raise SystemExit(f"[scaleup] refusing to overwrite out dir: "
                         f"{args.out_dir}")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                             # noqa: BLE001
        pass
    min_dist = _validate_positive(args.min_dist_m, "min_dist_m")
    min_heading = _validate_positive(args.min_heading_deg, "min_heading_deg")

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

    registry, registry_sha = validate_registry_v2(
        args.registry, args.registry_sha256)
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    cells = validate_plan_scaleup(plan, registry, registry_sha)
    targets = {t["id"]: t for t in registry["reserved_targets"]["targets"]}
    maps = {c["map"] for c in cells}
    if len(maps) != 1:
        raise SystemExit(f"[scaleup] one map per run required, got "
                         f"{sorted(maps)}")
    map_name = str(args.map or next(iter(maps)))
    if map_name not in maps:
        raise SystemExit(f"[scaleup] --map {map_name!r} not in plan maps "
                         f"{maps}")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    for cell in cells:
        (args.out_dir / cell["cell"]).mkdir(parents=True, exist_ok=False)

    conn = BeamNGConnector(
        map_name, "etk800",
        port=(args.port or config.runtime_port(args.runtime)),
        home=config.runtime_home(args.runtime))
    meta = {
        "schema": META_SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": {"path": _rel(Path(__file__).resolve(), ROOT),
                   "sha256": sha256_file(Path(__file__).resolve())},
        "registry": {"path": _rel(args.registry.resolve(), ROOT),
                     "sha256": registry_sha},
        "plan": {"path": _rel(args.plan.resolve(), ROOT),
                 "sha256": sha256_file(args.plan.resolve())},
        "map": map_name, "cells": [], "frames": [], "annotation": None,
        "limits": {
            "max_cells": MAX_CELLS,
            "max_frames_per_cell": MAX_FRAMES_PER_CELL,
            "max_total_frames": MAX_TOTAL_FRAMES,
        },
        "guardrails": {
            "version": guardrails.SCHEMA,
            "line_center_max_frac": guardrails.LINE_CENTER_MAX_FRAC,
            "wrong_way_lower_x_median_gt":
                guardrails.WRONG_WAY_LOWER_X_MEDIAN_GT,
            "lane_off_requires_line_px_lower_zero": True,
            "road0_diagnostic": "recorded_per_frame",
            "road0_min_foreground_center_road_frac":
                guardrails.ROAD0_MIN_FOREGROUND_CENTER_ROAD_FRAC,
        },
        "pose_dedup": {
            "min_dist_m": min_dist,
            "min_heading_deg": min_heading,
            "rule": "skip only if delta_pos < min_dist_m AND "
                    "abs(delta_heading) < min_heading_deg",
        },
        "collection_args": {
            "warmup_s": float(args.warmup_s),
            "speed": float(args.speed),
            "rate": float(args.rate),
            "min_dist_m": min_dist,
            "min_heading_deg": min_heading,
        },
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
        cam = Camera("p1_scaleup_cam", conn.bng, conn.vehicle,
                     requested_update_time=0.05, pos=CAMERA_POS,
                     dir=CAMERA_DIR, up=CAMERA_UP, resolution=(1076, 806),
                     field_of_view_y=CAMERA_FOV_DEG,
                     near_far_planes=(0.05, 150.0),
                     is_using_shared_memory=True, is_render_colours=True,
                     is_render_annotations=True, is_render_instance=False,
                     is_render_depth=False, is_visualised=False)
        try:
            elec = Electrics()
            conn.vehicle.attach_sensor("p1_scaleup_electrics", elec)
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
                    "drive_in_lane": bool(cell["drive_in_lane"]),
                    "non_blocking": cell["non_blocking"],
                    "start_node_index": cell.get("start_node_index"),
                    "start_direction": cell.get("start_direction"),
                },
                "headlights_verified": None,
                "status": "started", "frames_saved": 0,
            }
            meta["cells"].append(cell_rec)
            try:
                if cell["map"] != map_name:
                    raise PilotError(
                        f"cell map {cell['map']!r} != session map "
                        f"{map_name!r}")
                target = targets[cell["registry_target_id"]]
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
                start = select_cell_start(roadnet, target, cell)
                cell_rec["start"] = start
                cell_rec["start_source"] = start["start_source"]
                cell_rec["start_node_index"] = start["node_index"]
                cell_rec["start_direction"] = start["direction"]
                cell_rec["start_heading"] = round(start["heading"], 6)
                try:
                    conn.vehicle.set_lights(headlights=0)
                    lights_sent = True
                except Exception as exc:          # noqa: BLE001
                    lights_sent = False
                    cell_rec["lights_error"] = (
                        f"{type(exc).__name__}: {exc}")
                cell_rec["lights_sent"] = lights_sent
                try:
                    conn.control(throttle=0.0, steering=0.0, brake=1.0,
                                 parkingbrake=1.0)
                    cell_rec["stationary_brake"] = {"sent": True,
                                                    "error": None}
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
                conn.control(throttle=0.0, steering=0.0, brake=1.0,
                             parkingbrake=1.0)
                conn.step(10)
                if cell["quality_mode"] == "lowlight" and \
                        cell["headlights"] >= 1:
                    try:
                        time.sleep(0.3)
                        off_sample, off_metrics = v2._capture_metrics(
                            conn, cam, palette)
                        conn.vehicle.set_lights(
                            headlights=int(cell["headlights"]))
                        conn.control(throttle=0.0, steering=0.0, brake=1.0,
                                     parkingbrake=1.0)
                        time.sleep(0.5)
                        on_sample, on_metrics = v2._capture_metrics(
                            conn, cam, palette)
                        ev_dir = (args.out_dir / "evidence"
                                  / cell["cell"])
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
                        cell_rec["error"] = (
                            f"{type(exc).__name__}: {exc}")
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
                ai_error = None
                desired_lane = bool(cell["drive_in_lane"])
                try:
                    with conn.io_lock:
                        lane = getattr(conn.vehicle.ai, "drive_in_lane", None)
                        if not callable(lane):
                            raise PilotError(
                                "vehicle AI has no drive_in_lane control")
                        lane(desired_lane)
                        conn.vehicle.ai.set_speed(args.speed, mode="limit")
                        conn.vehicle.ai.set_mode("span")
                        cell_rec["drive_in_lane"] = desired_lane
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
                hl_ok = record_headlights_verified(
                    cell_rec, lights_driving, int(cell["headlights"]))
                issues = driving_state_issues(
                    lights_driving, warm_moved, int(cell["headlights"]))
                cell_rec["driving_state_issues"] = issues
                cell_rec["driving_state"] = {
                    "pos_before": [round(float(v), 2)
                                   for v in st_before.pos],
                    "pos_after_warmup": [round(float(v), 2)
                                         for v in st_after.pos],
                    "gear": (lights_driving or {}).get("gear"),
                    "parkingbrake": (lights_driving or {}).get(
                        "parkingbrake"),
                }
                if issues:
                    if any(i.startswith("warmup_moved") for i in issues):
                        cell_rec["status"] = "ai_stalled"
                    elif "headlights_unverified_driving" in issues:
                        cell_rec["status"] = "headlights_unverified"
                    else:
                        cell_rec["status"] = "driving_state_invalid"
                    continue
                if int(cell["headlights"]) >= 1 and not hl_ok:
                    cell_rec["status"] = "headlights_unverified"
                    continue
                probe = _pose_probe(
                    conn, cam, palette,
                    allow_no_line=not desired_lane,
                    drive_in_lane=desired_lane)
                cell_rec["pose_probe"] = probe
                if not probe.get("ok"):
                    cell_rec["status"] = "pose_probe_failed"
                    continue
                saved = 0
                attempts = 0
                last_kept_xy = None
                last_kept_heading = None
                max_attempts = max(8, cell["frames"] * 8)
                while saved < cell["frames"] and attempts < max_attempts:
                    attempts += 1
                    conn.step(10)
                    st = conn.get_state()
                    xy = np.asarray(st.pos[:2], dtype=float)
                    heading = float(st.heading)
                    delta_pos = (round(float(np.hypot(
                        *(xy - last_kept_xy))), 4)
                        if last_kept_xy is not None else None)
                    delta_head = (round(heading_delta_deg(
                        heading, last_kept_heading), 4)
                        if last_kept_heading is not None else None)
                    if pose_is_duplicate(
                            last_kept_xy, last_kept_heading, xy, heading,
                            min_dist, min_heading):
                        time.sleep(0.1)
                        continue
                    with conn.io_lock:
                        data = cam.poll()
                    sample, audit = prepare_annotation_sample(
                        data.get("colour"), data.get("annotation"),
                        width=W, height=H, palette=palette)
                    metrics = brightness_metrics(sample["colour"],
                                                 sample["label"])
                    road0_diag = guardrails.diagnose_road0_truncation(
                        sample["colour"], sample["label"])
                    live_rid = native._road_id_at(roadnet, xy)
                    route_ok = rid_norm(live_rid) == rid_norm(cell["road_id"])
                    quality = evaluate_truth_quality(
                        metrics, cell["quality_mode"], hl_ok,
                        drive_in_lane=desired_lane)
                    if not route_ok:
                        quality["ok"] = False
                        quality["reasons"].append("route_road_id_mismatch")
                    if len(meta["frames"]) >= MAX_TOTAL_FRAMES:
                        raise PilotError("max total frames exceeded")
                    frame_i = saved
                    fpath = args.out_dir / cell["cell"] / (
                        f"frame_{frame_i:05d}.npz")
                    np.savez_compressed(fpath, **sample)
                    frame_rec = {
                        "cell": cell["cell"], "i": frame_i,
                        "path": _rel(fpath, args.out_dir),
                        "pos": [round(float(v), 2) for v in st.pos],
                        "heading": round(heading, 4),
                        "t_wall": round(float(time.time()), 3),
                        "road_id_live": rid_norm(live_rid),
                        "road_id_target": rid_norm(cell["road_id"]),
                        "route_road_id_ok": bool(route_ok),
                        "brightness": metrics,
                        "truth_quality": quality,
                        "road0_diagnostic": road0_diag,
                        "eligible": bool(quality["ok"] and route_ok),
                        "pose_dedup": {
                            "delta_pos_m": delta_pos,
                            "delta_heading_deg": delta_head,
                            "min_dist_m": min_dist,
                            "min_heading_deg": min_heading,
                        },
                        **audit,
                    }
                    meta["frames"].append(frame_rec)
                    cell_rec["frames_saved"] += 1
                    saved += 1
                    last_kept_xy = xy.copy()
                    last_kept_heading = heading
                    rem = 1.0 / args.rate
                    if rem > 0:
                        time.sleep(rem)
                cell_rec["attempts"] = attempts
                cell_rec["status"] = (
                    "collected" if saved == cell["frames"]
                    else f"partial_{saved}_of_{cell['frames']}")
            except PilotError as exc:
                cell_rec["status"] = "collect_error"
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
                        conn.vehicle.detach_sensor("p1_scaleup_electrics")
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
    print(f"[scaleup] wrote {args.out_dir} frames={len(meta['frames'])} "
          f"cells={len(meta['cells'])}")
    for rec in meta["cells"]:
        print(f"[scaleup] {rec['cell']}: {rec['status']} "
              f"saved={rec['frames_saved']}/{rec['requested']['frames']} "
              f"env={'OK' if (rec.get('environment') or {}).get('valid') else 'FAIL'} "
              f"warmup={rec.get('warmup_moved_m')} "
              f"lights={rec.get('headlights_verified')} "
              f"start={rec.get('start_node_index')}/"
              f"{rec.get('start_direction')} "
              f"({rec.get('start_source')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
