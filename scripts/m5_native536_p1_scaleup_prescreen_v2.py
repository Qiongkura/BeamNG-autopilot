"""Read-only multi-map route prescreen v2 with multi-segment sampling.

Versioned successor to the frozen ``m5_native536_p1_prescreen.py`` (which is
not modified).  Reuses the frozen read-only roadnet/environment/session
helpers, and adds the review-mandated hardening:

* every probe samples **three route segments** (``start`` / ``mid`` / ``end``,
  at 15% / 50% / 80% of the road polyline unless an explicit start override
  anchors the start and pushes mid/end ahead), each with its own teleport,
  warmup and sustained drive check (>=8 steps of >=8 m);
* all lane-pose samples are judged by ``m5_native536_p1_guardrails_v2``
  (per-frame ``line_px_lower == 0`` for ``drive_in_lane=false``, straddle gate
  for any ``line_px_lower > 0``, single-centerline wrong-way gate);
* representative truth quality uses ``evaluate_frame_guardrails``;
* half-road ``ROAD=0`` truncation diagnostic runs on every captured segment
  frame and is a hard gate (``road0_truncation_suspect``);
* output schemas are versioned ``native536-p1-prescreen-v2`` /
  ``native536-p1-prescreen-probes-v2`` /
  ``native536-p1-prescreen-visual-review-v2`` and reserved targets v3.

Read-only: no dataset frames are written; preview PNGs are not training/eval
frames.  Agent visual review never replaces human LINE sign-off.
"""
from __future__ import annotations

import argparse
import json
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
import m5_native536_p1_pilot_collect as v1
import m5_native536_p1_pilot_collect_v2 as v2
import m5_native536_p1_prescreen as legacy
from m5_native536_p1_exclusion_registry import map_key, rid_norm

W, H = v1.W, v1.H
SCHEMA = "native536-p1-prescreen-v2"
PROBE_SPEC_SCHEMA = "native536-p1-prescreen-probes-v2"
VISUAL_REVIEW_SCHEMA = "native536-p1-prescreen-visual-review-v2"
FINAL_SCHEMA = "native536-p1-prescreen-report-v2"
RESERVED_TARGETS_SCHEMA = "native536-p1-reserved-targets-v3"
DEFAULT_MAPS = legacy.DEFAULT_MAPS
MIN_ROAD_FRAC = legacy.MIN_ROAD_FRAC
MIN_WARMUP_MOVED_M = legacy.MIN_WARMUP_MOVED_M
MIN_STEP_DISP_M = legacy.MIN_STEP_DISP_M
MIN_STEP_COUNT = legacy.MIN_STEP_COUNT
MIN_TOTAL_STEP_DIST_M = legacy.MIN_TOTAL_STEP_DIST_M
MIN_EXCLUSION_DIST_M = legacy.MIN_EXCLUSION_DIST_M
GLARE_BG_P90_ADVISORY = legacy.GLARE_BG_P90_ADVISORY
HEADLIGHTS = legacy.HEADLIGHTS
QUALITY_MODES = legacy.QUALITY_MODES

SEGMENT_NAMES = ("start", "mid", "end")
SEGMENT_FRACTIONS = {"start": 0.15, "mid": 0.50, "end": 0.80}
ROAD0_SUSPECT_REASON = "road0_truncation_suspect"
MULTI_SEGMENT_REASON = "multi_segment_coverage_incomplete"

PrescreenError = legacy.PrescreenError
rel_posix = legacy.rel_posix
write_json = legacy.write_json
exclusion_index = legacy.exclusion_index
road_groups_from_node_roads = legacy.road_groups_from_node_roads
build_overlap_trees = legacy.build_overlap_trees
evaluate_road_geometry = legacy.evaluate_road_geometry
select_candidates = legacy.select_candidates
visual_extra_metrics = legacy.visual_extra_metrics
evaluate_drive_gate = legacy.evaluate_drive_gate
cross_target_failures = legacy.cross_target_failures
start_pose_at = legacy.start_pose_at
make_mosaic = legacy.make_mosaic
_save_preview = legacy._save_preview
_snapshot_roadnet = legacy._snapshot_roadnet
map_session = legacy.map_session
_map_common = legacy._map_common
_float_or_none = legacy._float_or_none


def _ordered_travel_indices(indices: list[int], direction: int) -> list[int]:
    ordered = sorted(int(i) for i in (indices or []))
    if direction == -1:
        ordered = list(reversed(ordered))
    return ordered


def build_multi_segment_starts(
        nodes, heights, indices: list[int], *,
        start_node_index: int | None = None,
        start_direction: int | None = None,
        road_start: dict | None = None) -> tuple[list[dict], list[str]]:
    """Build distinct start/mid/end poses along one road polyline.

    ``start`` defaults to 15% of the road travel length (so the car is safely
    away from either endpoint), ``mid`` to 50% and ``end`` to 80%.  If an
    explicit ``start_node_index`` is provided it anchors the ``start``
    segment; mid/end are then placed ahead along the travel direction.
    """
    errors: list[str] = []
    idxs = sorted(int(i) for i in (indices or []))
    if len(idxs) < 3:
        return [], ["road_has_fewer_than_3_nodes_for_multi_segment"]
    if start_node_index is not None:
        try:
            anchor_idx = int(start_node_index)
        except (TypeError, ValueError):
            return [], ["invalid_start_node_index"]
        if anchor_idx not in idxs:
            return [], [f"start_node_index {anchor_idx} not on target road"]
    else:
        anchor_idx = None
    if start_direction is not None:
        try:
            direction = int(start_direction)
        except (TypeError, ValueError):
            return [], ["invalid_start_direction"]
    else:
        rs = (road_start or {}).get("start_direction")
        direction = int(rs) if rs in (1, -1) else 1
    if direction not in (1, -1):
        return [], [f"start_direction must be +1/-1, got {direction}"]
    order = _ordered_travel_indices(idxs, direction)
    arr = np.asarray(nodes, dtype=float)
    pts = arr[np.asarray(order, dtype=int)]
    if not np.all(np.isfinite(pts[:, :2])):
        return [], ["nonfinite road coordinates"]
    cum = [0.0]
    for i in range(1, len(order)):
        cum.append(cum[-1] + float(np.linalg.norm(pts[i] - pts[i - 1])))
    total = cum[-1]
    if total <= 1e-6:
        return [], ["degenerate road polyline length"]
    pos_by_idx = {idx: pos for pos, idx in enumerate(order)}

    def _t_of(idx: int) -> float:
        return cum[pos_by_idx[idx]] / total

    def _pick_node(t: float, used: set[int]) -> int | None:
        target = max(0.0, min(1.0, float(t))) * total
        candidates = sorted(
            range(len(order)),
            key=lambda k: (abs(cum[k] - target), order[k]))
        for k in candidates:
            if order[k] not in used:
                return order[k]
        return None

    if anchor_idx is not None:
        t0 = _t_of(anchor_idx)
        start_idx = anchor_idx
    else:
        t0 = SEGMENT_FRACTIONS["start"]
        picked = _pick_node(t0, set())
        if picked is None:
            return [], ["cannot_pick_start_segment_node"]
        start_idx = picked
        t0 = _t_of(start_idx)
    targets = {
        "start": t0,
        "mid": SEGMENT_FRACTIONS["mid"],
        "end": SEGMENT_FRACTIONS["end"],
    }
    if targets["mid"] <= t0 + 0.05:
        targets["mid"] = t0 + (1.0 - t0) * 0.50
    if targets["end"] <= targets["mid"] + 0.05:
        targets["end"] = t0 + (1.0 - t0) * 0.80
    used: set[int] = set()
    segments = []
    for name in SEGMENT_NAMES:
        if name == "start":
            idx = start_idx
        else:
            idx = _pick_node(targets[name], used)
        if idx is None:
            return [], [f"cannot_pick_{name}_segment_node"]
        if idx in used:
            return [], [f"duplicate_{name}_segment_node"]
        used.add(idx)
        pose, pose_errs = start_pose_at(
            nodes, heights, idxs, idx, direction)
        if pose_errs or pose is None:
            errors.extend(f"{name}:{e}" for e in pose_errs or ["no_pose"])
            continue
        pose = dict(pose)
        pose.update({
            "segment": name,
            "route_fraction": round(_t_of(idx), 6),
            "route_fraction_target": round(float(targets[name]), 6),
            "travel_direction": direction,
        })
        segments.append(pose)
    if errors:
        return [], errors
    if len(segments) != len(SEGMENT_NAMES):
        return [], [MULTI_SEGMENT_REASON]
    return segments, []


def summarize_road0_samples(samples: list[dict]) -> dict:
    """Aggregate per-capture ROAD=0 truncation diagnostics for a segment."""
    rows = []
    suspect_rows = []
    fg_values = []
    for row in samples or []:
        diag = row.get("diagnostic") if "diagnostic" in row else row
        stage = str(row.get("stage") or "")
        fg = _float_or_none((diag or {}).get("foreground_center_road_frac"))
        suspect = bool((diag or {}).get("suspect_road0_truncation"))
        if fg is not None:
            fg_values.append(fg)
        cleaned = {
            "stage": stage,
            "foreground_center_road_frac": fg,
            "half_split_asymmetry": bool(
                (diag or {}).get("half_split_asymmetry")),
            "suspect_road0_truncation": suspect,
        }
        rows.append(cleaned)
        if suspect:
            suspect_rows.append(cleaned)
    return {
        "schema": guardrails.SCHEMA,
        "frames_checked": len(rows),
        "frames_suspect": len(suspect_rows),
        "min_foreground_center_road_frac": (
            round(min(fg_values), 6) if fg_values else None),
        "max_foreground_center_road_frac": (
            round(max(fg_values), 6) if fg_values else None),
        "threshold_min_foreground_center_road_frac":
            guardrails.ROAD0_MIN_FOREGROUND_CENTER_ROAD_FRAC,
        "suspect_samples": suspect_rows,
        "samples": rows,
    }


def evaluate_segment_gate(
        road: dict, metrics: dict, quality_mode: str,
        headlights_verified: bool, *,
        drive_result: dict | None = None,
        headlight_effect: dict | None = None,
        lane_samples: list[dict] | None = None,
        drive_in_lane: bool | None = None,
        road0_summary: dict | None = None) -> dict:
    """Guardrails-v2 version of the frozen per-probe gate."""
    reasons = []
    if not road.get("geometry_ok"):
        reasons.append("geometry_gate_failed")
    road_frac = _float_or_none(metrics.get("road_frac"))
    if road_frac is None or road_frac < MIN_ROAD_FRAC:
        reasons.append(f"annotation_road_frac_below_{MIN_ROAD_FRAC:g}")
    quality = guardrails.evaluate_frame_guardrails(
        metrics, quality_mode, bool(headlights_verified),
        drive_in_lane=bool(drive_in_lane))
    if not quality.get("ok"):
        reasons.extend(
            f"truth_quality:{r}" for r in quality.get("reasons") or [])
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
        lane_gate = guardrails.evaluate_lane_pose_sequence_guardrails(
            lane_samples, bool(drive_in_lane))
        if len(step_samples) < MIN_STEP_COUNT:
            lane_gate["ok"] = False
            lane_gate["reasons"] = list(
                lane_gate.get("reasons") or []) + [
                    f"full_route_samples_below_{MIN_STEP_COUNT}"]
        if not lane_gate["ok"]:
            reasons.extend(f"lane:{r}" for r in lane_gate["reasons"])
    road0_gate = None
    if road0_summary is not None:
        suspects = int(road0_summary.get("frames_suspect") or 0)
        checked = int(road0_summary.get("frames_checked") or 0)
        road0_ok = bool(checked > 0 and suspects == 0)
        if not road0_ok:
            reasons.append(ROAD0_SUSPECT_REASON)
        road0_gate = {
            "ok": road0_ok,
            "frames_checked": checked,
            "frames_suspect": suspects,
            "min_foreground_center_road_frac":
                road0_summary.get("min_foreground_center_road_frac"),
            "threshold_min_foreground_center_road_frac":
                guardrails.ROAD0_MIN_FOREGROUND_CENTER_ROAD_FRAC,
        }
    effect_ok = None
    if headlight_effect is not None:
        effect_ok = bool(headlight_effect.get("ok"))
        if not effect_ok:
            reasons.append("headlight_effect_failed")
    advisory = []
    bg_p90 = _float_or_none(metrics.get("bg_luma_p90"))
    if quality_mode == "lowlight" and bg_p90 is not None \
            and bg_p90 > GLARE_BG_P90_ADVISORY:
        advisory.append(
            f"bg_luma_p90_above_{GLARE_BG_P90_ADVISORY:g}_check_glare")
    return {
        "ok": not reasons,
        "reasons": reasons,
        "advisory": advisory,
        "guardrails_version": guardrails.SCHEMA,
        "annotation_road_frac_ok": bool(
            road_frac is not None and road_frac >= MIN_ROAD_FRAC),
        "truth_quality": quality,
        "drive_gate": drive_gate,
        "lane_gate": lane_gate,
        "road0_gate": road0_gate,
        "headlight_effect_ok": effect_ok,
    }


def aggregate_probe_gates(segments: list[dict]) -> dict:
    """Combine per-segment gates into one fail-closed probe gate."""

    def _empty_gate() -> dict:
        return {
            "ok": False,
            "reasons": [MULTI_SEGMENT_REASON],
            "advisory": [],
            "guardrails_version": guardrails.SCHEMA,
            "truth_quality": None,
            "drive_gate": None,
            "lane_gate": None,
            "road0_gate": None,
            "headlight_effect_ok": None,
        }

    if not segments:
        return _empty_gate()
    reasons = []
    advisory = []
    segment_gates = {}
    names = [str(s.get("segment") or "") for s in segments]
    if sorted(names) != sorted(SEGMENT_NAMES):
        reasons.append(MULTI_SEGMENT_REASON)
    for seg in segments:
        name = str(seg.get("segment") or "unknown")
        gate = seg.get("gates")
        if not isinstance(gate, dict):
            reasons.append(f"segment:{name}:segment_gate_missing")
            continue
        segment_gates[name] = gate
        if not gate.get("ok"):
            for r in gate.get("reasons") or ["gate_failed"]:
                reasons.append(f"segment:{name}:{r}")
        for a in gate.get("advisory") or []:
            advisory.append(f"segment:{name}:{a}")
    first_gate = segment_gates.get("start") or next(
        iter(segment_gates.values()), None) or {}
    out = {
        "ok": bool(not reasons and len(segment_gates) == len(SEGMENT_NAMES)),
        "reasons": reasons,
        "advisory": advisory,
        "guardrails_version": guardrails.SCHEMA,
        "segment_count": len(segment_gates),
        "segments_ok": bool(
            len(segment_gates) == len(SEGMENT_NAMES)
            and all(g.get("ok") for g in segment_gates.values())),
        "truth_quality": first_gate.get("truth_quality"),
        "drive_gate": first_gate.get("drive_gate"),
        "lane_gate": first_gate.get("lane_gate"),
        "road0_gate": first_gate.get("road0_gate"),
        "headlight_effect_ok": first_gate.get("headlight_effect_ok"),
        "segments": segment_gates,
    }
    return out


def validate_probe_spec(spec: dict) -> list[dict]:
    """Validate and normalize a v2 probe spec (same fields, new schema)."""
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


def _capture_guard(ctx):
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
    road0 = guardrails.diagnose_road0_truncation(colour, label)
    return colour, label, metrics, extra, road0


def _stop_ai_and_hold(conn) -> None:
    try:
        if getattr(conn, "vehicle", None) is not None:
            with conn.io_lock:
                try:
                    conn.vehicle.ai.set_mode("disabled")
                except Exception:                 # noqa: BLE001
                    pass
                try:
                    lane = getattr(conn.vehicle.ai, "drive_in_lane", None)
                    if callable(lane):
                        lane(False)
                except Exception:                 # noqa: BLE001
                    pass
            conn.control(throttle=0.0, steering=0.0, brake=1.0,
                         parkingbrake=1.0)
    except Exception:                             # noqa: BLE001
        pass


def _probe_map_group(ctx, road: dict, probe: dict, out_dir: Path,
                     args, env_cache: dict) -> dict:
    """Probe one candidate at start/mid/end route segments."""
    conn = ctx["conn"]
    native = ctx["native"]
    rid = rid_norm(probe["road_id"])
    desired_lane = bool(probe["drive_in_lane"])
    rec = {
        "probe_id": probe["probe_id"],
        "target_id": probe.get("target_id") or probe["probe_id"],
        "probe_index": probe.get("probe_index", 0),
        "asset": probe.get("asset", ""),
        "stratum": probe.get("stratum", ""),
        "map": road.get("map") or map_key(probe["map"]),
        "road_id": rid,
        "requested": {
            "tod": probe["tod"],
            "weather_preset": probe["weather_preset"],
            "headlights": int(probe["headlights"]),
            "quality_mode": probe["quality_mode"],
            "drive_in_lane": desired_lane,
            "drive_check": bool(probe.get("drive_check", True)),
            "headlight_effect": bool(probe.get("headlight_effect", False)),
        },
        "reference_metrics": {},
        "segments": [],
    }
    try:
        groups = road_groups_from_node_roads(ctx["roadnet"].node_roads)
        indices = groups.get(rid) or []
        nodes = np.asarray(ctx["roadnet"].nodes, dtype=float)
        heights = (ctx["roadnet"].heights
                   if getattr(ctx["roadnet"], "heights", None) is not None
                   else None)
        seg_starts, seg_errs = build_multi_segment_starts(
            nodes, heights, indices,
            start_node_index=probe.get("start_node_index"),
            start_direction=probe.get("start_direction"),
            road_start=road.get("start"))
    except Exception as exc:                      # noqa: BLE001
        seg_starts, seg_errs = [], [f"segment_build_error:{type(exc).__name__}"]
    if seg_errs or len(seg_starts) != len(SEGMENT_NAMES):
        rec["status"] = "start_pose_missing"
        rec["start_errors"] = seg_errs or [MULTI_SEGMENT_REASON]
        rec["segments_plan"] = seg_starts
        rec["gates"] = aggregate_probe_gates([])
        rec["gates"]["reasons"] = list(rec["start_errors"]) + list(
            rec["gates"].get("reasons") or [])
        return rec
    rec["segments_plan"] = seg_starts
    try:
        _stop_ai_and_hold(conn)
        env = v1.apply_environment(
            conn, probe["tod"], probe["weather_preset"])
        env_cache[(probe["tod"], probe["weather_preset"])] = env
        rec["environment"] = env
        if not env.get("valid"):
            rec["status"] = "env_invalid"
            rec["gates"] = aggregate_probe_gates([])
            return rec
        hl = int(probe["headlights"])
        effect = None
        segment_recs = []
        for si, start in enumerate(seg_starts):
            seg_name = start["segment"]
            seg_rec = {
                "segment": seg_name,
                "route_fraction": start.get("route_fraction"),
                "start": dict(start),
                "status": "started",
            }
            _stop_ai_and_hold(conn)
            conn.vehicle.set_lights(headlights=0)
            native._teleport_to(
                conn,
                (start["start_node_xy"][0], start["start_node_xy"][1],
                 start["start_z"] if start["start_z"] is not None else 0.0),
                start["start_heading"], no_step=False)
            conn.control(throttle=0.0, steering=0.0, brake=1.0,
                         parkingbrake=1.0)
            conn.step(10)
            if si == 0 and probe.get("headlight_effect"):
                time.sleep(0.3)
                off_colour, _ol, off_metrics, off_extra, _or0 = \
                    _capture_guard(ctx)
                if probe.get("save_preview"):
                    off_path = (out_dir / "previews" / rec["map"]
                                / f"{probe['probe_id']}_off.png")
                    rec["preview_off"] = {
                        "path": rel_posix(off_path),
                        "sha256": _save_preview(off_colour, off_path),
                    }
                conn.vehicle.set_lights(headlights=hl)
                conn.control(throttle=0.0, steering=0.0, brake=1.0,
                             parkingbrake=1.0)
                time.sleep(0.5)
                on_colour, _onl, on_metrics, on_extra, _or1 = \
                    _capture_guard(ctx)
                effect = v2.evaluate_headlight_effect(
                    off_metrics, on_metrics)
                rec["headlight_effect"] = effect
            else:
                conn.vehicle.set_lights(headlights=hl)
                conn.control(throttle=0.0, steering=0.0, brake=1.0,
                             parkingbrake=1.0)
                time.sleep(0.3)
            time.sleep(0.2)
            seg_rec["lights_initial"] = v1.read_electrics(
                conn, ctx["elec"])
            drive_result = None
            lane_samples = None
            colour = None
            metrics = None
            extra = None
            road0_samples = []
            capture_after = None
            if probe.get("drive_check", True):
                setup_error = None
                try:
                    with conn.io_lock:
                        lane = getattr(
                            conn.vehicle.ai, "drive_in_lane", None)
                        if not callable(lane):
                            raise RuntimeError(
                                "vehicle AI has no drive_in_lane control")
                        lane(desired_lane)
                        conn.vehicle.ai.set_speed(args.speed, mode="limit")
                        conn.vehicle.ai.set_mode("span")
                except Exception as exc:          # noqa: BLE001
                    setup_error = f"{type(exc).__name__}: {exc}"
                pb_error = None
                try:
                    conn.control(throttle=0.0, steering=0.0, brake=0.0,
                                 parkingbrake=0.0)
                except Exception as exc:          # noqa: BLE001
                    pb_error = f"{type(exc).__name__}: {exc}"
                seg_rec["parkingbrake_release"] = {
                    "sent": pb_error is None, "error": pb_error}
                seg_rec["drive_in_lane"] = desired_lane
                if setup_error is not None or pb_error is not None:
                    drive_result = {
                        "ok": False,
                        "setup_error": setup_error or pb_error,
                        "warmup_moved_m": None, "displacements_m": [],
                        "attempts": 0,
                    }
                    conn.step(10)
                    colour, _lab, metrics, extra, road0 = \
                        _capture_guard(ctx)
                    road0_samples.append(
                        {"stage": "static_after_setup_error",
                         "diagnostic": road0})
                    capture_after = "static_after_setup_error"
                else:
                    route_checks = []

                    def _record_road(stage, pos_xyz):
                        live = rid_norm(native._road_id_at(
                            ctx["roadnet"], pos_xyz[:2]))
                        route_checks.append({
                            "stage": stage,
                            "road_id_live": live,
                            "ok": live == rid,
                        })
                        return live == rid

                    st0 = conn.get_state()
                    route_ok = _record_road("start", st0.pos)
                    warm_sh, warm_moved = native._warmup(
                        conn, args.warmup_s, False)
                    st1 = conn.get_state()
                    route_ok = (
                        _record_road("after_warmup", st1.pos) and route_ok)
                    lights_driving = v1.read_electrics(
                        conn, ctx["elec"])
                    seg_rec["lights_driving"] = lights_driving
                    issues = v2.driving_state_issues(
                        lights_driving, warm_moved, hl,
                        min_moved=MIN_WARMUP_MOVED_M)
                    seg_rec["driving_state_issues"] = issues
                    colour, _lab, metrics, extra, road0_0 = \
                        _capture_guard(ctx)
                    road0_samples.append(
                        {"stage": "after_warmup", "diagnostic": road0_0})
                    capture_after = "after_warmup"
                    lane_samples = [dict(
                        metrics, stage="after_warmup",
                        displacement_m=0.0)]
                    last_xy = np.asarray(st1.pos[:2], dtype=float)
                    disps = []
                    attempts = 0
                    target_samples = max(
                        MIN_STEP_COUNT, int(args.drive_samples))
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
                            _sc, _sl, s_metrics, _se, s_road0 = \
                                _capture_guard(ctx)
                            lane_samples.append(dict(
                                s_metrics,
                                stage=f"step_{len(disps)}",
                                displacement_m=round(d, 2)))
                            road0_samples.append({
                                "stage": f"step_{len(disps)}",
                                "diagnostic": s_road0})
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
                        "pos_start": [round(float(v), 2)
                                      for v in st0.pos],
                        "pos_after_warmup": [round(float(v), 2)
                                             for v in st1.pos],
                        "pos_final": [round(float(v), 2)
                                      for v in st_final.pos],
                    }
            else:
                conn.control(throttle=0.0, steering=0.0, brake=0.0,
                             parkingbrake=0.0)
                conn.step(10)
                colour, _lab, metrics, extra, road0 = _capture_guard(ctx)
                road0_samples.append(
                    {"stage": "static_no_drive", "diagnostic": road0})
                capture_after = "static_no_drive"
                seg_rec["lights_driving"] = v1.read_electrics(
                    conn, ctx["elec"])
            if colour is None:
                colour, _lab, metrics, extra, road0 = _capture_guard(ctx)
                road0_samples.append(
                    {"stage": "fallback_capture", "diagnostic": road0})
                capture_after = capture_after or "fallback_capture"
            road0_summary = summarize_road0_samples(road0_samples)
            lights = (seg_rec.get("lights_driving")
                      or seg_rec.get("lights_initial"))
            hl_ok = v1.headlights_verified(lights, hl)
            seg_rec.update({
                "capture_after": capture_after,
                "metrics": metrics,
                "extra_metrics": extra,
                "headlights_verified": bool(hl_ok),
                "lights_readback": lights,
                "drive_result": drive_result,
                "road0_summary": road0_summary,
            })
            seg_gate = evaluate_segment_gate(
                road, metrics, probe["quality_mode"], hl_ok,
                drive_result=(drive_result
                              if probe.get("drive_check", True) else None),
                headlight_effect=(effect if si == 0 else None),
                lane_samples=(lane_samples
                              if probe.get("drive_check", True) else None),
                drive_in_lane=desired_lane,
                road0_summary=road0_summary)
            seg_rec["gates"] = seg_gate
            lane_gate = seg_gate.get("lane_gate")
            if lane_gate is not None and lane_samples:
                seg_rec["drive_lane_samples"] = (
                    legacy.compact_lane_samples(lane_samples, lane_gate))
            if probe.get("save_preview"):
                fname = (f"{probe['probe_id']}.png"
                         if seg_name == "start"
                         else f"{probe['probe_id']}_{seg_name}.png")
                path = (out_dir / "previews" / rec["map"] / fname)
                seg_rec["preview"] = {
                    "path": rel_posix(path),
                    "sha256": _save_preview(colour, path),
                }
            seg_rec["status"] = "probed"
            segment_recs.append(seg_rec)
            _stop_ai_and_hold(conn)
        rec["segments"] = segment_recs
        rec["gates"] = aggregate_probe_gates(segment_recs)
        if segment_recs:
            first = segment_recs[0]
            rec.update({
                "start": first["start"],
                "capture_after": first.get("capture_after"),
                "metrics": first.get("metrics"),
                "extra_metrics": first.get("extra_metrics"),
                "headlights_verified": first.get("headlights_verified"),
                "lights_readback": first.get("lights_readback"),
                "drive_in_lane": desired_lane,
                "drive_result": first.get("drive_result"),
                "drive_lane_samples": first.get("drive_lane_samples"),
                "preview": first.get("preview") or {},
            })
        all_road0 = [s.get("road0_summary") or {} for s in segment_recs]
        rec["road0_summary"] = {
            "segments": {
                str(s.get("segment")): s.get("road0_summary")
                for s in segment_recs},
            "frames_checked": sum(
                int(r.get("frames_checked") or 0) for r in all_road0),
            "frames_suspect": sum(
                int(r.get("frames_suspect") or 0) for r in all_road0),
            "min_foreground_center_road_frac": (
                min((r.get("min_foreground_center_road_frac")
                     for r in all_road0
                     if r.get("min_foreground_center_road_frac")
                     is not None), default=None)),
        }
        rec["status"] = "probed"
    except Exception as exc:                      # noqa: BLE001
        rec["status"] = "probe_error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["gates"] = {
            "ok": False, "reasons": ["probe_exception"],
            "error": rec["error"],
        }
    return rec


def _write_map_mosaic(probes: list[dict], out_dir: Path,
                      map_name: str) -> dict | None:
    items = []
    for rec in probes:
        segs = rec.get("segments") or []
        first = segs[0] if segs else rec
        prev = first.get("preview") or rec.get("preview") or {}
        path = None
        if prev.get("path"):
            path = ROOT / prev["path"]
        if path is not None and Path(path).is_file():
            m = first.get("metrics") or rec.get("metrics") or {}
            r0 = first.get("road0_summary") or {}
            label = (f"{rec['probe_id']} {rec['road_id']} "
                     f"rf={m.get('road_frac')} "
                     f"rp50={m.get('road_luma_p50')} "
                     f"bp50={m.get('bg_luma_p50')} "
                     f"r0min={r0.get('min_foreground_center_road_frac')} "
                     f"ok={rec.get('gates', {}).get('ok')}")
            items.append((label, Path(path)))
    if not items:
        return None
    path = out_dir / f"mosaic_{map_key(map_name)}.png"
    sha = make_mosaic(items, path)
    return {"path": rel_posix(path), "sha256": sha, "tiles": len(items)}


def _validate_registry_for_prescreen(registry_path: Path) -> tuple[dict, str]:
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if registry.get("schema") not in (
            "native536-p1-exclusion-registry-v1",
            "native536-p1-exclusion-registry-v2",
            "native536-p1-exclusion-registry-v3"):
        raise SystemExit("[prescreen] unexpected registry schema")
    sidecar = registry_path.with_suffix(".sha256")
    reg_sha = v1.sha256_file(registry_path)
    if sidecar.is_file():
        side = sidecar.read_text(encoding="utf-8").strip().split()[0]
        if side != reg_sha:
            raise SystemExit("[prescreen] registry sidecar SHA mismatch")
    return registry, reg_sha


def run_discovery(args) -> dict:
    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(
            f"[prescreen] refusing to overwrite non-empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    registry_path = args.registry.resolve()
    registry, reg_sha = _validate_registry_for_prescreen(registry_path)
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
                snap, groups, data = _map_common(
                    ctx, map_name, out_dir)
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
                    1 for r in record_by_rid.values()
                    if r["geometry_ok"])
                materials = {}
                for r in record_by_rid.values():
                    mat = str(r.get("material") or "")
                    materials[mat] = materials.get(mat, 0) + 1
                entry["material_counts"] = materials
                fail_counts: dict[str, int] = {}
                for r in record_by_rid.values():
                    for fail in r.get("failures") or []:
                        key = (fail.split("_below_")[0]
                               if "_below_" in fail
                               else fail.split("_at_node")[0])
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
                    print(f"[prescreen] {mkey} probe {ci + 1}/"
                          f"{len(chosen)} road={road['road_id']} "
                          f"len={road['polyline_length_m']}", flush=True)
                    rec = _probe_map_group(
                        ctx, road, probe, out_dir, args, env_cache)
                    rec["probe_index"] = ci
                    probes.append(rec)
                    all_probes.append(rec)
                entry["probes"] = probes
                entry["preview_mosaic"] = _write_map_mosaic(
                    probes, out_dir, map_name)
                entry["status"] = "completed"
                print(f"[prescreen] {mkey} completed: candidates="
                      f"{len(chosen)} gates_ok="
                      f"{sum(1 for p in probes if (p.get('gates') or {}).get('ok'))}",
                      flush=True)
        except Exception as exc:                  # noqa: BLE001
            entry["status"] = "error"
            entry["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[prescreen] map={map_name} ERROR: {entry['error']}",
                  flush=True)
        report = {
            "schema": SCHEMA,
            "mode": "discovery",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "script": {"path": rel_posix(Path(__file__)),
                       "sha256": v1.sha256_file(Path(__file__))},
            "registry": {"path": rel_posix(registry_path),
                         "sha256": reg_sha},
            "guardrails": {"version": guardrails.SCHEMA},
            "multi_segment": {
                "sampling": list(SEGMENT_NAMES),
                "fractions": dict(SEGMENT_FRACTIONS),
                "min_steps_per_segment": MIN_STEP_COUNT,
                "min_step_disp_m": MIN_STEP_DISP_M,
            },
            "note": legacy._random_map_note(),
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
        raise SystemExit(
            f"[prescreen] refusing to overwrite non-empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = args.probe_spec.resolve()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    probes_in = validate_probe_spec(spec)
    registry_path = args.registry.resolve()
    registry, reg_sha = _validate_registry_for_prescreen(registry_path)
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
                snap, groups, data = _map_common(
                    ctx, map_name, out_dir)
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
                                map_name=mkey, rid=rid,
                                nodes=data["nodes"],
                                heights=data["heights"],
                                indices=indices,
                                trees=data["trees"], ex_roads=ex_r,
                                ex_positions=ex_p,
                                raw_meta=ctx["raw_meta"].get(rid))
                        road_cache[rid] = road_rec
                    road = dict(road_cache[rid])
                    if probe.get("start_node_index") is not None:
                        indices = groups.get(rid) or []
                        if indices:
                            direction = int(
                                probe.get("start_direction") or 1)
                            start, errs = start_pose_at(
                                data["nodes"], data["heights"],
                                indices,
                                int(probe["start_node_index"]), direction)
                            road["start"] = start
                            road["start_errors"] = errs
                            if errs:
                                road["geometry_ok"] = False
                                road["failures"] = list(
                                    road.get("failures") or []) + errs
                    entry["roads"][rid] = road
                    target_id = (
                        probe.get("target_id") or probe["probe_id"])
                    target_meta.setdefault(target_id, {
                        "id": target_id,
                        "asset": probe.get("asset", ""),
                        "stratum": probe.get("stratum", ""),
                        "map": mkey, "road_id": rid,
                    })
                    if rid in groups and not road.get(
                            "road_points_registered"):
                        road["road_points_registered"] = True
                        pts = data["nodes"][
                            np.asarray(groups[rid], dtype=int)]
                        target_points[target_id] = {
                            "id": target_id, "map": mkey,
                            "road_id": rid,
                            "points": pts.tolist(),
                        }
                env_cache = {}
                probes = []
                for ci, probe in enumerate(map_probes):
                    road = entry["roads"][probe["road_id"]]
                    print(f"[prescreen] {mkey} probe "
                          f"{probe['probe_id']} road={probe['road_id']} "
                          f"tod={probe['tod']} "
                          f"hl={probe['headlights']}", flush=True)
                    rec = _probe_map_group(
                        ctx, road, probe, out_dir, args, env_cache)
                    rec["probe_index"] = ci
                    rec["selected"] = bool(probe.get("selected"))
                    probes.append(rec)
                    all_probes.append(rec)
                entry["probes"] = probes
                entry["preview_mosaic"] = _write_map_mosaic(
                    probes, out_dir, map_name)
                entry["status"] = "completed"
                print(f"[prescreen] {mkey} probe-spec completed "
                      f"probes={len(probes)}", flush=True)
        except Exception as exc:                  # noqa: BLE001
            entry["status"] = "error"
            entry["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[prescreen] map={map_name} ERROR: "
                  f"{entry['error']}", flush=True)
        for road in (entry.get("roads") or {}).values():
            road.pop("road_points_registered", None)
        progress = {
            "schema": SCHEMA, "mode": "probe_spec",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "script": {"path": rel_posix(Path(__file__)),
                       "sha256": v1.sha256_file(Path(__file__))},
            "registry": {"path": rel_posix(registry_path),
                         "sha256": v1.sha256_file(registry_path)},
            "probe_spec": {"path": rel_posix(spec_path),
                           "sha256": v1.sha256_file(spec_path)},
            "guardrails": {"version": guardrails.SCHEMA},
            "maps": maps_out,
        }
        write_json(out_dir / "probes_report.partial.json", progress)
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
        "guardrails": {"version": guardrails.SCHEMA},
        "multi_segment": {
            "sampling": list(SEGMENT_NAMES),
            "fractions": dict(SEGMENT_FRACTIONS),
            "min_steps_per_segment": MIN_STEP_COUNT,
            "min_step_disp_m": MIN_STEP_DISP_M,
        },
        "note": legacy._random_map_note(),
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
            raise PrescreenError(
                f"duplicate/empty review target_id: {tid!r}")
        out[tid] = row
    return out


def _segment_coverage_failures(rec: dict, tid: str) -> list[str]:
    failures = []
    segs = rec.get("segments")
    if not isinstance(segs, list) or not segs:
        return [f"{tid}: multi-segment results missing"]
    names = [str(s.get("segment") or "") for s in segs]
    if sorted(names) != sorted(SEGMENT_NAMES):
        failures.append(
            f"{tid}: segments {sorted(names)} != {sorted(SEGMENT_NAMES)}")
    for seg in segs:
        name = str(seg.get("segment") or "")
        tag = f"{tid}:{name}"
        if seg.get("status") != "probed":
            failures.append(f"{tag}: segment status={seg.get('status')}")
        seg_gate = seg.get("gates") or {}
        if not seg_gate.get("ok"):
            failures.append(
                f"{tag}: segment gates failed: {seg_gate.get('reasons')}")
        drive = seg.get("drive_result") or {}
        disps = [d for d in (drive.get("displacements_m") or [])
                 if _float_or_none(d) is not None]
        if drive.get("ok") is not True:
            failures.append(f"{tag}: segment drive_result not ok")
        if len(disps) < MIN_STEP_COUNT or any(
                float(d) < MIN_STEP_DISP_M for d in disps):
            failures.append(
                f"{tag}: drive coverage requires >={MIN_STEP_COUNT} "
                f"steps each >={MIN_STEP_DISP_M:g}m")
        sample_steps = [
            s for s in (seg.get("drive_lane_samples") or [])
            if str(s.get("stage") or "").startswith("step_")]
        if len(sample_steps) < MIN_STEP_COUNT or not all(
                bool(s.get("ok"))
                for s in seg.get("drive_lane_samples") or []):
            failures.append(
                f"{tag}: lane-pose samples incomplete or failed")
        r0 = seg.get("road0_summary") or {}
        if int(r0.get("frames_checked") or 0) <= 0:
            failures.append(f"{tag}: road0 diagnostic missing")
        if int(r0.get("frames_suspect") or 0) != 0:
            failures.append(f"{tag}: road0 truncation suspect")
        if not (seg.get("preview") or {}).get("sha256"):
            failures.append(f"{tag}: segment preview missing")
    return failures


def finalize_selection(args) -> dict:
    verify_path = args.finalize_verify.resolve()
    verify = json.loads(verify_path.read_text(encoding="utf-8"))
    if verify.get("schema") != SCHEMA or \
            verify.get("mode") != "probe_spec":
        raise SystemExit(
            "[prescreen] finalize requires a prescreen-v2 probe-spec report")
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
        if not review.get("visual_ok") or \
                not review.get("stratum_match"):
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
            failures.append(
                f"{tid}: selected probe status={rec.get('status')}")
        if not gates.get("ok"):
            failures.append(
                f"{tid}: selected probe gates failed: "
                f"{gates.get('reasons')}")
        failures.extend(_segment_coverage_failures(rec, tid))
        if rec.get("stratum") != (
                reviews[tid].get("stratum") or rec.get("stratum")):
            if reviews[tid].get("stratum") and \
                    reviews[tid]["stratum"] != rec.get("stratum"):
                failures.append(f"{tid}: visual review stratum mismatch")
        if not (rec.get("preview") or {}).get("sha256"):
            failures.append(f"{tid}: selected probe preview missing")
        selected[tid] = rec
    if failures:
        raise SystemExit(
            "[prescreen] finalize failed: " + "; ".join(failures))
    report = dict(verify)
    report["schema"] = FINAL_SCHEMA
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
            "segments": [
                {
                    "segment": s.get("segment"),
                    "route_fraction": s.get("route_fraction"),
                    "gates_ok": bool((s.get("gates") or {}).get("ok")),
                    "preview": s.get("preview"),
                } for s in selected[tid].get("segments") or []],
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
        segments_summary = []
        for seg in rec.get("segments") or []:
            sg = seg.get("gates") or {}
            sm = seg.get("metrics") or {}
            segments_summary.append({
                "segment": seg.get("segment"),
                "route_fraction": seg.get("route_fraction"),
                "start": seg.get("start"),
                "status": seg.get("status"),
                "gates_ok": bool(sg.get("ok")),
                "gates": sg,
                "metrics": {
                    "road_frac": sm.get("road_frac"),
                    "road_luma_p50": sm.get("road_luma_p50"),
                    "bg_luma_p50": sm.get("bg_luma_p50"),
                    "bg_luma_p90": sm.get("bg_luma_p90"),
                    "line_px": sm.get("line_px"),
                    "line_px_lower": sm.get("line_px_lower"),
                    "line_px_left": sm.get("line_px_left"),
                    "line_lower_x_median": sm.get("line_lower_x_median"),
                    "center_straddle_frac": sm.get(
                        "center_straddle_frac"),
                },
                "road0_summary": seg.get("road0_summary"),
                "drive_result": seg.get("drive_result"),
                "drive_lane_samples": seg.get("drive_lane_samples"),
                "headlights_verified": seg.get("headlights_verified"),
                "preview": seg.get("preview"),
            })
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
                "road0_summary": rec.get("road0_summary"),
                "multi_segment": {
                    "sampling": list(SEGMENT_NAMES),
                    "fractions": dict(SEGMENT_FRACTIONS),
                    "min_steps_per_segment": MIN_STEP_COUNT,
                    "min_step_disp_m": MIN_STEP_DISP_M,
                    "guardrails_version": guardrails.SCHEMA,
                },
                "segments": segments_summary,
                "notes": probe.get("notes", ""),
            },
            "notes": str(reviews[tid].get("notes") or ""),
        })
    spec_blob = {
        "schema": RESERVED_TARGETS_SCHEMA,
        "locked_before_pilot": True,
        "note": ("P1 replacement targets selected by read-only prescreen-v2 "
                 "with start/mid/end multi-segment sampling, guardrails-v2 "
                 "lane gates and ROAD=0 truncation diagnostic; all hard "
                 "gates, segment lane-pose samples and visual review are "
                 "pinned in prescreen_report SHA."),
        "targets": spec_targets,
    }
    spec_path = args.reserved_spec_out.resolve()
    if spec_path.exists():
        raise SystemExit(
            f"[prescreen] refusing to overwrite {spec_path}")
    write_json(spec_path, spec_blob)
    print(f"[prescreen] wrote {final_path} sha256={final_sha}")
    print(f"[prescreen] wrote {spec_path} targets={len(spec_targets)}")
    return report


def merge_probe_reports(report_paths: list[Path], probe_spec_path: Path,
                        out_dir: Path) -> dict:
    report_paths = [Path(p).resolve() for p in report_paths]
    probe_spec_path = Path(probe_spec_path).resolve()
    out_dir = Path(out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(
            f"[prescreen] refusing to overwrite non-empty: {out_dir}")
    spec = json.loads(probe_spec_path.read_text(encoding="utf-8"))
    probes_in = validate_probe_spec(spec)
    reports = []
    for rp in report_paths:
        blob = json.loads(rp.read_text(encoding="utf-8"))
        if blob.get("schema") != SCHEMA or \
                blob.get("mode") != "probe_spec":
            raise PrescreenError(f"not a prescreen-v2 probe-spec report: {rp}")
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
            groups = road_groups_from_node_roads(
                blob.get("node_roads") or [])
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
        "guardrails": {"version": guardrails.SCHEMA},
        "multi_segment": {
            "sampling": list(SEGMENT_NAMES),
            "fractions": dict(SEGMENT_FRACTIONS),
            "min_steps_per_segment": MIN_STEP_COUNT,
            "min_step_disp_m": MIN_STEP_DISP_M,
        },
        "note": legacy._random_map_note(),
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
                                "exclusion_registry_v6.json")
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
                    help="max step attempts per segment to collect "
                         "full-route samples")
    ap.add_argument("--drive-samples", type=int, default=8,
                    help="minimum per-step lane-pose samples per segment "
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
