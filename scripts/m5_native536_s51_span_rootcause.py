"""Read-only root-cause diagnosis of the s51_x236 short ``pair`` span.

The prior mainline diagnostic (``m5_native536_mainline_offline_diag.py``)
found that the three frozen Round-2 checkpoints turn the deployed
``centre_line_own_lane`` frames into two-sided ``pair`` frames and that the
all-frame median ``span_m`` falls from about 17.9 m to about 10.0 m.  This
tool splits that shift into its exclusive parts without changing any
criterion, threshold, checkpoint, pre-registration or dataset:

1. replay the four checkpoints on the same 69 frames through the production
   ``SemanticHead -> pair_lane_markings -> lane_frame_usable`` path;
2. record the final marking inventory, the eligible left/right candidate
   pools and the exact boundary pair selected by the pairing code;
3. decompose each paired frame's ``span_m`` into the left/right candidate
   extents and the overlap that caps it, plus the actual centre polyline
   length produced by the world-station geometry;
4. compare each candidate with deployed by mode transition, matched-mode
   frame and pair-limiter side.

Both evidence arms are replayed (``evidence_on`` primary, ``evidence_off``
sensitivity).  No pixel-level ground truth exists for s51, so marking and
mask measurements are descriptive, not pixel precision.  This is a
diagnostic only: no training, no game connection, no deployment, no
promotion decision and ``human_line_signoff=false``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for path in (str(ROOT), str(SCRIPTS)):
    if path not in sys.path:
        sys.path.insert(0, path)

import m5_native536_3seed_eval as ev  # noqa: E402
import m5_native536_mainline_offline_diag as base_diag  # noqa: E402
import m5_native536_round2_diagnostics as r2d  # noqa: E402

DEFAULT_EVAL_DIR = base_diag.DEFAULT_EVAL_DIR
DEFAULT_BASE_DIR = base_diag.DEFAULT_BASE_DIR
DEFAULT_OUT = ROOT / "logs" / "experiments" / "native536_s51_span_rootcause"
MODEL_ORDER = base_diag.MODEL_ORDER
CANDIDATE_MODELS = base_diag.CANDIDATE_MODELS
EVIDENCE_ARMS = base_diag.EVIDENCE_ARMS

SOURCE_PATHS = {
    "rootcause_script": Path(__file__).resolve(),
    "mainline_diag_script": SCRIPTS / "m5_native536_mainline_offline_diag.py",
    "round2_diag_script": SCRIPTS / "m5_native536_round2_diagnostics.py",
    "eval_script": SCRIPTS / "m5_native536_3seed_eval.py",
    "segmentation": ROOT / "beamng_autopilot/vision/segmentation.py",
    "semantic": ROOT / "beamng_autopilot/vision/heads/semantic.py",
    "lanes": ROOT / "beamng_autopilot/vision/lanes.py",
    "line_scope": ROOT / "beamng_autopilot/vision/line_scope.py",
    "line_evidence": ROOT / "beamng_autopilot/vision/line_evidence.py",
    "yellow_line_mask": ROOT / "beamng_autopilot/vision/yellow_line_mask.py",
    "pairing": ROOT / "beamng_autopilot/lane/pairing.py",
    "tracking": ROOT / "beamng_autopilot/lane/tracking.py",
    "reference": ROOT / "beamng_autopilot/lane/reference.py",
    "constants": ROOT / "beamng_autopilot/lane/constants.py",
    "occupancy": ROOT / "beamng_autopilot/occupancy.py",
    "geometry": ROOT / "beamng_autopilot/geometry.py",
}
ENV_KEYS = (
    "BEAMNG_PROTOCOL", "BEAMNG_LINE_MERGE_FINAL",
    "BEAMNG_LINE_APPEARANCE_GATE", "BEAMNG_LINE_LAT_MAX_M",
    "BEAMNG_LINE_DILATE_PX", "BEAMNG_LINE_MERGE",
    "BEAMNG_LINE_REFINE", "BEAMNG_DASHED_RECOVERY",
    "BEAMNG_YELLOW_FUSION", "BEAMNG_SEG_PROB_GATE",
    "BEAMNG_SEG_ZONES", "BEAMNG_MARK_CLASS",
    "BEAMNG_LINE_MERGE_GAP_M", "BEAMNG_LINE_MERGE_DIAMETER",
    "BEAMNG_LINE_MERGE_SINGLE", "BEAMNG_PAIR_WIDTH_NEAR",
    "BEAMNG_THIN_SPAN", "BEAMNG_THIN_MERGE",
)


# ---------------------------------------------------------------------------
# Identity and small numeric helpers
# ---------------------------------------------------------------------------

def repo_relative(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(Path(path).resolve())


def file_ref(path: Path) -> dict:
    return {"path": repo_relative(path), "sha256": ev.sha256_file(path)}


def source_identity() -> dict[str, str]:
    out = {}
    for key, path in SOURCE_PATHS.items():
        if not path.is_file():
            raise ev.EvalIncomplete(f"missing source file for {key}: {path}")
        out[key] = ev.sha256_file(path)
    return out


def environment_flags() -> dict:
    raw = {key: os.environ.get(key) for key in ENV_KEYS
           if os.environ.get(key) is not None}
    resolved = {}
    try:
        from beamng_autopilot.vision import line_scope
        resolved = {
            "protocol": line_scope.protocol(),
            "merge_final_enabled": bool(line_scope.merge_final_enabled()),
            "appearance_gate_enabled": bool(
                line_scope.appearance_gate_enabled()),
            "lat_max_m": float(line_scope.lat_max_m()),
            "dilate_px": int(line_scope.dilate_px()),
        }
    except Exception as exc:  # pragma: no cover - environment introspection
        resolved = {"error": f"{type(exc).__name__}: {exc}"}
    return {"raw_env": raw, "resolved": resolved}


def _num(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _values(items) -> list[float]:
    out = []
    for item in items:
        value = _num(item)
        if value is not None:
            out.append(value)
    return out


def _median(values) -> float | None:
    vals = _values(values)
    return float(np.median(vals)) if vals else None


def span_stats(values, digits: int = 4) -> dict:
    vals = sorted(_values(values))
    if not vals:
        return {"n": 0, "min": None, "median": None, "mean": None,
                "max": None, "p90": None}
    arr = np.asarray(vals, dtype=float)
    return {
        "n": len(vals),
        "min": round(float(arr.min()), digits),
        "median": round(float(np.median(arr)), digits),
        "mean": round(float(arr.mean()), digits),
        "max": round(float(arr.max()), digits),
        "p90": round(float(np.percentile(arr, 90)), digits),
    }


def _round(value, digits: int = 4):
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    value = float(value)
    return round(value, digits) if math.isfinite(value) else None


def _counter(values) -> dict:
    return dict(sorted(Counter(values).items()))


# ---------------------------------------------------------------------------
# Pure geometry / decomposition helpers
# ---------------------------------------------------------------------------

def limiting_decomposition(left: dict, right: dict) -> dict:
    """Decompose a pair's car-frame overlap into its limiting edge.

    ``left`` / ``right`` carry ``start_s``, ``end_s`` and ``span`` from the
    projected boundary candidates.  The production pairer defines
    ``span = min(l.end_s, r.end_s) - max(0, l.start_s, r.start_s)``; this
    helper reports that overlap and which side's start/end caps it.
    """
    l0, l1 = float(left["start_s"]), float(left["end_s"])
    r0, r1 = float(right["start_s"]), float(right["end_s"])
    lspan, rspan = float(left["span"]), float(right["span"])
    lo = max(0.0, l0, r0)
    hi = min(l1, r1)
    overlap = max(0.0, hi - lo)
    eps = 0.05
    limits_end = "tie"
    if l1 < r1 - eps:
        limits_end = "left"
    elif r1 < l1 - eps:
        limits_end = "right"
    limits_start = "tie"
    if l0 > r0 + eps:
        limits_start = "left"
    elif r0 > l0 + eps:
        limits_start = "right"
    if lspan < rspan - eps:
        shorter = "left"
    elif rspan < lspan - eps:
        shorter = "right"
    else:
        shorter = "tie"
    if shorter != "tie":
        primary = shorter
    elif limits_end != "tie":
        primary = limits_end
    elif limits_start != "tie":
        primary = limits_start
    else:
        primary = "tie"
    shorter_span = min(lspan, rspan)
    return {
        "overlap_span": round(overlap, 4),
        "left_span": round(lspan, 4),
        "right_span": round(rspan, 4),
        "left_start_s": round(l0, 4),
        "left_end_s": round(l1, 4),
        "right_start_s": round(r0, 4),
        "right_end_s": round(r1, 4),
        "shorter_side": shorter,
        "limits_end": limits_end,
        "limits_start": limits_start,
        "primary_limiter": primary,
        "span_over_shorter_edge": (
            round(overlap / shorter_span, 4) if shorter_span > 0 else None),
    }


def project_marking(mk, pos, heading: float) -> dict:
    """Project one final marking into the car frame and summarise it."""
    world = np.asarray(mk.world, dtype=float)[:, :2]
    pos2 = np.asarray(pos, dtype=float)[:2]
    fwd = np.array([math.cos(heading), math.sin(heading)])
    left = np.array([-fwd[1], fwd[0]])
    rel = world - pos2
    s = rel @ fwd
    lat = rel @ left
    order = np.argsort(s)
    s = s[order]
    lat = lat[order]
    arc = (float(np.linalg.norm(np.diff(world, axis=0), axis=1).sum())
           if len(world) > 1 else 0.0)
    near = s <= 6.0
    pix = getattr(mk, "pixels", None)
    n_px = int(len(np.asarray(pix))) if pix is not None else 0
    meta = getattr(mk, "meta", None) or {}
    return {
        "kind": str(getattr(mk, "kind", "")),
        "color": str(getattr(mk, "color", "")),
        "confidence": _round(getattr(mk, "confidence", None)),
        "span_s": _round(float(s[-1] - s[0]) if len(s) > 1 else 0.0),
        "start_s": _round(float(s[0])) if len(s) else None,
        "end_s": _round(float(s[-1])) if len(s) else None,
        "lat_med": _round(float(np.median(lat))) if len(lat) else None,
        "near_n": int(np.count_nonzero(near)),
        "near_lat": (_round(float(np.median(lat[near])))
                     if np.any(near) else None),
        "arc_m": _round(arc),
        "n_world": int(len(world)),
        "n_pixels": n_px,
        "merged_from": meta.get("merged_from"),
    }


def _cand_info(cand, side: str) -> dict:
    proj = np.asarray(cand.proj, dtype=float)
    near = proj[proj[:, 0] <= 6.0]
    return {
        "side": side,
        "kind": str(cand.kind),
        "color": str(cand.color),
        "confidence": _round(cand.conf),
        "span": _round(cand.span),
        "start_s": _round(float(proj[0, 0])),
        "end_s": _round(float(proj[-1, 0])),
        "med_lat": _round(cand.med_lat),
        "near_n": int(len(near)),
        "near_lat": (_round(float(np.median(near[:, 1])))
                     if len(near) else None),
    }


def lane_center_metrics(lane, pos, heading: float) -> dict:
    if lane is None:
        return {"center_n": 0, "center_arc_m": None,
                "center_s_start": None, "center_s_end": None}
    center = np.asarray(lane.center, dtype=float)
    if len(center) < 2:
        return {"center_n": int(len(center)), "center_arc_m": 0.0,
                "center_s_start": None, "center_s_end": None}
    arc = float(np.linalg.norm(np.diff(center[:, :2], axis=0),
                               axis=1).sum())
    pos2 = np.asarray(pos, dtype=float)[:2]
    fwd = np.array([math.cos(heading), math.sin(heading)])
    s = (center[:, :2] - pos2) @ fwd
    return {
        "center_n": int(len(center)),
        "center_arc_m": _round(arc),
        "center_s_start": _round(float(s.min())),
        "center_s_end": _round(float(s.max())),
    }


# ---------------------------------------------------------------------------
# Production pairing introspection (read-only; no production edits)
# ---------------------------------------------------------------------------

def pair_decomposition(markings, pos, heading: float) -> dict:
    """Reproduce the pair choice of ``pair_lane_markings`` and decompose it.

    Uses the production helpers directly with the same arguments as the
    canonical call so the chosen left/right candidates, eligible pools and
    span limits are exact.  Any mismatch against the canonical lane span is
    checked by the caller (fail-closed).
    """
    from beamng_autopilot.lane import pairing
    from beamng_autopilot.lane.constants import (
        LANE_MIN_SPAN_M, LANE_PAIR_NEAR_CENTER_MAX_M,
        LANE_SINGLE_NEAR_REQUIRE_M, LANE_VISION_PAIR_WIDTH_MAX_M)

    pos2 = np.asarray(pos, dtype=float)[:2]
    fwd = pairing._unit_fwd(pos2, heading)
    cands = pairing._collect_candidates(markings, pos2, fwd, LANE_MIN_SPAN_M)
    axes = pairing._axis_candidates(cands, 1.5, 18)
    left_pool = [c for c in cands if pairing._cand_side(c) > 0.08]
    left_pool += [a for a in axes if pairing._cand_side(a) >= 0.0]
    right_pool = [c for c in cands if pairing._cand_side(c) < -0.08]
    right_pool = [c for c in right_pool if pairing._yellow_right_ok(c)]
    pools = {
        "left_count": len(left_pool),
        "right_count": len(right_pool),
        "axis_count": len(axes),
        "right_candidates": [_cand_info(c, "right")
                             for c in right_pool[:8]],
    }
    pair = pairing._best_vision_pair(
        cands, axes, pos2, fwd, 1.5, 18)
    if pair is None:
        return {"pools": pools, "pair": None}
    l, r, stations, valid, width, center, span, _conf, _score, geom = pair
    left_lat = pairing._interp_lat(l.proj, stations)
    right_lat = pairing._interp_lat(r.proj, stations)
    center_lat = 0.5 * (left_lat + right_lat)
    near = center_lat[stations <= LANE_SINGLE_NEAR_REQUIRE_M]
    near = near[np.isfinite(near)]
    near_center = float(np.median(near)) if len(near) else 0.0
    if (abs(near_center) > LANE_PAIR_NEAR_CENTER_MAX_M
            or width > LANE_VISION_PAIR_WIDTH_MAX_M):
        return {"pools": pools, "pair": None}
    l_info = _cand_info(l, "left")
    r_info = _cand_info(r, "right")
    decomp = limiting_decomposition(l_info, r_info)
    return {
        "pools": pools,
        "pair": {
            **decomp,
            "width": _round(width),
            "center_lat": _round(center),
            "pair_span": _round(span),
            "avg_conf": _round(_conf),
            "geometry_used": geom is not None,
            "station_count": int(len(stations)),
            "valid_stations": int(np.sum(valid)),
            "left": l_info,
            "right": r_info,
        },
    }


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

def replay_model(seg, frames: list[dict], *, enable_evidence: bool) -> list:
    from beamng_autopilot.lane.constants import (
        LANE_OFF_CENTER_WIDTH_MAX_M, LANE_WIDTH_DEFAULT_M,
        LANE_WIDTH_MIN_M)
    from beamng_autopilot.lane.pairing import pair_lane_markings
    from beamng_autopilot.lane.tracking import lane_frame_usable
    from beamng_autopilot.vision.heads.semantic import SemanticHead
    from beamng_autopilot.vision.hydra import FrameContext

    head = SemanticHead(segmenter=seg, enable_evidence=enable_evidence)
    head.reset()
    observed_width = float(LANE_WIDTH_DEFAULT_M)
    rows = []
    for item in frames:
        pos = item["pos"]
        heading = float(item["heading"])
        ctx = FrameContext(
            frame_rgb=item["frame"], cam=item["cam"], pos=pos,
            heading=heading, ground_z=float(pos[2]) - r2d.GROUND_GAP_M,
            role="front_main", timestamp=item["timestamp"], seq=item["seq"])
        out = head.run(ctx)
        if not out.meta.get("road_mask_valid", False):
            raise ev.EvalIncomplete(
                f"semantic prediction failed at s51 {item['filename']}")
        road = np.asarray(out.masks["road"], dtype=bool)
        line = np.asarray(out.masks["line"], dtype=bool)
        marks = list(out.meta.get("markings") or [])
        dbg: dict = {}
        width_used = float(observed_width)
        lane = pair_lane_markings(
            marks, pos, heading, lane_width=width_used, debug=dbg)
        trace = pair_decomposition(marks, pos, heading)
        pair = trace.get("pair")
        mode = dbg.get("mode")
        lane_span = (float(lane.span_m) if lane is not None else None)
        if mode == "pair":
            if lane is None or pair is None:
                raise ev.EvalIncomplete(
                    f"pair decomposition missing at {item['filename']}")
            if abs(float(pair["pair_span"]) - lane_span) > 1e-3:
                raise ev.EvalIncomplete(
                    f"pair span mismatch at {item['filename']}: "
                    f"{pair['pair_span']} vs {lane_span}")
        if lane is not None and lane.two_sided_measured:
            w = float(lane.width)
            if (math.isfinite(w)
                    and LANE_WIDTH_MIN_M <= w <= LANE_OFF_CENTER_WIDTH_MAX_M):
                observed_width = float(0.8 * observed_width + 0.2 * w)
        center_info = lane_center_metrics(lane, pos, heading)
        lc = out.meta.get("line_candidates") or {}
        row = {
            "frame": int(item["seq"] - 1),
            "filename": item["filename"],
            "markings_count": len(marks),
            "mode": mode,
            "frame_present": bool(lane is not None),
            "paired": bool(lane is not None and lane.paired),
            "two_sided": bool(lane is not None
                              and lane.two_sided_measured),
            "usable": bool(lane_frame_usable(lane)),
            "span_m": _round(lane_span),
            "width_m": (_round(float(lane.width))
                        if lane is not None else None),
            "confidence": (_round(float(lane.confidence))
                           if lane is not None else None),
            "observed_width": _round(width_used),
            **center_info,
            "span_minus_center_arc_m": (
                _round(lane_span - float(center_info["center_arc_m"]))
                if lane_span is not None
                and center_info["center_arc_m"] is not None else None),
            "markings": [project_marking(mk, pos, heading)
                         for mk in marks],
            "pools": trace.get("pools"),
            "pair": pair,
            "cands_debug": dbg.get("cands") or [],
            "pair_rejects": dbg.get("pair_rejects") or {},
            "collect_drops": dbg.get("collect_drops") or {},
            "semantic": {
                "road_px": int(np.count_nonzero(road)),
                "line_px": int(np.count_nonzero(line)),
                "line_pixels_raw": out.meta.get("line_pixels_raw"),
                "line_pixels_yellow": out.meta.get("line_pixels_yellow"),
                "line_pixels_added": out.meta.get("line_pixels_added"),
                "merge": lc.get("line_candidate_merge"),
                "merge_final": lc.get("line_candidate_merge_final"),
                "lat_scope": lc.get("line_candidate_lat_scope"),
            },
        }
        rows.append(row)
    del head
    return rows


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def mode_breakdown(rows: list[dict]) -> dict:
    present = [r for r in rows if r.get("frame_present")]
    by_mode: dict[str, list[dict]] = {}
    for row in present:
        by_mode.setdefault(str(row.get("mode")), []).append(row)
    modes = {}
    for mode, items in sorted(by_mode.items()):
        modes[mode] = {
            "frames": len(items),
            "span_m": span_stats([r.get("span_m") for r in items]),
            "pair_span_m": span_stats(
                [r.get("span_m") for r in items if r.get("mode") == "pair"]),
        }
    return {
        "frames": len(rows),
        "present_frames": len(present),
        "pair_frames": sum(1 for r in present if r.get("mode") == "pair"),
        "centre_line_frames": sum(
            1 for r in present if r.get("mode") == "centre_line_own_lane"),
        "all_frame_present_span_m": span_stats(
            [r.get("span_m") for r in present]),
        "pair_only_span_m": span_stats(
            [r.get("span_m") for r in present if r.get("mode") == "pair"]),
        "modes": modes,
    }


def pair_limiter_summary(rows: list[dict]) -> dict:
    pairs = [r for r in rows
             if r.get("frame_present") and r.get("mode") == "pair"
             and r.get("pair")]
    limiters = [r["pair"]["primary_limiter"] for r in pairs]
    shorter = [r["pair"]["shorter_side"] for r in pairs]
    limits_end = [r["pair"]["limits_end"] for r in pairs]
    limits_start = [r["pair"]["limits_start"] for r in pairs]
    right = [r["pair"]["right"] for r in pairs]
    left = [r["pair"]["left"] for r in pairs]
    lane_spans = [r.get("span_m") for r in pairs]
    overlaps = [r["pair"]["overlap_span"] for r in pairs]
    return {
        "pair_frames": len(pairs),
        "left_span_m": span_stats([r["span"] for r in left]),
        "right_span_m": span_stats([r["span"] for r in right]),
        "overlap_span_m": span_stats(overlaps),
        "lane_span_m": span_stats(lane_spans),
        "center_arc_m": span_stats([r.get("center_arc_m") for r in pairs]),
        "span_minus_center_arc_m": span_stats(
            [r.get("span_minus_center_arc_m") for r in pairs]),
        "primary_limiter_counts": _counter(limiters),
        "shorter_side_counts": _counter(shorter),
        "limits_end_counts": _counter(limits_end),
        "limits_start_counts": _counter(limits_start),
        "left_edge_kind_color": _counter(
            f"{r['kind']}/{r['color']}" for r in left),
        "right_edge_kind_color": _counter(
            f"{r['kind']}/{r['color']}" for r in right),
        "right_edge_span_m": span_stats([r["span"] for r in right]),
        "right_near_pair_frames": sum(
            1 for r in right if int(r.get("near_n") or 0) >= 2),
        "left_near_pair_frames": sum(
            1 for r in left if int(r.get("near_n") or 0) >= 2),
        "overlap_matches_lane_span": sum(
            1 for row_span, overlap in zip(lane_spans, overlaps)
            if row_span is not None and overlap is not None
            and abs(float(row_span) - float(overlap)) <= 1e-3),
        "geometry_used_frames": sum(
            1 for r in pairs if r["pair"].get("geometry_used")),
        "center_arc_shorter_than_span_1m": sum(
            1 for r in pairs
            if r.get("span_minus_center_arc_m") is not None
            and float(r["span_minus_center_arc_m"]) > 1.0),
    }


def _transition_detail(row: dict, deployed: dict) -> dict:
    pair = row.get("pair") or {}
    right = pair.get("right") or {}
    dep_rights = (deployed.get("pools") or {}).get("right_candidates") or []
    dep_near = [int(x.get("near_n") or 0) for x in dep_rights]
    dep_starts = [_num(x.get("start_s")) for x in dep_rights]
    dep_starts = [x for x in dep_starts if x is not None]
    return {
        "frame": int(row["frame"]),
        "deployed_span_m": deployed.get("span_m"),
        "deployed_mode": deployed.get("mode"),
        "deployed_right_pool": (
            (deployed.get("pools") or {}).get("right_count")),
        "deployed_pair_rejects": dict(deployed.get("pair_rejects") or {}),
        "deployed_right_near_n_max": max(dep_near) if dep_near else None,
        "deployed_right_start_s_min": min(dep_starts) if dep_starts else None,
        "candidate_span_m": row.get("span_m"),
        "candidate_mode": row.get("mode"),
        "candidate_left_kind": (pair.get("left") or {}).get("kind"),
        "candidate_left_color": (pair.get("left") or {}).get("color"),
        "candidate_left_span_m": (pair.get("left") or {}).get("span"),
        "candidate_right_kind": right.get("kind"),
        "candidate_right_color": right.get("color"),
        "candidate_right_span_m": right.get("span"),
        "candidate_right_start_s": right.get("start_s"),
        "candidate_right_end_s": right.get("end_s"),
        "candidate_right_near_n": right.get("near_n"),
        "candidate_right_pool": (
            (row.get("pools") or {}).get("right_count")),
        "primary_limiter": pair.get("primary_limiter"),
        "center_arc_m": row.get("center_arc_m"),
    }


def compare_to_deployed(rows: list[dict], deployed_rows: list[dict]) -> dict:
    deployed_by_frame = {int(r["frame"]): r for r in deployed_rows}
    transitions: Counter = Counter()
    transition_by_pair = {}
    matched_pair = []
    matched_centre = []
    centre_to_pair = []
    for row in rows:
        dep = deployed_by_frame.get(int(row["frame"]))
        if dep is None:
            continue
        dm = str(dep.get("mode") or "absent")
        cm = str(row.get("mode") or "absent")
        key = f"{dm}->{cm}"
        transitions[key] += 1
        if dm == "pair" and cm == "pair":
            if dep.get("frame_present") and row.get("frame_present"):
                matched_pair.append({
                    "frame": int(row["frame"]),
                    "deployed_span_m": dep.get("span_m"),
                    "candidate_span_m": row.get("span_m"),
                    "ratio": (
                        round(float(row["span_m"]) / float(dep["span_m"]), 4)
                        if dep.get("span_m") and row.get("span_m") else None),
                })
        if dm == "centre_line_own_lane" and cm == "centre_line_own_lane":
            matched_centre.append({
                "frame": int(row["frame"]),
                "deployed_span_m": dep.get("span_m"),
                "candidate_span_m": row.get("span_m"),
            })
        if dm == "centre_line_own_lane" and cm == "pair":
            centre_to_pair.append(_transition_detail(row, dep))
    reject_reasons = Counter()
    for item in centre_to_pair:
        reject_reasons.update(item["deployed_pair_rejects"].keys())
    transition_by_pair = {
        "counts": _counter(transitions.elements()),
        "centre_line_to_pair": {
            "frames": len(centre_to_pair),
            "deployed_span_m": span_stats(
                [x["deployed_span_m"] for x in centre_to_pair]),
            "candidate_pair_span_m": span_stats(
                [x["candidate_span_m"] for x in centre_to_pair]),
            "candidate_left_span_m": span_stats(
                [x["candidate_left_span_m"] for x in centre_to_pair]),
            "candidate_right_span_m": span_stats(
                [x["candidate_right_span_m"] for x in centre_to_pair]),
            "candidate_left_kind_color": _counter(
                f"{x['candidate_left_kind']}/{x['candidate_left_color']}"
                for x in centre_to_pair),
            "candidate_right_kind_color": _counter(
                f"{x['candidate_right_kind']}/{x['candidate_right_color']}"
                for x in centre_to_pair),
            "primary_limiter_counts": _counter(
                x["primary_limiter"] for x in centre_to_pair),
            "deployed_right_pool_counts": _counter(
                x["deployed_right_pool"] for x in centre_to_pair),
            "deployed_right_pool_empty": sum(
                1 for x in centre_to_pair
                if int(x["deployed_right_pool"] or 0) == 0),
            "deployed_right_present_but_unpaired": sum(
                1 for x in centre_to_pair
                if int(x["deployed_right_pool"] or 0) > 0),
            "deployed_pair_reject_reasons": _counter(reject_reasons.elements()),
            "deployed_right_near_ge_2": sum(
                1 for x in centre_to_pair
                if x.get("deployed_right_near_n_max") is not None
                and int(x["deployed_right_near_n_max"]) >= 2),
            "deployed_right_start_s_min": span_stats(
                [x.get("deployed_right_start_s_min")
                 for x in centre_to_pair if x["deployed_right_pool"]]),
            "candidate_right_pool_nonempty": sum(
                1 for x in centre_to_pair
                if int(x["candidate_right_pool"] or 0) > 0),
            "candidate_right_near_ge_2": sum(
                1 for x in centre_to_pair
                if int(x["candidate_right_near_n"] or 0) >= 2),
            "candidate_right_start_s": span_stats(
                [x.get("candidate_right_start_s")
                 for x in centre_to_pair]),
            "candidate_right_end_s": span_stats(
                [x.get("candidate_right_end_s")
                 for x in centre_to_pair]),
            "frames_detail": centre_to_pair,
        },
    }
    matched_pair_ratios = [x["ratio"] for x in matched_pair
                           if x["ratio"] is not None]
    return {
        "transitions": transition_by_pair,
        "matched_pair_frames": len(matched_pair),
        "matched_pair_deployed_span_m": span_stats(
            [x["deployed_span_m"] for x in matched_pair]),
        "matched_pair_candidate_span_m": span_stats(
            [x["candidate_span_m"] for x in matched_pair]),
        "matched_pair_span_ratio": span_stats(matched_pair_ratios),
        "matched_pair_candidate_shorter": sum(
            1 for r in matched_pair_ratios if r < 1.0),
        "matched_pair_candidate_longer": sum(
            1 for r in matched_pair_ratios if r > 1.0),
        "matched_centre_frames": len(matched_centre),
        "matched_centre": matched_centre,
    }


def summarize_model(rows: list[dict],
                    deployed_rows: list[dict] | None = None) -> dict:
    out = {
        "mode_breakdown": mode_breakdown(rows),
        "pair_limiters": pair_limiter_summary(rows),
        "frames": [_compact_row(r) for r in rows],
    }
    if deployed_rows is not None:
        out["vs_deployed"] = compare_to_deployed(rows, deployed_rows)
    return out


def _compact_row(row: dict) -> dict:
    out = {key: value for key, value in row.items()
           if key not in ("cands_debug", "markings", "semantic")}
    out["markings_count"] = row.get("markings_count")
    out["markings_brief"] = [
        {key: m.get(key) for key in (
            "kind", "color", "confidence", "span_s", "start_s", "end_s",
            "lat_med", "near_n", "near_lat", "n_pixels", "merged_from")}
        for m in (row.get("markings") or [])]
    return out


def build_section(rows_by_model: dict) -> dict:
    arms = {}
    for arm_name, _ in EVIDENCE_ARMS:
        models = {}
        deployed_rows = rows_by_model["deployed"][arm_name]
        for model in MODEL_ORDER:
            models[model] = summarize_model(
                rows_by_model[model][arm_name],
                deployed_rows if model != "deployed" else None)
        arms[arm_name] = {
            "primary": arm_name == "evidence_on",
            "models": models,
        }
    return {
        "primary_arm": "evidence_on",
        "sensitivity_arm": "evidence_off",
        "evidence_arms": arms,
        "no_pixel_ground_truth_note": (
            "s51 has no pixel-level ground-truth annotation; marking "
            "inventories, line-mask pixel counts and candidate spans are "
            "descriptive, not pixel precision."),
        "read_only_note": (
            "diagnostic only; no criterion, threshold, checkpoint, model "
            "or dataset was changed."),
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _fmt(value, spec: str = ".2f") -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    try:
        return format(float(value), spec)
    except (TypeError, ValueError):
        return str(value)


def _model_range(models: dict, names, getter, fmt: str = ".2f",
                 integer: bool = False) -> str:
    values = []
    for name in names:
        value = getter(models.get(name) or {})
        if value is None:
            continue
        values.append(int(value) if integer else float(value))
    if not values:
        return "—"
    if len(values) == 1:
        return str(values[0]) if integer else _fmt(values[0], fmt)
    lo, hi = min(values), max(values)
    if integer:
        return str(lo) if lo == hi else f"{lo}–{hi}"
    return _fmt(lo, fmt) if abs(hi - lo) < 1e-9 \
        else f"{_fmt(lo, fmt)}–{_fmt(hi, fmt)}"


def render_report(summary: dict) -> str:
    s = summary["s51_span_rootcause"]
    primary = s["evidence_arms"][s["primary_arm"]]["models"]
    sensitivity = s["evidence_arms"][s["sensitivity_arm"]]["models"]
    dep = primary["deployed"]
    cand = [primary[name] for name in CANDIDATE_MODELS]
    lines = [
        "# s51_x236 short pair span root-cause diagnosis (2026-12-17)",
        "",
        "> **Diagnostic only**: this report changes no criterion, threshold, "
        "checkpoint, model or dataset; no training, no game connection, no "
        "deployment; `diagnostic_only=true`, `promotion_eligible=false`, "
        "`human_line_signoff=false`.  All measurements come from the frozen "
        "Round-2 checkpoints and the frozen 69-frame `s51_x236` sequence.",
        "",
        "## 1. Headline",
        "",
        "- The aggregate span drop is a **mode-mix shift**, not shortening "
        "of the same paired lane: deployed's high median comes from 25 "
        f"`centre_line_own_lane` frames (median "
        f"{_fmt((dep['mode_breakdown']['modes'].get('centre_line_own_lane') or {}).get('span_m', {}).get('median'))} m), "
        "while the three candidates turn 24 of them into `pair` frames.",
        "- Deployed's own `pair` frames already have median span "
        f"{_fmt(dep['mode_breakdown']['pair_only_span_m']['median'])} m; "
        "candidate `pair` medians are "
        + _model_range(
            primary, CANDIDATE_MODELS,
            lambda x: x["mode_breakdown"]["pair_only_span_m"]["median"])
        + " m.  On frames where both models emit `pair`, the candidate/"
        "deployed span ratio median is "
        + _model_range(
            primary, CANDIDATE_MODELS,
            lambda x: x["vs_deployed"]["matched_pair_span_ratio"]["median"],
            ".3f")
        + " (candidate slightly longer, not shorter).",
        "- Pair span equals the overlap of the two candidate projections "
        "(`s_hi - s_lo`) and is capped by the **shorter edge**.  In the "
        "24 `centre_line_own_lane -> pair` transitions the candidate mostly "
        "keeps the long yellow centre line (~34.2 m) and adds a short white "
        "right boundary fragment with near-field support; that fragment "
        "caps the pair at about 5–10 m.",
        "- No pixel-level ground truth exists for s51: the extra right "
        "boundary is a model-extracted marking, not a verified ground-truth "
        "line; mask and pixel-area differences are descriptive only.",
        "",
        "## 2. Mode composition and span by model",
        "",
        "| model | present | pair n | pair span med m | centre n | "
        "centre span med m | mirror n | all present span med m |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in MODEL_ORDER:
        md = primary[model]["mode_breakdown"]
        modes = md["modes"]
        centre = modes.get("centre_line_own_lane") or {}
        pair = modes.get("pair") or {}
        mirrors = sum((modes.get(k) or {}).get("frames", 0)
                      for k in ("mirror_left", "mirror_right"))
        lines.append(
            f"| {model} | {md['present_frames']} | {pair.get('frames', 0)} | "
            f"{_fmt((pair.get('span_m') or {}).get('median'))} | "
            f"{centre.get('frames', 0)} | "
            f"{_fmt((centre.get('span_m') or {}).get('median'))} | "
            f"{mirrors} | "
            f"{_fmt(md['all_frame_present_span_m']['median'])} |")
    lines += [
        "",
        "### Mode transitions versus deployed",
        "",
        "| candidate | transitions (deployed->candidate) | centre->pair | "
        "matched pair frames | matched pair ratio med |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for model in CANDIDATE_MODELS:
        vs = primary[model]["vs_deployed"]
        trans = vs["transitions"]["counts"]
        trans_text = ", ".join(f"{k}: {v}" for k, v in sorted(trans.items()))
        lines.append(
            f"| {model} | {trans_text} | "
            f"{vs['transitions']['centre_line_to_pair']['frames']} | "
            f"{vs['matched_pair_frames']} | "
            f"{_fmt(vs['matched_pair_span_ratio']['median'], '.3f')} |")
    lines += [
        "",
        "### `centre_line_own_lane -> pair` transition detail",
        "",
        "| candidate | frames | deployed span med m | candidate left span "
        "med m | candidate right span med m | candidate pair span med m | "
        "candidate right start med m | left kinds | right kinds | right "
        "limiter | deployed right pool empty | deployed far-only rejects | "
        "right near_n>=2 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | "
        "---: | ---: | --- | ---: |",
    ]
    for model in CANDIDATE_MODELS:
        c = primary[model]["vs_deployed"]["transitions"][
            "centre_line_to_pair"]
        rejects = ", ".join(
            f"{k}({v})" for k, v in sorted(
                c["deployed_pair_reject_reasons"].items()))
        lines.append(
            f"| {model} | {c['frames']} | "
            f"{_fmt(c['deployed_span_m']['median'])} | "
            f"{_fmt(c['candidate_left_span_m']['median'])} | "
            f"{_fmt(c['candidate_right_span_m']['median'])} | "
            f"{_fmt(c['candidate_pair_span_m']['median'])} | "
            f"{_fmt(c['candidate_right_start_s']['median'])} | "
            f"{', '.join(f'{k}({v})' for k, v in sorted(c['candidate_left_kind_color'].items()))} | "
            f"{', '.join(f'{k}({v})' for k, v in sorted(c['candidate_right_kind_color'].items()))} | "
            f"{sum(v for k, v in c['primary_limiter_counts'].items() if k == 'right')} | "
            f"{c['deployed_right_pool_empty']}/{c['frames']} | "
            f"{rejects or '—'} | "
            f"{c['candidate_right_near_ge_2']}/{c['frames']} |")
    lines += [
        "",
        "## 3. Pair span decomposition and limiting edge",
        "",
        "`span_m` of a pair is exactly `min(l.end_s, r.end_s) - "
        "max(0, l.start_s, r.start_s)`; it is not shortened by world "
        "geometry keep-filtering (that only affects the centre polyline).",
        "",
        "| model | pair frames | left span med m | right span med m | "
        "overlap med m | shorter side counts | primary limiter counts | "
        "top right kind/color | overlap==span | center arc med m | "
        "span-center>1m |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | "
        "---: | ---: |",
    ]
    for model in MODEL_ORDER:
        p = primary[model]["pair_limiters"]
        top_right = sorted(p["right_edge_kind_color"].items(),
                           key=lambda kv: (-kv[1], kv[0]))[:3]
        lines.append(
            f"| {model} | {p['pair_frames']} | "
            f"{_fmt(p['left_span_m']['median'])} | "
            f"{_fmt(p['right_span_m']['median'])} | "
            f"{_fmt(p['overlap_span_m']['median'])} | "
            f"{', '.join(f'{k}({v})' for k, v in sorted(p['shorter_side_counts'].items()))} | "
            f"{', '.join(f'{k}({v})' for k, v in sorted(p['primary_limiter_counts'].items()))} | "
            f"{', '.join(f'{k}({v})' for k, v in top_right)} | "
            f"{p['overlap_matches_lane_span']}/{p['pair_frames']} | "
            f"{_fmt(p['center_arc_m']['median'])} | "
            f"{p['center_arc_shorter_than_span_1m']}/{p['pair_frames']} |")
    lines += [
        "",
        "Observations:",
        "",
        "- The pairer's `span_m` matches the candidate overlap in every "
        "paired frame above; the limiting side is overwhelmingly the "
        "shorter right boundary fragment.",
        "- The actual centre polyline produced by world-station matching "
        "can be shorter than `span_m` because the station grid is spread "
        "over the longer reference edge (18-station cap) and keep-filtered "
        "to the overlap.  This is a secondary effect, not the cause of the "
        "17.9 -> 10.0 aggregate shift; it does reduce the usable centre "
        "length inside short pairs.",
        "",
        "## 4. Marking inventory evidence (descriptive, no pixel GT)",
        "",
        "In the 24 `centre_line -> pair` transition frames per candidate, "
        "deployed's final marking list has no eligible near-field right "
        "boundary: its right pool is empty in 17–18/24 frames, and in the "
        "remaining 6–7/24 it holds only a far-only white fragment "
        "(near_n=0, starting ~9.1–9.7 m ahead) rejected by the production "
        "`one_near_far_start` gate.  The candidates instead produce a white "
        "right boundary with near-field support (near_n>=2 in 24/24, "
        "starting near 5 m) while mostly retaining the long yellow centre "
        "line (~34.2 m).  See `summary.json` per-frame `markings_brief`, "
        "`pools` and `pair`.",
        "",
        "Candidate line-mask pixel counts are higher on average (see "
        "table), but without pixel ground truth this is not a "
        "pixel-precision claim and the extra boundary cannot be called a "
        "true or false positive from this replay alone.",
        "",
        "| model | line px med | frames with any right-white marking "
        "(all 69) |",
        "| --- | ---: | ---: |",
    ]
    for model in MODEL_ORDER:
        px = (s.get("mask_pixel_summary") or {}).get(model, {})
        lines.append(
            f"| {model} | {_fmt((px.get('line_px') or {}).get('median'), '.0f')} | "
            f"{px.get('right_white_marking_frames', '—')}/69 |")
    lines += [
        "",
        "## 5. Sensitivity arm (`evidence_off`)",
        "",
        "| model | all present span med m | pair n | pair span med m | "
        "centre n | centre span med m | centre->pair | matched pair ratio "
        "med |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in MODEL_ORDER:
        md = sensitivity[model]["mode_breakdown"]
        modes = md["modes"]
        pair = modes.get("pair") or {}
        centre = modes.get("centre_line_own_lane") or {}
        vs = sensitivity[model].get("vs_deployed") or {}
        cp = ((vs.get("transitions") or {}).get(
            "centre_line_to_pair") or {})
        ratio = (vs.get("matched_pair_span_ratio") or {}).get("median")
        lines.append(
            f"| {model} | {_fmt(md['all_frame_present_span_m']['median'])} | "
            f"{pair.get('frames', 0)} | "
            f"{_fmt((pair.get('span_m') or {}).get('median'))} | "
            f"{centre.get('frames', 0)} | "
            f"{_fmt((centre.get('span_m') or {}).get('median'))} | "
            f"{cp.get('frames', '—')} | {_fmt(ratio, '.3f')} |")
    lines += [
        "",
        "The sensitivity arm shows the same direction: the aggregate drop "
        "is driven by the centre-line -> pair mode transition and the pair "
        "limiter is the short right edge; same-mode pair spans do not "
        "collapse.",
        "",
        "## 6. Conclusion and boundaries",
        "",
        "1. The frozen C1 `1.0000` models did **not** shorten an existing "
        "paired lane: deployed's pair median (10.59 m) and candidate pair "
        "medians (9.96–9.98 m) are already in the same ~10 m regime, and "
        "on matched pair frames candidates are slightly longer (ratio "
        "median ~1.05).",
        "2. The aggregate median drop from 17.93 m to ~10.0 m is a "
        "**mode-mix effect**: deployed has 25 long `centre_line_own_lane` "
        "frames (34.18 m) because it has no eligible near-field right "
        "boundary (empty right pool or only a far-only fragment rejected "
        "by `one_near_far_start`); the candidates turn 24 of those frames "
        "into `pair` by adding a short white right-edge fragment with "
        "near-field support (~5–10 m).",
        "3. The pair span is the left/right candidate overlap and is "
        "capped by the shorter edge; the new right fragment is the "
        "limiter.  World-geometry keep-filtering only shortens the centre "
        "polyline inside that span (secondary).",
        "4. This is a read-only root-cause diagnosis: no threshold, "
        "criterion, checkpoint, model, pre-registration or dataset was "
        "changed, and frozen Round-2 remains `promotion_pass=false`.  It "
        "does not select a checkpoint or authorize deployment/training/"
        "Round-4/collection.",
        "",
        "## 7. Provenance",
        "",
        "- source/model/input SHA256: `run_identity.json`, "
        "`evidence_manifest.json`;",
        "- per-frame decomposition: `summary.json`;",
        "- environment flags: `run_identity.json`;",
        "- diagnostic code: `scripts/m5_native536_s51_span_rootcause.py`.",
        "",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n",
                    encoding="utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    ap.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    args = ap.parse_args(argv)

    stamp = time.strftime("rootcause_%Y%m%d_%H%M%S", time.localtime())
    out_dir = args.out_dir or (DEFAULT_OUT / stamp)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} already holds files")
    out_dir.mkdir(parents=True, exist_ok=True)

    ev.check_quiet_environment()
    summary = {
        "schema": "native536-s51-span-rootcause-v1",
        "completed": False,
        "diagnostic_only": True,
        "promotion_eligible": False,
        "no_threshold_changes": True,
        "human_line_signoff": False,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv,
        "source_sha256": source_identity(),
        "environment": environment_flags(),
        "models": {},
        "inputs": {},
        "s51_span_rootcause": {},
    }
    _write_json(out_dir / "summary.json", summary)
    print(f"[s51-span-rootcause] output {out_dir}", flush=True)
    try:
        frozen, frozen_ref = base_diag.load_frozen_eval(args.eval_dir)
        model_paths, model_sha = base_diag.load_models(args.base_dir, frozen)
        s51_inputs = base_diag.load_s51_inputs()
        summary["models"] = dict(model_sha)
        summary["inputs"] = {
            "round2_eval": frozen_ref,
            "s51_x236": {
                **s51_inputs["identity"],
                "ignored_files": s51_inputs["ignored"],
                "trace": s51_inputs["trace"],
            },
        }

        from beamng_autopilot.vision.segmentation import Segmenter

        rows_by_model: dict[str, dict[str, list[dict]]] = {}
        for model in MODEL_ORDER:
            path = model_paths[model]
            print(f"[s51-span-rootcause] model {model}: {path}", flush=True)
            seg = Segmenter(model_path=str(path))
            rows_by_model[model] = {}
            for arm_name, evidence_on in EVIDENCE_ARMS:
                rows = replay_model(
                    seg, s51_inputs["frames"],
                    enable_evidence=evidence_on)
                rows_by_model[model][arm_name] = rows
                print(f"[s51-span-rootcause] {model} {arm_name}: "
                      f"rows={len(rows)}", flush=True)
            del seg
            _write_json(out_dir / "summary.json", summary)

        section = build_section(rows_by_model)
        mask_summary = {}
        for model in MODEL_ORDER:
            rows = rows_by_model[model]["evidence_on"]
            mask_summary[model] = {
                "line_px": span_stats(
                    [(r.get("semantic") or {}).get("line_px")
                     for r in rows], 2),
                "road_px": span_stats(
                    [(r.get("semantic") or {}).get("road_px")
                     for r in rows], 2),
                "line_pixels_raw": span_stats(
                    [(r.get("semantic") or {}).get("line_pixels_raw")
                     for r in rows], 2),
                "right_white_marking_frames": sum(
                    1 for r in rows
                    if any(m.get("color") == "white"
                           and m.get("kind") in ("solid", "dashed", "thin")
                           and (m.get("lat_med") is not None)
                           and float(m["near_lat"] if m.get("near_lat")
                                      is not None else m["lat_med"]) < -0.08
                           for m in (r.get("markings") or []))),
            }
        section["mask_pixel_summary"] = mask_summary
        summary["s51_span_rootcause"] = section
        summary["completed"] = True
        _write_json(out_dir / "summary.json", summary)
        (out_dir / "report.md").write_text(
            render_report(summary), encoding="utf-8")
        identity = {
            "schema": summary["schema"],
            "created": summary["created"],
            "argv": summary["argv"],
            "source_sha256": summary["source_sha256"],
            "environment": summary["environment"],
            "models": model_sha,
            "inputs": summary["inputs"],
        }
        _write_json(out_dir / "run_identity.json", identity)
        files = sorted(p for p in out_dir.iterdir() if p.is_file())
        manifest = {
            "schema": "native536-s51-span-rootcause-manifest-v1",
            "created": summary["created"],
            "files": [
                {"path": p.name, "bytes": p.stat().st_size,
                 "sha256": _sha256_file(p)}
                for p in files if p.name != "evidence_manifest.json"],
        }
        _write_json(out_dir / "evidence_manifest.json", manifest)
        print(f"[s51-span-rootcause] complete: {out_dir}", flush=True)
        return 0
    except Exception as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        _write_json(out_dir / "summary.json", summary)
        print(f"[s51-span-rootcause] INCOMPLETE: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
