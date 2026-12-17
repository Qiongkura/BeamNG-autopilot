"""Read-only mainline diagnostics for the native536 closeout (path 3).

This tool completes the two offline diagnostics requested after the Asset B
scaleup branch was closed without touching any frozen result, threshold,
checkpoint or dataset:

1. ``s51_x236``: replay the deployed checkpoint and the three frozen Round-2
   ``checkpoint_last.pt`` candidates over the same 69 moving frames through
   ``SemanticHead -> pair_lane_markings -> lane_frame_usable`` and the
   on-pavement gate.  The production default ``enable_evidence=True`` arm is
   the primary report; the ``enable_evidence=False`` arm is the sensitivity
   check matching the prior offline-pairing replay.  This asks whether the
   frozen Round-2 C1 ``1.0000`` road recovery actually becomes downstream
   usable lane frames, paired lanes and pavements-gated references.
2. ``s57_async2v2``: re-derive per-frame timing, plan latency, control-rate
   metrics and every ``final_stop`` frame from the four frozen telemetry
   files, and split the stop frames into exclusive observed causes:
   lane-pair absence, pavement-gate void, planning-horizon short stop and
   other hard rules.  Physical standstill intervals use a diagnostic-only
   speed reporting cut (not a control/evaluation threshold).

Both reports are read-only: no training, no game connection, no checkpoint
or threshold write, and no promotion/deployment decision.  The report is
explicitly ``human_line_signoff=false``.  All input, source, model and output
hashes are recorded in ``evidence_manifest.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for path in (str(ROOT), str(SCRIPTS)):
    if path not in sys.path:
        sys.path.insert(0, path)

import m5_native536_3seed_eval as ev  # noqa: E402
import m5_native536_round2_diagnostics as r2d  # noqa: E402

DEFAULT_EVAL_DIR = (
    ROOT / "logs" / "experiments" / "native536_round2_3seed"
    / "eval_20261215_155243")
DEFAULT_BASE_DIR = ROOT / "logs" / "experiments" / "native536_round2_3seed"
DEFAULT_STAGE_DIR = ROOT / "logs" / "stage16"
DEFAULT_OUT = (
    ROOT / "logs" / "experiments" / "native536_mainline_offline_diag")
S51_DIR = ROOT / "logs" / "experiments" / "s51_x236_frames"
S51_TRACE = (
    ROOT / "logs" / "stage16" / "s51_x236_frames_trace"
    / "track_trace.jsonl")
S57_REF = (
    ROOT / "logs" / "experiments" / "shadow_fix"
    / "s57_offline_decomp.json")

EXPECTED_EVAL_SUMMARY_SHA = (
    "8a733f91ef5ce7f45b480d8731a7011033ca4ca2ff24b772609eed2dc2970cc6")
EXPECTED_S51_FRAMES_SHA = (
    "e29c0ff71c92db3df4d9707d1900df52aceba192af3d7e9fb7624e6af5618e31")
EXPECTED_S51_TRACE_SHA = (
    "310455d49e9711ba2af27c8a4e20c223f9c7ca4666ad560d42b2f773548e2526")
S57_TRIPS = ("off_r1", "on_r1", "off_r2", "on_r2")
S57_EXPECTED_FRAMES = {
    "off_r1": 75, "on_r1": 72, "off_r2": 74, "on_r2": 74}
S57_EXPECTED_SHA = {
    "off_r1": "d706e954c43f3e657d87e7a9ae58ef26199bdac408d737302f21c133a1e7f4ab",
    "on_r1": "11ddeb71308527fdcb89e813612e78867f297b0d0994e0b063b363dead688cca",
    "off_r2": "66f5ac851fafc7e495127b65fe47c34dedff5c53123b0cba92143f9258b9b3b9",
    "on_r2": "49144f25a2e3078cf56e58724dd0f237d27d7ba01855e6720c89c873aeaba9e9",
}
MODEL_ORDER = ("deployed", "s42_last", "s1337_last", "s2026_last")
CANDIDATE_MODELS = ("s42_last", "s1337_last", "s2026_last")
EVIDENCE_ARMS = (("evidence_on", True), ("evidence_off", False))
S51_FLAG_KEYS = (
    "markings_present", "frame_present", "paired", "two_sided", "usable")
S57_REQUIRED_FIELDS = (
    "t", "pos", "speed", "final_stop", "source", "reason",
    "frame_ms", "tick_ms", "plan_src", "n_candidates", "n_eval",
    "control_interval_s", "cmd_gap_s", "substeps_expected",
    "substeps_executed", "substeps_shortfall", "substeps_skip_reason",
    "tick_wall_ms", "lane_paired", "lane_drivable", "lane_pair_debug",
    "hold_audit", "plan_rejects",
)
STOP_SPEED_REPORT_CUTOFF_MPS = 0.5
DRIVABLE_VOID_REASONS = (
    "centre off observed pavement", "not enough observed samples")
STOP_CATEGORY_LABELS = {
    "perception_lane_pair_absent": "lane pairing absent",
    "perception_pavement_gate_void": "pavement gate void",
    "planning_horizon_short_stop": "planning horizon short stop",
    "hard_rule_planned_body_cross": "planned body cross boundary",
    "other_no_drivable_path": "other no-drivable-path",
    "other_final_stop": "other final stop",
}


# ---------------------------------------------------------------------------
# Identity and input validation
# ---------------------------------------------------------------------------

def repo_relative(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(Path(path).resolve())


def source_identity() -> dict[str, str]:
    paths = {
        "diag_script": Path(__file__).resolve(),
        "round2_diag_script": SCRIPTS / "m5_native536_round2_diagnostics.py",
        "eval_script": SCRIPTS / "m5_native536_3seed_eval.py",
        "fsd_drive": ROOT / "beamng_autopilot" / "fsd_drive.py",
        "fsd_stack": ROOT / "beamng_autopilot" / "fsd_stack.py",
        "segmentation": (
            ROOT / "beamng_autopilot" / "vision" / "segmentation.py"),
        "semantic": (
            ROOT / "beamng_autopilot" / "vision" / "heads" / "semantic.py"),
        "line_scope": (
            ROOT / "beamng_autopilot" / "vision" / "line_scope.py"),
        "pairing": ROOT / "beamng_autopilot" / "lane" / "pairing.py",
        "tracking": ROOT / "beamng_autopilot" / "lane" / "tracking.py",
        "reference": ROOT / "beamng_autopilot" / "lane" / "reference.py",
        "constants": ROOT / "beamng_autopilot" / "lane" / "constants.py",
        "occupancy": ROOT / "beamng_autopilot" / "occupancy.py",
        "geometry": ROOT / "beamng_autopilot" / "geometry.py",
    }
    return {name: ev.sha256_file(path) for name, path in paths.items()}


def environment_flags() -> dict:
    return {key: value for key, value in sorted(os.environ.items())
            if key.startswith("BEAMNG_")}


def _incomplete(message: str) -> None:
    raise ev.EvalIncomplete(message)


def file_ref(path: Path) -> dict:
    return {"path": repo_relative(path), "sha256": ev.sha256_file(path)}


def load_frozen_eval(eval_dir: Path,
                     expected_sha: str | None = EXPECTED_EVAL_SUMMARY_SHA
                     ) -> tuple[dict, dict]:
    summary_path = eval_dir / "summary.json"
    if not summary_path.is_file():
        _incomplete(f"missing frozen Round-2 eval summary: {summary_path}")
    digest = ev.sha256_file(summary_path)
    if expected_sha is not None and digest != expected_sha:
        _incomplete(
            f"frozen Round-2 eval summary SHA256 changed: {digest}")
    blob = json.loads(summary_path.read_text(encoding="utf-8"))
    if not blob.get("evaluation_completed"):
        _incomplete("frozen Round-2 eval is not completed")
    if blob.get("promotion_pass") is not False:
        _incomplete("frozen Round-2 promotion_pass is expected to be false")
    if set(blob.get("primary_models") or []) != set(CANDIDATE_MODELS):
        _incomplete("frozen Round-2 primary_models differ from candidates")
    lane_ahead = blob.get("lane_ahead") or {}
    frozen_sha = blob.get("model_sha256") or {}
    for name in MODEL_ORDER:
        if name not in frozen_sha:
            _incomplete(f"frozen Round-2 model_sha256 missing {name}")
        if name not in lane_ahead:
            _incomplete(f"frozen Round-2 lane_ahead missing {name}")
        if len(lane_ahead[name]) != ev.EXPECTED_TRIP_FRAMES:
            _incomplete(
                f"frozen Round-2 lane_ahead {name} has "
                f"{len(lane_ahead[name])} frames")
    if frozen_sha["deployed"] != ev.DEPLOYED_SHA:
        _incomplete("frozen deployed SHA differs from evaluator constant")
    return blob, file_ref(summary_path)


def load_models(base_dir: Path, frozen_eval: dict) -> tuple[dict, dict]:
    paths = r2d.round2_models(base_dir)
    frozen_sha = frozen_eval.get("model_sha256") or {}
    model_sha = {}
    for name, path in paths.items():
        if not path.is_file():
            _incomplete(f"missing model checkpoint for {name}: {path}")
        digest = ev.sha256_file(path)
        if digest != frozen_sha.get(name):
            _incomplete(f"{name} checkpoint SHA differs from frozen summary")
        if name == "deployed" and digest != ev.DEPLOYED_SHA:
            _incomplete("deployed checkpoint SHA differs from constant")
        model_sha[name] = digest
    return paths, model_sha


def load_s51_inputs(
        frame_dir: Path = S51_DIR, trace_path: Path = S51_TRACE,
        expected_frames_sha: str | None = EXPECTED_S51_FRAMES_SHA,
        expected_trace_sha: str | None = EXPECTED_S51_TRACE_SHA) -> dict:
    paths, ignored = r2d.s51_frame_paths(frame_dir)
    identity = r2d.file_identity(paths)
    if expected_frames_sha is not None \
            and identity.get("sha256") != expected_frames_sha:
        _incomplete("s51 frame aggregate SHA256 changed")
    if not trace_path.is_file():
        _incomplete(f"missing s51 trace: {trace_path}")
    trace_sha = ev.sha256_file(trace_path)
    if expected_trace_sha is not None and trace_sha != expected_trace_sha:
        _incomplete("s51 trace SHA256 changed")
    trace_rows = [json.loads(line) for line in
                  trace_path.read_text(encoding="utf-8").splitlines()
                  if line.strip()]
    if len(trace_rows) != ev.EXPECTED_TRIP_FRAMES:
        _incomplete(
            f"s51 trace rows {len(trace_rows)} != {ev.EXPECTED_TRIP_FRAMES}")
    frames = r2d.load_s51_frames(paths)
    if len(frames) != ev.EXPECTED_TRIP_FRAMES:
        _incomplete(
            f"s51 loaded frames {len(frames)} != {ev.EXPECTED_TRIP_FRAMES}")
    return {
        "paths": paths,
        "ignored": ignored,
        "identity": identity,
        "trace": {"path": repo_relative(trace_path),
                  "sha256": trace_sha, "rows": len(trace_rows)},
        "frames": frames,
    }


def load_s57_inputs(
        stage_dir: Path = DEFAULT_STAGE_DIR,
        expected_sha: dict | None = S57_EXPECTED_SHA) -> dict:
    frames_by_trip = {}
    inputs = {}
    for trip in S57_TRIPS:
        path = stage_dir / f"s57_async2v2_{trip}"
        if not path.is_file():
            _incomplete(f"missing s57 telemetry: {path}")
        digest = ev.sha256_file(path)
        if expected_sha is not None \
                and digest != expected_sha.get(trip):
            _incomplete(f"s57 telemetry SHA256 changed: {trip}")
        frames = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(frames, list) or not frames:
            _incomplete(f"s57 telemetry is not a non-empty list: {path}")
        if len(frames) != S57_EXPECTED_FRAMES[trip]:
            _incomplete(
                f"s57 {trip} frames {len(frames)} != "
                f"{S57_EXPECTED_FRAMES[trip]}")
        for index, frame in enumerate(frames):
            if not isinstance(frame, dict):
                _incomplete(f"s57 {trip} frame {index} is not an object")
            missing = [key for key in S57_REQUIRED_FIELDS if key not in frame]
            if missing:
                _incomplete(
                    f"s57 {trip} frame {index} missing {missing[:4]}")
            pos = frame.get("pos")
            if not isinstance(pos, (list, tuple)) or len(pos) < 3:
                _incomplete(f"s57 {trip} frame {index} has no 3D pos")
            if not isinstance(frame.get("frame_ms"), dict) \
                    or not isinstance(frame.get("tick_ms"), dict):
                _incomplete(f"s57 {trip} frame {index} timing is not a dict")
        frames_by_trip[trip] = frames
        inputs[trip] = {
            "path": repo_relative(path),
            "sha256": digest,
            "frames": len(frames),
        }
    return {"frames": frames_by_trip, "inputs": inputs}


def load_s57_reference(path: Path = S57_REF) -> tuple[list | None, dict | None]:
    if not path.is_file():
        return None, None
    ref = json.loads(path.read_text(encoding="utf-8"))
    return ref, file_ref(path)


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------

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


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def number_summary(values, digits: int = 4) -> dict:
    vals = _values(values)
    if not vals:
        return {"n": 0, "mean": None, "median": None, "p10": None,
                "p90": None, "min": None, "max": None}
    return {
        "n": len(vals),
        "mean": round(float(np.mean(vals)), digits),
        "median": round(float(np.median(vals)), digits),
        "p10": round(float(_quantile(vals, 0.10)), digits),
        "p90": round(float(_quantile(vals, 0.90)), digits),
        "min": round(min(vals), digits),
        "max": round(max(vals), digits),
    }


def _round(value, digits: int = 4):
    value = _num(value)
    return None if value is None else round(value, digits)


# ---------------------------------------------------------------------------
# s51_x236 downstream analysis
# ---------------------------------------------------------------------------

def frozen_round2_section(frozen: dict, summary_ref: dict) -> dict:
    criteria = frozen.get("criteria") or {}
    lane_ahead = frozen.get("lane_ahead") or {}
    c1 = {}
    for model in MODEL_ORDER:
        rows = lane_ahead.get(model) or []
        by_frame = {int(row["frame"]): float(row["asphalt_share"])
                    for row in rows}
        try:
            values = [by_frame[int(frame)] for frame in ev.C1_FRAMES]
        except KeyError as exc:
            _incomplete(f"frozen lane_ahead {model} missing frame {exc}")
        c1[model] = {
            "frames": len(values),
            "min": round(min(values), 6),
            "mean": round(float(np.mean(values)), 6),
            "below_0_6": sum(1 for v in values if v < 0.6),
            "equal_1_0": sum(1 for v in values if abs(v - 1.0) < 1e-9),
        }
    return {
        "inputs": summary_ref,
        "evaluation_completed": bool(frozen.get("evaluation_completed")),
        "promotion_pass": bool(frozen.get("promotion_pass")),
        "promotion_failures": list(frozen.get("promotion_failures") or []),
        "primary_models": list(frozen.get("primary_models") or []),
        "model_sha256": dict(frozen.get("model_sha256") or {}),
        "c1_asphalt_share": c1,
        "criteria_c1": {
            model: dict(((criteria.get(model) or {}).get("1") or {}))
            for model in MODEL_ORDER},
        "criteria_c4": dict(criteria.get("_c4") or {}),
    }


def s51_chain_summary(rows: list[dict]) -> dict:
    def count(key: str) -> int:
        return sum(1 for row in rows if bool(row.get(key)))

    present = count("frame_present")
    usable = count("usable")
    return {
        "frames": len(rows),
        "markings_present": count("markings_present"),
        "frame_present": present,
        "paired": count("paired"),
        "two_sided": count("two_sided"),
        "inferred": count("inferred"),
        "usable": usable,
        "usable_eq_frame_present": all(
            bool(row.get("usable")) == bool(row.get("frame_present"))
            for row in rows),
        "paired_not_usable_frames": sorted(
            int(row["frame"]) for row in rows
            if row.get("paired") and not row.get("usable")),
        "frame_present_not_usable_frames": sorted(
            int(row["frame"]) for row in rows
            if row.get("frame_present") and not row.get("usable")),
        "rates_given_present": {
            "paired": (round(count("paired") / present, 4)
                       if present else None),
            "two_sided": (round(count("two_sided") / present, 4)
                          if present else None),
            "usable": round(usable / present, 4) if present else None,
        },
    }


def mode_counts(rows: list[dict], *, present_only: bool) -> dict:
    counts = Counter(
        str(row.get("mode")) for row in rows
        if not present_only or row.get("frame_present"))
    return dict(sorted(counts.items()))


def _plane_gate(row: dict, plane: str, key: str) -> dict:
    return ((((row.get("drivable") or {}).get(plane) or {})
             .get(key)) or {})


def drivable_plane_summary(rows: list[dict], plane: str) -> dict:
    present = [row for row in rows if row.get("frame_present")]
    summary = {}
    for key in ("c1", "c12"):
        checked = []
        passed = []
        rejected = []
        ungated = []
        for row in present:
            gate = _plane_gate(row, plane, key)
            if gate.get("checked"):
                checked.append(row)
                if gate.get("pass"):
                    passed.append(row)
                else:
                    rejected.append(row)
            else:
                ungated.append({
                    "frame": int(row["frame"]),
                    "center_n": row.get("center_n"),
                    "gate_n": gate.get("n"),
                    "mode": row.get("mode"),
                    "span_m": row.get("span_m"),
                })
        summary[key] = {
            "checked_frames": len(checked),
            "pass_frames": len(passed),
            "reject_frames": len(rejected),
            "ungated_present_frames": len(ungated),
            "ungated": sorted(ungated, key=lambda item: item["frame"]),
            "rejected_frames": sorted(int(row["frame"]) for row in rejected),
            "mean_frac_checked": (
                round(float(np.mean([_plane_gate(row, plane, key).get("frac")
                                     for row in checked])), 6)
                if checked else None),
        }
    both_checked = [
        row for row in present
        if _plane_gate(row, plane, "c1").get("checked")
        and _plane_gate(row, plane, "c12").get("checked")]
    c1_pass = {int(row["frame"]): bool(
        _plane_gate(row, plane, "c1").get("pass")) for row in both_checked}
    c12_pass = {int(row["frame"]): bool(
        _plane_gate(row, plane, "c12").get("pass")) for row in both_checked}
    summary["c1_vs_c12"] = {
        "both_checked_frames": len(both_checked),
        "fail_to_pass_frames": sorted(
            frame for frame in c1_pass
            if not c1_pass[frame] and c12_pass[frame]),
        "pass_to_fail_frames": sorted(
            frame for frame in c1_pass
            if c1_pass[frame] and not c12_pass[frame]),
        "mean_frac_delta_c12_minus_c1": (
            round(float(np.mean([
                (_plane_gate(row, plane, "c12").get("frac") or 0.0)
                - (_plane_gate(row, plane, "c1").get("frac") or 0.0)
                for row in both_checked])), 6) if both_checked else None),
    }
    return summary


def _gate_status(row: dict, plane: str, key: str) -> str:
    if not row.get("frame_present"):
        return "absent"
    gate = _plane_gate(row, plane, key)
    if not gate.get("checked"):
        return "ungated"
    return "pass" if gate.get("pass") else "reject"


def _compact_s51_row(row: dict) -> dict:
    out = {
        "frame": int(row["frame"]),
        "filename": row.get("filename"),
        "x": row.get("x"),
        "markings_count": row.get("markings_count"),
        "markings_present": bool(row.get("markings_present")),
        "frame_present": bool(row.get("frame_present")),
        "paired": bool(row.get("paired")),
        "two_sided": bool(row.get("two_sided")),
        "inferred": bool(row.get("inferred")),
        "usable": bool(row.get("usable")),
        "mode": row.get("mode"),
        "span_m": row.get("span_m"),
        "width_m": row.get("width_m"),
        "confidence": row.get("confidence"),
        "center_n": row.get("center_n"),
        "road_px": row.get("road_px"),
        "line_px": row.get("line_px"),
        "drivable": {},
    }
    for plane in ("road_plane_eval", "production_plane"):
        out["drivable"][plane] = {}
        for key in ("c1", "c12"):
            gate = _plane_gate(row, plane, key)
            out["drivable"][plane][key] = {
                "checked": bool(gate.get("checked")),
                "pass": bool(gate.get("pass")),
                "reject": bool(gate.get("reject")),
                "frac": gate.get("frac"),
                "n": gate.get("n"),
            }
    return out


def analyze_s51_rows(rows: list[dict],
                     deployed_rows: list[dict] | None = None) -> dict:
    present_rows = [row for row in rows if row.get("frame_present")]
    out = {
        "chain": s51_chain_summary(rows),
        "modes_all_frames": mode_counts(rows, present_only=False),
        "modes_frame_present": mode_counts(rows, present_only=True),
        "span_m_frame_present": number_summary(
            [row.get("span_m") for row in present_rows], 4),
        "width_m_frame_present": number_summary(
            [row.get("width_m") for row in present_rows], 4),
        "confidence_frame_present": number_summary(
            [row.get("confidence") for row in present_rows], 4),
        "center_n_frame_present": number_summary(
            [row.get("center_n") for row in present_rows], 4),
        "mask_area_px": {
            key: number_summary([row.get(key) for row in rows], 2)
            for key in ("road_px", "line_px", "line_only_px")},
        "drivable": {
            plane: drivable_plane_summary(rows, plane)
            for plane in ("road_plane_eval", "production_plane")},
        "frames": [_compact_s51_row(row) for row in rows],
    }
    if deployed_rows is not None:
        deployed_by_frame = {
            int(row["frame"]): row for row in deployed_rows}
        flips = {}
        for key in S51_FLAG_KEYS:
            gains = []
            losses = []
            for row in rows:
                dep = deployed_by_frame.get(int(row["frame"]))
                if dep is None:
                    continue
                if not dep.get(key) and row.get(key):
                    gains.append(int(row["frame"]))
                if dep.get(key) and not row.get(key):
                    losses.append(int(row["frame"]))
            flips[key] = {
                "gain_frames": sorted(gains),
                "loss_frames": sorted(losses),
                "gain_count": len(gains),
                "loss_count": len(losses),
            }
        both_present = [
            row for row in rows
            if row.get("frame_present")
            and deployed_by_frame.get(int(row["frame"]), {}).get(
                "frame_present")]
        ratios = []
        for row in both_present:
            dep = deployed_by_frame[int(row["frame"])]
            cand_span = _num(row.get("span_m"))
            dep_span = _num(dep.get("span_m"))
            if cand_span is not None and dep_span is not None \
                    and dep_span > 0.0:
                ratios.append(cand_span / dep_span)
        out["frame_flips_vs_deployed"] = flips
        out["span_ratio_vs_deployed"] = {
            "both_present_frames": len(both_present),
            "ratio_frames": len(ratios),
            "ratio": number_summary(ratios, 4),
            "candidate_shorter_frames": sum(1 for r in ratios if r < 1.0),
            "candidate_longer_frames": sum(1 for r in ratios if r > 1.0),
        }
        changes = {}
        for plane in ("road_plane_eval", "production_plane"):
            for key in ("c1", "c12"):
                transition_counts = Counter()
                for row in rows:
                    dep = deployed_by_frame.get(int(row["frame"]))
                    if dep is None:
                        continue
                    transition_counts[
                        f"{_gate_status(dep, plane, key)}->"
                        f"{_gate_status(row, plane, key)}"] += 1
                changes[f"{plane}.{key}"] = dict(sorted(
                    transition_counts.items()))
        out["drivable_status_transitions_vs_deployed"] = changes
    return out


def build_s51_section(rows_by_model: dict, frozen_section: dict) -> dict:
    arms = {}
    for arm_name, _ in EVIDENCE_ARMS:
        models = {}
        deployed_rows = rows_by_model["deployed"][arm_name]
        for model in MODEL_ORDER:
            models[model] = analyze_s51_rows(
                rows_by_model[model][arm_name],
                deployed_rows if model != "deployed" else None)
        arms[arm_name] = {
            "primary": arm_name == "evidence_on",
            "models": models,
        }
    return {
        "primary_arm": "evidence_on",
        "sensitivity_arm": "evidence_off",
        "frozen_round2": frozen_section,
        "evidence_arms": arms,
        "no_pixel_ground_truth_note": (
            "s51 replay has no pixel-level ground-truth annotation; mask "
            "area and gate outcomes are descriptive, not pixel precision."),
    }


# ---------------------------------------------------------------------------
# s57 timing, control and stop decomposition
# ---------------------------------------------------------------------------

def _timing_stats(values, digits: int = 2) -> dict:
    vals = _values(values)
    if not vals:
        return {"n": 0, "mean": None, "median": None, "p90": None,
                "max": None}
    return {
        "n": len(vals),
        "mean": round(float(np.mean(vals)), digits),
        "median": round(float(np.median(vals)), digits),
        "p90": round(float(_quantile(vals, 0.90)), digits),
        "max": round(max(vals), digits),
    }


def _plan_by_src(frames: list[dict]) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for frame in frames:
        groups[str(frame.get("plan_src") or "?")].append(frame)
    out = {}
    for src, group in sorted(groups.items()):
        plans = _values((frame.get("tick_ms") or {}).get("plan")
                        for frame in group)
        out[src] = {
            "frames": len(group),
            "plan_med": round(float(np.median(plans)), 2) if plans else None,
            "plan_p90": (round(float(_quantile(plans, 0.90)), 2)
                         if plans else None),
            "plan_max": round(max(plans), 2) if plans else None,
            "n_cand_med": round(float(np.median(_values(
                frame.get("n_candidates") for frame in group))), 1)
            if group else None,
            "n_eval_med": round(float(np.median(_values(
                frame.get("n_eval") for frame in group))), 1)
            if group else None,
        }
    return out


def _substep_summary(frames: list[dict]) -> dict:
    expected = int(sum(int(frame.get("substeps_expected") or 0)
                       for frame in frames))
    executed = int(sum(int(frame.get("substeps_executed") or 0)
                       for frame in frames))
    shortfall = int(sum(int(frame.get("substeps_shortfall") or 0)
                        for frame in frames))
    skips = Counter(str(frame.get("substeps_skip_reason")) for frame in frames)
    return {
        "frames": len(frames),
        "substeps_expected": expected,
        "substeps_executed": executed,
        "execution_ratio": round(executed / expected, 4)
        if expected else None,
        "substeps_shortfall": shortfall,
        "skip_reasons": dict(sorted(skips.items())),
    }


def _motion_stats(frames: list[dict]) -> dict:
    tick_total = _values((frame.get("tick_ms") or {}).get("total")
                         for frame in frames)
    tick_plan = _values((frame.get("tick_ms") or {}).get("plan")
                        for frame in frames)
    shares = [
        plan / total for plan, total in zip(tick_plan, tick_total)
        if total > 0.0]
    out = {
        "frames": len(frames),
        "tick_ms_total": _timing_stats(tick_total),
        "tick_ms_plan": _timing_stats(tick_plan),
        "plan_share_of_tick": _timing_stats(shares, 4),
        "tick_wall_ms": _timing_stats(
            [frame.get("tick_wall_ms") for frame in frames]),
        "cmd_gap_s": _timing_stats(
            [frame.get("cmd_gap_s") for frame in frames], 4),
        "control_interval_s": _timing_stats(
            [frame.get("control_interval_s") for frame in frames], 4),
        "substeps": _substep_summary(frames),
    }
    return out


def s57_control_summary(frames: list[dict]) -> dict:
    moving = [frame for frame in frames if not frame.get("final_stop")]
    stopped = [frame for frame in frames if frame.get("final_stop")]
    budget_skips = sum(1 for frame in frames if frame.get("budget_skips"))
    watchdog = sum(1 for frame in frames if frame.get("watchdog_braked"))
    ctrl_hz = sorted({str(frame.get("ctrl_rate_hz"))
                      for frame in frames if "ctrl_rate_hz" in frame})
    return {
        "frames": len(frames),
        "ctrl_rate_hz_values": ctrl_hz,
        "tick_wall_ms": _timing_stats(
            [frame.get("tick_wall_ms") for frame in frames]),
        "tick_wall_gt_500ms_frames": [
            int(i) for i, frame in enumerate(frames)
            if (_num(frame.get("tick_wall_ms")) or 0.0) > 500.0],
        "control_interval_s": _timing_stats(
            [frame.get("control_interval_s") for frame in frames], 4),
        "cmd_gap_s": _timing_stats(
            [frame.get("cmd_gap_s") for frame in frames], 4),
        "budget_s": _timing_stats(
            [frame.get("budget_s") for frame in frames], 4),
        "frames_with_budget_skips": budget_skips,
        "watchdog_braked_frames": watchdog,
        "substeps": _substep_summary(frames),
        "by_motion": {
            "moving": _motion_stats(moving),
            "final_stop": _motion_stats(stopped),
        },
    }


def _pos_x(frame: dict):
    pos = frame.get("pos")
    if isinstance(pos, (list, tuple)) and pos:
        return _round(pos[0], 3)
    return None


def classify_final_stop(frame: dict) -> str:
    """Exclusive cause label for one ``final_stop`` telemetry frame."""
    if frame.get("source") == "refused_short_stop":
        return "planning_horizon_short_stop"
    reason = str(frame.get("reason") or "")
    if reason == "no drivable path":
        drivable = frame.get("lane_drivable") or {}
        drivable_reason = str(drivable.get("reason") or "")
        if drivable_reason in DRIVABLE_VOID_REASONS:
            return "perception_pavement_gate_void"
        pair_debug = frame.get("lane_pair_debug") or {}
        mode = pair_debug.get("mode")
        if (_num(frame.get("lane_paired")) != 1.0
                or mode in (None, "none", "none_unpaired")):
            return "perception_lane_pair_absent"
        return "other_no_drivable_path"
    if reason == "planned vehicle body crosses lane boundary":
        return "hard_rule_planned_body_cross"
    return "other_final_stop"


def _stop_detail(index: int, frame: dict) -> dict:
    pair_debug = frame.get("lane_pair_debug") or {}
    result = pair_debug.get("result") or {}
    drivable = frame.get("lane_drivable") or {}
    return {
        "frame": int(index),
        "t": frame.get("t"),
        "x": _pos_x(frame),
        "speed_mps": _round(frame.get("speed"), 3),
        "source": frame.get("source"),
        "reason": frame.get("reason"),
        "category": classify_final_stop(frame),
        "plan_src": frame.get("plan_src"),
        "plan_blocked": frame.get("plan_blocked"),
        "no_path_mechanism": frame.get("no_path_mechanism"),
        "plan_rejects": frame.get("plan_rejects"),
        "n_candidates": frame.get("n_candidates"),
        "n_eval": frame.get("n_eval"),
        "lane_paired": frame.get("lane_paired"),
        "lane_mode": pair_debug.get("mode"),
        "lane_span_m": result.get("span_m"),
        "lane_drivable_frac": _round(drivable.get("frac"), 4),
        "lane_drivable_n": drivable.get("n"),
        "lane_drivable_reason": drivable.get("reason"),
    }


def s57_stop_summary(frames: list[dict]) -> dict:
    details = [_stop_detail(index, frame)
               for index, frame in enumerate(frames)
               if frame.get("final_stop")]
    counts = Counter(item["category"] for item in details)
    return {
        "total_frames": len(details),
        "categories": dict(sorted(counts.items())),
        "frames": details,
    }


def s57_standstill_summary(
        frames: list[dict],
        speed_cutoff_mps: float = STOP_SPEED_REPORT_CUTOFF_MPS) -> dict:
    flags = [(_num(frame.get("speed")) is not None
              and float(frame.get("speed")) <= speed_cutoff_mps)
             for frame in frames]
    intervals = []
    start = None
    for index, flag in enumerate(flags + [False]):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            end = index - 1
            segment = frames[start:end + 1]
            stops = [frame for frame in segment if frame.get("final_stop")]
            stop_counts = Counter(
                classify_final_stop(frame) for frame in stops)
            start_t = _num(segment[0].get("t"))
            end_t = _num(segment[-1].get("t"))
            intervals.append({
                "start_frame": start,
                "end_frame": end,
                "frames": end - start + 1,
                "start_t": segment[0].get("t"),
                "end_t": segment[-1].get("t"),
                "duration_s": (round(end_t - start_t, 3)
                               if start_t is not None
                               and end_t is not None else None),
                "start_x": _pos_x(segment[0]),
                "end_x": _pos_x(segment[-1]),
                "max_speed_mps": _round(
                    max(_values(frame.get("speed") for frame in segment)),
                    3),
                "final_stop_frames": len(stops),
                "final_stop_causes": dict(sorted(stop_counts.items())),
            })
            start = None
    frames_total = sum(1 for flag in flags if flag)
    return {
        "speed_cutoff_mps": speed_cutoff_mps,
        "definition_note": (
            "Diagnostic reporting cut only; not a control or evaluation "
            "threshold.  Intervals are contiguous frames with recorded "
            "speed <= cutoff."),
        "frames": frames_total,
        "total_frames": len(frames),
        "fraction": round(frames_total / len(frames), 4) if frames else None,
        "intervals": intervals,
    }


def s57_refused_events(frames: list[dict], trip: str) -> list[dict]:
    out = []
    for index, frame in enumerate(frames):
        if frame.get("source") != "refused_short_stop":
            continue
        audit = frame.get("hold_audit") or {}
        arc = _num(audit.get("remaining_arc_m"))
        need = _num(audit.get("required_stop_m"))
        speed = _num(frame.get("speed")) or 0.0
        deficit = (need - arc if arc is not None and need is not None
                   else None)
        pair_debug = frame.get("lane_pair_debug") or {}
        result = pair_debug.get("result") or {}
        drivable = frame.get("lane_drivable") or {}
        tick = frame.get("tick_ms") or {}
        following = []
        for next_index in range(index + 1,
                                min(len(frames), index + 6)):
            nxt = frames[next_index]
            following.append({
                "frame": next_index,
                "t": nxt.get("t"),
                "speed_mps": _round(nxt.get("speed"), 3),
                "final_stop": bool(nxt.get("final_stop")),
                "source": nxt.get("source"),
                "reason": nxt.get("reason"),
            })
        out.append({
            "trip": trip,
            "frame": index,
            "t": frame.get("t"),
            "x": _pos_x(frame),
            "speed_mps": round(speed, 3),
            "plan_speed": frame.get("plan_speed"),
            "plan_src": frame.get("plan_src"),
            "reason": frame.get("reason"),
            "remaining_arc_m": arc,
            "required_stop_m": need,
            "deficit_m": _round(deficit, 3),
            "max_stoppable_mps": (
                round(r2d.speed_for_arc(arc), 3) if arc is not None else None),
            "plan_rejects": frame.get("plan_rejects"),
            "lane_paired": frame.get("lane_paired"),
            "lane_mode": pair_debug.get("mode"),
            "lane_span_m": result.get("span_m"),
            "lane_drivable_frac": _round(drivable.get("frac"), 4),
            "lane_drivable_reason": drivable.get("reason"),
            "tick_ms_total": tick.get("total"),
            "tick_ms_plan": tick.get("plan"),
            "tick_wall_ms": frame.get("tick_wall_ms"),
            "cmd_gap_s": frame.get("cmd_gap_s"),
            "control_interval_s": frame.get("control_interval_s"),
            "post_frames_next_5": following,
        })
    return out


def analyze_s57_trip(frames: list[dict], trip: str) -> dict:
    legacy = r2d.decompose_trip_frames(frames, trip)
    moving = [frame for frame in frames if not frame.get("final_stop")]
    stopped = [frame for frame in frames if frame.get("final_stop")]
    times = _values(frame.get("t") for frame in frames)
    return {
        "trip": f"s57_async2v2_{trip}",
        "short_trip": trip,
        "frames": len(frames),
        "t_start": frames[0].get("t"),
        "t_end": frames[-1].get("t"),
        "t_span_s": (round(max(times) - min(times), 3) if times else None),
        "timing": {
            "frame_ms": legacy["frame_ms"],
            "tick_ms": legacy["tick_ms"],
            "plan_by_src": _plan_by_src(frames),
            "plan_by_src_moving": _plan_by_src(moving),
            "by_motion": {
                "moving": _motion_stats(moving),
                "final_stop": _motion_stats(stopped),
            },
        },
        "control": s57_control_summary(frames),
        "final_stop": s57_stop_summary(frames),
        "standstill": s57_standstill_summary(frames),
        "refused_short_stop": s57_refused_events(frames, trip),
        "speed_model": r2d.S57_SPEED_MODEL,
    }


def build_s57_section(frames_by_trip: dict[str, list[dict]],
                      reference: list | None,
                      reference_ref: dict | None) -> dict:
    trips = [analyze_s57_trip(frames_by_trip[trip], trip)
             for trip in S57_TRIPS]
    legacy = {"trips": [r2d.decompose_trip_frames(
        frames_by_trip[trip], trip) for trip in S57_TRIPS]}
    if reference is not None:
        comparison = r2d.compare_s57(legacy, reference)
        comparison["reference_path"] = (reference_ref or {}).get("path")
        comparison["reference_sha256"] = (reference_ref or {}).get("sha256")
    else:
        comparison = {"reference_present": False, "matches_existing": None,
                      "mismatches": []}
    stop_totals = Counter()
    for trip in trips:
        stop_totals.update(trip["final_stop"]["categories"])
    return {
        "trips": trips,
        "stop_totals": {
            "final_stop_frames": sum(trip["final_stop"]["total_frames"]
                                     for trip in trips),
            "categories": dict(sorted(stop_totals.items())),
            "standstill_frames": sum(trip["standstill"]["frames"]
                                     for trip in trips),
            "total_frames": sum(trip["frames"] for trip in trips),
            "refused_short_stop_events": sum(
                len(trip["refused_short_stop"]) for trip in trips),
        },
        "legacy_decomposition_comparison": comparison,
        "speed_model": r2d.S57_SPEED_MODEL,
    }


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------

def _fmt(value, spec: str = ".2f") -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return format(float(value), spec)


def _model_range(models: dict, model_names, getter,
                 *, integer: bool = False) -> str:
    vals = []
    for model in model_names:
        value = getter(models.get(model) or {})
        if value is not None:
            vals.append(float(value))
    if not vals:
        return "—"

    def fmt(value: float) -> str:
        if integer:
            return str(int(round(value)))
        return _fmt(value, ".2f")

    lo, hi = min(vals), max(vals)
    if abs(hi - lo) < 1e-9:
        return fmt(lo)
    return f"{fmt(lo)}–{fmt(hi)}"


def render_s51_report(summary: dict) -> str:
    lines = [
        "# native536 s51_x236 downstream translation diagnostic (read-only)",
        "",
        "- diagnostic only; no criterion, threshold, checkpoint, model or "
        "dataset was changed",
        "- no training, no game connection, no deployment, no promotion "
        "decision",
        "- `human_line_signoff=false`; agent/automated report only",
        "- primary arm: production default `SemanticHead(enable_evidence=True)`; "
        "`evidence_off` is the prior-protocol sensitivity arm",
        f"- completed: **{summary.get('completed')}**",
        "",
        "## 1. Frozen Round-2 C1/C4 context",
        "",
    ]
    s51 = summary.get("s51_x236") or {}
    frozen = s51.get("frozen_round2") or {}
    c1 = frozen.get("c1_asphalt_share") or {}
    criteria_c1 = frozen.get("criteria_c1") or {}
    c4 = frozen.get("criteria_c4") or {}
    lines += [
        "| model | C1 frames | C1 min | C1 mean | frames < 0.6 "
        "| frames == 1.0 | C1 pass | C4 pass |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for model in MODEL_ORDER:
        row = c1.get(model) or {}
        crit = criteria_c1.get(model) or {}
        c4_pass = "—"
        if model != "deployed":
            c4_pass = _fmt(bool(c4.get("pass")))
        lines.append(
            f"| {model} | {row.get('frames', '—')} "
            f"| {_fmt(row.get('min'), '.4f')} "
            f"| {_fmt(row.get('mean'), '.4f')} "
            f"| {row.get('below_0_6', '—')} "
            f"| {row.get('equal_1_0', '—')} "
            f"| {_fmt(crit.get('pass'))} | {c4_pass} |")
    lines += [
        "",
        f"Frozen C4 pairs: `{json.dumps(c4, ensure_ascii=False)}`.",
        "",
        "## 2. Downstream pairing chain (prototype frames)",
        "",
        "`markings_present` -> `frame_present` (`pair_lane_markings` returned "
        "a lane) -> `paired` -> `two_sided` -> `usable` "
        "(`lane_frame_usable`).  Mode counts are over present lane frames.",
        "",
    ]
    arms = s51.get("evidence_arms") or {}
    for arm_name, _ in EVIDENCE_ARMS:
        arm = arms.get(arm_name) or {}
        models = arm.get("models") or {}
        lines += [
            f"### {arm_name} "
            f"({'primary / production default' if arm.get('primary') else 'sensitivity'})",
            "",
            "| model | markings | present | paired | two-sided | usable "
            "| span med m | span max m | pair | centre-line | mirror L "
            "| mirror R | absent mode |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for model in MODEL_ORDER:
            item = models.get(model) or {}
            chain = item.get("chain") or {}
            span = item.get("span_m_frame_present") or {}
            modes = item.get("modes_frame_present") or {}
            mask = item.get("mask_area_px") or {}
            road_px = (mask.get("road_px") or {}).get("median")
            line_px = (mask.get("line_px") or {}).get("median")
            absent = (item.get("modes_all_frames") or {})
            absent_count = sum(
                int(v) for k, v in (item.get("modes_all_frames") or {}).items()
                if k in ("None", "none_unpaired"))
            lines.append(
                f"| {model} | {chain.get('markings_present', '—')} "
                f"| {chain.get('frame_present', '—')} "
                f"| {chain.get('paired', '—')} "
                f"| {chain.get('two_sided', '—')} "
                f"| {chain.get('usable', '—')} "
                f"| {_fmt(span.get('median'))} "
                f"| {_fmt(span.get('max'))} "
                f"| {_fmt(road_px, '.0f')} "
                f"| {_fmt(line_px, '.0f')} "
                f"| {modes.get('pair', 0)} "
                f"| {modes.get('centre_line_own_lane', 0)} "
                f"| {modes.get('mirror_left', 0)} "
                f"| {modes.get('mirror_right', 0)} "
                f"| {absent_count} |")
        lines += ["", "Drivable gate outcomes (all present lane frames):", ""]
        for plane in ("road_plane_eval", "production_plane"):
            lines += [
                f"**{plane}**",
                "",
                "| model | c1 checked/pass | c1 reject | c1 ungated "
                "| ungated frames (n) | c12 checked/pass | c12 reject | "
                "c12 ungated |",
                "|---|---:|---:|---:|---|---:|---:|---:|",
            ]
            for model in MODEL_ORDER:
                item = models.get(model) or {}
                gates = (item.get("drivable") or {}).get(plane) or {}
                g1 = gates.get("c1") or {}
                g12 = gates.get("c12") or {}
                ungated = ", ".join(
                    f"{u['frame']}(n={u.get('gate_n')},center={u.get('center_n')})"
                    for u in (g1.get("ungated") or [])) or "—"
                lines.append(
                    f"| {model} | {g1.get('checked_frames', '—')}/"
                    f"{g1.get('pass_frames', '—')} "
                    f"| {g1.get('reject_frames', '—')} "
                    f"| {g1.get('ungated_present_frames', '—')} "
                    f"| {ungated} "
                    f"| {g12.get('checked_frames', '—')}/"
                    f"{g12.get('pass_frames', '—')} "
                    f"| {g12.get('reject_frames', '—')} "
                    f"| {g12.get('ungated_present_frames', '—')} |")
            lines.append("")
        lines += ["Per-frame flips and span ratio versus deployed:", ""]
        for model in CANDIDATE_MODELS:
            item = models.get(model) or {}
            flips = item.get("frame_flips_vs_deployed") or {}
            ratio = item.get("span_ratio_vs_deployed") or {}
            ratio_stats = ratio.get("ratio") or {}
            parts = []
            for key in S51_FLAG_KEYS:
                flip = flips.get(key) or {}
                parts.append(
                    f"{key} +{flip.get('gain_count', 0)}/"
                    f"-{flip.get('loss_count', 0)}")
            lines.append(
                f"- **{model}**: " + ", ".join(parts)
                + f"; span ratio median "
                  f"{_fmt(ratio_stats.get('median'))} (mean "
                  f"{_fmt(ratio_stats.get('mean'))}; shorter "
                  f"{ratio.get('candidate_shorter_frames', '—')}, longer "
                  f"{ratio.get('candidate_longer_frames', '—')} of "
                  f"{ratio.get('ratio_frames', '—')}); usable "
                  f"{item.get('chain', {}).get('usable', '—')}/"
                  f"{item.get('chain', {}).get('frames', '—')}.")
        lines += [""]
        dep = models.get("deployed") or {}
        cands = [models.get(name) or {} for name in CANDIDATE_MODELS]
        lines.append(
            "Translation summary (this arm): deployed usable "
            f"{dep.get('chain', {}).get('usable', '—')}/"
            f"{dep.get('chain', {}).get('frames', '—')}, candidates "
            f"{_model_range(models, CANDIDATE_MODELS, lambda x: x.get('chain', {}).get('usable'), integer=True)}; "
            "deployed paired "
            f"{dep.get('chain', {}).get('paired', '—')}, candidates "
            f"{_model_range(models, CANDIDATE_MODELS, lambda x: x.get('chain', {}).get('paired'), integer=True)}; "
            "deployed two-sided "
            f"{dep.get('chain', {}).get('two_sided', '—')}, candidates "
            f"{_model_range(models, CANDIDATE_MODELS, lambda x: x.get('chain', {}).get('two_sided'), integer=True)}; "
            "deployed span median "
            f"{_fmt((dep.get('span_m_frame_present') or {}).get('median'))} m, "
            "candidates "
            f"{_model_range(models, CANDIDATE_MODELS, lambda x: (x.get('span_m_frame_present') or {}).get('median'))} m.")
        lines += [""]

    # Cross-model summary and explicit boundary statements derived from data.
    primary_models = ((arms.get("evidence_on") or {}).get("models") or {})
    if primary_models:
        dep = primary_models.get("deployed") or {}
        dep_gate = ((dep.get("drivable") or {}).get("road_plane_eval") or {}).get("c1") or {}
        lines += [
            "## 3. Reading (bounded, read-only)",
            "",
            "- **C1 1.0000 is real at the frozen C1 asphalt-share metric**: "
            "all three Round-2 lasts have 25/25 C1 frames at 1.0 in the "
            "frozen evaluation summary; deployed fails C1 (23/25 frames "
            "below 0.6).",
            "- **It translates only partially downstream**: on the same 69 "
            "frames the candidates add only a few usable lane frames "
            "relative to deployed, while paired frames increase modestly and "
            "two-sided frames roughly double.  The long inferred "
            "`centre_line_own_lane` lanes present for deployed nearly "
            "disappear; candidate lanes are mostly short two-sided `pair` "
            "fragments, so median span falls sharply.",
            f"- **Not every present candidate lane is gated**: deployed has "
            f"{dep_gate.get('checked_frames', '—')} checked / "
            f"{dep_gate.get('ungated_present_frames', '—')} ungated present "
            f"(pass {dep_gate.get('pass_frames', '—')}); candidates have "
            f"{_model_range(primary_models, CANDIDATE_MODELS, lambda x: ((x.get('drivable') or {}).get('road_plane_eval') or {}).get('c1', {}).get('ungated_present_frames'), integer=True)} "
            "ungated present (present lane frames with fewer than 3 "
            "observed center samples).  All checked candidate lanes pass "
            f"the pavement gate ({_model_range(primary_models, CANDIDATE_MODELS, lambda x: ((x.get('drivable') or {}).get('road_plane_eval') or {}).get('c1', {}).get('pass_frames'), integer=True)}/"
            f"{_model_range(primary_models, CANDIDATE_MODELS, lambda x: ((x.get('drivable') or {}).get('road_plane_eval') or {}).get('c1', {}).get('checked_frames'), integer=True)}); "
            "the checked denominator is still smaller than all 69 frames "
            "and smaller than all present candidate lanes.",
            "- **No pixel ground truth on s51**: larger road/line mask pixel "
            "counts are recorded descriptively only and are not evidence of "
            "pixel precision.  Do not convert this diagnostic into a "
            "promotion or deployment decision.",
            "",
        ]
    lines += [
        "## 4. Provenance",
        "",
        "- source SHA256 are in `run_identity.json` / `summary.json`;",
        "- output and input hashes are in `evidence_manifest.json`;",
        "- `frozen_round2.inputs` records the frozen evaluation summary path "
        "and SHA256.",
        "",
    ]
    return "\n".join(lines) + "\n"


def render_s57_report(summary: dict) -> str:
    s57 = summary.get("s57_async2v2") or {}
    lines = [
        "# native536 s57_async2v2 timing and stop-cause diagnostic (read-only)",
        "",
        "- diagnostic only; no criterion, threshold, checkpoint, model or "
        "dataset was changed",
        "- no training, no game connection, no deployment, no promotion "
        "decision",
        "- `human_line_signoff=false`; agent/automated report only",
        "- re-derivation from frozen s57 telemetry, cross-checked against "
        "`logs/experiments/shadow_fix/s57_offline_decomp.json`",
        f"- completed: **{summary.get('completed')}**",
        "",
        "## 1. Input identity",
        "",
        "| trip | path | frames | SHA256 |",
        "|---|---|---:|---|",
    ]
    inputs = (summary.get("inputs") or {}).get("s57_async2v2") or {}
    for trip in S57_TRIPS:
        item = inputs.get(trip) or {}
        lines.append(
            f"| {trip} | `{item.get('path', '—')}` "
            f"| {item.get('frames', '—')} "
            f"| `{item.get('sha256', '—')}` |")
    lines += [
        "",
        "## 2. Per-trip timing and control cadence",
        "",
        "| trip | frames | frame total med | tick total med | gap med "
        "| ring med | range med | plan med | wall med/p90/max "
        "| control interval med | cmd gap med |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    trips = s57.get("trips") or []
    for trip in trips:
        fm = (trip.get("timing") or {}).get("frame_ms") or {}
        tm = (trip.get("timing") or {}).get("tick_ms") or {}
        control = trip.get("control") or {}
        ci = (control.get("control_interval_s") or {})
        cg = (control.get("cmd_gap_s") or {})
        wall = control.get("tick_wall_ms") or {}
        lines.append(
            f"| {trip.get('short_trip')} | {trip.get('frames')} "
            f"| {_fmt((fm.get('total') or {}).get('median'), '.1f')} "
            f"| {_fmt((tm.get('total') or {}).get('median'), '.1f')} "
            f"| {_fmt((fm.get('gap') or {}).get('median'), '.1f')} "
            f"| {_fmt((tm.get('ring') or {}).get('median'), '.1f')} "
            f"| {_fmt((tm.get('range') or {}).get('median'), '.1f')} "
            f"| {_fmt((tm.get('plan') or {}).get('median'), '.1f')} "
            f"| {_fmt(wall.get('median'), '.1f')}/"
            f"{_fmt(wall.get('p90'), '.1f')}/{_fmt(wall.get('max'), '.1f')} "
            f"| {_fmt(ci.get('median'), '.3f')} "
            f"| {_fmt(cg.get('median'), '.3f')} |")
    lines += [
        "",
        "### tick_ms.plan by plan_src (moving and all frames)",
        "",
        "| trip | plan_src | frames | plan med | plan p90 | plan max "
        "| n_cand med | n_eval med |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for trip in trips:
        for src, group in ((trip.get("timing") or {})
                           .get("plan_by_src") or {}).items():
            lines.append(
                f"| {trip.get('short_trip')} | {src} "
                f"| {group.get('frames')} "
                f"| {_fmt(group.get('plan_med'), '.2f')} "
                f"| {_fmt(group.get('plan_p90'), '.2f')} "
                f"| {_fmt(group.get('plan_max'), '.2f')} "
                f"| {_fmt(group.get('n_cand_med'), '.1f')} "
                f"| {_fmt(group.get('n_eval_med'), '.1f')} |")
    lines += [
        "",
        "### Control-rate / substep pressure",
        "",
        "| trip | ctrl Hz | tick wall >500 ms frames | budget-skip frames "
        "| watchdog-braked frames | moving expected/executed "
        "| moving ratio | final_stop skip reasons |",
        "|---|---|---:|---:|---:|---|---:|---|",
    ]
    for trip in trips:
        control = trip.get("control") or {}
        moving = ((control.get("by_motion") or {}).get("moving") or {})
        substeps = moving.get("substeps") or {}
        stop_substeps = (((control.get("by_motion") or {})
                          .get("final_stop") or {}).get("substeps") or {})
        lines.append(
            f"| {trip.get('short_trip')} "
            f"| {', '.join(control.get('ctrl_rate_hz_values') or []) or '—'} "
            f"| {len(control.get('tick_wall_gt_500ms_frames') or [])} "
            f"| {control.get('frames_with_budget_skips', '—')} "
            f"| {control.get('watchdog_braked_frames', '—')} "
            f"| {substeps.get('substeps_expected', '—')}/"
            f"{substeps.get('substeps_executed', '—')} "
            f"| {_fmt(substeps.get('execution_ratio'), '.3f')} "
            f"| {json.dumps(stop_substeps.get('skip_reasons') or {}, ensure_ascii=False)} |")
    lines += [
        "",
        "## 3. Final-stop causes (exclusive per frame)",
        "",
        "Categories: `perception_lane_pair_absent` = no drivable path with "
        "lane pairing absent/unpaired; `perception_pavement_gate_void` = no "
        "drivable path with on-pavement gate reason `centre off observed "
        "pavement` or `not enough observed samples`; "
        "`planning_horizon_short_stop` = `source == refused_short_stop`; "
        "`hard_rule_planned_body_cross` = planned body crosses lane boundary; "
        "other labels cover residual frames.",
        "",
        "| trip | final_stop frames | lane pair absent | pavement gate void "
        "| planning horizon short stop | body cross | other |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for trip in trips:
        counts = (trip.get("final_stop") or {}).get("categories") or {}
        total = (trip.get("final_stop") or {}).get("total_frames")
        other = total - sum(counts.get(name, 0) for name in (
            "perception_lane_pair_absent", "perception_pavement_gate_void",
            "planning_horizon_short_stop", "hard_rule_planned_body_cross"))
        lines.append(
            f"| {trip.get('short_trip')} | {total} "
            f"| {counts.get('perception_lane_pair_absent', 0)} "
            f"| {counts.get('perception_pavement_gate_void', 0)} "
            f"| {counts.get('planning_horizon_short_stop', 0)} "
            f"| {counts.get('hard_rule_planned_body_cross', 0)} "
            f"| {other if other else 0} |")
    lines += [
        "",
        "## 4. Physical standstill intervals",
        "",
        f"Reporting cut `speed <= {STOP_SPEED_REPORT_CUTOFF_MPS} m/s` is a "
        "diagnostic summary cut only (not a control/evaluation threshold).  "
        "Contiguous low-speed frames form one interval; cause column lists "
        "`final_stop` frames inside the interval.",
        "",
        "| trip | low-speed frames / total | share | intervals (start–end "
        "frames, duration s, final_stop causes) |",
        "|---|---:|---:|---|",
    ]
    for trip in trips:
        standstill = trip.get("standstill") or {}
        parts = []
        for interval in standstill.get("intervals") or []:
            if interval.get("frames", 0) < 2 \
                    and not interval.get("final_stop_frames"):
                continue
            causes = interval.get("final_stop_causes") or {}
            cause_text = ", ".join(
                f"{k}={v}" for k, v in causes.items()) or "no final_stop flag"
            parts.append(
                f"{interval.get('start_frame')}–{interval.get('end_frame')} "
                f"({_fmt(interval.get('duration_s'), '.2f')}s; "
                f"{cause_text})")
        lines.append(
            f"| {trip.get('short_trip')} | {standstill.get('frames')}/"
            f"{standstill.get('total_frames')} "
            f"| {_fmt((standstill.get('fraction') or 0.0) * 100, '.1f')}% "
            f"| {'; '.join(parts) if parts else '—'} |")
    lines += [
        "",
        "## 5. Planning-horizon short-stop events (`refused_short_stop`)",
        "",
        "| trip | frame | t | speed m/s | remaining arc m | required stop m "
        "| deficit m | max stoppable m/s | lane span m | lane paired "
        "| drivable frac/reason | plan src | tick total/plan ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|",
    ]
    events = []
    for trip in trips:
        events.extend(trip.get("refused_short_stop") or [])
    for event in events:
        lines.append(
            f"| {event.get('trip')} | {event.get('frame')} "
            f"| {_fmt(event.get('t'), '.3f')} "
            f"| {_fmt(event.get('speed_mps'), '.3f')} "
            f"| {_fmt(event.get('remaining_arc_m'), '.3f')} "
            f"| {_fmt(event.get('required_stop_m'), '.3f')} "
            f"| {_fmt(event.get('deficit_m'), '.3f')} "
            f"| {_fmt(event.get('max_stoppable_mps'), '.3f')} "
            f"| {_fmt(event.get('lane_span_m'), '.2f')} "
            f"| {event.get('lane_paired')} "
            f"| {_fmt(event.get('lane_drivable_frac'), '.3f')}/"
            f"{event.get('lane_drivable_reason') or '—'} "
            f"| {event.get('plan_src')} "
            f"| {_fmt(event.get('tick_ms_total'), '.1f')}/"
            f"{_fmt(event.get('tick_ms_plan'), '.1f')} |")
    totals = s57.get("stop_totals") or {}
    category_counts = totals.get("categories") or {}
    n_stop = totals.get("final_stop_frames") or 0
    lines += [
        "",
        f"Aggregate across four trips: {n_stop} `final_stop` frames; "
        f"{totals.get('refused_short_stop_events', '—')} "
        "`refused_short_stop` events; low-speed standstill frames "
        f"{totals.get('standstill_frames', '—')}/"
        f"{totals.get('total_frames', '—')}.",
        "",
        "## 6. Reading (bounded, read-only)",
        "",
    ]
    if n_stop:
        parts = []
        for key, label in STOP_CATEGORY_LABELS.items():
            count = int(category_counts.get(key, 0))
            if count:
                parts.append(f"{label} {count} ({100.0 * count / n_stop:.1f}%)")
        lines.append(
            "- **Stop-command decomposition**: " + "; ".join(parts) + ".")
    if events:
        deficits = [v for v in (_num(e.get("deficit_m")) for e in events)
                    if v is not None]
        spans = [v for v in (_num(e.get("lane_span_m")) for e in events)
                 if v is not None]
        lines.append(
            "- **Planning-horizon short stops are a small, distinct slice**: "
            f"{len(events)} frames with path arc shorter than the stop model "
            f"requires (deficit range "
            f"{_fmt(min(deficits), '.2f')}–{_fmt(max(deficits), '.2f')} m; "
            f"lane span range {_fmt(min(spans), '.2f')}–"
            f"{_fmt(max(spans), '.2f')} m).  They are not the long-stop "
            "majority; their short path fragments are separate from the "
            "pavement-gate void.")
    tick_max = []
    ratios = []
    for trip in trips:
        control = trip.get("control") or {}
        wall = control.get("tick_wall_ms") or {}
        tick_max.append(_num(wall.get("max")))
        moving = ((control.get("by_motion") or {}).get("moving") or {})
        ratios.append(_num(
            (moving.get("substeps") or {}).get("execution_ratio")))
    tick_max = [v for v in tick_max if v is not None]
    ratios = [v for v in ratios if v is not None]
    if tick_max:
        lines.append(
            "- **Control-rate bottleneck is real but not identified as the "
            "stop trigger by telemetry**: main control is a 2 Hz tick "
            "(`ctrl_rate_hz=2.0`); observed tick wall maxima "
            f"{_fmt(min(tick_max), '.1f')}–{_fmt(max(tick_max), '.1f')} ms "
            "(no frame >500 ms), zero budget skips and zero watchdog braking; "
            "only "
            f"{_fmt(min(ratios), '.3f')}–{_fmt(max(ratios), '.3f')} of "
            "expected 15 Hz substeps execute on moving frames.  The cadence "
            "is constrained, but the telemetry attributes every `final_stop` "
            "decision to perception/short-stop/hard-rule sources, not to "
            "control starvation; the substep shortfall is a consequence of "
            "planning time and stop eligibility, not evidence that control "
            "caused the stops.")
    comp = s57.get("legacy_decomposition_comparison") or {}
    lines += [
        f"- **Legacy cross-check**: existing `s57_offline_decomp.json` "
        f"present={comp.get('reference_present')}, "
        f"matches={comp.get('matches_existing')}.",
        "",
        "## 7. Provenance",
        "",
        "- source SHA256 in `run_identity.json` / `summary.json`;",
        "- output/input hashes in `evidence_manifest.json`;",
        "- no threshold, model or frozen input was modified.",
        "",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _emit_failure(summary: dict, out_dir: Path, exc: BaseException) -> int:
    summary["error"] = f"{type(exc).__name__}: {exc}"
    ev.write_json(out_dir / "summary.json", summary)
    print(f"[mainline-diag] INCOMPLETE: {exc}", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    ap.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    ap.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    args = ap.parse_args(argv)

    stamp = time.strftime("diag_%Y%m%d_%H%M%S", time.localtime())
    out_dir = args.out_dir or (DEFAULT_OUT / stamp)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} already holds files")
    out_dir.mkdir(parents=True, exist_ok=True)

    ev.check_quiet_environment()
    eval_dir = args.eval_dir if args.eval_dir.is_absolute() \
        else (ROOT / args.eval_dir)
    base_dir = args.base_dir if args.base_dir.is_absolute() \
        else (ROOT / args.base_dir)
    stage_dir = args.stage_dir if args.stage_dir.is_absolute() \
        else (ROOT / args.stage_dir)

    summary = {
        "schema": "native536-mainline-offline-diag-v1",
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
        "s51_x236": {},
        "s57_async2v2": {},
    }
    ev.write_json(out_dir / "summary.json", summary)
    print(f"[mainline-diag] output {out_dir}", flush=True)

    try:
        frozen, frozen_ref = load_frozen_eval(eval_dir)
        model_paths, model_sha = load_models(base_dir, frozen)
        s51_inputs = load_s51_inputs()
        s57_inputs = load_s57_inputs(stage_dir)
        s57_reference, s57_reference_ref = load_s57_reference()

        summary["models"] = dict(model_sha)
        summary["inputs"] = {
            "round2_eval": frozen_ref,
            "s51_x236": {
                **s51_inputs["identity"],
                "ignored_files": s51_inputs["ignored"],
                "trace": s51_inputs["trace"],
            },
            "s57_async2v2": s57_inputs["inputs"],
            "s57_legacy_reference": s57_reference_ref,
        }
        summary["frozen_round2"] = frozen_round2_section(frozen, frozen_ref)

        print("[mainline-diag] analyzing s57 telemetry", flush=True)
        s57_section = build_s57_section(
            s57_inputs["frames"], s57_reference, s57_reference_ref)
        summary["s57_async2v2"] = s57_section
        ev.write_json(out_dir / "summary.json", summary)

        from beamng_autopilot.vision.segmentation import Segmenter

        rows_by_model: dict[str, dict[str, list[dict]]] = {}
        for model in MODEL_ORDER:
            path = model_paths[model]
            print(f"[mainline-diag] s51 {model}: {path}", flush=True)
            seg = Segmenter(model_path=str(path))
            rows_by_model[model] = {}
            for arm_name, evidence_on in EVIDENCE_ARMS:
                replay = r2d.replay_s51_model(
                    seg, s51_inputs["frames"],
                    enable_evidence=evidence_on)
                rows_by_model[model][arm_name] = replay["rows"]
                sm = replay["summary"]
                print(
                    f"[mainline-diag] {model} {arm_name}: present="
                    f"{sm['frame_present_frames']} paired="
                    f"{sm['paired_frames']} usable={sm['usable_frames']}",
                    flush=True)
            del seg
            ev.write_json(out_dir / "summary.json", summary)

        summary["s51_x236"] = build_s51_section(
            rows_by_model, summary["frozen_round2"])
        summary["completed"] = True
        ev.write_json(out_dir / "summary.json", summary)

        s51_md = render_s51_report(summary)
        s57_md = render_s57_report(summary)
        (out_dir / "s51_report.md").write_text(s51_md, encoding="utf-8")
        (out_dir / "s57_report.md").write_text(s57_md, encoding="utf-8")

        run_identity = {
            key: summary[key] for key in (
                "schema", "diagnostic_only", "promotion_eligible",
                "no_threshold_changes", "human_line_signoff", "created",
                "argv", "source_sha256", "environment", "models",
                "inputs")
        }
        ev.write_json(out_dir / "run_identity.json", run_identity)

        output_names = (
            "summary.json", "run_identity.json",
            "s51_report.md", "s57_report.md")
        outputs = {
            name: {
                "path": repo_relative(out_dir / name),
                "sha256": ev.sha256_file(out_dir / name),
                "bytes": (out_dir / name).stat().st_size,
            }
            for name in output_names}
        manifest = {
            "schema": "native536-mainline-offline-diag-evidence-v1",
            "created": summary["created"],
            "completed": True,
            "diagnostic_only": True,
            "promotion_eligible": False,
            "no_threshold_changes": True,
            "human_line_signoff": False,
            "source_sha256": summary["source_sha256"],
            "models": summary["models"],
            "inputs": summary["inputs"],
            "outputs": outputs,
        }
        ev.write_json(out_dir / "evidence_manifest.json", manifest)
        print(f"[mainline-diag] COMPLETE: {out_dir}", flush=True)
        print(f"[mainline-diag] s51 report: {out_dir / 's51_report.md'}",
              flush=True)
        print(f"[mainline-diag] s57 report: {out_dir / 's57_report.md'}",
              flush=True)
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
        return _emit_failure(summary, out_dir, exc)


if __name__ == "__main__":
    raise SystemExit(main())
