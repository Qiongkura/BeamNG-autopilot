"""Pure unit tests for the native536 mainline offline diagnostics.

These tests do not load a checkpoint, import the segmentation model stack or
connect to BeamNG.  They exercise the pure s51/s57 analysis helpers and the
explicit read-only report contract.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


@pytest.fixture(scope="module")
def tool():
    name = "_native536_mainline_offline_diag_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_mainline_offline_diag.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _s51_row(frame, *, present, paired=False, two_sided=False,
             usable=False, mode="pair", span=8.0, center_n=4,
             road_px=60000, line_px=5000, c1_checked=True, c1_pass=True,
             c1_frac=1.0, c1_n=4, c12_pass=None):
    if c12_pass is None:
        c12_pass = c1_pass
    planes = {}
    for plane in ("road_plane_eval", "production_plane"):
        planes[plane] = {
            "c1": {
                "frac": c1_frac, "n": c1_n, "checked": c1_checked,
                "pass": bool(c1_checked and c1_pass),
                "reject": bool(c1_checked and not c1_pass),
                "grid_cells": 300,
            },
            "c12": {
                "frac": 1.0 if c12_pass else 0.2, "n": c1_n,
                "checked": c1_checked,
                "pass": bool(c1_checked and c12_pass),
                "reject": bool(c1_checked and not c12_pass),
                "grid_cells": 300,
            },
        }
    return {
        "frame": frame,
        "filename": f"frame_d{frame + 1:05d}.npz",
        "x": float(frame), "speed": None, "markings_count": 1,
        "markings_present": True, "frame_present": present,
        "paired": paired, "two_sided": two_sided, "inferred": False,
        "usable": usable, "mode": mode if present else "none_unpaired",
        "span_m": span if present else None, "width_m": 3.5,
        "confidence": 0.7, "center_n": center_n if present else 0,
        "road_mask_valid": True, "road_px": road_px, "line_px": line_px,
        "line_only_px": line_px, "drivable": planes,
    }


def test_render_reports_state_read_only_contract(tool):
    summary = {
        "completed": True, "diagnostic_only": True,
        "promotion_eligible": False, "no_threshold_changes": True,
        "human_line_signoff": False,
        "s51_x236": {}, "s57_async2v2": {},
        "inputs": {"s57_async2v2": {}},
    }
    s51 = tool.render_s51_report(summary)
    s57 = tool.render_s57_report(summary)
    for text in (s51, s57):
        assert "diagnostic only" in text
        assert "no criterion, threshold, checkpoint, model or dataset" in text
        assert "no training, no game connection, no deployment" in text
        assert "human_line_signoff=false" in text
    assert "Frozen Round-2 C1/C4 context" in s51
    assert "Downstream pairing chain" in s51
    assert "Per-trip timing and control cadence" in s57
    assert "Final-stop causes" in s57
    assert "Planning-horizon short-stop" in s57


def test_frozen_round2_section_counts_c1(tool):
    rows = {
        name: [{"frame": i, "asphalt_share": 0.5}
               for i in range(tool.ev.EXPECTED_TRIP_FRAMES)]
        for name in tool.MODEL_ORDER
    }
    for index in tool.ev.C1_FRAMES:
        for name in tool.CANDIDATE_MODELS:
            rows[name][index]["asphalt_share"] = 1.0
    frozen = {
        "evaluation_completed": True, "promotion_pass": False,
        "promotion_failures": ["x"], "primary_models": list(
            tool.CANDIDATE_MODELS),
        "model_sha256": {name: "a" * 64 for name in tool.MODEL_ORDER},
        "lane_ahead": rows,
        "criteria": {
            "deployed": {"1": {"pass": False}},
            "s42_last": {"1": {"pass": True}},
            "s1337_last": {"1": {"pass": True}},
            "s2026_last": {"1": {"pass": True}},
            "_c4": {"pass": True, "pairs": {}},
        },
    }
    out = tool.frozen_round2_section(
        frozen, {"path": "x", "sha256": "b" * 64})
    assert out["promotion_pass"] is False
    assert out["c1_asphalt_share"]["deployed"]["below_0_6"] == 25
    assert out["c1_asphalt_share"]["s42_last"]["equal_1_0"] == 25
    assert out["criteria_c1"]["deployed"]["pass"] is False
    assert out["criteria_c4"]["pass"] is True


def test_analyze_s51_rows_chain_flips_and_ungated(tool):
    deployed = [
        _s51_row(0, present=True, paired=True, two_sided=True, usable=True,
                 span=20.0, c1_pass=False, c1_frac=0.4, c12_pass=True),
        _s51_row(1, present=True, paired=False, usable=True,
                 mode="mirror_left", span=12.0),
        _s51_row(2, present=False, usable=False),
    ]
    candidate = [
        _s51_row(0, present=True, paired=True, two_sided=True, usable=True,
                 span=9.0, c1_checked=False, c1_n=2),
        _s51_row(1, present=True, paired=True, two_sided=True, usable=True,
                 span=15.0),
        _s51_row(2, present=True, paired=False, usable=True,
                 mode="centre_line_own_lane", span=25.0),
    ]
    out = tool.analyze_s51_rows(candidate, deployed)
    assert out["chain"]["frames"] == 3
    assert out["chain"]["frame_present"] == 3
    assert out["chain"]["paired"] == 2
    assert out["chain"]["two_sided"] == 2
    assert out["chain"]["usable"] == 3
    flips = out["frame_flips_vs_deployed"]
    assert flips["frame_present"]["gain_frames"] == [2]
    assert flips["paired"]["gain_frames"] == [1]
    assert flips["two_sided"]["gain_frames"] == [1]
    plane = out["drivable"]["road_plane_eval"]
    assert plane["c1"]["checked_frames"] == 2
    assert plane["c1"]["pass_frames"] == 2
    assert plane["c1"]["ungated"][0]["frame"] == 0
    assert plane["c12"]["pass_frames"] == 2
    assert plane["c1_vs_c12"]["fail_to_pass_frames"] == []
    span_ratio = out["span_ratio_vs_deployed"]
    assert span_ratio["both_present_frames"] == 2
    assert span_ratio["candidate_shorter_frames"] == 1
    assert span_ratio["candidate_longer_frames"] == 1
    assert out["modes_all_frames"]["centre_line_own_lane"] == 1
    assert out["modes_frame_present"]["pair"] == 2


def test_s51_ungated_present_and_c12_flip(tool):
    rows = [
        _s51_row(0, present=True, paired=True, usable=True,
                 c1_checked=False, c1_n=2, c1_pass=False),
        _s51_row(1, present=True, paired=True, usable=True,
                 c1_pass=False, c12_pass=True),
    ]
    out = tool.analyze_s51_rows(rows)
    p = out["drivable"]["road_plane_eval"]
    assert p["c1"]["ungated_present_frames"] == 1
    assert p["c1"]["ungated"][0]["gate_n"] == 2
    assert p["c1"]["rejected_frames"] == [1]
    assert p["c1_vs_c12"]["fail_to_pass_frames"] == [1]


def _s57_frame(index=0, *, speed=4.0, stop=False, source="fsd",
               reason="-", plan_src="perception-curve", paired=1,
               mode="pair", drivable_reason="", drivable_frac=1.0,
               nopath_mechanism=None, final_stop_plan=None,
               refused=False):
    frame = {
        "t": float(index),
        "pos": [-100.0 - index, 0.0, 0.0],
        "speed": speed,
        "final_stop": stop,
        "source": source,
        "reason": reason,
        "frame_ms": {"local": 20.0, "tick": 250.0, "grid_mon": 8.0,
                     "rest": 40.0},
        "tick_ms": {"ring": 110.0, "range": 100.0, "plan": 12.0,
                    "total": 250.0},
        "plan_src": plan_src,
        "n_candidates": 13, "n_eval": 0,
        "control_interval_s": 0.5,
        "cmd_gap_s": 0.5,
        "substeps_expected": 8,
        "substeps_executed": 0 if stop else 1,
        "substeps_shortfall": 8 if stop else 7,
        "substeps_skip_reason": (
            "control_not_eligible" if stop else None),
        "tick_wall_ms": 270.0,
        "budget_s": 0.25,
        "budget_skips": [],
        "watchdog_braked": False,
        "ctrl_rate_hz": 2.0,
        "lane_paired": paired,
        "lane_pair_debug": {"mode": mode, "result": {"span_m": 5.0}},
        "lane_drivable": {
            "frac": drivable_frac, "n": 4,
            "reason": drivable_reason},
        "hold_audit": {
            "remaining_arc_m": 8.0, "required_stop_m": 9.0},
        "plan_rejects": {"lane_cross": 2},
        "plan_blocked": ("no_perception_lane"
                         if reason == "no drivable path" else ""),
        "no_path_mechanism": nopath_mechanism,
        "plan_speed": 4.0,
    }
    if refused:
        frame["source"] = "refused_short_stop"
        frame["speed"] = 6.0
        frame["lane_drivable"]["frac"] = 1.0
    if final_stop_plan:
        frame["plan_src"] = final_stop_plan
    return frame


def test_stop_cause_classification_is_exclusive(tool):
    cases = [
        (_s57_frame(stop=True, refused=True), "planning_horizon_short_stop"),
        (_s57_frame(
            stop=True, source="none", reason="no drivable path",
            paired=1, mode="pair",
            drivable_reason="centre off observed pavement",
            drivable_frac=0.0, nopath_mechanism="perception_lane_missing"),
         "perception_pavement_gate_void"),
        (_s57_frame(
            stop=True, source="none", reason="no drivable path",
            paired=0, mode="none_unpaired",
            nopath_mechanism="perception_lane_missing"),
         "perception_lane_pair_absent"),
        (_s57_frame(
            stop=True, source="none",
            reason="planned vehicle body crosses lane boundary"),
         "hard_rule_planned_body_cross"),
        (_s57_frame(stop=True, source="none", reason="other"),
         "other_final_stop"),
    ]
    for frame, expected in cases:
        assert tool.classify_final_stop(frame) == expected


def test_s57_stop_standstill_refused_and_control(tool):
    rise = _s57_frame(0, speed=4.0)
    refused = _s57_frame(1, stop=True, refused=True)
    refused["hold_audit"] = {"remaining_arc_m": 5.381,
                             "required_stop_m": 8.175}
    gate = _s57_frame(
        2, speed=0.2, stop=True, source="none", reason="no drivable path",
        paired=1, mode="pair",
        drivable_reason="centre off observed pavement",
        drivable_frac=0.0, nopath_mechanism="perception_lane_missing")
    absent = _s57_frame(
        3, speed=0.1, stop=True, source="none", reason="no drivable path",
        paired=0, mode="none_unpaired",
        nopath_mechanism="perception_lane_missing")
    moving = _s57_frame(4, speed=5.0)
    frames = [rise, refused, gate, absent, moving]

    stops = tool.s57_stop_summary(frames)
    assert stops["total_frames"] == 3
    assert stops["categories"] == {
        "perception_lane_pair_absent": 1,
        "perception_pavement_gate_void": 1,
        "planning_horizon_short_stop": 1,
    }
    stand = tool.s57_standstill_summary(frames)
    assert stand["frames"] == 2
    assert len(stand["intervals"]) == 1
    interval = stand["intervals"][0]
    assert interval["start_frame"] == 2
    assert interval["end_frame"] == 3
    assert interval["final_stop_frames"] == 2
    assert interval["final_stop_causes"] == {
        "perception_lane_pair_absent": 1,
        "perception_pavement_gate_void": 1,
    }
    events = tool.s57_refused_events(frames, "x")
    assert len(events) == 1
    event = events[0]
    assert event["deficit_m"] == pytest.approx(2.794)
    assert event["max_stoppable_mps"] == pytest.approx(4.142, abs=1e-3)
    assert event["lane_span_m"] == 5.0
    assert len(event["post_frames_next_5"]) == 3

    control = tool.s57_control_summary(frames)
    assert control["ctrl_rate_hz_values"] == ["2.0"]
    assert control["tick_wall_gt_500ms_frames"] == []
    assert control["frames_with_budget_skips"] == 0
    assert control["watchdog_braked_frames"] == 0
    moving_sub = control["by_motion"]["moving"]["substeps"]
    stop_sub = control["by_motion"]["final_stop"]["substeps"]
    assert moving_sub["substeps_expected"] == 16
    assert moving_sub["substeps_executed"] == 2
    assert moving_sub["execution_ratio"] == pytest.approx(0.125)
    assert stop_sub["skip_reasons"] == {"control_not_eligible": 3}

    trip = tool.analyze_s57_trip(frames, "x")
    assert trip["trip"] == "s57_async2v2_x"
    assert trip["frames"] == 5
    assert trip["timing"]["plan_by_src"]["perception-curve"]["frames"] == 5
    assert trip["control"]["tick_wall_ms"]["max"] == 270.0
    assert trip["standstill"]["frames"] == 2


def test_wall_over_500_and_plan_latency(tool):
    frames = [_s57_frame(i) for i in range(3)]
    frames[1]["tick_wall_ms"] = 650.0
    frames[1]["tick_ms"]["plan"] = 90.0
    out = tool.s57_control_summary(frames)
    assert out["tick_wall_gt_500ms_frames"] == [1]
    trip = tool.analyze_s57_trip(frames, "x")
    plan = trip["timing"]["plan_by_src"]["perception-curve"]
    assert plan["plan_med"] == 12.0
    assert plan["plan_p90"] == pytest.approx(74.4)
    assert plan["plan_max"] == 90.0


def test_load_frozen_eval_fails_closed(tool, tmp_path):
    with pytest.raises(tool.ev.EvalIncomplete):
        tool.load_frozen_eval(tmp_path, expected_sha=None)
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({
        "evaluation_completed": False, "promotion_pass": False}),
        encoding="utf-8")
    with pytest.raises(tool.ev.EvalIncomplete):
        tool.load_frozen_eval(tmp_path, expected_sha=None)
    path.write_text(json.dumps({
        "evaluation_completed": True, "promotion_pass": False,
        "primary_models": ["s42_last", "s1337_last", "s2026_last"],
        "model_sha256": {},
        "lane_ahead": {},
    }), encoding="utf-8")
    with pytest.raises(tool.ev.EvalIncomplete):
        tool.load_frozen_eval(tmp_path, expected_sha=None)


def test_source_identity_includes_all_pipeline_modules(tool):
    identity = tool.source_identity()
    for key in ("diag_script", "round2_diag_script", "eval_script",
                "fsd_drive", "fsd_stack", "segmentation", "semantic",
                "pairing", "tracking", "reference", "occupancy",
                "geometry", "constants"):
        assert key in identity
        assert len(identity[key]) == 64
