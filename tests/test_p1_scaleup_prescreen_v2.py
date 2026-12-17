"""Unit tests for the guardrails-v2 multi-segment P1 prescreen."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


@pytest.fixture(scope="module")
def tool():
    name = "_p1_scaleup_prescreen_v2_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_p1_scaleup_prescreen_v2.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _metrics(**overrides):
    base = {
        "road_px": 60000, "line_px": 0, "bg_px": 156008,
        "road_frac": 0.35, "road_luma_p50": 120.0,
        "road_near_black_frac": 0.0,
        "bg_luma_p50": 100.0, "bg_luma_p90": 140.0,
        "line_luma_p50": 180.0,
        "line_px_full": 0, "line_px_lower": 0, "line_px_left": 0,
        "line_left_x_median": None, "line_lower_x_median": None,
        "center_straddle_frac": 0.0,
        "line_lower_x_hist10": [0.0] * 10,
    }
    base.update(overrides)
    return base


def test_schemas_probe_spec_v2_fail_closed(tool):
    assert hasattr(tool, "time")
    assert tool.SCHEMA == "native536-p1-prescreen-v2"
    assert tool.PROBE_SPEC_SCHEMA == "native536-p1-prescreen-probes-v2"
    assert tool.VISUAL_REVIEW_SCHEMA == (
        "native536-p1-prescreen-visual-review-v2")
    probe = {
        "probe_id": "p1", "target_id": "T1", "map": "italy",
        "road_id": "1", "tod": "12:00", "weather_preset": "sunny",
        "headlights": 0, "quality_mode": "day",
        "drive_in_lane": False, "selected": True,
    }
    out = tool.validate_probe_spec({
        "schema": tool.PROBE_SPEC_SCHEMA, "probes": [probe]})
    assert out[0]["drive_in_lane"] is False
    with pytest.raises(tool.PrescreenError):
        tool.validate_probe_spec({
            "schema": "native536-p1-prescreen-probes-v1", "probes": [probe]})


def test_multi_segment_starts_cover_start_mid_end(tool):
    # 10 nodes, 100 m spacing = 900 m road along +x.
    nodes = np.array([[i * 100.0, 0.0] for i in range(10)])
    heights = [float(i) for i in range(10)]
    indices = list(range(10))
    segs, errs = tool.build_multi_segment_starts(
        nodes, heights, indices, road_start={"start_direction": 1})
    assert errs == []
    assert [s["segment"] for s in segs] == ["start", "mid", "end"]
    assert len({s["start_node_index"] for s in segs}) == 3
    fracs = [s["route_fraction"] for s in segs]
    assert fracs == sorted(fracs)
    assert fracs[0] < fracs[1] < fracs[2]
    assert all(abs(s["start_heading"]) < 1e-9 for s in segs)
    assert len({s["start_node_index"] for s in segs}) == 3

    # Reverse travel direction: head west and still three ordered segments.
    rev, errs = tool.build_multi_segment_starts(
        nodes, heights, indices, start_direction=-1)
    assert errs == []
    assert all(abs(abs(s["start_heading"]) - np.pi) < 1e-5 for s in rev)
    assert [s["route_fraction"] for s in rev] == sorted(
        s["route_fraction"] for s in rev)

    # Explicit start override anchors start; mid/end progress ahead.
    ov, errs = tool.build_multi_segment_starts(
        nodes, heights, indices, start_node_index=4, start_direction=1)
    assert errs == []
    assert ov[0]["start_node_index"] == 4
    assert ov[0]["route_fraction"] < ov[1]["route_fraction"]
    assert ov[1]["route_fraction"] < ov[2]["route_fraction"]

    short, errs = tool.build_multi_segment_starts(
        nodes[:2], heights[:2], [0, 1])
    assert short == [] and errs


def test_road0_summary_and_segment_gate(tool):
    clean = tool.summarize_road0_samples([{
        "stage": "after_warmup",
        "diagnostic": {
            "foreground_center_road_frac": 0.95,
            "half_split_asymmetry": False,
            "suspect_road0_truncation": False,
        },
    }])
    assert clean["frames_checked"] == 1
    assert clean["frames_suspect"] == 0
    suspect = tool.summarize_road0_samples([{
        "stage": "step_1",
        "diagnostic": {
            "foreground_center_road_frac": 0.40,
            "half_split_asymmetry": True,
            "suspect_road0_truncation": True,
        },
    }])
    assert suspect["frames_suspect"] == 1
    assert suspect["min_foreground_center_road_frac"] == 0.40

    road = {"geometry_ok": True}
    drive = {
        "warmup_moved_m": 12.0,
        "displacements_m": [9.0] * 8,
        "route_road_id_ok": True,
        "driving_state_issues": [],
    }
    samples = [dict(_metrics(), stage="after_warmup", displacement_m=0.0)]
    samples += [dict(_metrics(), stage=f"step_{i}", displacement_m=10.0)
                for i in range(1, 9)]
    ok = tool.evaluate_segment_gate(
        road, _metrics(), "day", True, drive_result=drive,
        lane_samples=samples, drive_in_lane=False,
        road0_summary=clean)
    assert ok["ok"] is True
    assert ok["guardrails_version"] == "native536-p1-guardrails-v2"
    assert ok["lane_gate"]["count"] == 9
    assert ok["road0_gate"]["ok"] is True

    bad_line_samples = [dict(s) for s in samples]
    bad_line_samples[3] = dict(
        bad_line_samples[3], line_px=12, line_px_lower=12)
    bad = tool.evaluate_segment_gate(
        road, _metrics(), "day", True, drive_result=drive,
        lane_samples=bad_line_samples, drive_in_lane=False,
        road0_summary=clean)
    assert bad["ok"] is False
    assert any("lane:" in r for r in bad["reasons"])

    bad_r0 = tool.evaluate_segment_gate(
        road, _metrics(), "day", True, drive_result=drive,
        lane_samples=samples, drive_in_lane=False,
        road0_summary=suspect)
    assert bad_r0["ok"] is False
    assert "road0_truncation_suspect" in bad_r0["reasons"]

    wrong_way = tool.evaluate_segment_gate(
        road, _metrics(line_px=80, line_px_lower=80, line_px_left=0,
                       line_lower_x_median=0.61), "day", True,
        drive_result=drive, lane_samples=samples, drive_in_lane=True,
        road0_summary=clean)
    assert wrong_way["ok"] is False
    assert any("wrong_way_centerline_right_of_vehicle" in r
               for r in wrong_way["reasons"])


def test_aggregate_probe_gates_requires_three_segments(tool):
    def _seg(name):
        return {
            "segment": name,
            "gates": {
                "ok": True, "reasons": [], "advisory": [],
                "guardrails_version": "native536-p1-guardrails-v2",
                "truth_quality": {}, "drive_gate": {}, "lane_gate": {},
                "road0_gate": {}, "headlight_effect_ok": None,
            },
        }

    good = tool.aggregate_probe_gates(
        [_seg("start"), _seg("mid"), _seg("end")])
    assert good["ok"] is True
    assert good["segment_count"] == 3
    missing = tool.aggregate_probe_gates([_seg("start"), _seg("mid")])
    assert missing["ok"] is False
    assert "multi_segment_coverage_incomplete" in missing["reasons"]
    assert tool.aggregate_probe_gates([])["ok"] is False


def _segment_rec(tool, name, n_steps=8, **overrides):
    rec = {
        "segment": name,
        "route_fraction": {"start": 0.15, "mid": 0.5, "end": 0.8}[name],
        "start": {
            "segment": name, "start_node_index": 1,
            "start_direction": 1, "start_heading": 0.0,
            "start_node_xy": [0.0, 0.0], "start_z": 0.0,
        },
        "status": "probed",
        "metrics": _metrics(),
        "extra_metrics": {},
        "headlights_verified": True,
        "road0_summary": {
            "frames_checked": n_steps + 1,
            "frames_suspect": 0,
            "min_foreground_center_road_frac": 0.9,
        },
        "drive_result": {
            "ok": True, "warmup_moved_m": 12.0,
            "displacements_m": [9.0] * n_steps,
            "driving_state_issues": [], "route_road_id_ok": True,
        },
        "drive_lane_samples": [
            {"stage": "after_warmup", "ok": True}]
        + [{"stage": f"step_{i}", "ok": True}
           for i in range(1, n_steps + 1)],
        "gates": {"ok": True, "reasons": []},
        "preview": {"path": "x.png", "sha256": "a" * 64},
    }
    rec.update(overrides)
    return rec


def _finalize_case(tool, tmp_path, name, segments):
    probe = {
        "probe_id": "p1", "target_id": "T1", "asset": "A",
        "stratum": "day", "map": "utah", "road_id": "1",
        "probe_index": 0, "selected": True, "status": "probed",
        "start": segments[0]["start"],
        "preview": {"path": "x.png", "sha256": "a" * 64},
        "requested": {"tod": "12:00", "weather_preset": "sunny",
                      "headlights": 0, "quality_mode": "day",
                      "drive_in_lane": False},
        "metrics": segments[0]["metrics"],
        "drive_result": segments[0]["drive_result"],
        "drive_lane_samples": segments[0]["drive_lane_samples"],
        "road0_summary": {"frames_checked": 9, "frames_suspect": 0},
        "gates": {"ok": True, "reasons": []},
        "segments": segments,
    }
    verify = {
        "schema": tool.SCHEMA, "mode": "probe_spec",
        "cross_target_validation": {"passed": True},
        "maps": [{
            "map": "utah", "status": "completed",
            "roads": {"1": {"start": segments[0]["start"]}},
            "probes": [probe],
        }],
    }
    vp = tmp_path / f"{name}_verify.json"
    vp.write_text(json.dumps(verify), encoding="utf-8")
    rv = tmp_path / f"{name}_review.json"
    rv.write_text(json.dumps({
        "schema": tool.VISUAL_REVIEW_SCHEMA,
        "reviews": [{"target_id": "T1", "visual_ok": True,
                     "stratum_match": True, "stratum": "day"}],
    }), encoding="utf-8")
    return SimpleNamespace(
        finalize_verify=vp, visual_review=rv,
        reserved_spec_out=tmp_path / f"{name}_spec.json",
        final_out=tmp_path / f"{name}_final.json")


def test_finalize_requires_multi_segment_coverage(tool, tmp_path):
    full = [_segment_rec(tool, n) for n in ("start", "mid", "end")]
    short = [_segment_rec(tool, "start", n_steps=4),
             _segment_rec(tool, "mid"), _segment_rec(tool, "end")]
    with pytest.raises(SystemExit, match="coverage"):
        tool.finalize_selection(
            _finalize_case(tool, tmp_path, "short", short))
    suspect = [_segment_rec(tool, "start"),
               _segment_rec(tool, "mid", road0_summary={
                   "frames_checked": 9, "frames_suspect": 1}),
               _segment_rec(tool, "end")]
    with pytest.raises(SystemExit, match="road0 truncation suspect"):
        tool.finalize_selection(
            _finalize_case(tool, tmp_path, "r0bad", suspect))
    missing = [_segment_rec(tool, "start"), _segment_rec(tool, "mid")]
    with pytest.raises(SystemExit, match="segments"):
        tool.finalize_selection(
            _finalize_case(tool, tmp_path, "missing", missing))
    args = _finalize_case(tool, tmp_path, "full", full)
    report = tool.finalize_selection(args)
    assert report["schema"] == tool.FINAL_SCHEMA
    assert report["mode"] == "final_selection"
    assert args.final_out.is_file()
    assert args.reserved_spec_out.is_file()
    spec = json.loads(args.reserved_spec_out.read_text(encoding="utf-8"))
    assert spec["schema"] == tool.RESERVED_TARGETS_SCHEMA
    prescreen = spec["targets"][0]["prescreen"]
    assert prescreen["multi_segment"]["sampling"] == [
        "start", "mid", "end"]
    assert len(prescreen["segments"]) == 3


def test_merge_v2_reports_recomputes_cross_target(tool, tmp_path):
    specs = [{
        "probe_id": "p1", "target_id": "T1", "asset": "A",
        "stratum": "s1", "map": "utah", "road_id": "1", "tod": "12:00",
        "weather_preset": "sunny", "headlights": 0, "quality_mode": "day",
        "drive_in_lane": True,
        "drive_check": True, "headlight_effect": False, "selected": True,
    }, {
        "probe_id": "p2", "target_id": "T2", "asset": "A",
        "stratum": "s2", "map": "italy", "road_id": "2", "tod": "12:00",
        "weather_preset": "sunny", "headlights": 0, "quality_mode": "day",
        "drive_in_lane": False,
        "drive_check": True, "headlight_effect": False, "selected": True,
    }]
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({
        "schema": tool.PROBE_SPEC_SCHEMA, "probes": specs}),
        encoding="utf-8")
    reports = []
    for i, (mkey, rid, tid) in enumerate(
            [("utah", "1", "T1"), ("italy", "2", "T2")]):
        snap = tmp_path / f"snap_{mkey}.json"
        snap.write_text(json.dumps({
            "nodes": [[i * 1000.0, 0.0], [i * 1000.0 + 10.0, 0.0]],
            "node_roads": [rid, rid],
        }), encoding="utf-8")
        rp = tmp_path / f"report_{mkey}.json"
        rp.write_text(json.dumps({
            "schema": tool.SCHEMA, "mode": "probe_spec",
            "registry": {"path": "r.json", "sha256": "abc"},
            "maps": [{
                "map": mkey, "status": "completed",
                "roadnet_snapshot": {"path": str(snap)},
                "probes": [{
                    "probe_id": f"p{i + 1}", "target_id": tid,
                    "asset": "A", "stratum": f"s{i + 1}",
                    "map": mkey, "road_id": rid,
                    "preview": {"path": "x.png", "sha256": "deadbeef"},
                }],
            }],
        }), encoding="utf-8")
        reports.append(rp)
    out = tmp_path / "merged"
    report = tool.merge_probe_reports(reports, spec_path, out)
    assert [m["map"] for m in report["maps"]] == ["utah", "italy"]
    assert report["cross_target_validation"]["passed"] is True
    assert [t["id"] for t in report["targets"]] == ["T1", "T2"]
    assert (out / "probes_report.json").is_file()
