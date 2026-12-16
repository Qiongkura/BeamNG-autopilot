"""Pure unit tests for the read-only P1 route prescreen."""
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
    name = "_p1_prescreen_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_p1_prescreen.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _linear_nodes(x0, n, step=10.0):
    return [[x0 + step * i, 0.0] for i in range(n)]


def test_exclusion_index_and_road_geometry_gates(tool):
    registry = {"sets": {
        "s": {"road_ids_by_map": {"utah": ["1"]},
              "positions_by_map": {"utah": [[0.0, 0.0]]}},
    }}
    ex_roads, ex_pos = tool.exclusion_index(registry)
    assert ex_roads["utah"] == {"1"}
    assert ex_pos["utah"] == [[0.0, 0.0]]
    nodes = _linear_nodes(1000.0, 11, step=100.0)
    groups = {"2": list(range(11))}
    trees = tool.build_overlap_trees(groups, nodes)
    rec = tool.evaluate_road_geometry(
        map_name="utah", rid="2", nodes=nodes, heights=[1.0] * 11,
        indices=list(range(11)), trees=trees, ex_roads=set(),
        ex_positions=ex_pos["utah"],
        raw_meta={"drivability": "0.8", "material": "AsphaltRoad"})
    assert rec["geometry_ok"] is True
    assert rec["polyline_length_m"] == pytest.approx(1000.0)
    assert rec["min_distance_to_exclusions_m"] > 500.0
    assert rec["start"]["start_node_index"] == 5
    assert rec["start"]["start_direction"] == 1
    assert rec["start"]["start_heading"] == pytest.approx(0.0)

    # overlapping DecalRoad >= 10% nodes within 5 m rejects
    overlap_nodes = nodes + nodes[:2]
    overlap_node_roads = ["2.0"] * 11 + ["3.0", "3.0"]
    groups2 = tool.road_groups_from_node_roads(overlap_node_roads)
    trees2 = tool.build_overlap_trees(groups2, overlap_nodes)
    rec2 = tool.evaluate_road_geometry(
        map_name="utah", rid="2", nodes=overlap_nodes,
        heights=[1.0] * len(overlap_nodes),
        indices=groups2["2"], trees=trees2, ex_roads=set(),
        ex_positions=ex_pos["utah"],
        raw_meta={"drivability": "0.8", "material": "AsphaltRoad"})
    assert rec2["geometry_ok"] is False
    assert "overlapping_decalroad" in rec2["failures"]
    assert rec2["overlapping_decalroads"][0]["road_id"] == "3"

    # excluded road id / near exclusion / non-paved material / low drivability
    near_nodes = [[0.0, 0.0], [10.0, 10.0]]
    near_groups = {"2": [0, 1]}
    near_trees = tool.build_overlap_trees(near_groups, near_nodes)
    rec3 = tool.evaluate_road_geometry(
        map_name="utah", rid="2", nodes=near_nodes, heights=[0.0, 1.0],
        indices=[0, 1], trees=near_trees, ex_roads={"2"},
        ex_positions=ex_pos["utah"],
        raw_meta={"drivability": "0.2", "material": "dirt_track"})
    failures = set(rec3["failures"])
    assert "road_id_overlap_exclusion" in failures
    assert "length_below_500m" in failures
    assert "min_dist_below_500m" in failures
    assert "drivability_missing_or_below_gate" in failures
    assert rec3["material_suspect_advisory"] is True

    # a new map with zero exclusions passes vacuous geometry (except length)
    trees9 = tool.build_overlap_trees({"9": list(range(11))}, nodes)
    rec4 = tool.evaluate_road_geometry(
        map_name="hirochi_raceway", rid="9", nodes=nodes,
        heights=[1.0] * 11, indices=list(range(11)), trees=trees9,
        ex_roads=set(), ex_positions=[],
        raw_meta={"drivability": "0.8", "material": "Concrete"})
    assert rec4["geometry_ok"] is True
    assert rec4["no_same_map_exclusions"] is True
    assert rec4["min_distance_to_exclusions_m"] is None


def test_select_candidates_spatial_separation(tool):
    recs = [
        {"road_id": str(i), "geometry_ok": True,
         "polyline_length_m": 1000 - i, "center": [i * 100.0, 0.0]}
        for i in range(8)
    ]
    recs.append({"road_id": "bad", "geometry_ok": False,
                 "polyline_length_m": 9999, "center": [9000.0, 0.0]})
    chosen = tool.select_candidates(recs, max_candidates=3,
                                    min_sep_m=150.0)
    assert [r["road_id"] for r in chosen] == ["0", "2", "4"]


def test_start_pose_and_material_checks(tool):
    nodes = [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]]
    heights = [1.0, 2.0, 3.0]
    start, errs = tool.choose_start_pose(nodes, heights, [0, 1, 2], 1)
    assert errs == []
    assert start["start_node_index"] == 1
    assert start["start_direction"] == 1
    assert start["start_heading"] == pytest.approx(0.0)
    assert start["start_z"] == 2.0
    arr_start, arr_errs = tool.start_pose_at(
        np.asarray(nodes, dtype=float), np.asarray(heights, dtype=float),
        [0, 1, 2], 1, 1)
    assert arr_errs == []
    assert arr_start["start_heading"] == pytest.approx(0.0)
    back, errs2 = tool.choose_start_pose(nodes, heights, [0, 1, 2], -1)
    assert errs2 == []
    assert back["start_node_index"] == 2
    assert back["start_heading"] == pytest.approx(float(np.pi))
    bad, berr = tool.start_pose_at(nodes, heights, [0, 1, 2], 9, 1)
    assert bad is None and "not on target road" in berr[0]
    assert tool.material_is_suspect("GravelRoad") is True
    assert tool.material_is_suspect("road_invisible") is True
    assert tool.material_is_suspect("AsphaltRoad_variation_01") is False


def _lane_sample(stage, **overrides):
    sample = {
        "stage": stage, "road_frac": 0.35,
        "line_px_left": 0, "line_px_lower": 0,
        "line_left_x_median": None, "line_lower_x_median": None,
        "center_straddle_frac": 0.0, "line_lower_x_hist10": [0.0] * 10,
    }
    sample.update(overrides)
    return sample


def _unmarked_samples(n_steps=8):
    return ([_lane_sample("after_warmup")]
            + [_lane_sample(f"step_{i}", road_frac=0.34 + 0.001 * i)
               for i in range(1, n_steps + 1)])


def _marked_samples(n_steps=8):
    return ([_lane_sample("after_warmup", line_px_left=1000,
                          line_left_x_median=0.20,
                          center_straddle_frac=0.01)]
            + [_lane_sample(f"step_{i}", line_px_left=990 + i,
                            line_left_x_median=0.19 + 0.001 * i,
                            center_straddle_frac=0.01)
               for i in range(1, n_steps + 1)])


def test_drive_gate_and_probe_gates(tool):
    ok = tool.evaluate_drive_gate(10.0, [8.0] * 8)
    assert ok["ok"] is True
    assert ok["min_step_count"] == 8
    assert ok["min_total_step_dist_m"] == 64.0
    assert tool.MIN_STEP_COUNT * tool.MIN_STEP_DISP_M == 64.0
    assert tool.evaluate_drive_gate(9.9, [8.0] * 8)["ok"] is False
    assert tool.evaluate_drive_gate(10.0, [8.0] * 7)["ok"] is False
    assert tool.evaluate_drive_gate(
        10.0, [8.0] * 7 + [7.9])["ok"] is False
    metrics = {
        "road_px": 60000, "line_px": 0, "bg_px": 156008,
        "road_frac": 0.30, "road_luma_p10": 80.0,
        "road_luma_p50": 120.0, "road_luma_p90": 160.0,
        "road_near_black_frac": 0.0, "bg_luma_p10": 70.0,
        "bg_luma_p50": 100.0, "bg_luma_p90": 140.0,
        "line_luma_p10": None, "line_luma_p50": None,
        "line_luma_p90": None,
    }
    road = {"geometry_ok": True}
    drive = {"warmup_moved_m": 12.0, "displacements_m": [9.0] * 8,
             "driving_state_issues": []}
    gates = tool.evaluate_probe_gates(road, metrics, "day", True,
                                      drive_result=drive)
    assert gates["ok"] is True
    short_drive = dict(drive, displacements_m=[9.0] * 4)
    assert tool.evaluate_probe_gates(
        road, metrics, "day", True,
        drive_result=short_drive)["ok"] is False
    low = dict(metrics, road_frac=0.10)
    assert any("annotation_road_frac" in r
               for r in tool.evaluate_probe_gates(
                   road, low, "day", True)["reasons"])
    lowlight = dict(metrics, bg_luma_p50=50.0, bg_luma_p90=210.0,
                    road_luma_p50=35.0)
    gl = tool.evaluate_probe_gates(road, lowlight, "lowlight", True)
    assert gl["ok"] is True
    assert any("glare" in x for x in gl["advisory"])
    gl2 = tool.evaluate_probe_gates(road, lowlight, "lowlight", False)
    assert gl2["ok"] is False
    eff = tool.evaluate_probe_gates(
        road, metrics, "day", True,
        headlight_effect={"ok": False})
    assert eff["ok"] is False
    off_route = dict(drive, route_road_id_ok=False)
    gr = tool.evaluate_probe_gates(
        road, metrics, "day", True, drive_result=off_route)
    assert gr["ok"] is False
    assert "drive:route_road_id_mismatch" in gr["reasons"]
    # Full-route lane-pose coverage: unmarked route must keep lower-half
    # line_px==0 across all 8 steps; marked route must stay in right lane.
    unmarked_ok = tool.evaluate_probe_gates(
        road, metrics, "day", True, drive_result=drive,
        lane_samples=_unmarked_samples(), drive_in_lane=False)
    assert unmarked_ok["ok"] is True
    late_line = _unmarked_samples()
    late_line[-1]["line_px_lower"] = 12
    unmarked_bad = tool.evaluate_probe_gates(
        road, metrics, "day", True, drive_result=drive,
        lane_samples=late_line, drive_in_lane=False)
    assert unmarked_bad["ok"] is False
    assert any("lines_present_on_lane_off_route" in r
               for r in unmarked_bad["reasons"])
    marked_ok = tool.evaluate_probe_gates(
        road, metrics, "day", True, drive_result=drive,
        lane_samples=_marked_samples(), drive_in_lane=True)
    assert marked_ok["ok"] is True
    short_lane = _marked_samples(n_steps=4)
    marked_short = tool.evaluate_probe_gates(
        road, metrics, "day", True, drive_result=drive,
        lane_samples=short_lane, drive_in_lane=True)
    assert marked_short["ok"] is False
    assert any("full_route_samples_below_8" in r
               for r in marked_short["reasons"])
    lane_bad = [{
        "stage": "step_1",
        "road_frac": 0.35, "line_px_left": 1000, "line_px_lower": 2000,
        "line_left_x_median": 0.30, "line_lower_x_median": 0.55,
        "center_straddle_frac": 0.8, "line_lower_x_hist10": [0.0] * 10,
    }]
    gl = tool.evaluate_probe_gates(
        road, metrics, "day", True, drive_result=drive,
        lane_samples=lane_bad, drive_in_lane=True)
    assert gl["ok"] is False
    assert any("lane:sample_0:centerline_straddle" in r
               for r in gl["reasons"])


def test_cross_target_validation(tool):
    a = {"id": "A", "map": "utah", "road_id": "1",
         "points": [[0.0, 0.0], [10.0, 0.0]]}
    b = {"id": "B", "map": "utah", "road_id": "2",
         "points": [[1000.0, 0.0], [1010.0, 0.0]]}
    assert tool.cross_target_failures([a, b]) == []
    near = dict(b, points=[[100.0, 0.0], [110.0, 0.0]])
    fails = tool.cross_target_failures([a, near])
    assert any("distance" in f for f in fails)
    dup = dict(b, road_id="1", points=[[500.0, 0.0], [510.0, 0.0]])
    fails2 = tool.cross_target_failures([a, dup])
    assert any("duplicate reserved road_id" in f for f in fails2)
    other_map = dict(near, map="italy")
    assert tool.cross_target_failures([a, other_map]) == []


def test_validate_probe_spec_and_mosaic(tool, tmp_path):
    good = {
        "schema": tool.PROBE_SPEC_SCHEMA,
        "probes": [{
            "probe_id": "p1", "target_id": "T1", "asset": "A",
            "stratum": "day", "map": "utah", "road_id": "road30193",
            "tod": "12:00", "weather_preset": "sunny",
            "headlights": 0, "quality_mode": "day",
            "drive_in_lane": True,
            "drive_check": True, "headlight_effect": False,
            "selected": True,
        }],
    }
    probes = tool.validate_probe_spec(good)
    assert probes[0]["road_id"] == "30193"
    assert probes[0]["selected"] is True
    bad = json.loads(json.dumps(good))
    bad["probes"].append(dict(good["probes"][0]))
    with pytest.raises(tool.PrescreenError):
        tool.validate_probe_spec(bad)
    bad2 = json.loads(json.dumps(good))
    bad2["probes"][0]["tod"] = "25:00"
    with pytest.raises(tool.PrescreenError):
        tool.validate_probe_spec(bad2)
    bad3 = json.loads(json.dumps(good))
    bad3["probes"][0].pop("drive_in_lane")
    with pytest.raises(tool.PrescreenError):
        tool.validate_probe_spec(bad3)
    assert probes[0]["drive_in_lane"] is True
    from PIL import Image
    img_paths = []
    for i in range(2):
        p = tmp_path / f"p{i}.png"
        Image.new("RGB", (64, 48), (i * 80, 100, 150)).save(p)
        img_paths.append(p)
    sha = tool.make_mosaic([("tile one", img_paths[0]),
                            ("tile two", img_paths[1])],
                           tmp_path / "mosaic.png", cols=2)
    assert len(sha) == 64
    assert (tmp_path / "mosaic.png").is_file()


def test_merge_probe_reports_recomputes_cross_target(tool, tmp_path):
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
        "schema": tool.PROBE_SPEC_SCHEMA, "probes": specs}), encoding="utf-8")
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
    assert len(report["merged_from"]) == 2
    assert [t["id"] for t in report["targets"]] == ["T1", "T2"]
    assert (out / "probes_report.json").is_file()


def test_compact_lane_samples_preserves_stage_and_gate_fields(tool):
    samples = [{"stage": "after_warmup", "displacement_m": 0.0},
               {"stage": "step_1", "displacement_m": 8.5}]
    gate = {"samples": [
        {"ok": True, "center_straddle_frac": 0.0},
        {"ok": False, "center_straddle_frac": 0.8},
    ]}
    out = tool.compact_lane_samples(samples, gate)
    assert [r["stage"] for r in out] == ["after_warmup", "step_1"]
    assert out[1]["displacement_m"] == 8.5
    assert out[1]["ok"] is False
    assert out[1]["center_straddle_frac"] == 0.8
    assert tool.compact_lane_samples(samples, None) == []


def test_finalize_requires_full_route_coverage(tool, tmp_path):
    def _rec(n_steps):
        return {
            "probe_id": "p1", "target_id": "T1", "asset": "A",
            "stratum": "day", "map": "utah", "road_id": "1",
            "probe_index": 0, "selected": True, "status": "probed",
            "start": {"start_node_index": 1, "start_direction": 1,
                      "start_heading": 0.0},
            "preview": {"path": "x.png", "sha256": "a" * 64},
            "requested": {"tod": "12:00", "weather_preset": "sunny",
                          "headlights": 0, "quality_mode": "day",
                          "drive_in_lane": False},
            "metrics": {"road_frac": 0.35, "road_luma_p50": 120.0,
                        "bg_luma_p50": 100.0, "bg_luma_p90": 140.0,
                        "line_px": 0, "center_straddle_frac": 0.0},
            "drive_result": {"warmup_moved_m": 12.0,
                             "displacements_m": [9.0] * n_steps,
                             "driving_state_issues": [],
                             "route_road_id_ok": True},
            "drive_lane_samples": [
                {"stage": "after_warmup", "ok": True}]
            + [{"stage": f"step_{i}", "ok": True}
               for i in range(1, n_steps + 1)],
            "gates": {"ok": True, "reasons": []},
        }

    def _case(name, n_steps):
        verify = {
            "schema": tool.SCHEMA, "mode": "probe_spec",
            "cross_target_validation": {"passed": True},
            "maps": [{
                "map": "utah", "status": "completed",
                "roads": {"1": {"start": {
                    "start_node_index": 1, "start_direction": 1,
                    "start_heading": 0.0}}},
                "probes": [_rec(n_steps)],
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

    with pytest.raises(SystemExit, match="full-route"):
        tool.finalize_selection(_case("short", 4))
    args = _case("full", 8)
    report = tool.finalize_selection(args)
    assert report["mode"] == "final_selection"
    assert args.final_out.is_file()
    assert args.reserved_spec_out.is_file()
