"""The acceptance gate must FAIL the runs the hand table called "pass"."""

from __future__ import annotations

import importlib.util
import hashlib
import json
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "m5_acceptance_gate", ROOT / "scripts" / "m5_acceptance_gate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OWNER = {"pid": 111, "port": 47000, "vehicle": "ego"}
CONFIG = {"strict": True, "lane_mode": "sensor", "runtime": "tech", "goal": [79., 0.]}
CONFIG_HASH = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()


def _hash(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()


def _rows(n=80, **over):
    out = []
    for i in range(n):
        row = {"pos": [float(i), 0.0, 0.0], "damage_total": 0.0,
               "road_off": 0.0, "body_cross_l": 0, "body_cross_r": 0,
               "painted_body_cross": 0, "ref_flip": 0,
               "ref_lat_m": 0.0 + 0.1 * i,
               "edge_over": 0.0, "body_edge_over": 0.0}
        t = 100. + i * .5
        stop = i == n - 1
        wire = dict(cmd_seq=i + 2, cmd_monotonic_t=t + .2, cmd_t=t + 1000.2,
                    gear=2, steering=0., throttle=0. if stop else .25, parkingbrake=float(stop),
                    brake=1. if stop else 0., target_speed=0. if stop else 2.,
                    consumed={"semantic": dict(source_seq=i, result_seq=i + 1, age_s=.2)},
                    watchdog_braked=False, send_guard=dict(
                        checked_mono=t + .2, pipeline_age_s=.2, range_age_s=.1,
                        plan_id=i, range_source_mono=t + .1,
                        semantic_source_mono=t, semantic_source_seq=i, semantic_result_seq=i + 1,
                        plan_age_s=.01, range_seq=i + 1, reason=None))
        row.update(run_id="clean", frame_index=i, control_owner=dict(OWNER),
                   config_hash=CONFIG_HASH, frame_started_mono=t, tick_returned_mono=t + .19,
                   command=wire, cmd_seq=i + 2, cmd_monotonic_t=t + .2, cmd_t=t + 1000.2,
                   t=.2 + i * .5, lane_mode="sensor", lane_src="sensor",
                   signed=0. if stop else 2., speed=0. if stop else 2., rem_end=79. - i,
                   brake=wire["brake"], throttle=wire["throttle"], steer=0.,
                   final_stop=stop, reverse_enabled=False, rev_active=0, reversing=0,
                   ref_side_flips=0, road_mask_valid=True, nearfield_mode="off",
                   pl_fail_closed=0, pl_mask=1, pl_marks=1, pl_near=1,
                   body_cov_status="on_road", lane_ref_two_sided=1,
                   body_lat_left=-.9, body_lat_right=.9,
                   boundary_coverage={
                       k: dict(covered=4, complete=True, lat=lat, cross=0)
                       for k, lat in (("left", -.9), ("right", .9))},
                   map_corner_count=4, map_known_over_m=0.,
                   range_source_mono=t + .1, range_seq=i + 1, range_quality="valid",
                   range_timing=dict(schema="range-timing-v1", source_valid=dict(lidar=True, lua=True),
                                     source_started_t=dict(lidar=1000.+t+.1, lua=1000.+t+.11),
                                     fetch_finished_t=1000.+t+.12,
                                     source_errors={}, source_poll_started_t=1000. + t + .1,
                                     finite_cloud_points=400, scan_radius_m=55.,
                                     lua_fan=dict(ok=True, rays_returned=0)),
                   range_fault=None, substep_commands=[], substeps_executed=0,
                   protective_commands=[])
        row.update(over)
        out.append(row)
    return out


def _seg(loaded=True, kind="default", rows=None):
    rows = _rows() if rows is None else rows
    source = {"complete": True, "sha256": "b" * 64}
    return {"segmentation": {"loaded": loaded, "kind": kind, "sha256": "a" * 64},
            "evidence_version": 2, "run_id": "clean", "startup_cmd_seq": 1,
            "watchdog_armed": True, "watchdog_lost": False,
            "startup_command": dict(cmd_seq=1, cmd_monotonic_t=99., cmd_t=1099.,
                                    steering=0., brake=1., throttle=0., gear=2, parkingbrake=1.),
            "config_hash": CONFIG_HASH, "config": dict(CONFIG), "control_owner": dict(OWNER),
            "control_lease": dict(pid=OWNER["pid"], port=OWNER["port"],
                                  status="ok", acquired=True),
            "placed": True, "drive_started": True, "source_unchanged": True,
            "source_before": dict(source), "source_after": dict(source),
            "telemetry_frames": len(rows), "telemetry_sha256": _hash(rows),
            "final_brake": dict(write_returned=True, stepped=True, cmd_monotonic_t=150.,
                                disarm_requested=True, disarm_confirmed=True,
                                brake=1., steering=0., throttle=0., gear=2, parkingbrake=1.),
            "termination": "completed", "exit_code": 0,
            "exclusivity": {"ok": True, "status": "ok", "others": []}}


def test_a_clean_run_passes_every_gate():
    rep = _load().gate_report(_rows(), _seg())
    assert rep["pass"] is True, rep


def test_an_unloaded_model_fails_even_when_nothing_else_looks_wrong():
    """经典 CV 跑不是模型成绩：没有路面证据。"""
    rep = _load().gate_report(_rows(), _seg(loaded=False, kind="classic_cv"))
    assert rep["gates"]["segmentation_loaded"]["pass"] is False
    assert rep["pass"] is False


def test_a_missing_segmentation_sidecar_is_not_a_pass():
    rep = _load().gate_report(_rows(), None)
    assert rep["gates"]["segmentation_loaded"]["pass"] is False


def test_edge_over_cannot_pass_by_absence():
    """没有 edge_over 列 = 没测到，不是 0。"""
    rows = [dict(r) for r in _rows()]
    for r in rows:
        r.pop("edge_over")
    rep = _load().gate_report(rows, _seg())
    assert rep["gates"]["max_edge_over_m"]["value"] is None
    assert rep["gates"]["max_edge_over_m"]["pass"] is False


def test_a_lateral_excursion_past_the_edge_fails():
    rep = _load().gate_report(_rows(edge_over=0.32), _seg())
    assert rep["gates"]["max_edge_over_m"]["pass"] is False


def test_body_edge_over_cannot_pass_by_absence():
    """车角压出地图边缘是独立证据，缺列同样只能是 UNKNOWN。"""
    rows = [dict(r) for r in _rows()]
    for r in rows:
        r.pop("body_edge_over")
    rep = _load().gate_report(rows, _seg())
    g = rep["gates"]["max_body_edge_over_m"]
    assert g["value"] is None
    assert g["pass"] is False


def test_a_body_corner_past_the_edge_fails():
    rep = _load().gate_report(_rows(body_edge_over=0.12), _seg())
    assert rep["gates"]["max_body_edge_over_m"]["pass"] is False


def test_missing_perception_cross_columns_are_unknown_not_zero():
    rows = [dict(r) for r in _rows()]
    for r in rows:
        r.pop("body_cross_l")
    rep = _load().gate_report(rows, _seg())
    assert rep["gates"]["body_cross"]["value"] is None
    assert rep["gates"]["body_cross"]["pass"] is False
    assert "body_cross" in rep["unknown"]


def test_partial_perception_cross_coverage_is_unknown_not_zero():
    """只在前半程写列的跑次不得用前半程的成绩通过。"""
    rows = _rows()
    rows[-1].pop("painted_body_cross")
    rep = _load().gate_report(rows, _seg())
    assert rep["gates"]["painted_cross"]["value"] is None
    assert rep["gates"]["painted_cross"]["pass"] is False


def test_a_normal_completed_session_is_required():
    session = _seg()
    session.pop("termination")
    rep = _load().gate_report(_rows(), session)
    assert rep["gates"]["termination"]["pass"] is False
    session = _seg()
    session["termination"] = "crashed"
    assert _load().gate_report(_rows(), session)["gates"]["termination"]["pass"] is False


def test_a_nonzero_exit_code_fails():
    session = _seg()
    session["exit_code"] = 7
    rep = _load().gate_report(_rows(), session)
    assert rep["gates"]["exit_code"]["pass"] is False


def test_missing_or_unverified_exclusivity_fails():
    session = _seg()
    session.pop("exclusivity")
    rep = _load().gate_report(_rows(), session)
    assert rep["gates"]["exclusivity"]["pass"] is False
    for exc in ({"ok": True, "others": []},
                {"ok": True, "status": "unknown", "others": []},
                {"ok": False, "status": "conflict",
                 "others": [{"pid": 42}]}):
        session = _seg()
        session["exclusivity"] = exc
        rep = _load().gate_report(_rows(), session)
        assert rep["gates"]["exclusivity"]["pass"] is False


def test_a_reference_side_flip_fails():
    rows = _rows()
    rows[5]["ref_flip"] = 1
    rep = _load().gate_report(rows, _seg())
    assert rep["gates"]["ref_side_flips"]["pass"] is False


def test_no_flips_passes_and_reports_the_cumulative_counter():
    rows = _rows()
    rows[-1]["ref_side_flips"] = 0
    rep = _load().gate_report(rows, _seg())
    assert rep["gates"]["ref_side_flips"]["pass"] is True


def test_consecutive_ref_lat_differences_are_not_a_geometry_gate():
    """ref_lat_m 是车体坐标系近场均值，逐帧差分测的是"车在转弯"，不是跳变。

    这条锁住的是门槛口径：不许把 ref_lat_m 的帧间差重新引入成"几何跳变"。
    它的设计用途在 stability.py 里写明了——检测参考跳到车的另一侧。
    """
    rows = _rows()
    for i, r in enumerate(rows):
        r["ref_lat_m"] = 0.0 if i % 2 else 1.4     # violent sawtooth
    rep = _load().gate_report(rows, _seg())
    assert rep["gates"]["ref_side_flips"]["pass"] is True
    assert "ref_slew" not in rep["gates"]


def test_distance_is_path_length_not_displacement():
    mod = _load()
    # out and back: displacement 0, path length 10
    rows = [{"pos": [float(i), 0.0]} for i in range(6)]
    rows += [{"pos": [float(i), 0.0]} for i in range(4, -1, -1)]
    assert mod._travelled_m(rows) == 10.0


def test_a_short_run_fails_the_distance_gate():
    rep = _load().gate_report(_rows(n=3), _seg())
    assert rep["gates"]["distance_m"]["pass"] is False


def test_s38_live_r1_fails_though_the_old_table_passed_it():
    """s38 r1 的六项手算门槛全过，但这一版必须判 FAIL。

    它是一趟 classic-CV 跑（模型没加载），且 edge_over 最大 0.324 m、
    ref 单帧跳变 1.335 m —— 手算表里没有这两项。
    """
    hist_path = ROOT / "logs" / "stage16" / "s38_live_r1"
    if not hist_path.exists():
        import pytest
        pytest.skip("s38 telemetry not present in this checkout")
    import json
    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    side = Path(str(hist_path) + ".session.json")
    session = (json.loads(side.read_text(encoding="utf-8"))
               if side.exists() else None)
    rep = _load().gate_report(hist, session)
    assert rep["pass"] is False
    g = rep["gates"]
    assert g["segmentation_loaded"]["pass"] is False, "模型没加载必须 FAIL"
    assert g["max_edge_over_m"]["pass"] is False, "edge_over 超限必须 FAIL"


@pytest.mark.parametrize("code", [True, False, 0.0, .5, "0", float("nan"), float("inf")])
def test_only_integer_zero_is_a_clean_exit(code):
    rep = _load().gate_report(_rows(), dict(_seg(), exit_code=code))
    assert not rep["pass"]
    assert not rep["gates"]["exit_code"]["pass"]
    json.dumps(rep, allow_nan=False)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, None, 1 << 2000])
def test_nonfinite_or_missing_inside_a_run_never_passes(bad):
    rows = _rows()
    rows[17]["body_edge_over"] = bad
    rows[30]["pos"][0] = bad
    result = _load().gate_report(rows, _seg(rows=rows))
    assert result["status"] == "INCOMPLETE"
    assert not result["pass"] and result["gates"]["distance_m"]["value"] is None
    assert result["gates"]["max_body_edge_over_m"]["value"] is None


def test_minimum_distance_compared_before_rounding_and_missing_positions_not_bridged():
    mod = _load()
    rows = _rows(n=2)
    rows[1]["pos"] = [59.996, 0.]
    result = mod.gate_report(rows, _seg(rows=rows))
    assert not result["gates"]["distance_m"]["pass"]
    assert result["gates"]["distance_m"]["value"] == 59.996
    assert mod._travelled_m([rows[0], {}, rows[1]]) is None


@pytest.mark.parametrize("over", [
    {"ref_side_flips": 1}, {"body_cov_status": "unknown"}, {"body_lat_left": None},
    {"lane_ref_two_sided": 0}, {"map_corner_count": 2}, {"pl_fail_closed": 1},
    {"road_mask_valid": False}, {"range_fault": "lost"}, {"lane_mode": "map"},
    {"reverse_enabled": True}, {"rev_active": 1}, {"signed": -1.},
    {"control_owner": {"pid": 2}}, {"run_id": "other"}, {"frame_index": 42},
    {"nearfield_mode": "band"}, {"cmd_seq": 333}, {"final_stop": True},
    {"substeps_executed": 1}, {"brake": 1., "throttle": 1.},
])
def test_bad_frame_refused_even_when_the_file_digest_matches(over):
    rows = _rows()
    rows[20].update(over)
    rep = _load().gate_report(rows, _seg(rows=rows))
    assert not rep["pass"] and rep["status"] != "PASS"


@pytest.mark.parametrize("bad", [
    {"placed": False}, {"drive_started": False}, {"source_unchanged": False},
    {"telemetry_frames": 1}, {"config_hash": "changed"}, {"run_id": "other"},
    {"exclusivity": {"status": "ok", "ok": True, "others": [{"pid": 2}]}},
    {"final_brake": {"write_returned": False}},
    {"watchdog_armed": False}, {"watchdog_lost": True},
    {"startup_command": None}, {"control_lease": dict(acquired=False)},
])
def test_conflicting_sidecar_is_refused(bad):
    assert not _load().gate_report(_rows(), dict(_seg(), **bad))["pass"]


def test_unknown_observation_cannot_hide_a_confirmed_violation():
    rows = _rows()
    rows[10]["body_cross_l"] = None
    rows[20]["body_cross_l"] = 1
    rep = _load().gate_report(rows, _seg(rows=rows))
    assert rep["status"] == "FAIL" and not rep["record_valid"]
    assert rep["violations"]["body_cross_l"] == [20]
    assert rep["missing"]["body_cross_l"] == [10]


@pytest.mark.parametrize("single_side", [False, True])
def test_front_camera_blind_spot_stays_incomplete_and_never_excuses_a_violation(single_side):
    from types import SimpleNamespace
    import numpy as np
    from beamng_autopilot.fsd_drive import _observed_body_edges

    rows = _rows()
    f = rows[3]
    out = SimpleNamespace(lane_left=np.array([[4., 1.8], [20., 1.8]]),
                          lane_right=None if single_side else np.array([[4., -1.8], [20., -1.8]]))
    edges = _observed_body_edges(out, np.array(f["pos"][:2]), 0.)
    assert edges["left"]["covered"] == 2
    assert edges["right"]["covered"] == (0 if single_side else 2)
    f.update(body_cov_status="unknown", lane_ref_two_sided=int(not single_side),
             boundary_coverage=edges, body_cross_l=edges["left"]["cross"],
             body_cross_r=edges["right"]["cross"], body_lat_left=edges["left"]["lat"],
             body_lat_right=edges["right"]["lat"])
    rep = _load().gate_report(rows, _seg(rows=rows))
    assert rep["status"] == rep["behavior"] == "INCOMPLETE"
    assert not rep["pass"] and not rep["record_valid"] and not rep["route_complete"]
    assert rep["missing"] == {k: [3] for k in ("body_on_road", "coverage_left", "coverage_right",
                                                "body_cross_l", "body_cross_r")}
    assert not rep["violations"]
    f.update(body_cov_status="off_road")
    rep = _load().gate_report(rows, _seg(rows=rows))
    assert rep["status"] == rep["behavior"] == "FAIL"
    assert rep["violations"]["body_off_road"] == [3]


def test_stale_substep_and_protective_throttle_are_checked_independently():
    rows = _rows()
    bad = dict(rows[-1]["command"], throttle=.3, brake=0., cmd_seq=82)
    rows[-1].update(substep_commands=[bad], substeps_executed=1)
    rows[1]["protective_commands"] = [dict(rows[1]["command"])]
    rep = _load().gate_report(rows, _seg(rows=rows))
    assert "protective_command" in rep["violations"]
    assert "substeps_after_stop" in rep["violations"]


def test_no_progress_is_not_arrival_and_a_legacy_pass_is_not_a_v2_pass():
    rows = _rows()
    for i, row in enumerate(rows):
        row.update(pos=[i % 2, 0], rem_end=100.)
    rep = _load().gate_report(rows, _seg(rows=rows))
    assert rep["gates"]["distance_m"]["pass"]
    assert not rep["route_complete"] and not rep["pass"]
    assert "route_progress" in rep["unfinished"]
    assert _load().gate_report(rows, _seg(rows=rows), profile="legacy-v1")["pass"]


def test_telemetry_hash_detects_even_an_unrelated_field_change(tmp_path):
    mod = _load()
    rows, side = _rows(), _seg()
    rows[4]["note"] = "edited"
    rep = mod.gate_report(rows, side)
    assert not rep["pass"] and "telemetry_sha256" in rep["missing"]
    corrupt = tmp_path / "bad.json"
    corrupt.write_text("{", encoding="utf-8")
    assert mod.main(["--json", str(corrupt)]) == 2


@pytest.mark.parametrize("distance, passed", [(59.996, False), (60., True), (60.004, True)])
def test_route_threshold_with_complete_receipts(distance, passed):
    rows = _rows(n=61)
    for i, r in enumerate(rows):
        r["pos"][0] = i * distance / 60.
        r["rem_end"] = distance - r["pos"][0]
    rows[-1]["rem_end"] = 0.
    side = _seg(rows=rows)
    side["config"]["goal"] = [distance, 0.]
    side["config_hash"] = hashlib.sha256(json.dumps(side["config"], sort_keys=True).encode()).hexdigest()
    for r in rows:
        r["config_hash"] = side["config_hash"]
    side["telemetry_sha256"] = _hash(rows)
    rep = _load().gate_report(rows, side)
    assert rep["record_valid"] and rep["behavior"] == "PASS", rep
    assert rep["pass"] is passed
    assert rep["route_complete"] is passed
    assert rep["speed_integral_m"] == pytest.approx(59.5)


@pytest.mark.parametrize("key,value", [
    ("range_seq", 3), ("plan_id", -1), ("range_source_mono", 109.9),
    ("semantic_source_seq", 2), ("semantic_result_seq", 15), ("semantic_source_mono", 106.),
    ("pipeline_age_s", 0.), ("range_age_s", .001), ("plan_age_s", .3),
    ("checked_mono", 110.1), ("checked_mono", 110.25),
])
def test_guard_cannot_claim_a_different_plan_sample_or_clock(key, value):
    rows = _rows()
    rows[20]["command"]["send_guard"][key] = value
    assert not _load().gate_report(rows, _seg(rows=rows))["record_valid"]


@pytest.mark.parametrize("key,value", [
    ("range_timing", {}), ("range_seq", 1), ("range_source_mono", 100.),
    ("tick_returned_mono", None), ("tick_returned_mono", 110.5),
    ("frame_started_mono", 110.3), ("speed", 26.), ("rem_end", 125.),
    ("substeps_executed", False), ("pl_fail_closed", False),
])
def test_inconsistent_timing_or_trajectory_cannot_pass(key, value):
    rows = _rows()
    rows[20][key] = value
    assert not _load().gate_report(rows, _seg(rows=rows))["pass"]


def test_actually_stale_but_reported_fresh_positive_command_is_a_violation():
    rows = _rows()
    rows[20]["frame_started_mono"] -= 2.
    rep = _load().gate_report(rows, _seg(rows=rows))
    assert rep["status"] == "FAIL"
    assert 20 in rep["missing"]["age_mismatch"]
    assert 20 in rep["violations"]["stop_command"]


def test_command_within_the_cache_limit_can_reuse_the_same_sample():
    rows = _rows()
    old, r = rows[19:21]
    for key in ("range_seq", "range_source_mono", "range_timing"):
        r[key] = old[key]
    r["command"]["send_guard"].update(range_age_s=.6, range_seq=old["range_seq"],
                                     range_source_mono=old["range_source_mono"])
    assert _load().gate_report(rows, _seg(rows=rows))["pass"]
    r["range_timing"] = dict(r["range_timing"], source_poll_started_t=1110.1)
    rep = _load().gate_report(rows, _seg(rows=rows))
    assert not rep["pass"] and "range_relabelled" in rep["missing"]


@pytest.mark.parametrize("bad", [None, [], 35, True, float("nan"), "bad"])
def test_malformed_session_is_always_machine_readable(bad):
    session = dict(_seg(), segmentation={"loaded": bad}, termination=bad,
                   control_lease=bad, exclusivity={"status": bad, "others": bad})
    rep = _load().gate_report(_rows(), session)
    assert not rep["pass"]
    json.dumps(rep, allow_nan=False)


def test_machine_output_handles_missing_and_tampered_files(tmp_path, capsys):
    mod = _load()
    hist = tmp_path / "drive.json"
    side = tmp_path / "drive.json.session.json"
    assert mod.main(["--json", str(hist)]) == 2
    assert json.loads(capsys.readouterr().out)[str(hist)]["status"] == "INCOMPLETE"
    rows = _rows()
    hist.write_bytes(json.dumps(rows, ensure_ascii=False).encode())
    side.write_bytes(json.dumps(_seg(rows=rows)).encode())
    assert mod.main(["--json", str(hist)]) == 0
    assert json.loads(capsys.readouterr().out)[str(hist)]["pass"]
    hist.write_bytes(hist.read_bytes() + b"\n")
    assert mod.main(["--json", str(hist)]) == 1
    rep = json.loads(capsys.readouterr().out)[str(hist)]
    assert not rep["pass"] and "telemetry_sha256" in rep["missing"]


@pytest.mark.parametrize("entry", [
    {"schema": "legacy"}, {"fetch_finished_t": None},
    {"source_started_t": {"lidar": 1., "lua": .9}}, {"source_errors": None}])
def test_strict_gate_checks_the_same_tech_receipts_as_the_stack(entry):
    rows = _rows()
    rows[12]["range_timing"].update(entry)
    report = _load().gate_report(rows, _seg(rows=rows))
    assert report["status"] == "INCOMPLETE"
    assert report["missing"]["range_receipts"] == [12]


@pytest.mark.parametrize("speed", [.8, 3.2])
def test_small_consistent_position_errors_cannot_accumulate_into_a_false_pass(speed):
    rows = _rows()
    for row in rows[:-1]:
        row.update(speed=speed, signed=speed)
    report = _load().gate_report(rows, _seg(rows=rows))
    assert "position_speed_mismatch" not in report["missing"]
    assert report["missing"]["speed_integral"] == [None]
    assert abs(report["speed_integral_m"] - 79.) > report["speed_integral_tolerance_m"]
    assert report["status"] == "INCOMPLETE" and not report["route_complete"]


def test_route_progress_cannot_repeatedly_overstate_a_measured_step():
    rows = _rows()
    for row in rows:
        row["rem_end"] *= 1.3
    report = _load().gate_report(rows, _seg(rows=rows))
    assert "route_position_mismatch" not in report["missing"]
    assert report["missing"]["route_progress_mismatch"] == [None]
    assert report["status"] == "INCOMPLETE" and not report["pass"]
