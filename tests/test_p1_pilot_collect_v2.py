"""Pure unit tests for the Pilot-2 collector guards."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


@pytest.fixture(scope="module")
def tool():
    name = "_p1_pilot_collect_v2_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_p1_pilot_collect_v2.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeRoadnet:
    def __init__(self):
        self.nodes = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0],
                               [10.0, 10.0]], dtype=float)
        self.heights = np.array([1.0, 2.0, 3.0, 4.0])
        self.node_roads = ["45000", "45000", "45000", "99999"]

    def road_heading_at(self, xy):
        return 1.234


def _registry():
    return {"reserved_targets": {
        "status": "locked", "validation": {"passed": True},
        "targets": [{"id": "T1", "map": "italy", "road_id": "45000",
                     "center": [0.0, 0.0],
                     "start_node_index": 1, "start_direction": 1}],
    }}


def _cell(**kw):
    base = {"cell": "c1", "map": "italy", "road_id": "45000",
            "registry_target_id": "T1", "tod": "12:00",
            "weather_preset": "sunny", "headlights": 1,
            "quality_mode": "lowlight", "frames": 4,
            "non_blocking": False}
    base.update(kw)
    return base


def test_validate_plan_v2_and_registry_schema(tool, tmp_path):
    plan = {"schema": "native536-p1-pilot-plan-v2",
            "cells": [_cell()]}
    assert tool.validate_plan_v2(plan, _registry())[0]["headlights"] == 1
    with pytest.raises(tool.PilotError):
        tool.validate_plan_v2({"schema": "native536-p1-pilot-plan-v1",
                               "cells": [_cell()]}, _registry())
    bad = _cell(headlights=3)
    with pytest.raises(tool.PilotError):
        tool.validate_plan_v2({"schema": "native536-p1-pilot-plan-v2",
                               "cells": [bad]}, _registry())
    reg_path = tmp_path / "reg.json"
    reg_path.write_text(json.dumps({
        "schema": "native536-p1-exclusion-registry-v2",
        "reserved_targets": {"status": "locked",
                             "validation": {"passed": True},
                             "targets": []}}), encoding="utf-8")
    blob, digest = tool.validate_registry_v2(reg_path)
    assert blob["schema"] == "native536-p1-exclusion-registry-v2"
    with pytest.raises(tool.PilotError):
        tool.validate_registry_v2(reg_path, "0" * 64)
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps({
        "schema": "native536-p1-exclusion-registry-v2",
        "reserved_targets": {"status": "draft",
                             "validation": {"passed": True}}}),
        encoding="utf-8")
    with pytest.raises(tool.PilotError):
        tool.validate_registry_v2(bad_path)


def test_select_start_node_uses_locked_pose_and_heading(tool):
    roadnet = _FakeRoadnet()
    target = {"id": "T1", "map": "italy", "road_id": "45000",
              "start_node_index": 1, "start_direction": 1,
              "center": [0.0, 0.0]}
    out = tool.select_start_node(roadnet, target)
    assert out["node_index"] == 1
    assert out["x"] == 5.0 and out["y"] == 0.0 and out["z"] == 2.0
    assert out["heading"] == pytest.approx(0.0)
    # direction -1 points to the previous same-road node
    target["start_direction"] = -1
    out_prev = tool.select_start_node(roadnet, target)
    assert out_prev["heading"] == pytest.approx(float(np.pi))
    # fallback to center when no locked node
    out_fb = tool.select_start_node(
        roadnet, {"road_id": "45000", "center": [9.0, 0.0]})
    assert out_fb["node_index"] == 2
    assert out_fb["heading"] == pytest.approx(1.234)
    with pytest.raises(tool.PilotError):
        tool.select_start_node(roadnet, {"road_id": "12345"})


def test_driving_state_issues_fail_closed(tool):
    good = {"gear": "D", "parkingbrake": 0.0, "lowbeam": 1.0,
            "headlights": 1.0}
    assert tool.driving_state_issues(good, 10.0, 1) == []
    assert "warmup_moved_below_5" in tool.driving_state_issues(
        good, 0.0, 1)
    assert "warmup_moved_below_5" in tool.driving_state_issues(
        good, 4.9, 0)
    assert "electrics_missing" in tool.driving_state_issues(None, 10.0, 1)
    bad_lights = dict(good, lowbeam=0.0, headlights=0.0)
    assert "headlights_unverified_driving" in tool.driving_state_issues(
        bad_lights, 10.0, 1)
    assert tool.driving_state_issues(bad_lights, 10.0, 0) == []
    stalled = dict(good, parkingbrake=1.0, gear="N")
    issues = tool.driving_state_issues(stalled, 10.0, 1)
    assert "parkingbrake_still_on" in issues
    assert any(i.startswith("gear_not_in_drive") for i in issues)
    assert "gear_not_in_drive:R" in tool.driving_state_issues(
        dict(good, gear="R"), 10.0, 1)


def test_evaluate_headlight_effect_delta_gate(tool):
    off = {"road_luma_p50": 18.0, "bg_luma_p50": 40.0, "road_px": 60000}
    on = {"road_luma_p50": 30.0, "bg_luma_p50": 42.0, "road_px": 60000}
    out = tool.evaluate_headlight_effect(off, on)
    assert out["ok"] is True
    assert out["road_luma_p50_delta"] == pytest.approx(12.0)
    weak = dict(on, road_luma_p50=19.5)
    out2 = tool.evaluate_headlight_effect(off, weak)
    assert out2["ok"] is False
    assert out2["road_luma_p50_delta"] == pytest.approx(1.5)
    missing = tool.evaluate_headlight_effect(
        {"road_px": 0}, {"road_luma_p50": 50.0, "road_px": 0})
    assert missing["ok"] is False
