"""Pure unit tests for the guarded P1 scaleup collector."""
from __future__ import annotations

import importlib.util
import json
import math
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
    name = "_p1_scaleup_collect_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_p1_scaleup_collect.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeRoadnet:
    def __init__(self):
        self.nodes = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0],
                               [20.0, 0.0], [20.0, 10.0]], dtype=float)
        self.heights = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        self.node_roads = ["45000", "45000", "45000", "99999", "45000"]

    def road_heading_at(self, xy):
        return 1.234


def _registry(prescreen=None):
    pre = {
        "tod": "12:00", "weather_preset": "sunny", "headlights": 1,
        "quality_mode": "lowlight", "drive_in_lane": True,
    }
    if prescreen:
        pre.update(prescreen)
    return {"reserved_targets": {
        "status": "locked", "validation": {"passed": True},
        "targets": [{
            "id": "T1", "map": "italy", "road_id": "45000",
            "center": [5.0, 0.0], "start_node_index": 1,
            "start_direction": 1, "prescreen": pre,
        }],
    }}


def _cell(**kw):
    base = {
        "cell": "c1", "asset": "A", "stratum": "s1",
        "registry_target_id": "T1", "map": "italy",
        "road_id": "45000", "tod": "12:00", "weather_preset": "sunny",
        "headlights": 1, "frames": 4, "quality_mode": "lowlight",
        "drive_in_lane": True, "non_blocking": False,
    }
    base.update(kw)
    return base


def _plan(*cells, registry_sha="a" * 64):
    return {"schema": "native536-p1-scaleup-plan-v1", "map": "italy",
            "registry": {"path": "reg.json", "sha256": registry_sha},
            "cells": list(cells) or [_cell()]}


def test_caps_constants(tool):
    assert tool.PLAN_SCHEMA == "native536-p1-scaleup-plan-v1"
    assert tool.META_SCHEMA == "native536-p1-scaleup-collect-v1"
    assert tool.MAX_FRAMES_PER_CELL == 120
    assert tool.MAX_TOTAL_FRAMES == 400
    assert tool.MAX_CELLS == 32
    assert tool.DEFAULT_MIN_DIST_M == 0.5
    assert tool.DEFAULT_MIN_HEADING_DEG == 2.0


def test_validate_plan_accepts_caps_and_overrides(tool):
    plan = _plan(_cell(frames=120),
                 _cell(cell="c2", frames=120),
                 _cell(cell="c3", frames=120),
                 _cell(cell="c4", frames=40, start_node_index=2,
                       start_direction=-1))
    out = tool.validate_plan_scaleup(plan, _registry(), "a" * 64)
    assert len(out) == 4
    assert sum(c["frames"] for c in out) == 400
    assert out[3]["start_node_index"] == 2
    assert out[3]["start_direction"] == -1
    with pytest.raises(tool.PilotError):
        tool.validate_plan_scaleup(plan, _registry(), "b" * 64)


def test_validate_plan_caps_and_schema_fail_closed(tool):
    with pytest.raises(tool.PilotError):
        tool.validate_plan_scaleup(
            _plan(_cell(frames=121)), _registry(), "a" * 64)
    with pytest.raises(tool.PilotError):
        tool.validate_plan_scaleup(
            _plan(_cell(frames=120), _cell(cell="c2", frames=120),
                  _cell(cell="c3", frames=120),
                  _cell(cell="c4", frames=41)),
            _registry(), "a" * 64)
    with pytest.raises(tool.PilotError):
        tool.validate_plan_scaleup(
            _plan(_cell(cell="x"), _cell(cell="x")),
            _registry(), "a" * 64)
    with pytest.raises(tool.PilotError):
        tool.validate_plan_scaleup(
            {"schema": "wrong", "cells": [_cell()]},
            _registry(), "a" * 64)
    with pytest.raises(tool.PilotError):
        tool.validate_plan_scaleup(
            _plan(_cell(registry_target_id="missing")),
            _registry(), "a" * 64)
    with pytest.raises(tool.PilotError):
        tool.validate_plan_scaleup(
            _plan(_cell(frames=0)), _registry(), "a" * 64)


def test_validate_plan_contract_binds_lane_and_blocking_env(tool):
    # Always bind drive_in_lane to the target prescreen contract.
    with pytest.raises(tool.PilotError, match="drive_in_lane"):
        tool.validate_plan_scaleup(
            _plan(_cell(drive_in_lane=False)), _registry(), "a" * 64)
    # Blocking cells must match the frozen env/quality contract.
    for kw in ({"tod": "13:00"}, {"weather_preset": "rainy"},
               {"headlights": 0}, {"quality_mode": "day"}):
        with pytest.raises(tool.PilotError, match="blocking|prescreen"):
            tool.validate_plan_scaleup(
                _plan(_cell(**kw)), _registry(), "a" * 64)
    # Non-blocking diagnostics may vary env/quality but not the lane contract.
    diag = _cell(cell="diag", tod="06:30", weather_preset="foggy_morning",
                 quality_mode="diagnostic", non_blocking=True)
    out = tool.validate_plan_scaleup(_plan(diag), _registry(), "a" * 64)
    assert out[0]["non_blocking"] is True
    assert out[0]["weather_preset"] == "foggy_morning"
    bad_diag = dict(diag, drive_in_lane=False)
    with pytest.raises(tool.PilotError, match="drive_in_lane"):
        tool.validate_plan_scaleup(
            _plan(bad_diag), _registry(), "a" * 64)
    # Missing prescreen contract is not silently accepted.
    reg = _registry()
    reg["reserved_targets"]["targets"][0].pop("prescreen")
    with pytest.raises(tool.PilotError, match="prescreen"):
        tool.validate_plan_scaleup(_plan(_cell()), reg, "a" * 64)


def test_validate_plan_start_override_and_map_rules(tool):
    for bad in ({"start_node_index": 2},
                {"start_direction": 1},
                {"start_node_index": True, "start_direction": 1},
                {"start_node_index": 2, "start_direction": 0}):
        with pytest.raises(tool.PilotError):
            tool.validate_plan_scaleup(
                _plan(_cell(**bad)), _registry(), "a" * 64)
    several = _plan(_cell(), _cell(cell="c2", map="italy"))  # same map ok
    assert len(tool.validate_plan_scaleup(several, _registry(),
                                          "a" * 64)) == 2


def test_select_cell_start_uses_registry_and_validates_override(tool):
    roadnet = _FakeRoadnet()
    target = {
        "id": "T1", "map": "italy", "road_id": "45000",
        "start_node_index": 1, "start_direction": 1,
        "center": [5.0, 0.0],
    }
    default = tool.select_cell_start(roadnet, target, _cell())
    assert default["node_index"] == 1
    assert default["start_source"] == "registry_target"
    assert default["heading"] == pytest.approx(0.0)
    override = tool.select_cell_start(
        roadnet, target, _cell(start_node_index=2, start_direction=-1))
    assert override["node_index"] == 2 and override["direction"] == -1
    assert override["start_source"] == "cell_override"
    assert override["start_override"] is True
    assert override["heading"] == pytest.approx(math.pi)
    assert override["z"] == pytest.approx(3.0)
    with pytest.raises(tool.PilotError, match="not on reserved road"):
        tool.select_cell_start(
            roadnet, target, _cell(start_node_index=3, start_direction=1))
    # Node 4 is on the road but its +1 neighbour is not; it falls back to the
    # nearest same-road node.
    far = tool.select_cell_start(
        roadnet, target, _cell(start_node_index=4, start_direction=1))
    assert far["node_index"] == 4
    assert far["heading"] == pytest.approx(-3.0 * math.pi / 4.0)


def test_pose_dedup_rule_boundaries_and_heading_wrap(tool):
    assert tool.pose_is_duplicate(None, None, (0, 0), 0.0) is False
    assert tool.pose_is_duplicate([0.0, 0.0], 0.0, [0.49, 0.0], 0.03) is True
    assert tool.pose_is_duplicate([0.0, 0.0], 0.0, [0.5, 0.0], 0.0) is False
    assert tool.pose_is_duplicate([0.0, 0.0], 0.0, [0.0, 0.0],
                                  math.radians(2.0)) is False
    assert tool.pose_is_duplicate([0.0, 0.0], 0.0, [0.0, 0.0],
                                  math.radians(1.99)) is True
    # Shortest-angle wrap: 359 deg vs 2 deg differs by 3 deg, not 357.
    assert tool.pose_is_duplicate([0.0, 0.0], math.radians(359.0),
                                  [0.0, 0.0], math.radians(2.0)) is False
    assert tool.pose_is_duplicate([0.0, 0.0], math.radians(359.0),
                                  [0.0, 0.0], math.radians(0.5)) is True
    with pytest.raises(tool.PilotError):
        tool.heading_delta_deg(float("nan"), 0.0)
    with pytest.raises(tool.PilotError):
        tool.pose_is_duplicate([0.0, 0.0], 0.0, [0.0, 0.0], 0.0,
                               min_dist_m=0)
    with pytest.raises(tool.PilotError):
        tool.pose_is_duplicate([0.0, 0.0], 0.0, [0.0, float("nan")], 0.0)


def test_validate_registry_v2_rejects_unlocked(tool, tmp_path):
    path = tmp_path / "reg.json"
    path.write_text(json.dumps({
        "schema": "native536-p1-exclusion-registry-v2",
        "reserved_targets": {"status": "draft",
                             "validation": {"passed": True}}}),
        encoding="utf-8")
    with pytest.raises(tool.PilotError):
        tool.validate_registry_v2(path)
