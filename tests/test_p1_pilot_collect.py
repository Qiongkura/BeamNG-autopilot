"""Pure unit tests for the P1 pilot collector guards and quality metrics."""
from __future__ import annotations

import importlib.util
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
    name = "_p1_pilot_collect_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_p1_pilot_collect.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _good_metrics(**overrides):
    blob = {
        "road_px": 60000,
        "line_px": 2000,
        "road_frac": 0.28,
        "road_luma_p50": 80.0,
        "road_near_black_frac": 0.05,
        "bg_luma_p50": 60.0,
        "line_luma_p50": 150.0,
    }
    blob.update(overrides)
    return blob


def test_brightness_metrics_compute_expected_stats(tool):
    colour = np.zeros((10, 10, 3), dtype=np.uint8)
    label = np.zeros((10, 10), dtype=np.uint8)
    colour[0:4, :, :] = 100        # road 40 px
    label[0:4, :] = 1
    colour[4:5, :, :] = 220        # line 10 px
    label[4:5, :] = 2
    m = tool.brightness_metrics(colour, label)
    assert m["road_px"] == 40
    assert m["line_px"] == 10
    assert m["bg_px"] == 50
    assert m["road_frac"] == pytest.approx(0.4)
    assert m["road_luma_p50"] == pytest.approx(100.0)
    assert m["line_luma_p50"] == pytest.approx(220.0)
    assert m["bg_luma_p50"] == pytest.approx(0.0)
    assert m["road_near_black_frac"] == 0.0


def test_quality_gate_day_diagnostic_and_lowlight(tool):
    assert tool.evaluate_truth_quality(_good_metrics(), "day", False)["ok"]
    # lowlight requires dark background and verified headlights
    q = tool.evaluate_truth_quality(_good_metrics(bg_luma_p50=150.0),
                                    "lowlight", True)
    assert not q["ok"]
    assert any("bg_luma_p50" in r for r in q["reasons"])
    q = tool.evaluate_truth_quality(_good_metrics(), "lowlight", False)
    assert not q["ok"]
    assert "headlights_unverified" in q["reasons"]
    assert tool.evaluate_truth_quality(_good_metrics(bg_luma_p50=150.0),
                                       "diagnostic", True)["ok"]
    # road dark / near black failures apply to all modes
    q = tool.evaluate_truth_quality(
        _good_metrics(road_luma_p50=10.0), "day", False)
    assert not q["ok"]
    assert any("road_luma_p50" in r for r in q["reasons"])
    q = tool.evaluate_truth_quality(
        _good_metrics(road_px=1000), "day", False)
    assert any("road_px" in r for r in q["reasons"])
    q = tool.evaluate_truth_quality(
        _good_metrics(road_near_black_frac=0.9), "day", False)
    assert any("road_near_black_frac" in r for r in q["reasons"])
    q = tool.evaluate_truth_quality(
        _good_metrics(line_luma_p50=80.0), "day", False)
    assert any("line_contrast" in r for r in q["reasons"])


def test_tod_matching_circular_and_invalid(tool):
    assert tool.tod_matches("21:30", "21:30:00") is True
    assert tool.tod_matches("23:59:59", "00:00:01") is True
    assert tool.tod_matches("12:00", "12:05") is False
    assert tool.tod_matches("bad", "12:00") is None
    assert tool.tod_matches("12:00", None) is None


def test_headlights_verified_rules(tool):
    assert tool.headlights_verified(None, 0)
    assert not tool.headlights_verified(None, 1)
    assert not tool.headlights_verified({"lowbeam": 0, "lights": 0}, 1)
    assert tool.headlights_verified({"lowbeam": 1}, 1)
    assert tool.headlights_verified({"lights": 1}, 2)


def _registry():
    return {"reserved_targets": {
        "status": "locked", "validation": {"passed": True},
        "targets": [{"id": "A1", "map": "italy", "road_id": "45075"}],
    }}


def _cell(**kw):
    base = {"cell": "c1", "map": "italy", "road_id": "45075",
            "registry_target_id": "A1", "tod": "12:00",
            "weather_preset": "sunny", "headlights": 0,
            "quality_mode": "day", "frames": 4,
            "non_blocking": False}
    base.update(kw)
    return base


def test_validate_plan_accepts_and_enforces_caps(tool):
    plan = {"schema": "native536-p1-pilot-plan-v1", "cells": [_cell()]}
    out = tool.validate_plan(plan, _registry())
    assert out[0]["frames"] == 4
    with pytest.raises(tool.PilotError):
        tool.validate_plan(plan, {"reserved_targets": {
            "status": "locked", "validation": {"passed": True},
            "targets": []}})
    bad = _cell(road_id="99999")
    with pytest.raises(tool.PilotError):
        tool.validate_plan({"schema": "native536-p1-pilot-plan-v1",
                            "cells": [bad]}, _registry())
    too_many = _cell(frames=tool.MAX_FRAMES_PER_CELL + 1)
    with pytest.raises(tool.PilotError):
        tool.validate_plan({"schema": "native536-p1-pilot-plan-v1",
                            "cells": [too_many]}, _registry())
    cells = [_cell(cell=f"c{i}", frames=tool.MAX_FRAMES_PER_CELL)
             for i in range(tool.MAX_CELLS)]
    # 8*8=64 is exactly the total cap; adding one more cell exceeds cells cap
    assert len(tool.validate_plan(
        {"schema": "native536-p1-pilot-plan-v1", "cells": cells},
        _registry())) == tool.MAX_CELLS
    with pytest.raises(tool.PilotError):
        tool.validate_plan(
            {"schema": "native536-p1-pilot-plan-v1",
             "cells": cells + [_cell(cell="c_extra")]}, _registry())
    bad_wx = _cell(weather_preset="")
    with pytest.raises(tool.PilotError):
        tool.validate_plan({"schema": "native536-p1-pilot-plan-v1",
                            "cells": [bad_wx]}, _registry())
