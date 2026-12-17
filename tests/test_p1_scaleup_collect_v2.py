"""Unit tests for the guardrails-v2 P1 scaleup collector."""
from __future__ import annotations

import contextlib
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
    name = "_p1_scaleup_collect_v2_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_p1_scaleup_collect_v2.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _registry():
    return {"reserved_targets": {
        "status": "locked", "validation": {"passed": True},
        "targets": [{
            "id": "T1", "map": "italy", "road_id": "45000",
            "center": [5.0, 0.0], "start_node_index": 1,
            "start_direction": 1,
            "prescreen": {
                "tod": "12:00", "weather_preset": "sunny",
                "headlights": 1, "quality_mode": "lowlight",
                "drive_in_lane": False,
            },
        }],
    }}


def _cell(**kw):
    base = {
        "cell": "c1", "map": "italy", "road_id": "45000",
        "registry_target_id": "T1", "tod": "12:00",
        "weather_preset": "sunny", "headlights": 1, "quality_mode": "lowlight",
        "drive_in_lane": False, "non_blocking": False, "frames": 2,
    }
    base.update(kw)
    return base


def _plan(schema, *cells):
    return {"schema": schema, "map": "italy",
            "registry": {"sha256": "a" * 64},
            "cells": list(cells) or [_cell()]}


def _metrics(**overrides):
    base = {
        "road_px": 60000, "line_px": 0, "bg_px": 156008,
        "road_frac": 0.30, "road_luma_p50": 120.0,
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


def test_schema_versions_and_fail_closed(tool):
    assert tool.PLAN_SCHEMA == "native536-p1-scaleup-plan-v2"
    assert tool.META_SCHEMA == "native536-p1-scaleup-collect-v2"
    cells = tool.validate_plan_scaleup(
        _plan(tool.PLAN_SCHEMA), _registry(), "a" * 64)
    assert cells[0]["drive_in_lane"] is False
    with pytest.raises(tool.PilotError):
        tool.validate_plan_scaleup(
            _plan("native536-p1-scaleup-plan-v1"), _registry(), "a" * 64)


def test_frame_quality_uses_guardrails_v2(tool):
    ok = tool.evaluate_truth_quality(
        _metrics(), "lowlight", True, drive_in_lane=False)
    assert ok["ok"] is True
    assert ok["guardrails_version"] == "native536-p1-guardrails-v2"

    one_px_line = tool.evaluate_truth_quality(
        _metrics(line_px=1, line_px_lower=1), "lowlight", True,
        drive_in_lane=False)
    assert one_px_line["ok"] is False
    assert "line_lower_present_on_lane_off_route" in one_px_line["reasons"]

    low_px_straddle = tool.evaluate_truth_quality(
        _metrics(line_px=40, line_px_lower=40, line_px_left=10,
                 line_left_x_median=0.3, line_lower_x_median=0.5,
                 center_straddle_frac=1.0),
        "lowlight", True, drive_in_lane=True)
    assert low_px_straddle["ok"] is False
    assert "centerline_straddle" in low_px_straddle["reasons"]

    wrong_way = tool.evaluate_truth_quality(
        _metrics(line_px=80, line_px_lower=80, line_px_left=0,
                 line_lower_x_median=0.61, center_straddle_frac=0.0),
        "lowlight", True, drive_in_lane=True)
    assert wrong_way["ok"] is False
    assert "wrong_way_centerline_right_of_vehicle" in wrong_way["reasons"]


def test_pose_probe_uses_guardrails_v2(tool, monkeypatch):
    import beamng_autopilot.labeling.tech_annotation as tech

    colour = np.zeros((100, 100, 3), dtype=np.uint8)
    label = np.zeros((100, 100), dtype=np.uint8)
    label[:, :45] = 1
    sample = {"colour": colour, "label": label}

    class _Cam:
        def poll(self):
            return {"colour": colour, "annotation": None}

    class _Conn:
        io_lock = contextlib.nullcontext()

        def step(self, n):
            self.stepped = n

    monkeypatch.setattr(
        tech, "prepare_annotation_sample",
        lambda *a, **k: (sample, {"ok": True}))
    conn = _Conn()
    ok = tool._pose_probe(conn, _Cam(), {}, allow_no_line=True,
                          drive_in_lane=False)
    assert ok["ok"] is True
    assert ok["guardrails_version"] == "native536-p1-guardrails-v2"
    assert ok["line_px_all"] == 0

    bad_label = label.copy()
    bad_label[0, 0] = 2  # line pixel outside lower half? use lower-half pixel
    bad_label[80, 40] = 2
    sample["label"] = bad_label
    bad = tool._pose_probe(conn, _Cam(), {}, allow_no_line=True,
                           drive_in_lane=False)
    assert bad["ok"] is False
    assert bad["line_px_lower"] > 0
    assert "lines_present_on_lane_off_route" in bad["reasons"]
