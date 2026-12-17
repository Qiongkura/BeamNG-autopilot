"""Unit tests for versioned P1 scaleup guardrails v2."""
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
    name = "_p1_guardrails_v2_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_p1_guardrails_v2.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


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


def test_no_line_route_requires_lower_line_zero_per_frame(tool):
    ok = tool.evaluate_frame_guardrails(
        _metrics(), "day", True, drive_in_lane=False)
    assert ok["ok"] is True
    assert ok["lane_line_gate"]["checked"] is True
    assert ok["lane_line_gate"]["passed"] is True
    assert ok["straddle_gate"]["applied"] is False
    assert ok["guardrails_version"] == tool.SCHEMA

    # One lower-half line pixel must fail even when total line_px < 300.
    bad = tool.evaluate_frame_guardrails(
        _metrics(line_px=1, line_px_lower=1), "day", True,
        drive_in_lane=False)
    assert bad["ok"] is False
    assert tool.LINE_LOWER_PRESENT_REASON in bad["reasons"]
    assert bad["lane_line_gate"]["passed"] is False
    # Upper-half-only line pixels do not trigger the lower-half gate.
    upper_only = tool.evaluate_frame_guardrails(
        _metrics(line_px=40, line_px_lower=0,
                 center_straddle_frac=0.0), "day", True,
        drive_in_lane=False)
    assert upper_only["ok"] is True


def test_straddle_gate_applies_below_three_hundred_line_px(tool):
    m = _metrics(
        line_px=40, line_px_lower=40, line_px_left=20,
        line_left_x_median=0.30, line_lower_x_median=0.50,
        center_straddle_frac=1.0)
    q = tool.evaluate_frame_guardrails(
        m, "day", True, drive_in_lane=True)
    assert q["ok"] is False
    assert tool.CENTER_STRADDLE_REASON in q["reasons"]
    assert q["center_straddle_frac"] == 1.0
    assert q["straddle_gate"]["applied"] is True
    assert q["straddle_gate"]["exceeded"] is True

    # Same sparse line geometry but not in centre band: no straddle reason.
    off_center = dict(m, center_straddle_frac=0.0,
                      line_lower_x_median=0.20)
    q2 = tool.evaluate_frame_guardrails(
        off_center, "day", True, drive_in_lane=False)
    assert q2["ok"] is False  # no-line route still rejects lower line
    assert tool.CENTER_STRADDLE_REASON not in q2["reasons"]
    assert q2["center_straddle_frac"] == 0.0


def test_wrong_way_centerline_gate_boundary_and_reason(tool):
    base = _metrics(
        line_px=120, line_px_lower=120, line_px_left=0,
        line_lower_x_median=0.58, center_straddle_frac=0.0)
    at_boundary = tool.evaluate_frame_guardrails(
        base, "day", True, drive_in_lane=True)
    assert at_boundary["ok"] is True
    assert at_boundary["wrong_way_gate"]["checked"] is True
    assert at_boundary["wrong_way_gate"]["flagged"] is False

    beyond = dict(base, line_lower_x_median=0.581)
    q = tool.evaluate_frame_guardrails(
        beyond, "day", True, drive_in_lane=True)
    assert q["ok"] is False
    assert tool.WRONG_WAY_REASON in q["reasons"]
    assert q["wrong_way_gate"]["flagged"] is True
    assert q["wrong_way_gate"]["line_px_left"] == 0
    assert q["wrong_way_gate"]["line_lower_x_median"] == 0.581

    # A non-zero left line pixel prevents this single-centerline condition.
    not_single = dict(beyond, line_px_left=1)
    q2 = tool.evaluate_frame_guardrails(
        not_single, "day", True, drive_in_lane=True)
    assert tool.WRONG_WAY_REASON not in q2["reasons"]


def test_lane_pose_guardrails_and_sequence(tool):
    sample = {
        "road_frac": 0.35, "line_px_left": 1000,
        "line_px_lower": 1500, "line_left_x_median": 0.20,
        "line_lower_x_median": 0.25, "center_straddle_frac": 0.05,
        "line_lower_x_hist10": [0.0] * 10,
    }
    ok = tool.evaluate_line_pose_guardrails(sample, True)
    assert ok["ok"] is True
    assert ok["straddle_gate"]["applied"] is True

    unmarked = {
        "road_frac": 0.35, "line_px_left": 0, "line_px_lower": 0,
        "line_left_x_median": None, "line_lower_x_median": None,
        "center_straddle_frac": 0.80,
        "line_lower_x_hist10": [0.0] * 10,
    }
    # Sparse/no-line route: no lower line -> straddle is not applied.
    u = tool.evaluate_line_pose_guardrails(
        unmarked, False, allow_no_line=True)
    assert u["ok"] is True
    assert u["straddle_gate"]["applied"] is False

    wrong_way = dict(sample, line_px_left=0,
                     line_left_x_median=None,
                     line_lower_x_median=0.70)
    w = tool.evaluate_line_pose_guardrails(wrong_way, True)
    assert w["ok"] is False
    assert tool.WRONG_WAY_REASON in w["reasons"]

    straddled = dict(sample, line_px_lower=12,
                     center_straddle_frac=0.5)
    s = tool.evaluate_line_pose_guardrails(
        straddled, False, allow_no_line=True)
    assert s["ok"] is False
    assert tool.CENTER_STRADDLE_REASON in s["reasons"]
    seq = tool.evaluate_lane_pose_sequence_guardrails(
        [sample, wrong_way], True)
    assert seq["ok"] is False
    assert any("sample_1:" + tool.WRONG_WAY_REASON in r
               for r in seq["reasons"])
    assert seq["guardrails_version"] == tool.SCHEMA
    assert tool.evaluate_lane_pose_sequence_guardrails([], False)["ok"] is False


def test_road0_truncation_diagnostic_and_offline_scan(tool, tmp_path):
    colour = np.zeros((100, 100, 3), dtype=np.uint8)
    clean = np.zeros((100, 100), dtype=np.uint8)
    clean[55:, :] = 1
    cdiag = tool.diagnose_road0_truncation(colour, clean)
    assert cdiag["foreground_center_road_frac"] == 1.0
    assert cdiag["suspect_road0_truncation"] is False
    assert cdiag["half_split_asymmetry"] is False
    assert len(cdiag["coarse_lower_grid_3x4_road_frac"]) == 3

    half = np.zeros((100, 100), dtype=np.uint8)
    half[55:, 50:] = 1
    hdiag = tool.diagnose_road0_truncation(colour, half)
    assert hdiag["foreground_center_road_frac"] == pytest.approx(0.5)
    assert hdiag["suspect_road0_truncation"] is True
    assert hdiag["low_foreground_road_coverage"] is True
    assert hdiag["half_split_asymmetry"] is True
    assert hdiag["lower_left_road_frac"] == 0.0
    assert hdiag["lower_right_road_frac"] == 1.0
    with pytest.raises(ValueError):
        tool.diagnose_road0_truncation(colour, np.zeros((2, 2, 3)))

    d = tmp_path / "frames"
    d.mkdir()
    np.savez_compressed(d / "frame_00000.npz", colour=colour, label=clean)
    np.savez_compressed(d / "frame_00001.npz", colour=colour, label=half)
    report = tool.scan_road0_truncation(
        [d / "frame_00000.npz", d / "frame_00001.npz"])
    assert report["frames_total"] == 2
    assert report["frames_flagged"] == 1
    assert report["flagged_paths"][-1].endswith("frame_00001.npz")

    out = tmp_path / "road0_scan.json"
    assert tool.main(["--paths", str(d), "--out", str(out)]) == 0
    blob = json.loads(out.read_text(encoding="utf-8"))
    assert blob["frames_flagged"] == 1
    assert tool.main(["--paths", str(d), "--out", str(out)]) == 2
