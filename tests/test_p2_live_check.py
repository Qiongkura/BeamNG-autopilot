# -*- coding: utf-8 -*-
"""P2 live 复核：指令复算、S-5 判定、右线对照标签与路径保护。"""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location(
        "m5_p2_live_check_test", str(ROOT / "scripts" / "m5_p2_live_check.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_command_at_frozen_station_24():
    m = _mod()
    cmd = m.command_at(24)
    assert cmd["lat_m"] == pytest.approx(0.123806, abs=1e-6)
    assert cmd["dyaw_deg"] == pytest.approx(1.953280, abs=1e-6)
    assert m.command_at(0)["dyaw_deg"] == pytest.approx(0.487094, abs=1e-6)


def test_scene_cmd_only_replaces_scene_type():
    m = _mod()
    cmd = m._scene_cmd("S1", "noon_clear",
                       Path("out/probe.json"), "proving_lane_right")
    at = cmd.index("--scene-type")
    assert cmd[at + 1] == "proving_lane_right"
    assert "--kinematic-yaw-jitter" in cmd
    assert cmd[cmd.index("--kinematic-yaw-jitter") + 1] == "2.0"


def _write_s5_frames(m, tmp_path, delta_deg=0.10, n=27, s_offset=0.0):
    site = m.C.SITES["S1"]
    mid = np.asarray(site["mid"], float)[:2]
    d = np.asarray(site["dir"], float)[:2]
    d = d / np.linalg.norm(d)
    left = np.array([-d[1], d[0]])
    yaw0 = math.degrees(math.atan2(float(d[1]), float(d[0])))
    out = tmp_path / "probe.frames"
    out.mkdir(parents=True)
    for i in range(n):
        cmd = m.command_at(i)
        p = np.array(site["mid"], float)
        p[:2] = mid + d * (4.0 + i + s_offset) + left * cmd["lat_m"]
        np.savez_compressed(
            out / f"frame_{i:05d}.npz", frame=np.zeros((2, 2, 3), np.uint8),
            pos=p, heading=math.radians(
                float(yaw0 + cmd["dyaw_deg"] + delta_deg)),
            cam=np.array([None], dtype=object))
    return out


def test_analyze_s5_frames_matches_command(tmp_path):
    m = _mod()
    frames = m.analyze_s5_frames(_write_s5_frames(m, tmp_path), "S1")
    assert len(frames) == 27
    assert frames[24]["file"] == "frame_00024.npz"
    assert frames[24]["s_m"] == pytest.approx(28.0, abs=1e-6)
    assert frames[24]["delta_cmd_deg"] == pytest.approx(0.10, abs=1e-9)


def test_s5_status_consistent_and_drift(tmp_path):
    m = _mod()
    frames = m.analyze_s5_frames(_write_s5_frames(m, tmp_path, 0.10), "S1")
    rec = {"valid": True, "frame_verification": {"declared_count": 27},
           "frames": frames}
    st = m._s5_status(rec)
    assert st["status"] == "COMMAND_CONSISTENT"
    assert st["target"]["delta_cmd_deg"] == pytest.approx(0.10, abs=1e-9)

    # 同一批帧仅把目标帧的 delta 改大，检查判据边界。
    bad = [dict(x) for x in m.analyze_s5_frames(
        _write_s5_frames(m, tmp_path / "b", 0.20), "S1")]
    st = m._s5_status({"valid": True,
                       "frame_verification": {"declared_count": 27},
                       "frames": bad})
    assert st["status"] == "COMMAND_DRIFT_EXCEEDED"


def test_s5_status_unknown_when_station_wrong(tmp_path):
    m = _mod()
    frames = m.analyze_s5_frames(
        _write_s5_frames(m, tmp_path, 0.10, s_offset=0.10), "S1")
    st = m._s5_status({"valid": True,
                       "frame_verification": {"declared_count": 27},
                       "frames": frames})
    assert st["status"] == "UNKNOWN"
    assert any("s=" in p for p in st["problems"])


def test_rightline_tags_interaction_supported():
    m = _mod()
    tags = m._rightline_tags(
        {"valid": True, "scan": {"right": {"offset_median_m": -0.90}}},
        {"valid": True, "scan": {"left": {"offset_median_m": 0.0}},
         "phantom": {"right": {"coverage": 0.0}}},
        {"valid": True, "scan": {"right": {"offset_median_m": 0.0}}})
    assert "TWO_LINE_INTERACTION_SUPPORTED" in tags["tags"]


def test_rightline_tags_interaction_refuted():
    m = _mod()
    tags = m._rightline_tags(
        {"valid": True, "scan": {"right": {"offset_median_m": -0.90}}},
        {"valid": True, "scan": {"left": {"offset_median_m": 0.0}},
         "phantom": {"right": {"coverage": 0.0}}},
        {"valid": True, "scan": {"right": {"offset_median_m": -0.90}}})
    assert "RIGHT_ONLY_INTRINSIC" in tags["tags"]
    assert "TWO_LINE_INTERACTION_REFUTED" in tags["tags"]


def test_rightline_tags_baseline_not_reproduced():
    m = _mod()
    tags = m._rightline_tags(
        {"valid": True, "scan": {"right": {"offset_median_m": -0.10}}},
        {"valid": True}, {"valid": True})
    assert tags["tags"] == ["BASELINE_NOT_REPRODUCED"]


def test_parse_cells_accepts_only_preregistered_subset():
    m = _mod()
    assert m._parse_cells(None) is None
    assert m._parse_cells("S1:night_fog,S3:noon_fog") == (
        ("S1", "night_fog"), ("S3", "noon_fog"))
    with pytest.raises(SystemExit):
        m._parse_cells("S1:noon_clear")  # 不在 S-5 FAIL 列表
    with pytest.raises(SystemExit):
        m._parse_cells("S1:night_fog,S1:night_fog")


def test_rightline_tags_uses_absent_role_coverage():
    """phantom 是按 role 的字典；不能把整个字典当 coverage。"""
    m = _mod()
    tags = m._rightline_tags(
        {"valid": True, "scan": {"right": {"offset_median_m": -1.05}}},
        {"valid": True, "scan": {"left": {"offset_median_m": -0.15}},
         "phantom": {"left": {"coverage": 0.95},
                     "right": {"coverage": 0.0}}},
        {"valid": True, "scan": {"right": {"offset_median_m": -1.05}},
         "phantom": {"left": {"coverage": 0.0}}})
    assert "LEFT_ONLY_ANOMALY" in tags["tags"]
    assert any("right_phantom=0.0" in r for r in tags["reasons"])
    assert "RIGHT_ONLY_INTRINSIC" in tags["tags"]
    assert "INCONCLUSIVE" in tags["tags"]


def test_rightline_tags_right_only_left_present():
    m = _mod()
    tags = m._rightline_tags(
        {"valid": True, "scan": {"right": {"offset_median_m": -1.05}}},
        {"valid": True, "scan": {"left": {"offset_median_m": 0.0}},
         "phantom": {"right": {"coverage": 0.0}}},
        {"valid": True, "scan": {"right": {"offset_median_m": -1.05}},
         "phantom": {"left": {"coverage": 0.20}}})
    assert "RIGHT_ONLY_LEFT_PRESENT" in tags["tags"]


def test_guard_refuses_pool_and_capture(tmp_path):
    m = _mod()
    with pytest.raises(SystemExit):
        m._guard_out(m.C.CAP_DIR / "S1" / "x.json")
    with pytest.raises(SystemExit):
        m._guard_out(m.ROOT / "logs" / "m5_seg" / "proving_pool" / "x.json")
    assert m._guard_out(tmp_path / "x.json") == (tmp_path / "x.json").resolve()


def test_json_safe_nonfinite():
    m = _mod()
    assert m._json_safe(float("inf")) is None
    assert m._json_safe(np.float64(np.nan)) is None
    assert m._json_safe({"x": np.int64(2)}) == {"x": 2}
