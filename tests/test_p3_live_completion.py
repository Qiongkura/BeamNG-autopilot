# -*- coding: utf-8 -*-
"""P3 live 同条件重采：状态、聚合判据与只读边界。"""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location(
        "m5_p3_live_completion_test",
        str(ROOT / "scripts" / "m5_p3_live_completion.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cell(site, cell, kept, status="MEASURED", valid=True):
    return {"site": site, "cell": cell, "cell_status": status, "valid": valid,
            "analysis": {"kept": kept, "n_frames": 27}}


def test_cell_status_requires_valid_and_27_frames():
    m = _mod()
    good = {"valid": True, "frame_verification": {"declared_count": 27},
            "analysis": {"n_frames": 27}}
    assert m.cell_status(good) == "MEASURED"
    assert m.cell_status({**good, "valid": False}) == "UNKNOWN"
    assert m.cell_status({**good, "frame_verification": {"declared_count": 26}}) \
        == "UNKNOWN"
    assert m.cell_status({**good, "analysis": {"n_frames": 26}}) == "UNKNOWN"


def test_aggregate_fog_still_zero_and_rain_reproducible():
    m = _mod()
    cells = [_cell(*c, 0) for c in m.FOG_CELLS]
    cells += [_cell("S1", "noon_rain", 15), _cell("S2", "noon_rain", 25),
              _cell("S3", "noon_rain", 27)]
    v = m.aggregate_verdict(cells)
    assert v["fog"]["verdict"] == "FOG_STILL_ZERO"
    assert v["rain"]["kept"] == 67
    assert v["rain"]["verdict"] == "RAIN_REPRODUCIBLE"


def test_aggregate_fog_recoverable_and_rain_lower():
    m = _mod()
    cells = [_cell(*c, 1) for c in m.FOG_CELLS]
    cells += [_cell("S1", "noon_rain", 5), _cell("S2", "noon_rain", 10),
              _cell("S3", "noon_rain", 10)]
    v = m.aggregate_verdict(cells)
    assert v["fog"]["verdict"] == "FOG_RECOVERABLE"
    assert v["rain"]["verdict"] == "RAIN_LOWER_YIELD"


def test_aggregate_incomplete_is_unknown_not_zero():
    m = _mod()
    cells = [_cell("S1", "noon_fog", 0, status="UNKNOWN"),
             _cell("S2", "noon_fog", 0), _cell("S3", "noon_fog", 0)]
    cells += [_cell(*c, 20) for c in m.RAIN_CELLS]
    v = m.aggregate_verdict(cells)
    assert v["fog"]["verdict"] == "UNKNOWN_INCOMPLETE"
    assert v["rain"]["verdict"] == "RAIN_LOWER_YIELD"


def test_existing_kept_reads_real_manifest():
    m = _mod()
    assert m._existing_kept("S3", "noon_rain") == 27
    assert m._existing_kept("S1", "noon_fog") == 0


def test_guard_refuses_pool_and_capture(tmp_path):
    m = _mod()
    with pytest.raises(SystemExit):
        m.L._guard_out(m.L.C.CAP_DIR / "S1" / "x.json")
    with pytest.raises(SystemExit):
        m.L._guard_out(ROOT / "logs" / "m5_seg" / "proving_pool" / "x.json")
    assert m.L._guard_out(tmp_path / "x.json") == (tmp_path / "x.json").resolve()


def test_analyze_cell_maps_classify_category(tmp_path, monkeypatch):
    """分类器返回键是 category；analyze_cell 必须写入 primary。"""
    import numpy as np
    m = _mod()
    frames = tmp_path / "probe.frames"
    frames.mkdir()
    np.savez_compressed(
        frames / "frame_00000.npz", frame=np.zeros((2, 2, 3), np.uint8),
        pos=np.array([0.0, 0.0, 100.0]), heading=0.0,
        cam=np.array([None], dtype=object))
    (tmp_path / "probe.built.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(m.X, "validate_built_lines", lambda doc: [])
    monkeypatch.setattr(m.X, "geometry_from_built", lambda lines: [])
    monkeypatch.setattr(
        m.X, "label_and_gate_frame",
        lambda *a, **k: {"ok": False,
                         "reasons": ["left_component_span_or_missing"],
                         "metrics": {}})
    monkeypatch.setattr(m.P3, "reason_flags", lambda reasons: ["component"])
    monkeypatch.setattr(
        m.P3, "classify_rejected",
        lambda reasons, metrics: {"category": "component",
                                  "flags": ["component"],
                                  "flag_count": 1,
                                  "component_subcause": "left_span_short"})
    out = m.analyze_cell({"frames_dir": str(frames)})
    assert out["kept"] == 0
    assert out["frames"][0]["primary"] == "component"
    assert out["by_component_subcause"] == {"left_span_short": 1}
