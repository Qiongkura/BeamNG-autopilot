# -*- coding: utf-8 -*-
"""残差协议对照工具：分类边界、聚合、交叉核对与池路径保护。"""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location(
        "m5_residual_compare_test",
        str(ROOT / "scripts" / "m5_residual_protocol_compare.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _exact(med_px=0.5, max_px=1.0, med_m=0.02, max_m=0.04,
           coverage=1.0):
    return {
        "n_points": 20, "n_residuals": 20, "coverage": coverage,
        "med_px": med_px, "max_px": max_px, "med_m": med_m,
        "max_m": max_m, "depth_min_m": 5.0, "depth_max_m": 25.0,
    }


def _gate(ok=True, reasons=(), metrics=None):
    return {"ok": ok, "reasons": list(reasons), "metrics": metrics or {
        "left_coverage": 1.0, "left_residual_med_px": 0.5,
        "left_residual_max_px": 1.0, "left_residual_med_m": 0.02,
        "left_residual_max_m": 0.04,
    }}


@pytest.mark.parametrize("med_px,max_px,med_m,max_m,expected", [
    (1.0, 2.0, 0.080, 0.160, "both"),
    (0.9, 1.9, 0.090, 0.040, "pixel_only"),
    (1.1, 1.0, 0.020, 0.040, "metric_only"),
    (1.1, 2.1, 0.090, 0.040, "neither"),
    (1.1, 1.0, 0.081, 0.040, "neither"),
    (float("inf"), 1.0, 0.020, 0.040, "unknown"),
    (0.5, 1.0, float("inf"), 0.040, "unknown"),
])
def test_classify_residual_never_guesses(med_px, max_px, med_m, max_m,
                                         expected):
    m = _mod()
    out = m.classify_residual(med_px, max_px, med_m, max_m)
    assert out["category"] == expected


def test_analyze_frame_holds_other_gates_and_cross_checks(monkeypatch):
    m = _mod()
    monkeypatch.setattr(m, "exact_left_residual", lambda *a, **k: _exact())
    monkeypatch.setattr(m.X, "label_and_gate_frame",
                        lambda *a, **k: _gate())
    out = m.analyze_frame(None, None, None, None, None)
    assert out["residual_category"] == "both"
    assert out["pixel_gate_ok"] is True
    assert out["metric_gate_ok"] is True
    assert out["actual_gate_ok"] is True
    assert out["full_gate_decision_changed"] is False

    # 覆盖门失败时，两种残差反事实都不能入池。
    monkeypatch.setattr(m.X, "label_and_gate_frame",
                        lambda *a, **k: _gate(
                            ok=False, reasons=("left_coverage=0.500",)))
    out = m.analyze_frame(None, None, None, None, None)
    assert out["pixel_gate_ok"] is False
    assert out["metric_gate_ok"] is False


def test_analyze_frame_refuses_recompute_drift(monkeypatch):
    m = _mod()
    monkeypatch.setattr(m, "exact_left_residual", lambda *a, **k: _exact())
    metrics = _gate()["metrics"] | {"left_residual_med_px": 9.99}
    monkeypatch.setattr(m.X, "label_and_gate_frame",
                        lambda *a, **k: _gate(metrics=metrics))
    with pytest.raises(ValueError, match="recompute mismatch"):
        m.analyze_frame(None, None, None, None, None)


def test_analyze_frame_refuses_gate_counterfactual_drift(monkeypatch):
    m = _mod()
    monkeypatch.setattr(m, "exact_left_residual", lambda *a, **k: _exact())
    # 实际门声称失败，但按当前其他门 + 米制残差应为通过。
    monkeypatch.setattr(m.X, "label_and_gate_frame",
                        lambda *a, **k: _gate(ok=False, reasons=()))
    with pytest.raises(ValueError, match="gate/counterfactual mismatch"):
        m.analyze_frame(None, None, None, None, None)


def test_summarize_counts_residual_and_full_gate_differences():
    m = _mod()
    rows = [
        {"file": "a", "residual_category": "metric_only",
         "full_gate_category": "metric_only_ok", "actual_gate_ok": True,
         "metric_gate_ok": True, "pixel_gate_ok": False,
         "full_gate_decision_changed": True},
        {"file": "b", "residual_category": "both",
         "full_gate_category": "both_ok", "actual_gate_ok": True,
         "metric_gate_ok": True, "pixel_gate_ok": True,
         "full_gate_decision_changed": False},
        {"file": "c", "residual_category": "neither",
         "full_gate_category": "neither_ok", "actual_gate_ok": False,
         "metric_gate_ok": False, "pixel_gate_ok": False,
         "full_gate_decision_changed": False},
        {"file": "d", "residual_category": "unknown",
         "full_gate_category": "neither_ok", "actual_gate_ok": False,
         "metric_gate_ok": False, "pixel_gate_ok": False,
         "full_gate_decision_changed": False},
    ]
    out = m.summarize(rows)
    assert out["n_frames"] == 4
    assert out["n_measurable"] == 3
    assert out["residual_only"] == {
        "both": 1, "pixel_only": 0, "metric_only": 1, "neither": 1,
        "unknown": 1}
    assert out["full_gate"]["metric_only_ok"] == 1
    assert out["actual_kept"] == 2
    assert out["pixel_counterfactual_kept"] == 1
    assert out["full_gate_changed"] == 1
    assert out["changed_frames"] == ["a"]


def test_out_path_refuses_pool_and_capture(tmp_path):
    m = _mod()
    assert m._guard_out(tmp_path / "x.json") == (tmp_path / "x.json").resolve()
    with pytest.raises(SystemExit, match="不得写入"):
        m._guard_out(m.X.POOL_DIR / "x.json")
    with pytest.raises(SystemExit, match="不得写入"):
        m._guard_out(m.X.CAP_DIR / "x.json")


def test_json_safe_turns_infinity_into_null():
    m = _mod()
    text = json.dumps(m._json_safe({"a": float("inf"), "b": [1.0, float("nan")]}))
    assert "Infinity" not in text and "NaN" not in text
    assert json.loads(text) == {"a": None, "b": [1.0, None]}


def test_missing_cell_is_a_recordable_value_error(tmp_path, monkeypatch):
    m = _mod()
    monkeypatch.setattr(m.X, "CAP_DIR", tmp_path)
    with pytest.raises(ValueError, match="缺采集清单"):
        m._load_cell("S1", "noon_clear")


def test_targets_all_is_exactly_the_prereg_matrix():
    m = _mod()
    targets = m._targets(SimpleNamespace(all=True, site=None, cell=None))
    assert len(targets) == 40
    assert len(set(targets)) == 40
    assert ("P", "noon_rain") in targets
    assert ("S1", "noon_rain_drive15") not in targets
