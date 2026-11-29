# -*- coding: utf-8 -*-
"""C 中心线残差：合成几何、未知处理、聚合与路径保护。"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location(
        "m5_c_centerline_test",
        str(ROOT / "scripts" / "m5_residual_c_centerline.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _line_paint(x=10, y0=0, y1=50):
    ys, xs = np.mgrid[y0:y1 + 1, x:x + 2]
    return np.column_stack([xs.ravel(), ys.ravel()]).astype(float)


def test_measure_point_center_and_edge():
    m = _mod()
    paint = _line_paint()
    on = m.measure_point(paint, 10.5, 25.0, 10.0, 316.0)
    assert on["status"] == "measured"
    assert on["d_center_px"] < 0.1
    assert on["dmin_px"] < 0.6

    off = m.measure_point(paint, 14.5, 25.0, 10.0, 316.0)
    assert off["status"] == "measured"
    assert off["d_center_px"] == pytest.approx(4.0, abs=0.1)
    # 最近漆像素在 x=11，中心线在 x=10.5；两者相差半个线宽。
    assert off["dmin_px"] == pytest.approx(3.5, abs=0.1)
    assert off["inside_paint"] is False


def test_measure_point_unknown_without_paint():
    m = _mod()
    out = m.measure_point(np.zeros((0, 2)), 10.0, 10.0, 10.0, 316.0)
    assert out["status"] == "unknown"
    assert out["reason"] == "no_paint"


def test_measure_point_unknown_when_paint_too_far():
    m = _mod()
    out = m.measure_point(_line_paint(), 200.0, 25.0, 10.0, 316.0)
    assert out["status"] == "unknown"
    assert out["reason"] == "paint_too_far"


def test_measure_point_unknown_when_local_too_sparse():
    m = _mod()
    paint = np.array([[10.0, 10.0], [10.0, 11.0], [10.0, 12.0]])
    out = m.measure_point(paint, 10.0, 11.0, 10.0, 316.0)
    assert out["status"] == "unknown"
    assert out["reason"] == "too_few_local_paint"


def test_role_metrics_quantiles_and_inside_ratio():
    m = _mod()
    pts = [
        {"status": "measured", "d_center_px": 1.0, "d_center_m": 0.1,
         "dmin_px": 0.5, "dmin_m": 0.05, "norm": 0.5,
         "width_px": 2.0, "inside_paint": True},
        {"status": "measured", "d_center_px": 3.0, "d_center_m": 0.3,
         "dmin_px": 1.5, "dmin_m": 0.15, "norm": 1.5,
         "width_px": 2.0, "inside_paint": False},
        {"status": "unknown", "reason": "no_paint"},
    ]
    out = m._role_metrics(pts)
    assert out["status"] == "partial"
    assert out["n_measured"] == 2
    assert out["n_unknown"] == 1
    assert out["d_center_px"]["med"] == 2.0
    assert out["d_center_px"]["max"] == 3.0
    assert out["inside_paint_ratio"] == 0.5
    assert out["center_minus_dmin_px"]["med"] == 1.0


def test_role_metrics_all_unknown():
    m = _mod()
    out = m._role_metrics([{"status": "unknown", "reason": "no_paint"}])
    assert out["status"] == "unknown"
    assert out["n_measured"] == 0


def test_targets_are_frozen_matrix():
    m = _mod()
    targets = m._targets(SimpleNamespace(all=True, site=None, cell=None))
    assert len(targets) == 40
    assert ("P", "noon_clear") in targets
    assert ("P", "dawn_clear") not in targets
    with pytest.raises(SystemExit):
        m._targets(SimpleNamespace(all=False, site=None, cell="noon_clear"))


def test_guard_refuses_pool_and_capture(tmp_path):
    m = _mod()
    with pytest.raises(SystemExit):
        m._guard_out(m.X.POOL_DIR / "x.json")
    with pytest.raises(SystemExit):
        m._guard_out(m.X.CAP_DIR / "S1" / "x.json")
    assert m._guard_out(tmp_path / "x.json") == (tmp_path / "x.json").resolve()


def test_json_safe_nonfinite():
    m = _mod()
    assert m._json_safe(float("inf")) is None
    assert m._json_safe(np.float64(np.nan)) is None
    assert m._json_safe({"x": np.int64(2)}) == {"x": 2}
