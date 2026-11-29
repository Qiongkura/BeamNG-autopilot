# -*- coding: utf-8 -*-
"""P3 失败分类：类别归一、子原因、优先级、对账与聚合。"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location(
        "m5_p3_failure_classify_test",
        str(ROOT / "scripts" / "m5_p3_failure_classify.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("reason,expected", [
    ("duplicate", "redundant"),
    ("pose_repeat(0.01m,0.001rad)", "redundant"),
    ("left_component_span_or_missing", "component"),
    ("right_component_span_or_missing", "component"),
    ("left_offset=-1.2", "offset"),
    ("right_offset=1.2", "offset"),
    ("corridor=0.500", "corridor"),
    ("left_coverage=0.500", "coverage"),
    ("left_residual_med_m=0.090", "residual"),
    ("left_residual_max_m=0.200", "residual"),
    ("something_new", "other"),
])
def test_reason_category(reason, expected):
    m = _mod()
    assert m.reason_category(reason) == expected


def test_reason_flags_dedupe_and_priority_order():
    m = _mod()
    flags = m.reason_flags([
        "left_residual_med_m=0.09", "left_residual_max_m=0.2",
        "right_component_span_or_missing", "left_offset=1.2",
    ])
    assert flags == ["component", "offset", "residual"]


@pytest.mark.parametrize("left,right,expected", [
    ({"components": 0, "kept": 0, "span_m": 0.0},
     {"components": 0, "kept": 0, "span_m": 0.0}, "no_component"),
    ({"components": 0, "kept": 0, "span_m": 0.0},
     {"components": 1, "kept": 1, "span_m": 20.0}, "left_no_component"),
    ({"components": 1, "kept": 0, "span_m": 20.0},
     {"components": 1, "kept": 1, "span_m": 20.0}, "left_thickness"),
    ({"components": 1, "kept": 1, "span_m": 5.0},
     {"components": 1, "kept": 1, "span_m": 20.0}, "left_span_short"),
    ({"components": 1, "kept": 1, "span_m": 20.0},
     {"components": 0, "kept": 0, "span_m": 0.0}, "right_only"),
    ({"components": 1, "kept": 1, "span_m": 20.0},
     {"components": 1, "kept": 1, "span_m": 20.0}, "component_other"),
])
def test_component_subcause(left, right, expected):
    m = _mod()
    assert m.component_subcause({
        "left_component": left, "right_component": right}) == expected


def test_classify_rejected_primary_and_subcause():
    m = _mod()
    out = m.classify_rejected(
        ["right_component_span_or_missing", "left_offset=-1.2",
         "left_residual_med_m=0.09"],
        {"left_component": {"components": 1, "kept": 1, "span_m": 20.0},
         "right_component": {"components": 0, "kept": 0, "span_m": 0.0}})
    assert out["category"] == "component"
    assert out["component_subcause"] == "right_only"
    assert out["flags"] == ["component", "offset", "residual"]
    assert out["flag_count"] == 3


def test_reconcile_kept_and_mismatch():
    m = _mod()
    kept = m._reconcile([], [], True, True, {})
    assert kept["category"] == "kept"
    assert kept["mismatch"] is False

    wrong = m._reconcile([], [], False, True, {})
    assert wrong["category"] == "UNKNOWN"
    assert wrong["mismatch"] is True

    wrong2 = m._reconcile([], ["left_residual_med_m=0.09"], True, False, {})
    assert wrong2["category"] == "UNKNOWN"
    assert wrong2["mismatch"] is True


def test_reconcile_rejects_category_drift():
    m = _mod()
    out = m._reconcile(
        ["left_residual_med_m=0.09"], ["corridor=0.5"], False, False, {})
    assert out["category"] == "UNKNOWN"
    assert out["mismatch"] is True


def test_reconcile_pre_gate_redundant_is_explicit():
    m = _mod()
    out = m._reconcile(["duplicate"], [], True, True, {})
    assert out["category"] == "redundant"
    assert out["flags"] == ["redundant"]
    assert out["mismatch"] is False


def test_summarize_groups_and_mismatch():
    m = _mod()
    recs = [
        {"file": "a", "site": "S1", "cell": "noon_clear", "tod": "noon",
         "weather": "clear", "category": "kept", "flags": [], "flag_count": 0,
         "component_subcause": None, "mismatch": False},
        {"file": "b", "site": "S1", "cell": "noon_clear", "tod": "noon",
         "weather": "clear", "category": "residual", "flags": ["residual"],
         "flag_count": 1, "component_subcause": None, "mismatch": False},
        {"file": "c", "site": "S2", "cell": "dawn_fog", "tod": "dawn",
         "weather": "fog", "category": "component",
         "flags": ["component", "coverage"], "flag_count": 2,
         "component_subcause": "right_only", "mismatch": False},
        {"file": "d", "site": "S2", "cell": "dawn_fog", "tod": "dawn",
         "weather": "fog", "category": "UNKNOWN", "flags": [],
         "flag_count": 0, "component_subcause": None, "mismatch": True,
         "mismatch_detail": "x"},
    ]
    cells = [{"site": "S1", "cell": "noon_clear", "status": "ok",
              "frames": recs[:2]},
             {"site": "S2", "cell": "dawn_fog", "status": "manifest_mismatch",
              "frames": recs[2:]}]
    s = m.summarize(cells)
    assert s["n_frames"] == 4
    assert s["overall"] == {
        "total": 4, "kept": 1, "rejected": 3, "unknown": 1,
        "primary": {"residual": 1, "component": 1},
        "flags": {"residual": 1, "component": 1, "coverage": 1},
        "component_subcause": {"right_only": 1},
    }
    assert s["by_weather"]["clear"]["kept"] == 1
    assert s["by_weather"]["fog"]["rejected"] == 2
    assert s["flag_count_hist"] == {1: 1, 2: 1}
    assert s["manifest_mismatch_frames"] == 1
    assert s["manifest_mismatch_cells"] == ["S2/dawn_fog"]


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
