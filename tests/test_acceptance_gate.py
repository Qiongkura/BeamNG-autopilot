"""The acceptance gate must FAIL the runs the hand table called "pass"."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "m5_acceptance_gate", ROOT / "scripts" / "m5_acceptance_gate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(n=80, **over):
    out = []
    for i in range(n):
        row = {"pos": [float(i), 0.0, 0.0], "damage_total": 0.0,
               "road_off": 0.0, "body_cross_l": 0, "body_cross_r": 0,
               "painted_body_cross": 0, "ref_flip": 0,
               "ref_lat_m": 0.0 + 0.1 * i,
               "edge_over": 0.0, "body_edge_over": 0.0}
        row.update(over)
        out.append(row)
    return out


def _seg(loaded=True, kind="default"):
    return {"segmentation": {"loaded": loaded, "kind": kind},
            "termination": "completed", "exit_code": 0,
            "exclusivity": {"ok": True, "status": "ok", "others": []}}


def test_a_clean_run_passes_every_gate():
    rep = _load().gate_report(_rows(), _seg())
    assert rep["pass"] is True, rep


def test_an_unloaded_model_fails_even_when_nothing_else_looks_wrong():
    """经典 CV 跑不是模型成绩：没有路面证据。"""
    rep = _load().gate_report(_rows(), _seg(loaded=False, kind="classic_cv"))
    assert rep["gates"]["segmentation_loaded"]["pass"] is False
    assert rep["pass"] is False


def test_a_missing_segmentation_sidecar_is_not_a_pass():
    rep = _load().gate_report(_rows(), None)
    assert rep["gates"]["segmentation_loaded"]["pass"] is False


def test_edge_over_cannot_pass_by_absence():
    """没有 edge_over 列 = 没测到，不是 0。"""
    rows = [dict(r) for r in _rows()]
    for r in rows:
        r.pop("edge_over")
    rep = _load().gate_report(rows, _seg())
    assert rep["gates"]["max_edge_over_m"]["value"] is None
    assert rep["gates"]["max_edge_over_m"]["pass"] is False


def test_a_lateral_excursion_past_the_edge_fails():
    rep = _load().gate_report(_rows(edge_over=0.32), _seg())
    assert rep["gates"]["max_edge_over_m"]["pass"] is False


def test_body_edge_over_cannot_pass_by_absence():
    """车角压出地图边缘是独立证据，缺列同样只能是 UNKNOWN。"""
    rows = [dict(r) for r in _rows()]
    for r in rows:
        r.pop("body_edge_over")
    rep = _load().gate_report(rows, _seg())
    g = rep["gates"]["max_body_edge_over_m"]
    assert g["value"] is None
    assert g["pass"] is False


def test_a_body_corner_past_the_edge_fails():
    rep = _load().gate_report(_rows(body_edge_over=0.12), _seg())
    assert rep["gates"]["max_body_edge_over_m"]["pass"] is False


def test_missing_perception_cross_columns_are_unknown_not_zero():
    rows = [dict(r) for r in _rows()]
    for r in rows:
        r.pop("body_cross_l")
    rep = _load().gate_report(rows, _seg())
    assert rep["gates"]["body_cross"]["value"] is None
    assert rep["gates"]["body_cross"]["pass"] is False
    assert "body_cross" in rep["unknown"]


def test_partial_perception_cross_coverage_is_unknown_not_zero():
    """只在前半程写列的跑次不得用前半程的成绩通过。"""
    rows = _rows()
    rows[-1].pop("painted_body_cross")
    rep = _load().gate_report(rows, _seg())
    assert rep["gates"]["painted_cross"]["value"] is None
    assert rep["gates"]["painted_cross"]["pass"] is False


def test_a_normal_completed_session_is_required():
    session = _seg()
    session.pop("termination")
    rep = _load().gate_report(_rows(), session)
    assert rep["gates"]["termination"]["pass"] is False
    session = _seg()
    session["termination"] = "crashed"
    assert _load().gate_report(_rows(), session)["gates"]["termination"]["pass"] is False


def test_a_nonzero_exit_code_fails():
    session = _seg()
    session["exit_code"] = 7
    rep = _load().gate_report(_rows(), session)
    assert rep["gates"]["exit_code"]["pass"] is False


def test_missing_or_unverified_exclusivity_fails():
    session = _seg()
    session.pop("exclusivity")
    rep = _load().gate_report(_rows(), session)
    assert rep["gates"]["exclusivity"]["pass"] is False
    for exc in ({"ok": True, "others": []},
                {"ok": True, "status": "unknown", "others": []},
                {"ok": False, "status": "conflict",
                 "others": [{"pid": 42}]}):
        session = _seg()
        session["exclusivity"] = exc
        rep = _load().gate_report(_rows(), session)
        assert rep["gates"]["exclusivity"]["pass"] is False


def test_a_reference_side_flip_fails():
    rows = _rows()
    rows[5]["ref_flip"] = 1
    rep = _load().gate_report(rows, _seg())
    assert rep["gates"]["ref_side_flips"]["pass"] is False


def test_no_flips_passes_and_reports_the_cumulative_counter():
    rows = _rows()
    rows[-1]["ref_side_flips"] = 0
    rep = _load().gate_report(rows, _seg())
    assert rep["gates"]["ref_side_flips"]["pass"] is True


def test_consecutive_ref_lat_differences_are_not_a_geometry_gate():
    """ref_lat_m 是车体坐标系近场均值，逐帧差分测的是"车在转弯"，不是跳变。

    这条锁住的是门槛口径：不许把 ref_lat_m 的帧间差重新引入成"几何跳变"。
    它的设计用途在 stability.py 里写明了——检测参考跳到车的另一侧。
    """
    rows = _rows()
    for i, r in enumerate(rows):
        r["ref_lat_m"] = 0.0 if i % 2 else 1.4     # violent sawtooth
    rep = _load().gate_report(rows, _seg())
    assert rep["gates"]["ref_side_flips"]["pass"] is True
    assert "ref_slew" not in rep["gates"]


def test_distance_is_path_length_not_displacement():
    mod = _load()
    # out and back: displacement 0, path length 10
    rows = [{"pos": [float(i), 0.0]} for i in range(6)]
    rows += [{"pos": [float(i), 0.0]} for i in range(4, -1, -1)]
    assert mod._travelled_m(rows) == 10.0


def test_a_short_run_fails_the_distance_gate():
    rep = _load().gate_report(_rows(n=3), _seg())
    assert rep["gates"]["distance_m"]["pass"] is False


def test_s38_live_r1_fails_though_the_old_table_passed_it():
    """s38 r1 的六项手算门槛全过，但这一版必须判 FAIL。

    它是一趟 classic-CV 跑（模型没加载），且 edge_over 最大 0.324 m、
    ref 单帧跳变 1.335 m —— 手算表里没有这两项。
    """
    hist_path = ROOT / "logs" / "stage16" / "s38_live_r1"
    if not hist_path.exists():
        import pytest
        pytest.skip("s38 telemetry not present in this checkout")
    import json
    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    side = Path(str(hist_path) + ".session.json")
    session = (json.loads(side.read_text(encoding="utf-8"))
               if side.exists() else None)
    rep = _load().gate_report(hist, session)
    assert rep["pass"] is False
    g = rep["gates"]
    assert g["segmentation_loaded"]["pass"] is False, "模型没加载必须 FAIL"
    assert g["max_edge_over_m"]["pass"] is False, "edge_over 超限必须 FAIL"
