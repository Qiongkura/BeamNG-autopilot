"""锁住 ``eval_cn_road_v1v2`` 的五道门：一道都不许"声明了但没评"。

背景：``GATES`` 里从第一天就有 ``empty_line_rate_max``，但 ``_gate_row`` 一直
没算它，``eval_comma10k_suite`` 也没逐帧统计。结果是这道门在每次评测里既
不 PASS 也不 FAIL —— 它根本不在结果里，而没人发现。这个文件就是为那类
"静默缺席"写的：每个 ``*_gate`` 键都必须出现在输出里。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_cn_road_v1v2 as M  # noqa: E402


def _comma(**over) -> dict:
    base = {
        "n_frames": 200,
        "n_night_frames": 100,
        "road": {"iou": 0.90},
        "line": {"iou": 0.48},
        "night_line": {"iou": 0.48},
        "offroad_line_fp_rate": 1.2e-4,
        "n_gt_line_frames": 190,
        "n_empty_line_frames": 4,
        "empty_line_rate": 4 / 190,
    }
    base.update(over)
    return base


def _row(comma=None, bdd=None) -> dict:
    return M._gate_row({
        "real_comma10k_val": _comma() if comma is None else comma,
        "real_bdd100k_val": {"iou": 0.92, "n_frames": 758} if bdd is None else bdd,
    })


#: ``GATES`` 的每个门限都必须在评测行里有且仅有一个判定。这张表是显式的：
#: 从前靠拼字符串猜键名，而 ``line_iou_min`` 拼出来的 ``line_iou_gate`` 根本
#: 不在结果里 —— 猜出来的名字只会让"漏评"看起来像"命名不同"。
GATE_TO_VERDICT = {
    "line_iou_min": "comma_line_iou_gate",
    "night_line_iou_min": "comma_night_line_iou_gate",
    "empty_line_rate_max": "empty_line_rate_gate",
    "bdd_road_iou_min": "bdd_road_iou_gate",
    "offroad_fp_max": "offroad_fp_gate",
}


def test_the_mapping_covers_every_declared_gate():
    assert set(GATE_TO_VERDICT) == set(M.GATES), (
        "GATES 改了但判定表没跟上：新增的门会静默漏评")


def test_every_declared_gate_appears_in_the_row():
    row = _row()
    missing = [v for v in GATE_TO_VERDICT.values() if v not in row]
    assert not missing, f"这些门只声明未评测: {missing}"
    assert sum(1 for k in row if k.endswith("_gate")) == len(M.GATES)


def test_empty_line_rate_passes_below_limit():
    row = _row()
    assert row["empty_line_rate_gate"] == "PASS"
    assert row["n_gt_line_frames"] == 190


def test_empty_line_rate_fails_above_limit():
    row = _row(_comma(n_empty_line_frames=20, empty_line_rate=20 / 190))
    assert row["empty_line_rate_gate"] == "FAIL"


def test_empty_line_rate_is_boundary_inclusive():
    row = _row(_comma(empty_line_rate=M.GATES["empty_line_rate_max"]))
    assert row["empty_line_rate_gate"] == "PASS", "等于门限应算通过（≤）"


def test_empty_line_rate_is_unknown_without_qualifying_frames():
    """没有一帧真值带标线时必须报 UNKNOWN，不能因为 0/0 就当作 PASS。"""
    row = _row(_comma(n_gt_line_frames=0, n_empty_line_frames=0, empty_line_rate=None))
    assert row["empty_line_rate_gate"] == "UNKNOWN"


def test_missing_suite_still_reports_unknown_not_pass():
    row = M._gate_row({})
    for k in ("comma_line_iou_gate", "comma_night_line_iou_gate",
              "empty_line_rate_gate", "bdd_road_iou_gate", "offroad_fp_gate"):
        assert row[k] == "UNKNOWN", f"{k} 在缺数据时必须是 UNKNOWN"


@pytest.mark.parametrize("field,value,expect", [
    ("line", {"iou": 0.47}, "PASS"),
    ("line", {"iou": 0.4699}, "FAIL"),
    ("night_line", {"iou": 0.47}, "PASS"),
    ("night_line", {"iou": 0.46}, "FAIL"),
])
def test_line_gates_stay_on_their_frozen_thresholds(field, value, expect):
    row = _row(_comma(**{field: value}))
    key = "comma_line_iou_gate" if field == "line" else "comma_night_line_iou_gate"
    assert row[key] == expect
