# -*- coding: utf-8 -*-
"""低光外观门：相对亮度判据（预注册 T16_APPEARANCE_GATE_LOWLIGHT_PREREG）。

回归的事实：绝对下限 ``mx >= 185`` 是白天标定的，低光下真值漆线 mx p50
只有 107–122，现行门通过率 0.000 —— dawn/dusk/night 的感知输出 0 个
标线像素。候选判据在绝对判据之外 OR 一条「相对路面亮度」的暖白判据。
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from beamng_autopilot.vision import line_scope
from beamng_autopilot.vision.paint_appearance import (
    LINE_REL_MIN_REF, paint_like_mask,
)
from beamng_autopilot.vision.segmentation import Segmenter

SHAPE = (40, 60)

#: 夜间路面：HSV(15,55,75) 的 RGB 近似，mx=75
ROAD_NIGHT = (75, 67, 59)
#: 夜间暖白漆（前照灯染色）：mx=120 < 185，但 r-b=30 >= 25
PAINT_NIGHT = (120, 108, 90)
#: 正午路面 / 白漆
ROAD_NOON = (215, 215, 215)
PAINT_NOON = (240, 240, 240)


def _frame(road_rgb, paint_rgb):
    rgb = np.zeros(SHAPE + (3,), np.uint8)
    rgb[:, :] = road_rgb
    rgb[10:30, 28:32] = paint_rgb
    return rgb


def test_default_is_absolute_only():
    sig = inspect.signature(Segmenter.__init__)
    assert sig.parameters["appearance_gate_rel"].default is False


def test_abs_only_deletes_night_paint():
    frame = _frame(ROAD_NIGHT, PAINT_NIGHT)
    assert not paint_like_mask(frame)[10:30, 28:32].any()


def test_relative_rule_recovers_night_paint():
    frame = _frame(ROAD_NIGHT, PAINT_NIGHT)
    mask = paint_like_mask(frame, reference_mx=75.0)
    assert mask[10:30, 28:32].all()
    # 路面本身（mx = 1.0 * ref）不能通过
    assert not mask[0:5, 0:5].any()


def test_reference_below_floor_does_not_activate():
    """路面几乎全黑时没有比较基准：不启用（避免任何像素都"够亮"）。"""
    frame = _frame(ROAD_NIGHT, PAINT_NIGHT)
    mask = paint_like_mask(frame, reference_mx=LINE_REL_MIN_REF - 1.0)
    assert not mask[10:30, 28:32].any()


def test_relative_rule_does_not_need_warm_tint_at_noon():
    """白天：绝对判据已经放行，相对项不改变结果。"""
    frame = _frame(ROAD_NOON, PAINT_NOON)
    a = paint_like_mask(frame)
    b = paint_like_mask(frame, reference_mx=215.0)
    assert np.array_equal(a, b)
    assert b[10:30, 28:32].all()


def test_structure_constraint_still_holds_in_low_light():
    """相对判据只放宽**亮度**，不放宽暖白/中性结构。

    注意：暗黄像素（r-b 很大）会走**暖白**结构通过——预注册 §2 明确
    低光黄线没有可校准证据、未单独建模，其代价记在假候选通过率
    （night 8.7%）里，不在本测试里声称"黄线被正确处理"。
    这里测的是真正该被挡住的：暗绿色物体（chroma 40、r-b 10）。
    """
    frame = _frame(ROAD_NIGHT, (60, 90, 50))
    mask = paint_like_mask(frame, reference_mx=75.0)
    assert not mask[10:30, 28:32].any()


def _seg(rel: bool) -> Segmenter:
    seg = Segmenter.__new__(Segmenter)
    seg.appearance_gate_rel = rel
    return seg


@pytest.fixture
def gate_on(monkeypatch):
    monkeypatch.setattr(line_scope, "appearance_gate_enabled", lambda: True)


def test_gate_with_road_reference_keeps_night_line(gate_on):
    frame = _frame(ROAD_NIGHT, PAINT_NIGHT)
    line = np.zeros(SHAPE, bool)
    line[10:30, 28:32] = True
    road = np.ones(SHAPE, bool)
    kept_off = _seg(False)._appearance_gate_line(line, frame, road)
    kept_on = _seg(True)._appearance_gate_line(line, frame, road)
    assert not kept_off.any()
    assert int(kept_on.sum()) == int(line.sum())      # 整条标线保住


def test_gate_without_road_falls_back_to_absolute(gate_on):
    """没给路面参考时不能悄悄变成"全删"或"全留"。"""
    frame = _frame(ROAD_NIGHT, PAINT_NIGHT)
    line = np.zeros(SHAPE, bool)
    line[10:30, 28:32] = True
    assert not _seg(True)._appearance_gate_line(line, frame, None).any()


def test_gate_daytime_unchanged(gate_on):
    frame = _frame(ROAD_NOON, PAINT_NOON)
    line = np.zeros(SHAPE, bool)
    line[10:30, 28:32] = True
    road = np.ones(SHAPE, bool)
    a = _seg(False)._appearance_gate_line(line, frame, road)
    b = _seg(True)._appearance_gate_line(line, frame, road)
    assert np.array_equal(a, b)
    assert int(a.sum()) == int(line.sum())
