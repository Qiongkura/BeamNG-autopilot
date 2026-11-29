# -*- coding: utf-8 -*-
"""亮度分段后处理（预注册 T16_LIGHT_BANDING_POSTPROC_PREREG）。

回归的是四臂分解实测：两个实验开关各自在**不同的亮度区间**造成假线
增量——100–154.2 档全来自外观门，154.2–212.5 档全来自路面约束。
分段策略让它们各在自己的区间生效。

关键恒等式：``1.20 * 212.5 = 255``，所以 ``med >= 212.5`` 时相对外观
判据在 8 位图像上不可能触发，外观门必然是 no-op。
"""
from __future__ import annotations

import inspect
from pathlib import Path

import cv2
import numpy as np
import pytest

from beamng_autopilot.vision import line_scope
from beamng_autopilot.vision.segmentation import (
    Segmenter, _LIGHT_BAND_HIGH, _LIGHT_BAND_LOW,
)

SHAPE = (60, 80)


def _frame(road_rgb, paint_rgb):
    rgb = np.zeros(SHAPE + (3,), np.uint8)
    rgb[:, :] = road_rgb
    rgb[10:50, 38:44] = paint_rgb
    return rgb


def _masks():
    road = np.ones(SHAPE, bool)
    road[10:50, 38:44] = False       # 白漆在路面掩码里是洞
    line = np.zeros(SHAPE, bool)
    line[10:50, 38:44] = True
    return road, line


def _seg(**kw) -> Segmenter:
    seg = Segmenter.__new__(Segmenter)
    seg.line_road_keep_frac = None
    seg.line_road_elongated_frac = None
    seg.line_road_ksize = None
    seg.route_is_dirt = False
    seg.temporal_smooth = False
    seg._prev_line = None
    seg.line_gate_road = kw.get("line_gate_road", "stripped")
    seg.appearance_gate_rel = kw.get("appearance_gate_rel", False)
    seg.post_light_banding = kw.get("post_light_banding", False)
    seg._dilate_line = lambda line: line
    return seg


def test_default_is_on():
    """部署决策 T16_LIGHT_BANDING_DEPLOY_DECISION：默认开启。

    依据：现行链在 dawn/dusk/night 输出 0 条标线，而模型 raw argmax 在
    真低光已有 0.60–0.72 IoU。开启后真低光四格 0 → 0.3863/0.5953/
    0.7444/0.5365；代价是 W 折低光档精度 −6.60/−6.78pp（已记录）。
    """
    sig = inspect.signature(Segmenter.__init__)
    assert sig.parameters["post_light_banding"].default is True


def test_explicit_off_reproduces_legacy_behaviour():
    """显式关闭必须逐位回到旧行为——这是回滚路径（部署决策 §7）。"""
    seg = _seg(post_light_banding=False)
    calls = []

    def spy(road_raw, frame_rgb):
        calls.append(1)
        return "low"

    seg._light_band = spy
    seg._appearance_gate_line = lambda ln, fr, rd=None, rel=None: ln
    line = np.zeros(SHAPE, bool)
    line[10:30, 10:14] = True
    seg._postprocess_core(np.full(SHAPE + (3,), 60, np.uint8),
                          np.ones(SHAPE, bool), line)
    assert not calls, "关闭时不得调用 _light_band"


def test_band_constants_match_the_identity():
    """212.5 不是调出来的：1.20 * 212.5 = 255 恰好是 8 位上限。"""
    from beamng_autopilot.vision.paint_appearance import LINE_REL_K
    assert _LIGHT_BAND_HIGH * LINE_REL_K == 255.0
    assert _LIGHT_BAND_LOW == 170.0


@pytest.mark.parametrize("road_val,expect", [
    (60, "low"),      # 夜间
    (120, "low"),     # 黎明/黄昏
    (169, "low"),     # 边界下侧
    (170, "mid"),     # 边界
    (200, "mid"),     # 过渡（阴影/阴天）
    (212, "mid"),     # 边界下侧
    (213, "high"),    # 边界
    (255, "high"),    # 正午
])
def test_light_band_thresholds(road_val, expect):
    seg = _seg()
    rgb = np.full(SHAPE + (3,), road_val, np.uint8)
    road = np.ones(SHAPE, bool)
    assert seg._light_band(road, rgb) == expect


def test_no_road_evidence_falls_back_to_high():
    """没有路面证据时不能猜：返回 high = 现行行为，不开任何实验开关。"""
    seg = _seg()
    rgb = np.full(SHAPE + (3,), 60, np.uint8)
    assert seg._light_band(np.zeros(SHAPE, bool), rgb) == "high"


@pytest.fixture
def gate_on(monkeypatch):
    monkeypatch.setattr(line_scope, "appearance_gate_enabled", lambda: True)


def test_low_band_opens_both_switches(gate_on):
    """低光：路面被剥成个位数百分比，只有 raw + 相对门能保住标线。"""
    frame = _frame((75, 67, 59), (120, 108, 90))     # 夜间路面 + 暖白漆
    frame[:, 74:] = (215, 215, 215)                   # 留一点铺装证据
    road, line = _masks()
    off = _seg()._postprocess_core(frame, road, line)
    on = _seg(post_light_banding=True)._postprocess_core(frame, road, line)
    assert not off[1].any()                  # 现行：标线全删
    assert int(on[1].sum()) == int(line.sum())   # 分段：整条保住


def test_high_band_is_identical_to_current(gate_on):
    """高亮档必须与现行逐像素一致（分段不得改动白天行为）。"""
    frame = _frame((215, 215, 215), (250, 250, 250))
    road, line = _masks()
    off = _seg()._postprocess_core(frame, road, line)
    on = _seg(post_light_banding=True)._postprocess_core(frame, road, line)
    assert np.array_equal(off[0], on[0])
    assert np.array_equal(off[1], on[1])


def test_mid_band_keeps_stripped_road_but_opens_appearance(gate_on):
    """过渡档：路面约束保持 stripped（raw 在该档实测 +126 假线），
    外观门打开（该档相对判据仍会触发）。"""
    frame = _frame((200, 200, 200), (230, 230, 230))
    road, line = _masks()
    seg = _seg(post_light_banding=True)
    assert seg._light_band(road, frame) == "mid"
    out = seg._postprocess_core(frame, road, line)
    assert int(out[1].sum()) == int(line.sum())


def test_banding_does_not_mutate_instance_state(gate_on):
    """分段只改本帧局部取值：跑完低光帧后实例属性必须原样。"""
    seg = _seg(post_light_banding=True)
    seg._appearance_gate_line = lambda line, frame, road=None, rel=None: line
    frame = _frame((75, 67, 59), (120, 108, 90))
    road, line = _masks()
    seg._postprocess_core(frame, road, line)
    assert seg.line_gate_road == "stripped"
    assert seg.appearance_gate_rel is False


def test_banding_off_ignores_band(gate_on):
    """关闭时低光帧仍走现行路径（默认行为不得被分段逻辑影响）。"""
    frame = _frame((75, 67, 59), (120, 108, 90))
    road, line = _masks()
    a = _seg()._postprocess_core(frame, road, line)
    b = _seg(line_gate_road="stripped",
             appearance_gate_rel=False)._postprocess_core(frame, road, line)
    assert np.array_equal(a[1], b[1])


def test_explicit_rel_override_beats_instance_flag(gate_on):
    """``rel=`` 显式参数优先于实例属性（分段靠它做局部覆盖）。"""
    frame = _frame((75, 67, 59), (120, 108, 90))
    line = np.zeros(SHAPE, bool)
    line[10:50, 38:44] = True
    road = np.ones(SHAPE, bool)
    seg = _seg(appearance_gate_rel=False)
    assert not seg._appearance_gate_line(line, frame, road).any()
    assert int(seg._appearance_gate_line(line, frame, road, rel=True).sum()) \
        == int(line.sum())


def test_eval_cli_exposes_the_banding_switch():
    root = Path(__file__).resolve().parents[1]
    ev = (root / "scripts" / "m5_eval_seg.py").read_text(encoding="utf-8")
    assert '"--post-light-banding"' in ev
    assert ev.count("post_light_banding=args.post_light_banding") == 3
    assert "post_light_banding={args.post_light_banding}" in ev
