# -*- coding: utf-8 -*-
"""低光新增组件的亮度对比过滤（预注册 T16_LOWLIGHT_NEWCOMP_REL_PREREG）。

分段策略在 W 折低光档精度掉 6.6pp。本过滤只删"分段相对现行新放行且
亮度对比不足"的组件——低光下漆线被前照灯直照、路面是漫反射暗背景，
两者 rel 分布不重叠（S8 实测真线 p10=1.46 / 假线 p90=1.34）。
"""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

from beamng_autopilot.vision import line_scope
from beamng_autopilot.vision.segmentation import Segmenter

SHAPE = (60, 80)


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
    seg.lowlight_new_comp_rel = kw.get("lowlight_new_comp_rel")
    seg._dilate_line = lambda line: line
    return seg


def test_default_is_none():
    sig = inspect.signature(Segmenter.__init__)
    assert sig.parameters["lowlight_new_comp_rel"].default is None


def test_no_road_reference_leaves_mask_untouched():
    """无路面证据时没有比较基准：不删任何东西。"""
    seg = _seg()
    rgb = np.full(SHAPE + (3,), 60, np.uint8)
    line = np.zeros(SHAPE, bool)
    line[10:30, 10:14] = True
    out = seg._drop_dim_new_components(line, rgb, np.zeros(SHAPE, bool), 1.40)
    assert np.array_equal(out, line)


def test_dark_component_is_dropped():
    """新增的暗组件（rel < 1.40）必须被删。"""
    rgb = np.full(SHAPE + (3,), 100, np.uint8)     # 路面 mx=100
    rgb[10:30, 10:14] = 120                        # rel = 1.20 < 1.40
    line = np.zeros(SHAPE, bool)
    line[10:30, 10:14] = True
    road = np.ones(SHAPE, bool)
    seg = _seg()
    # 让"现行基线"为空：stripped 路面把整块剥掉 → base 为空 → 全部算新增
    seg.route_is_dirt = False
    out = seg._drop_dim_new_components(line, rgb, road, 1.40)
    assert not out.any()


def test_bright_component_survives():
    """新增的亮组件（rel >= 1.40）必须保留。"""
    rgb = np.full(SHAPE + (3,), 100, np.uint8)
    rgb[10:30, 10:14] = 170                        # rel = 1.70
    line = np.zeros(SHAPE, bool)
    line[10:30, 10:14] = True
    road = np.ones(SHAPE, bool)
    seg = _seg()
    out = seg._drop_dim_new_components(line, rgb, road, 1.40)
    assert np.array_equal(out, line)


def test_only_new_components_are_judged(gate_on=None):
    """现行基线已保留的组件不受 rel_min 约束——只删新增部分。"""
    rgb = np.full(SHAPE + (3,), 215, np.uint8)     # 白天路面
    rgb[10:30, 10:14] = 240                        # 亮线，绝对门会保留
    line = np.zeros(SHAPE, bool)
    line[10:30, 10:14] = True
    road = np.ones(SHAPE, bool)
    seg = _seg()
    seg._appearance_gate_line = lambda ln, fr, rd=None, rel=None: ln
    out = seg._drop_dim_new_components(line, rgb, road, 1.40)
    assert np.array_equal(out, line)               # 基线已保留 → 不动


def test_filter_is_monotone():
    """只删不加：输出必须是输入的子集。"""
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 255, SHAPE + (3,), dtype=np.uint8)
    line = rng.random(SHAPE) > 0.9
    road = rng.random(SHAPE) > 0.3
    seg = _seg()
    out = seg._drop_dim_new_components(line, rgb, road, 1.40)
    assert not (out & ~line).any()


def test_disabled_when_none():
    """默认 None：`_postprocess_core` 不得调用过滤（逐位现行行为）。"""
    seg = _seg(post_light_banding=True, lowlight_new_comp_rel=None)
    called = []
    seg._drop_dim_new_components = lambda *a, **k: called.append(1) or a[0]
    seg._appearance_gate_line = lambda ln, fr, rd=None, rel=None: ln
    rgb = np.full(SHAPE + (3,), 60, np.uint8)
    line = np.zeros(SHAPE, bool)
    line[10:30, 10:14] = True
    seg._postprocess_core(rgb, np.ones(SHAPE, bool), line)
    assert not called


def test_enabled_only_in_low_band():
    """只在低光档启用：高亮档即使设了阈值也不调用。"""
    seg = _seg(post_light_banding=True, lowlight_new_comp_rel=1.40)
    calls = []

    def spy(line, frame, road, rel_min, **kw):
        calls.append(float(rel_min))
        return line

    seg._drop_dim_new_components = spy
    seg._appearance_gate_line = lambda ln, fr, rd=None, rel=None: ln
    line = np.zeros(SHAPE, bool)
    line[10:30, 10:14] = True
    road = np.ones(SHAPE, bool)
    # 高亮帧
    seg._postprocess_core(np.full(SHAPE + (3,), 240, np.uint8), road, line)
    assert not calls
    # 低光帧
    seg._postprocess_core(np.full(SHAPE + (3,), 60, np.uint8), road, line)
    assert calls == [1.40]


def test_eval_cli_exposes_the_filter():
    root = Path(__file__).resolve().parents[1]
    ev = (root / "scripts" / "m5_eval_seg.py").read_text(encoding="utf-8")
    assert '"--lowlight-new-comp-rel"' in ev
    assert ev.count("lowlight_new_comp_rel=args.lowlight_new_comp_rel") == 3
    assert "lowlight_new_comp_rel={args.lowlight_new_comp_rel}" in ev
