# -*- coding: utf-8 -*-
"""自然路段粗筛的回归：拦住"把窄路/路口/急弯当成候选"。

背景（``docs/T16_STAGE10_CLOSED_LOOP_FIRST_DRIVE_20261125.md`` §10.2）：
阶段 11 的第一个自然路段候选是拿 spawn_gate 的 ``roadlike`` 评分挑的，
评分 0.827 的那个点实跑 51/56 帧停车、全程 ``perception-unavailable``——
**"画面像路"不等于"有可配对的漆线"**。粗筛改成只看路网自身的几何量，
这组测试锁住三条判据的行为，避免后续为了"多挑几个点"把门槛悄悄放松。

判据是**行为契约**而不是实现细节：给定一条路网的 edges，什么样的连续段
应该通过、什么样的应该被拒。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "m5_natural_site_screen",
        ROOT / "scripts" / "m5_natural_site_screen.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _road(*, length_m: float, half_w: float, curve_deg: float = 0.0,
          step_m: float = 1.0) -> dict:
    """一条直/弯道路的 edges：沿 x 前推，每行带 middle/left/right。"""
    edges = []
    n = max(4, int(length_m / step_m) + 1)
    for i in range(n):
        s = i * step_m
        # 固定曲率把路弯起来；每行的局部转向按弧长线性张开
        r = np.deg2rad(curve_deg) * s / max(length_m, 1.0)
        x = s * np.cos(r)
        y = s * np.sin(r)
        nx, ny = -np.sin(r), np.cos(r)
        edges.append({
            "middle": [x, y, 10.0],
            "left": [x + nx * half_w, y + ny * half_w, 10.0],
            "right": [x - nx * half_w, y - ny * half_w, 10.0],
        })
    return {"edges": edges}


# --- 通过：足够宽、足够长、够直 ------------------------------------
def test_wide_straight_road_is_accepted():
    mod = _load()
    segs = mod.screen_road(_road(length_m=200.0, half_w=4.0),
                           min_half_width_m=3.5, min_length_m=80.0)
    assert segs, "200 m 直路、8 m 全宽必须入选"
    assert segs[0]["length_m"] >= 80.0
    assert segs[0]["half_width_m"] == pytest.approx(4.0, abs=0.05)


# --- 拒绝：太窄 ----------------------------------------------------
def test_narrow_road_is_rejected():
    mod = _load()
    segs = mod.screen_road(_road(length_m=200.0, half_w=2.0),
                           min_half_width_m=3.5, min_length_m=80.0)
    assert not segs, "4 m 全宽的路不得入选（四轮车摆不开一条车道 + 余量）"


# --- 拒绝：太短 ----------------------------------------------------
def test_short_road_is_rejected():
    mod = _load()
    segs = mod.screen_road(_road(length_m=40.0, half_w=4.0),
                           min_half_width_m=3.5, min_length_m=80.0)
    assert not segs, "40 m 的路不得入选（30 s × 7 m/s 还没起速就到头）"


# --- 拒绝：路口（相邻行宽度突变） ----------------------------------
def test_width_jump_is_treated_as_a_junction():
    mod = _load()
    road = _road(length_m=200.0, half_w=4.0)
    # 在中段插一行半宽 8 m：典型的"路口/分叉处边界突然外扩"
    k = len(road["edges"]) // 2
    road["edges"][k]["left"] = [road["edges"][k]["middle"][0], 18.0, 10.0]
    segs = mod.screen_road(road, min_half_width_m=3.5, min_length_m=80.0)
    assert segs, "路口两侧各自仍可能够长，应给出被切开的段"
    assert all(not (seg["rows"][0] <= k <= seg["rows"][1]) for seg in segs), (
        "路口那一行不得落在任何入选连续段内")


# --- 判据本身不许被放松 --------------------------------------------
def test_screening_thresholds_are_not_silently_loosened():
    """门槛常量锁死：放宽会让"窄路/急弯"混进候选，实跑必然停车。"""
    mod = _load()
    assert mod.MAX_ROW_TURN_DEG == 5.0
    assert mod.JUNCTION_WIDTH_RATIO == 0.25
