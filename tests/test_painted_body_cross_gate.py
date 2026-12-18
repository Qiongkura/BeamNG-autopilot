# -*- coding: utf-8 -*-
"""``painted_body_cross`` 的段级走向判据（T16 阶段 12）。

回归的是 xy6 上的真实误报形态：漆线折线的**近端**是反投影把同一距离
的底部像素横向铺开形成的锯齿，``boundary_lateral`` 选中它之后，车角到
这段线的**纵向**间距被读成横向越线（实测 32/32 触发帧的命中段
``|cos|`` 都在 0.05-0.38，无一沿路走向）。

正例必须是"线真的沿路、车真的跨在上面"，否则这条判据就成了永久
静默的安全门。
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from beamng_autopilot import fsd_drive as fd
from beamng_autopilot import vehicle_body


def _mark(*pts):
    return SimpleNamespace(world=np.asarray(pts, dtype=float))


def _straight(left: float, fwd_from: float, fwd_to: float, n: int = 40):
    """沿 +x 的干净直线（heading=0 时 x 就是 fwd，y 就是 left）。"""
    return _mark(*[(x, left) for x in np.linspace(fwd_from, fwd_to, n)])


def _with_near_zigzag(left: float, fwd_start: float = 3.55,
                      fwd_clean: float = 25.0):
    """xy6 形态：近端横向锯齿 + 远段干净。

    近端点全部落在同一 fwd 附近、left 来回摆 —— 这就是反投影把底部
    像素横向铺开、主轴排序后交织出来的样子。
    """
    pts = []
    # 近端 12 点：fwd 几乎不动，left 在 +-0.4 之间乱跳
    jitter = [-0.09, 0.14, 0.12, 0.23, 0.23, 0.00, 0.26, 0.04,
              0.07, -0.08, -0.04, -0.03]
    for i, lat in enumerate(jitter):
        pts.append((fwd_start + 0.035 * i, left + lat))
    # 远段：沿路延伸
    for x in np.linspace(fwd_start + 1.0, fwd_clean, 24):
        pts.append((x, left + 0.04 * (x - fwd_start)))
    return _mark(*pts)


ORIGIN = np.zeros(3)


# --- 正例：真实可判的压线 ------------------------------------------------

def test_true_crossing_still_triggers():
    """线沿路走向且贯穿车身 —— 必须触发（红线 1）。"""
    assert fd._painted_body_cross([_straight(0.5, -20.0, 20.0)], ORIGIN, 0.0)


def test_true_crossing_at_partial_width_still_triggers():
    """线贯穿车身但只略微在车内（left=+0.3）—— 仍须触发。"""
    assert fd._painted_body_cross([_straight(0.3, -20.0, 20.0)], ORIGIN, 0.0)


def test_existing_pipeline_fixture_still_triggers():
    """既有单测 fixture 的几何（fwd -5..20, left=+0.5）不得被改坏。"""
    mk = _mark(*[(x, 0.5) for x in np.linspace(-5.0, 20.0, 26)])
    assert fd._painted_body_cross([mk], ORIGIN, 0.0)


# --- 反例：xy6 的误报形态 -----------------------------------------------

def test_near_zigzag_line_does_not_trigger():
    """近端横向锯齿 + 远段干净 —— 今天被误判为压线，必须不再触发。"""
    assert not fd._painted_body_cross([_with_near_zigzag(0.13)], ORIGIN, 0.0)


@pytest.mark.parametrize("left", [0.05, 0.13, 0.26, 0.40])
def test_near_zigzag_never_triggers_at_any_offset(left):
    assert not fd._painted_body_cross([_with_near_zigzag(left)], ORIGIN, 0.0)


def test_line_ahead_and_away_does_not_trigger():
    """线在左前方且向外偏，车没压上去。"""
    pts = [(x, 2.5 + 0.05 * x) for x in np.linspace(3.55, 20.0, 40)]
    assert not fd._painted_body_cross([_mark(*pts)], ORIGIN, 0.0)


def test_right_side_marking_is_ignored():
    """右侧边线不是中心线，不参与压线判定（既有语义不变）。"""
    assert not fd._painted_body_cross([_straight(-1.0, -20.0, 20.0)],
                                      ORIGIN, 0.0)


def test_too_few_near_points_is_ignored():
    assert not fd._painted_body_cross([_mark((3.6, 0.2), (3.7, 0.3))],
                                      ORIGIN, 0.0)


def test_empty_markings_do_not_trigger():
    assert not fd._painted_body_cross([], ORIGIN, 0.0)
    assert not fd._painted_body_cross(None, ORIGIN, 0.0)


# --- 判据本身的单元语义 --------------------------------------------------

def test_nearest_seg_cos_is_one_for_along_travel():
    line = np.column_stack([np.linspace(0.0, 10.0, 20), np.zeros(20)])
    assert fd._nearest_seg_along_cos(line, (2.0, 0.5), (1.0, 0.0)) \
        == pytest.approx(1.0)


def test_nearest_seg_cos_is_zero_for_perpendicular():
    line = np.column_stack([np.zeros(20), np.linspace(0.0, 10.0, 20)])
    assert fd._nearest_seg_along_cos(line, (0.5, 2.0), (1.0, 0.0)) \
        == pytest.approx(0.0, abs=1e-9)


def test_nearest_seg_cos_follows_the_nearest_span_only():
    """最近段是锯齿段时，报锯齿段的角度——不是整条线的走向。"""
    fwd = np.array([1.0, 0.0])
    # 近端横向段 (fwd~3.5, left -0.1..+0.3)，远段沿路
    zig = [(3.55, -0.09), (3.55, 0.26)]
    far = [(x, 0.1) for x in np.linspace(5.0, 20.0, 10)]
    line = np.asarray(zig + far, float)
    cos = fd._nearest_seg_along_cos(line, (2.2, 0.9), fwd)
    assert cos < fd.PAINTED_SEG_ALONG_COS


def test_threshold_is_on_a_plateau_not_a_cliff():
    """0.3-0.7 都给出同一答案：阈值不是凑到临界点的值。"""
    cases = [_straight(0.5, -20.0, 20.0), _with_near_zigzag(0.13)]
    want = [True, False]
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
        got = []
        for mk in cases:
            p2 = np.zeros(2)
            fwd = np.array([1.0, 0.0])
            left = np.array([0.0, 1.0])
            corners = vehicle_body.footprint_corners(p2, 0.0)
            hit = False
            mw = np.asarray(mk.world, float)
            for corner in corners:
                clat, cov = vehicle_body.boundary_lateral(
                    float(corner[0]), float(corner[1]), mw, fwd)
                if cov and clat > 0.05 and \
                        fd._nearest_seg_along_cos(mw, corner, fwd) >= thr:
                    hit = True
                    break
            got.append(hit)
        assert got == want, f"thr={thr}"


def test_diagonal_crossing_still_triggers():
    """斜穿车身的线（与行驶方向约 45 度）仍须触发——判据只挡横切。"""
    # 45 度斜线穿过车身中心
    pts = [(t, 0.5 + t) for t in np.linspace(-20.0, 20.0, 60)]
    assert fd._painted_body_cross([_mark(*pts)], ORIGIN, 0.0)


@pytest.mark.parametrize("heading", [0.0, 0.7, math.pi / 2.0, math.pi,
                                     4.2])
def test_judgement_is_rotation_invariant(heading):
    """同一条"沿路且压线"的线，随车身一起转，结论必须不变。"""
    fwd = np.array([math.cos(heading), math.sin(heading)])
    lft = np.array([-fwd[1], fwd[0]])
    # 车体系下的线：left=+0.5 恒定，fwd 贯穿车身
    body_pts = [(f, 0.5) for f in np.linspace(-20.0, 20.0, 40)]
    world = np.asarray([f * fwd + lat * lft for f, lat in body_pts])
    assert fd._painted_body_cross([SimpleNamespace(world=world)],
                                  ORIGIN, heading), f"heading={heading}"


def test_no_existing_gate_was_loosened():
    """只加条件：被保护的阈值必须保持原值。"""
    assert fd.PAINTED_BODY_CROSS_CLAT == pytest.approx(0.05)
    assert fd.PAINTED_BODY_LEFT_MLAT == pytest.approx(0.1)
    assert fd.PAINTED_BODY_MIN_POINTS == 4
    assert fd.PAINTED_BODY_SEARCH_M == pytest.approx(25.0)


@pytest.mark.parametrize("offset", [-.55, 0., .55])
@pytest.mark.parametrize("backwards", [True, False])
def test_both_edges_and_centre_stripe_are_checked_in_either_point_order(offset, backwards):
    mark = _straight(offset, -20., 20.)
    if backwards:
        mark = _mark(*mark.world[::-1])
    assert fd._painted_body_cross([mark], ORIGIN, 0.)
