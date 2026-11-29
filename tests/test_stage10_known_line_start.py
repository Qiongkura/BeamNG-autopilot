# -*- coding: utf-8 -*-
"""阶段 10 回归：受控 known_line 场景的起点契约。

背景（``docs/T16_STAGE10_CLOSED_LOOP_FIRST_DRIVE_20261125.md``）：
Real→Sim 闭环首次跑通靠的是**给车一个两侧都有漆线的起点**
（`m5_controlled_scenes.py --scenes known_line`，白线左界 + 黄线右界），
**没有放宽任何安全门**。这组测试锁住两条契约：

1. **两侧漆线夹住自车 → 配对成立**（这是闭环能起步的前提）；
2. **单侧远场漆线 → 仍然拒绝**（阶段 9 §6.2 的停损结论不能因本次成功被松掉）。

第 2 条尤其重要：本次跑通很容易被误读成"配对门可以放松了"，这组测试把
"什么形状才算一条车道"钉死。
"""
from __future__ import annotations

import numpy as np
import pytest

from beamng_autopilot.lane.constants import (
    LANE_ONE_NEAR_FAR_START_MAX_M, LANE_PAIR_WIDTH_MIN_M, LANE_WIDTH_MAX_M,
)
from beamng_autopilot.lane.pairing import LaneFrame, pair_lane_markings
from beamng_autopilot.vision.lanes import LaneMarking


def _marking(lat: float, *, kind: str = "solid", lon0: float = 2.0,
             lon1: float = 20.0, n: int = 24,
             pos: tuple[float, float] = (10.0, 20.0)) -> LaneMarking:
    """A straight painted line at lateral ``lat`` (left = +)."""
    px, py = pos
    lon = np.linspace(lon0, lon1, n)
    world = np.column_stack([px + lon, py + np.full(n, lat)])
    return LaneMarking(world=world, pixels=world.copy(), color="white",
                       kind=kind, confidence=0.9)


# --- 契约 1：两侧漆线 -> 配对成立 ------------------------------------
def test_two_sided_paint_pairs_and_has_both_edges():
    """known_line 场景的形状：白左 +1.8、黄右 -1.8，车居中。

    这是闭环能起步的最小前提。``paired=True`` 且 left/right 都是**实测**
    边界（不是镜像推断）——严格放置要求这一点。
    """
    lane = pair_lane_markings(
        [_marking(+1.8), _marking(-1.8)], (10.0, 20.0), 0.0)
    assert lane is not None, "两侧漆线必须能配对"
    assert lane.paired is True, "两侧实测边界应判 paired"
    assert lane.left is not None and lane.right is not None, (
        "paired 帧必须两侧都是实测边界，不能是镜像")
    width = float(lane.width)
    assert 1.8 <= width <= 5.5, f"车道宽 {width:.2f} 超出合理区间"


def test_two_sided_paint_centre_sits_between_the_lines():
    """配对出的中心必须落在两条线的横向中点附近，不能偏到一侧。"""
    lane = pair_lane_markings(
        [_marking(+2.0), _marking(-2.0)], (10.0, 20.0), 0.0)
    assert lane is not None
    # 中心线第一点的横向偏移应接近 0（两侧对称）
    lat = float(lane.center[0][1] - 20.0)
    assert abs(lat) <= 0.5, f"对称车道的中点偏移 {lat:+.2f} m 过大"


def test_three_sided_junction_layout_pairs_nothing():
    """实车位姿下实测的 3 簇（-2.97 / -0.38 / +4.25）**不得配出一条合法车道**。

    实测结果（2026-11-25）：``lane=None``，拒绝原因是 ``width`` + ``center_max``。
    - ``-2.97`` 与 ``+4.25`` 相距 7.22 m，是道路两侧路缘，超过单车道上限；
    - ``-0.38`` 那条贴车太近，与任何一侧组合出的中心都不在合理位置。

    这是**正确**行为：这一点路上本来就没有车道分隔线（PNG 目视确认）。

    断言的是业务不变量而**不是**实现细节：将来配对算法若能从路缘布局里
    返回一个 ``paired=False`` 的降级单侧对象，那是进步，不该被这条测试拦住。
    被禁止的只有"判成 paired 的合法车道"——那等于跨路缘夹持。
    """
    dbg: dict = {}
    lane = pair_lane_markings(
        [_marking(-2.97), _marking(-0.38), _marking(+4.25)],
        (10.0, 20.0), 0.0, debug=dbg)
    assert not (lane is not None and lane.paired), (
        "3 簇路缘布局不得配出 paired 车道；若实现能配出，必须先证明它不是"
        "跨路缘夹持（阶段 10 §1.4 的 PNG 证据）")
    rejects = (dbg.get("pair_rejects") or {})
    assert rejects, f"拒绝必须留下原因，实得 {rejects}"


# --- 契约 2：单侧远场 -> 仍然拒绝 ------------------------------------
def test_single_side_far_paint_is_not_a_lane():
    """只有一侧漆线时不配对：缺失的那侧只能是镜像，不是实测边界。

    严格放置要求"至少一个硬边界 + 配对"，单侧镜像不构成证据
    （``fsd_drive.py`` 的释放门注释已写明这一点）。
    """
    lane = pair_lane_markings([_marking(-3.3)], (10.0, 20.0), 0.0)
    if lane is not None:
        assert lane.paired is False, (
            "单侧漆线不能判 paired —— 否则严格放置会拿镜像当硬边界")


def test_one_near_one_far_beyond_the_start_limit_is_rejected():
    """一侧近场、另一侧起点超过 ``LANE_ONE_NEAR_FAR_START_MAX_M`` -> 不算当前车道。

    这是本次实车失败的**真实原因**：右侧漆线 ``start_s=12.9 m`` > 8.0。
    fail-closed 在这里是正确的——那条"车道"在车头前方十几米才开始。
    """
    near = _marking(-3.34, lon0=2.0, lon1=18.0)      # 近场有
    far = _marking(+4.49, lon0=LANE_ONE_NEAR_FAR_START_MAX_M + 4.9,
                   lon1=34.0)                        # 起点 12.9 m
    dbg: dict = {}
    lane = pair_lane_markings([near, far], (10.0, 20.0), 0.0, debug=dbg)
    paired = bool(lane is not None and lane.paired)
    assert not paired, (
        "远端起点 12.9 m 的夹持不得判成当前车道（实车失败正是这一条）")
    rejects = (dbg.get("pair_rejects") or {})
    assert "one_near_far_start" in rejects or rejects, (
        f"应记录拒绝原因，实得 {rejects}")


def test_wide_corridor_edges_are_not_a_single_lane():
    """相距 7.83 m 的两条边是**道路两侧路缘**，不是一条车道。

    实车 PNG 目视证据（阶段 10 §1.4）：该路段只有路缘线，无车道分隔线。
    这类输入即使能配对，宽度也必须落在合理区间外而被拒。
    """
    left = _marking(+3.91)
    right = _marking(-3.92)
    lane = pair_lane_markings([left, right], (10.0, 20.0), 0.0)
    if lane is not None and lane.paired:
        # 若实现选择配对，宽度必须在单车道合理上限内，否则就是误判
        assert float(lane.width) <= 5.5, (
            f"7.83 m 的夹持被当成单车道（width={float(lane.width):.2f}）")


def test_lane_width_limits_are_unchanged():
    """本次跑通**没有**放宽任何宽度门。锁住常量，防止后续被顺手改掉。"""
    assert LANE_PAIR_WIDTH_MIN_M == 1.5
    assert LANE_WIDTH_MAX_M == 6.5
    assert LANE_ONE_NEAR_FAR_START_MAX_M == 8.0
