"""阶段 26：参考几何的两个结构缺陷（D1 / D2）与拒绝记账。

三个性质分开钉死，任何一个回退都必须让本文件变红：

1. ``constraints`` 的 ``lane_dev`` 分支**记账但不改判定**——代价与
   ``feasible`` 必须与记账前逐位相同。
2. ``limit_reference_slew`` 在保持分支返回的几何**按 ego 重锚**，
   但"是否保持"的判断一字不动；剪完不足 2 点时**释放保持**。
3. ``fsd_stack`` 的 ``lane_center`` 候选门槛是 3 点（与
   ``lane/reference.py`` 的 ``publishable_sensor`` 一致），2 点仍然不够。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from beamng_autopilot.occupancy import OccupancyGrid
from beamng_autopilot.planning import Constraints, Scene
from beamng_autopilot.planning.lateral_ref import (
    LANE_REF_RELEASE_MAX_M,
    LANE_REF_SLEW_HOLD_MAX_S,
    LANE_REF_SLEW_MAX_M,
    limit_reference_slew,
)
from beamng_autopilot.planning.trajectory import Candidate


# --------------------------------------------------------------------------
# V-26-1: lane_dev 记账不得改变判定
# --------------------------------------------------------------------------

def _grid(road=True):
    g = OccupancyGrid(60, 60, 0.5)
    if road:
        g.drivable[:] = 1
        g.observed[:] = 1
    return g


def _scene(lane_ref, *, offset_y=0.0):
    return Scene(pos=np.array([0.0, offset_y]), heading=0.0, grid=_grid(),
                 lane_ref=np.asarray(lane_ref, dtype=float),
                 strict_perception=True)


def _diverging(angle_deg=30.0, length_m=20.0, n=21):
    """A straight path leaving the lane reference at ``angle_deg``.

    A merely OFFSET parallel line does not exercise ``lane_dev``: its
    samples are all equidistant from the reference polyline, but the
    forward-progress gate fires first (``path[0]`` sits off the ego).
    A path that STARTS at the ego and diverges reaches ``align > 4.0``
    only once it has swung far enough - 30 deg at 20 m gives align 5.0.
    """
    t = np.linspace(0.0, length_m, n)
    a = math.radians(angle_deg)
    return np.column_stack([t * math.cos(a), t * math.sin(a)])


def test_lane_dev_branch_counts_a_rejection_without_touching_the_verdict():
    """``align > lane_dev_max_m`` 要记账，但 cost/feasible 必须原样。"""
    ref = np.column_stack([np.arange(21.0), np.zeros(21)])
    scene = _scene(ref)
    far = _diverging(30.0)                     # align 5.0 > 4.0
    cons = Constraints(w_collision=5.0, w_curvature=0.5, w_lane_align=1.0)
    cons.reject_counts = {}
    cost, ok = cons.score(scene, Candidate(path=far, meta={"kind": "arc"}))

    assert not ok, "偏 5 m 必须不可行"
    assert cons.reject_counts.get("lane_dev") == 1, "必须记一次 lane_dev"
    # 代价必须仍是真实罚分，不是 1e9（换成 self._reject 会变 1e9）
    assert cost < 1e8, f"记账不得把 cost 改成 1e9，实测 {cost}"


def test_lane_dev_accounting_keeps_the_exact_cost_value():
    """同一个候选，记账前后的 cost 必须逐位相同。"""
    ref = np.column_stack([np.arange(21.0), np.zeros(21)])
    scene = _scene(ref)
    far = _diverging(30.0)
    cons = Constraints(w_collision=5.0, w_curvature=0.5, w_lane_align=1.0)
    cons.reject_counts = {}
    cost, ok = cons.score(scene, Candidate(path=far, meta={"kind": "arc"}))

    from beamng_autopilot.planning.constraints import (
        _path_body_collision, cost_collision, cost_curvature, cost_lane_align,
    )

    align = cost_lane_align(scene, far)
    assert align > 4.0
    # cost = 5*col + 0.5*curv + 1*align + 0.01*shortfall (+ body term)
    _bbad, _btot, _bnear = _path_body_collision(scene, far)
    expected = (5.0 * cost_collision(scene, far, cons.collision_fraction_max)
                + 0.5 * cost_curvature(far)
                + 1.0 * align
                + 0.01 * cons._shortfall(far))
    if _btot and _bbad:
        expected += 5.0 * min(1.0, min(1.0, _bbad / max(1, _btot))
                              / cons.body_collision_full_frac)
    elif _btot and _bnear:
        expected += 0.5 * 5.0 * min(1.0, _bnear / max(1, _btot))
    assert cost == pytest.approx(expected, rel=0, abs=1e-9), \
        "lane_dev 记账改动了 cost"
    assert cons.reject_counts.get("lane_dev") == 1


def test_reject_counting_is_per_tick():
    """计数按 tick 重置：selector 每个 tick 清表。"""
    ref = np.column_stack([np.arange(21.0), np.zeros(21)])
    scene = _scene(ref)
    far = _diverging(30.0)
    cons = Constraints(w_collision=5.0, w_curvature=0.5, w_lane_align=1.0)
    cons.reject_counts = {}
    for _ in range(3):
        cons.score(scene, Candidate(path=far, meta={"kind": "arc"}))
    assert cons.reject_counts["lane_dev"] == 3
    cons.reject_counts = {}
    cons.score(scene, Candidate(path=far, meta={"kind": "arc"}))
    assert cons.reject_counts["lane_dev"] == 1


# --------------------------------------------------------------------------
# V-26-3: 保持参考按 ego 重锚
# --------------------------------------------------------------------------

def _straight_ref(start_x=0.0, n=11, step=1.5):
    return np.column_stack([start_x + step * np.arange(n), np.zeros(n)])


def test_held_reference_is_reanchored_at_the_ego():
    """旧参考首点在车身后 5 m：返回值必须从车（或车前方）开始。"""
    prev = _straight_ref(0.0)                 # 0 .. 15 m
    new = _straight_ref(0.0) + np.array([0.0, 3.0])   # 横向跳 3 m
    pos = np.array([5.0, 0.0])                # 车已前进 5 m
    out, hold_t = limit_reference_slew(
        prev, 1.0, new, 1.5, pos, 0.0)

    assert out is not None
    d0 = float(np.linalg.norm(np.asarray(out, dtype=float)[0, :2] - pos))
    assert d0 <= 2.0, f"重锚后首点必须 <= 2 m，实测 {d0:.3f}"
    # 判断本身没变：仍然处于保持中
    assert hold_t == pytest.approx(1.0)


def test_hold_decision_itself_is_unchanged():
    """跳跃判定与保持时长逻辑一字不动。

    超时之后「怎么交付」不再是一帧整体放行（阶段 37 改为每 tick 有界
    斜坡，见 ``test_lateral_ref_slew.py``），但**判定**本身必须一字不动：
    小跳变仍直接接受，大跳变仍开始保持，保持窗口内仍不放出新参考。
    """
    prev = _straight_ref(0.0)
    pos = np.array([0.0, 0.0])
    small = _straight_ref(0.0) + np.array([0.0, LANE_REF_SLEW_MAX_M * 0.5])
    out, hold_t = limit_reference_slew(prev, 0.0, small, 1.0, pos, 0.0)
    assert np.allclose(out, small) and hold_t == 0.0, "小跳变应直接接受"

    big = _straight_ref(0.0) + np.array([0.0, LANE_REF_SLEW_MAX_M * 2.0])
    out, hold_t = limit_reference_slew(prev, 0.0, big, 1.0, pos, 0.0)
    assert hold_t == pytest.approx(1.0), "大跳变应开始保持"

    # 窗口内：新参考完全不放出（判定与旧实现一致）
    out, hold_t = limit_reference_slew(
        prev, 1.0, big, 1.0 + LANE_REF_SLEW_HOLD_MAX_S * 0.5, pos, 0.0)
    assert hold_t == pytest.approx(1.0), "窗口内仍保持"
    assert not np.allclose(out, big), "窗口内不得放出新参考"

    # 超窗：接受，但每 tick 只走一个有界步长
    out, hold_t = limit_reference_slew(
        prev, 1.0, big, 1.0 + LANE_REF_SLEW_HOLD_MAX_S + 1.0, pos, 0.0)
    moved = float(np.linalg.norm(
        np.asarray(out, dtype=float)[0, :2]
        - np.asarray(prev, dtype=float)[0, :2]))
    assert moved == pytest.approx(LANE_REF_RELEASE_MAX_M, abs=1e-9), \
        "超窗后每 tick 只走一个有界步长"
    assert hold_t == pytest.approx(1.0), "斜坡未完成前保持时间戳仍在"


def test_hold_released_when_nothing_survives_the_trim():
    """剪完不足 2 点：释放保持，接受新参考（而不是发布一条点）。"""
    prev = np.array([[0.0, 0.0], [1.0, 0.0]])      # 只有 2 个点
    new = _straight_ref(10.0) + np.array([0.0, 5.0])
    pos = np.array([9.0, 0.0])                     # 车已越过 prev 全部顶点
    out, hold_t = limit_reference_slew(prev, 1.0, new, 1.2, pos, 0.0)
    assert hold_t == 0.0, "无法重锚时必须释放保持"
    assert np.allclose(out, new)


def test_reanchored_reference_passes_forward_progress():
    """重锚后 lane_center 不再被 no_forward_progress 判死。

    复现 s25 r1 i=24：旧首点在车身后 3.474 m，整条 20.31 m 参考失效。
    """
    from beamng_autopilot.planning.lateral_ref import _reanchor_at_ego

    ref = np.column_stack([np.arange(0.0, 21.0, 1.5), np.zeros(14)])
    pos = np.array([3.474, 0.0])
    heading = 0.0
    held = _reanchor_at_ego(ref, pos, heading)
    assert held is not None
    assert float(np.linalg.norm(held[0] - pos)) <= 2.0

    scene = Scene(pos=pos, heading=heading, grid=_grid(), lane_ref=held,
                  strict_perception=True)
    cons = Constraints(w_collision=5.0, w_curvature=0.5, w_lane_align=1.0)
    cons.reject_counts = {}
    cost, ok = cons.score(scene, Candidate(path=held,
                                           meta={"kind": "lane_center"}))
    assert ok, f"重锚后应可行，rejects={cons.reject_counts}"
    assert "no_forward_progress" not in cons.reject_counts


def test_stale_reference_without_reanchor_is_declined():
    """反例：不重锚时同一帧必须仍然不可行（钉住判据本身没被放松）。"""
    ref = np.column_stack([np.arange(0.0, 21.0, 1.5), np.zeros(14)])
    pos = np.array([3.474, 0.0])
    scene = Scene(pos=pos, heading=0.0, grid=_grid(), lane_ref=ref,
                  strict_perception=True)
    cons = Constraints(w_collision=5.0, w_curvature=0.5, w_lane_align=1.0)
    cons.reject_counts = {}
    _, ok = cons.score(scene, Candidate(path=ref, meta={"kind": "lane_center"}))
    assert not ok
    assert cons.reject_counts.get("no_forward_progress") == 1


# --------------------------------------------------------------------------
# V-26-2: lane_center 候选门槛 3 点
# --------------------------------------------------------------------------

def test_three_point_reference_is_a_lane_center_candidate():
    """``fsd_stack`` 的门槛必须是 3，与 ``publishable_sensor`` 一致。"""
    import inspect

    from beamng_autopilot import fsd_stack

    src = inspect.getsource(fsd_stack)
    marker = "if lane_center_ref is not None and len(lane_center_ref) >= "
    hits = [ln.strip() for ln in src.splitlines() if marker in ln]
    assert hits, "找不到 lane_center 候选门槛"
    assert all(">= 3:" in h for h in hits), f"门槛不是 3：{hits}"
    assert not any(">= 4:" in h for h in hits), "仍有 4 点门槛残留"
