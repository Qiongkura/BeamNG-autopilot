"""可行驶门必须区分「不在铺装上」与「BEV 预测为障碍」。

阶段 25 根因（`docs/T16_STAGE25_PREREG_20261129.md` §1）：

``_drivable_fraction`` 的 ``good`` 是

    good = drv[..] > 0
    if not ignore_obstacle:
        good = good & ~blocked      # obstacle 合取项

``blocked`` 来自 ``grid.obstacle``，而它在实车链上是
``fsd_stack.py:1802`` 的一行 **BEV 语义头预测**：

    grid.obstacle[:] = (out.bev >= 0.6)

于是"BEV 头在车道中心误报 → 整条车道被撤 → plan_blocked=no_perception_lane
→ fail-closed 刹停"。s24s9 三次停死的 101 个撤销帧**全部**由这一项触发。

这三个测试把语义钉死：

* 中心真的不在可行驶面上        -> 必须否决（``n_off_mask`` 项，保留）
* 中心在可行驶面上、只是被预测为障碍 -> 不得单独否决
* 诊断字段要能让复核者分清这两种

它们不碰任何阈值，也不改 ``DIVIDER_DRIVABLE_MIN_FRAC``：门仍然在，
只是 ``n_obstacle`` 从"否决条件"降级为"诊断证据"。
"""

from __future__ import annotations

import numpy as np

from beamng_autopilot.lane.reference import (
    LANE_PAVEMENT_GATE_NO_OCC,
    _drivable_fraction,
)
from beamng_autopilot.occupancy import OccupancyGrid

# 一条 9 点直中心线：ego 在原点朝 +x，中心线沿 y=0 从 x=1 到 x=9。
_CENTER = np.column_stack([np.linspace(1.0, 9.0, 9), np.zeros(9)])


def _gate(center, grid, detail=None):
    """按生产路径调用铺装门：开关状态来自 ``LANE_PAVEMENT_GATE_NO_OCC``。

    测试直接调 ``_drivable_fraction`` 时必须显式传这个参数——它自己的默认
    值是 ``False``（保守），生产里两个调用点都传模块常量。若测试不传，
    测的就不是生产行为。
    """
    return _drivable_fraction(
        center, grid, detail=detail,
        ignore_obstacle=LANE_PAVEMENT_GATE_NO_OCC)


def _grid(*, drivable=True, observed=True, obstacle=False):
    """60x60 @ 0.5 m 的栅格，三个层面各自可切。"""
    g = OccupancyGrid(n_rows=60, n_cols=60, res=0.5)
    if drivable:
        g.drivable[:, :] = 1.0
    if observed:
        g.observed[:, :] = 1.0
    if obstacle:
        for x, y in _CENTER:
            cell = g.world_to_cell(float(x), float(y))
            if cell is not None:
                g.obstacle[int(cell[0]), int(cell[1])] = 1
    return g


def test_an_on_pavement_centre_is_not_vetoed_by_a_bev_prediction():
    """r2 i=8 的形态：7 个采样点全在可行驶面上，也全被预测为障碍。

    这条中心线**没有**任何一处真的离开铺装（``n_off_mask == 0``），
    所以障碍预测不构成撤销理由。修复前这里是 0.0。
    """
    grid = _grid(obstacle=True)
    detail: dict = {}
    frac, n = _gate(_CENTER, grid, detail=detail)

    assert n == len(_CENTER)
    assert detail["n_off_mask"] == 0, "这条中心线全部落在可行驶面上"
    assert detail["n_obstacle"] == n, "障碍预测确实标满了整条线"
    assert frac == 1.0, f"可行驶但被预测为障碍不得撤销（frac={frac}）"


def test_a_centre_off_the_pavement_is_still_vetoed():
    """反向约束：中心真的离开铺装时必须否决。

    把可行驶掩码挖掉中心线周围一条带，障碍层这时不重要——``n_off_mask``
    自己就能否决。这条测试防止修复退化成"把门删掉换取通过"。
    """
    grid = _grid(obstacle=False)
    for x, y in _CENTER:
        cell = grid.world_to_cell(float(x), float(y))
        if cell is not None:
            grid.drivable[int(cell[0]), int(cell[1])] = 0.0
    detail: dict = {}
    frac, n = _gate(_CENTER, grid, detail=detail)

    assert n == len(_CENTER)
    assert detail["n_off_mask"] == n, "每一个采样点都不在可行驶面上"
    assert frac == 0.0, f"离开铺装必须否决（frac={frac}）"


def test_the_obstacle_count_stays_visible_in_the_diagnostics():
    """障碍仍然要能被复核，只是不再单独否决。

    诊断字段不许因为"不再否决"就把证据也一起丢掉——否则下一次出问题
    时又只能看到 frac，看不出是 BEV 预测在说话。
    """
    grid = _grid(obstacle=True)
    detail: dict = {}
    _gate(_CENTER, grid, detail=detail)

    assert detail["n_obstacle"] == len(_CENTER)
    # veto 标志必须如实报告"这一帧的 obstacle 没有参与否决"
    assert detail["obstacle_veto"] is False


def test_an_unobserved_centre_still_abstains():
    """观测层为空时照旧弃权（``seen < 3``），不因为改了合取项就放行。

    这是「没有证据」与「证据说不行」的区别——前者必须弃权，不能当成
    "可行驶"。
    """
    grid = _grid(observed=False)
    grid.observed[:] = 0
    detail: dict = {}
    frac, n = _gate(_CENTER, grid, detail=detail)

    assert n < 3
    assert frac == 0.0


# ---------------------------------------------------------------------------
# V-25-2 漏项 A：铺装门放行 ≠ 障碍安全被放松（下游必须仍然惩罚穿障路径）
# ---------------------------------------------------------------------------

def _scene_with_obstacle_at(offset_m: float | None, *, drivable=True):
    """直路 + 车身右边缘上的障碍带；``None`` 表示无障碍对照。"""
    from beamng_autopilot.planning import Scene

    grid = _grid()
    if not drivable:
        grid.drivable[:, :] = 0.0
    if offset_m is not None:
        for x in np.arange(5.0, 16.0, 0.25):
            cell = grid.world_to_cell(float(x), float(offset_m))
            if cell is not None:
                grid.obstacle[int(cell[0]), int(cell[1])] = 1
    return Scene(pos=np.array([0.0, 0.0, 0.0]), heading=0.0, grid=grid,
                 route=None, lane_ref=None, strict_perception=False)


def test_the_planner_still_punishes_a_path_through_an_obstacle():
    """铺装门不管障碍，绝不等于障碍安全被放松。

    这条是 V-25-2 的端到端反例：即使车道参考被铺装门放行（中心在可行驶
    面上），``Constraints`` 仍然按车体扫掠给穿障路径记惩罚。两个层的职责
    分工必须是"车道参考回答路在哪里、规划回答能不能走"。
    """
    from types import SimpleNamespace

    from beamng_autopilot.planning.constraints import (
        Constraints,
        _path_body_collision,
    )

    path = np.column_stack([np.linspace(0.0, 20.0, 41), np.zeros(41)])
    cand = SimpleNamespace(path=path, meta={"kind": "lane_center"})
    weights = dict(w_lane_align=0.0, w_curvature=0.0, w_progress=0.0,
                   w_collision=5.0)

    blocked = _scene_with_obstacle_at(0.90)      # 障碍压在车身右边缘
    clear = _scene_with_obstacle_at(None)

    bad, total, _near = _path_body_collision(blocked, path)
    assert total > 0 and bad > 0, "车体确实扫到了障碍"

    cost_blocked, feas_blocked = Constraints(**weights).score(blocked, cand)
    cost_clear, feas_clear = Constraints(**weights).score(clear, cand)

    assert feas_blocked and feas_clear, "两层都是软代价，不在这里硬拒"
    assert cost_clear == 0.0, "干净路径不该有碰撞代价"
    assert cost_blocked > cost_clear, (
        f"穿障路径必须比干净路径更贵（blocked={cost_blocked}, "
        f"clear={cost_clear}）")


def test_the_pavement_gate_does_not_answer_the_obstacle_question():
    """同一帧：铺装门说"中心在铺装上"，扫掠检查说"车会撞"。

    两条结论可以同时为真——这正是分工。若哪天铺装门又开始因障碍撤销
    车道，这条测试不会失败（它测的是两层的独立性），但 V-25-1 的
    ``test_an_on_pavement_centre_is_not_vetoed_by_a_bev_prediction``
    会失败。
    """
    from beamng_autopilot.planning.constraints import _path_body_collision

    center = np.column_stack([np.linspace(1.0, 9.0, 9), np.zeros(9)])
    grid = _grid(obstacle=True)              # 障碍正好压在中心线上
    detail: dict = {}
    frac, n = _gate(center, grid, detail=detail)

    assert frac == 1.0 and detail["n_off_mask"] == 0, "中心确实在铺装上"

    path = np.column_stack([np.linspace(0.0, 20.0, 41), np.zeros(41)])
    scene = _scene_with_obstacle_at(0.90)
    bad, total, _ = _path_body_collision(scene, path)
    assert bad > 0, "同一路线上的扫掠检查仍然报告会撞"


# ---------------------------------------------------------------------------
# V-25-3：推断车道（paired=True + inferred=True）必须能走单侧降级
# ---------------------------------------------------------------------------

def _inferred_frame(*, confidence=0.83, kind="solid", sources=("vision",)):
    """一条只看到左侧实线、右侧按车道宽先验镜像的推断车道。"""
    from beamng_autopilot.lane.pairing import LaneFrame

    center = np.column_stack([np.linspace(1.0, 10.0, 10), np.zeros(10)])
    left = np.column_stack([np.linspace(1.0, 10.0, 10), np.full(10, 1.75)])
    return LaneFrame(center=center, left=left, right=None, width=3.5,
                     confidence=confidence, span_m=26.33, sources=sources,
                     paired=True, inferred=True,
                     left_kind=kind, right_kind=None)


def test_an_inferred_lane_is_not_treated_as_a_two_sided_measurement():
    """``paired=True`` 不等于双侧实测——这是死锁的源头。"""
    frame = _inferred_frame()
    assert frame.paired is True
    assert frame.inferred is True
    assert frame.two_sided_measured is False


def test_an_inferred_lane_can_fall_back_to_the_single_edge_path():
    """推断车道被合法拒绝后，必须还能走单侧降级拿到 sensor。"""
    from beamng_autopilot.lane.reference import (
        _seed_sensor_lane,
        _trusted_single_paint,
    )

    frame = _inferred_frame()
    paired, center, _left, _right, _width = _seed_sensor_lane(frame)

    # _seed_sensor_lane 保持原语义（paired 仍是 True），不改它免得误伤
    # 10+ 个下游消费点；单侧降级在这里按双侧实测重新判。
    assert paired is True
    assert _trusted_single_paint(frame, center, sensor_paired=paired) is True


def test_a_real_two_sided_lane_never_takes_the_single_edge_path():
    """真双侧实测的车道有自己的路径，不得被单边降级接管。"""
    from beamng_autopilot.lane.pairing import LaneFrame
    from beamng_autopilot.lane.reference import (
        _seed_sensor_lane,
        _trusted_single_paint,
    )

    center = np.column_stack([np.linspace(1.0, 10.0, 10), np.zeros(10)])
    left = np.column_stack([np.linspace(1.0, 10.0, 10), np.full(10, 1.75)])
    right = np.column_stack([np.linspace(1.0, 10.0, 10), np.full(10, -1.75)])
    frame = LaneFrame(center=center, left=left, right=right, width=3.5,
                      confidence=0.9, span_m=20.0, sources=("vision",),
                      paired=True, inferred=False,
                      left_kind="solid", right_kind="solid")

    assert frame.two_sided_measured is True
    paired, c, _l, _r, _w = _seed_sensor_lane(frame)
    assert _trusted_single_paint(frame, c, sensor_paired=paired) is False


def test_an_inferred_lane_below_the_confidence_floor_is_still_refused():
    """降级不是无条件放行：低于置信门槛仍然拒绝。"""
    from beamng_autopilot.lane.reference import (
        _seed_sensor_lane,
        _trusted_single_paint,
    )

    frame = _inferred_frame(confidence=0.20)
    paired, center, _l, _r, _w = _seed_sensor_lane(frame)
    assert _trusted_single_paint(frame, center, sensor_paired=paired) is False


def test_a_non_vision_inferred_lane_is_still_refused():
    """LiDAR 单边推不出车道——只放宽 vision 这一条，不放宽来源。"""
    from beamng_autopilot.lane.reference import (
        _seed_sensor_lane,
        _trusted_single_paint,
    )

    frame = _inferred_frame(sources=("lidar",))
    paired, center, _l, _r, _w = _seed_sensor_lane(frame)
    assert _trusted_single_paint(frame, center, sensor_paired=paired) is False


def test_duplicate_lane_vertices_are_one_vote_and_distant_cells_do_not_change_a_rejection():
    g = _grid(observed=False)
    g.observed[:] = g.drivable[:] = 0.
    pts = np.array([[.1, 0.], [.13, 0.], [.16, 0.], [5., 0.], [10., 0.]])
    cell = g.world_to_cell(.1, 0.)
    g.observed[cell] = g.drivable[cell] = 1.
    detail = {}
    assert _drivable_fraction(pts, g, detail=detail)[1] == 1
    assert detail["n_drivable"] == 1 and detail["n_unobserved"] == 2
    g.observed[:] = 1.
    g.drivable[:] = 0.
    for remote in (0., 1.):
        g.drivable[0, 0] = remote
        assert _drivable_fraction(pts, g, detail=detail) == (0., 3)
        assert detail["n_off_mask"] == 3
