# -*- coding: utf-8 -*-
"""阶段 21 缺陷 A：T09 横向间隙必须在车体系近场量，且读本帧边界。

旧写法 ``median(lane_left[:, 1]) - pos[1]`` 是**世界 Y 的标量差**，只
在 ``heading == 0`` 时等于车体横向。三个独立错误：

* A1 取错轴       —— 世界 Y ≠ 车体横向；
* A2 取整条折线中位数 —— 含 20 m 外的远点，弯道上不是近场间隙；
* A3 读上一帧     —— ``out.lane_left`` 在 ``lateral_risk`` 之后才赋值。

每条都有独立用例，且都能被一次针对性变异打红（见 ``docs/`` 阶段 21 预注册
§5）。本文件**不 import 生产实现来做对照**：等价性用几何构造直接断言真值，
否则生产写错时两侧一起错。
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from beamng_autopilot.fsd_stack import LATERAL_RISK_NEAR_M, _body_lateral_m


def _boundary_in_body_frame(pos, heading, lateral_m, *, ahead0=0.0,
                            ahead1=20.0, n=41):
    """在车体系里构造一条 ``lateral_m`` 横向偏移的直线边界（世界坐标）。

    ``+lateral_m`` = 自车左手边。整条线随 ``heading`` 一起转到世界系，
    因此**同一物理场景**在任何航向下都得到同一条边界。
    """
    fwd = np.array([math.cos(heading), math.sin(heading)])
    lft = np.array([-fwd[1], fwd[0]])
    t = np.linspace(ahead0, ahead1, n)
    return (np.asarray(pos, dtype=float)[None, :]
            + t[:, None] * fwd[None, :]
            + float(lateral_m) * lft[None, :])


class TestRotationInvariance:
    """A1：四个航向下同一场景必须给出同一个间隙。"""

    HEADINGS_DEG = (0.0, 90.0, 168.45, 270.0)

    @pytest.mark.parametrize("lat", (1.8, -1.8, 0.0, 3.25))
    def test_same_scene_same_lateral_at_every_heading(self, lat):
        pos = np.array([1234.5, -678.25])          # 故意用大坐标，暴露平移耦合
        vals = []
        for deg in self.HEADINGS_DEG:
            h = math.radians(deg)
            bnd = _boundary_in_body_frame(pos, h, lat)
            vals.append(_body_lateral_m(bnd, pos, h))
        for v in vals:
            assert v == pytest.approx(lat, abs=1e-9), (
                f"航向 {self.HEADINGS_DEG} 下结果 {vals} 应恒为 {lat}")

    def test_the_old_world_y_formula_would_fail_this(self):
        """把旧式子的结果算出来，证明它不是旋转不变的。

        这条不测生产代码，而是把"为什么必须改成车体系"钉成可执行的事实：
        旧式子在 90°/270° 上直接把纵向 10 m（折线中位数）当成横向。
        """
        pos = np.array([0.0, 0.0])
        lat = 1.8
        for deg, expected_wrong in ((0.0, 1.8), (90.0, 10.0),
                                    (168.45, 0.239), (270.0, -10.0)):
            h = math.radians(deg)
            bnd = _boundary_in_body_frame(pos, h, lat)
            old = float(np.median(bnd[:, 1]) - pos[1])
            assert old == pytest.approx(expected_wrong, abs=1e-2), (
                f"旧式子 @{deg}° 应是 {expected_wrong}，实际 {old}")
            assert abs(old - lat) > 1e-3 or deg == 0.0

    def test_gap_is_unchanged_by_translating_the_whole_scene(self):
        """整体平移场景不得改变车体横向——世界坐标绝对值不该渗进来。"""
        h = math.radians(37.0)
        base = np.array([10.0, 20.0])
        b1 = _boundary_in_body_frame(base, h, 2.4)
        b2 = _boundary_in_body_frame(base + np.array([500.0, -900.0]), h, 2.4)
        v1 = _body_lateral_m(b1, base, h)
        v2 = _body_lateral_m(b2, base + np.array([500.0, -900.0]), h)
        assert v1 == pytest.approx(2.4, abs=1e-9)
        assert v2 == pytest.approx(2.4, abs=1e-9)


class TestNearFieldWindow:
    """A2：只量车头前方的近场，远处弯折不得把结果带走。"""

    def test_distant_points_do_not_move_the_result(self):
        """把 20 m 外的边界点整体横移 ±3 m，近场结果必须不变。"""
        h = math.radians(63.0)
        pos = np.array([0.0, 0.0])
        fwd = np.array([math.cos(h), math.sin(h)])
        lft = np.array([-fwd[1], fwd[0]])
        near = np.linspace(0.0, LATERAL_RISK_NEAR_M, 21)
        far = np.linspace(LATERAL_RISK_NEAR_M + 5.0, 200.0, 21)
        near_pts = pos[None, :] + near[:, None] * fwd[None, :] + 1.8 * lft[None, :]

        results = []
        for bend in (-3.0, 0.0, 3.0):
            far_pts = (pos[None, :] + far[:, None] * fwd[None, :]
                       + (1.8 + bend) * lft[None, :])
            bnd = np.vstack([near_pts, far_pts])
            results.append(_body_lateral_m(bnd, pos, h))
        assert results[0] == pytest.approx(1.8, abs=1e-9)
        assert results[1] == pytest.approx(1.8, abs=1e-9)
        assert results[2] == pytest.approx(1.8, abs=1e-9)

    def test_a_boundary_entirely_behind_the_car_is_unknown(self):
        """全在自车后面的边界测不出近场间隙，必须 UNKNOWN 而不是 0。"""
        h = 0.0
        pos = np.array([0.0, 0.0])
        bnd = _boundary_in_body_frame(pos, h, 1.8, ahead0=-20.0, ahead1=-1.0)
        assert _body_lateral_m(bnd, pos, h) is None

    def test_a_boundary_entirely_beyond_the_near_window_is_unknown(self):
        h = 0.0
        pos = np.array([0.0, 0.0])
        bnd = _boundary_in_body_frame(pos, h, 1.8,
                                      ahead0=LATERAL_RISK_NEAR_M + 5.0,
                                      ahead1=200.0)
        assert _body_lateral_m(bnd, pos, h) is None

    def test_one_point_is_not_enough(self):
        """少于 2 个近场点必须 UNKNOWN——单点没有中位数可言，不许外推。"""
        h = 0.0
        pos = np.array([0.0, 0.0])
        bnd = _boundary_in_body_frame(pos, h, 1.8, ahead0=5.0, ahead1=5.0, n=1)
        assert _body_lateral_m(bnd, pos, h) is None


class TestUnknownIsNeverZero:
    """A4：缺失/非法输入一律 None，绝不返回 0.0。

    ``signed_gap_m`` 对 ``None`` 说"缺边界"，对 ``0.0`` 说"贴着/越过边界"
    ——在安全语义上相反。
    """

    @pytest.mark.parametrize("bad", [
        None,
        np.zeros((0, 2)),
        np.zeros((1, 2)),
        np.array([[0.0, 0.0, 0.0]]),      # 只有一个点
        np.array([[np.nan, 0.0], [1.0, np.nan]]),
        np.array([[np.inf, 0.0], [1.0, np.inf]]),
        "not an array",
    ])
    def test_bad_boundaries_are_none_not_zero(self, bad):
        got = _body_lateral_m(bad, np.array([0.0, 0.0]), 0.0)
        assert got is None, f"{bad!r} 应返回 None，实际 {got!r}"


class TestReadsThisTicksBoundary:
    """A3：``lateral_risk`` 必须读本帧 ``lane_ref_out`` 的边界。

    静态检查而不是运行 ``tick``：``tick`` 需要完整的感知 stub，而这条缺陷
    的本质是**读错了变量名**（``out.lane_left`` vs ``lane_ref_out.left``），
    用源码断言最直接，也不会随 stub 变化而失效。

    逻辑侧已搬到 ``_publish_lateral_risk``（``tick`` 只留一行调用，见
    债务表的最长函数门），所以断言打在那个函数上。
    """

    @staticmethod
    def _body_without_docstring() -> str:
        """函数的**代码**（去掉 docstring），供"不许出现 X"类断言使用。

        直接用 ``getsource`` 会被 docstring 里为了解释缺陷而写下的
        ``out.lane_left`` 命中——那是文档，不是代码。
        """
        import ast
        import inspect
        import textwrap
        import beamng_autopilot.fsd_stack as mod

        src = textwrap.dedent(inspect.getsource(mod._publish_lateral_risk))
        tree = ast.parse(src)
        fn = tree.body[0]
        body = fn.body
        if (body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            body = body[1:]
        return "\n".join(ast.get_source_segment(src, n) or ""
                         for n in body)

    def test_lateral_risk_reads_lane_ref_out_not_the_published_output(self):
        body = self._body_without_docstring()
        assert "lane_ref_out.left" in body, (
            "T09 必须从本帧 lane_ref_out 取边界")
        assert "lane_ref_out.right" in body
        assert "out.lane_left" not in body, (
            "out.lane_left 在 lateral_risk 之后才赋值，读它是上一帧的几何")
        assert "out.lane_right" not in body

    def test_tick_delegates_instead_of_inlining_the_expression(self):
        """``tick`` 里不许再出现内联的世界 Y 表达式。

        旧的 ``np.median(...[:, 1]) - pos[1]`` 必须彻底消失；只允许通过
        ``_publish_lateral_risk`` 间接调用。这条防止有人"顺手"把它加回
        ``tick``（那里没有单测覆盖，加回去不会被上面那条抓到）。
        """
        import inspect
        import beamng_autopilot.fsd_stack as mod

        src = inspect.getsource(mod.FSDStack.tick)
        start = src.index("lateral_risk")
        block = src[max(0, start - 400):start + 400]
        assert "_publish_lateral_risk" in block, (
            "tick 必须委托 _publish_lateral_risk")
        assert "[:, 1])" not in block, (
            "tick 附近仍出现世界 Y 的 [:, 1] 取法")

    def test_the_call_happens_after_lane_left_is_published(self):
        """顺序：边界仍取本帧 ``lane_ref_out``，而 ``out.lane_left`` 的赋值
        在调用**之前**完成。

        阶段 21 这条断言是反过来的（"赋值必须在调用之后"），因为当时
        ``lateral_risk`` 真去读 ``out.lane_left``。阶段 22 把调用下移到
        证据写入之后，顺序自然地翻了过来：现在 ``out.lane_left`` 已经
        是本帧的值。**两种顺序下都不许读它**——A3 的正确性来自读
        ``lane_ref_out``，不来自碰巧谁先谁后。
        """
        import inspect
        import beamng_autopilot.fsd_stack as mod

        src = inspect.getsource(mod.FSDStack.tick)
        call_at = src.index("_publish_lateral_risk(")
        assign_at = src.index("out.lane_left = np.asarray")
        assert assign_at < call_at, (
            "发布块又被挪到 out.lane_left 赋值之前了——重新评估 A3 的前提")

    def test_both_orderings_would_still_read_lane_ref_out(self):
        """把两种顺序下的正确性问题一次说清。

        真正的不变量是**读哪个对象**，不是语句先后：
        ``_publish_lateral_risk`` 必须从 ``lane_ref_out`` 取边界，
        这样无论它被放在赋值之前还是之后，拿到的都是本帧几何。
        """
        body = TestReadsThisTicksBoundary._body_without_docstring()
        assert "lane_ref_out.left" in body
        assert "lane_ref_out.right" in body
        assert "out.lane_left" not in body
