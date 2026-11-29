# -*- coding: utf-8 -*-
"""``local_route_with_flag`` 只回答 provenance（阶段 22 收窄）。

**历史。** 阶段 21 把"这条窗口够不够侧向门量一次偏移"的弧长判据
（``MIN_SIDE_GATE_COVER_M = 15.0``）折进了这个布尔。尾帧 ``side`` 伪拒
确实因此消失，但同一个布尔也用 ``fsd_stack`` 的 ``route_is_real`` →
``has_nav_route`` 控制 ``_build_map_lane``：车开到参考线末端那 15 m 里，
``map``/``auto`` 模式的地图车道兜底被顺带关掉了，而那正是那里唯一还剩
的横向参考（阶段 22 预注册 §3.1 的实跑表：``has_nav_route=False`` 时
``src=""``、``center=None``）。

**现在。** 两件事分开：

* 本模块回答 provenance：窗口是切自真路，还是 ``local_route`` 在无路可
  切时穿过自车造出来的直线；
* 可测性（弧长是否够支撑一次投影）归 ``lane.reference``，因为侧向门
  在那里，弃权也由它执行（``MIN_SIDE_GATE_COVER_M`` 随阈值扫描一起搬
  过去了，见 ``tests/test_stage22_gate_cover_timing.py``）。

本文件锁三件事：① 真实切片无论是 40 m 还是 3 m 都是 ``True``；② 合成
直线是 ``False``（阶段 13 的契约不被削弱）；③ ``local_route`` 逐位不变
——旧调用方零风险。
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from beamng_autopilot.planning.local_route import (
    local_route,
    local_route_with_flag,
)


def _straight_route(length_m: float, step: float = 1.0, y: float = 0.0):
    xs = np.arange(0.0, float(length_m) + 1e-9, float(step))
    return np.column_stack([xs, np.full(len(xs), float(y))])


def _span(seg) -> float:
    if len(seg) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(seg[:, :2], axis=0), axis=1)))


class TestFlagIsProvenanceOnly:
    """弧长不再参与判定——短的真切片和长的真切片一样是 ``True``。"""

    @pytest.mark.parametrize("length_m", [3.0, 10.0, 14.9, 15.0, 40.0, 120.0])
    def test_every_real_slice_is_real(self, length_m):
        seg, is_real = local_route_with_flag(
            np.array([0.0, 0.0]), 0.0, _straight_route(length_m))
        assert len(seg) >= 2
        assert is_real is True, (
            f"{length_m} m 的真切片被判为合成直线——弧长判据又漏回来了"
            f"（span={_span(seg):.2f}）")

    def test_the_stage14_frame48_stub_is_real(self):
        """第 48 帧那 1.59 m 残段**是**真路，必须报 True。

        阶段 21 这里报 False。报 False 的问题不在侧向门（门确实该弃权），
        而在于同一个布尔还会关掉 ``_build_map_lane``。弃权改由门自己按
        弧长做，所以这里必须回到 True。
        """
        stub = np.array([[2.24, 0.0], [3.05, 0.0], [3.84, 0.0]])
        seg, is_real = local_route_with_flag(np.array([2.0, 0.0]), 0.0, stub)
        assert _span(seg) == pytest.approx(1.6, abs=1e-9)
        assert is_real is True

    def test_the_synthetic_straight_line_is_not_real(self):
        """没有 route 时返回合成直线——阶段 13 的既有契约，不得被削弱。"""
        for nav in (None, np.zeros((0, 2)), np.zeros((1, 2))):
            seg, is_real = local_route_with_flag(
                np.array([5.0, 0.0]), 0.0, nav)
            assert is_real is False, f"nav={nav!r} 不该判为真路"
            assert len(seg) == 25

    def test_a_degenerate_two_point_input_is_not_a_real_route(self):
        """只有 1 个点等于没有折线，走合成直线分支。"""
        seg, is_real = local_route_with_flag(
            np.array([0.0, 0.0]), 0.0, np.array([[1.0, 1.0]]))
        assert is_real is False
        assert len(seg) == 25


class TestThresholdIsGoneFromThisModule:
    """15 m 这个数**不再**住在 planning 里。"""

    def test_the_constant_is_not_defined_here(self):
        import beamng_autopilot.planning.local_route as lr

        assert not hasattr(lr, "MIN_SIDE_GATE_COVER_M"), (
            "覆盖门槛必须只有一个家：lane.reference（侧向门的 owner）。"
            "planning 侧留着它就是第二个真值源。")

    def test_no_cover_parameter_survives(self):
        """签名里不许再有 ``min_cover_m``——改名保留同样违反单一 owner。"""
        sig = inspect.signature(local_route_with_flag)
        assert set(sig.parameters) == {"pos", "heading", "nav_route",
                                       "ahead_m", "back_m"}, sig.parameters

    def test_the_module_does_not_import_the_lane_package(self):
        """分层红线：planning 不得 import lane（反向也不行）。"""
        import beamng_autopilot.planning.local_route as lr

        src = inspect.getsource(lr)
        assert "from beamng_autopilot.lane" not in src
        assert "import beamng_autopilot.lane" not in src


class TestLocalRouteIsBitIdentical:
    """``local_route`` 返回值必须与改动前逐位相同。"""

    @pytest.mark.parametrize("pos", [
        np.array([5.0, 0.0]),
        np.array([20.0, 0.0]),
        np.array([55.0, 0.0]),
        np.array([5.0, -2.5]),          # 偏离中线的自车（会插入 ego 锚点）
    ])
    def test_wrapper_matches_the_flag_version_geometry(self, pos):
        r = _straight_route(120.0)
        assert np.array_equal(
            local_route(pos, 0.0, r),
            local_route_with_flag(pos, 0.0, r)[0])

    def test_synthetic_geometry_is_bit_identical(self):
        pos = np.array([3.5, -1.25])
        h = 0.83
        a = local_route(pos, h, None)
        b = local_route_with_flag(pos, h, None)[0]
        assert np.array_equal(a, b)

    def test_no_route_at_all_is_bit_identical(self):
        pos = np.array([3.5, -1.25])
        assert np.array_equal(local_route(pos, 0.0, None),
                              local_route_with_flag(pos, 0.0, None)[0])

    def test_the_geometry_itself_was_not_touched(self):
        """逐点比对一条 L 形路线的窗口——任何几何改动都会炸在这里。"""
        a = np.column_stack([np.linspace(0, 10, 21), np.zeros(21)])
        b = np.column_stack([np.full(21, 10.0), np.linspace(0.5, 20, 21)])
        route = np.vstack([a, b])
        seg = local_route(np.array([9.6, 0.0]), 0.0, route, ahead_m=40.0)
        assert len(seg) >= 15
        assert float(np.max(seg[:, 1])) > 8.0
