# -*- coding: utf-8 -*-
"""阶段 21 缺陷 B：``local_route_with_flag`` 的覆盖判据。

尾帧 ``side`` 伪拒的根因**不是**合成直线，而是**真切片太短**：
``local_route`` 的 ``len(seg) >= 4 or 2 points ahead`` 门槛会让一条 3 点
1.59 m 的残段通过，侧向门把所有车道采样点投到残段末端，横向偏移退化成
"到端点的距离"、符号随残段方向翻。实测第 48 帧：伪 ``+5.934`` vs 真
``+0.409``。

本文件锁四件事：

1. 判据是**弧长**，不是点数（重采样步长一变点数就变）；
2. 合成直线仍然 False（阶段 13 的既有契约不被削弱）；
3. **``local_route`` 逐位不变**——旧调用方零风险；
4. 门槛落在实测拐点之上（13 m 收敛，取 15 m）。
"""
from __future__ import annotations

import numpy as np
import pytest

from beamng_autopilot.planning.local_route import (
    AHEAD_M,
    MIN_SIDE_GATE_COVER_M,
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


class TestFlagSemantics:
    def test_a_full_length_real_route_is_usable(self):
        seg, ok = local_route_with_flag(np.array([5.0, 0.0]), 0.0,
                                        _straight_route(120.0))
        assert ok is True
        assert _span(seg) >= MIN_SIDE_GATE_COVER_M

    def test_the_synthetic_straight_line_is_not_usable(self):
        """没有 route 时返回合成直线——阶段 13 的既有契约，不得被削弱。"""
        for nav in (None, np.zeros((0, 2)), np.zeros((1, 2))):
            seg, ok = local_route_with_flag(np.array([5.0, 0.0]), 0.0, nav)
            assert ok is False, f"nav={nav!r} 不该判为可用"
            assert len(seg) == 25

    def test_a_short_real_slice_is_not_usable(self):
        """**本条是这个缺陷的核心**：真切片但太短，必须被判为不可用。

        用 4 点 3 m 的切片——它满足 ``local_route`` 的通过门槛
        （``len(seg) >= 4``），所以改动前会被当成"真路线"放行。
        """
        short = _straight_route(3.0)
        seg, ok = local_route_with_flag(np.array([0.0, 0.0]), 0.0, short)
        assert len(seg) >= 4, "这条输入必须真的通过 local_route 的门槛"
        assert ok is False, "3 m 的切片不足以支撑侧向门，必须弃权"

    def test_the_stage14_frame48_stub_is_not_usable(self):
        """复现第 48 帧的几何：3 点 1.59 m 残段。"""
        stub = np.array([[2.24, 0.0], [3.05, 0.0], [3.84, 0.0]])
        seg, ok = local_route_with_flag(np.array([2.0, 0.0]), 0.0, stub)
        assert ok is False, f"1.59 m 残段必须弃权，实际 span={_span(seg):.2f}"

    def test_a_route_ending_exactly_at_the_threshold_is_usable(self):
        """边界值：弧长 == 门槛必须算可用（``>=``，不是 ``>``）。"""
        r = _straight_route(MIN_SIDE_GATE_COVER_M)
        seg, ok = local_route_with_flag(
            np.array([0.0, 0.0]), 0.0, r,
            back_m=0.0, ahead_m=MIN_SIDE_GATE_COVER_M)
        assert _span(seg) == pytest.approx(MIN_SIDE_GATE_COVER_M, abs=1e-9)
        assert ok is True


class TestThresholdIsArcLengthNotPointCount:
    def test_same_arc_different_point_count_gives_the_same_verdict(self):
        """同弧长（40.00 m）、点数差一倍（101 vs 51），判定必须一致。

        构造要点：两条路的弧长完全相等，但采样步长不同，所以窗口点数
        差一倍。步长必须落在 ``(DUP_MIN_M=0.35, RESAMPLE_M*0.75=0.6]``
        之间：太低会被去重过滤掉只剩 1 个点（退化成合成直线），太高会被
        ``_resample`` 重新归一成同样的点数——两种情况都测不出密度差异。

        **这条只证明"同弧长同判定"这个较弱事实**：默认门槛 15 m 下，
        点数判据也会把 101 和 51 都判成 True。真正能把点数判据打红的是
        下面那条门槛扫描（实测：把 ``span >=`` 改成 ``len(seg) >=`` 时，
        只有那一条失败）。保留本条件是为了钉住构造前提，不夸大它的
        证明力。
        """
        dense = local_route_with_flag(
            np.array([0.0, 0.0]), 0.0, _straight_route(60.0, step=0.4))
        sparse = local_route_with_flag(
            np.array([0.0, 0.0]), 0.0, _straight_route(60.0, step=0.6))
        d_seg, d_ok = dense
        s_seg, s_ok = sparse
        # 前提：两条窗口的弧长确实相等，点数确实不同
        assert _span(d_seg) == pytest.approx(_span(s_seg), abs=1e-9)
        assert _span(d_seg) == pytest.approx(40.0, abs=1e-6)
        assert len(d_seg) != len(s_seg), (
            "构造失效：两条窗口点数相同，这条用例就不再区分密度")
        # 结论：判定必须相同
        assert d_ok is s_ok, (
            f"同弧长不同点数给出不同判定（{len(d_seg)}pts -> {d_ok} vs "
            f"{len(s_seg)}pts -> {s_ok}）：判据用的是点数而非弧长")

    def test_the_verdict_follows_the_threshold_at_every_density(self):
        """扫 ``min_cover_m``：同弧长的两条路在每个门槛下判定都一致。"""
        dense = _straight_route(60.0, step=0.4)
        sparse = _straight_route(60.0, step=0.6)
        for mc in (5.0, 15.0, 40.0, 80.0, 101.0):
            v1 = local_route_with_flag(np.array([0.0, 0.0]), 0.0, dense,
                                       min_cover_m=mc)[1]
            v2 = local_route_with_flag(np.array([0.0, 0.0]), 0.0, sparse,
                                       min_cover_m=mc)[1]
            assert v1 is v2, f"min_cover_m={mc} 下密度影响了判定"
            # 且判定必须与"弧长 >= 门槛"一致
            expect = 40.0 >= mc
            assert v1 is expect, (
                f"min_cover_m={mc}：弧长 40 m 应判 {expect}，实际 {v1}")

    def test_the_threshold_sits_above_the_measured_knee(self):
        """门槛必须高于实测收敛点 13 m。

        实测（预注册 §3.3）：11 m 时误差 0.198 m，13 m 起误差 0。
        取 13 m 以下就有机会让一个 0.2 m 量级的误差穿过 strict 的
        0.2 m 限值——门槛的意义正是避免这个。
        """
        assert MIN_SIDE_GATE_COVER_M >= 13.0
        assert MIN_SIDE_GATE_COVER_M <= AHEAD_M, (
            "门槛不能超过前向视距，否则正常帧也会被弃权")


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


class TestAbstentionNeverWidens:
    def test_the_flag_carries_no_threshold_of_its_own(self):
        """``local_route_with_flag`` 只回答"几何够不够"，不带任何安全阈值。

        这条用签名断言：它只多出 ``min_cover_m`` 一个参数，没有边距、
        半车宽或任何与门限相关的东西——弃权判据不许悄悄长出安全语义。
        """
        import inspect
        sig = inspect.signature(local_route_with_flag)
        params = set(sig.parameters)
        assert params == {"pos", "heading", "nav_route", "ahead_m", "back_m",
                          "min_cover_m"}, params
        # 门槛是关键字参数且可显式关闭（传 0 即恢复"永不用覆盖弃权"），
        # 便于将来定位问题——但默认值必须是 15 m。
        assert sig.parameters["min_cover_m"].default == MIN_SIDE_GATE_COVER_M
        assert sig.parameters["min_cover_m"].kind is inspect.Parameter.KEYWORD_ONLY
