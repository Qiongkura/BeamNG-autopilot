# -*- coding: utf-8 -*-
"""阶段 22 缺陷 D：provenance 与 measurability 是两个问题。

``route_is_real`` → ``has_nav_route`` 同时控制 ``_build_map_lane`` 与侧向
门。车开到参考线末端时那条残段**是**真路（该建地图车道）但**太短**（该
让门弃权）。阶段 21 用一个布尔表达两件事，于是在修好短残段伪拒的同时
把非 strict 模式的地图车道兜底一起关掉了。

实跑量化（10 m 真残段、无感知配对）：``has_nav_route=False`` 时
``map``/``auto``/``sensor`` 三模式均为 ``src=""``、``center=None``。

现在：provenance 留在 ``has_nav_route``，可测性下沉到侧向门
（``lane.reference.MIN_SIDE_GATE_COVER_M`` + ``_route_has_gate_cover``）。
"""
from __future__ import annotations

import ast
import inspect

import numpy as np
import pytest


def _route(length_m: float, step: float = 1.0):
    xs = np.arange(0.0, float(length_m) + 1e-9, float(step))
    return np.column_stack([xs, np.zeros_like(xs)])


def _lane_at(y: float, n: int = 31):
    from beamng_autopilot.lane import LaneFrame

    xs = np.linspace(0.0, 30.0, n)
    return LaneFrame(center=np.column_stack([xs, np.full(n, float(y))]),
                     left=None, right=None, width=3.6, confidence=0.8,
                     span_m=30.0, sources=("vision",), paired=True)


class TestMapLaneSurvivesAShortRealStub:
    """D-I / D-II：短残段**是**真路，地图车道必须照建。"""

    @pytest.mark.parametrize("mode", ["map", "auto", "sensor"])
    def test_a_ten_metre_real_stub_still_yields_a_map_lane(self, mode):
        from beamng_autopilot.lane import select_lane_reference

        ref = select_lane_reference(
            lane_frame=None, pos=np.zeros(3), heading=0.0,
            route_ref=_route(10.0), has_nav_route=True, lane_mode=mode)
        assert ref.src == "map", (
            f"mode={mode}：10 m 真残段丢掉了地图车道（src={ref.src!r}），"
            "说明覆盖判据又折进了 has_nav_route")
        assert ref.center is not None

    def test_the_synthetic_line_still_builds_no_map_lane(self):
        """provenance=False 时**不该**建地图车道——这条不许被放宽。"""
        from beamng_autopilot.lane import select_lane_reference

        ref = select_lane_reference(
            lane_frame=None, pos=np.zeros(3), heading=0.0,
            route_ref=_route(40.0), has_nav_route=False, lane_mode="map")
        assert ref.src == ""


class TestSideGateAbstainsOnShortCover:
    """D-III / D-IV：弧长 < 15 m 时门弃权，且不经 drive 层也生效。"""

    @pytest.mark.parametrize("length_m", [1.59, 3.0, 10.0, 14.9])
    def test_a_short_stub_abstains(self, length_m):
        from beamng_autopilot.lane import select_lane_reference

        ref = select_lane_reference(
            lane_frame=_lane_at(-1.8), pos=np.zeros(3), heading=0.0,
            route_ref=_route(length_m), has_nav_route=True,
            lane_mode="sensor", strict_sensor=True)
        assert ref.meta["lane_side_off_m"] is None, (
            f"{length_m} m 的残段不该量出横向偏移，实际 "
            f"{ref.meta['lane_side_off_m']}")
        assert ref.meta["lane_side_limit_m"] is None, "门没参与，限值也是 None"
        assert ref.meta.get("lane_reject_reason", "") != "side", (
            "短残段上的 side 拒绝是收尾阶段 21 的那条伪拒")
        assert ref.center is not None, "居中的车道不该被拒"

    def test_the_direct_verdict_also_abstains(self):
        """D-IV：绕过 ``fsd_stack``/``fsd_drive`` 直接判定也必须弃权。"""
        from beamng_autopilot.lane.reference import _lane_gate_verdict

        lane = _lane_at(-1.8)
        v = _lane_gate_verdict(
            lane_frame=lane, lane_ref=lane.center, route_ref=_route(10.0),
            pos=np.zeros(3), heading=0.0, lane_mode="sensor",
            strict_lane=True, has_nav_route=True)
        assert v["rejected"] is False and v["reason"] is None
        assert v["meta"]["lane_side_off_m"] is None
        assert v["meta"]["lane_side_limit_m"] is None

    def test_the_boundary_is_inclusive(self):
        """弧长 == 门槛必须算够（``>=``）。"""
        from beamng_autopilot.lane.reference import (
            MIN_SIDE_GATE_COVER_M, _lane_gate_verdict)

        lane = _lane_at(-1.8)
        v = _lane_gate_verdict(
            lane_frame=lane, lane_ref=lane.center,
            route_ref=_route(MIN_SIDE_GATE_COVER_M),
            pos=np.zeros(3), heading=0.0, lane_mode="sensor",
            strict_lane=True, has_nav_route=True)
        assert v["meta"]["lane_side_off_m"] is not None
        assert v["meta"]["lane_side_limit_m"] == pytest.approx(-0.2)


class TestTheGateStillBitesOnATooShortRouteDoesNotWiden:
    """D-VI / D-VII：正常的 40 m 路线上，门的行为一字不变。"""

    def test_a_normal_route_keeps_the_strict_limit(self):
        from beamng_autopilot.lane import select_lane_reference

        ref = select_lane_reference(
            lane_frame=_lane_at(-1.8), pos=np.zeros(3), heading=0.0,
            route_ref=_route(40.0), has_nav_route=True,
            lane_mode="sensor", strict_sensor=True)
        assert ref.meta["lane_side_off_m"] == pytest.approx(-1.8, abs=1e-6)
        assert ref.meta["lane_side_limit_m"] == pytest.approx(-0.2)

    def test_the_oncoming_lane_is_still_refused(self):
        """这条必须继续红：+0.16 是对向车道，任何改动都不许放行它。"""
        from beamng_autopilot.lane import select_lane_reference

        ref = select_lane_reference(
            lane_frame=_lane_at(+0.16), pos=np.zeros(3), heading=0.0,
            route_ref=_route(40.0), has_nav_route=True,
            lane_mode="sensor", strict_sensor=True)
        assert ref.meta["lane_reject_reason"] == "side"
        assert ref.meta["lane_side_off_m"] == pytest.approx(0.16, abs=1e-6)


class TestCoverThresholdHasOneHome:
    def test_it_lives_next_to_the_gate(self):
        from beamng_autopilot.lane import reference as ref_mod

        assert ref_mod.MIN_SIDE_GATE_COVER_M == pytest.approx(15.0)

    def test_it_sits_above_the_measured_knee(self):
        """实测 13 m 起误差归零（预注册 §3）。13 m 以下就可能让 0.2 m
        量级的误差穿过 strict 的 0.2 m 限值。"""
        from beamng_autopilot.lane.reference import MIN_SIDE_GATE_COVER_M

        assert MIN_SIDE_GATE_COVER_M >= 13.0

    def test_it_is_defined_locally_not_imported(self):
        """分层：这个常数必须在 ``lane`` 本地定义，不能从 ``planning`` 取。

        方向很重要——``lane`` 已经有三处**惰性** import ``planning``
        （``arbiter`` / ``geometry`` / ``local_route.map_lane_local``），
        那是既有且允许的方向；被钉住的红线只有反向：``planning`` 不得
        import ``lane``。所以这里查的不是"有没有 import planning"，而是
        这个阈值是不是**又**从 planning 借过来的第二个真值源。
        """
        import beamng_autopilot.lane.reference as ref_mod

        tree = ast.parse(inspect.getsource(ref_mod))
        # 找所有对 MIN_SIDE_GATE_COVER_M 的 import
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for a in node.names:
                    if a.name == "MIN_SIDE_GATE_COVER_M":
                        imported.append(f"{node.module}.{a.name}")
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.endswith("MIN_SIDE_GATE_COVER_M"):
                        imported.append(a.name)
        assert not imported, (
            f"阈值是从别处 import 来的，planning 侧又会有第二个真值源：{imported}")

    def test_planning_still_does_not_import_lane(self):
        """既有红线（``tests/test_planning.py`` 已钉）——本阶段不许破。"""
        import beamng_autopilot.planning.local_route as lr

        tree = ast.parse(inspect.getsource(lr))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("beamng_autopilot.lane"), (
                    f"planning 反向 import 了 lane：{node.module}")
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert not a.name.startswith("beamng_autopilot.lane")


class TestTheArcLengthHelper:
    """``_route_has_gate_cover`` 的边界行为。"""

    @staticmethod
    def _covers(route):
        from beamng_autopilot.lane.reference import _route_has_gate_cover

        return _route_has_gate_cover(route)

    def test_none_and_degenerate_are_not_covered(self):
        assert self._covers(None) is False
        assert self._covers(np.zeros((0, 2))) is False
        assert self._covers(np.array([[0.0, 0.0]])) is False

    def test_nan_span_is_not_covered(self):
        bad = np.array([[0.0, 0.0], [np.nan, 0.0], [20.0, 0.0]])
        assert self._covers(bad) is False

    def test_arc_length_not_displacement(self):
        """一条绕回起点的折线位移为 0，但弧长 50 m——必须算够。"""
        ring = np.array([[0.0, 0.0], [0.0, 50.0], [0.001, 0.0]])
        assert float(np.linalg.norm(ring[-1] - ring[0])) < 1e-2
        assert self._covers(ring) is True
