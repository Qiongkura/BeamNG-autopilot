# -*- coding: utf-8 -*-
"""阶段 23B：``SafetyVerdict`` 侧的 ``risk_debug`` / ``threat_closest_m`` 发布。

预注册 §2.5：诊断块「仅当 ``risk_n_braking > 0`` 时发布」。这条门不是
装饰——它决定了 40 s 实车的日志大小，也决定了 F-I…F-IV 的四张表能不能
只靠一次跑就填满。所以本文件钉三件事：

1. **门是精确的**：``n_braking == 0`` 时两个字段都是默认值，哪怕同时有
   ``RISK_ROADSIDE`` / ``RISK_UNKNOWN`` / ``RISK_HARD_COLLISION``；
   ``n_braking > 0`` 时两个都非空。
2. **不改变任何决策**：同一个 scene，``risk_kind`` / ``min_ttc_s`` /
   ``risk_closest_m`` / ``target_speed`` / ``level`` / ``reason`` 逐字段
   与关闭取证时相同（F-V 在 monitor 这一层的对应断言）。
3. **字段真的跟 verdict 走**：``threat_closest_m`` 必须是
   ``RISK_BRAKING`` 的距离，不是被路侧拉到 0.02 m 的那个。

变异：把 ``if risk.n_braking > 0:`` 去掉 → 第 1 组变红；
把 ``v.threat_closest_m = threat_closest_m(risk)`` 换成
``v.risk_closest_m`` → 第 3 组变红。
"""
from __future__ import annotations

import numpy as np
import pytest

from beamng_autopilot.obstacle_risk import (
    RISK_BRAKING,
    RISK_HARD_COLLISION,
    assess_obstacles,
)
from beamng_autopilot.safety_monitor import SafetyMonitor


def _straight(n: int = 31, length: float = 30.0) -> np.ndarray:
    xs = np.linspace(0.0, length, n)
    return np.column_stack([xs, np.zeros_like(xs)])


def _track(x, y, vx=0.0, vy=0.0, matches: int = 4, lost: int = 0,
           category: str = "object", track_id: int = 1):
    from types import SimpleNamespace
    return SimpleNamespace(x=float(x), y=float(y), vx=float(vx),
                           vy=float(vy), matches=int(matches),
                           lost=int(lost), category=category,
                           track_id=int(track_id))


def _scene(tracks=None):
    from beamng_autopilot.occupancy import OccupancyGrid
    from beamng_autopilot.perception_snapshot import PerceptionSnapshot
    from beamng_autopilot.planning import Scene
    path = _straight()
    scene = Scene(pos=np.array([0.0, 0.0]), heading=0.0,
                  grid=OccupancyGrid(60, 60, 0.5), route=path,
                  lane_ref=path)
    if tracks is not None:
        scene.perception_snapshot = PerceptionSnapshot(
            captured_at=0.0, tick_id=1, pos=np.array([0.0, 0.0]),
            heading=0.0, tracks=list(tracks))
    return scene


def _verdict(tracks, speed: float = 6.0):
    return SafetyMonitor(max_speed=8.0).evaluate(
        _scene(tracks), _straight(), ego_speed_mps=speed)


class TestThePublicationGateIsExact:
    """§2.5：「仅当 risk_n_braking > 0 时发布」。"""

    def test_no_perception_means_no_block(self):
        v = SafetyMonitor(max_speed=8.0).evaluate(
            _scene(), _straight(), ego_speed_mps=6.0)
        assert v.risk_n_braking == 0
        assert v.risk_debug is None
        assert v.threat_closest_m is None

    def test_roadside_only_means_no_block(self):
        """34-77 个路侧杂物是 xy6 的常态，它们绝不能触发诊断块。"""
        tracks = [_track(6.0, -5.0, track_id=1),
                  _track(9.0, 5.5, track_id=2),
                  _track(12.0, -6.5, track_id=3)]
        v = _verdict(tracks)
        assert v.risk_n_braking == 0, v.risk_debug
        assert v.risk_n_roadside > 0
        assert v.risk_debug is None
        assert v.threat_closest_m is None

    def test_unknown_only_means_no_block(self):
        """单帧未确认的走廊内噪点走 RISK_UNKNOWN，同样不发布。"""
        v = _verdict([_track(12.0, 0.1, matches=1)])
        assert v.risk_n_braking == 0
        assert v.risk_n_unknown > 0
        assert v.risk_debug is None

    def test_a_hard_collision_alone_does_not_open_the_block(self):
        """停止判据与「幽灵刹车取证」是两件事，门只看 braking。"""
        v = _verdict([_track(2.0, 0.0, matches=1)])
        assert v.risk_kind == RISK_HARD_COLLISION
        assert v.risk_stop is True
        assert v.risk_n_braking == 0
        assert v.risk_debug is None

    def test_braking_opens_the_block_with_a_row(self):
        v = _verdict([_track(12.0, 0.0, vx=-6.0)])
        assert v.risk_n_braking > 0
        assert isinstance(v.risk_debug, list) and v.risk_debug
        row = v.risk_debug[0]
        assert row["kind"] == RISK_BRAKING
        assert row["track_id"] == 1
        assert v.threat_closest_m == pytest.approx(
            row["gap"], abs=0.05)


class TestTheBlockNeverChangesADecision:
    """F-V at the monitor layer: same inputs, same decision fields."""

    @pytest.mark.parametrize("speed", [0.0, 4.0, 8.0])
    def test_the_decision_fields_are_identical_to_a_fresh_grade(self, speed):
        tracks = [_track(12.0, 0.0, vx=-6.0, track_id=1),
                  _track(6.0, -4.5, track_id=2),
                  _track(20.0, 0.2, matches=1, track_id=3)]
        v = _verdict(tracks, speed)
        # The block exists (that is the point of the test) ...
        assert v.risk_debug is not None
        # ... and every field that can steer or brake is exactly what the
        # risk model itself produced.  `assess_obstacles` is deterministic,
        # so re-running it here is the reference.
        ref = assess_obstacles(
            list(tracks), np.array([0.0, 0.0, 0.0]), 0.0, speed,
            corridor_half_m=1.6, path=_straight())
        assert v.risk_kind == ref.kind
        assert v.risk_n_braking == ref.n_braking
        assert v.risk_n_roadside == ref.n_roadside
        assert v.risk_n_unknown == ref.n_unknown
        assert v.risk_stop is bool(ref.stop)
        assert v.min_ttc_s == ref.min_ttc_s
        assert v.risk_closest_m == pytest.approx(ref.closest_m, abs=1e-9)

    def test_the_rows_are_pure_derivation(self):
        """同一 scene 连评两次，行内容相同（无隐藏状态）。"""
        tracks = [_track(12.0, 0.0, vx=-6.0)]
        a = _verdict(tracks).risk_debug
        b = _verdict(tracks).risk_debug
        assert a == b

    def test_a_far_roadside_object_cannot_become_the_threat(self):
        """F-IV：threat_closest_m 与 risk_closest_m 必须能分开。"""
        # A tree 2.0 m ahead, 2.6 m to the side: outside the 1.6 m corridor
        # so RISK_ROADSIDE, but it drags `closest_m` down to ~2 m.  The
        # in-lane closing vehicle at 14 m is the real threat.
        tracks = [_track(2.0, -2.6, matches=6, track_id=1),
                  _track(14.0, 0.1, vx=-6.0, matches=6, track_id=2)]
        v = _verdict(tracks)
        assert v.risk_n_braking > 0, v.risk_debug
        assert v.threat_closest_m is not None
        assert v.threat_closest_m >= 12.0, (
            f"威胁距离 {v.threat_closest_m!r} 被路侧污染")
        assert v.risk_closest_m < 3.0, (
            f"risk_closest_m 本应被路侧拉到 3 m 内，实测 "
            f"{v.risk_closest_m!r}")


class TestTheDiagnosticsDoNotLeakIntoIdentity:
    """``compare=False`` —— 取证不参与 verdict 的相等性。

    两个做出了**相同决策**的 verdict 就是同一个 verdict。若诊断行参与
    ``__eq__``，一个调用方（或一条测试）只因为诊断列表不同就会被告知
    「决策不同」，那正是 F-V 要禁止的语义泄漏。
    """

    def test_two_verdicts_with_different_debug_are_still_equal(self):
        import dataclasses as dc
        a = _verdict([_track(12.0, 0.0, vx=-6.0)])
        b = _verdict([_track(12.0, 0.0, vx=-6.0)])
        assert a == b
        # Force a difference in the diagnostics only.
        a.risk_debug = [{"track_id": 999, "kind": "fake"}]
        a.threat_closest_m = -1.0
        assert a == b, "risk_debug / threat_closest_m 泄漏进了 verdict 相等性"

    def test_the_fields_are_declared_compare_false(self):
        import dataclasses as dc
        from beamng_autopilot.safety_monitor import SafetyVerdict
        by_name = {f.name: f for f in dc.fields(SafetyVerdict)}
        for name in ("threat_closest_m", "risk_debug"):
            assert by_name[name].compare is False, name
            assert by_name[name].repr is False, name

    def test_repr_stays_short(self):
        """20 字段的行列表不该出现在 repr 里（日志噪音）。"""
        v = _verdict([_track(12.0, 0.0, vx=-6.0)])
        assert v.risk_debug, "本例本应产生诊断行"
        assert "risk_debug" not in repr(v)


class TestTheRowsCarryTheGradingEvidence:
    """F-I / F-II / F-III 的字段必须真的落地。"""

    def test_a_braking_row_exposes_the_branch_it_took(self):
        v = _verdict([_track(12.0, 0.0, vx=-6.0)])
        row = v.risk_debug[0]
        assert row["why"].startswith("closing, ttc"), row
        assert row["in_corridor"] == 1
        assert row["frames_seen"] == 4
        assert row["confirmed"] == 1
        assert row["lost"] == 0
        assert row["closing"] > 0.5
        assert row["ttc"] is not None and row["ttc"] < 3.0
        assert row["cap"] is not None
        assert row["contact_m"] > 0.0

    def test_a_lost_track_never_reaches_braking(self):
        """阶段 15 的证据链：``lost > 0`` ⟹ 未确认 ⟹ 到不了 RISK_BRAKING。

        实测确认（本测试就是那个探针）：
        ``lost=0`` → ``braking_obstacle / closing, ttc 1.00s``，
        ``lost=1`` 与 ``lost=2`` → ``unknown / unconfirmed (4 frame(s))``。
        所以「lost 轨迹不参与外推」有两个后果，取证都要看得到：
        ``predicted_intrusion=False``，以及**它不产生幽灵刹车**。
        这里断言整条链，而不是让测试在 ``n_braking == 0`` 时跳过——
        跳过会把「机制成立」误报成「没测到」。
        """
        v = _verdict([_track(12.0, 0.0, vx=-6.0, lost=2)])
        assert v.risk_n_braking == 0, v.risk_debug
        assert v.risk_n_unknown > 0
        # The same track observed this tick DOES brake - so the absence
        # above is caused by `lost`, not by the geometry.
        alive = _verdict([_track(12.0, 0.0, vx=-6.0, lost=0)])
        assert alive.risk_n_braking > 0
        assert alive.risk_debug[0]["predicted_intrusion"] == 1
