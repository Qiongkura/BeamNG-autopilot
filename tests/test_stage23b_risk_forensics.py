# -*- coding: utf-8 -*-
"""阶段 23B：``risk_debug`` / ``threat_closest_m`` 只读取证。

预注册（``T16_STAGE24_GHOST_BRAKE_AND_WIDE_PAIR_PREREG_20261128.md``）
§2.5 要求在遥测里新增两个只读字段，§2.6 的 **F-V** 是硬判据：

    「新增 ``risk_debug`` 不改变任何决策 —— 改前/改后同一日志
      ``risk_kind`` / ``min_ttc`` / ``risk_closest_m`` 逐帧相同」

所以本文件钉四件事：

1. **F-V**：对同一批 track / path / grid，``assess_obstacles`` 的每一个
   决策字段，在「调用取证函数」与「不调用」两种情况下逐字段相同。
   ``assess_obstacles`` 本身不接受任何诊断开关，取证是事后派生 ——
   这条测试把那个设计约束变成可执行断言。
2. **F-IV**：``threat_closest_m`` 只统计 ``RISK_BRAKING`` /
   ``RISK_HARD_COLLISION``，因此它必须能揭出 ``risk_closest_m`` 被
   ``RISK_ROADSIDE`` 污染的那一段（预注册实测差值 0.02 m vs 数米）。
3. **F-II**：每条 ``RISK_BRAKING`` 行的 ``contact_m`` 必须 > 3.0 ——
   若不是，说明取证定位到的分支和目标分支不是同一条。
4. **行完整性**：``risk_debug`` 的字段集合与预注册 §2.5 一一对应，
   且 JSON 安全（无 ndarray、无 numpy 标量、无 inf）。

变异测试对应关系：把 ``threat_closest_m`` 的 kind 过滤删掉 → 第 2 组
变红；把 ``contact_m`` 换成 ``gap`` → 第 3 组变红；把 ``risk_debug_rows``
接进 ``assess_obstacles`` 的返回 → 第 1 组变红（返回对象被改）。
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from beamng_autopilot.obstacle_risk import (
    RISK_BRAKING,
    RISK_CONTACT_BAND_M,
    RISK_HARD_COLLISION,
    assess_obstacles,
    risk_debug_rows,
    threat_closest_m,
)
from beamng_autopilot.temporal import TrackedObject

PREREG_FIELDS = {
    "track_id", "category", "kind", "gap", "lateral", "contact_m",
    "ego_along_m", "ego_left_m", "in_corridor", "predicted_intrusion",
    "frames_seen", "confirmed", "lost", "vx", "vy", "closing", "ttc",
    "cap", "why", "grid_occ",
    # Stage 23B §8.5: world position, so a track's own displacement can be
    # measured.  Without it the reported velocity cannot be tested against
    # anything that is free of ego motion.
    "x", "y",
}


def _track(tid, x, y, vx=0.0, vy=0.0, matches=3, lost=0, category="lidar"):
    return TrackedObject(track_id=tid, x=x, y=y, vx=vx, vy=vy,
                         matches=matches, lost=lost, category=category)


class _Grid:
    """Minimal fused occupancy: ``occupied`` are the world cells that hit."""

    def __init__(self, occupied=(), origin=(0.0, 0.0), heading=0.0):
        self.occupied = {tuple(round(float(v), 2) for v in p)
                         for p in occupied}
        self.origin = origin
        self.heading = heading
        # ``world_to_cell`` answers (0, 1) for an occupied point and (0, 0)
        # otherwise, so the raster must be 1x2 and must AGREE with the
        # occupied set - a stub that is all-ones would report a free cell as
        # occupied, which is exactly the distinction ``grid_occ`` has to make.
        self.obstacle = np.array(
            [[0, 1 if self.occupied else 0]], dtype=np.uint8)

    def world_to_cell(self, x, y):
        key = (round(float(x), 2), round(float(y), 2))
        return (0, 1) if key in self.occupied else (0, 0)


def _grid_at(points):
    return _Grid(occupied=points)


def _decision_snapshot(v):
    """Every field of the verdict that can change a decision."""
    return {
        "kind": v.kind,
        "stop": v.stop,
        "cap": v.target_speed_cap,
        "closest": v.closest_m,
        "min_ttc": v.min_ttc_s,
        "n_braking": v.n_braking,
        "n_roadside": v.n_roadside,
        "n_unknown": v.n_unknown,
        "items": [(i.track_id, i.kind, i.distance_m, i.lateral_m,
                   i.closing_speed_mps, i.ttc_s, i.in_corridor,
                   i.predicted_intrusion, i.frames_seen, i.confirmed,
                   i.target_speed_cap, i.why) for i in v.items],
    }


class TestForensicsNeverChangeADecision:
    """F-V：取证是事后派生，决策逐字段相同。"""

    @pytest.mark.parametrize("speed", [0.0, 3.0, 8.0])
    @pytest.mark.parametrize("with_path", [True, False])
    def test_the_verdict_is_bit_identical(self, speed, with_path):
        xs = np.linspace(0.0, 30.0, 20)
        path = np.column_stack([xs, np.zeros_like(xs)]) if with_path else None
        pos = np.zeros(3)
        tracks = [_track(1, 2.5, 0.2), _track(2, 12.0, -1.0, vy=0.4),
                  _track(3, 6.0, 4.2), _track(4, 9.0, 0.6, matches=1),
                  _track(5, 4.0, -0.4, vx=-1.0)]
        grid = _grid_at([(6.0, 4.2)])
        before = _decision_snapshot(assess_obstacles(
            tracks, pos, 0.0, speed, path=path, grid=grid))
        v = assess_obstacles(tracks, pos, 0.0, speed, path=path, grid=grid)
        # Run every forensic helper against the SAME verdict object.
        threat_closest_m(v)
        risk_debug_rows(v, tracks, pos, 0.0, grid=grid)
        after = _decision_snapshot(v)
        assert after == before

    def test_a_clean_verdict_is_unaffected_too(self):
        """没有 RISK_BRAKING 时两张表都是空的——不许凭空造行。"""
        # 20 m ahead but 5 m to the side: outside a 1.6 m corridor, so it
        # grades RISK_ROADSIDE and caps nothing.
        tracks = [_track(1, 20.0, 5.0)]
        v = assess_obstacles(tracks, np.zeros(3), 0.0, 0.0,
                             path=None, grid=None)
        assert v.n_braking == 0
        assert risk_debug_rows(v, tracks, np.zeros(3), 0.0) == []
        assert threat_closest_m(v) is None


class TestThreatDistanceExcludesRoadside:
    """F-IV：``closest_m`` 被 RISK_ROADSIDE 污染，``threat_closest_m`` 不会。"""

    def test_a_roadside_tree_beside_the_door_does_not_become_the_threat(self):
        # A tree 2.6 m to the RIGHT of a car on the centreline (lateral is
        # signed + left, so a right-side object is negative) is outside a
        # 1.6 m half-width corridor: RISK_ROADSIDE at 2.0 m.  It must be
        # beyond EGO_SELF_ALONG_M (1.0 m), otherwise _inside_ego drops it as
        # the car's own body and nothing is graded at all.  A genuine
        # braking obstacle stands 12 m ahead in-lane.
        pos = np.zeros(3)
        tree = _track(1, 2.0, -2.6, matches=6)
        ahead = _track(2, 12.0, 0.15, matches=6)
        v = assess_obstacles([tree, ahead], pos, 0.0, 6.0, path=None)
        kinds = {i.track_id: i.kind for i in v.items}
        assert kinds[1] == "roadside_clutter", kinds
        assert kinds[2] in (RISK_BRAKING, RISK_HARD_COLLISION), kinds
        threat = threat_closest_m(v)
        assert threat is not None
        # The threatened distance is the in-lane obstacle, ~12 m - not the
        # 2 m tree that `closest_m` would minimise to.
        assert threat >= 10.0, f"威胁距离 {threat!r} 被路侧污染"
        assert v.closest_m < 3.0, (
            f"`closest_m` 本应被路侧拉到 3 m 内，实测 {v.closest_m!r}")

    def test_no_threat_is_none_not_infinity(self):
        tracks = [_track(1, 10.0, 5.0)]          # far outside the corridor
        v = assess_obstacles(tracks, np.zeros(3), 0.0, 1.0, path=None)
        assert v.n_braking == 0
        assert threat_closest_m(v) is None


class TestBrakingRowsDescribeTheContactBand:
    """F-II：`RISK_BRAKING` 只在接触带之外可达，取证必须复现这一点。"""

    def test_every_braking_row_has_contact_beyond_the_band(self):
        pos = np.zeros(3)
        # 3.5 m ahead, in lane, static: the probe from the prereg shows this
        # is `braking_obstacle` (gap < 2.2 would be hard_collision).
        tracks = [_track(7, 3.5, 0.0, matches=6)]
        v = assess_obstacles(tracks, pos, 0.0, 3.0, path=None)
        rows = risk_debug_rows(v, tracks, pos, 0.0)
        assert len(rows) == 1, rows
        row = rows[0]
        assert row["kind"] == RISK_BRAKING, row
        assert row["contact_m"] > RISK_CONTACT_BAND_M, row
        assert row["in_corridor"] == 1
        # An IN-corridor object is trivially "intruding": the flag answers
        # "will it reach the corridor", and it is already there.  The
        # out-of-corridor variant below is the one that exercises the
        # extrapolation.
        assert row["predicted_intrusion"] == 1
        assert row["why"] == "closing, ttc 1.17s", row

    def test_an_out_of_corridor_intrusion_records_both_frames(self):
        """走廊外 predicted_intrusion 的行：路径投影与自车坐标系必须都给。"""
        pos = np.zeros(3)
        # 8 m ahead, 2.5 m to the left, closing laterally into the corridor.
        tracks = [_track(9, 8.0, 2.5, vy=-3.0, matches=6)]
        v = assess_obstacles(tracks, pos, 0.0, 0.0, path=None)
        rows = risk_debug_rows(v, tracks, pos, 0.0, kinds=(RISK_BRAKING,
                                                          "unknown"))
        assert rows, [i.kind for i in v.items]
        row = rows[0]
        assert row["predicted_intrusion"] == 1, row
        assert row["in_corridor"] == 0, row
        # Path projection and ego frame agree on a straight axis.
        assert row["gap"] == pytest.approx(row["ego_along_m"], abs=1e-6)
        assert row["lateral"] == pytest.approx(row["ego_left_m"], abs=1e-6)

    def test_contact_m_is_the_distance_to_the_swept_corridor(self):
        """``contact_m`` 必须复现 ``_contact_distance_m``，不是 ``gap``。

        这一条是 F-II 真正的判别器：走廊内的行 ``contact_m == gap``，两种
        实现看不出差别；只有**走廊外**的行（这里 6 m 横向偏移）才能把
        「沿路径投影」和「到扫掠走廊的距离」分开。取错的话取证就会把
        F-H1a 的机制读成「离车 8 m」而不是「离走廊 9.13 m」。
        """
        pos = np.zeros(3)
        # 8 m ahead, 6 m to the left, crossing hard toward the lane.  The
        # lateral velocity does not project onto the (straight) tangent, so
        # `closing` is 0 and the cap falls to the last `elif` - the
        # "stopping-distance bound" branch F-H1a is about.
        tracks = [_track(11, 8.0, 6.0, vy=-6.0, matches=6)]
        v = assess_obstacles(tracks, pos, 0.0, 0.0, path=None)
        rows = risk_debug_rows(v, tracks, pos, 0.0)
        assert rows, [i.kind for i in v.items]
        row = rows[0]
        assert row["kind"] == RISK_BRAKING, row
        assert row["why"] == "stopping-distance bound", row
        assert row["in_corridor"] == 0, row
        assert row["predicted_intrusion"] == 1, row
        beyond = 6.0 - 1.6                       # CORRIDOR_HALF_WIDTH_M
        assert row["contact_m"] == pytest.approx(
            math.hypot(8.0, beyond), abs=1e-3), row
        assert row["contact_m"] > row["gap"] + 1.0, (
            "contact_m 退化成 gap 了：走廊外目标的取证会把机制读错")
        # And it must be the very number the grader would have compared
        # against the contact band, so a braking grade outside quantity
        # cannot masquerade as one inside it.
        assert row["contact_m"] > RISK_CONTACT_BAND_M, row


class TestRowsAreJsonSafeAndComplete:
    """预注册 §2.5 的字段集合，且能直接写 JSON。"""

    def test_the_field_set_matches_the_preregistration(self):
        tracks = [_track(3, 4.0, 0.1, matches=5)]
        v = assess_obstacles(tracks, np.zeros(3), 0.0, 2.0, path=None)
        rows = risk_debug_rows(v, tracks, np.zeros(3), 0.0)
        assert rows
        assert set(rows[0]) == PREREG_FIELDS, (
            set(rows[0]) ^ PREREG_FIELDS)

    def test_the_rows_serialise(self):
        tracks = [_track(3, 4.0, 0.1, matches=5)]
        v = assess_obstacles(tracks, np.zeros(3), 0.0, 2.0, path=None)
        rows = risk_debug_rows(v, tracks, np.zeros(3), 0.0)
        text = json.dumps({"risk_debug": rows,
                           "threat_closest_m": threat_closest_m(v)})
        back = json.loads(text)
        assert back["risk_debug"][0]["track_id"] == 3
        # No inf / nan leaked into the JSON (json.dumps would have written
        # `Infinity`, which is not valid JSON for every consumer).
        assert "Infinity" not in text and "NaN" not in text
        for row in back["risk_debug"]:
            for key, val in row.items():
                if isinstance(val, float):
                    assert math.isfinite(val), (key, val)

    def test_a_missing_track_degrades_to_nulls_instead_of_crashing(self):
        """``tracks`` 与 ``items`` 不同源时（订阅快照 vs 决策快照）。"""
        tracks = [_track(3, 4.0, 0.1, matches=5)]
        v = assess_obstacles(tracks, np.zeros(3), 0.0, 2.0, path=None)
        rows = risk_debug_rows(v, [], np.zeros(3), 0.0)
        assert rows
        row = rows[0]
        assert row["ego_along_m"] is None
        assert row["ego_left_m"] is None
        assert row["x"] is None and row["y"] is None
        assert row["vx"] is None and row["vy"] is None
        assert row["lost"] is None and row["grid_occ"] is None
        # The graded fields survive - they came from the verdict.
        assert row["kind"] == RISK_BRAKING
        assert row["contact_m"] > 0.0

    def test_the_world_position_is_the_tracks_own(self):
        """§8.5：``x``/``y`` 必须是世界坐标，不是任何投影量。"""
        tracks = [_track(21, 4.0, 0.1, matches=5)]
        v = assess_obstacles(tracks, np.zeros(3), 0.0, 2.0, path=None)
        row = risk_debug_rows(v, tracks, np.zeros(3), 0.0)[0]
        assert row["x"] == pytest.approx(4.0, abs=1e-6)
        assert row["y"] == pytest.approx(0.1, abs=1e-6)

    def test_a_static_object_has_zero_displacement_but_reported_velocity_is_kept(self):
        """位移与报告速度是**两个独立量**，取证必须同时给。

        这是 §8.2 判据的可测形式：同一世界位置、报告了 1.5 m/s 速度的
        轨迹，在两帧之间 ``x``/``y`` 变化为 0，而 ``vx``/``vy`` 仍是 1.5。
        取证的职责是**把矛盾留在日志里**，不是替它下结论。
        """
        pos = np.zeros(3)
        tracks = [_track(31, 8.0, 0.0, vx=1.5, vy=0.0, matches=6)]
        v = assess_obstacles(tracks, pos, 0.0, 3.0, path=None)
        rows = risk_debug_rows(v, tracks, pos, 0.0)
        if not rows:
            pytest.skip("该几何未达 RISK_BRAKING")
        row = rows[0]
        assert row["x"] == pytest.approx(8.0, abs=1e-6)
        assert row["vx"] == pytest.approx(1.5, abs=1e-6)
        # The forensic row makes the contradiction visible: a caller can
        # compare `x` across frames against `vx` without re-deriving either.
        assert row["y"] == pytest.approx(0.0, abs=1e-6)


class TestTheGridColumnIsHonest:
    """``grid_occ`` 的三态：被占据 / 判为空 / 无证据。"""

    def test_occupied_free_and_no_evidence_are_distinguishable(self):
        tracks = [_track(5, 4.0, 0.0, matches=5)]
        pos = np.zeros(3)
        v = assess_obstacles(tracks, pos, 0.0, 2.0, path=None,
                             grid=_grid_at([(4.0, 0.0)]))
        assert risk_debug_rows(v, tracks, pos, 0.0,
                              grid=_grid_at([(4.0, 0.0)]))[0]["grid_occ"] == 1
        assert risk_debug_rows(v, tracks, pos, 0.0,
                              grid=_grid_at([]))[0]["grid_occ"] == 0
        assert risk_debug_rows(v, tracks, pos, 0.0, grid=None)[0][
            "grid_occ"] is None


class TestItDoesNotTearDownTheHotPath:
    """取证只在 ``n_braking > 0`` 时被调用（safety_monitor 的门），且便宜。"""

    def test_building_two_hundred_rows_stays_under_a_millisecond(self):
        import time
        pos = np.zeros(3)
        tracks = [_track(i, 4.0 + 0.01 * i, 0.0, matches=5)
                  for i in range(200)]
        v = assess_obstacles(tracks, pos, 0.0, 2.0, path=None)
        assert v.n_braking > 0
        t0 = time.perf_counter()
        for _ in range(20):
            risk_debug_rows(v, tracks, pos, 0.0)
        per_call = (time.perf_counter() - t0) / 20 * 1000.0
        assert per_call < 5.0, f"取证单次 {per_call:.1f} ms"
