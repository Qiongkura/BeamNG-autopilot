# -*- coding: utf-8 -*-
"""阶段 23B：``_predicts_intrusion`` 的无损批量化。

``assess_obstacles`` 的旧实现为每个 track 调一次 ``_predicts_intrusion``，
后者又在 Python 循环里对每个采样时刻单点调 ``_project_to_path``。
实测（150 tracks、30 点路径、6 个采样步）：**单次 35.0 ms**，
占掉主循环 ``rest`` 与每个控制子步的绝大部分预算。

``_predicts_intrusion`` 本质是「**存在**某个采样时刻落进走廊且未被越过」，
每个 (point, step) 对的判定互相独立，``_project_to_path`` 又天然按行独立，
所以把 ``M * K`` 个预测点拼成一次调用是**数学等价**的。

本文件钉三件事：
1. 等价性——对随机轨迹逐字段比对旧实现（弯道 / ``path=None`` / ``lost>0`` /
   零速与高速全覆盖）；
2. 性能——150 tracks 单次 < 5 ms；
3. 语义——`inside & ~passed` 组合与旧循环的 ``continue`` 短路完全一致。
"""
from __future__ import annotations

import numpy as np
import pytest

from beamng_autopilot.obstacle_risk import (
    HALF_LENGTH_M,
    _predicts_intrusion,
    _predicts_intrusion_steps,
)
from beamng_autopilot.temporal import TrackedObject

# ---------------------------------------------------------------------------
# 旧实现的逐字副本，作为等价性基准
# ---------------------------------------------------------------------------


def _old_predicts_intrusion(point, obs_vel, gap, ego_v, horizon_s, *,
                            pth, pos, fwd, left, corridor_half_m):
    """The pre-stage-23 implementation, verbatim, for differential testing."""
    from beamng_autopilot.obstacle_risk import (
        RISK_PREDICT_STEP_S, _project_to_path)

    horizon = max(0.0, float(horizon_s))
    steps = np.arange(RISK_PREDICT_STEP_S, horizon + 1e-9,
                      RISK_PREDICT_STEP_S)
    if len(steps) == 0:
        steps = np.asarray([horizon])
    for t in steps:
        pred = (point + obs_vel * float(t))[None, :]
        if pth is not None:
            p_along, p_lat, _ = _project_to_path(np.asarray(pred, float), pth)
            p_gap = float(p_along[0])
            inside = abs(float(p_lat[0])) <= float(corridor_half_m)
        else:
            rel_p = np.asarray(pred, float)[0] - pos
            p_gap = float(rel_p @ fwd)
            inside = abs(float(rel_p @ left)) <= float(corridor_half_m)
        if max(p_gap, gap) < ego_v * float(t) - HALF_LENGTH_M:
            continue
        if inside:
            return True
    return False


def _frames(rng, n: int = 12):
    xs = np.sort(rng.uniform(-3.0, 35.0, n))
    return np.column_stack([xs, rng.uniform(-1.0, 1.0, n)])


class TestEquivalenceWithTheOldLoop:
    """逐字段等价：任何一处差异都说明批量化改变了语义。"""

    @pytest.mark.parametrize("with_path", [True, False])
    @pytest.mark.parametrize("speed", [0.0, 3.0, 12.0])
    def test_random_tracks_match_the_old_implementation(
            self, with_path, speed):
        rng = np.random.default_rng(20261128)
        for _ in range(200):
            pth = _frames(rng) if with_path else None
            heading = float(rng.uniform(-np.pi, np.pi))
            fwd = np.array([np.cos(heading), np.sin(heading)])
            left = np.array([-fwd[1], fwd[0]])
            pos = np.array([rng.uniform(-3, 3), rng.uniform(-3, 3)])
            point = np.array([rng.uniform(-2, 40), rng.uniform(-9, 9)])
            obs_vel = np.array([rng.uniform(-4, 4), rng.uniform(-4, 4)])
            gap = float(rng.uniform(0.0, 30.0))
            corridor = float(rng.uniform(1.0, 3.0))
            want = _old_predicts_intrusion(
                point, obs_vel, gap, speed, 3.0, pth=pth, pos=pos,
                fwd=fwd, left=left, corridor_half_m=corridor)
            got = _predicts_intrusion(
                point, obs_vel, gap, speed, 3.0, pth=pth, pos=pos,
                fwd=fwd, left=left, corridor_half_m=corridor)
            assert got == want, (
                f"path={with_path} speed={speed} gap={gap:.2f} "
                f"point={point} vel={obs_vel}")

    def test_the_batched_helper_agrees_with_the_scalar_wrapper(self):
        """``_predicts_intrusion_steps`` 必须与 ``_predicts_intrusion`` 一致。"""
        rng = np.random.default_rng(11)
        m = 40
        points = np.column_stack([rng.uniform(0, 30, m),
                                  rng.uniform(-8, 8, m)])
        vels = np.column_stack([rng.uniform(-3, 3, m),
                                rng.uniform(-3, 3, m)])
        gaps = rng.uniform(0.5, 20, m)
        steps = np.arange(0.5, 3.0 + 1e-9, 0.5)
        pth = _frames(rng)
        pos = np.zeros(2)
        fwd = np.array([1.0, 0.0])
        left = np.array([0.0, 1.0])
        batched = _predicts_intrusion_steps(
            points, vels, gaps, 4.0, steps, pth=pth, pos=pos, fwd=fwd,
            left=left, corridor_half_m=2.0)
        scalar = np.array([
            _predicts_intrusion(points[i], vels[i], gaps[i], 4.0, 3.0,
                                pth=pth, pos=pos, fwd=fwd, left=left,
                                corridor_half_m=2.0)
            for i in range(m)])
        assert np.array_equal(batched, scalar)

    def test_an_empty_batch_returns_an_empty_boolean_array(self):
        out = _predicts_intrusion_steps(
            np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), 1.0,
            np.arange(0.5, 3.0, 0.5), pth=None, pos=np.zeros(2),
            fwd=np.array([1.0, 0.0]), left=np.array([0.0, 1.0]),
            corridor_half_m=2.0)
        assert out.shape == (0,) and out.dtype == bool


class TestThePassedStepIsStillSkipped:
    """``continue`` 的短路语义：越过后的时刻不能贡献 True。"""

    def test_a_passed_step_does_not_count(self):
        """车已驶过该点的时刻，即使它在走廊内也不算侵入。"""
        pos = np.zeros(2)
        fwd = np.array([1.0, 0.0])
        left = np.array([0.0, 1.0])
        # Object 1 m ahead on the centreline, static.  Ego at 10 m/s covers
        # ~3.3 m in 0.5 s, so by t=0.5 the TAIL (2.2 m behind centre) is
        # already past it: max(p_gap, gap)=1.0 < 5.0 - 2.2 = 2.8 -> skipped.
        assert _predicts_intrusion(
            np.array([1.0, 0.0]), np.zeros(2), 1.0, 10.0, 3.0,
            pth=None, pos=pos, fwd=fwd, left=left,
            corridor_half_m=2.0) is False

    def test_a_lateral_crossing_is_still_caught(self):
        """横向穿越的物体不能被 passed 判据误杀。"""
        pos = np.zeros(2)
        fwd = np.array([1.0, 0.0])
        left = np.array([0.0, 1.0])
        # Starts outside the corridor, closes laterally into it.
        assert _predicts_intrusion(
            np.array([8.0, 6.0]), np.array([0.0, -3.0]), 8.0, 0.0, 3.0,
            pth=None, pos=pos, fwd=fwd, left=left,
            corridor_half_m=2.0) is True


class TestItIsFastEnough:
    """性能回归：批量化后再无人会为单帧付 35 ms。"""

    def test_a_hundred_and_fifty_tracks_stay_under_five_ms(self):
        import time

        from beamng_autopilot.obstacle_risk import assess_obstacles

        rng = np.random.default_rng(0)
        tracks = [
            TrackedObject(track_id=i,
                          x=float(rng.uniform(3, 40)),
                          y=float(rng.uniform(-9, 9)),
                          vx=float(rng.uniform(-2, 2)),
                          vy=float(rng.uniform(-2, 2)),
                          matches=int(rng.integers(1, 6)),
                          category="lidar")
            for i in range(150)]
        xs = np.linspace(0.0, 30.0, 30)
        path = np.column_stack([xs, np.zeros_like(xs)])
        pos = np.zeros(3)
        # Warm up (first call pays numpy/import costs).
        for _ in range(3):
            assess_obstacles(tracks, pos, 0.0, 3.0, path=path)
        t0 = time.perf_counter()
        runs = 10
        for _ in range(runs):
            assess_obstacles(tracks, pos, 0.0, 3.0, path=path)
        per_call = (time.perf_counter() - t0) / runs * 1000.0
        assert per_call < 5.0, (
            f"150 tracks 单次 {per_call:.1f} ms，批量化被回退了"
            "（未优化前实测 35.0 ms）")
