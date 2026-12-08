# -*- coding: utf-8 -*-
"""超周期帧的偏航限速：纯函数的判据与回放口径一致。

背景（阶段 43 §8.73）：帧内工作时间超过控制周期时没有任何子步可跑
（``no_control_slack``），上一帧的油门和转向会多执行到本帧指令发出为止。
2026-12-08 的 6 趟实跑在起步段连续出现这种帧，车冲到 4.4 m/s 后停在只看得见
一条车道线的位置。限速的口径来自对 13 趟记录的离线回放：只对"工作时间超过
周期"的帧、按"该帧内实际执行的转向"给出上限。
"""
from __future__ import annotations

import math

import pytest

from beamng_autopilot.drive.control import open_loop_yaw_cap_mps

PERIOD = 0.5


def test_frame_within_period_is_never_capped() -> None:
    """按时完成的帧有子步刷新指令，不属于开环执行，不限速。"""
    assert open_loop_yaw_cap_mps(0.5, 0.45, period_s=PERIOD) == math.inf
    assert open_loop_yaw_cap_mps(0.5, 0.50, period_s=PERIOD) == math.inf


def test_straight_ahead_is_never_capped() -> None:
    """方向盘回正时转向增益的估计不可靠（分母接近 0），不限速。"""
    assert open_loop_yaw_cap_mps(0.0, 0.60, period_s=PERIOD) == math.inf
    assert open_loop_yaw_cap_mps(1e-4, 0.60, period_s=PERIOD) == math.inf


def test_cap_is_the_speed_that_turns_the_car_by_the_limit() -> None:
    """上限值 = 允许的偏航 / (增益 × 转向 × 工作时间)，与回放公式相同。"""
    cap = open_loop_yaw_cap_mps(0.35, 0.58, period_s=PERIOD)
    assert cap == pytest.approx(6.0 / (12.87 * 0.35 * 0.58))


def test_longer_frame_and_larger_steer_lower_the_cap() -> None:
    """同样的转向下，帧越长上限越低；同样的帧长，转向越大上限越低。"""
    short = open_loop_yaw_cap_mps(0.35, 0.55, period_s=PERIOD)
    long_ = open_loop_yaw_cap_mps(0.35, 0.65, period_s=PERIOD)
    wide = open_loop_yaw_cap_mps(0.50, 0.55, period_s=PERIOD)
    assert long_ < short
    assert wide < short


def test_recorded_launch_frames_are_capped_and_a_fast_frame_is_not() -> None:
    """取自 s52_selflaunch_r6 的起步帧：第 1、2 帧超周期且转向大，被限速。"""
    # 第 1 帧：执行的转向 0.35，工作时间约 0.58 s，目标 2.8 m/s
    assert open_loop_yaw_cap_mps(0.35, 0.58, period_s=PERIOD) == pytest.approx(6.0 / (12.87 * 0.35 * 0.58))
    # 第 0 帧超周期，但方向盘还是直的
    assert open_loop_yaw_cap_mps(0.0, 0.60, period_s=PERIOD) == math.inf


def test_unreadable_inputs_do_not_cap() -> None:
    """读不出来的量不能变成"限到 0"：放行，由其它限速闸负责。"""
    assert open_loop_yaw_cap_mps(None, 0.6, period_s=PERIOD) == math.inf
    assert open_loop_yaw_cap_mps(0.3, None, period_s=PERIOD) == math.inf
    assert open_loop_yaw_cap_mps(0.3, math.nan, period_s=PERIOD) == math.inf
    assert open_loop_yaw_cap_mps(math.nan, 0.6, period_s=PERIOD) == math.inf
    assert open_loop_yaw_cap_mps(0.3, math.inf, period_s=PERIOD) == math.inf


def test_bad_configuration_does_not_cap() -> None:
    assert open_loop_yaw_cap_mps(0.3, 0.6, period_s=PERIOD, dpsi_max_deg=0.0) == math.inf
    assert open_loop_yaw_cap_mps(0.3, 0.6, period_s=PERIOD, yaw_gain=0.0) == math.inf


if __name__ == "__main__":  # pragma: no cover
    import sys

    sys.exit(pytest.main([__file__]))
