# -*- coding: utf-8 -*-
"""横向控制的离线闭环验证手段（只含测试代码，不改业务代码）。

为什么需要它
------------
实车上车会在直路上左右摆动：回到车道中心后冲过中心，停在另一侧。要修改
横向控制，必须先能在不开车的情况下回答两个问题：

1. 改动之后，直道上的过冲是否变小；
2. 改动之后，弯道（半径 30 / 15 / 10 m）上的跟踪是否变差。

实车单趟结果波动很大（同一条命令的里程在 8.5 m 到 100.7 m 之间），不能用来
判断一项控制改动的好坏，所以这里把实车使用的那条控制链原样接在一个简单的
车辆模型上。

控制链与实车一致的部分
----------------------
* ``PurePursuit``：前视距离按 ``fsd_drive`` 的写法设为 ``5 + 0.55 * v``
  （限 4–16 m），调用时不传 ``speed``，与主循环相同；
* ``_path_curvature_ff``：路径弯曲度前馈；
* 前视距离上限 ``steer_cap``、偏离护栏 ``clamp_steer_away_from_road``、
  参考稳定性限幅（0.15）——按实车的顺序依次施加；
* 规划路径的起点：车道中心线离车超过 2 m 时，把车自身位置加到路径最前面
  （与 ``fsd_stack`` 的写法一致）。

车辆模型
--------
自行车模型，100 Hz 积分；控制每 ``0.53 s`` 刷新一次并保持（实车实测中位数），
转向执行有一阶滞后。**有效转向比 K（车轮转角 = K * 转向指令）从实车估算，
但估算很粗（三趟中位数 0.41–0.60，逐帧波动大）**，所以每个场景在
``K_VALUES`` 的几个取值下各跑一遍；只有结论在所有取值下一致时才可信。

这些测试**不设定通过门槛**：它们把当前控制链的表现作为基线固定下来，并在
改动控制链时给出可比的数字。哪一项算「变好」、哪一项算「变差」，由改动的
那一次提交在其说明里对照本文件的输出逐一交代。
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from beamng_autopilot.control.pure_pursuit import PurePursuit
from beamng_autopilot.drive.geometry import _path_curvature_ff
from beamng_autopilot.fsd_drive import (REF_STABILITY_LIMITED_STEER,
                                        clamp_steer_away_from_road)

WHEELBASE_M = 2.9
CONTROL_INTERVAL_S = 0.53      # live median of cmd_gap_s on s45_aligned r1-r3
INTEGRATION_DT_S = 0.01
STEER_TAU_S = 0.25             # first-order steering actuator lag
K_VALUES = (0.40, 0.55, 0.70)  # effective steering ratio; live estimate is coarse
PATH_STEP_M = 1.5
# Long enough for the longest scenario: 30 s at 7 m/s is 210 m of travel.
# A path that ends under the car leaves the controller with nothing to
# follow, and the reported 'offset' is then just the car leaving the map.
PATH_LENGTH_M = 260.0
PREPEND_GAP_M = 2.0            # fsd_stack: prepend the ego when the line is farther


# ---------------------------------------------------------------------------
# the control chain, in the order the drive loop applies it
# ---------------------------------------------------------------------------

def _steer_cap(speed: float) -> float:
    """Speed-adaptive steering cap, copied from the drive loop."""
    v_sq = max(speed * speed, 2.0)
    return max(0.10, min(1.0, 5.0 * 2.9 / v_sq / 0.6))


#: How far ahead of the car the perceived lane centre begins.  A camera sees
#: the paint from a few metres ahead, not beside the car: on the live runs the
#: pairer's centre line starts 3.5-3.7 m ahead on every frame, which is why the
#: ego point gets prepended on every frame there.  An ideal line that reaches
#: the car's side would never trigger that.
LINE_STARTS_AHEAD_M = 3.5


def _lane_path(centre_line: np.ndarray, pos: np.ndarray,
               heading: float, *, prepend_ego: bool,
               visible_from_m: float = LINE_STARTS_AHEAD_M) -> np.ndarray:
    """The path handed to the controller: the perceived lane centre, nearest first.

    Only the part of the line at least ``visible_from_m`` ahead of the car is
    kept, the way a camera line is.  With ``prepend_ego`` the ego's own
    position is then put in front when the nearest visible point is more than
    ``PREPEND_GAP_M`` away, as ``fsd_stack`` does.
    """
    c = np.asarray(centre_line, dtype=float)[:, :2]
    fwd = np.array([math.cos(heading), math.sin(heading)])
    ahead = c[(c - pos) @ fwd >= float(visible_from_m)]
    if len(ahead) < 2:
        ahead = c[(c - pos) @ fwd > -0.5]
    if len(ahead) < 2:
        ahead = c
    ahead = ahead[np.argsort(np.linalg.norm(ahead - pos, axis=1))]
    if prepend_ego and float(np.linalg.norm(ahead[0] - pos)) > PREPEND_GAP_M:
        return np.vstack([pos, ahead])
    return ahead


def _command(path: np.ndarray, pos: np.ndarray, heading: float,
             speed: float, pp: PurePursuit, *, authority_limited: bool,
             road_bearing: float) -> tuple[float, float, float]:
    """One control step. Returns (steer input, pursuit term, feed-forward term)."""
    pp.lookahead = float(np.clip(5.0 + 0.55 * max(0.0, speed), 4.0, 16.0))
    steer_rad, _tgt, _near = pp.steering(pos, heading, path)
    pursuit = -float(steer_rad) / 0.6
    ff = _path_curvature_ff(path, pos, heading)
    new_steer = float(np.clip(pursuit + ff, -1.0, 1.0))
    new_steer = clamp_steer_away_from_road(new_steer, heading, road_bearing)
    if authority_limited:
        new_steer = float(np.clip(new_steer, -REF_STABILITY_LIMITED_STEER,
                                  REF_STABILITY_LIMITED_STEER))
    return float(np.clip(new_steer, -_steer_cap(speed), _steer_cap(speed))), pursuit, ff


# ---------------------------------------------------------------------------
# vehicle model
# ---------------------------------------------------------------------------

class _Car:
    """Bicycle model with a first-order steering actuator.

    Sign convention (read from the live records): a positive steering input
    makes the heading angle DECREASE, i.e. ``d(heading)/dt = -v * K * steer / L``.
    """

    def __init__(self, x: float, y: float, heading: float, k: float) -> None:
        self.pos = np.array([x, y], dtype=float)
        self.heading = float(heading)
        self.k = float(k)
        self.steer_applied = 0.0

    def step(self, steer_cmd: float, speed: float, dt: float) -> None:
        alpha = dt / max(STEER_TAU_S, dt)
        self.steer_applied += alpha * (steer_cmd - self.steer_applied)
        self.heading += -speed * self.k * self.steer_applied * dt / WHEELBASE_M
        self.pos += speed * dt * np.array([math.cos(self.heading),
                                           math.sin(self.heading)])


# ---------------------------------------------------------------------------
# roads
# ---------------------------------------------------------------------------

def _straight_centre_line(y: float = 0.0) -> np.ndarray:
    xs = np.arange(0.0, PATH_LENGTH_M + PATH_STEP_M, PATH_STEP_M)
    return np.column_stack([xs, np.full(len(xs), y)])


def _curve_centre_line(radius: float) -> np.ndarray:
    """A full circle of ``radius``, starting at the bottom, heading along +x.

    A circle is used rather than an arc on purpose: the car can never run off
    the end of it, so the measured offset is always its distance from a lane
    centre that is really there.  (With an arc, the car left the arc after a
    few seconds and the "offset" was just the distance to the arc's end.)
    """
    circumference = 2.0 * math.pi * radius
    n = max(8, int(round(circumference / PATH_STEP_M)))
    ang = np.arange(n) * (2.0 * math.pi / n)
    return np.column_stack([radius * np.sin(ang),
                            radius * (1.0 - np.cos(ang))])


def _lane_offset(car: _Car, centre_line: np.ndarray, *, closed: bool = False) -> float:
    """Signed perpendicular distance from the car to the lane centre line.

    ``closed`` treats the line as a loop, so the segment joining its last
    point back to its first is measured too.
    """
    p = centre_line
    if closed:
        p = np.vstack([p, p[:1]])
    a, b = p[:-1], p[1:]
    ab = b - a
    t = np.clip(np.sum((car.pos - a) * ab, axis=1)
                / np.maximum(np.sum(ab * ab, axis=1), 1e-9), 0.0, 1.0)
    proj = a + t[:, None] * ab
    k = int(np.argmin(np.linalg.norm(proj - car.pos, axis=1)))
    seg = ab[k]
    seg = seg / max(float(np.linalg.norm(seg)), 1e-9)
    left = np.array([-seg[1], seg[0]])
    return float((car.pos - proj[k]) @ left)


#: Perception noise has TWO parts, both measured on the recorded aligned runs
#: (docs §8.46), and both are needed to reproduce what the live runs show.
#:
#: 1. The whole line moves sideways from one frame to the next:
#:    median 0.137 m beside the car.
#: 2. The line itself is not straight: the direction changes by a median of
#:    3.70 deg between neighbouring pieces about 1.5 m apart.  Independent
#:    per-vertex jitter of 0.06 m reproduces that (0.14 m gives 8.6 deg, more
#:    than twice the measured value).
#:
#: The first version of this bench used per-vertex jitter of 0.14 m alone. That
#: sawtooth was more than twice as rough as the real line and drove the
#: feed-forward term, which reversed the lookahead conclusion (docs §8.46).
LINE_SHIFT_M = 0.14
VERTEX_JITTER_M = 0.06


def _run(centre_line: np.ndarray, *, speed: float, k: float,
         start_offset: float, seconds: float,
         prepend_ego: bool = True, authority_limited: bool = False,
         speed_ramp_from: float | None = None, closed: bool = False,
         noise: bool = False, seed: int = 0,
         line_shift: float | None = None,
         vertex_jitter: float | None = None) -> dict:
    """Drive the control chain along ``centre_line`` and collect the metrics.

    The car starts ``start_offset`` metres to the LEFT of the centre line,
    heading along it.  With ``noise`` the perceived line differs from the true
    one by the two measured parts above (see ``LINE_SHIFT_M`` and
    ``VERTEX_JITTER_M``), freshly drawn on every control step; the TRUE line
    stays exact, so the offset is always measured against the real lane centre.
    ``line_shift`` and ``vertex_jitter`` override the two amounts.

    The sign of the offset: positive means the car is to the LEFT of the
    direction of travel along the line.  On the circular bend of
    ``_curve_centre_line`` that is the INSIDE of the bend.
    """
    # the car starts on the straight, parallel to the road
    p0 = centre_line[0]
    seg = centre_line[1] - centre_line[0]
    seg = seg / float(np.linalg.norm(seg))
    left = np.array([-seg[1], seg[0]])
    heading = math.atan2(seg[1], seg[0])
    car = _Car(*(p0 + start_offset * left), heading, k)
    pp = PurePursuit(lookahead=6.0, wheelbase=WHEELBASE_M)
    rng = np.random.default_rng(seed)
    offsets = [] ; ff_against = 0 ; ff_frames = 0 ; pursuit = [] ; ff = []
    steps_per_command = int(round(CONTROL_INTERVAL_S / INTEGRATION_DT_S))
    n_steps = int(round(seconds / INTEGRATION_DT_S))
    v = float(speed)
    for step in range(n_steps):
        t = step * INTEGRATION_DT_S
        if speed_ramp_from is not None:
            v = float(np.clip(speed_ramp_from + 1.5 * t, speed_ramp_from, speed))
        if step % steps_per_command == 0:
            perceived = centre_line
            if noise or line_shift or vertex_jitter:
                # both parts act along the line's own normal, so they are the
                # same on a straight road and on a circle
                tangent = np.gradient(centre_line, axis=0)
                norm = np.linalg.norm(tangent, axis=1, keepdims=True)
                normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])                     / np.maximum(norm, 1e-9)
                move = np.zeros(len(centre_line))
                ls = LINE_SHIFT_M if line_shift is None else line_shift
                vj = VERTEX_JITTER_M if vertex_jitter is None else vertex_jitter
                if noise and ls > 0.0:
                    move += float(rng.normal(0.0, ls))
                if noise and vj > 0.0:
                    # independent per vertex: 0.06 m on points 1.5 m apart gives
                    # the measured 3.7 deg between neighbouring pieces
                    # (smoothing it over +-1 vertex drops that to 1.0 deg)
                    move += rng.normal(0.0, vj, len(centre_line))
                perceived = centre_line + move[:, None] * normal
            path = _lane_path(perceived, car.pos, car.heading,
                              prepend_ego=prepend_ego)
            # road bearing: direction of the centre line just ahead of the car
            j = int(np.argmin(np.linalg.norm(centre_line - car.pos, axis=1)))
            j2 = (j + 3) % len(centre_line) if closed else min(len(centre_line) - 1, j + 3)
            road_bearing = math.degrees(math.atan2(
                centre_line[j2, 1] - centre_line[j, 1],
                centre_line[j2, 0] - centre_line[j, 0]))
            steer_cmd, pursuit_term, ff_term = _command(
                path, car.pos, car.heading, v, pp,
                authority_limited=authority_limited,
                road_bearing=road_bearing)
            off = _lane_offset(car, centre_line, closed=closed)
            if abs(ff_term) >= 0.03:
                ff_frames += 1
                # returning to the centre from the left needs a positive input
                need = 1.0 if off > 0 else -1.0
                if np.sign(ff_term) == -need and abs(off) > 0.1:
                    ff_against += 1
            pursuit.append(pursuit_term) ; ff.append(ff_term)
        car.step(steer_cmd, v, INTEGRATION_DT_S)
        offsets.append(_lane_offset(car, centre_line, closed=closed))
    o = np.array(offsets)
    settled = o[len(o) // 4:]            # after the first quarter
    return {
        "max_abs_offset_m": float(np.abs(o).max()),
        "settled_swing_m": float(settled.max() - settled.min()),
        "settled_mean_m": float(settled.mean()),
        "final_offset_m": float(o[-1]),
        "ff_frames": ff_frames,
        "ff_against_return": ff_against,
        "mean_abs_pursuit": float(np.mean(np.abs(pursuit))) if pursuit else 0.0,
        "mean_abs_ff": float(np.mean(np.abs(ff))) if ff else 0.0,
    }


# ---------------------------------------------------------------------------
# scenarios
# ---------------------------------------------------------------------------

def _show(title: str, k: float, r: dict, extra: str = "") -> None:
    """One result line in a fixed format, so runs can be diffed by hand."""
    print("\n[%s] K=%.2f%s: settled swing %.2f m, settled mean %+.2f m, "
          "largest |offset| %.2f m, final %+.2f m, feed-forward against the "
          "return %d of %d frames" % (
              title, k, extra, r["settled_swing_m"], r["settled_mean_m"],
              r["max_abs_offset_m"], r["final_offset_m"],
              r["ff_against_return"], r["ff_frames"]))


@pytest.mark.parametrize("k", K_VALUES)
@pytest.mark.parametrize("start_offset", (0.9, -0.9))
def test_straight_with_an_exact_line(k: float, start_offset: float) -> None:
    """Control chain sanity: with an exact line the car settles on the centre.

    This case has no perception noise. It pins that the chain itself is sound
    before the live-like noise is added; if this one sways, the problem is in
    the chain, not in what perception feeds it.
    """
    r = _run(_straight_centre_line(), speed=5.0, k=k,
             start_offset=start_offset, seconds=20.0)
    _show("straight, exact line", k, r, " start=%+.1f m" % start_offset)
    # 0.25 m, not a tighter number: on the unmodified chain the least
    # responsive steering ratio (K=0.40) still swings 0.19 m here, and there
    # is no measurement that says how small this should be. The guard only
    # catches a chain that sways on its own.
    assert r["settled_swing_m"] < 0.25, (
        "参考线完全准确时车仍在摆动：K=%.2f，稳定后摆动 %.2f m"
        "——这是控制链本身的问题" % (k, r["settled_swing_m"]))
    assert abs(r["final_offset_m"]) < 0.15


@pytest.mark.parametrize("k", K_VALUES)
def test_straight_with_live_like_noise(k: float) -> None:
    """Baseline for the live condition: the perceived line moves 0.14 m per frame.

    The whole line shifts sideways by one fresh amount on each control step.
    The numbers it prints are what any change to the steering chain has to be
    compared with. No threshold is asserted on the swing itself (see the
    module docstring); the one guard is that the car stays inside a lane about
    4.3 m wide, which leaves about +-1.2 m for a 1.9 m car.
    """
    r = _run(_straight_centre_line(), speed=5.0, k=k, start_offset=-0.9,
             seconds=30.0, noise=True)
    _show("straight, live-like noise", k, r)
    assert r["max_abs_offset_m"] < 1.2, (
        "直道上参考线有波动时车偏离车道中心 %.2f m，已超出车道（K=%.2f）"
        % (r["max_abs_offset_m"], k))


@pytest.mark.parametrize("k", K_VALUES)
def test_launch_with_a_speed_ramp(k: float) -> None:
    """Baseline: launch from 1 m/s ramping to 7 m/s, as the live runs do."""
    r = _run(_straight_centre_line(), speed=7.0, k=k, start_offset=-1.0,
             seconds=25.0, speed_ramp_from=1.0, noise=True)
    _show("launch ramp, live-like noise", k, r)
    assert r["max_abs_offset_m"] < 1.5


@pytest.mark.parametrize("k", K_VALUES)
@pytest.mark.parametrize("radius,speed", ((30.0, 6.0), (15.0, 4.0), (10.0, 3.0)))
def test_curve_on_a_circle(radius: float, speed: float, k: float) -> None:
    """Baseline: follow a bend. How far the car settles from the centre is the
    number to compare across changes.

    The offset is signed: POSITIVE means the car is on the INSIDE of the bend
    (the circle of ``_curve_centre_line`` bends to the left, and a positive
    offset is to the left of the direction of travel).

    The guard is loose on purpose. The unmodified chain already sits 0.5-1.9 m
    off the centre on these bends for the more responsive steering ratios, so
    a tight guard would fail before anything is changed. A change that makes
    this number grow is a regression even while the guard still passes.

    The "feed-forward against the return" count is meaningless on a bend and
    is ignored here: on a bend the feed-forward term is meant to keep turning
    into the bend while the car sits on its outside, which this rule would
    count as "against" on every frame.
    """
    r = _run(_curve_centre_line(radius), speed=speed, k=k, start_offset=0.0,
             seconds=30.0, closed=True, noise=True)
    _show("curve R=%.0f m at %.0f m/s" % (radius, speed), k, r,
          " mean|pursuit|=%.3f mean|ff|=%.3f"
          % (r["mean_abs_pursuit"], r["mean_abs_ff"]))
    assert r["max_abs_offset_m"] < 2.5, (
        "半径 %.0f m、车速 %.0f m/s 的弯道上最大偏离 %.2f m（K=%.2f）"
        % (radius, speed, r["max_abs_offset_m"], k))


@pytest.mark.parametrize("k", K_VALUES)
def test_effect_of_the_ego_point_at_the_path_start(k: float) -> None:
    """Measurement, not a requirement: what the ego point at the path start does.

    With the ego's own position prepended, the first path segment points from
    the car to the perceived line; when that segment is short enough for the
    gap guard not to skip it, the curvature read across it pushes against the
    return. Same run with and without the prepended point.
    """
    with_ego = _run(_straight_centre_line(), speed=5.0, k=k,
                    start_offset=0.9, seconds=20.0, prepend_ego=True,
                    noise=True)
    without = _run(_straight_centre_line(), speed=5.0, k=k,
                   start_offset=0.9, seconds=20.0, prepend_ego=False,
                   noise=True)
    _show("path start: ego point prepended", k, with_ego)
    _show("path start: no ego point    ", k, without)
