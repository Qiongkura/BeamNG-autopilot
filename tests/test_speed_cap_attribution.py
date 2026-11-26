# -*- coding: utf-8 -*-
"""限速归因不得改变限速本身。

背景（``docs/T16_STAGE10_CLOSED_LOOP_FIRST_DRIVE_20261125.md`` §10.2）：
阶段 11 的 xy6 自然路段实跑里，``target`` 从 6.0 一路掉到 0，车 30 s
只走 4.97 m，但日志只打规划速度 ``plan_v``——**看不出是哪一道闸压下来
的**，只能读源码反推。

补法是给每道闸的值贴一个来源标签（``_SpeedCap``），让内建 ``min`` 选中
的那一份自己说得出是谁。这组测试锁的就是"贴标签不改判据"：

* 整条链的结果与逐个裸 ``min`` **逐位相同**（含 NaN 传播、平局取先出现
  者——这两条是 ``min`` 自己的语义，不是我们重新实现的）；
* 标签跟着真正生效的那一道闸走；
* 下游把它当普通 ``float`` 用时没有任何变化（算术、格式化、JSON）。
"""
from __future__ import annotations

import itertools
import json
import math

import pytest

from beamng_autopilot.fsd_drive import _SpeedCap

INF = float("inf")
NAN = float("nan")
PROBES = [0.0, -1.0, 1.0, 2.0, 3.5, 6.0, 7.0, INF, NAN, 1e9]


def _wrap(v, who):
    return _SpeedCap(v, who)


# --- 判据不变：链式 min 与裸 min 逐位相同 ---------------------------
@pytest.mark.parametrize("n", [2, 3, 4])
def test_chained_min_is_bit_identical_to_plain_min(n):
    for combo in itertools.product(PROBES, repeat=n):
        plain = combo[0]
        for v in combo[1:]:
            plain = min(plain, v)
        wrapped = _wrap(combo[0], "a0")
        for k, v in enumerate(combo[1:], start=1):
            wrapped = min(wrapped, _wrap(v, f"a{k}"))
        assert repr(float(wrapped)) == repr(float(plain)), combo


def test_nan_still_wins_because_min_says_so():
    """``min`` 遇 NaN 会把它传下去；贴标签不能"顺手修"成有限值。"""
    got = min(_wrap(NAN, "a"), _wrap(1.0, "b"))
    assert math.isnan(float(got))
    assert got.who == "a"


def test_a_tie_keeps_the_earlier_source():
    got = min(_wrap(0.0, "body_cross"), _wrap(0.0, "clearance"))
    assert float(got) == 0.0
    assert got.who == "body_cross"


# --- 归因指向真正生效的那一道闸 -------------------------------------
def test_the_lowest_cap_names_itself():
    got = min(_wrap(6.0, "monitor"), _wrap(1.0, "mode_policy"))
    assert (float(got), got.who) == (1.0, "mode_policy")


def test_each_stage_overrides_the_previous_winner():
    t = _wrap(6.0, "plan")
    t = min(t, _wrap(3.0, "heading_dev"))
    assert t.who == "heading_dev"
    t = min(t, _wrap(2.5, "warmup"))
    assert t.who == "warmup"
    t = min(t, _wrap(4.0, "clearance"))       # 4.0 > 2.5，不该夺走归因
    assert (float(t), t.who) == (2.5, "warmup")


# --- 下游当普通 float 用，行为不变 ----------------------------------
def test_downstream_float_usage_is_unchanged():
    t = _wrap(2.0, "clearance")
    assert t * 2 == 4.0 and t + 1.0 == 3.0 and t / 2 == 1.0
    assert max(0.0, t) == 2.0 and min(t, 1.0) == 1.0
    assert f"{t:.1f}" == "2.0" and "%0.2f" % t == "2.00"
    assert round(t, 2) == 2.0 and int(t) == 2
    assert json.dumps({"target": t}) == '{"target": 2.0}'
    assert isinstance(t, float)


def test_an_unwrapped_value_degrades_to_an_unknown_source():
    """万一某道闸忘了贴标签，日志里出现 ``?`` 而不是崩掉。"""
    assert getattr(min(1.0, 2.0), "who", "?") == "?"


# --- 脱壳：下游永远看不到子类 ---------------------------------------
def _unwrap(target):
    """和 run() 里那一步完全一致。"""
    return getattr(target, "who", "?"), float(target)


def test_the_label_is_unwrapped_before_it_reaches_downstream():
    """``min`` 链末尾必须脱壳：值是同一个，但类型回到内建 float。

    ``_SpeedCap`` 只是日志用的标签，一旦漏到下游，``type(x) is float``
    这类严格校验就会失败——而这条链的下游是执行器路径。
    """
    who, target = _unwrap(min(_wrap(6.0, "plan"), _wrap(1.0, "clearance")))
    assert (who, target) == ("clearance", 1.0)
    assert type(target) is float
    assert not hasattr(target, "who")


def test_an_unlabelled_target_unwraps_to_unknown_without_raising():
    who, target = _unwrap(3.0)
    assert who == "?" and target == 3.0 and type(target) is float


def test_unwrapping_preserves_nan():
    import math as _m
    _, target = _unwrap(min(_wrap(NAN, "a"), _wrap(1.0, "b")))
    assert _m.isnan(target) and type(target) is float
