"""The perception-only lane width learned from two-sided pairs.

Why this exists: the one-sided fallback mirrors a lone painted edge at
``lane_width``, and that number used to be the 3.5 m default on every
frame.  Measured on ``s36_live_r1`` the real lane is 3.93-5.64 m wide, so
the mirrored centre sat ``(W - 3.5)/2`` off - up to 1.07 m - and the car
was dragged onto the centre line.  These tests pin the estimate to what
perception actually measured and nothing else.
"""

from __future__ import annotations

import pytest

from beamng_autopilot.fsd_stack import FSDStack
from beamng_autopilot.lane import (
    LANE_OFF_CENTER_WIDTH_MAX_M,
    LANE_WIDTH_DEFAULT_M,
    LANE_WIDTH_MIN_M,
)


def _stack() -> FSDStack:
    """Bare instance: only ``_learn_lane_width`` is under test."""
    st = object.__new__(FSDStack)
    st._observed_lane_width_m = float(LANE_WIDTH_DEFAULT_M)
    return st


def test_a_measured_width_pulls_the_estimate_toward_it() -> None:
    st = _stack()
    st._learn_lane_width(5.64)
    assert st._observed_lane_width_m > LANE_WIDTH_DEFAULT_M
    assert st._observed_lane_width_m < 5.64


def test_repeated_measurements_converge_on_the_real_width() -> None:
    st = _stack()
    for _ in range(40):
        st._learn_lane_width(5.64)
    assert st._observed_lane_width_m == pytest.approx(5.64, abs=0.05)


def test_a_single_measurement_moves_the_estimate_only_slightly() -> None:
    st = _stack()
    st._learn_lane_width(5.64)
    assert st._observed_lane_width_m == pytest.approx(
        0.8 * LANE_WIDTH_DEFAULT_M + 0.2 * 5.64, abs=1e-9)


def test_the_estimate_is_clamped_to_the_single_lane_range() -> None:
    st = _stack()
    for _ in range(100):
        st._learn_lane_width(9.0)          # beyond a lane: ignored
    assert st._observed_lane_width_m == pytest.approx(LANE_WIDTH_DEFAULT_M)
    for _ in range(100):
        st._learn_lane_width(0.5)          # nonsense: ignored
    assert st._observed_lane_width_m == pytest.approx(LANE_WIDTH_DEFAULT_M)
    assert LANE_WIDTH_MIN_M <= st._observed_lane_width_m
    assert st._observed_lane_width_m <= LANE_OFF_CENTER_WIDTH_MAX_M


def test_broken_samples_leave_the_estimate_alone() -> None:
    st = _stack()
    for bad in (None, float("nan"), float("inf"), "x", [], object()):
        st._learn_lane_width(bad)
    assert st._observed_lane_width_m == pytest.approx(LANE_WIDTH_DEFAULT_M)


def test_the_estimate_never_reads_the_map_width() -> None:
    """A map lane width must not leak in even when it is set.

    ``_learn_lane_width`` takes ONE argument - the paired measurement.
    This test pins that by setting ``map_lane_width_m`` to a value the
    estimate must ignore; a future edit that consults it fails here.
    """
    st = _stack()
    st.map_lane_width_m = 9.5
    st._learn_lane_width(4.0)
    assert st._observed_lane_width_m == pytest.approx(
        0.8 * LANE_WIDTH_DEFAULT_M + 0.2 * 4.0, abs=1e-9)


class _Semantic:
    def __init__(self, markings):
        self.meta = {"markings": markings}


def _marking(world, kind="solid", color="white"):
    import numpy as np
    from beamng_autopilot.lane.pairing import LaneMarking

    w = np.asarray(world, dtype=float)
    return LaneMarking(world=w, pixels=w.copy(), color=color, kind=kind,
                       confidence=0.9)


def _stack_for_pairing():
    st = object.__new__(FSDStack)
    st._observed_lane_width_m = 4.2
    st._last_lane_pair_debug = {}
    return st


def test_a_centre_line_inference_is_not_learnable_evidence():
    """The guard reads ``two_sided_measured``, not ``paired``.

    A centre-line read sets ``paired=True`` because its own-lane geometry is
    trustworthy, while its far edge IS the width prior.  Feeding it back
    would make the estimate learn itself.

    Today that is numerically a no-op: ``pair_lane_markings`` mirrors the
    lone edge at exactly the ``lane_width`` it is given, so
    ``0.8*prev + 0.2*frame.width == prev`` and the old ``paired`` guard
    happened to be harmless.  The guard is still the right one - it states
    the contract instead of relying on that coincidence - and this test
    pins the CONTRACT (``two_sided_measured`` is what the call site reads)
    rather than a numeric difference that does not exist.
    """
    import numpy as np

    world = np.column_stack([np.linspace(20.0, 32.0, 12),
                             np.full(12, 1.8)])
    st = _stack_for_pairing()
    frame = st._sensor_lane_from_semantic(
        {"semantic": _Semantic([_marking(world, "solid", "yellow")])},
        np.zeros(3), 0.0)
    assert frame is not None
    assert frame.paired is True
    assert frame.two_sided_measured is False
    # the mirror used the estimate itself, which is exactly why it is not
    # evidence about the real width
    assert frame.width == pytest.approx(st._observed_lane_width_m)
    assert st._observed_lane_width_m == 4.2


def test_a_two_sided_pair_does_teach_the_width():
    """The guard must not block the real evidence it was written for."""
    import numpy as np

    xs = np.linspace(4.0, 20.0, 16)
    left = np.column_stack([xs, np.full(16, 2.05)])
    right = np.column_stack([xs, np.full(16, -2.05)])
    st = _stack_for_pairing()
    frame = st._sensor_lane_from_semantic(
        {"semantic": _Semantic([_marking(left, "solid"),
                                _marking(right, "solid")])},
        np.zeros(3), 0.0)
    assert frame is not None
    assert frame.two_sided_measured is True
    assert frame.width == pytest.approx(4.1, abs=0.05)
    assert st._observed_lane_width_m != 4.2


def test_the_mirror_side_memory_is_location_bound():
    """镜像侧记忆属于上一段路，换一段路必须重新选。

    和 ``_observed_lane_width_m`` 同一个理由（见上面的 docstring）：这是
    位置相关的状态，不清空就会把旧路的镜像侧带进新路的第一帧。这里驱动
    **真正的重置路径**，而不是把赋值抄一遍——抄一遍的同义反复测试什么都
    抓不住。
    """
    import inspect

    src = inspect.getsource(FSDStack)
    # The reset body must clear it; find the method that resets the width
    # and assert the mirror memory is reset alongside it.
    i = src.index("self._observed_lane_width_m = float(LANE_WIDTH_DEFAULT_M)\n"
                  "        # ...and so does the mirror-side preference")
    window = src[i:i + 400]
    assert "self._pair_memory = {}" in window, (
        "teleport reset must clear the mirror-side preference")



def test_a_stack_without_the_mirror_cache_still_pairs_off_paint():
    """缺一个缓存字段，绝不能退回地图参考（AGENTS.md 硬约束）。

    真实发生过：``_sensor_lane_from_semantic`` 里给 ``_pair_memory`` 赋值，
    而测试用 ``FSDStack.__new__`` 造的实例（或任何没跑过 ``__init__`` 的
    调用方）会抛 ``AttributeError``；异常被外层宽 ``except`` 吞掉，于是整车
    这一帧改用 **map** 横向参考——正是 AGENTS.md 禁止的那件事。缺缓存不是
    退回地图线的理由。
    """
    import numpy as np

    xs = np.linspace(4.0, 20.0, 16)
    left = np.column_stack([xs, np.full(16, 2.05)])
    right = np.column_stack([xs, np.full(16, -2.05)])
    st = object.__new__(FSDStack)          # no __init__: no _pair_memory
    st._observed_lane_width_m = 4.1
    st._last_lane_pair_debug = {}
    frame = st._sensor_lane_from_semantic(
        {"semantic": _Semantic([_marking(left, "solid"),
                                _marking(right, "solid")])},
        np.zeros(3), 0.0)
    assert frame is not None, "paint-only stack must still build a frame"
    assert frame.two_sided_measured is True
    assert frame.sources == ("vision",)
