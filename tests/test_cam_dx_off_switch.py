# -*- coding: utf-8 -*-
"""``--cam-dx-off`` 必须默认零位移，且只动横向。

背景（``docs/T16_STAGE10_CLOSED_LOOP_FIRST_DRIVE_20261125.md`` §10.1）：
用名义外参反投影漆线，左边残差 +0.000 m、右边 −0.166 m；二维扫描显示
一个横向 + 一个垂向参数能把**两侧同时**归零。标定 Stage 3M 测出的共享
横向偏移是 −0.327857 m（8 折离散 0.0087 m，三起点离散 0.0023 m），但实跑
路径从来没加载过它。

它一开就整体平移 0.33 m——配对宽度、``body_cross``、压线判定全跟着走，
所以只能当**显式对照开关**：默认 0.0 时几何必须与今天**逐位相同**。这组
测试锁的就是"默认不动"和"只动横向"。
"""
from __future__ import annotations

import numpy as np
import pytest

from beamng_autopilot.vision.ring import (
    CAMERA_RING, FRONT_MAIN, camera_ring_models, shift_mount_offset,
)

STAGE3M_OFFSET = -0.327857


def _front_mount():
    return {m.role: m for m in CAMERA_RING}[FRONT_MAIN]


# --- 默认零位移 ----------------------------------------------------
def test_the_default_leaves_the_mount_untouched():
    mount = _front_mount()
    assert np.array_equal(mount.camera_model(320, 240).offset,
                          np.asarray(mount.offset, dtype=float))


def test_explicit_zero_is_bit_identical_to_the_default():
    mount = _front_mount()
    assert np.array_equal(mount.camera_model(320, 240).offset,
                          mount.camera_model(320, 240, cam_dx_off=0.0).offset)


def test_the_whole_registry_defaults_to_todays_geometry():
    plain = camera_ring_models(320, 240)
    zeroed = camera_ring_models(320, 240, cam_dx_off=0.0)
    for role in plain:
        assert np.array_equal(plain[role].offset, zeroed[role].offset), role


# --- 打开时只动横向 -------------------------------------------------
def test_the_switch_moves_only_the_lateral_axis():
    mount = _front_mount()
    base = mount.camera_model(320, 240)
    shifted = mount.camera_model(320, 240, cam_dx_off=STAGE3M_OFFSET)
    assert shifted.offset[0] - base.offset[0] == pytest.approx(STAGE3M_OFFSET)
    assert shifted.offset[1] == base.offset[1]
    assert shifted.offset[2] == base.offset[2]


def test_the_switch_leaves_the_optical_axes_alone():
    mount = _front_mount()
    base = mount.camera_model(320, 240)
    shifted = mount.camera_model(320, 240, cam_dx_off=STAGE3M_OFFSET)
    assert shifted.fov_deg == base.fov_deg
    assert np.array_equal(shifted.fwd_local, base.fwd_local)
    assert np.array_equal(shifted.up_local, base.up_local)


# --- 不得改写共享的 mount 常量 --------------------------------------
def test_the_shift_never_mutates_the_input():
    mount = _front_mount()
    before = np.asarray(mount.offset, dtype=float).copy()
    shift_mount_offset(mount.offset, STAGE3M_OFFSET)
    mount.camera_model(320, 240, cam_dx_off=STAGE3M_OFFSET)
    assert np.array_equal(np.asarray(mount.offset, dtype=float), before)
