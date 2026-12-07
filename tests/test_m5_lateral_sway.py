"""`scripts/m5_lateral_sway.py` 的口径测试（T16 §8.50.2）。不连游戏。

横向摆动的指标曾经因为轴线取法出过错（§8.50.1），所以口径写死在这里：
用运行记录里的 ``route_dist``，巡航是 ``speed > 3``，稳定行驶段是巡航且
``x <= -185``，起步段是 ``x > -185`` 的全部帧（不限车速）。
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load():
    spec = importlib.util.spec_from_file_location(
        "m5_lateral_sway", ROOT / "scripts" / "m5_lateral_sway.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["m5_lateral_sway"] = mod
    spec.loader.exec_module(mod)
    return mod


def _row(x, speed, route_dist, **extra):
    row = {"pos": [x, 900.0, 20.0], "speed": speed, "route_dist": route_dist}
    row.update(extra)
    return row


def test_cruise_and_steady_segment_use_speed_and_position():
    sway = _load()
    run = [
        _row(-170.0, 1.0, 5.0),    # 起步段，未巡航
        _row(-175.0, 4.0, 3.0),    # 巡航，仍在起步段
        _row(-190.0, 4.0, 1.0),    # 稳定行驶段
        _row(-195.0, 4.0, -1.0),   # 稳定行驶段
        _row(-200.0, 2.0, 0.5),    # 稳定段位置，但未巡航：不算
    ]
    res = sway.evaluate(run, cruise_speed=3.0, steady_x=-185.0)
    assert res["cruise"]["n"] == 3
    assert res["steady"]["n"] == 2
    assert res["steady"]["range"] == pytest.approx(2.0)
    assert res["steady"]["sd"] == pytest.approx(1.0)
    assert res["launch"]["n"] == 2
    assert res["launch"]["max_abs"] == pytest.approx(5.0)


def test_launch_segment_counts_every_frame_regardless_of_speed():
    sway = _load()
    run = [_row(-170.0, 0.5, 1.0), _row(-180.0, 0.2, 4.0), _row(-186.0, 0.2, 9.0)]
    res = sway.evaluate(run, cruise_speed=3.0, steady_x=-185.0)
    assert res["launch"]["n"] == 2
    assert res["launch"]["max_abs"] == pytest.approx(4.0)
    assert res["cruise"]["n"] == 0
    assert res["cruise"]["sd"] is None


def test_missing_route_distance_is_skipped():
    sway = _load()
    run = [
        _row(-190.0, 4.0, None),
        _row(-192.0, 4.0, float("nan")),
        _row(-194.0, 4.0, 2.0),
        {"pos": [-196.0, 900.0, 20.0], "speed": 4.0},
    ]
    res = sway.evaluate(run, cruise_speed=3.0, steady_x=-185.0)
    assert res["cruise"]["n"] == 1
    assert res["steady"]["sd"] == pytest.approx(0.0)


def test_std_deviation_is_population_value():
    sway = _load()
    assert sway.stats([2.0, 4.0, 6.0])["sd"] == pytest.approx(math.sqrt(8.0 / 3.0))
    assert sway.stats([])["sd"] is None


def test_clamped_share_is_over_cruise_frames():
    sway = _load()
    run = [
        _row(-190.0, 4.0, 1.0, steer_authority_clamped=1),
        _row(-192.0, 4.0, 1.0, steer_authority_clamped=0),
        _row(-194.0, 4.0, 1.0, steer_authority_clamped=1),
        _row(-196.0, 1.0, 1.0, steer_authority_clamped=1),
    ]
    res = sway.evaluate(run, cruise_speed=3.0, steady_x=-185.0)
    assert res["steer_authority_clamped_share"] == pytest.approx(2.0 / 3.0)


def test_heading_error_converts_radians_to_degrees():
    """运行记录的 heading 是弧度、route_bear 是度；曾经直接相减，得出 17°。"""
    sway = _load()
    run = [
        # 车头 177.1°，路线方向 176.9°：差 0.2°
        _row(-190.0, 4.0, 1.0, heading=math.radians(177.1), route_bear=176.9),
        # 车头 -179.0°，路线方向 179.0°：跨过 ±180°，差 2.0°
        _row(-192.0, 4.0, 1.0, heading=math.radians(-179.0), route_bear=179.0),
        # 路线方向缺失：不计入
        _row(-194.0, 4.0, 1.0, heading=math.radians(177.0), route_bear=None),
        # 未巡航：不计入
        _row(-196.0, 1.0, 1.0, heading=math.radians(100.0), route_bear=100.0),
    ]
    res = sway.evaluate(run, cruise_speed=3.0, steady_x=-185.0)
    assert res["heading_err_deg"]["n"] == 2
    assert res["heading_err_deg"]["mean"] == pytest.approx(1.1)
    assert res["heading_err_deg"]["max"] == pytest.approx(2.0)
