"""``line_gate_road``：标线"必须在路面上"用哪一份路面掩码。

回归的是 2026-11-10 定位的夜间结构性失效：夜间沥青路面 HSV 落进土色
窗口（H 8–35, S>45, V>60），``strip_soil_from_road`` 删掉 95%+ 的路面，
``constrain_line_to_road`` 随后把标线整段删光（P/night 三臂 line IoU
全 0，而网络 raw argmax 有 5352 个标线像素）。预注册见
``docs/T16_NIGHT_SOIL_STRIP_PREREG_20261110.md``。
"""
from __future__ import annotations

import inspect
from pathlib import Path

import cv2
import numpy as np
import pytest

from beamng_autopilot.vision.segmentation import Segmenter

SHAPE = (60, 80)


def _night_frame() -> np.ndarray:
    """夜间沥青（HSV 15,55,75 ≈ 实测中位数）+ 一条白漆线。"""
    rgb = np.zeros(SHAPE + (3,), np.uint8)
    rgb[:, :] = cv2.cvtColor(np.uint8([[[15, 55, 75]]]),
                             cv2.COLOR_HSV2RGB)[0, 0]
    rgb[10:50, 38:44] = 235          # the paint stripe
    return rgb


def _noon_frame() -> np.ndarray:
    """正午沥青（HSV 10,4,217），不在土色窗口内。"""
    rgb = np.zeros(SHAPE + (3,), np.uint8)
    rgb[:, :] = cv2.cvtColor(np.uint8([[[10, 4, 217]]]),
                             cv2.COLOR_HSV2RGB)[0, 0]
    rgb[10:50, 38:44] = 235
    return rgb


def _add_paved_sliver(frame: np.ndarray) -> np.ndarray:
    """剥土后还剩的那一点铺装证据（实测夜间剩 4.4%，这里 6.25%）。

    位置必须和标线同处"路面掩码到达过的行"，否则 ``constrain_line_to_road``
    会把整块标线判成"无法判断"而放行（那是它自己的 fail-open 分支）。
    """
    frame[:, 74:] = cv2.cvtColor(np.uint8([[[10, 4, 217]]]),
                                 cv2.COLOR_HSV2RGB)[0, 0]
    return frame


def _masks():
    road = np.ones(SHAPE, dtype=bool)
    road[10:50, 38:44] = False       # 模型把白漆判成非路面：路面在标线处是洞
    line = np.zeros(SHAPE, dtype=bool)
    line[10:50, 38:44] = True        # the stripe, exactly the paint
    return road, line


def _bare_seg(mode: str) -> Segmenter:
    """不加载 checkpoint 的 Segmenter，只跑后处理。"""
    seg = Segmenter.__new__(Segmenter)
    seg.line_road_keep_frac = None
    seg.line_road_elongated_frac = None
    seg.line_road_ksize = None
    seg.route_is_dirt = False
    seg.temporal_smooth = False
    seg._prev_line = None
    seg.line_gate_road = mode
    # 两个单因子开关与本题无关，固定成恒等，避免受运行环境影响
    seg._appearance_gate_line = lambda line, frame, road=None, **kw: line
    seg._dilate_line = lambda line: line
    return seg


def test_default_keeps_the_current_behaviour():
    sig = inspect.signature(Segmenter.__init__)
    assert sig.parameters["line_gate_road"].default == "stripped"


def test_invalid_mode_is_rejected():
    with pytest.raises(ValueError, match="line_gate_road"):
        Segmenter(model_path="does_not_exist.pt", line_gate_road="bogus")


def test_night_road_is_stripped_to_a_sliver():
    """先证明前提：夜间路面几乎全是"土"，只留下一点铺装证据。"""
    seg = _bare_seg("stripped")
    frame = _night_frame()
    road, _line = _masks()
    frame = _add_paved_sliver(frame)
    out_road, _ = seg._postprocess_core(frame, road, np.zeros(SHAPE, bool))
    assert 0.01 < out_road.mean() < 0.10     # 路面被删到个位数百分比


def test_stripped_gate_deletes_a_night_line_raw_gate_keeps_it():
    """夜间同一帧：现行行为删光标线，raw 路面约束保住它。"""
    frame = _add_paved_sliver(_night_frame())
    road, line = _masks()
    _road_s, line_s = _bare_seg("stripped")._postprocess_core(
        frame, road, line)
    _road_r, line_r = _bare_seg("raw")._postprocess_core(frame, road, line)
    assert not line_s.any()                  # 现行：标线全删
    assert line_r.sum() >= 0.9 * line.sum()  # 候选：标线基本完整


def test_daytime_is_identical_between_modes():
    """正午路面不在土色窗口内，剥土是 no-op → 两种模式必须逐像素一致。"""
    frame = _noon_frame()
    road, line = _masks()
    road_s, line_s = _bare_seg("stripped")._postprocess_core(frame, road, line)
    road_r, line_r = _bare_seg("raw")._postprocess_core(frame, road, line)
    assert np.array_equal(road_s, road_r)
    assert np.array_equal(line_s, line_r)
    assert line_s.any()


def test_raw_mode_does_not_change_the_drivable_mask():
    """可行驶路面（剥土）行为不变——驾驶约束 3 不受本开关影响。"""
    frame = _add_paved_sliver(_night_frame())
    road, line = _masks()
    road_s, _ = _bare_seg("stripped")._postprocess_core(frame, road, line)
    road_r, _ = _bare_seg("raw")._postprocess_core(frame, road, line)
    assert np.array_equal(road_s, road_r)


def test_eval_cli_exposes_the_switch_on_every_path():
    """评估入口三条构造路径（主模型 / 部署集成 / tta 第二模型）都要接线。"""
    root = Path(__file__).resolve().parents[1]
    ev = (root / "scripts" / "m5_eval_seg.py").read_text(encoding="utf-8")
    assert '"--line-gate-road"' in ev
    assert ev.count("line_gate_road=args.line_gate_road") == 3
    assert "line_gate_road={args.line_gate_road}" in ev   # 日志里能看出是哪臂


def test_eval_cli_exposes_the_lowlight_gate_too():
    root = Path(__file__).resolve().parents[1]
    ev = (root / "scripts" / "m5_eval_seg.py").read_text(encoding="utf-8")
    assert '"--appearance-gate-rel"' in ev
    assert ev.count("appearance_gate_rel=args.appearance_gate_rel") == 3
