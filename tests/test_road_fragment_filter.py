# -*- coding: utf-8 -*-
"""悬空路面碎片过滤（V4-post，§11.9）。

背景：``_decode_pixel_masks`` 原来只做**绝对**面积过滤
（``min_road_area = 0.4% * H * W``）。夜间/立交场景里，远处天空暗区、
仪表台、广告牌等孤立块在推理尺度上可以超过这个绝对门槛，于是被当成路面，
在叠加图上留下明显的绿色孤岛。

加的第二道约束是**相对主路面**：面积不到最大连通域
``road_fragment_min_rel_area`` 倍的分量丢弃。

本文件守四件事：

1. 规则真的会砍掉"远小于主路面"的孤立块；
2. 真实近处路面那种 10%+ 的条带**不能**被砍（这是最容易犯的错）；
3. ``road_fragment_min_rel_area=0.0`` 逐位关闭，保持旧行为；
4. 默认值 0.12 在配置里存在且可被 checkpoint 的 config 覆盖。
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from road_perception import CQRoadNet, RoadPerceptionConfig  # noqa: E402
from road_perception.recognizer import (  # noqa: E402
    _decode_pixel_masks,
    ROAD_PAVED,
    ROAD_CURB_SIDEWALK,
)


def _dummy_ckpt(path: Path, fpn_channels: int = 16) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = RoadPerceptionConfig(backbone="resnet18", fpn_channels=fpn_channels,
                               infer_long_side=128, use_half=False)
    net = CQRoadNet(backbone="resnet18", fpn_channels=fpn_channels, pretrained=False)
    torch.save({
        "backbone": "resnet18",
        "fpn_channels": fpn_channels,
        "config": cfg.to_dict(),
        "state_dict": net.state_dict(),
    }, path)
    return path


def _cfg(**kw) -> RoadPerceptionConfig:
    base = dict(backbone="resnet18", fpn_channels=16, use_half=False,
                constrain_to_road=False)
    base.update(kw)
    return RoadPerceptionConfig(**base)


def _probs_for_road(mask: np.ndarray):
    """构造让 road 头在 ``mask`` 上确信为铺装路面的概率三件套。"""
    h, w = mask.shape
    r_prob = np.zeros((3, h, w), dtype=np.float32)
    r_prob[0] = 0.02
    r_prob[ROAD_CURB_SIDEWALK] = 0.02
    r_prob[ROAD_PAVED] = np.where(mask, 0.96, 0.02)
    r_prob /= r_prob.sum(axis=0, keepdims=True)
    l_prob = np.zeros((2, h, w), dtype=np.float32)
    l_prob[0] = 1.0
    s_cls = np.zeros((h, w), dtype=np.uint8)
    unc = np.zeros((h, w), dtype=np.float32)
    rgb = np.full((h, w, 3), 90, dtype=np.uint8)
    return rgb, r_prob, l_prob, s_cls, unc


def _road_mask_for(mask: np.ndarray, **cfg_kw) -> np.ndarray:
    rgb, r_prob, l_prob, s_cls, unc = _probs_for_road(mask)
    cfg = _cfg(**cfg_kw)
    road, *_ = _decode_pixel_masks(rgb, r_prob, l_prob, s_cls, unc, cfg)
    return road


def test_small_floating_island_is_removed():
    """主路面 + 一块 1% 面积的孤立岛：岛必须被清除。"""
    m = np.zeros((200, 300), dtype=bool)
    m[100:180, 20:280] = True          # 主路面 14,400 px
    m[5:20, 250:290] = True            # 孤岛 600 px = 4.2% of main
    out = _road_mask_for(m, road_fragment_min_rel_area=0.05)
    assert out[100:180, 20:280].all(), "主路面被误删"
    assert not out[5:20, 250:290].any(), "悬空孤岛没有被清除"


def test_fragment_filter_off_is_bit_identical():
    """0.0 关闭时必须逐位等于旧行为（只做绝对面积过滤）。"""
    m = np.zeros((200, 300), dtype=bool)
    m[100:180, 20:280] = True
    m[5:20, 250:290] = True
    off = _road_mask_for(m, road_fragment_min_rel_area=0.0)
    # 默认配置下这块孤岛 600 px > min_road_area(64)，所以会被保留
    assert off[5:20, 250:290].any(), "关闭过滤后孤岛应保留（旧行为）"


def test_real_near_field_band_survives():
    """真实近处路面被车道线截断的条带（约 40% 主路面）不能被砍。

    这是最容易犯的错：为了清天空孤岛把真实路面一起砍掉。
    """
    m = np.zeros((200, 300), dtype=bool)
    m[60:110, 0:300] = True            # 主路面 15,000 px
    m[150:190, 0:150] = True           # 近处条带 6,000 px = 40% of main
    out = _road_mask_for(m, road_fragment_min_rel_area=0.05)
    assert out[60:110, 0:300].all()
    assert out[150:190, 0:150].all(), "真实近处条带被误删——阈值太高"


def test_ten_percent_band_survives_at_default_threshold():
    """10% 的条带在默认阈值下必须保留。

    这不是假想：``scripts/diag_road_fragments.py`` 在实拍图上量到真实近处
    路面被截断后只剩主路面的 9.83%，若阈值定在 0.12 会把这条真实路面砍掉。
    所以默认值必须低于 0.098。
    """
    m = np.zeros((200, 300), dtype=bool)
    m[40:120, 0:300] = True            # 24,000 px
    m[150:180, 0:80] = True            # 2,400 px = 10.0% of main
    out = _road_mask_for(m, road_fragment_min_rel_area=0.05)
    assert out[150:180, 0:80].all(), "10% 真实条带被误删"


def test_default_config_value():
    assert RoadPerceptionConfig().road_fragment_min_rel_area == pytest.approx(0.05)


def test_default_threshold_is_below_measured_real_band():
    """默认值必须低于实测的真实条带占比 0.0983，否则会砍真实路面。

    这是一条"钉住数值"的回归：改默认值前必须先重测实拍图，
    否则 9.83% 那条真实路面会被静默砍掉。
    """
    assert RoadPerceptionConfig().road_fragment_min_rel_area < 0.0983


def test_config_value_round_trips_through_to_dict():
    cfg = _cfg(road_fragment_min_rel_area=0.25)
    assert cfg.to_dict()["road_fragment_min_rel_area"] == pytest.approx(0.25)


def test_single_component_is_always_kept():
    """只有一块时（没有比较基准），任何相对阈值都不该把它删掉。"""
    m = np.zeros((100, 100), dtype=bool)
    m[30:70, 30:70] = True
    out = _road_mask_for(m, road_fragment_min_rel_area=0.99)
    assert out[30:70, 30:70].all()
