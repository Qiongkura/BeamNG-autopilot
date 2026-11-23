# -*- coding: utf-8 -*-
"""视频流时序平滑（Phase 3-A 模块 1）。

守四件事：

1. **无状态等价**：``ema_alpha=1.0``（以及任何 alpha 的首帧）必须与
   ``recognize()`` 逐位相同。否则"开了平滑"就是一个隐式的模型改动。
2. **真的去抖**：同一底图加噪连送多帧时，平滑后的 ``line_prob`` 跨帧方差
   必须显著低于不平滑。
3. **场景切换会 reset**：分辨率变化或画面剧变时必须重置，否则上一个场景
   的路面会以 EMA 的形式渗进新场景。
4. **饱和帧不污染符号 EMA**：这是本模块最容易写错的地方。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from road_perception import (  # noqa: E402
    CQRoadNet,
    RoadPerceptionConfig,
    RoadRecognizer,
    TemporalRoadTracker,
)


def _dummy_recognizer(tmp_path: Path, **cfg_kw) -> RoadRecognizer:
    cfg = RoadPerceptionConfig(backbone="resnet18", fpn_channels=32,
                               infer_long_side=128, use_half=False, **cfg_kw)
    net = CQRoadNet(backbone="resnet18", fpn_channels=32, pretrained=False)
    ckpt = tmp_path / "dummy.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "backbone": "resnet18",
        "fpn_channels": 32,
        "config": cfg.to_dict(),
        "state_dict": net.state_dict(),
    }, ckpt)
    return RoadRecognizer(checkpoint_path=ckpt, device="cpu", pretrained_backbone=False)


def _frame(seed: int, h: int = 128, w: int = 192) -> np.ndarray:
    """带结构的合成路景：灰底 + 两条亮竖线，比纯噪声更接近真实输入。"""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 88, dtype=np.uint8)
    noise = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img[h // 2:, w // 3:w // 3 + 6] = 215
    img[h // 2:, 2 * w // 3:2 * w // 3 + 6] = 215
    return img


def test_first_frame_matches_stateless_recognize(tmp_path: Path):
    """首帧必须与 ``recognize()`` 逐位一致（任何 alpha）。"""
    rec = _dummy_recognizer(tmp_path)
    img = _frame(1)
    ref = rec.recognize(img)
    tracker = TemporalRoadTracker(rec, ema_alpha=0.55)
    got = tracker.process_frame(img)

    np.testing.assert_array_equal(got.road_mask, ref.road_mask)
    np.testing.assert_array_equal(got.line_mask, ref.line_mask)
    np.testing.assert_array_equal(got.subclass_map, ref.subclass_map)
    assert got.meta["temporal_reset"] is False
    assert got.meta["temporal_frame_idx"] == 0


def test_alpha_one_is_bit_identical_across_frames(tmp_path: Path):
    """``ema_alpha=1.0`` 等价无状态——连续多帧都必须与单帧相同。"""
    rec = _dummy_recognizer(tmp_path)
    tracker = TemporalRoadTracker(rec, ema_alpha=1.0)
    for seed in (1, 2, 3):
        img = _frame(seed)
        ref = rec.recognize(img)
        got = tracker.process_frame(img)
        np.testing.assert_array_equal(got.road_mask, ref.road_mask)
        np.testing.assert_array_equal(got.line_mask, ref.line_mask)
        np.testing.assert_array_equal(got.subclass_map, ref.subclass_map)


def test_smoothing_reduces_cross_frame_variance(tmp_path: Path):
    """同一底图加噪连送 10 帧：平滑后的 line_prob 跨帧方差必须显著更低。"""
    rec = _dummy_recognizer(tmp_path)

    def _run(alpha: float) -> float:
        tracker = TemporalRoadTracker(rec, ema_alpha=alpha)
        seq = []
        base = _frame(100)
        rng = np.random.default_rng(7)
        for _ in range(10):
            noisy = np.clip(
                base.astype(np.int16)
                + rng.integers(-10, 11, size=base.shape, dtype=np.int16),
                0, 255).astype(np.uint8)
            # 关掉场景切换检测，确保测的是 EMA 本身而不是 reset 行为
            tracker.scene_cut_l1 = 10.0
            out = tracker.process_frame(noisy)
            seq.append(out.line_prob.astype(np.float64))
        return float(np.mean(np.var(np.stack(seq), axis=0)))

    var_raw = _run(1.0)
    var_smooth = _run(0.5)
    assert var_smooth < var_raw * 0.9, (
        f"平滑没有降低跨帧方差：raw={var_raw:.6e} smooth={var_smooth:.6e}")


def test_resolution_change_triggers_reset(tmp_path: Path):
    rec = _dummy_recognizer(tmp_path)
    tracker = TemporalRoadTracker(rec, ema_alpha=0.5)
    tracker.process_frame(_frame(1, 128, 192))
    out = tracker.process_frame(_frame(2, 192, 128))   # 宽高互换
    assert out.meta["temporal_reset"] is True
    assert out.road_mask.shape == (192, 128)


def test_scene_cut_triggers_reset(tmp_path: Path):
    """全黑之后全白必须被判为场景切换。"""
    rec = _dummy_recognizer(tmp_path)
    tracker = TemporalRoadTracker(rec, ema_alpha=0.5, scene_cut_l1=0.05)
    tracker.process_frame(np.zeros((128, 192, 3), dtype=np.uint8))
    out = tracker.process_frame(np.full((128, 192, 3), 250, dtype=np.uint8))
    assert out.meta["temporal_reset"] is True


def test_saturated_frame_does_not_pollute_symbol_ema(tmp_path: Path):
    """饱和帧不得并入符号 EMA，且必须清空历史。

    构造方式：直接观察 tracker 的内部状态比"看输出是否被拖累"更确定——
    饱和判定是内部的，输出端再塌陷也看不出来源。

    **两个方向都用配置钉死，不依赖随机权重**：
    * "未饱和"取 ``symbol_saturation_frac=1.0``——``frac > 1.0`` 恒假，
      任何权重都不可能被判成饱和；
    * "必然饱和"取 ``line_prob_threshold=0.0`` 且 ``symbol_saturation_frac=0.0``
      ——``cur[1] >= 0`` 恒真，``symbol_frac`` 必然是 1.0。
    仅靠调低 ``symbol_saturation_frac`` 不够（随机权重未必产生超阈像素，
    测试会因"没饱和"而误判），仅靠固定种子也不够（换 torch 版本就可能漂）。
    """
    rec = _dummy_recognizer(tmp_path, symbol_saturation_frac=1.0)
    tracker = TemporalRoadTracker(rec, ema_alpha=0.5)
    tracker.scene_cut_l1 = 10.0

    # 1) 确定性地"未饱和"：EMA 必须建立
    tracker.process_frame(_frame(11))
    assert tracker._sym_ema is not None, "未饱和帧应当建立符号 EMA"

    # 2) 构造必然饱和的一帧
    rec.config = RoadPerceptionConfig(
        backbone="resnet18", fpn_channels=32, infer_long_side=128,
        use_half=False, line_prob_threshold=0.0, symbol_saturation_frac=0.0)
    tracker.process_frame(_frame(12))
    assert tracker._sym_ema is None, "饱和帧必须清空符号 EMA 历史"

    # 3) 紧跟一帧正常帧后，EMA 应从该帧重建，而不是掺入饱和历史
    rec.config = RoadPerceptionConfig(
        backbone="resnet18", fpn_channels=32, infer_long_side=128,
        use_half=False, symbol_saturation_frac=1.0)
    tracker.process_frame(_frame(13))
    assert tracker._sym_ema is not None


def test_reset_clears_history(tmp_path: Path):
    rec = _dummy_recognizer(tmp_path)
    tracker = TemporalRoadTracker(rec, ema_alpha=0.5)
    tracker.scene_cut_l1 = 10.0
    tracker.process_frame(_frame(21))
    tracker.process_frame(_frame(22))
    tracker.reset()
    assert tracker.frame_index == 0
    assert tracker._r_ema is None and tracker._l_ema is None
    out = tracker.process_frame(_frame(23))
    assert out.meta["temporal_reset"] is False   # reset 之后是首帧，不算 scene cut


def test_alpha_out_of_range_rejected(tmp_path: Path):
    rec = _dummy_recognizer(tmp_path)
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            TemporalRoadTracker(rec, ema_alpha=bad)


def test_temporal_meta_is_reported(tmp_path: Path):
    rec = _dummy_recognizer(tmp_path)
    tracker = TemporalRoadTracker(rec, ema_alpha=0.4)
    out = tracker.process_frame(_frame(31))
    assert out.meta["temporal_ema_alpha"] == pytest.approx(0.4)
    assert out.meta["temporal_frame_idx"] == 0
    assert "temporal_reset" in out.meta
    # 既有 meta 不能被覆盖掉
    assert "symbol_fused" in out.meta and "checkpoint" in out.meta
