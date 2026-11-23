# -*- coding: utf-8 -*-
"""视频流时序平滑：在**概率层**做 EMA，复用同一条后处理链。

## 为什么在概率层而不是掩码层

掩码是离散的（0/1、子类编号），对它做平滑等于投票，边界会被量化抹平，
而且虚线/细线这类只占几个像素的结构在投票里最容易被吃掉。概率层是连续的，
平滑后仍交给原来的 ``_decode_pixel_masks`` 处理，阈值逻辑完全不变——所以
"平滑"只改变**输入的证据强度**，不改变判定规则。这也意味着平滑后的输出
可以通过同一个 checkpoint 的既有门槛体系评估，不需要新口径。

## 为什么不改 `recognize()`

``recognize()`` 的单图无状态语义是既有契约（工作台单图页、离线评测、
全部单测都依赖它）。本模块只做**包装**：调用同一个
``RoadRecognizer._finalize_from_probs``，只在它之前插入 EMA。

## 符号头的防污染

符号头在域外会饱和（symbol_frac 高）。如果把饱和帧混进 EMA，之后连续
多帧的符号通道都会被污染——这比单帧饱和严重得多。所以：**当前帧若触发
饱和熔断，不把它并入 sym_ema**，且清空 sym_ema，让下一帧从干净状态重建。

## 本模块严禁 import beamngpy
"""
from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .contracts import RoadPerceptionOutput
from .recognizer import _compute_infer_hw

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查
    from .contracts import CalibratedCamera
    from .recognizer import RoadRecognizer


def _normalized_l1_diff(a: np.ndarray, b: np.ndarray) -> float:
    """灰度缩略图的归一化 L1 差，量纲 0..1。

    直接在全分辨率上比 L1 的话，1080p 一帧差 1 灰阶就能累加到几十万，阈值
    无法跨分辨率复用。这里先降到 32x32 灰度再比，并且**按像素数归一化**，
    结果是"平均每个像素差多少个灰阶 / 255"，与分辨率无关。
    """
    if a.shape[:2] != b.shape[:2]:
        return 1.0
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    ga = cv2.resize(ga, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    gb = cv2.resize(gb, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    return float(np.abs(ga - gb).mean() / 255.0)


class TemporalRoadTracker:
    """在连续帧之间对概率图做指数滑动平均的跟踪器。

    ``ema_alpha`` 是**当前帧权重**：1.0 等于完全无状态（逐位等价于单帧
    ``recognize()``），越小则历史权重越大、越平滑。默认 0.55 是"明显抑制
    抖动、但对真实变化仍有半帧响应"的折中。

    ``scene_cut_l1`` 是场景切换检测的阈值，单位见 ``_normalized_l1_diff``。
    超过它或分辨率变化时自动 ``reset()``——否则上一个场景的路面会以 EMA
    的形式"渗"进新场景。
    """

    def __init__(
        self,
        recognizer: "RoadRecognizer",
        *,
        ema_alpha: float = 0.55,
        scene_cut_l1: float = 0.22,
    ) -> None:
        if not (0.0 < float(ema_alpha) <= 1.0):
            raise ValueError(f"ema_alpha 必须在 (0, 1] 内，收到 {ema_alpha!r}")
        self.recognizer = recognizer
        self.ema_alpha = float(ema_alpha)
        self.scene_cut_l1 = float(scene_cut_l1)
        self.reset()

    def reset(self) -> None:
        """丢弃全部历史，下一次 ``process_frame`` 按首帧处理。"""
        self._r_ema: np.ndarray | None = None
        self._l_ema: np.ndarray | None = None
        self._unc_ema: np.ndarray | None = None
        self._sym_ema: np.ndarray | None = None
        self._prev_rgb_in: np.ndarray | None = None
        self._frame_idx = 0

    @property
    def frame_index(self) -> int:
        return self._frame_idx

    def process_frame(
        self,
        image_rgb: np.ndarray,
        *,
        camera: "CalibratedCamera | None" = None,
    ) -> RoadPerceptionOutput:
        """处理一帧，返回与 ``recognize()`` 同构的 ``RoadPerceptionOutput``。

        额外写入 ``meta``：``temporal_ema_alpha``、``temporal_frame_idx``、
        ``temporal_reset``。
        """
        rec = self.recognizer
        arr = np.asarray(image_rgb)
        if arr.ndim != 3 or arr.shape[2] < 3 or arr.size == 0:
            raise ValueError("image_rgb 必须是非空 HxWx3 图像")
        rgb = np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
        orig_h, orig_w = rgb.shape[:2]

        t0 = time.perf_counter()
        inf_h, inf_w = _compute_infer_hw(orig_h, orig_w, rec.config.infer_long_side)
        rgb_in = (
            rgb
            if (inf_h == orig_h and inf_w == orig_w)
            else cv2.resize(rgb, (inf_w, inf_h), interpolation=cv2.INTER_AREA)
        )

        # 场景切换检测：分辨率变化或画面剧变都必须重置，否则 EMA 会跨场景渗漏。
        reset_now = False
        if self._prev_rgb_in is not None:
            if self._prev_rgb_in.shape != rgb_in.shape:
                reset_now = True
            elif _normalized_l1_diff(self._prev_rgb_in, rgb_in) > self.scene_cut_l1:
                reset_now = True
        if reset_now:
            self.reset()
        self._prev_rgb_in = rgb_in

        t_pre = time.perf_counter()
        r_prob_s, l_prob_s, s_cls_s, unc_s, lane_prob_s, sym_prob_s = rec._forward_probs(rgb_in)
        t_net = time.perf_counter()

        alpha = self.ema_alpha
        if alpha < 1.0:
            r_prob_s = self._ema("_r_ema", r_prob_s, alpha)
            l_prob_s = self._ema("_l_ema", l_prob_s, alpha)
            unc_s = self._ema("_unc_ema", unc_s, alpha)
            sym_prob_s = self._ema_symbol(sym_prob_s, alpha)

        out = rec._finalize_from_probs(
            rgb_in=rgb_in,
            orig_hw=(orig_h, orig_w),
            infer_hw=(inf_h, inf_w),
            r_prob_s=r_prob_s,
            l_prob_s=l_prob_s,
            s_cls_s=s_cls_s,
            unc_s=unc_s,
            lane_prob_s=lane_prob_s,
            sym_prob_s=sym_prob_s,
            camera=camera,
            t0=t0,
            t_pre=t_pre,
            t_net=t_net,
            extra_meta={
                "temporal_ema_alpha": alpha,
                "temporal_frame_idx": self._frame_idx,
                "temporal_reset": bool(reset_now),
            },
        )
        self._frame_idx += 1
        return out

    def _ema(self, attr: str, cur: np.ndarray, alpha: float) -> np.ndarray:
        prev = getattr(self, attr)
        if prev is None or prev.shape != cur.shape:
            setattr(self, attr, cur.astype(np.float32, copy=True))
            return cur
        blend = (alpha * cur.astype(np.float32)
                 + (1.0 - alpha) * prev).astype(np.float32)
        setattr(self, attr, blend)
        return blend

    def _ema_symbol(self, cur: np.ndarray | None, alpha: float) -> np.ndarray | None:
        """符号头的 EMA，带饱和防污染。

        饱和判定必须用**当前帧的原始** sym_prob（而不是平滑后的），否则
        连续两帧半饱和会把 EMA 慢慢推过阈值，而每一帧单独看都没超。
        饱和时不并入，并清空历史——让下一帧从干净状态重建。
        """
        if cur is None:
            return None
        rec = self.recognizer
        thr = float(rec.config.line_prob_threshold)
        frac = float(np.count_nonzero(cur[1] >= thr)) / float(max(1, cur[1].size))
        if frac > float(rec.config.symbol_saturation_frac):
            # 不把这一帧混进历史，且丢弃历史：饱和帧之后的 EMA 不可信。
            self._sym_ema = None
            return cur
        return self._ema("_sym_ema", cur, alpha)


__all__ = ["TemporalRoadTracker"]
