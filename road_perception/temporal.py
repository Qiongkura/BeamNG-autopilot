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

## 运动对齐（Phase 4 模块 2）

朴素 EMA 是在**固定像素坐标**上混合的：

    blend = alpha * cur + (1 - alpha) * prev

只要车在动，上一帧的标线就已经不在这个坐标上了。车速快或转弯时前后帧
位移 10–25 px，叠加出来就是"双影"（实线变粗、虚线粘成一坨）；重影还会把
峰值概率拉低，本来勉强过阈值的虚线段因此掉出去。

`motion_align=True`（默认）时，先用稀疏光流 + RANSAC 估一个单应矩阵 `H`
把上一帧视角投到当前帧，再混合。`H` 估计不出来（无纹理、跳变、退化）时
**安全回退**到静态 EMA——绝不因为估不出运动就把画面拉歪。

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


#: 单应性估计的熔断门限。这些值不是拍的，是按"宁可回退也不能拉歪"定的：
#: 一旦 `H` 不合理，对齐后的历史会把标线搬到错误位置，比不对齐更糟。
_ALIGN_MIN_INLIERS = 10
_ALIGN_DET_MIN = 0.75
_ALIGN_DET_MAX = 1.35
_ALIGN_CORNER_SHIFT_FRAC = 0.25
_ALIGN_FB_ERR_PX = 1.8


def _estimate_road_homography(
    prev_rgb: np.ndarray,
    cur_rgb: np.ndarray,
    prev_road_prob: np.ndarray | None,
) -> tuple[np.ndarray | None, int]:
    """估计"上一帧 → 当前帧"的路面单应矩阵。

    返回 ``(H, n_inliers)``；不可信时返回 ``(None, n_inliers)``。

    ## 为什么在半分辨率上估

    全分辨率 ``goodFeaturesToTrack`` 在 768 长边上要 5.3 ms，半分辨率只要
    1.1 ms，而位移估计精度反而更稳（角点更少、更分散，RANSAC 不容易被
    单一纹理块主导）。实测中分辨率往返后的平移误差 < 0.1 px。

    ## 为什么角点只取下半幅

    路面上半部分是天、树、建筑——它们随相机**平移**的方式与路面不同（远处
    物体在纯平移下几乎不动）。用它们估出来的 `H` 会把路面标线投错位置。
    下半幅（或给定 ``prev_road_prob`` 时的路面区）才是我们要对齐的那一层。

    ## 物理合理性熔断

    * 反向光流校验：``|p_prev - flow_back(p_cur)| < 1.8 px``（半分辨率下
      按比例收紧），剔掉遮挡/新出现区域；
    * 内点 >= 10；
    * 2x2 仿射块行列式在 [0.75, 1.35]：标定视角下几乎纯平移，缩放不该超出
      这个范围。过小说明估出了奇异解，过大说明画面里有分层运动（前车/行人）；
    * 四角位移 < 0.25 * 长边：防止把画面整体搬走出界。
    """
    h, w = prev_rgb.shape[:2]
    if cur_rgb.shape[:2] != (h, w) or h < 32 or w < 32:
        return None, 0

    # 半分辨率优先（768 长边上全分辨率 GFTT 要 5.3 ms，半分辨率 1.1 ms）。
    # 小图上半分辨率会把角点数量砍到内点门限附近，这时用全分辨率重试一次——
    # 宁可这一帧多花几毫秒，也不要因为图小而让对齐长期不生效（实测
    # 128x192 的序列有 4/6 帧对齐失败，正是这个原因）。
    for scale in (0.5, 1.0):
        res = _estimate_at_scale(prev_rgb, cur_rgb, prev_road_prob, scale)
        if res[0] is not None:
            return res
        last = res
        # 角点够多但被熔断拦下时不再重试：那是真的"运动不合理"，
        # 换分辨率只会让熔断判据更松。
        if res[1] >= _ALIGN_MIN_INLIERS * 2:
            return res
    return last


def _estimate_at_scale(
    prev_rgb: np.ndarray,
    cur_rgb: np.ndarray,
    prev_road_prob: np.ndarray | None,
    scale: float,
) -> tuple[np.ndarray | None, int]:
    """在指定缩放比下估单应。返回 ``(H, n_inliers)``，失败时 ``H`` 为 None。"""
    h, w = prev_rgb.shape[:2]
    sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
    pg = cv2.resize(cv2.cvtColor(prev_rgb, cv2.COLOR_RGB2GRAY), (sw, sh),
                    interpolation=cv2.INTER_AREA)
    cg = cv2.resize(cv2.cvtColor(cur_rgb, cv2.COLOR_RGB2GRAY), (sw, sh),
                    interpolation=cv2.INTER_AREA)

    mask = np.zeros((sh, sw), dtype=np.uint8)
    if prev_road_prob is not None:
        rp = np.asarray(prev_road_prob, dtype=np.float32)
        if rp.shape[:2] != (h, w):
            rp = cv2.resize(rp, (w, h), interpolation=cv2.INTER_LINEAR)
        rp_s = cv2.resize(rp, (sw, sh), interpolation=cv2.INTER_AREA) >= 0.35
        mask[rp_s] = 255
    if int(np.count_nonzero(mask)) < 0.05 * sw * sh:
        # 路面概率给不出有效区域（首帧/全黑/无路面），退回下半幅。
        mask[:] = 0
        mask[sh // 2:, :] = 255

    pts = cv2.goodFeaturesToTrack(
        pg, maxCorners=120, qualityLevel=0.01,
        minDistance=max(4, int(round(12 * scale))), mask=mask,
    )
    if pts is None or len(pts) < _ALIGN_MIN_INLIERS:
        return None, int(0 if pts is None else len(pts))

    win = (15, 15)
    nxt, st_f, _ = cv2.calcOpticalFlowPyrLK(pg, cg, pts, None,
                                            winSize=win, maxLevel=2)
    if nxt is None:
        return None, 0
    back, st_b, _ = cv2.calcOpticalFlowPyrLK(cg, pg, nxt, None,
                                             winSize=win, maxLevel=2)
    if back is None:
        return None, 0

    fb = np.linalg.norm((pts - back).reshape(-1, 2), axis=1)
    good = ((st_f.ravel() == 1) & (st_b.ravel() == 1)
            & (fb < _ALIGN_FB_ERR_PX * scale))
    p0 = pts.reshape(-1, 2)[good]
    p1 = nxt.reshape(-1, 2)[good]
    if len(p0) < _ALIGN_MIN_INLIERS:
        return None, int(len(p0))

    H_s, inliers = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0 * scale)
    if H_s is None or inliers is None:
        return None, 0
    n_in = int(inliers.sum())
    if n_in < _ALIGN_MIN_INLIERS:
        return None, n_in

    # 半分辨率单应换回全分辨率：H_full = S^-1 @ H_s @ S
    S = np.diag([scale, scale, 1.0]).astype(np.float64)
    try:
        H_full = np.linalg.inv(S) @ H_s.astype(np.float64) @ S
    except np.linalg.LinAlgError:
        return None, n_in
    if not np.all(np.isfinite(H_full)):
        return None, n_in

    det = float(np.linalg.det(H_full[:2, :2]))
    if not (_ALIGN_DET_MIN <= abs(det) <= _ALIGN_DET_MAX):
        return None, n_in

    corners = np.array([[0.0, 0.0], [w - 1.0, 0.0],
                        [0.0, h - 1.0], [w - 1.0, h - 1.0]], dtype=np.float64)
    try:
        proj = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), H_full).reshape(-1, 2)
    except cv2.error:
        return None, n_in
    if not np.all(np.isfinite(proj)):
        return None, n_in
    max_shift = float(np.max(np.linalg.norm(proj - corners, axis=1)))
    if max_shift > _ALIGN_CORNER_SHIFT_FRAC * float(max(h, w)):
        return None, n_in
    # 亚像素"运动"是噪声，不是运动。为它做重采样只会引入插值模糊——实测在
    # "静止画面 + 逐帧噪声"的序列上，偶尔估出的非恒等矩阵会把 EMA 的峰值
    # 磨低，反而削弱平滑（Phase 3-A 的方差测试因此变 flaky）。0.35 px 的
    # 门限远低于任何真实车速在 30 fps 下的位移（1080p 上 1 m/s 约 3–5 px/帧）。
    if max_shift < 0.35:
        return None, n_in

    return H_full.astype(np.float32), n_in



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
        motion_align: bool = True,
    ) -> None:
        if not (0.0 < float(ema_alpha) <= 1.0):
            raise ValueError(f"ema_alpha 必须在 (0, 1] 内，收到 {ema_alpha!r}")
        self.recognizer = recognizer
        self.ema_alpha = float(ema_alpha)
        self.scene_cut_l1 = float(scene_cut_l1)
        self.motion_align = bool(motion_align)
        self.reset()

    def reset(self) -> None:
        """丢弃全部历史，下一次 ``process_frame`` 按首帧处理。"""
        self._r_ema: np.ndarray | None = None
        self._l_ema: np.ndarray | None = None
        self._unc_ema: np.ndarray | None = None
        self._sym_ema: np.ndarray | None = None
        self._prev_rgb_in: np.ndarray | None = None
        self._prev_road_prob: np.ndarray | None = None
        self._frame_idx = 0
        self._last_warped = False
        self._last_inliers = 0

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

        t_pre = time.perf_counter()
        r_prob_s, l_prob_s, s_cls_s, unc_s, lane_prob_s, sym_prob_s = rec._forward_probs(rgb_in)
        t_net = time.perf_counter()

        alpha = self.ema_alpha
        # 运动对齐：EMA 在概率层混合，而概率图是**当前帧**的坐标系。上一帧
        # 的 EMA 若按原坐标混进来，就相当于把标线粘在原地——车速一快就是
        # 双影。所以先把历史 warp 到当前视角再混。
        warp_H: np.ndarray | None = None
        inliers = 0
        if self.motion_align and alpha < 1.0 and self._prev_rgb_in is not None:
            warp_H, inliers = _estimate_road_homography(
                self._prev_rgb_in, rgb_in, self._prev_road_prob
            )
        warped = warp_H is not None
        valid_warp: np.ndarray | None = None
        if warped:
            valid_warp = self._warp_valid_mask(warp_H, r_prob_s.shape[-2:])

        if alpha < 1.0:
            r_prob_s = self._ema("_r_ema", r_prob_s, alpha, warp_H, valid_warp)
            l_prob_s = self._ema("_l_ema", l_prob_s, alpha, warp_H, valid_warp)
            unc_s = self._ema("_unc_ema", unc_s, alpha, warp_H, valid_warp)
            sym_prob_s = self._ema_symbol(sym_prob_s, alpha, warp_H, valid_warp)

        # 记录本帧的路面概率供下一帧提角点用。r_prob 是 (3, H, W)，取路面通道。
        if r_prob_s.ndim == 3 and r_prob_s.shape[0] > 1:
            self._prev_road_prob = np.ascontiguousarray(r_prob_s[1].astype(np.float32))
        else:
            self._prev_road_prob = None
        self._prev_rgb_in = rgb_in
        self._last_warped = warped
        self._last_inliers = int(inliers)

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
                "temporal_warped": bool(warped),
                "temporal_inliers": int(inliers),
            },
        )
        self._frame_idx += 1
        return out

    @staticmethod
    def _warp_valid_mask(H: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
        """warp 一张全 1 掩码，用来判定"哪些像素的历史是真实的"。

        投影会把上一帧视野外的区域填成 0。如果直接把这些 0 混进 EMA，画面
        边缘会出现一条"概率被拉低"的暗带——每一帧都拉低一次，边缘的标线
        就再也检不出来了。所以这些像素必须 100% 取当前帧。
        """
        h, w = int(hw[0]), int(hw[1])
        ones = np.ones((h, w), dtype=np.float32)
        valid = cv2.warpPerspective(ones, H, (w, h), flags=cv2.INTER_NEAREST,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        return valid >= 0.5

    def _ema(
        self,
        attr: str,
        cur: np.ndarray,
        alpha: float,
        warp_H: np.ndarray | None = None,
        valid_warp: np.ndarray | None = None,
    ) -> np.ndarray:
        prev = getattr(self, attr)
        if prev is None or prev.shape != cur.shape:
            setattr(self, attr, cur.astype(np.float32, copy=True))
            return cur

        hist = prev
        applied = False
        if warp_H is not None:
            h, w = int(cur.shape[-2]), int(cur.shape[-1])
            # 概率图可能是 (C, H, W) 或 (H, W)，统一搬到最后一维做一次 warp
            # 更快（实测 3 通道一次 0.83 ms，三次分开约 1.7 ms）。
            squeezed = hist.ndim == 2
            planes = hist[:, :, None] if squeezed else np.moveaxis(hist, 0, -1)
            try:
                wplanes = cv2.warpPerspective(
                    np.ascontiguousarray(planes), warp_H, (w, h),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                )
                # OpenCV 对 (H, W, 1) 输入可能回 (H, W) 而非 (H, W, 1)——
                # 单平面时别假设维度还在。
                if squeezed:
                    hist = wplanes if wplanes.ndim == 2 else wplanes[:, :, 0]
                else:
                    hist = np.moveaxis(wplanes, -1, 0)
                applied = True
            except cv2.error:
                # warp 失败就回退静态 EMA，绝不半途改语义。
                hist = prev
                applied = False

        blend = (alpha * cur.astype(np.float32) + (1.0 - alpha) * hist).astype(np.float32)
        if applied and valid_warp is not None and valid_warp.shape == blend.shape[-2:]:
            # 投影视野外的像素：历史不可信，整块取当前帧。
            keep_cur = ~valid_warp
            cur_f = cur.astype(np.float32)
            if blend.ndim == 3:
                blend[:, keep_cur] = cur_f[:, keep_cur]
            else:
                blend[keep_cur] = cur_f[keep_cur]
        setattr(self, attr, blend)
        return blend

    def _ema_symbol(
        self,
        cur: np.ndarray | None,
        alpha: float,
        warp_H: np.ndarray | None = None,
        valid_warp: np.ndarray | None = None,
    ) -> np.ndarray | None:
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
        return self._ema("_sym_ema", cur, alpha, warp_H, valid_warp)


__all__ = ["TemporalRoadTracker"]
