"""跨域道路图像数据增强（V2）：等比例无拉伸裁剪、夜间暖光/运动模糊与强难负例模拟。

核心改进：
1. 保像素等距纵横比（Isotropic Aspect-Preserving Scale & Crop）：
   不再将 16:9 横图或 9:16 手机竖屏图硬压扁成固定比例，避免标线几何畸变；
2. 真实手机夜拍退化模拟：方向性快门运动模糊（模拟骑行/手持路面拖影）、
   钠灯暖黄偏色、路灯眩光光晕与树影斑驳，强化复杂街景抗误检能力。
"""
from __future__ import annotations

import math
import cv2
import numpy as np

from .contracts import IGNORE_INDEX, SUB_SOLID_WHITE, SUB_SOLID_YELLOW


def _apply_motion_blur(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    ksize = int(rng.choice([5, 7, 9, 11]))
    angle = float(rng.uniform(0.0, 180.0))
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((ksize * 0.5 - 0.5, ksize * 0.5 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (ksize, ksize))
    s = float(kernel.sum())
    if s > 1e-6:
        kernel /= s
    return cv2.filter2D(img, -1, kernel)


class CrossDomainAugmentor:
    """对 ``(rgb_u8, road_u8, line_u8, sub_u8)`` 执行保长宽比几何与夜拍退化增强。"""

    def __init__(
        self,
        *,
        out_h: int = 448,
        out_w: int = 448,
        enable_perspective: bool = True,
        enable_photometric: bool = True,
        whiten_p: float = 0.0,
    ):
        self.out_h = int(out_h)
        self.out_w = int(out_w)
        self.enable_perspective = bool(enable_perspective)
        self.enable_photometric = bool(enable_photometric)
        self.whiten_p = float(whiten_p)

    def _whiten_paint(
        self,
        rgb: np.ndarray,
        line: np.ndarray,
        sub: np.ndarray,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """以 ``whiten_p`` 概率把黄漆渲染成白漆（阶段 7 颜色缺口干预）。

        用独立 seed 驱动的生成器，不消费调用方 ``rng``，保证干预臂与基线臂
        在 ``_geometric``/``_photometric`` 上取到完全相同的随机数。

        ``line`` 取自 ``BeamNGNoRoadDataset``，值域为 ``{0, 1, IGNORE_INDEX}``；
        只有 ``== 1`` 才是真标线。``> 0`` 会把旋转黑边（255）也当成标线。
        """
        rng = np.random.default_rng(int(seed))
        if rng.random() >= self.whiten_p:
            return rgb, sub
        core = np.asarray(line) == 1
        if not core.any():
            return rgb, sub

        f = rgb.astype(np.float32)
        rb = f[..., 0] - f[..., 2]
        # 黄漆边缘有 1-2 px 抗锯齿过渡落在 label!=2 的沥青里；只改核心会留黄边。
        # 膨胀 3 px 覆盖过渡带，但只处理确实偏黄的像素，避免给沥青刷白。
        band = cv2.dilate(
            core.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1
        ) > 0
        rim = band & ~core & (rb > 12.0)
        target = core | rim
        if not target.any():
            return rgb, sub

        # 三通道统一向亮度去饱和：只拉 R/B 会因 G 不动而把黄漆变成绿色。
        y = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
        out = f.copy()
        for c in range(3):
            out[..., c][target] = y[target] + 0.05 * (f[..., c][target] - y[target])
        # 只提亮核心，边缘不提亮——否则会造出一条人造发光白边捷径。
        lift = np.clip(200.0 - y[core], 0.0, 40.0)
        for c in range(3):
            out[..., c][core] = np.clip(out[..., c][core] + lift, 0.0, 255.0)

        sub_out = sub.copy()
        sub_out[core & (sub == SUB_SOLID_YELLOW)] = SUB_SOLID_WHITE
        return np.clip(out, 0.0, 255.0).astype(np.uint8), sub_out

    def _geometric(
        self,
        rgb: np.ndarray,
        road: np.ndarray,
        line: np.ndarray,
        sub: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if rng.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1])
            road = np.ascontiguousarray(road[:, ::-1])
            line = np.ascontiguousarray(line[:, ::-1])
            sub = np.ascontiguousarray(sub[:, ::-1])

        h, w = rgb.shape[:2]
        # 等比例缩放确保 1:1 像素各向同性（不压扁竖屏或宽屏图）
        base_scale = max(self.out_h / float(h), self.out_w / float(w))
        rand_zoom = float(rng.uniform(0.85, 1.55))
        sc = base_scale * rand_zoom
        nh = max(self.out_h, int(round(h * sc)))
        nw = max(self.out_w, int(round(w * sc)))

        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        road = cv2.resize(road, (nw, nh), interpolation=cv2.INTER_NEAREST)
        line = cv2.resize(line, (nw, nh), interpolation=cv2.INTER_NEAREST)
        sub = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_NEAREST)

        y0 = int(rng.integers(0, max(1, nh - self.out_h + 1)))
        x0 = int(rng.integers(0, max(1, nw - self.out_w + 1)))
        rgb = rgb[y0:y0 + self.out_h, x0:x0 + self.out_w]
        road = road[y0:y0 + self.out_h, x0:x0 + self.out_w]
        line = line[y0:y0 + self.out_h, x0:x0 + self.out_w]
        sub = sub[y0:y0 + self.out_h, x0:x0 + self.out_w]

        if self.enable_perspective and rng.random() < 0.55:
            angle = float(rng.uniform(-18.0, 18.0))
            zoom = float(rng.uniform(0.92, 1.10))
            mat_rot = cv2.getRotationMatrix2D((self.out_w * 0.5, self.out_h * 0.5), angle, zoom)
            src_q = np.array(
                [[0, 0], [self.out_w - 1, 0], [self.out_w - 1, self.out_h - 1], [0, self.out_h - 1]],
                dtype=np.float32,
            )
            jit = rng.uniform(-0.06, 0.06, size=(4, 2)).astype(np.float32)
            jit[:, 0] *= self.out_w
            jit[:, 1] *= self.out_h
            homog = cv2.getPerspectiveTransform(src_q, src_q + jit) @ np.vstack([mat_rot, [0.0, 0.0, 1.0]])

            rgb = cv2.warpPerspective(
                rgb, homog, (self.out_w, self.out_h),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
            )
            road = cv2.warpPerspective(
                road, homog, (self.out_w, self.out_h),
                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE_INDEX,
            )
            line = cv2.warpPerspective(
                line, homog, (self.out_w, self.out_h),
                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE_INDEX,
            )
            sub = cv2.warpPerspective(
                sub, homog, (self.out_w, self.out_h),
                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE_INDEX,
            )
        return rgb, road, line, sub

    def _photometric(self, rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        img = rgb.astype(np.float32)
        h, w = img.shape[:2]

        # 1) 色温白平衡偏移（重点覆盖夜间暖黄路灯与树荫冷色调）
        if rng.random() < 0.80:
            if rng.random() < 0.35:
                # 模拟城市夜间暖黄高压钠灯/LED 路灯色偏
                gains = np.array([rng.uniform(1.08, 1.35), rng.uniform(0.95, 1.12), rng.uniform(0.62, 0.85)], dtype=np.float32).reshape(1, 1, 3)
            else:
                gains = rng.uniform(0.78, 1.24, size=(1, 1, 3)).astype(np.float32)
            contrast = float(rng.uniform(0.72, 1.30))
            bias = float(rng.uniform(-24.0, 20.0))
            mean = img.mean(axis=(0, 1), keepdims=True)
            img = (img - mean) * contrast + mean * gains + bias

        # 2) 斑驳阴影
        if rng.random() < 0.45:
            smask = np.zeros((h, w), dtype=np.uint8)
            pts = np.column_stack([rng.integers(0, w, size=4), rng.integers(0, h, size=4)]).astype(np.int32)
            cv2.fillConvexPoly(smask, pts, 1)
            img[smask > 0] *= float(rng.uniform(0.30, 0.68))

        # 3) 夜间压暗与高 ISO 颗粒噪声
        if rng.random() < 0.38:
            gamma = float(rng.uniform(1.4, 2.7))
            scale_dark = float(rng.uniform(0.28, 0.68))
            img = np.power(np.clip(img / 255.0, 0.0, 1.0), gamma) * (scale_dark * 255.0)
            img += rng.normal(0.0, float(rng.uniform(4.0, 15.0)), size=img.shape).astype(np.float32)

        # 4) 路灯/湿滑路面高光反射光斑
        if rng.random() < 0.30:
            cx, cy = float(rng.uniform(0.1 * w, 0.9 * w)), float(rng.uniform(0.1 * h, 0.9 * h))
            rad = float(rng.uniform(0.06, 0.22)) * math.hypot(w, h)
            yy, xx = np.ogrid[:h, :w]
            glare = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / max(1.0, 2.0 * rad * rad)).astype(np.float32)
            img += glare[:, :, None] * float(rng.uniform(55.0, 140.0))

        out = np.clip(img, 0.0, 255.0).astype(np.uint8)
        # 5) 手机夜拍/骑行快门运动模糊（消除沥青路面纵向拖影误检）
        if rng.random() < 0.32:
            out = _apply_motion_blur(out, rng)
        return out

    def __call__(
        self,
        rgb: np.ndarray,
        road: np.ndarray,
        line: np.ndarray,
        sub: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # 白化 seed 由主 rng 的当前内部状态「只读」派生：读状态不推进 PCG64，
        # 因此 whiten_p=0 时主 rng 一比特都没动，与阶段 6 旧代码二进制等价，
        # 已有 Arm 0 权重可直接复用；whiten_p>0 时主 rng 也不推进，
        # 基线臂与干预臂的几何/光度增强逐样本严格一致（阶段 7 配对要求）。
        # 白化在 _geometric 之前：一是在原生 144x192 上做，3 px 足以覆盖黄边
        # （放大 3.11-4.82x 后黄边会变成 4-8 px）；二是让后续双线性放大
        # 自然生成白线的抗锯齿边缘。
        if self.whiten_p > 0.0:
            state = int(rng.bit_generator.state["state"]["state"])
            whiten_seed = (state ^ 0x9E3779B97F4A7C15) & 0x7FFFFFFF
            rgb, sub = self._whiten_paint(rgb, line, sub, whiten_seed)
        rgb, road, line, sub = self._geometric(rgb, road, line, sub, rng)
        if self.enable_photometric:
            rgb = self._photometric(rgb, rng)
        return rgb, road, line, sub


def resize_sample_fixed(
    rgb: np.ndarray,
    road: np.ndarray,
    line: np.ndarray,
    sub: np.ndarray,
    out_h: int,
    out_w: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """验证集保长宽比缩放填充（Pad with 0 / IGNORE_INDEX，绝不拉伸变形）。"""
    h, w = rgb.shape[:2]
    sc = min(out_h / float(h), out_w / float(w))
    nh = max(1, int(round(h * sc)))
    nw = max(1, int(round(w * sc)))
    r_rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    r_road = cv2.resize(road, (nw, nh), interpolation=cv2.INTER_NEAREST)
    r_line = cv2.resize(line, (nw, nh), interpolation=cv2.INTER_NEAREST)
    r_sub = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_NEAREST)

    pad_h = out_h - nh
    pad_w = out_w - nw
    top, bot = pad_h // 2, pad_h - pad_h // 2
    left, right = pad_w // 2, pad_w - pad_w // 2
    return (
        cv2.copyMakeBorder(r_rgb, top, bot, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0)),
        cv2.copyMakeBorder(r_road, top, bot, left, right, cv2.BORDER_CONSTANT, value=IGNORE_INDEX),
        cv2.copyMakeBorder(r_line, top, bot, left, right, cv2.BORDER_CONSTANT, value=IGNORE_INDEX),
        cv2.copyMakeBorder(r_sub, top, bot, left, right, cv2.BORDER_CONSTANT, value=IGNORE_INDEX),
    )
