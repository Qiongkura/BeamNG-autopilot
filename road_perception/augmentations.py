"""跨域道路图像数据增强（V2）：等比例无拉伸裁剪、夜间暖光/运动模糊与强难负例模拟。

核心改进：
1. 保像素等距纵横比（Isotropic Aspect-Preserving Scale & Crop）：
   不再将 16:9 横图或 9:16 手机竖屏图硬压扁成固定比例，避免标线几何畸变；
2. 真实手机夜拍退化模拟：方向性快门运动模糊（模拟骑行/手持路面拖影）、
   钠灯暖黄偏色、路灯眩光光晕与树影斑驳，强化复杂街景抗误检能力；
3. CN-Road-V1 本土场景增强（默认关闭，概率 0 时行为与旧代码逐位一致）：
   彩色铺装（翠绿/砖红/浅蓝）与 9:16 竖屏裁窗，两者都对 ``symbol`` 同步生效。
"""
from __future__ import annotations

import math
import cv2
import numpy as np

from .contracts import (
    IGNORE_INDEX,
    SUB_DASHED_WHITE,
    SUB_DASHED_YELLOW,
    SUB_SOLID_WHITE,
    SUB_SOLID_YELLOW,
)

# 中国本土常见彩色铺装：慢行道/公园绿道、广场砖/自行车道、彩色沥青。
# 每项为 ``(累计概率上界, RGB)``，顺序即抽样区间，合计 1.0。
_PAVEMENT_TINTS: tuple[tuple[float, tuple[float, float, float]], ...] = (
    (0.55, (35.0, 135.0, 90.0)),
    (0.80, (155.0, 65.0, 55.0)),
    (1.00, (55.0, 110.0, 165.0)),
)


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
    """对 ``(rgb_u8, road_u8, line_u8, sub_u8[, symbol_u8])`` 执行保长宽比几何与夜拍退化增强。

    ``colored_pavement_p`` / ``portrait_9x16_p`` 默认 ``0.0``，即完全关闭；
    打开后才抽取额外随机数，因此旧调用在不传这两个参数时与历史实现逐位一致。
    ``yellow_p_paint`` 同构：默认 ``0.0`` 关闭，V4 拟用 ``0.25``。
    """

    def __init__(
        self,
        *,
        out_h: int = 448,
        out_w: int = 448,
        enable_perspective: bool = True,
        enable_photometric: bool = True,
        whiten_p: float = 0.0,
        colored_pavement_p: float = 0.0,
        portrait_9x16_p: float = 0.0,
        yellow_p_paint: float = 0.0,
    ):
        self.out_h = int(out_h)
        self.out_w = int(out_w)
        self.enable_perspective = bool(enable_perspective)
        self.enable_photometric = bool(enable_photometric)
        self.whiten_p = float(whiten_p)
        self.colored_pavement_p = float(colored_pavement_p)
        self.portrait_9x16_p = float(portrait_9x16_p)
        self.yellow_p_paint = float(yellow_p_paint)

    @staticmethod
    def _seed_from_state(rng: np.random.Generator, salt: int) -> int:
        """只读主 rng 的 PCG64 状态派生独立 seed，绝不推进它。"""
        state = int(rng.bit_generator.state["state"]["state"])
        return (state ^ int(salt)) & 0x7FFFFFFF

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

    def _yellow_paint(
        self,
        rgb: np.ndarray,
        line: np.ndarray,
        sub: np.ndarray,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """以 ``yellow_p_paint`` 概率把白漆染成国标暖黄漆（V4 夜间黄线干预）。

        ``_whiten_paint`` 的逆操作。中国城市道路的黄线覆盖率高得多（车道分隔
        黄实/虚线、路侧禁停黄线、路口导向黄网格），而训练池主力 comma10k 是
        欧美数据、几乎没有黄线，于是模型把夜间黄线读成"低置信白线"甚至漏检
        （实测见预注册 §10.11 与三张实拍图）。

        与 ``_whiten_paint`` 完全同构的三条纪律：

        1. **独立 seed**：``seed`` 由调用方从主 rng 的 PCG64 状态只读派生，
           本函数不消费调用方 rng——``yellow_p_paint=0`` 与 ``=0.25`` 两臂
           必须拿到完全相同的几何/光度随机数，否则配对实验不成立；
        2. **7x7 膨胀覆盖抗锯齿过渡带**：漆边有 1-2 px 落在 ``label != 1``
           的沥青里，只改核心会留一圈白边，等于给模型一条"黄线必带白边"
           的捷径；
        3. **只处理确实偏白的像素**：膨胀带里只取近中性/偏冷的像素，不把
           沥青也刷黄。

        ``line`` 值域 ``{0, 1, IGNORE_INDEX}``，只有 ``== 1`` 是真标线；
        用 ``> 0`` 会把旋转黑边（255）也染黄——这是本仓库的已知事故模式。
        ``sub`` 同步更新：白实 -> 黄实、白虚 -> 黄虚，其余子类（斑马线、
        箭头、``SUB_NONE``）一律不动，``IGNORE_INDEX`` 绝不污染。
        """
        rng = np.random.default_rng(int(seed))
        if rng.random() >= self.yellow_p_paint:
            return rgb, sub

        core = np.asarray(line) == 1
        if not core.any():
            return rgb, sub

        f = rgb.astype(np.float32)
        rb = f[..., 0] - f[..., 2]
        y_all = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
        # 同 _whiten_paint：膨胀 3 px 覆盖过渡带，但只处理确实是**漆**的像素。
        #
        # 这里不能只判色度。灰沥青 rgb≈70 也是中性（rb≈0），只按 `rb < 14`
        # 会把整条膨胀带的沥青一起染黄——那是在伪造标注，不只是难看。
        # 抗锯齿过渡带虽然被混进沥青，亮度仍显著高于路面：以核心平均亮度的
        # 0.62 倍为下限，既保住真实的过渡带，又把深灰沥青排除在外。
        core_luma = float(y_all[core].mean()) if core.any() else 0.0
        band = cv2.dilate(
            core.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1
        ) > 0
        rim = band & ~core & (rb < 14.0) & (y_all >= 0.62 * core_luma)
        target = core | rim
        if not target.any():
            return rgb, sub

        # 国标暖黄漆：R 高、G 中、B 低。(232, 178, 56) 在夜间钠灯下仍可辨，
        # 且不会像纯 (255,255,0) 那样在压暗增强后变成绿色。
        # 保留原亮度调制：以核心区平均亮度为基准做增益，暗处的黄线不该被
        # 提亮成人造发光条——那也会成为捷径。
        y = y_all
        mean_luma = core_luma if core_luma > 1e-3 else 1.0
        gain = float(np.clip(mean_luma / 150.0, 0.35, 1.30))
        paint = np.array([232.0, 178.0, 56.0], dtype=np.float32) * gain

        out = f.copy()
        # 核心全量替换成黄漆（保留一点点原亮度纹理，避免死板的纯色块）
        texture = np.clip(y[core][:, None] - mean_luma, -24.0, 24.0) * 0.35
        out[..., 0][core] = np.clip(paint[0] + texture[:, 0], 0.0, 255.0)
        out[..., 1][core] = np.clip(paint[1] + texture[:, 0], 0.0, 255.0)
        out[..., 2][core] = np.clip(paint[2] + texture[:, 0], 0.0, 255.0)
        # 过渡带只做部分混合，宽度自然衰减：越靠外染色越淡，不留硬边。
        rim_only = target & ~core
        if rim_only.any():
            for c in range(3):
                out[..., c][rim_only] = (
                    0.45 * f[..., c][rim_only] + 0.55 * paint[c])

        sub_out = np.asarray(sub).copy()
        # 只改白实/白虚；斑马线(5)/箭头(6)/none(0)/IGNORE(255) 全部原样。
        sub_out[core & (sub == SUB_SOLID_WHITE)] = SUB_SOLID_YELLOW
        sub_out[core & (sub == SUB_DASHED_WHITE)] = SUB_DASHED_YELLOW
        return np.clip(out, 0.0, 255.0).astype(np.uint8), sub_out

    def _apply_colored_pavement(
        self,
        rgb: np.ndarray,
        road: np.ndarray,
        line: np.ndarray,
        symbol: np.ndarray | None,
        seed: int,
    ) -> np.ndarray:
        """以 ``colored_pavement_p`` 概率把铺装路面染成中国本土彩色铺装。

        用独立 seed 驱动的生成器，不消费调用方 ``rng``（与 ``_whiten_paint``
        同一理由）：``colored_pavement_p=0`` 与 ``=1`` 两臂必须拿到完全相同的
        几何/光度随机数，配对实验才成立。

        只改 RGB，不碰任何掩码：``line == 1`` / ``symbol == 1`` 的标线像素
        一个字节都不改（标线是监督目标，改色会制造假捷径）。判断一律用
        ``== 1``，``IGNORE_INDEX=255`` 是旋转/填充黑边，``> 0`` 会把忽略区
        误当成标线。
        """
        rng = np.random.default_rng(int(seed))
        if rng.random() >= self.colored_pavement_p:
            return rgb

        paved = np.asarray(road) == 1
        paved &= np.asarray(line) != 1
        if symbol is not None:
            paved &= np.asarray(symbol) != 1
        marking = np.asarray(line) == 1
        if symbol is not None:
            marking |= np.asarray(symbol) == 1
        if marking.any():
            # 3x3 膨胀一次后从铺装里剔除，避免抗锯齿过渡带被染色污染标线边缘。
            rim = cv2.dilate(
                marking.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1
            ) > 0
            paved &= ~rim
        if int(np.count_nonzero(paved)) < 100:
            return rgb

        u = float(rng.random())
        tint = _PAVEMENT_TINTS[-1][1]
        for upper, rgb_tint in _PAVEMENT_TINTS:
            if u < upper:
                tint = rgb_tint
                break
        alpha = float(rng.uniform(0.28, 0.52))

        f = rgb.astype(np.float32)
        luma = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
        mean_luma = float(luma[paved].mean())
        # 保留原图亮度调制：以铺装区平均亮度为基准做增益，夜间路灯/树影仍自然。
        gain = np.clip(luma / max(mean_luma, 1.0), 0.35, 1.90)
        tint_arr = np.asarray(tint, dtype=np.float32)

        out = f.copy()
        target = tint_arr[None, :] * gain[paved][:, None]
        out[paved] = (1.0 - alpha) * f[paved] + alpha * target
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    def _portrait_crop(
        self,
        rgb: np.ndarray,
        road: np.ndarray,
        line: np.ndarray,
        sub: np.ndarray,
        symbol: np.ndarray | None,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """裁出 9:16（高宽比 1.6–1.9）竖屏窗口，优先保留画面中下部路面。

        只对横图生效；竖图直接原样返回（不裁）。
        """
        h, w = rgb.shape[:2]
        if w <= h:
            return rgb, road, line, sub, symbol
        aspect = float(rng.uniform(1.6, 1.9))
        ch = max(1, int(round(h * float(rng.uniform(0.82, 1.0)))))
        # 整数取整可能把比例推出 [1.6, 1.9]：先算出满足区间的宽度上下界，
        # 再夹取；区间为空（图太矮，ch < 5）时放弃裁窗，保持原图。
        cw_lo = int(math.ceil(ch / 1.9))
        cw_hi = int(math.floor(ch / 1.6))
        if cw_lo > cw_hi or cw_hi < 1:
            return rgb, road, line, sub, symbol
        cw = min(max(int(round(ch / aspect)), cw_lo), cw_hi)
        if cw >= w or cw < 1:
            return rgb, road, line, sub, symbol

        x_max = w - cw
        center_jitter = float(rng.uniform(-0.18, 0.18)) * 0.5 * x_max
        x0 = int(np.clip(round(0.5 * x_max + center_jitter), 0, x_max))

        # 纵向优先保留中下部路面：在下半幅里取三个候选窗，按 road == 1 的
        # 像素数挑最多的那个（并列时取更靠下的，给天空留更少空间）。
        # 候选数与顺序固定，随机数消耗量确定，两个配对臂可复现。
        y_max = h - ch
        jitter = float(rng.uniform(0.0, 0.18))
        candidates = sorted({
            int(round(y_max * frac))
            for frac in (0.55 + jitter, 0.78, 1.0)
        }, reverse=True)
        road_arr = np.asarray(road)
        best_y0 = candidates[0]
        best_road = -1
        for cand in candidates:
            road_px = int(np.count_nonzero(road_arr[cand:cand + ch, x0:x0 + cw] == 1))
            if road_px > best_road:
                best_road = road_px
                best_y0 = cand
        y0 = best_y0
        sl = slice(y0, y0 + ch), slice(x0, x0 + cw)
        return (
            np.ascontiguousarray(rgb[sl]),
            np.ascontiguousarray(road[sl]),
            np.ascontiguousarray(line[sl]),
            np.ascontiguousarray(sub[sl]),
            None if symbol is None else np.ascontiguousarray(symbol[sl]),
        )

    def _geometric(
        self,
        rgb: np.ndarray,
        road: np.ndarray,
        line: np.ndarray,
        sub: np.ndarray,
        rng: np.random.Generator,
        symbol: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        # 只有横图（w > h）才进入竖屏裁窗；竖图先短路，连概率判定都不抽随机数，
        # 因此 portrait_9x16_p 在纯竖图数据上严格退化为恒等变换。
        if self.portrait_9x16_p > 0.0 and rgb.shape[1] > rgb.shape[0] \
                and rng.random() < self.portrait_9x16_p:
            rgb, road, line, sub, symbol = self._portrait_crop(
                rgb, road, line, sub, symbol, rng
            )

        if rng.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1])
            road = np.ascontiguousarray(road[:, ::-1])
            line = np.ascontiguousarray(line[:, ::-1])
            sub = np.ascontiguousarray(sub[:, ::-1])
            if symbol is not None:
                symbol = np.ascontiguousarray(symbol[:, ::-1])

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
        if symbol is not None:
            symbol = cv2.resize(symbol, (nw, nh), interpolation=cv2.INTER_NEAREST)

        y0 = int(rng.integers(0, max(1, nh - self.out_h + 1)))
        x0 = int(rng.integers(0, max(1, nw - self.out_w + 1)))
        rgb = rgb[y0:y0 + self.out_h, x0:x0 + self.out_w]
        road = road[y0:y0 + self.out_h, x0:x0 + self.out_w]
        line = line[y0:y0 + self.out_h, x0:x0 + self.out_w]
        sub = sub[y0:y0 + self.out_h, x0:x0 + self.out_w]
        if symbol is not None:
            symbol = symbol[y0:y0 + self.out_h, x0:x0 + self.out_w]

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
            if symbol is not None:
                symbol = cv2.warpPerspective(
                    symbol, homog, (self.out_w, self.out_h),
                    flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE_INDEX,
                )
        return rgb, road, line, sub, symbol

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
        *,
        symbol: np.ndarray | None = None,
    ) -> tuple[np.ndarray, ...]:
        """执行增强。

        ``symbol is None`` 时返回历史 4 元组 ``(rgb, road, line, sub)``，旧调用
        完全兼容；传入 ``symbol`` 时返回 5 元组，第五通道走与 ``line`` 完全
        相同的翻转/缩放/裁剪/旋转，几何上严格对齐。

        白化 seed 由主 rng 的当前内部状态「只读」派生：读状态不推进 PCG64，
        因此 whiten_p=0 时主 rng 一比特都没动，与阶段 6 旧代码二进制等价，
        已有 Arm 0 权重可直接复用；whiten_p>0 时主 rng 也不推进，
        基线臂与干预臂的几何/光度增强逐样本严格一致（阶段 7 配对要求）。
        白化在 _geometric 之前：一是在原生 144x192 上做，3 px 足以覆盖黄边
        （放大 3.11-4.82x 后黄边会变成 4-8 px）；二是让后续双线性放大
        自然生成白线的抗锯齿边缘。

        CN-Road-V1 的两个新干预同样只在概率 > 0 时参与，且彩色铺装的判定
        seed 也只读不抽，叠加任意组合都不污染主随机流。
        """
        pavement_seed: int | None = None
        if self.colored_pavement_p > 0.0:
            pavement_seed = self._seed_from_state(rng, 0x2F9A3C11)
        yellow_seed: int | None = None
        if self.yellow_p_paint > 0.0:
            yellow_seed = self._seed_from_state(rng, 0x51F3A7B9)
        if self.whiten_p > 0.0:
            whiten_seed = self._seed_from_state(rng, 0x9E3779B97F4A7C15)
            rgb, sub = self._whiten_paint(rgb, line, sub, whiten_seed)
        # V4 黄漆：放在 whiten 之后，两者互斥使用（V4 只开黄漆不开白化），
        # 顺序固定使得同时开启时也是确定的。与 whiten 一样只读主 rng 状态。
        if yellow_seed is not None:
            rgb, sub = self._yellow_paint(rgb, line, sub, yellow_seed)
        rgb, road, line, sub, symbol = self._geometric(
            rgb, road, line, sub, rng, symbol)
        if self.enable_photometric:
            rgb = self._photometric(rgb, rng)
        if pavement_seed is not None:
            # 放在最后：染色的输入就是最终输出帧，标线像素在成品上与未染色
            # 臂逐字节一致，且只覆盖 road==1 的铺装区域。
            rgb = self._apply_colored_pavement(
                rgb, road, line, symbol, pavement_seed)
        if symbol is None:
            return rgb, road, line, sub
        return rgb, road, line, sub, symbol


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
