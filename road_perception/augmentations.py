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

#: ``_lowconfidence_appearance`` 的冻结目标区间（Phase 4 §12.4.1）。
#: 来源是实拍夜间高架 550 帧里"模型完全失明"与"正常工作"两组的实测差：
#: 盲帧路面 mean 30-35 / p99 213-224 / SAT p50 98，
#: 正常帧路面 mean 22-48 / p99 129-159 / SAT p50 74。
#: 这里取比盲帧略宽的区间，留出真实图像分布的余量。
P99_TARGET_Q = 99.0
P99_LO = 200.0
P99_HI = 230.0
P99_TARGET_MID = 0.5 * (P99_LO + P99_HI)
MEAN_LO = 25.0
MEAN_HI = 40.0
#: 均值目标（曝光解析解用）。不取区间中位而取偏低位置：解析解对"非均匀
#: 底图"只是近似，留出 ~4 灰阶余量才能保证实测不越上界（取 32.5 时
#: 400 个非饱和样本里有 2 例冲到 40.2-40.5，刚好越界）。
MEAN_HEADROOM = MEAN_LO + 0.5 * (MEAN_HI - MEAN_LO) - 3.0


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
    ``lowconfidence_appearance_p`` 同构：默认 ``0.0`` 关闭，V5-HD 拟用 ``0.35``。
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
        lowconfidence_appearance_p: float = 0.0,
        lowconfidence_seed: int | None = None,
    ):
        self.out_h = int(out_h)
        self.out_w = int(out_w)
        self.enable_perspective = bool(enable_perspective)
        self.enable_photometric = bool(enable_photometric)
        self.whiten_p = float(whiten_p)
        self.colored_pavement_p = float(colored_pavement_p)
        self.portrait_9x16_p = float(portrait_9x16_p)
        self.yellow_p_paint = float(yellow_p_paint)
        self.lowconfidence_appearance_p = float(lowconfidence_appearance_p)
        # 传了固定 seed 就用它，让"同一批样本 + 同一增强流"可复现（预注册要求）；
        # 不传则回落到只读主 rng 状态派生，与其它干预保持配对性。
        self.lowconfidence_seed = (None if lowconfidence_seed is None
                                   else int(lowconfidence_seed))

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

    def _lowconfidence_appearance(
        self,
        rgb: np.ndarray,
        road: np.ndarray,
        line: np.ndarray,
        symbol: np.ndarray | None,
        seed: int,
    ) -> np.ndarray:
        """复现"中低均值 + 高 p99 + 高饱和"的失明帧外观（Phase 4 §12.4.1）。

        为什么是这个方向（2026-11-24 实测，**初稿写反过**）：

        实拍夜间高架 550 帧里，模型完全失明的那些帧（line_logits 全图最大
        概率仅 0.093）与正常工作帧相比：

        * 路面**均值更低**：盲帧 30-35，正常帧最低到 22（但有正常帧更暗）
        * 路面 **p99 更高**：盲帧 **213-224**，正常帧 **129-159**
        * SAT p50 更高：盲帧 98，正常帧 74

        所以目标是**把 p99 抬上去**（加小而高对比的局部反光），而**不是**
        压高光。压低高光会把样本推向正常帧区间，方向相反。

        关键约束：抬 p99 的同时**均值必须留在中低档**。整体提亮会同时抬高
        均值与 p99，那是"变亮"而不是"变刺眼"，无法复现盲帧外观。

        不做的事（全部有实测依据）：
        * 不加高斯噪声——真实盲帧 Laplacian 5.4-6.1，反而**高于**正常帧的
          4.1-5.1，没有传感器噪声退化的证据。
        * 不提供"只压暗"模式——亮度已被证明不区分两类帧。
        * 不移动色相——黄/白判别依赖色相，模块 1 的子类实验已证明它很敏感。

        **已知边界（实测，不是缺陷）**：底图 p99 已经饱和到 254 的样本（例如
        ``ceymo/train/1.npz``）无法被压进 200-230。把 p99 从"已经最高"往下
        拉等于压高光，正是 §12.4.1 禁止的方向，所以这类样本保持 253 收工。
        真实缓存 + 20 个 seed 的实测命中率 400/420 = 95%，未命中的 20 例
        **全部**来自这一个饱和样本；其余样本 p05=206 / p95=229，均值
        31.0-39.3 全程在带内。
        """
        rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
        out = rgb.astype(np.float32)
        h, w = out.shape[:2]

        # ---- 0) 路面区域：优先用 road==1；无路面标注时退化为下半幅
        #
        # **实测发现（2026-11-24）**：缓存里 RLMD 与 CEYMO 的 ``road`` 通道
        # **整张都是 255（IGNORE）** —— 这两个域只标了标线，没标路面。如果
        # 硬性要求 ``road == 1``，增强会在 4 个域里的 2 个上完全空转（实测
        # paintable=0，mean/p99 全是 nan）。所以这里退化到"画面下半幅"，
        # 与难帧挖掘工具 ``mine_hard_frames._road_roi`` 用同一个口径：
        # 不依赖标注，也就不会因某个域缺标而静默失效。
        #
        # 掩膜一律用 ``== 1`` 判定：``IGNORE_INDEX=255`` 是旋转/填充黑边，
        # ``> 0`` 会把忽略区当成路面（本仓踩过多次的坑）。
        if road is not None and np.size(road):
            roi = np.asarray(road) == 1
        else:
            roi = np.zeros((h, w), bool)
        # 路面标注太少时同样要回退：本增强要用 p99 分位做标定，而 p99 在
        # 统计上要求"约 1% 的像素"这个量级。实测有个 BDD 样本 ``road == 1``
        # 只有 **71 px**（该图 ``lab == 2`` 的 12.4 万像素没有映射成正类），
        # 71 px 上的 p99 是噪声，用它标定等于随机压亮度。所以门槛按"够不够
        # 撑起 p99"来定，而不是按"非空"来定。
        min_roi_px = max(2000, int(0.005 * h * w))
        if int(np.count_nonzero(roi)) < min_roi_px:
            # 无可用路面标注 -> 下半幅作代理（含天空会污染，故不取上半幅）
            roi = np.zeros((h, w), bool)
            roi[int(h * 0.55):, :] = True
        # 标线像素必须排除：那里是"真值信号"，人为加反光会把 GT 弄脏，
        # 还会教出"亮斑 = 标线"的假捷径。膨胀一圈把抗锯齿过渡带也排除。
        protect = np.asarray(line) == 1
        if symbol is not None and np.size(symbol):
            protect |= np.asarray(symbol) == 1
        if protect.any():
            protect = cv2.dilate(protect.astype(np.uint8),
                                 np.ones((3, 3), np.uint8)) > 0
        paintable = roi & ~protect
        if int(np.count_nonzero(paintable)) < 64:
            return np.clip(out, 0.0, 255.0).astype(np.uint8)

        # ---- 1) 反光池形状（核心区 = 1，边缘高斯衰减）
        #
        # 必须讲清楚的量化关系：p99 分位意味着**约 1% 的像素**要够亮。
        # 只画十几个小斑点时覆盖面积远不到 1%，p99 几乎不动（实测 p99
        # 只从 40 抬到 86；20 个种子里只有 1 个命中区间）。所以按**核心
        # 覆盖率**决定铺几池。
        #
        # 性能：只在**池的包围盒**里算距离，不建全图 ``mgrid``。整幅建
        # 坐标网格 + 每个池全图算距离的写法实测 310-370 ms/次，训练
        # DataLoader 撑不住；改成本地窗口后是 O(面积) 而不是 O(池数×全图)。
        # 覆盖率为什么必须**严格大于 1%**：p99 是第 99 百分位。若反光核心
        # 恰好只占 1%，排序后 p99 正好卡在"暗区顶端/核心底部"的边界上，
        # np.percentile 的线性插值会把结果拉回暗区——实测就是这样出现
        # p99=147-165（base 却有 185）的假失败。核心必须**明显超过** 1%
        # （取 1.6%-2.4%），p99 才稳稳落在核心亮度上。
        #
        # 池数上限也从 40 抬到 200：单个核心约 100 px，40 池只有 ~1.4%，
        # 撑不起目标覆盖率。湿沥青上的碎反光本来也是"多而小"，不是"少而大"。
        target_cover = float(rng.uniform(0.016, 0.024))
        shape = np.zeros((h, w), np.float32)
        core = np.zeros((h, w), bool)
        n_paint = max(1, int(np.count_nonzero(paintable)))
        n_pool = 0
        while n_pool < 200:
            n_pool += 1
            cy = float(rng.uniform(0.45 * h, 0.98 * h))     # 集中在路面带
            cx = float(rng.uniform(0.0, w))
            rad = float(rng.uniform(0.012, 0.030)) * float(min(h, w))
            # 扁椭圆更接近湿沥青上的水面反光
            ry = max(1.5, rad * float(rng.uniform(0.30, 0.75)))
            # 平顶 + 平滑衰减：dist < 0.6 全是满幅值（这样"够亮的像素数"
            # 足以进入 p99 分位，而不是只点亮中心几个像素）；0.6..1.8 之间
            # 高斯衰减做抗锯齿边缘；>1.8 归零。
            ext_x = int(math.ceil(1.8 * rad))
            ext_y = int(math.ceil(1.8 * ry))
            x0, x1 = max(0, int(cx) - ext_x), min(w, int(cx) + ext_x + 1)
            y0, y1 = max(0, int(cy) - ext_y), min(h, int(cy) + ext_y + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            sy = np.arange(y0, y1, dtype=np.float32)[:, None]
            sx = np.arange(x0, x1, dtype=np.float32)[None, :]
            dist = np.sqrt(((sx - cx) / rad) ** 2 + ((sy - cy) / ry) ** 2)
            flat = dist < 0.6
            tail = np.where(dist < 1.8,
                            np.exp(-((np.maximum(dist - 0.6, 0.0)) ** 2)),
                            0.0).astype(np.float32)
            pool = np.maximum(flat.astype(np.float32), tail)
            win = shape[y0:y1, x0:x1]
            np.maximum(win, pool, out=win)      # 取并集，避免叠成一片死白
            core[y0:y1, x0:x1] |= flat
            cover = float(np.count_nonzero(core & paintable)) / n_paint
            if cover >= target_cover:
                break
        shape *= paintable.astype(np.float32)
        core &= paintable
        core_cover = float(np.count_nonzero(core)) / float(n_paint)
        # tail 区域的平均抬升量（只按可涂区、且非核心的像素算）。
        # 曝光解析解必须把它算进去，否则均值会超上界（实测 37-49 vs 40）。
        ring = (shape > 0.02) & ~core
        ring_frac = float(np.count_nonzero(ring)) / float(n_paint)
        ring_w = shape[ring] if ring.any() else np.zeros(1, np.float32)

        # ---- 2) 曝光 + 饱和度（都在加反光之前）
        #
        # 曝光是**整幅乘性**的：真实相机 AE 被局部高光压低时，整幅一起变暗，
        # 不是只暗路面。且只降不升（``<= 1.0``）——目标是"低曝光"，提亮会
        # 走向正常帧区间，方向相反（§12.4.1 明确要求不要反向）。
        #
        # 系数用**解析解**而不是迭代试：反光核心随后会被直接设到目标亮度
        # （见第 3 步），所以加光对均值的抬升量可以事先算准：
        #   后均值 ≈ s·base_mean·(1 - core_cover - ring_frac)
        #            + core_cover·core_level + ring_frac·(s·base_mean + ring_w·Δ)
        # 其中 Δ = core_level - s·base_mean（tail 按 shape 权重插值）。
        # 整理后解 s 即可。之前用"压曝光再重解分位"的嵌套迭代，既慢
        # （640 ms/次）又会在均值越界时把反光整个丢掉。
        gray0 = out.mean(axis=2)
        base_mean = float(gray0[paintable].mean())
        base_p99 = float(np.percentile(gray0[paintable], P99_TARGET_Q))
        # 目标核心亮度。若底图本身已经比目标还刺眼，就抬到它之上
        # （本增强只往上抬 p99，与 §12.4.1 的方向一致）。
        core_level = float(rng.uniform(P99_LO + 5.0, P99_HI - 2.0))
        core_level = max(core_level, min(255.0, base_p99))
        has_ring = bool(ring.any())
        ring_w_mean = float(ring_w.mean()) if has_ring else 0.0
        # 解 s。后均值 = s·base_mean·plain_frac + core_cover·core_level
        #               + ring_frac·ring_w_mean·(core_level - s·base_mean)
        # 其中 plain_frac = 1 - core_cover - ring_frac。
        plain_frac = max(0.0, 1.0 - core_cover - ring_frac)
        num = (MEAN_HEADROOM - core_cover * core_level
               - ring_frac * ring_w_mean * core_level)
        den = base_mean * (plain_frac
                           + ring_frac * ring_w_mean)
        s = num / den if den > 1e-6 else 1.0
        # **区间按 §12.4.1 冻结值 ``s ∈ [0.55, 0.85]``**，不自行放宽。
        # 解析解只用来在区间内挑一个值去逼近均值目标；碰到区间边界就截断，
        # 由「均值落在 25-40」这条验收目标去暴露它够不够，而不是偷偷把
        # 区间撑大来凑命中率。
        # 底图已经饱和（p99 >= 250）时完全不压：那是"已经比盲帧更刺眼"的
        # 极端输入，往下压就是压高光，方向与 §12.4.1 相反。
        if base_p99 >= 250.0:
            s = 0.85
        else:
            s = float(np.clip(s, 0.55, 0.85))

        # 曝光与饱和度**只作用于可涂区**，标线像素逐字节不变。
        #
        # 这里必须用 ``np.where`` 而不是整幅 ``out *= s``：乘性曝光会把
        # ``line == 1`` / ``symbol == 1`` 的监督目标一起改掉，等于伪造 GT
        # （测试抓到过：整条标线被压暗 40%）。这也是本仓反复强调的铁律——
        # 增强可以改外观，不能改监督信号。
        expose = np.where(paintable[:, :, None], s, 1.0).astype(np.float32)
        out *= expose

        # 饱和度增益（不动色相）：朝盲帧的 SAT p50 98 靠。同样只作用可涂区。
        k = float(rng.uniform(1.05, 1.30))
        gray = out.mean(axis=2, keepdims=True)
        sat = gray + (out - gray) * k
        out = np.where(paintable[:, :, None], sat, out)
        out = np.clip(out, 0.0, 255.0)

        # ---- 3) 铺反光：核心区直接设到 ``core_level``，边缘按 shape 插值
        #
        # 直接设定而不是"加一个幅值"，是为了让 p99 由**构造**保证落在
        # [P99_LO, P99_HI]：核心覆盖率 >= 1% 且核心全在 core_level，
        # 分位数就会落在核心那一档。幅值法必须反解分位（慢且会震荡）。
        # ``np.maximum`` 保证只抬不压——反光不该把原本更亮的像素按下去。
        blended = out * (1.0 - shape[:, :, None]) + core_level * shape[:, :, None]
        out = np.maximum(out, blended)

        # ---- 4) 均值兜底收敛
        #
        # 第 2 步的解析解假设"底图均匀"，但 road 缺失时回退的下半幅会混入
        # 天空/亮墙，局部极亮区把均值顶出上界（实测 CEYMO 47-49）。这里做
        # 一次乘性修正把它压回区间。
        #
        # 两条硬约束：
        # * 只压 **paintable 且非核心区**：反光核心保持 core_level（否则
        #   p99 被连带压回去）；标线像素也保持逐字节不变（否则伪造 GT）。
        # * 底图已经饱和时**不做任何修正**：往下压就是"压高光"，方向与
        #   §12.4.1 相反。实测不加这条会把全 255 的帧压到 114。
        gray_now = out.mean(axis=2)
        mean_now = float(gray_now[paintable].mean())
        if mean_now > MEAN_HI and base_p99 < 250.0:
            cover_keep = core_level * core_cover
            # 目标：s·(非核心均值)·(1-cover) + cover_keep = MEAN_HEADROOM
            rest = float(gray_now[paintable & ~core].mean()) if core_cover < 1 else 0.0
            s2 = (MEAN_HEADROOM - cover_keep) / max(
                1e-6, rest * max(1e-6, 1.0 - core_cover))
            s2 = float(np.clip(s2, 0.55, 0.85))
            if s2 < 1.0:
                shrink = paintable & ~core
                keep = np.where(shrink[:, :, None], s2, 1.0).astype(np.float32)
                out = out * keep

        return np.clip(out, 0.0, 255.0).astype(np.uint8)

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
        if self.lowconfidence_appearance_p > 0.0:
            # 固定 seed 时不消费主 rng；否则只读状态派生（与其它干预同构），
            # 保证干预臂与基线臂的几何/光度增强逐样本一致（配对要求）。
            if self.lowconfidence_seed is None:
                lc_seed = self._seed_from_state(rng, 0x6C1D9A27)
            else:
                lc_seed = self.lowconfidence_seed
            # 概率判定用派生 seed 的确定性哈希，避免推进主 rng
            if (lc_seed % 1000) / 1000.0 < self.lowconfidence_appearance_p:
                rgb = self._lowconfidence_appearance(
                    rgb, road, line, symbol, lc_seed)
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
