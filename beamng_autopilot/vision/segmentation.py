"""Learning-based road/lane segmentation (inference + model definition).

Replaces the classic-CV colour thresholds of ``LaneDetector`` and
``estimate_pavement_edges`` with a small UNet trained on BeamNG.tech
annotation ground truth.  The model runs on plain RGB frames, so both the
Steam (window capture) and Tech (camera sensor) runtimes share it; when no
model file is present the caller falls back to the classic-CV pipeline.

Output masks are consumed by the existing geometry pipeline:
  * ``line_mask`` -> :func:`beamng_autopilot.vision.lanes._mask_to_markings`
    (connected components + ground back-projection + kind classification)
  * ``road_mask`` -> the off-road mask input of ``estimate_pavement_edges``
"""

from __future__ import annotations

import math
from pathlib import Path
import time

import cv2
import numpy as np
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from beamng_autopilot import config

N_CLASSES = 3
CLASS_NAMES = ["background", "asphalt", "line"]
_INFER_W, _INFER_H = 536, 403  # 训练分辨率
# 标线连通域最小面积：小于它的块视为路面纹理/阴影噪点（真实标线
# 在 536x403 上至少 ~150 px；远距离细线也能到几十 px，但形态细长，
# 由 max(cw, ch) >= 24 分支保留）。
_LINE_MIN_AREA_PX = 150

# 2026-11-19 预注册 T16_REALROAD_FARFIELD_GATE_PREREG：无 learned 支撑
# 候选的旋转不变形状判据（斜向细线用 bbox 长宽比会被误判 blob）。
_LINE_PCA_RATIO_MIN = 8.0
_LINE_POLYLINE_MIN_M = 3.0
#: 补洞路面口径下 on_road 的保留阈值（预注册 T16_REALROAD_ONROAD_PREREG）：
#: 实测真远场线 0.387–0.531，真·路外线恒 0.000；旧口径仍用 0.5。
_LINE_CAND_ONROAD_ALIGNED_MIN = 0.35

#: 同侧候选合并的最大横向间距（米）。**实测选定 1.0**（6 个 arm 全表，2026-09-30，
#: T16 §20）：1.0 m 下 **6/6 arm 过 0.70 角色门**（0.790…0.886），代价是身份率
#: 比关闭时低 0.011…0.034（而身份率在两种设置下都远低于 0.60 门，见 §18.5 的
#: 结构性上限）；0.5 m 时 5/6 过门（devdist-s44 0.693 贴门）。角色一致率是
#: near_/far_ 判对的比例（安全相关），故取 1.0。
#: 依据见 ``merge_close_candidates`` 的 docstring。
LINE_MERGE_MAX_GAP_M = 1.0
# Soil / gravel colour window (OpenCV HSV): warm hue, saturated enough and
# not in shadow.  Used only to keep the car on the PAVED surface - see
# ``strip_soil_from_road``.
_SOIL_HUE_MIN, _SOIL_HUE_MAX = 8, 35
_SOIL_SAT_MIN = 45
_SOIL_VAL_MIN = 60
# Strip soil from the drivable mask only when what is left is still a real
# paved surface.  Measured paved-share (fraction of the road mask that is
# NOT soil-coloured), 20 frames each:
#   paved road  : min 0.74, p10 0.87, p50 0.99
#   all-dirt    : p10 0.36, p50 0.66   (p90 1.00 = the soil detector found
#                 nothing to remove, so stripping is a no-op on those)
# 0.70 separates the two populations with margin, and it keeps the worst
# measured paved frame (0.752, a 14k px shoulder patch) strippable - a 0.80
# floor silently kept exactly the frames this exists for.
_SOIL_STRIP_MIN_PAVED_FRAC = 0.70
#: 亮度分段后处理的两条边界（预注册 T16_LIGHT_BANDING_POSTPROC_PREREG）。
#: ``_LIGHT_BAND_HIGH`` 是恒等式：1.20 * 212.5 = 255，相对外观判据在 8 位
#: 图像上不可能触发。``_LIGHT_BAND_LOW`` 来自预注册 1 判据 1/2 的实测区间。
_LIGHT_BAND_LOW = 170.0
_LIGHT_BAND_HIGH = 212.5
#: 低光新增组件的亮度对比下限（预注册 T16_LOWLIGHT_NEWCOMP_REL_PREREG）。
#: 组件亮度中位 / 路面亮度中位 低于此值即删（只作用于分段新放行的组件）。
#: 1.40 由 S8（训练站）选定：假线 100% 清除、真线保留 99.8%，且落在
#: 真线 p10(1.46) 与假线 p90(1.34) 之间的空隙里。
_REL_MIN_REF = 20.0


def snow_or_soil_mask(frame_rgb: np.ndarray) -> np.ndarray:
    """Warm, saturated ground (soil / gravel / sand) in the frame."""
    hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
    H = hsv[:, :, 0]
    S = hsv[:, :, 1]
    V = hsv[:, :, 2]
    return ((H >= _SOIL_HUE_MIN) & (H <= _SOIL_HUE_MAX)
            & (S > _SOIL_SAT_MIN) & (V > _SOIL_VAL_MIN))


def strip_soil_from_road(road: np.ndarray,
                         frame_rgb: np.ndarray,
                         route_is_dirt: bool = False) -> np.ndarray:
    """Keep the paved surface only; dirt is road on dirt ROUTES only.

    The model calls the dirt shoulder beside a paved road "asphalt"
    (measured on the 2026-09-18 east_coast run: up to 24.8% of the road
    mask was soil, a single 14k px patch joined to the road core).  The
    car must stay on the PAVED surface, so soil-coloured pixels are
    removed from the drivable mask.

    Whether dirt counts as road is a property of the ROUTE
    (AGENTS.md「驾驶约束」3), not of one frame's pixel share.  The old
    per-frame escape hatch (skip stripping when the paved share fell
    below 0.70) was measured live and removed: on the east_coast bend the
    mask cut off mid-road, the paved share dropped to 0.40, the strip was
    skipped, and the drivable layer - dirt included - walked the car off
    the pavement while ``lane=sensor`` (2026-09-19 14:31, 40 frames off
    the road).  ``route_is_dirt=True`` (the explicit --dirt-route opt-in
    for a genuine dirt route) returns the mask untouched; the default
    strips unconditionally.
    """
    m = np.asarray(road, dtype=bool)
    if not m.any() or route_is_dirt:
        return m
    soil = snow_or_soil_mask(frame_rgb)
    paved = m & ~soil
    if not paved.any():
        # Nothing paved survived: on a paved route this is a mask
        # failure, and returning the soil-included mask would let the
        # drivable layer claim the dirt is road.  Return an EMPTY mask
        # so the strict fail-closed path (no road evidence -> no
        # candidate) owns it instead.
        return paved
    return paved


def iou_from_accum(inter: np.ndarray, union: np.ndarray) -> np.ndarray:
    """由全局累加的 inter/union 计算各类 IoU，未出现的类别记 0。

    旧写法逐帧 ``inter / union if union else 1.0`` 再平均：对稀疏类
    （标线）几乎每帧 union==0，被记成满分，line IoU 被显著虚高。
    全局累加只对真实存在的类别给分：``IoU = total_inter /
    total_union``，全程没有该类别则记 0。
    """
    inter = np.asarray(inter, dtype=np.float64)
    union = np.asarray(union, dtype=np.float64)
    present = union > 0
    ious = np.zeros_like(inter)
    ious[present] = inter[present] / union[present]
    return ious


def prob_average(prob_a: np.ndarray, prob_b: np.ndarray) -> np.ndarray:
    """两路同形状概率图的平均（TTA / 同折多种子集成的公共算子）。

    概率在 softmax 之后平均、再 argmax，避免把两路的硬掩码做多数投票
    （硬投票会丢掉置信度，且在细线上放大量化误差）。形状不一致直接
    报错，不做静默广播。
    """
    a = np.asarray(prob_a, dtype=np.float32)
    b = np.asarray(prob_b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"概率图形状不一致: {a.shape} vs {b.shape}")
    return 0.5 * (a + b)


def tta_flip_average(prob_a: np.ndarray, prob_b: np.ndarray) -> np.ndarray:
    """水平翻转 TTA 的概率平均（同上算子的具名入口，保留兼容）。"""
    return prob_average(prob_a, prob_b)


def fill_interior_holes(mask: np.ndarray, *, seal_bottom: bool = False
                        ) -> np.ndarray:
    """Fill every background region fully enclosed by ``mask``.

    A background region touching the frame border is outside the mask; a
    region that never reaches the border is a hole in it.

    ``seal_bottom`` treats the BOTTOM edge as a wall instead of an
    opening.  A painted line runs off the bottom of the frame by
    construction (the camera looks down the road) and the marking is a
    non-road groove in the road mask, so that groove is connected to the
    outside ONLY through the bottom edge.  With four-sided padding the
    flood pours back up the groove and the hole is never closed -- measured
    on 40 proving frames, 38 of 38 dropped real line components had this
    function add exactly 0 px.  Sealing the bottom lets the road on both
    sides of the groove close over it (true-line ``inside`` 0.34-0.42 ->
    1.00) while a region reaching the LEFT or RIGHT edge -- the road's own
    outside, a kerb, a verge -- still counts as outside (false-line
    ``inside`` stays 0.46-0.47).

    Default ``False`` keeps the original four-sided semantics untouched;
    only :func:`constrain_line_to_road` asks for the sealed variant.
    """
    m = np.asarray(mask, dtype=np.uint8)
    h, w = m.shape
    if not seal_bottom:
        padded = np.zeros((h + 2, w + 2), np.uint8)
        padded[1:-1, 1:-1] = m
        ff = padded.copy()
        cv2.floodFill(ff, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 2)
        holes = ff[1:-1, 1:-1] == 0
        return np.maximum(m, holes.astype(np.uint8)).astype(bool)
    # top / left / right padded with background, bottom left as a wall
    padded = np.zeros((h + 1, w + 2), np.uint8)
    padded[1:, 1:-1] = m
    ff = padded.copy()
    cv2.floodFill(ff, np.zeros((h + 3, w + 4), np.uint8), (0, 0), 2)
    holes = ff[1:, 1:-1] == 0
    return np.maximum(m, holes.astype(np.uint8)).astype(bool)


# A line COMPONENT is kept whole when at least this share of its pixels
# lie on the (dilated) road region, and dropped when it lies mostly off
# it.  Measured 2026-09-21 on a hand-labeled town frame: the one real
# centre line was 60% inside the road mask (its far end outruns it) while
# five model-invented lines were 100% inside and matched the human label
# 0% - a pixel-wise intersection therefore deleted 40% of the real line
# and none of the false ones, dropping line IoU from 0.42 (raw) to 0.22.
LINE_ROAD_KEEP_FRAC = 0.5
# Second tier: a line-SHAPED stroke (long and thin) is kept down to this
# inside-fraction.  Chosen on 40 held-out hand-labeled frames, not on one.
LINE_ROAD_ELONGATED_FRAC = 0.25
# How much of the road mask must survive at all for the constraint to run.
LINE_ROAD_MIN_MASK_FRAC = 0.005


def filter_line_shape(line: np.ndarray, *, min_area: int | None = None,
                      min_long: int | None = None,
                      min_ratio: float | None = None) -> np.ndarray:
    """Stage 4: keep line components that look like paint, not specks.

    A real painted line (including a dashed fragment) is a long thin
    stroke; texture / shadow specks are small blobs.  A component is kept
    when it is big enough (``_LINE_MIN_AREA_PX``) or clearly elongated.

    ``min_area`` / ``min_long`` / ``min_ratio`` 与 ``BEAMNG_LINE_SHAPE`` 只用于
    **单因子测量**（默认 None = 生产常量，行为不变）：
    ``BEAMNG_LINE_SHAPE=off`` 整条形状过滤关掉（消融），
    ``BEAMNG_LINE_SHAPE_AREA`` / ``_LONG`` / ``_RATIO`` 覆盖三个判据。
    实测记录见 `docs/T14_CANDIDATE_FAILURE_ATTRIBUTION_20260926.md` §7。
    """
    _mode = os.environ.get("BEAMNG_LINE_SHAPE", "on").lower()
    if _mode in ("0", "off"):
        return np.asarray(line, dtype=bool)
    if min_area is None and os.environ.get("BEAMNG_LINE_SHAPE_AREA"):
        min_area = int(float(os.environ["BEAMNG_LINE_SHAPE_AREA"]))
    if min_long is None and os.environ.get("BEAMNG_LINE_SHAPE_LONG"):
        min_long = int(float(os.environ["BEAMNG_LINE_SHAPE_LONG"]))
    if min_ratio is None and os.environ.get("BEAMNG_LINE_SHAPE_RATIO"):
        min_ratio = float(os.environ["BEAMNG_LINE_SHAPE_RATIO"])
    min_area = _LINE_MIN_AREA_PX if min_area is None else int(min_area)
    min_long = 20 if min_long is None else int(min_long)
    min_ratio = 2.5 if min_ratio is None else float(min_ratio)
    line = np.asarray(line, dtype=bool)
    if not line.any():
        return line
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        line.astype(np.uint8), 8)
    if n <= 1:
        return np.zeros_like(line)
    # 判据一个字没改，但不再"每块扫一遍全帧"（`keep[labels == i] = True`）：
    # 掩码碎成上千块时那会从 ~2 ms 冲到 100 ms 以上——实测（2026-09-25）
    # 后处理 p95 = 121 ms 里绝大部分就是这种全帧扫描，而驾驶 deadline 看 p95。
    # 长短边直接取连通域包围盒（与原来的像素极值等价）。
    area = stats[:, 4].astype(np.int64)
    cw = stats[:, 2].astype(np.int64)
    ch = stats[:, 3].astype(np.int64)
    long_side = np.maximum(cw, ch)
    short_side = np.minimum(cw, ch)
    keep_ids = (area >= min_area) | (
        (long_side >= min_long) & (short_side >= 2)
        & (long_side >= min_ratio * short_side))
    keep_ids[0] = False                    # 0 号是背景，永远不保留
    return keep_ids[labels]


def constrain_line_to_road(line: np.ndarray, road: np.ndarray,
                           ksize: int = 7,
                           keep_frac: float = LINE_ROAD_KEEP_FRAC,
                           elongated_frac: float | None =
                           LINE_ROAD_ELONGATED_FRAC,
                           ) -> np.ndarray:
    """Keep the line pixels that lie on the road surface.

    The model calls bright paint NOT asphalt, so the road mask carries
    holes exactly along the markings (measured on the east_coast 300 s
    run: 97.6% of the road-mask hole pixels sit on the line class).
    Intersecting the line mask with the dilated road mask therefore ate
    the marking's core and left a hollow outline - 56.8% of every marking
    went missing (2965 px -> 1281 px per frame), which then fragmented
    into the short thin strokes the pairing gates reject.

    Paint enclosed by road IS on the road, so the road mask's interior
    holes are filled before the containment test.  The false lines this
    constraint exists for - grass edges, walls, stones - sit OUTSIDE the
    road region and are still rejected.

    The test is per COMPONENT, not per pixel: a line that runs off the
    end of the road mask keeps its whole stroke (the mask simply stopped),
    while a stroke lying mostly off the road - grass edge, kerb, stone -
    is dropped even if a few of its pixels touch the road.  See
    ``LINE_ROAD_KEEP_FRAC`` for the measurement that forced this.

    ``elongated_frac=None`` disables the second tier completely (only
    components reaching ``keep_frac`` survive).  A NUMERIC value is the
    lower bound the second tier allows, so ``0.0`` is not an off-switch -
    it lets every component through that tier (plan T01).
    """
    m = np.asarray(line, dtype=bool)
    if not m.any():
        return m
    road_b = np.asarray(road, dtype=bool)
    if float(road_b.mean()) < LINE_ROAD_MIN_MASK_FRAC:
        # No usable road evidence at all: the constraint cannot judge.
        return m
    rd = fill_interior_holes(road_b, seal_bottom=True).astype(np.uint8)
    rd = cv2.dilate(rd, cv2.getStructuringElement(
        cv2.MORPH_RECT, (int(ksize), int(ksize)))).astype(bool)
    # Rows the road mask never reached are not evidence about anything: a
    # line whose far end runs past the mask's own horizon must not be
    # judged on that end, or a model that predicts the line further than
    # the road loses every stroke (measured 2026-09-21: one checkpoint's
    # whole line output scored 0.43 raw and vanished entirely under a
    # plain per-component fraction).
    rows_known = rd.any(axis=1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        m.astype(np.uint8), 8)
    if n <= 1:
        return np.zeros_like(m)
    # 判据逐块等价，但**一次直方图**就把"每块多少像素 / 其中多少在已知行内 /
    # 多少在膨胀路面内"算完，不再每块扫全帧。实测（2026-09-25）：漆线掩码
    # 碎掉的帧上块数上千，原来的循环把这个 stage 从 ~2 ms 推到 59 ms/帧，
    # 整条链的 p95 = 121 ms 就是它撑起来的；驾驶 deadline 看的就是 p95。
    on_road = np.bincount(labels[rd].ravel(), minlength=n)
    if rows_known.all():
        judged = np.bincount(labels.ravel(), minlength=n)
    else:
        judged = np.bincount(labels[rows_known].ravel(), minlength=n)
    n_judged = judged.astype(np.float64)
    inside = np.divide(on_road.astype(np.float64),
                       np.maximum(n_judged, 1.0))
    keep_ids = np.zeros(n, bool)
    # 一行已知像素都没有的块 -> "无法判断" -> 整块保留（原实现的同一分支）
    keep_ids[1:] = (n_judged[1:] <= 0) | (inside[1:] >= float(keep_frac))
    # Second tier: a clearly LINE-SHAPED stroke that is partly on the
    # road survives.  Without it a checkpoint whose lines run mostly
    # just outside the road mask loses its entire output (measured:
    # components at 0.43 / 0.33 / 0.44 -> line IoU 0.0 where the raw
    # mask scored 0.43), and paint is exactly the class that runs off
    # the end of a truncated road mask.
    if elongated_frac is not None:
        cw = stats[:, 2].astype(np.int64)
        ch = stats[:, 3].astype(np.int64)
        long_side = np.maximum(cw, ch)
        short_side = np.minimum(cw, ch)
        shape_ok = ((long_side >= 20) & (short_side >= 1)
                    & (long_side >= 2.5 * short_side))
        cand = ((~keep_ids) & (n_judged > 0)
                & (inside >= float(elongated_frac)))
        keep_ids |= cand & shape_ok
    keep_ids[0] = False                # 0 号是背景，永远不保留
    return keep_ids[labels]


class _Adapter(nn.Module):
    """零初始化的低秩旁路（Stage 4h，预注册
    T16_P4_TRAINING_STAGE4H_PREREG_20261115）。

    并联在编码器 block 的**第一个** 3×3 卷积旁：``x + up(down(x)) * scale``。
    第二层权重零初始化 ⇒ ``scale=0`` 或初始状态下输出**逐位等于**原 block，
    所以旧 checkpoint 照旧能加载、默认行为不变。

    为什么需要：proving 池线宽中位 12.0 px、utah_late 留出 27.5 px，
    混练让模型把"画宽"先验外溢到宽线域（B 折 precision −3.0 pp、
    recall 持平、预测线像素 1.14–1.43× 真值）。把 proving 侧的尺度
    修正隔离在低秩旁路里，原权重路径保持原域行为。
    """

    def __init__(self, cin: int, cout: int, rank: int = 4):
        super().__init__()
        r = max(1, int(rank))
        self.down = nn.Conv2d(cin, r, 1, bias=False)
        self.up = nn.Conv2d(r, cout, 3, padding=1, bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale == 0.0:
            return x
        return x + self.up(self.down(x)) * float(self.scale)


class SegUNet(nn.Module):
    """Lightweight UNet: 3 encoder blocks + skip connections (~1.3M params).

    ``width`` 是通道宽度倍数，供"容量"对照用（第 5 轮之后的下一条杠杆：
    数据因子与训练预算都已测到回报边界，剩下的模型侧变量就是容量/结构）。
    **``width=1.0`` 与原版逐位一致**（同样的层名与通道数），所以已有
    checkpoint 照旧能加载；这就是默认值，不改变任何现有行为。

    ``adapters=True``（Stage 4h，默认关闭）：在编码器 e1/e2/e3 的第一个
    3×3 卷积后并联零初始化低秩旁路。关闭时**不创建任何新参数**，
    状态字典与旧 checkpoint 完全一致。
    """

    def __init__(self, in_channels: int = 3, n_classes: int = N_CLASSES,
                 width: float = 1.0, arch: str = "plain",
                 adapters: bool = False, adapter_rank: int = 4):
        super().__init__()
        self.width = float(width)
        self.arch = str(arch or "plain")
        self.use_adapters = bool(adapters)
        if self.arch not in ("plain", "strip"):
            raise ValueError(f"未知 SegUNet arch: {self.arch!r}")

        def _c(base: int) -> int:
            # 通道数必须是整数：取整后下限 8，避免小宽度把通道压到 0
            return max(8, int(round(base * self.width)))

        def _blk(cin, cout):
            if self.arch == "strip":
                # 条带先验（轻量版）：3×3 后接 1×k / k×1 非对称卷积，
                # 沿行/列方向聚合细长结构（车道线/护栏），感受野各向异性
                # 且参数只多 ~6%（9+5+5 vs 9+9 个权重/通道对）。
                return nn.Sequential(
                    nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(cout, cout, (1, 5), padding=(0, 2)),
                    nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                    nn.Conv2d(cout, cout, (5, 1), padding=(2, 0)),
                    nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True))

        self.e1 = _blk(in_channels, _c(32))
        self.e2 = _blk(_c(32), _c(64))
        self.e3 = _blk(_c(64), _c(128))
        self.pool = nn.MaxPool2d(2)
        self.mid = _blk(_c(128), _c(128))
        self.up2 = nn.ConvTranspose2d(_c(128), _c(64), 2, stride=2)
        self.d2 = _blk(_c(64) + _c(128), _c(64))   # up2 + skip e3
        self.up1 = nn.ConvTranspose2d(_c(64), _c(32), 2, stride=2)
        self.d1 = _blk(_c(32) + _c(64), _c(32))    # up1 + skip e2
        self.up0 = nn.ConvTranspose2d(_c(32), _c(16), 2, stride=2)
        self.d0 = _blk(_c(16) + _c(32), _c(32))    # up0 + skip e1
        self.head = nn.Conv2d(_c(32), n_classes, 1)
        # Stage 4h：编码器旁路（零初始化 ⇒ 初始输出逐位等于原模型）。
        # 输入是 block **输出**（不是原始图像），所以第一层通道数用 cout。
        if self.use_adapters:
            self.ad_e1 = _Adapter(_c(32), _c(32), adapter_rank)
            self.ad_e2 = _Adapter(_c(64), _c(64), adapter_rank)
            self.ad_e3 = _Adapter(_c(128), _c(128), adapter_rank)

    def set_adapter_scale(self, scale: float) -> None:
        """按域切换旁路强度（0 = 完全走原权重路径）。"""
        for name in ("ad_e1", "ad_e2", "ad_e3"):
            mod = getattr(self, name, None)
            if mod is not None:
                mod.scale = float(scale)

    def forward(self, x):
        x1 = self.e1(x)
        if self.use_adapters:
            x1 = self.ad_e1(x1)
        x2 = self.e2(self.pool(x1))
        if self.use_adapters:
            x2 = self.ad_e2(x2)
        x3 = self.e3(self.pool(x2))
        if self.use_adapters:
            x3 = self.ad_e3(x3)
        m = self.mid(self.pool(x3))
        # 上采样结果对齐 skip 连接尺寸（输入奇数尺寸时池化会差 1px）
        u2 = F.interpolate(self.up2(m), size=x3.shape[-2:],
                           mode="bilinear", align_corners=False)
        d2 = self.d2(torch.cat([u2, x3], dim=1))
        u1 = F.interpolate(self.up1(d2), size=x2.shape[-2:],
                           mode="bilinear", align_corners=False)
        d1 = self.d1(torch.cat([u1, x2], dim=1))
        u0 = F.interpolate(self.up0(d1), size=x1.shape[-2:],
                           mode="bilinear", align_corners=False)
        d0 = self.d0(torch.cat([u0, x1], dim=1))
        return self.head(d0)


_ACTIVE_MAP: str | None = None


def set_active_map(name: str | None) -> None:
    """登记当前关卡，default_model_path 据此优先选按地图专家模型。

    布局：logs/m5_seg/seg_model/by_map/<地图名>/best.pt（不存在则回退
    基础 best.pt）。必须在 Segmenter 初始化之前调用（connector 构造
    时自动登记）。
    """
    global _ACTIVE_MAP
    _ACTIVE_MAP = name


def default_model_path() -> Path | None:
    """按地图专家模型优先（by_map/<map>/best.pt），回退基础 best.pt。

    不静默回退到任何研究 checkpoint：部署权重缺失必须 fail-closed
    （Segmenter 抛 FileNotFoundError → 感知禁用），否则一次文件丢失就会
    让全部默认路径悄悄换成一个未过晋级门的模型（2026-11-05 复核）。
    """
    base = config.LOGS_DIR / "m5_seg" / "seg_model"
    if _ACTIVE_MAP:
        by_map = base / "by_map" / _ACTIVE_MAP / "best.pt"
        if by_map.is_file():
            return by_map
    p = base / "best.pt"
    return p if p.is_file() else None


def _single_valued_world(worlds, pos2, left, heading: float) -> np.ndarray:
    """把若干条平行折线压成一条单值折线（同站只留一个横向值）。

    为什么（2026-12-04 实测）：``np.concatenate`` 两条相距 0.4-2.0 m 的平行
    笔画后，下游 ``_boundary_projection`` 按纵向站排序，横向在两条线之间来回
    跳，``_boundary_jaggedness`` 把它读成锯齿（阈值 0.45）并整块丢弃。按站分
    桶取横向中位数后，配对器看到的是一条笔画而不是锯齿。852 帧部署域：paired
    37.4%→49.8%、in_lane 72.8%→74.8%、|lat|p90 1.80→1.70、宽度 p90 53→5.29。

    ``pixels`` 不走这里——它必须保持并集，否则像素级审计看不到被合并的像素。
    """
    fwd = np.array([math.cos(heading), math.sin(heading)])
    # A second merge may mix ground-plane detections with XYZ polylines
    # returned by the first merge. Only observed heights contribute to Z.
    rel = np.concatenate([w[:, :2] for w in worlds], axis=0) - pos2
    s_all = rel @ fwd
    lat_all = rel @ left
    bins = np.round(s_all / 0.5).astype(np.int64)
    pts = [(float(np.median(s_all[bins == b])),
            float(np.median(lat_all[bins == b]))) for b in np.unique(bins)]
    pts = np.asarray(sorted(pts), dtype=float)
    flat = pos2 + pts[:, 0:1] * fwd + pts[:, 1:2] * left
    heights = [w[:, 2] for w in worlds if w.shape[1] > 2]
    z_med = float(np.median(np.concatenate(heights))) if heights else 0.0
    return np.column_stack([flat, np.full(len(flat), z_med, dtype=float)])


def merge_close_candidates(markings, *, pos=None, heading=None,
                           max_gap_m: float = LINE_MERGE_MAX_GAP_M,
                           enable: bool | None = None,
                           debug: dict | None = None) -> tuple:
    """同侧、横向间距 < ``max_gap_m`` 的候选合并成一条（**参考无关**）。

    为什么（2026-09-30 实测，T16 §18.5 路线 b）：未匹配候选里 **15–23% 与同侧
    1.5 m 内的已匹配候选成对出现**（同一根线被切成两条、或线旁多出一条），
    合并规则**不需要真值**（只看横向位置）。**5 个 checkpoint 的实测**（半径扫描，
    T16 §19）：

    | 半径 | 身份率变化 | 角色一致率变化 | 过 0.70 角色门的 arm |
    |---|---|---|---|
    | 0.5 m | −0.006…−0.033 | +0.07…+0.10 | 5/6 |
    | 1.0 m（生产默认） | −0.011…−0.034 | **+0.14…+0.27** | **6/6**（0.790…0.886） |

    即：**合并是"角色杠杆"而不是"身份杠杆"**——离线"只删未匹配、保留已匹配"
    的账（身份 +0.04）是**参考相关**的假设，提取器没有真值，做不到；实际合并会
    把"两条各自匹配不同参考的近邻线"并成一条（M 与 R 同时减），所以身份率不升
    反微降。角色一致率大幅上升是因为同侧多画一条正是 near_/far_ 判错的来源
    （§18.5）。默认取 0.5 m：角色明显改善、身份代价最小。

    为什么不是别的便宜路线（同一次测量里被否掉）：
    * "候选必须落在**模型自己的路面掩码**上"（surface gate）会连 84% 的**已匹配**
      候选一起丢——模型的路面掩码沿漆线有洞（`gate_line_candidates` 的注释里
      就写了这件事），身份率数字变好是 M 崩掉的假象；
    * 形状/长宽比门对 learned-backed 候选无效（它们无条件保留，占未匹配的 60%）。

    合并取**并集**（world/pixels 拼接，保留点最多那条的颜色/类型/置信度），
    所以信息只增不减；``meta["merged_from"]`` 记合并了几条。
    返回 ``(markings, info)``。
    """
    from beamng_autopilot.vision.lanes import LaneMarking
    if enable is None:
        enable = os.environ.get("BEAMNG_LINE_MERGE", "1") != "0"
    #: 单因子测量用（默认 = 生产常量）：合并半径可被环境变量覆盖，
    #: 因为"半径多大会把两根真线并成一根"必须实测（见
    #: ``docs/T16_..._20260928.md`` §19）。
    if os.environ.get("BEAMNG_LINE_MERGE_GAP_M"):
        max_gap_m = float(os.environ["BEAMNG_LINE_MERGE_GAP_M"])
    ms = list(markings or [])
    info = {"enabled": bool(enable), "in": len(ms), "out": len(ms),
            "merged": 0, "groups": 0}
    if not enable or len(ms) < 2 or pos is None or heading is None:
        if debug is not None:
            debug["line_candidate_merge"] = info
        return ms, info
    h = float(heading)
    left = np.array([-math.sin(h), math.cos(h)])
    pos2 = np.asarray(pos, dtype=float)[:2]

    def _lat(mk):
        w = np.asarray(getattr(mk, "world", None), dtype=float)
        if w.ndim != 2 or len(w) == 0 or w.shape[1] < 2:
            return None
        return float((np.median(w[:, :2], axis=0) - pos2) @ left)

    unknown = [mk for mk in ms if _lat(mk) is None]
    known = sorted(((_lat(mk), mk) for mk in ms if _lat(mk) is not None),
                   key=lambda x: x[0])
    # Diameter-bounded clustering (2026-12-04, measured): the original rule
    # compared each candidate with the PREVIOUS element (``groups[-1][-1]``),
    # which is single-linkage - a run of closely spaced candidates chains
    # into one group whose total lateral span is unbounded.  Measured on 852
    # deployment-domain frames the groups reached 2.6 m wide (3-5 parallel
    # lines: painted edge + kerb highlight + dashed recovery chain), and
    # because the group's ``world`` was then raw-concatenated, the downstream
    # ``_boundary_projection`` interleaved the parallel strokes and
    # ``_boundary_jaggedness`` read the interleaving as sawtooth.  Comparing
    # against the group's FIRST element bounds the diameter instead.
    # ``BEAMNG_LINE_MERGE_DIAMETER=0`` restores the old single-linkage rule
    # (A/B switch; the default is the bounded one).
    _diameter = os.environ.get("BEAMNG_LINE_MERGE_DIAMETER", "1") != "0"
    # ``BEAMNG_LINE_MERGE_SINGLE=0`` keeps the raw point-cloud union in
    # ``world`` (the old behaviour) instead of the single-valued polyline.
    _single_value = os.environ.get("BEAMNG_LINE_MERGE_SINGLE", "1") != "0"
    first_group: dict[int, float] = {}
    groups: list[list] = []
    for lat, mk in known:
        if groups:
            ref = (first_group[id(groups[-1])] if _diameter
                   else groups[-1][-1][0])
            # Never merge across the ego axis: a left boundary and a right
            # boundary are different sides of the lane by definition, and a
            # merged "centre" between them is a phantom.  The old rule had no
            # such guard and merged lat -0.3 with +0.3 (measured 0.6 m apart,
            # under the 1.0 m radius); the live consequence is a mirrored
            # reference sitting ON the car.
            same_side = (ref >= 0.0) == (lat >= 0.0)
            if same_side and abs(lat - ref) < float(max_gap_m):
                groups[-1].append((lat, mk))
                continue
        groups.append([(lat, mk)])
        first_group[id(groups[-1])] = lat
    out: list = list(unknown)
    for g in groups:
        if len(g) == 1:
            out.append(g[0][1])
            continue
        info["merged"] += len(g) - 1
        info["groups"] += 1
        main = max((mk for _l, mk in g),
                   key=lambda mk: len(np.asarray(getattr(mk, "pixels", ())))
                   if getattr(mk, "pixels", None) is not None else 0)
        worlds = [np.asarray(mk.world, dtype=float) for _l, mk in g
                  if getattr(mk, "world", None) is not None]
        pixs = [np.asarray(mk.pixels, dtype=float) for _l, mk in g
                if getattr(mk, "pixels", None) is not None]
        meta = dict(getattr(main, "meta", None) or {})
        meta["merged_from"] = len(g)
        meta["merged_lat_m"] = round(float(np.median([l for l, _m in g])), 3)
        # Single-valued polyline for ``world`` (2026-12-04, measured):
        # concatenating two parallel strokes 0.4-2.0 m apart and sorting by
        # longitudinal station makes the projected lateral offset jump back
        # and forth between the strokes.  Binning by station and taking the
        # per-bin MEDIAN collapses them onto one line, so the pairer sees a
        # stroke rather than a sawtooth.  Measured on 852 frames: paired
        # 37.4% -> 49.8%, in-lane 72.8% -> 74.8%, |lat|p90 1.80 -> 1.70,
        # width p90 5.53 -> 5.29 -- every dimension improves, so this is not
        # trading accuracy for coverage.  ``pixels`` stays the union: the
        # pixel-level audits must keep seeing every pixel that was merged.
        if not _single_value and len({w.shape[1] for w in worlds}) > 1:
            # Legacy point union retains the shared ground-plane coordinates.
            worlds = [w[:, :2] for w in worlds]
        world_out = (_single_valued_world(worlds, pos2, left, h)
                     if (worlds and len(g) > 1 and _single_value)
                     else (np.concatenate(worlds, axis=0) if worlds
                           else np.asarray(main.world, dtype=float)))
        out.append(LaneMarking(
            world=world_out,
            pixels=(np.concatenate(pixs, axis=0) if pixs
                    else np.asarray(main.pixels, dtype=float)),
            color=str(getattr(main, "color", "unknown")),
            kind=str(getattr(main, "kind", "unknown")),
            confidence=max(float(getattr(mk, "confidence", 0.0) or 0.0)
                           for _l, mk in g),
            meta=meta))
    info["out"] = len(out)
    if debug is not None:
        debug["line_candidate_merge"] = info
    return out, info


def scope_lateral_candidates(markings, *, pos=None, heading=None,
                             max_lat_m: float | None = None,
                             enable: bool | None = None,
                             debug: dict | None = None) -> tuple:
    """横向口径门：``|lat|`` 超过上限的候选不产出（参考无关，纯几何）。

    为什么（2026-10-04，R3 第二轮归因 + 离线扫描）：v7 身份率门的剩余项在
    **候选集本身**——远场路外尾带（未匹配候选 64% 在 |lat| ≥ 5 m，中位 6.1 m，
    是墙/杆/植被边的细小亮条）。离线扫描（``scripts/m5_candidate_scope_scan.py``，
    seed 42）实测：丢弃 |lat| > 3 m 的候选，dev 身份 0.4396 → 0.7129、
    R3 0.3989 → 0.7576；R3 上**零匹配代价**（M 恒 75），dev 上有真·远线
    （M 160 → 72）→ 代价在召回，必须用像素级门复核后才能改默认。

    默认**关**（``max_lat_m <= 0``）：候选集属于冻结口径，改默认要走协议新版本
    （`BEAMNG_PROTOCOL=v8` 才默认开，L 取 `LANE_PAIR_NEAR_MAX_M` = 配对可达
    边界 5.5 m；单项 env ``BEAMNG_LINE_LAT_MAX_M`` 优先，供单因子测量）。
    无法定位横向的候选（world 缺失）**保留**——判不了就不丢（不猜）。
    """
    from beamng_autopilot.vision import line_scope
    from beamng_autopilot.vision.lanes import LaneMarking  # noqa: F401
    if max_lat_m is None:
        max_lat_m = line_scope.lat_max_m()
    if enable is None:
        enable = float(max_lat_m) > 0.0
    ms = list(markings or [])
    info = {"enabled": bool(enable), "in": len(ms), "out": len(ms),
            "dropped": 0, "unknown_kept": 0, "max_lat_m": float(max_lat_m)}
    if not enable or float(max_lat_m) <= 0.0 or pos is None or heading is None:
        if debug is not None:
            debug["line_candidate_lat_scope"] = info
        return ms, info
    h = float(heading)
    left = np.array([-math.sin(h), math.cos(h)])
    pos2 = np.asarray(pos, dtype=float)[:2]
    lim = float(max_lat_m)
    out = []
    for mk in ms:
        w = np.asarray(getattr(mk, "world", None), dtype=float)
        if w.ndim != 2 or len(w) == 0 or w.shape[1] < 2:
            info["unknown_kept"] += 1
            out.append(mk)
            continue
        lat = float((np.median(w[:, :2], axis=0) - pos2) @ left)
        if abs(lat) > lim:
            info["dropped"] += 1
            continue
        out.append(mk)
    info["out"] = len(out)
    if debug is not None:
        debug["line_candidate_lat_scope"] = info
    return out, info


def _cand_pca_ratio(pixels) -> float:
    """像素点云的旋转不变长细比 ``sqrt(λ1/λ2)``。

    2026-11-19 预注册 T16_REALROAD_FARFIELD_GATE_PREREG：轴对齐 bbox
    长宽比对斜向细线（真实车道线常见）近似为 1，会把 25–34 m 的真线
    误判成 blob。点云 <3 个时返回 1.0（按不合格处理）。
    """
    p = np.asarray(pixels, dtype=float)
    if p.ndim != 2 or p.shape[1] < 2 or len(p) < 3:
        return 1.0
    q = p[:, :2] - p[:, :2].mean(axis=0)
    cov = q.T @ q / max(1, len(q) - 1)
    ev = np.maximum(np.linalg.eigvalsh(cov), 1e-9)
    return float(np.sqrt(float(ev[-1]) / float(ev[0])))


def _cand_polyline_len(world) -> float:
    """世界折线长度（米）；坏数据返回 0.0（按不合格处理）。"""
    w = np.asarray(world, dtype=float)
    if w.ndim != 2 or w.shape[1] < 2 or len(w) < 2:
        return 0.0
    w = w[:, :2]
    if not np.isfinite(w).all():
        return 0.0
    return float(np.linalg.norm(np.diff(w, axis=0), axis=1).sum())


def gate_line_candidates(markings, line_mask, road_mask,
                         *, gate_on: bool | None = None,
                         surface_gate: bool | None = None):
    """Provenance + the gate the union's classic-CV arm needs (T08).

    The union ``line | cv_white`` exists to recover paint the model misses,
    but the classic arm is a brightness/contrast rule: on a light concrete
    road it fires on kerbs, seams and shadows.  Measured against the
    ENGINE's own annotation (20 real frames): 40-85% of the union
    candidates lay off the pavement and none of them on labelled paint.

       A candidate the LEARNED mask supports is kept as is - the mask is the
       trusted arm, and applying the elongation rule to everything deleted
       all 100 mask-backed candidates on an urban junction (the paint there
       is a zebra crossing: wide blocks, aspect < 2.5).  The gate therefore
       applies to the candidates with NO learned-mask support: those must be
       elongated AND lie on the published pavement.

       2026-11-19（预注册 T16_REALROAD_FARFIELD_GATE_PREREG）：无支撑候选
       的"细长"判据默认改为旋转不变——PCA 长细比 ≥8 且世界折线 ≥3 m；
       bbox 长宽比 ≥2.5 仍然接受（向后兼容）。``BEAMNG_LINE_CAND_GATE=0``
       关闭整门，``=legacy`` 只保留旧的 bbox 判据（消融用）。

       同日预注册 T16_REALROAD_ONROAD_PREREG：``on_road`` 默认在
       ``fill_interior_holes + dilate(7)`` 的补洞路面上计算（与
       ``constrain_line_to_road`` 同口径）；``BEAMNG_LINE_CAND_ONROAD=raw``
       恢复原始掩码口径（消融用）。

       Returns ``(kept, dropped_by_reason, gate_on)``.
    """
    if gate_on is None:
        _gate_mode = os.environ.get("BEAMNG_LINE_CAND_GATE", "1").lower()
        gate_on = _gate_mode not in ("0", "off")
        # 旧判据消融（预注册 T16_REALROAD_FARFIELD_GATE_PREREG §2）：
        # legacy = 只用轴对齐 bbox 长宽比，恢复 2026-11-19 之前的行为。
        legacy_shape = _gate_mode == "legacy"
    else:
        legacy_shape = False
    #: 可选收紧（**默认关闭**）：连 learned-backed 候选也要求落在**模型自己的
    #: 路面掩码**上（`road_mask`）。为什么不是"路面 ∪ 线掩码"：本函数里的
    #: ``line`` 就是模型自己的线掩码，而 ``learned`` 正是"像素在 line 里的占比"，
    #: 所以"线 ∪ 路面"对 learned-backed 候选**恒真**（写出来等于没写；这一版被
    #: 单测当场抓住）。真正有区分度、且运行期可得的判据，是"它是否落在模型自己的
    #: 路面区域内"——线掩码并不含在路面掩码里，所以它会真的筛掉东西。
    #: 离线账面（在**引擎标签**空间算的代理，不是这里的模型空间）：T13 探针集
    #: 阈值 0.5 会丢掉 417 个 learned 候选、其中落漆线的 0 个；两者不是同一个量，
    #: 所以开关默认关闭，代价用管线实跑测量（见 docs/T14_PROGRESS_20260924.md）。
    if surface_gate is None:
        surface_gate = os.environ.get("BEAMNG_LINE_CAND_SURFACE_GATE", "0") != "0"
    line = np.asarray(line_mask, dtype=bool)
    road = None if road_mask is None else np.asarray(road_mask, dtype=bool)
    # 2026-11-19 预注册 T16_REALROAD_ONROAD_PREREG：on_road 默认在
    # "补洞 + 膨胀"的路面掩码上计算，与 constrain_line_to_road 同一口径——
    # 模型把白漆判为非路面，标线自己的像素就是路面掩码里的洞；用原始掩码
    # 会把真实远场车道线判成 off_pavement（实测 raw=0.000，补洞后 0.387–0.531）。
    # ``BEAMNG_LINE_CAND_ONROAD=raw`` 恢复旧口径（消融）。
    _onroad_mode = os.environ.get("BEAMNG_LINE_CAND_ONROAD", "aligned").lower()
    road_judge = road
    if road is not None and _onroad_mode != "raw":
        try:
            _rf = fill_interior_holes(road, seal_bottom=True).astype(np.uint8)
            _rf = cv2.dilate(_rf, cv2.getStructuringElement(
                cv2.MORPH_RECT, (7, 7))).astype(bool)
            # 补洞后仍几乎没有路面证据时不判（未知≠不合格），与原
            # constrain_line_to_road 的"无路面证据→不约束"一致。
            if float(_rf.mean()) >= LINE_ROAD_MIN_MASK_FRAC:
                road_judge = _rf
        except (TypeError, ValueError, cv2.error):
            road_judge = road
    _onroad_min = (0.5 if road_judge is road
                   else _LINE_CAND_ONROAD_ALIGNED_MIN)
    kept: list = []
    dropped: dict = {}
    for mk in markings or ():
        pix = np.asarray(getattr(mk, "pixels", None), dtype=float)
        if pix.ndim != 2 or len(pix) == 0:
            dropped["no_pixels"] = dropped.get("no_pixels", 0) + 1
            continue
        ui = np.clip(pix[:, 0].astype(int), 0, line.shape[1] - 1)
        vi = np.clip(pix[:, 1].astype(int), 0, line.shape[0] - 1)
        learned = float(np.count_nonzero(line[vi, ui])) / len(pix)
        on_road = (None if road_judge is None else
                   float(np.count_nonzero(road_judge[vi, ui])) / len(pix))
        # 铺装面 = 路面 ∪ 线掩码；road 缺失时保持 None（未知≠不合格）
        surface = (None if road is None else
                   float(np.count_nonzero(line[vi, ui] | road[vi, ui]))
                   / len(pix))
        bw = pix.max(axis=0) - pix.min(axis=0)
        long_side = max(float(bw[0]), float(bw[1]))
        short_side = max(1.0, min(float(bw[0]), float(bw[1])))
        aspect = long_side / short_side
        if getattr(mk, "meta", None) is not None:
            mk.meta.update({"learned_frac": round(learned, 4),
                            "on_road_frac": (None if on_road is None
                                             else round(on_road, 4)),
                            "surface_frac": (None if surface is None
                                             else round(surface, 4)),
                            "aspect": round(aspect, 3)})
        if not gate_on or learned >= 0.5:
            if (surface_gate and learned >= 0.5 and on_road is not None
                    and on_road < 0.5):
                dropped["learned_off_road"] = dropped.get(
                    "learned_off_road", 0) + 1
                continue
            kept.append(mk)
            continue
        # 无 learned 支撑的候选必须像"细长笔画"而不是路面纹理块。
        # 2026-11-19（预注册 T16_REALROAD_FARFIELD_GATE_PREREG）：bbox 长宽比
        # 是**轴对齐**量，斜向细线（真实车道线常见）bbox 近似正方形，
        # 实测把 25–34 m 的真线判成 blob（bbox 1.11–2.04，PCA 23–33）。
        # 默认改用旋转不变判据：PCA 长细比 ≥8 且世界折线 ≥3 m。
        # ``BEAMNG_LINE_CAND_GATE=legacy`` 恢复旧的 bbox-only 判据做消融。
        shape_ok = aspect >= 2.5
        if not shape_ok and not legacy_shape:
            _pca = _cand_pca_ratio(pix)
            _plen = _cand_polyline_len(getattr(mk, "world", None))
            shape_ok = (_pca >= _LINE_PCA_RATIO_MIN
                        and _plen >= _LINE_POLYLINE_MIN_M)
            if getattr(mk, "meta", None) is not None:
                mk.meta.update({"pca_ratio": round(_pca, 3),
                                "polyline_m": round(_plen, 3)})
        if not shape_ok:
            dropped["blob"] = dropped.get("blob", 0) + 1
            continue
        if on_road is not None and on_road < _onroad_min:
            dropped["off_pavement"] = dropped.get("off_pavement", 0) + 1
            continue
        kept.append(mk)
    return kept, dropped, bool(gate_on)


def _yellow_arm_candidates(cv_yellow, line, road_mask, cam_model, pos,
                           heading, ground_z, rotation, yellow_mode: str,
                           debug: dict) -> list:
    """经典黄色臂：掩码 -> 候选，只保留"像漆线且压在路上"的那些。

    Yellow-paint candidates must be PAINT: linearly elongated, and lying ON
    the published road mask.  Live east_coast 2026-09-19: the classic
    yellow detector lit up on yellow-green dirt/grass (round blobs, off the
    pavement), a false blob became the "centre line" and the centre-line
    policy walked the car off the road.

    ``debug`` 必须是这次黄色提取**独占**的 dict：``_mask_to_markings``
    在入口会把 ``components`` / ``drops`` 清零，与白色臂共用会互相擦掉，
    而被擦掉的白色丢弃数正是"右边界为什么不见"要查的那一份。
    """
    from beamng_autopilot.vision.lanes import _mask_to_markings

    kept: list = []
    for _ymk in _mask_to_markings(
            cv_yellow.astype(np.uint8) * 255, "yellow",
            cam_model, pos, heading, ground_z=ground_z,
            rotation=rotation, debug=debug, component_roi=True):
        _pix = np.asarray(getattr(_ymk, "pixels", None), dtype=float)
        if _pix.ndim != 2 or len(_pix) < 6:
            continue
        _bw = _pix.max(axis=0) - _pix.min(axis=0)
        _long = max(float(_bw[0]), float(_bw[1]))
        _short = max(1.0, min(float(_bw[0]), float(_bw[1])))
        if _long / _short < 2.5:
            continue                     # a blob, not a line
        if road_mask is not None:
            _rh, _rw = road_mask.shape[:2]
            _yy = np.clip(_pix[:, 1].astype(int), 0, _rh - 1)
            _xx = np.clip(_pix[:, 0].astype(int), 0, _rw - 1)
            if float(np.count_nonzero(
                    road_mask[_yy, _xx])) / len(_pix) < 0.5:
                continue                 # off the pavement
        if yellow_mode == "corroborated":
            _lm = np.asarray(line, dtype=bool)
            _lh, _lw = _lm.shape[:2]
            _vy = np.clip(_pix[:, 1].astype(int), 0, _lh - 1)
            _ux = np.clip(_pix[:, 0].astype(int), 0, _lw - 1)
            if np.count_nonzero(_lm[_vy, _ux]) == 0:
                continue                 # 学习掩码完全没覆盖 -> 不可信
        kept.append(_ymk)
    return kept


class Segmenter:
    """UNet segmentation over an RGB frame, with mask post-processing."""

    def __init__(self, model_path=None, device=None, use_half: bool = True,
                 temporal_smooth: bool = False, line_road_keep_frac=None,
                 line_road_elongated_frac=None, line_road_ksize=None,
                 post_norm_width: int | None = None,
                 line_gate_road: str = "stripped",
                 appearance_gate_rel: bool = False,
                 post_light_banding: bool = True,
                 lowlight_new_comp_rel: float | None = None):
        path = Path(model_path) if model_path else default_model_path()
        if path is None:
            raise FileNotFoundError(
                "分割模型不存在；先运行 scripts/m5_train_seg.py 训练，"
                f"或传入 model_path（默认 {config.LOGS_DIR}/m5_seg/"
                "seg_model/best.pt）")
        # 标线的"离路约束"阈值可配：实测这批模型 offroad_false_ratio 0.20（门槛 0.10）、
        # line_precision 0.26（门槛 0.40），而这两个指标恰好由这一步决定。做成可配，
        # 就能用**同一批 checkpoint** 扫阈值，不必重训。None = 用模块默认。
        self.line_road_keep_frac = (None if line_road_keep_frac is None
                                    else float(line_road_keep_frac))
        self.line_road_elongated_frac = (
            None if line_road_elongated_frac is None
            else float(line_road_elongated_frac))
        self.line_road_ksize = (None if line_road_ksize is None
                                else int(line_road_ksize))
        # 研究臂 P1（预注册 T16_POST_NORM_PREREG，默认 None = 现行行为）：
        # 后处理在固定宽度上运行，核大小不再随输入分辨率漂移。
        self.post_norm_width = (None if post_norm_width is None
                                else int(post_norm_width))
        # 标线"必须在路面上"约束用哪一份路面掩码（预注册
        # T16_NIGHT_SOIL_STRIP_PREREG，默认 "stripped" = 现行行为）：
        # "stripped" 用剥土后的（夜间路面整块落进土色窗口 → 路面剩 4% →
        # 标线全被删）；"raw" 用模型原始路面预测，土肩假线交给形状门与
        # 外观门兜底。可行驶路面掩码两种取值都一样（仍是剥过土的）。
        if line_gate_road not in ("stripped", "raw"):
            raise ValueError(
                f"line_gate_road 只能是 'stripped' 或 'raw'，收到 "
                f"{line_gate_road!r}")
        self.line_gate_road = line_gate_road
        # 低光外观门（预注册 T16_APPEARANCE_GATE_LOWLIGHT_PREREG，默认
        # False = 现行绝对判据）：绝对亮度下限 mx>=185 是白天标定的，
        # 低光下真值漆线的通过率是 0.000，整条感知链在 dawn/dusk/night
        # 输出 0 个标线像素。开启后额外接受"相对路面亮度够亮"的暖白像素。
        self.appearance_gate_rel = bool(appearance_gate_rel)
        # 亮度分段后处理（预注册 T16_LIGHT_BANDING_POSTPROC_PREREG；
        # 部署决策 T16_LIGHT_BANDING_DEPLOY_DECISION，**默认 True**）：
        # 按本帧路面亮度选择两个实验开关的组合。
        # 四臂分解实测：100–154.2 档假线增量全来自外观门、154.2–212.5 档
        # 全来自路面约束，所以两者应在不同亮度区间生效。
        # 为什么默认开：现行链在 dawn/dusk/night 输出 0 条标线（结构性
        # 失效），而模型 raw argmax 在真低光已有 0.60–0.72 IoU——是后处理
        # 删光的。开启后真低光四格 0 → 0.3863/0.5953/0.7444/0.5365。
        # 已知代价：W 折低光档精度 −6.60/−6.78pp（判据 3 限 6.0pp，未通过）；
        # W 折整折 IoU 仍为 +0.17/+0.11pp，8/8 折次为正、中位 +10.52pp。
        # 回滚条件见部署决策 §7（改回 False 即可，无需重训）。
        self.post_light_banding = bool(post_light_banding)
        # 低光新增组件的亮度对比下限（预注册 T16_LOWLIGHT_NEWCOMP_REL_PREREG，
        # 默认 None = 不启用）：只删"分段相对现行新放行"的暗组件。
        self.lowlight_new_comp_rel = (None if lowlight_new_comp_rel is None
                                      else float(lowlight_new_comp_rel))
        # Which checkpoint is loaded decides how every map behaves, so it
        # is kept on the instance: an unpinned run must be attributable
        # instead of silently using whatever happens to be deployed.
        self.model_path = path
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(path, map_location=self.device)
        # 容量（通道宽度）必须从 checkpoint 自己读出来：容量对照跑出来的臂是
        # width=2 的模型，按默认宽度建模型会 size mismatch（实测踩到：候选臂
        # 的 checkpoint 装不进评估链，整轮判定失败）。缺字段时按 1.0 处理，
        # 与老 checkpoint 逐位一致。
        arch_args = (ckpt.get("train_args") or {}).get("arch_args") or {}
        self.width = float(arch_args.get("width") or 1.0)
        # 架构变体同样从 checkpoint 读（strip 臂的键与 plain 不同，按默认
        # 架构建模型会 size mismatch；缺字段时按 plain 处理，老 checkpoint 不变）。
        self.arch = str(arch_args.get("arch") or "plain")
        # Stage 4h：旁路开关必须从 checkpoint 读（带旁路的权重缺键装不进
        # 默认结构；不带旁路的旧 checkpoint 读成 False，逐位不变）
        self.use_adapters = bool(arch_args.get("adapters") or False)
        self.adapter_rank = int(arch_args.get("adapter_rank") or 4)
        self.model = SegUNet(
            n_classes=int(ckpt.get("n_classes", N_CLASSES)),
            width=self.width, arch=self.arch,
            adapters=self.use_adapters, adapter_rank=self.adapter_rank)
        got = self.model.load_state_dict(ckpt["state_dict"])
        if got.missing_keys or got.unexpected_keys:
            raise RuntimeError(
                f"checkpoint 与模型结构不匹配：缺 {list(got.missing_keys)[:3]}、"
                f"多 {list(got.unexpected_keys)[:3]}（{path}）")
        self.model.to(self.device).eval()
        # GPU 上半精度推理：显存/延迟都减半，训练好的 BN 运行统计在
        # eval 模式下不受影响。CPU 保持 fp32。
        self.half = bool(use_half) and self.device == "cuda"
        if self.half:
            self.model.half()
            # 预热：第一次 CUDA 推理会触发 kernel 编译/显存分配，放在
            # init 里做掉，避免驾驶循环首帧卡顿。
            with torch.no_grad():
                self.model(torch.zeros(
                    1, 3, _INFER_H, _INFER_W, device=self.device,
                    dtype=torch.float16))
        # 标线时序一致性（组件滞回，默认关闭）：消融显示它对像素 line
        # IoU 略负（近场 0.333 -> 0.323），但对车道配对的稳定价值无法
        # 离线验证，保留为 opt-in 选项。
        self.temporal_smooth = bool(temporal_smooth)
        self._prev_line: np.ndarray | None = None
        # Route surface context (AGENTS.md「驾驶约束」3): dirt counts as
        # road only on an explicitly dirt ROUTE (--dirt-route).  Default
        # paved -> soil is stripped from the road mask unconditionally.
        self.route_is_dirt = False
        self.class_names = list(ckpt.get(
            "class_names", CLASS_NAMES))
        self._line_idx = self.class_names.index("line") \
            if "line" in self.class_names else 2
        self._road_idx = self.class_names.index("asphalt") \
            if "asphalt" in self.class_names else 1
        self._bg_idx = self.class_names.index("background") \
            if "background" in self.class_names else 0

    def _infer_logits(self, frame_rgb: np.ndarray):
        """One forward pass: the logits tensor for ``frame_rgb``."""
        started = time.perf_counter()
        try:
            small = cv2.resize(frame_rgb, (_INFER_W, _INFER_H),
                               interpolation=cv2.INTER_AREA)
            x = torch.from_numpy(small).permute(2, 0, 1).float().div_(255.0)
            x = x.unsqueeze(0).to(self.device)
            if self.half:
                x = x.half()
        finally:
            self._preprocess_ms = (time.perf_counter() - started) * 1000.0
        self._inference_started_t = time.perf_counter()
        with torch.no_grad():
            return self.model(x)

    def _argmax_masks(self, logits, frame_rgb: np.ndarray):
        """The plain argmax road/line masks at the frame resolution."""
        h, w = frame_rgb.shape[:2]
        pred = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
        return pred == self._road_idx, pred == self._line_idx

    def probability_maps_small(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Softmax 概率图（模型推理分辨率，未 resize、未后处理）。

        供 TTA / 多种子集成在**同一分辨率**上做概率平均：先平均再 argmax，
        避免两路各自 resize 后硬掩码投票的信息损失。
        """
        logits = self._infer_logits(frame_rgb)
        return torch.softmax(logits.float(), dim=1)[0].cpu().numpy()

    def masks_from_model_probs(self, frame_rgb: np.ndarray,
                               probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """模型分辨率的（可能已平均的）概率 -> 与 predict 相同的后处理管线。

        argmax 在模型分辨率进行、最近邻放大到帧分辨率——与
        ``_argmax_masks`` 完全一致；随后走 ``_postprocess``，保证集成/TTA
        与单模型路径的差异只来自概率本身。
        """
        pred = np.asarray(probs).argmax(axis=0).astype(np.uint8)
        h, w = frame_rgb.shape[:2]
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
        road = pred == self._road_idx
        line = pred == self._line_idx
        return self._postprocess(frame_rgb, road, line)

    def predict(self, frame_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (road_mask, line_mask) at the input frame resolution."""
        road, line, _ = self._predict_timed(frame_rgb, with_probs=False)
        return road, line

    def predict_tta(self, frame_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """水平翻转 TTA：两路概率平均后再 argmax，其余管线与 predict 相同。

        动机：标线识别在阴影/逆光/单侧标线下存在左右不对称的失败模式
        （east 右线阴影定因），镜像视图能让模型从另一侧的纹理证据补票。
        概率在 softmax 之后平均（不是硬掩码投票），argmax 之后走与
        ``predict`` 完全相同的后处理（形态学、路面约束、外观门），所以
        两种入口的差异只来自概率平均本身。

        成本 = 2 次前向（约 2× 推理时延）。是否进部署链由固定 4 折的
        配对评测决定，本方法默认不改变 ``predict`` 的行为。
        """
        logits = self._infer_logits(frame_rgb)
        prob_a = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
        mirrored = np.ascontiguousarray(frame_rgb[:, ::-1])
        logits_f = self._infer_logits(mirrored)
        prob_b = torch.softmax(logits_f.float(), dim=1)[0].cpu().numpy()
        prob_b = prob_b[:, :, ::-1]          # 翻转回原方向
        probs = tta_flip_average(prob_a, prob_b)
        pred = probs.argmax(axis=0).astype(np.uint8)
        h, w = frame_rgb.shape[:2]
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
        road = pred == self._road_idx
        line = pred == self._line_idx
        road, line = self._postprocess(frame_rgb, road, line)
        return road, line

    def _predict_timed(self, frame_rgb: np.ndarray, *, with_probs: bool):
        """One inference with bounded, per-call wall-duration measurements.

        ``inference_decode`` ends at the existing CPU mask readback, not
        the CUDA kernel launch.  No extra device synchronization is added.
        Unreached stages stay None, including after a failed prediction.
        """
        started = time.perf_counter()
        timing = {name: None for name in (
            "preprocess", "inference_decode", "postprocess",
            "probabilities", "total")}
        self.last_timing_ms = timing
        self._preprocess_ms = None
        self._inference_started_t = None
        try:
            try:
                logits = self._infer_logits(frame_rgb)
                road, line = self._argmax_masks(logits, frame_rgb)
            finally:
                timing["preprocess"] = self._preprocess_ms
                if self._inference_started_t is not None:
                    timing["inference_decode"] = (
                        time.perf_counter() - self._inference_started_t) * 1000.0
            stage_t = time.perf_counter()
            try:
                road, line = self._postprocess(frame_rgb, road, line)
            finally:
                timing["postprocess"] = (time.perf_counter() - stage_t) * 1000.0
            maps = None
            if with_probs:
                stage_t = time.perf_counter()
                try:
                    maps, _, _ = self.predict_proba(frame_rgb, _logits=logits)
                finally:
                    timing["probabilities"] = (
                        time.perf_counter() - stage_t) * 1000.0
            return road, line, maps
        finally:
            timing["total"] = (time.perf_counter() - started) * 1000.0

    def _postprocess(self, frame_rgb: np.ndarray, road, line):
        """后处理入口：可选分辨率归一（研究臂 P1，默认 None=现行行为）。

        536 原生输入下，后处理的像素固定核会把细黄线删掉（重采样域对照
        实测 post 黄召回 0.10 vs 池域 0.73）。``post_norm_width`` 指定时，
        先把掩码与帧缩到该宽度跑同一套后处理，再把结果放大回原分辨率；
        核大小与阈值语义因此不随输入分辨率变化。
        """
        target = getattr(self, "post_norm_width", None)
        h, w = frame_rgb.shape[:2]
        if not target or int(target) <= 0 or int(target) == int(w):
            return self._postprocess_core(frame_rgb, road, line)
        tw = int(target)
        th = max(1, int(round(h * (tw / float(w)))))
        frame_s = cv2.resize(frame_rgb, (tw, th),
                             interpolation=cv2.INTER_AREA)
        road_s = cv2.resize(road.astype(np.uint8), (tw, th),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
        line_s = cv2.resize(line.astype(np.uint8), (tw, th),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
        road_s, line_s = self._postprocess_core(frame_s, road_s, line_s)
        road_o = cv2.resize(road_s.astype(np.uint8), (w, h),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
        line_o = cv2.resize(line_s.astype(np.uint8), (w, h),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
        return road_o, line_o

    def _postprocess_core(self, frame_rgb: np.ndarray, road, line):
        """The existing mask pipeline: soil, morphology, hysteresis, gates."""
        # 铺装路面约束：模型会把铺装路两侧的土肩也判成路面（实测最坏一帧
        # 掩码里 24.8% 是土、单块 1.4 万像素且与主路面连通）。车必须待在
        # 铺装面上，所以在"确实是铺装路"时把土色像素从可行驶掩码里去掉；
        # 全土路（剥完不足 80%）保持原样 —— 那里土就是路面。见
        # ``strip_soil_from_road``。
        road_raw = road
        road = strip_soil_from_road(
            road, frame_rgb,
            route_is_dirt=self.route_is_dirt)
        # 标线掩码形态学清理：去掉孤立噪点、弥合小断裂
        line = self._morph_close_line(line)
        # 时序组件滞回（默认关）：只保留与上一帧标线重叠的连通域
        line = self._temporal_line_gate(line)
        # 物理约束：标线必须位于路面上。石头/护墙/草地边缘与标线视觉
        # 特征相似，模型常把它们误检为线；这些物体不在沥青路面上，用
        # 膨胀后的路面掩码约束即可滤掉（标线紧贴路面，边缘容忍 ~3px）。
        # 路面掩码在标线处是破洞的（模型把白漆判为非路面），直接相与
        # 会把标线芯挖空成轮廓，故先补内部空洞 —— 见
        # ``constrain_line_to_road``。
        #
        # When the model over-predicts the road (bridge shadows, walls and
        # sky merged into "asphalt"), a dilated road mask covers the whole
        # frame and lets every false line through.  Lines are then filtered
        # by their own shape instead: a real painted line is a long thin
        # stroke; texture / shadow specks are small blobs.  A component is
        # kept when it is elongated (major axis much longer than minor) or
        # big enough to be a real marking; scattered specks are dropped.
        # 阈值可配（见 __init__）：只影响这一步的判据输入，不动算法。
        _kw = {}
        if self.line_road_keep_frac is not None:
            _kw["keep_frac"] = self.line_road_keep_frac
        if self.line_road_elongated_frac is not None:
            _kw["elongated_frac"] = self.line_road_elongated_frac
        if self.line_road_ksize is not None:
            _kw["ksize"] = self.line_road_ksize
        # 约束输入的选择见 ``line_gate_road``（默认用剥土后的路面）。
        # 夜间路面 HSV 落在土色窗口内，剥土会删掉 95%+ 的路面，再用它
        # 约束就把标线整段删光（P/night 实测 line IoU 0.0000 → 0.3175）。
        #
        # ``post_light_banding`` 开启时按路面亮度分段选臂（预注册
        # T16_LIGHT_BANDING_POSTPROC_PREREG）：低光两个开关都开、过渡档
        # 只开外观门、高亮档保持现行。分段只改**本帧**的局部取值，不动
        # 实例属性（避免跨帧状态泄漏）。
        gate_mode = self.line_gate_road
        gate_rel = getattr(self, "appearance_gate_rel", False)
        band = "high"
        if getattr(self, "post_light_banding", False):
            band = self._light_band(road_raw, frame_rgb)
            if band == "low":
                gate_mode, gate_rel = "raw", True
            elif band == "mid":
                gate_mode, gate_rel = "stripped", True
            else:
                gate_mode, gate_rel = "stripped", False
        gate_road = road if gate_mode == "stripped" else road_raw
        line = constrain_line_to_road(line, gate_road, **_kw)
        line = filter_line_shape(line)
        line = self._appearance_gate_line(line, frame_rgb, road_raw,
                                          rel=gate_rel)
        # 低光新增组件的亮度对比过滤（预注册
        # T16_LOWLIGHT_NEWCOMP_REL_PREREG，默认 None = 不启用）。
        # 只删"分段相对现行新放行"的暗组件：低光下漆线被前照灯直照、
        # 路面是漫反射暗背景，真线 rel 分布与假线不重叠（S8 实测
        # 真线 p10=1.46 / 假线 p90=1.34）。
        rel_min = getattr(self, "lowlight_new_comp_rel", None)
        if rel_min is not None and band == "low":
            line = self._drop_dim_new_components(
                line, frame_rgb, road_raw, float(rel_min), **_kw)
        line = self._dilate_line(line)
        return road, line

    def _drop_dim_new_components(self, line, frame_rgb, road_raw, rel_min,
                                 **_kw):
        """删掉"分段新放行且亮度对比不足"的连通域（只删不加）。

        现行实现的候选在本帧内重算（stripped 路面 + 绝对外观门），
        与 ``line`` 的差集就是"新增"。只有这些新增组件受 ``rel_min``
        约束——现行原本保留的组件一个都不动，所以原域指标结构上不会
        变差。
        """
        m = np.asarray(line, dtype=bool)
        if not m.any():
            return m
        road_b = np.asarray(road_raw, dtype=bool)
        if not road_b.any():
            return m
        mx = np.asarray(frame_rgb)[:, :, :3].max(axis=2)
        ref = float(np.median(mx[road_b]))
        if ref < _REL_MIN_REF:
            return m
        # 现行实现的候选：同一帧、stripped 路面、绝对门、不开相对门。
        road_stripped = strip_soil_from_road(
            road_b, frame_rgb, route_is_dirt=self.route_is_dirt)
        base = constrain_line_to_road(m, road_stripped, **_kw)
        base = filter_line_shape(base)
        base = self._appearance_gate_line(base, frame_rgb, road_b, rel=False)
        new = m & ~base
        if not new.any():
            return m
        n, labels, _stats, _ = cv2.connectedComponentsWithStats(
            new.astype(np.uint8), 8)
        if n <= 1:
            return m
        # 每个新增组件的亮度中位 / 路面亮度基准，一次算完（不逐块扫全帧）。
        flat_lab = labels.ravel()
        flat_mx = mx.ravel().astype(np.float64)
        sums = np.bincount(flat_lab, weights=flat_mx, minlength=n)
        cnts = np.bincount(flat_lab, minlength=n)
        means = np.divide(sums, np.maximum(cnts, 1))
        dim = (means < rel_min * ref)
        dim[0] = False
        return m & ~dim[labels]

    def _light_band(self, road_raw, frame_rgb) -> str:
        """本帧路面亮度分档：``low``(<170) / ``mid``(<212.5) / ``high``。

        阈值来源（预注册 §1）：212.5 是恒等式边界
        （``1.20 * 212.5 = 255``，相对判据在 8 位图像上不可能触发）；
        170 来自预注册 1 判据 1/2 已实测的区间。无路面证据时返回
        ``high``（= 现行行为，不启用任何实验开关）。
        """
        road_b = np.asarray(road_raw, dtype=bool)
        if not road_b.any():
            return "high"
        mx = np.asarray(frame_rgb)[:, :, :3].max(axis=2)
        med = float(np.median(mx[road_b]))
        if med < _LIGHT_BAND_LOW:
            return "low"
        if med < _LIGHT_BAND_HIGH:
            return "mid"
        return "high"

    def _dilate_line(self, line):
        """掩码膨胀（单因子开关，默认 0 = 关）。

        为什么（2026-10-05 实测）：逐帧容差分析显示，真值线像素在**精确重叠**
        口径下的召回被**~1 px 的笔画宽度差**压住——亮漆真值 0.894 精确 vs 0.920
        ≤1px、0.932 ≤2px；暗漆 0.699 / 0.849 / 0.901。即在白漆门之后，+1 px 膨胀
        把召回 0.607→0.789、精度 0.829→0.617，**IoU 基本不变**（0.539→0.530）。

        **只在白漆门（外观门）之后安全**：v7 默认（无外观门）下膨胀会把路外假阳性
        一起放大——实测 IoU 0.214→0.110（有害）。开关 `BEAMNG_LINE_DILATE_PX`
        （0/1/2…，默认 0），单项优先于协议默认。
        """
        from beamng_autopilot.vision import line_scope
        k = int(line_scope.dilate_px())
        if k <= 0:
            return line
        import cv2
        m = np.asarray(line, dtype=bool)
        if not m.any():
            return m
        return cv2.dilate(m.astype(np.uint8),
                          np.ones((2 * k + 1, 2 * k + 1), np.uint8)).astype(bool)

    def _appearance_gate_line(self, line, frame_rgb, road=None, *,
                              rel=None):
        """掩码侧**外观门**（单因子开关，默认关）：标线像素必须像漆。

        为什么（2026-10-04 实测，R3-b + dev）：剩余未过的门是**像素精度**
        （0.38–0.44，门 0.40），而它来自**路面上的**假阳性（阴影边界/接缝/亮
        铺装）：90.8% 的线块完全落在膨胀路面内（阈值窗口只占 0.3%），所以
        `line_road_*` 旋钮结构性无效。外观门是**单调过滤**（`line & 像漆`，
        只删不加）→ 精度与负例假阳性只可能改善，代价只在召回。

        实测（seed 42，离线扫描）：R3-b P 0.138→0.557、R 0.807→0.769；
        dev P 0.111→0.755、R 0.793→0.600。

        阈值只一份（`vision.paint_appearance`）。默认关：`BEAMNG_PROTOCOL=v8`
        才启用（掩码口径属冻结范围，改默认要走协议新版本）；单项 env
        `BEAMNG_LINE_APPEARANCE_GATE` 优先，供单因子测量。

        ``appearance_gate_rel=True`` 时再 OR 一条**低光相对判据**（预注册
        T16_APPEARANCE_GATE_LOWLIGHT_PREREG，默认 False）：绝对下限
        mx>=185 是白天标定的，低光真值漆线 mx p50 只有 107–122，通过率
        0.000（dawn/dusk/night 全灭）。参考亮度取 ``road`` 内的 mx 中位，
        由调用方传入原始路面掩码。
        """
        from beamng_autopilot.vision import line_scope
        if not line_scope.appearance_gate_enabled():
            return line
        m = np.asarray(line, dtype=bool)
        if not m.any():
            return m
        from beamng_autopilot.vision.paint_appearance import paint_like_mask
        ref = None
        want_rel = (getattr(self, "appearance_gate_rel", False)
                    if rel is None else bool(rel))
        if want_rel and road is not None:
            road_b = np.asarray(road, dtype=bool)
            if road_b.any():
                mx = np.asarray(frame_rgb)[:, :, :3].max(axis=2)
                ref = float(np.median(mx[road_b]))
        return m & paint_like_mask(frame_rgb, reference_mx=ref)

    # ------------------------------------------------------------------
    # The post-processing STAGES as named functions (review handoff P0-3).
    # The stage evaluator calls these SAME functions, so a per-stage number
    # in a report cannot drift from what the driving pipeline runs.
    def _morph_close_line(self, line):
        """Stage 2: morphological close (bridge breaks, drop isolated px)."""
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        return cv2.morphologyEx(np.asarray(line, dtype=np.uint8),
                                cv2.MORPH_CLOSE, k).astype(bool)

    def _temporal_line_gate(self, line):
        """Stage 2b: keep components overlapping the previous frame's line."""
        line = np.asarray(line, dtype=bool)
        if not (self.temporal_smooth and self._prev_line is not None
                and line.any() and self._prev_line.shape == line.shape):
            self._prev_line = line.copy()
            return line
        k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        prev_d = cv2.dilate(self._prev_line.astype(np.uint8), k3).astype(bool)
        n, labels, _stats, _ = cv2.connectedComponentsWithStats(
            line.astype(np.uint8), 8)
        keep = np.zeros_like(line)
        for i in range(1, n):
            comp = labels == i
            if float(comp[prev_d].mean()) >= 0.3:
                keep[comp] = True
        line = keep if keep.any() else line
        self._prev_line = line.copy()
        return line

    def predict_proba(self, frame_rgb: np.ndarray, *, _logits=None):
        """Class probability maps at the input frame resolution (plan E1).

        Returns ``(maps, raw_road, raw_line)``: per-class probabilities
        (resized in probability space) plus the plain argmax decisions
        taken BEFORE the post-processing pipeline, so a caller can gate
        on the probabilities itself (``vision.seg_probs.gate_masks``)
        instead of inheriting a decision that threw the confidence away.

        ``_logits`` lets a caller that already ran the forward pass hand
        the tensor in, so one inference can serve both this API and the
        mask pipeline (see :meth:`predict_with_probs`).
        """
        from beamng_autopilot.vision.seg_probs import softmax_maps
        h, w = frame_rgb.shape[:2]
        logits = self._infer_logits(frame_rgb) if _logits is None else _logits
        probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
        maps_small = softmax_maps(probs, line_index=self._line_idx,
                                  road_index=self._road_idx,
                                  background_index=self._bg_idx)
        if maps_small.road is None or maps_small.line is None:
            raise ValueError("probability API requires road and line channels")
        out = {}
        for name in ("line", "road", "background"):
            m = getattr(maps_small, name)
            if m is None:
                out[name] = None
                continue
            out[name] = cv2.resize(np.asarray(m, dtype=np.float32), (w, h),
                                   interpolation=cv2.INTER_LINEAR)
        maps = type(maps_small)(
            line=out["line"], road=out["road"], background=out["background"])
        # Match ordinary predict EXACTLY: argmax before nearest-neighbour
        # resizing. Interpolated probabilities are deliberately a separate
        # signal; ties and interpolated boundaries cannot redefine the raw mask.
        raw_road, raw_line = self._argmax_masks(logits, frame_rgb)
        return maps, raw_road, raw_line

    def predict_with_probs(self, frame_rgb: np.ndarray):
        """One inference -> ``(road_mask, line_mask, probability maps)``.

        Same pipeline output as :meth:`predict` (pinned by a test) plus
        the class probabilities of the SAME forward pass, so a caller can
        gate on them (plan phase E1) without paying for a second
        inference.
        """
        return self._predict_timed(frame_rgb, with_probs=True)

    def reset(self) -> None:
        """Clear image-space hysteresis after a discontinuity."""
        self._prev_line = None

    def detect_lines(self, frame_rgb, cam_model, pos, heading,
                     ground_z: float | None = None, *,
                     line_mask: np.ndarray | None = None,
                     road_mask: np.ndarray | None = None,
                     rotation=None, debug: dict | None = None) -> list:
        """Line mask -> LaneMarking list (reuses the classic pipeline).

        The learned line mask is fused with a classic-CV bright-stroke
        mask: the UNet may miss the markings on an unseen scene (bridge /
        coastal roads), while painted lines are physically brighter than
        the asphalt, so a brightness threshold reliably recovers them.
        Both masks share the same ground-plane back-projection pipeline.
        """
        from beamng_autopilot.vision.lanes import (
            LaneMarking, _mask_to_markings, WHITE_SAT_MAX,
            recover_dashed_boundaries)

        # An explicit (possibly empty) mask is authoritative: do not run
        # inference again or discard the head's temporal fusion.
        if line_mask is None:
            predicted_road, line = self.predict(frame_rgb)
            if road_mask is None:
                road_mask = predicted_road
        else:
            line = np.asarray(line_mask, dtype=bool)
            if line.shape != frame_rgb.shape[:2]:
                raise ValueError("line_mask shape must match image shape")
        if road_mask is not None:
            road_mask = np.asarray(road_mask, dtype=bool)
            if road_mask.shape != frame_rgb.shape[:2]:
                raise ValueError("road_mask shape must match image shape")
        cv_white, cv_yellow, ym = self._classic_cv_line_masks(
            frame_rgb, line, WHITE_SAT_MAX, debug=debug)
        # Optional appearance refinement of the mask the CANDIDATES are
        # built from (T11/T08).  Default OFF: measured on dev scenes the
        # polarity-agnostic outlier test is a clean win on one scene
        # (precision 0.194 -> 0.243 at unchanged recall) and a 20-point
        # recall cost on another, and it cannot repair a mask whose recall
        # is zero - so it is a switch to A/B, not a new default.
        # BEAMNG_LINE_REFINE=appearance enables it for the candidate path.
        if os.environ.get("BEAMNG_LINE_REFINE", "off").lower() in (
                "appearance", "1", "on"):
            from beamng_autopilot.vision.seg_probs import refine_line_mask
            line, _ref_stats = refine_line_mask(
                line, road_mask if road_mask is not None else line, frame_rgb,
                on_road_dilate_px=0)
            if debug is not None:
                debug["line_refine"] = dict(_ref_stats)
        out: list = []
        white_mask = (line | cv_white).astype(np.uint8) * 255
        if white_mask.any():
            # Hold the extractor stats in their OWN sub-dict keyed by colour.
            # ``_mask_to_markings`` RESETS ``debug["components"]`` /
            # ``debug["drops"]`` at entry, so handing the same dict to both
            # the white and the yellow pass makes the second erase the
            # first - the white losses - which are exactly the right-edge
            # losses being investigated, would vanish.
            _wdbg: dict = {}
            _white = _mask_to_markings(
                white_mask, "white", cam_model, pos, heading,
                ground_z=ground_z, rotation=rotation, component_roi=True,
                debug=_wdbg)
            if debug is not None:
                debug["white_extract"] = _wdbg
            _kept, _dropped, _gate_on = gate_line_candidates(
                _white, line, road_mask)
            out.extend(_kept)
            if debug is not None:
                debug["line_candidate_gate"] = {"gate": _gate_on,
                                               "kept": len(_kept),
                                               "dropped": dict(_dropped)}
            # The shape gates above keep only long strokes, but the town
            # ``line`` class is mostly short blocks (median 17 components
            # per frame, median height 7 px), so a dashed lane line leaves
            # no usable boundary behind.  Group the discarded collinear
            # fragments back into one long boundary so the own lane can
            # have two detected edges again.
            #
            # This runs on the LEARNED mask, not on ``white_mask``: the
            # classic-CV bright-stroke union above exists to recover paint
            # the model misses, but its texture edges are not paint and
            # they pollute the grouping (measured: grouping the union
            # yields a 23.9% paired rate, the learned mask alone 43.0%).
            #
            # BEAMNG_DASHED_RECOVERY=0 disables the stage (default ON).
            #
            # It was default-OFF because it cost ~70 ms/frame, about half
            # of the whole segmentation stage, and a live A/B showed it
            # losing lane continuity (lane_sel=sensor ~0-3% with it on,
            # 17.7% off) - a stage that doubles the perception cost turns
            # into MISSING perception because the FSD tick defers heads on
            # overrun.  The cost is now fixed: the camera pose is built once
            # per frame instead of once per sampled pixel, and the label
            # image is scanned once instead of once per component, which
            # takes `_mask_fragment_polylines` from 53.7 ms to 3.2 ms
            # (whole stage ~70 ms -> ~3.6 ms).  On a same-episode A/B the
            # benefit is intact: paired own-lane 13.0% -> 28.2% and
            # lane_sel=sensor 27.7% -> 59.7%.
            if os.environ.get("BEAMNG_DASHED_RECOVERY", "1") != "0":
                out.extend(recover_dashed_boundaries(
                    np.asarray(line, dtype=np.uint8) * 255,
                    cam_model, pos, heading, ground_z=ground_z,
                    yellow_mask=ym))
        if cv_yellow.any():
            # 黄色臂的**来源级**实验开关（默认 "1" = 现行为，不改生产默认）：
            #   "0"/"off"      -> 整条黄色臂不产出候选（消融）
            #   "corroborated" -> 只保留"学习掩码也覆盖到"的黄色候选（一致性）
            # 实测（2026-09-27，136 帧人工真值、冻结模型、同一匹配口径）：
            # **两种模式都与默认逐项相同**（C=848 / R=366 / M=114 / 身份 0.3115）
            # —— 这条经典黄色臂在这批帧上**没有产出任何候选**。来源臂分解里的
            # `colour="yellow"` 是**漆色属性**（学习掩码/虚线恢复也按色调标注），
            # 不是"来自黄色臂"；按 colour 归因会得出错误结论（本轮踩过）。
            # 注意：候选来源集合属于**冻结口径**（协议 v5 §3.3），本开关只用于
            # 单因子测量；要改默认必须走协议新版本，不能为了分数临时删来源。
            _yellow_mode = os.environ.get("BEAMNG_LINE_YELLOW_ARM", "1").lower()
            if _yellow_mode in ("0", "off"):
                _m, _info = merge_close_candidates(
                    out, pos=pos, heading=heading, debug=debug)
                return _m
            _ydbg: dict = {}
            out.extend(_yellow_arm_candidates(
                cv_yellow, line, road_mask, cam_model, pos, heading,
                ground_z, rotation, _yellow_mode, _ydbg))
            if debug is not None:
                debug["yellow_extract"] = _ydbg
        # 候选提取的最后一步：同侧近邻合并（参考无关，见
        # ``merge_close_candidates`` 的实测依据）
        _merged, _info = merge_close_candidates(
            out, pos=pos, heading=heading, debug=debug)
        return _merged

    @staticmethod
    def _classic_cv_line_masks(frame_rgb: np.ndarray, line: np.ndarray,
                               white_sat_max: int, *,
                               debug: dict | None = None):
        """Classic-CV bright-stroke recovery (white & yellow paint masks)."""
        from beamng_autopilot.vision.yellow_line_mask import yellow_line_mask
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
        sat = hsv[:, :, 1]
        hue = hsv[:, :, 0]
        val = hsv[:, :, 2]
        # 研究臂 I1（预注册 T16_YELLOW_LINE_SPAN，默认关）：候选提取前做
        # CLAHE 局部对比归一（只影响本函数输入，不改任何默认阈值）。
        _clahe_on = os.environ.get("BEAMNG_CAND_CLAHE", "0") == "1"
        if _clahe_on:
            _cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = _cl.apply(gray)
            val = _cl.apply(val)
        local = cv2.blur(gray, (9, 9))
        bright = gray > local + 12
        # 研究臂 Y1（默认关）：黄线相对阈值（白线阈值保持不变）
        _yrel = os.environ.get("BEAMNG_YELLOW_GATE", "abs") == "rel"
        _ybright = gray > local + (8 if _yrel else 12)
        cv_white = bright & (sat <= white_sat_max)
        if _yrel:
            cv_yellow = ((hue >= 12) & (hue <= 45) & (sat >= 22)
                         & (val >= 85) & _ybright)
        else:
            cv_yellow = ((hue >= 12) & (hue <= 45) & (sat >= 30)
                         & (val >= 100) & _ybright)
        ym = yellow_line_mask(frame_rgb)
        cv_yellow = cv_yellow | ym
        cv_white = cv_white & ~ym
        # 研究臂（默认 "1"=现行为）：关掉经典亮度臂的白漆恢复（BEAMNG_CV_WHITE=0）。
        _cv_white_off = os.environ.get("BEAMNG_CV_WHITE", "1") == "0"
        if _cv_white_off:
            cv_white = np.zeros_like(cv_white)
        if debug is not None:
            debug["mask_counts"] = {
                "line_px": int(np.count_nonzero(line)),
                "bright_px": int(np.count_nonzero(bright)),
                "cv_white_px": int(np.count_nonzero(cv_white)),
                "cv_yellow_px": int(np.count_nonzero(cv_yellow)),
                "yellow_prior_px": int(np.count_nonzero(ym)),
                "yellow_gate_rel": bool(_yrel),
                "clahe": bool(_clahe_on),
                "cv_white_off": bool(_cv_white_off),
            }
        return cv_white, cv_yellow, ym

    def offroad_mask(self, frame_rgb: np.ndarray) -> np.ndarray:
        """True where the frame is NOT asphalt (feeds edge extraction)."""
        road, _ = self.predict(frame_rgb)
        return ~road


class EnsembleSegmenter:
    """双模型概率集成（部署候选，默认不启用；预注册 T16_ENSEMBLE_DEPLOY）。

    与 :class:`Segmenter` 同一接口子集（predict / detect_lines / reset /
    model_path）。概率在模型分辨率平均后 argmax，再走与单模型**完全相同**的
    后处理（``masks_from_model_probs``），因此唯一差异是概率本身。

    fail-closed：任一成员抛异常则整体抛出（由调用方转 perception-unavailable
    → 刹停），绝不"一个成功就用一个"地静默降级。
    """

    def __init__(self, model_paths: list[str] | None = None, *,
                 segmenters: list | None = None, device=None,
                 use_half: bool = True, post_norm_width: int | None = None,
                 weights: list[float] | None = None,
                 line_gate_road: str = "stripped",
                 appearance_gate_rel: bool = False,
                 post_light_banding: bool = True,
                 lowlight_new_comp_rel: float | None = None):
        if segmenters is None:
            if not model_paths or len(model_paths) < 2:
                raise ValueError("EnsembleSegmenter 需要至少两个模型")
            segmenters = [
                Segmenter(model_path=p, device=device, use_half=use_half,
                          post_norm_width=post_norm_width,
                          line_gate_road=line_gate_road,
                          appearance_gate_rel=appearance_gate_rel,
                          post_light_banding=post_light_banding,
                          lowlight_new_comp_rel=lowlight_new_comp_rel)
                for p in model_paths]
        self.segmenters = list(segmenters)
        if len(self.segmenters) < 2:
            raise ValueError("EnsembleSegmenter 需要至少两个成员")
        # 等权是默认；加权仅用于预注册实验（T16_ENSEMBLE_WEIGHTED），
        # 权重和归一化，非法输入直接拒绝（不静默兜底）。
        if weights is None:
            _w = [1.0] * len(self.segmenters)
        else:
            _w = [float(x) for x in weights]
            if len(_w) != len(self.segmenters):
                raise ValueError("weights 数量必须与成员数一致")
            if any(x < 0 for x in _w) or sum(_w) <= 0:
                raise ValueError("weights 必须非负且和 >0")
        _tot = sum(_w)
        self.weights = [x / _tot for x in _w]
        names = "+".join(str(getattr(s, "model_path", "?"))
                         for s in self.segmenters)
        self.model_path = f"ensemble[{names}]"
        self.device = getattr(self.segmenters[0], "device", None)
        self.temporal_smooth = bool(
            getattr(self.segmenters[0], "temporal_smooth", False))
        self.post_norm_width = getattr(
            self.segmenters[0], "post_norm_width", None)
        self.line_gate_road = getattr(
            self.segmenters[0], "line_gate_road", "stripped")
        self.appearance_gate_rel = bool(
            getattr(self.segmenters[0], "appearance_gate_rel", False))
        self.post_light_banding = bool(
            getattr(self.segmenters[0], "post_light_banding", False))
        self.lowlight_new_comp_rel = getattr(
            self.segmenters[0], "lowlight_new_comp_rel", None)
        self.last_timing_ms: dict = {}
        self.last_reset_errors: list[str] = []
        self.route_is_dirt = False

    def predict(self, frame_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        probs = None
        for w, seg in zip(self.weights, self.segmenters):
            p = np.asarray(seg.probability_maps_small(frame_rgb),
                           dtype=np.float32) * float(w)
            probs = p if probs is None else probs + p
        return self.segmenters[0].masks_from_model_probs(frame_rgb, probs)

    def detect_lines(self, frame_rgb, cam_model, pos, heading,
                     ground_z: float | None = None, *,
                     line_mask: np.ndarray | None = None,
                     road_mask: np.ndarray | None = None,
                     rotation=None, debug: dict | None = None):
        if line_mask is None or road_mask is None:
            road, line = self.predict(frame_rgb)
            road_mask = road if road_mask is None else road_mask
            line_mask = line if line_mask is None else line_mask
        return self.segmenters[0].detect_lines(
            frame_rgb, cam_model, pos, heading, ground_z,
            line_mask=line_mask, road_mask=road_mask,
            rotation=rotation, debug=debug)

    def predict_proba(self, frame_rgb, *, _logits=None):
        raise NotImplementedError(
            "EnsembleSegmenter 不提供概率图 API；请用 predict()/detect_lines()")

    def predict_with_probs(self, frame_rgb):
        raise NotImplementedError(
            "EnsembleSegmenter 不提供概率图 API；请用 predict()/detect_lines()")

    def reset(self) -> None:
        # reset 发生在 tick 出错后的恢复路径上：一个成员失败不得阻断其余
        # 成员，也不能静默吞掉——把失败记在实例上供诊断（2026-11-05 复核）。
        self.last_reset_errors: list[str] = []
        for seg in self.segmenters:
            try:
                seg.reset()
            except (OSError, RuntimeError, ValueError, TypeError,
                    AttributeError, AssertionError) as exc:
                self.last_reset_errors.append(
                    f"{type(seg).__name__}: {type(exc).__name__}: {exc}")
