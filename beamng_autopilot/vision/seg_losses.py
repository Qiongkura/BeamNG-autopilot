"""Region losses for the M5-B road/line segmenter's thin line class.

Weighted cross entropy alone collapses on the line class: at 0.07-0.57%
pixel share the cheap solution is "almost never predict line" (held-out
line IoU 0.04-0.13 across runs, logs/m5_seg/eval_v12_matrix.json).  Two
region-level terms attack that directly, both on the line probability
channel vs the line target channel with ignore pixels excluded:

- Tversky (alpha < beta): penalises missed line pixels (FN) harder than
  false positives, lifting thin-line recall.
- soft-clDice: skeleton-overlap loss that keeps the predicted line
  CONNECTED.  Broken-line frames are what starves the per-tick painted
  lateral reference downstream (docs/lateral_reference_diag_20260911.md).

Soft-skeleton follows the differentiable clDice formulation
(Milletari et al. 2021, github.com/jocpae/clDice), 2D cross-shaped
structuring element via separable max-pooling so it stays cheap and
AMP-safe.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

LINE_CLASS = 2
CLDICE_ITERS = 3
#: 白线材质判据（预注册 T16_MATERIAL_BALANCE_PREREG_20261116.md §2）。
#: 实测：白线 R−B = −0.7、黄线 R−B = +25.0；10 与 15 之间是间隔带，不猜。
WHITE_RB_MAX = 10.0
WHITE_MX_MIN = 150.0
#: M2 选帧阈值：白线像素 / 该帧 line 像素 >= 此值才算"白线场景"。
#: 实测白线占比双峰（真白线场景 0.43–0.82，其余 ≤0.03），0.30 落在空档。
WHITE_LINE_FRAME_MIN_FRAC = 0.30
_EPS = 1e-6


def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, (3, 1), 1, (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), 1, (0, 1))
    return torch.min(p1, p2)


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    p1 = F.max_pool2d(img, (3, 1), 1, (1, 0))
    p2 = F.max_pool2d(img, (1, 3), 1, (0, 1))
    return torch.max(p1, p2)


def _soft_open(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate(_soft_erode(img))


def soft_skeleton(img: torch.Tensor, iters: int = CLDICE_ITERS) -> torch.Tensor:
    """Differentiable soft skeleton of a (N, 1, H, W) probability map."""
    img1 = _soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iters):
        img = _soft_erode(img)
        img1 = _soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def tversky_line_loss(prob: torch.Tensor, target: torch.Tensor,
                      valid: torch.Tensor,
                      alpha: float = 0.3, beta: float = 0.7) -> torch.Tensor:
    """Tversky loss on the line channel; beta>alpha favours line recall."""
    p = prob * valid
    t = target * valid
    tp = (p * t).sum()
    fp = (p * (1.0 - t) * valid).sum()
    fn = ((1.0 - p) * t * valid).sum()
    return 1.0 - tp / (tp + alpha * fp + beta * fn + _EPS)


def soft_cldice_line_loss(prob: torch.Tensor, target: torch.Tensor,
                          valid: torch.Tensor,
                          iters: int = CLDICE_ITERS) -> torch.Tensor:
    """1 - clDice between the skeletons of prediction and target.

    Undefined on an empty side (no skeleton to overlap): returns 0 there
    and lets the Tversky term carry the penalty instead of a NaN.
    """
    skel_p = soft_skeleton(prob * valid, iters)
    skel_t = soft_skeleton(target * valid, iters)
    sp = skel_p.sum()
    st = skel_t.sum()
    if float(sp.detach()) < _EPS or float(st.detach()) < _EPS:
        return prob.new_zeros(())
    tprec = ((skel_p * target * valid).sum() / (sp + _EPS)).clamp(0.0, 1.0)
    trec = ((skel_t * prob * valid).sum() / (st + _EPS)).clamp(0.0, 1.0)
    return 1.0 - 2.0 * tprec * trec / (tprec + trec + _EPS)


def masked_cross_entropy(logits: torch.Tensor, target: torch.Tensor,
                         class_mask, *, weight: torch.Tensor | None = None,
                         ignore_index: int = 255) -> torch.Tensor:
    """类屏蔽交叉熵：被屏蔽的类**从 softmax 的分母里去掉**。

    为什么不能只把该类的权重置零：权重只影响"正样本"的拉力，未标注像素仍留在
    分母里当负样本——那等于教模型"未标注的可见漆线就是背景"，正是 T14 §1 禁止的
    错误监督（实测：引擎标注把可见漆线标成沥青）。把该类的 logit 置 ``-inf`` 后，
    softmax 只在允许的类上归一化，该通道既无正样本也无负样本，反向梯度恒为 0。

    ``class_mask`` 支持 ``[C]``（整批一致）与 ``[B, C]``（逐样本）；
    被屏蔽的类**不允许**作为目标出现（否则是自相矛盾的标签，直接报错而不是
    让损失变成 inf 混过去）。
    """
    blocked = _blocked_classes(logits, target, class_mask, ignore_index)
    # 全 ignore 的帧（或全 ignore 的批）：`F.cross_entropy` 对"零个有效像素"
    # 求均值会得到 **NaN**（实测：一张全 255 的标签就能让整步变 NaN）。
    # 这里返回"零损失但保留计算图"：不 NaN、也不制造假的梯度。
    if not bool((target != int(ignore_index)).any()):
        return logits.sum() * 0.0
    return F.cross_entropy(logits.masked_fill(blocked, float("-inf")), target,
                           weight=weight, ignore_index=ignore_index)


def _blocked_classes(logits, target, class_mask, ignore_index):
    """构造屏蔽掩码并拒绝与目标冲突的类别。"""
    mask = torch.as_tensor(class_mask, dtype=torch.bool, device=logits.device)
    if mask.dim() == 1:
        blocked = (~mask).view(1, -1, 1, 1).expand_as(logits)
    elif mask.dim() == 2:
        blocked = (~mask).view(mask.shape[0], mask.shape[1], 1, 1).expand_as(
            logits)
    else:
        raise ValueError(f"class_mask 维度只支持 [C] 或 [B,C]，得到 {mask.shape}")
    bad = blocked & (target != ignore_index).unsqueeze(1) & (target.unsqueeze(1) == torch.arange(
        logits.shape[1], device=logits.device).view(1, -1, 1, 1))
    if bool(bad.any()):
        raise ValueError(
            "被屏蔽的类出现在目标里：先去掉该类的目标像素（例如 "
            "mask_line_for_loss 把已标注 line 改成 255），否则损失无定义")
    return blocked


def white_line_mask(rgb: torch.Tensor, label: torch.Tensor,
                    *, rb_max: float = WHITE_RB_MAX,
                    mx_min: float = WHITE_MX_MIN) -> torch.Tensor:
    """白线像素掩码（材质平衡 M1/M2/M3 臂共用）。

    预注册 ``docs/T16_MATERIAL_BALANCE_PREREG_20261116.md`` §2。为什么
    不能从 annotation 取：注解调色板不区分白/黄（west 左右线都是
    ``SOLID_LINE = [255,196,128]``），实测只能从 RGB 推。

    实测可分性（west a3s0）：白线 mean RGB 193.6/193.9/194.2、R−B = −0.7；
    黄线 164.0/152.3/139.0、R−B = +25.0。阈值 ``rb_max=10`` 与黄线判据
    ``rb_min=15`` 之间留 5 的间隔带，落在带内的像素**不算白线**（不猜）。

    参数
    ----
    rgb : ``(H,W,3)`` / ``(B,H,W,3)``（通道在后）或 ``(3,H,W)`` / ``(B,3,H,W)``
        （通道在前，训练脚本 ``to_tensor`` 的布局），0–255
    label : ``(H,W)`` 或 ``(B,H,W)``，line 类为 2

    返回与 ``label`` 同形状的 bool 掩码。
    """
    a = rgb.to(torch.float32)
    if a.dim() == 4:
        if a.shape[1] == 3:                     # (B,3,H,W)
            r, b = a[:, 0], a[:, 2]
            mx = a.amax(dim=1)
        elif a.shape[-1] == 3:                  # (B,H,W,3)
            r, b = a[..., 0], a[..., 2]
            mx = a.amax(dim=-1)
        else:
            raise ValueError(f"rgb 4 维时通道维必须是 3，得到 {tuple(a.shape)}")
    elif a.dim() == 3:
        if a.shape[0] == 3 and label.dim() == 2:    # (3,H,W)
            r, b = a[0], a[2]
            mx = a.amax(dim=0)
        elif a.shape[-1] == 3:                  # (H,W,3)
            r, b = a[..., 0], a[..., 2]
            mx = a.amax(dim=-1)
        else:
            raise ValueError(f"rgb 3 维时通道维必须是 3，得到 {tuple(a.shape)}")
    else:
        raise ValueError(f"rgb 维度只支持 3 或 4 维，得到 {a.shape}")
    return (label == LINE_CLASS) & ((r - b) <= float(rb_max)) & (mx >= float(mx_min))


def material_weight_map(rgb: torch.Tensor, label: torch.Tensor,
                         *, weight: float,
                         rb_max: float = WHITE_RB_MAX,
                         mx_min: float = WHITE_MX_MIN) -> torch.Tensor:
    """白线像素的逐像素 CE 乘子（M1 臂）。

    返回 ``(1,H,W)``（``label`` 是 2 维）或 ``(B,1,H,W)``（``label`` 是 3 维）：
    白线像素 = ``weight``，其余 = 1.0。``weight=1.0`` 时全 1，调用方应跳过
    （保持逐位不变）。
    """
    if weight < 1.0:
        raise ValueError(f"material weight 必须 >=1（只放大不缩小），得到 {weight}")
    m = white_line_mask(rgb, label, rb_max=rb_max, mx_min=mx_min)
    out = torch.ones_like(m, dtype=torch.float32)
    out[m] = float(weight)
    # 掩码与 label 同形：3 维 `(B,H,W)` 加通道维得到 `(B,1,H,W)`；2 维
    # `(H,W)` 加**批次**维得到 `(1,H,W)`。两者不能用同一个 `unsqueeze(1)`：
    # 对 2 维张量它会插在 H 与 W 之间，产出 `(H,1,W)`——形状看着像 3 维、
    # 语义全错（2026-11-25 实测复现）。
    return out.unsqueeze(1) if out.dim() == 3 else out.unsqueeze(0)


def band_weight_map(h: int, w: int, *, band: tuple[float, float],
                    weight: float, device=None,
                    dtype=torch.float32) -> torch.Tensor:
    """按**归一化画面高度**生成逐像素损失乘子（Stage 5a W1 臂）。

    预注册 ``docs/T16_STAGE5A_PREREG_20261115.md``。动机：west 中带
    （画面高 0.35–0.60）的 raw argmax recall 只有 0.184，而近带 0.57
    ——模型在中带几乎不画线。机制归因确认这不是后处理删的，是模型
    没学出来；中带真值占全帧 7.86%，样本不缺，缺的是**该深度带的
    有效梯度**。

    用归一化高度而非绝对行号，所以同一 band 在不同输入分辨率下
    指向同一物理深度带（训练 536×403、评测原生 144×192 都适用）。

    返回 ``(1, h, w)`` 的乘子图：带内 = ``weight``，带外 = 1.0。
    ``weight=1.0`` 时返回全 1，调用方应直接跳过（保持逐位不变）。
    """
    if not (0.0 <= band[0] < band[1] <= 1.0):
        raise ValueError(f"band 必须是 0<=lo<hi<=1，得到 {band}")
    if weight < 1.0:
        raise ValueError(f"band weight 必须 >=1（只放大不缩小），得到 {weight}")
    r0, r1 = int(round(h * band[0])), int(round(h * band[1]))
    m = torch.ones((1, h, w), device=device, dtype=dtype)
    if r1 > r0:
        m[:, r0:r1, :] = float(weight)
    return m


def boundary_band(mask: torch.Tensor, k: int = 1) -> torch.Tensor:
    """掩码的外侧边界带：``dilate(mask) - mask``（``mask`` 是 (N,1,H,W)）。

    用 max_pool 实现膨胀，AMP 安全且无额外依赖。``k=1`` 得到 1px 环带
    （4x4 方块 → 6x6 膨胀 → 36-16=20 个环带像素）。

    ``max_pool2d`` 的 padding 值固定为 0，对 0/1 掩码等价于"画面外全是
    背景"：贴边的掩码不会在画面边缘外产生假边界，这正是想要的——那里
    没有可监督的边界位置。
    """
    d = F.max_pool2d(mask, kernel_size=2 * k + 1, stride=1, padding=k)
    return (d - mask).clamp(0.0, 1.0)


def boundary_line_loss(prob: torch.Tensor, target: torch.Tensor,
                       valid: torch.Tensor) -> torch.Tensor:
    """边界带上的 Dice：直接惩罚"边界多出/少了 1-2px"。

    为什么需要它：区域损失（CE/Tversky/clDice）对 1px 线宽膨胀几乎不敏感
    ——膨胀 1px 只改变线区域面积的 1-2%，梯度被稀释。实测（T16
    GROWTH_DIRECTION_NEGATIVE）低光假线正是"线宽膨胀 1-2px"，到 GT 距离
    中位 1.0px。这一项把监督集中在边界位置本身。

    ``prob`` / ``target`` 都是 (N,H,W) 的 line 概率与 0/1 目标。
    """
    p = (prob * valid).unsqueeze(1)
    t = (target * valid).unsqueeze(1)
    bp = boundary_band(p)
    bt = boundary_band(t)
    inter = (bp * bt).sum()
    denom = bp.sum() + bt.sum()
    if float(denom.detach()) < _EPS:
        return prob.new_zeros(())
    return 1.0 - 2.0 * inter / (denom + _EPS)


class LineSegLoss(nn.Module):
    """Weighted CE + line-channel Tversky + soft-clDice.

    ``w_tversky`` / ``w_cldice`` of 0 disable the respective region term
    and reduce to the historical weighted-CE behaviour.
    """

    def __init__(self, weight: torch.Tensor | None = None,
                 ignore_index: int = 255,
                 w_tversky: float = 1.0, w_cldice: float = 1.0,
                 cldice_iters: int = CLDICE_ITERS,
                 tversky_alpha: float = 0.3,
                 tversky_beta: float = 0.7,
                 w_boundary: float = 0.0,
                 band_weight: float = 1.0,
                 band_range: tuple[float, float] = (0.35, 0.60),
                 white_weight: float = 1.0) -> None:
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.w_tversky = float(w_tversky)
        self.w_cldice = float(w_cldice)
        self.cldice_iters = int(cldice_iters)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.w_boundary = float(w_boundary)
        # Stage 5a W1：中带损失加权（默认 1.0 = 逐位不变，见 band_weight_map）
        self.band_weight = float(band_weight)
        self.band_range = (float(band_range[0]), float(band_range[1]))
        # 材质平衡 M1：白线像素 CE 加权（默认 1.0 = 逐位不变）
        self.white_weight = float(white_weight)
        if self.white_weight < 1.0:
            raise ValueError(
                f"white_weight 必须 >=1（只放大不缩小），得到 {white_weight}")
        self.register_buffer("weight",
                             None if weight is None
                             else torch.as_tensor(weight, dtype=torch.float32),
                             persistent=False)

    def forward(self, logits: torch.Tensor, target: torch.Tensor,
                class_mask=None, rgb: torch.Tensor | None = None) -> torch.Tensor:
        """``class_mask`` 见 :func:`masked_cross_entropy`。

        ``rgb`` 只在 ``white_weight != 1.0``（材质平衡 M1）时需要，形状
        ``(B,3,H,W)``、值域 0–1（训练脚本的 ``to_tensor`` 输出）。默认
        ``white_weight == 1.0`` 时**完全不读** ``rgb``，既有调用不需要改。

        整条通道被屏蔽时（``class_mask`` 不含 ``LINE_CLASS``）**不计算**
        UNKNOWN/N-A/unverified frames are masked per sample; measured frames in
        the same batch still contribute.  A mixed batch is valid because the
        CE denominator and region-term valid mask are both sample-specific.
        """
        # 整帧/整批都是 ignore：没有任何监督可算。直接交给 F.cross_entropy
        # 会得到 **NaN**（零个有效像素求均值），NaN 会顺着反向传播污染整步权重。
        # 返回"零损失但保留计算图"：不 NaN、不制造假梯度（方案 W1 §6.2 的第 4 条）。
        if not bool((target != self.ignore_index).any()):
            return logits.sum() * 0.0
        line_allowed = True
        line_frame_mask = None
        if class_mask is not None:
            m = torch.as_tensor(class_mask, dtype=torch.bool,
                                device=logits.device)
            if m.dim() == 1:
                line_allowed = bool(m[LINE_CLASS])
                line_frame_mask = m[LINE_CLASS].view(1, 1, 1).expand_as(target)
            elif m.dim() == 2:
                line_frame_mask = m[:, LINE_CLASS].view(-1, 1, 1).expand_as(target)
                line_allowed = bool(m[:, LINE_CLASS].any())
            else:
                raise ValueError(f"class_mask 维度只支持 [C] 或 [B,C]，得到 {m.shape}")
            region_w = 1.0 if line_allowed else 0.0
        else:
            region_w = 1.0
        ce = self._cross_entropy(logits, target, class_mask, rgb)
        if not region_w or (self.w_tversky <= 0.0 and self.w_cldice <= 0.0
                            and self.w_boundary <= 0.0):
            return ce
        prob = F.softmax(logits.float(), dim=1)[:, LINE_CLASS]
        tgt = (target == LINE_CLASS).float()
        valid = (target != self.ignore_index).float()
        if line_frame_mask is not None:
            valid = valid * line_frame_mask.float()
        loss = ce
        loss = self._add_region_terms(loss, prob, tgt, valid)
        return loss

    def _cross_entropy(self, logits, target, class_mask, rgb=None):
        """CE 项。两个加权开关都为默认值时走原路径，逐位不变。

        - ``band_weight != 1.0``：Stage 5a W1 的空间行带加权；
        - ``white_weight != 1.0``：材质平衡 M1 的白线像素加权。

        两者**互斥**：同时打开会抛错，因为预注册要求它们分别验证、
        不得混用（``T16_MATERIAL_BALANCE_PREREG_20261116.md`` §7）。
        默认值下**不进入**任何加权分支，所以既有行为与旧版逐位相同
        （``test_default_band_weight_is_bit_identical`` 锁定）。
        """
        if self.band_weight != 1.0 and self.white_weight != 1.0:
            raise ValueError(
                "band_weight 与 white_weight 不能同时 != 1.0：空间带加权"
                "（Stage 5a W1）与材质加权（M1）是不同维度，须分别验证")
        if self.white_weight != 1.0:
            return self._material_weighted_ce(logits, target, class_mask, rgb)
        if self.band_weight != 1.0:
            return self._band_weighted_ce(logits, target, class_mask)
        if class_mask is not None:
            return masked_cross_entropy(logits, target, class_mask,
                                        weight=self.weight,
                                        ignore_index=self.ignore_index)
        return F.cross_entropy(logits, target, weight=self.weight,
                               ignore_index=self.ignore_index)

    def _material_weighted_ce(self, logits, target, class_mask, rgb):
        """白线像素加权的 CE（材质平衡 M1，``white_weight != 1.0`` 才调用）。

        **加权平均**：``sum(mw * per_px) / sum(mw * valid)``。白线像素的
        **相对**梯度占比上升，整体损失尺度不变。

        两个实现缺陷都在 2026-11-16 实测中被抓到，必须一起记住：

        1. **形状广播**（主因）：``per_px`` 是 ``(B,H,W)``、``mw`` 是
           ``(B,1,H,W)``，直接相乘会广播成 ``(B,B,H,W)``——批次维被复制
           B 次，分子放大约 B 倍。实测 B=2 时 CE 从 2.658 变 5.317（正好
           2 倍）。**必须 ``mw.squeeze(1)``**。
        2. **分母也要乘材质乘子**：只改分子会让结果是"加权和"而非
           "加权平均"，损失尺度随 ``white_weight`` 上升。

        两者叠加使 ``white_weight=3.0`` 时训练 loss 从 0.483 升到 1.777，
        在固定 lr 下等效放大学习率，白线覆盖率反而从 0.389 掉到 0.081。
        这不是"加权无效"，是"加权同时改了损失尺度"。
        """
        if rgb is None:
            raise ValueError(
                "white_weight != 1.0 需要 rgb（形状 (B,3,H,W)、值域 0–1）")
        if rgb.dim() != 4:
            raise ValueError(f"rgb 必须是 (B,3,H,W)，得到 {tuple(rgb.shape)}")
        # mw 与 per_px 必须同形（都是 (B,H,W)），否则广播会复制批次维。
        mw = material_weight_map(rgb * 255.0, target,
                                 weight=self.white_weight).squeeze(1)
        if class_mask is not None:
            blocked = _blocked_classes(logits, target, class_mask, self.ignore_index)
            lg = logits.masked_fill(blocked, float("-inf"))
        else:
            lg = logits
        per_px = F.cross_entropy(lg, target, weight=self.weight,
                                 ignore_index=self.ignore_index,
                                 reduction="none")
        valid = target != self.ignore_index
        if not bool(valid.any()):
            return logits.sum() * 0.0
        denom = self._material_denom(mw, target, valid)
        if not bool(denom > 0):
            raise ValueError("有效目标的材质×类权重之和为零，无法计算加权 CE")
        return (per_px * mw).sum() / denom

    def _material_denom(self, mw, target, valid):
        """加权平均的分母：``sum(mw * valid * w[target])``（无类权重时省略 w）。"""
        if self.weight is None:
            return (mw * valid).sum()
        # 必须先把 ignore 位置换成 0 再索引：clamp(min=0) 对 255 无效，
        # weight[255] 会越界（CUDA 上是 device-side assert）。
        safe = torch.where(valid, target, torch.zeros_like(target))
        return (mw * valid * self.weight[safe]).sum()

    def _band_weighted_ce(self, logits, target, class_mask):
        """带逐像素乘子的 CE（Stage 5a W1，``band_weight != 1.0`` 才调用）。

        按 ``reduction="none"`` 算逐像素 CE，分子乘以带权重图。
        分母与 PyTorch 的 CE 均值一致：无类权重时为有效像素数，
        有类权重时为有效目标的类权重之和；带权重不计入分母。

        ``class_mask`` 的屏蔽仍走 ``masked_cross_entropy`` 的同一套
        语义：被屏蔽的类从 softmax 分母里去掉（置 ``-inf``），不是
        只把权重置零。
        """
        h, w = logits.shape[-2], logits.shape[-1]
        bw = band_weight_map(h, w, band=self.band_range,
                             weight=self.band_weight,
                             device=logits.device, dtype=torch.float32)
        if class_mask is not None:
            blocked = _blocked_classes(logits, target, class_mask, self.ignore_index)
            lg = logits.masked_fill(blocked, float("-inf"))
        else:
            lg = logits
        per_px = F.cross_entropy(lg, target, weight=self.weight,
                                 ignore_index=self.ignore_index,
                                 reduction="none")
        valid = target != self.ignore_index
        if not bool(valid.any()):
            return logits.sum() * 0.0
        denom = (valid.sum() if self.weight is None
                 else self.weight[target[valid]].sum())
        if bool(denom == 0):
            raise ValueError("有效目标的类权重之和为零，无法计算加权 CE")
        return (per_px * bw).sum() / denom

    def _add_region_terms(self, loss, prob, tgt, valid):
        """三项区域/边界损失按权重累加（权重 0 时逐位跳过）。"""
        if self.w_tversky > 0.0:
            loss = loss + self.w_tversky * tversky_line_loss(
                prob, tgt, valid, self.tversky_alpha, self.tversky_beta)
        if self.w_cldice > 0.0:
            loss = loss + self.w_cldice * soft_cldice_line_loss(
                prob, tgt, valid, self.cldice_iters)
        if self.w_boundary > 0.0:
            loss = loss + self.w_boundary * boundary_line_loss(
                prob, tgt, valid)
        return loss
