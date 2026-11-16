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
    mask = torch.as_tensor(class_mask, dtype=torch.bool, device=logits.device)
    if mask.dim() == 1:
        blocked = (~mask).view(1, -1, 1, 1).expand_as(logits)
    elif mask.dim() == 2:
        blocked = (~mask).view(mask.shape[0], mask.shape[1], 1, 1).expand_as(
            logits)
    else:
        raise ValueError(f"class_mask 维度只支持 [C] 或 [B,C]，得到 {mask.shape}")
    bad = blocked & (target.unsqueeze(1) == torch.arange(
        logits.shape[1], device=logits.device).view(1, -1, 1, 1))
    if bool(bad.any()):
        raise ValueError(
            "被屏蔽的类出现在目标里：先去掉该类的目标像素（例如 "
            "mask_line_for_loss 把已标注 line 改成 255），否则损失无定义")
    # 全 ignore 的帧（或全 ignore 的批）：`F.cross_entropy` 对"零个有效像素"
    # 求均值会得到 **NaN**（实测：一张全 255 的标签就能让整步变 NaN）。
    # 这里返回"零损失但保留计算图"：不 NaN、也不制造假的梯度。
    if not bool((target != int(ignore_index)).any()):
        return logits.sum() * 0.0
    return F.cross_entropy(logits.masked_fill(blocked, float("-inf")), target,
                           weight=weight, ignore_index=ignore_index)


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
                 band_range: tuple[float, float] = (0.35, 0.60)) -> None:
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
        self.register_buffer("weight",
                             None if weight is None
                             else torch.as_tensor(weight, dtype=torch.float32),
                             persistent=False)

    def forward(self, logits: torch.Tensor, target: torch.Tensor,
                class_mask=None) -> torch.Tensor:
        """``class_mask`` 见 :func:`masked_cross_entropy`。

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
        ce = self._cross_entropy(logits, target, class_mask)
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

    def _cross_entropy(self, logits, target, class_mask):
        """CE 项。``band_weight == 1.0``（默认）走原路径，逐位不变。

        Stage 5a W1：``band_weight != 1.0`` 时改走带逐像素乘子的版本。
        默认值下**不进入**加权分支，所以既有行为与旧版逐位相同
        （``test_default_band_weight_is_bit_identical`` 锁定）。
        """
        if self.band_weight != 1.0:
            return self._band_weighted_ce(logits, target, class_mask)
        if class_mask is not None:
            return masked_cross_entropy(logits, target, class_mask,
                                        weight=self.weight,
                                        ignore_index=self.ignore_index)
        return F.cross_entropy(logits, target, weight=self.weight,
                               ignore_index=self.ignore_index)

    def _band_weighted_ce(self, logits, target, class_mask):
        """带逐像素乘子的 CE（Stage 5a W1，``band_weight != 1.0`` 才调用）。

        实现：按 ``reduction="none"`` 算逐像素 CE，乘上带权重图后对
        **有效像素**求均值。分母用有效像素数（不是全部像素），与
        ``F.cross_entropy`` 的 ignore 语义一致。

        ``class_mask`` 的屏蔽仍走 ``masked_cross_entropy`` 的同一套
        语义：被屏蔽的类从 softmax 分母里去掉（置 ``-inf``），不是
        只把权重置零。
        """
        h, w = logits.shape[-2], logits.shape[-1]
        bw = band_weight_map(h, w, band=self.band_range,
                             weight=self.band_weight,
                             device=logits.device, dtype=torch.float32)
        if class_mask is not None:
            mask = torch.as_tensor(class_mask, dtype=torch.bool,
                                   device=logits.device)
            if mask.dim() == 1:
                blocked = (~mask).view(1, -1, 1, 1).expand_as(logits)
            else:
                blocked = (~mask).view(mask.shape[0], mask.shape[1],
                                       1, 1).expand_as(logits)
            lg = logits.masked_fill(blocked, float("-inf"))
        else:
            lg = logits
        per_px = F.cross_entropy(lg, target, weight=self.weight,
                                 ignore_index=self.ignore_index,
                                 reduction="none")
        valid = (target != self.ignore_index).to(per_px.dtype)
        n_valid = valid.sum()
        if float(n_valid) == 0.0:
            return logits.sum() * 0.0
        return (per_px * bw * valid).sum() / n_valid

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
