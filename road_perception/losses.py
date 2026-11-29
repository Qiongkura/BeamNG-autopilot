"""通道资格屏蔽多任务损失（V2：集成 OHEM 难负例挖掘与无标线路面防伪影惩罚）。

核心改进：
1. 样本级通道资格屏蔽（Channel Qualification Masking）保持梯度零泄漏保证；
2. OHEM（Online Hard Example Mining）难负例交叉熵：聚焦抑制夜间窗户亮框、灯杆、
   树枝背光边缘及湿滑沥青拖影上的假阳性（False Positives）；
3. 均衡 Tversky(α=0.55, β=0.45) + 空标线帧显式假阳性压制项（解决纯负样本帧 Tversky 梯度为 0 的盲区）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .contracts import IGNORE_INDEX, N_ROAD_CLASSES, N_SUBCLASSES

_EPS = 1e-6


def _soft_erode(x: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-x, (3, 1), 1, (1, 0))
    p2 = -F.max_pool2d(-x, (1, 3), 1, (0, 1))
    return torch.min(p1, p2)


def _soft_dilate(x: torch.Tensor) -> torch.Tensor:
    p1 = F.max_pool2d(x, (3, 1), 1, (1, 0))
    p2 = F.max_pool2d(x, (1, 3), 1, (0, 1))
    return torch.max(p1, p2)


def soft_skeleton(prob: torch.Tensor, iters: int = 3) -> torch.Tensor:
    opened = _soft_dilate(_soft_erode(prob))
    skel = F.relu(prob - opened)
    cur = prob
    for _ in range(iters):
        cur = _soft_erode(cur)
        opened = _soft_dilate(_soft_erode(cur))
        delta = F.relu(cur - opened)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def compute_gt_tangent_2theta(
    line_target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """基于二维结构张量从标线真值 ``(B, H, W)`` 提取倍角无向切向场 ``(B, 2, H, W)``。"""
    valid_line = (line_target == 1).float().unsqueeze(1)
    smooth = F.avg_pool2d(valid_line, kernel_size=3, stride=1, padding=1)

    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=line_target.device, dtype=torch.float32,
    ).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3).contiguous()

    gx = F.conv2d(smooth, kx, padding=1)
    gy = F.conv2d(smooth, ky, padding=1)

    jxx = F.avg_pool2d(gx * gx, kernel_size=7, stride=1, padding=3)
    jyy = F.avg_pool2d(gy * gy, kernel_size=7, stride=1, padding=3)
    jxy = F.avg_pool2d(gx * gy, kernel_size=7, stride=1, padding=3)

    c2 = jyy - jxx
    s2 = -2.0 * jxy
    coherence = torch.sqrt(c2 * c2 + s2 * s2 + 1e-6)
    target_2t = torch.cat([c2 / coherence, s2 / coherence], dim=1)
    has_grad = (valid_line[:, 0] > 0.5) & (coherence[:, 0] > 5e-3)
    return target_2t, has_grad


class ChannelQualifiedRoadLoss(nn.Module):
    """支持异构数据集与难负例抑制的通道资格多任务损失。"""

    def __init__(
        self,
        *,
        w_road: float = 1.0,
        w_line_ce: float = 1.3,
        w_line_tversky: float = 1.0,
        w_line_cldice: float = 0.4,
        w_subclass: float = 0.85,
        w_tangent: float = 0.25,
        w_symbol_ce: float = 1.0,
        w_symbol_tversky: float = 0.8,
        line_pos_weight: float = 1.35,
        tversky_alpha: float = 0.55,
        tversky_beta: float = 0.45,
        ohem_keep_frac: float = 0.20,
    ):
        super().__init__()
        self.w_road = float(w_road)
        self.w_line_ce = float(w_line_ce)
        self.w_line_tversky = float(w_line_tversky)
        self.w_line_cldice = float(w_line_cldice)
        self.w_subclass = float(w_subclass)
        self.w_tangent = float(w_tangent)
        self.w_symbol_ce = float(w_symbol_ce)
        self.w_symbol_tversky = float(w_symbol_tversky)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.ohem_keep_frac = float(ohem_keep_frac)

        self.register_buffer(
            "road_class_weights",
            torch.tensor([1.0, 1.15, 1.35], dtype=torch.float32)[:N_ROAD_CLASSES],
            persistent=False,
        )
        self.register_buffer(
            "line_class_weights",
            torch.tensor([1.0, float(line_pos_weight)], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "sub_class_weights",
            torch.tensor([0.40, 1.2, 1.5, 1.3, 1.6, 1.2, 1.3], dtype=torch.float32)[:N_SUBCLASSES],
            persistent=False,
        )

    def _road_term(
        self, logits: torch.Tensor, target: torch.Tensor, qual: torch.Tensor
    ) -> torch.Tensor:
        if not bool(qual.any()):
            return logits.sum() * 0.0
        lg = logits[qual].float()
        tg = target[qual].long()
        if not bool((tg != IGNORE_INDEX).any()):
            return logits.sum() * 0.0
        w = self.road_class_weights.to(device=lg.device, dtype=torch.float32)
        return F.cross_entropy(lg, tg, weight=w, ignore_index=IGNORE_INDEX)

    def _line_terms(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        qual: torch.Tensor,
        compute_cldice: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zero = logits.sum() * 0.0
        if not bool(qual.any()):
            return zero, zero, zero
        lg = logits[qual].float()
        tg = target[qual].long()
        valid_mask = tg != IGNORE_INDEX
        if not bool(valid_mask.any()):
            return zero, zero, zero

        w = self.line_class_weights.to(device=lg.device, dtype=torch.float32)
        per_px = F.cross_entropy(lg, tg, weight=w, ignore_index=IGNORE_INDEX, reduction="none")
        valid_losses = per_px[valid_mask]
        mean_ce = valid_losses.mean()
        # OHEM：抽取最难的 20% 有效像素（专门打击灯杆/窗框/树枝/湿滑反光上的高置信误检）
        k_hard = max(1, min(len(valid_losses), int(len(valid_losses) * self.ohem_keep_frac)))
        hard_ce = torch.topk(valid_losses, k=k_hard, sorted=False).values.mean()
        ce = 0.50 * mean_ce + 0.50 * hard_ce

        probs = F.softmax(lg, dim=1)[:, 1:2]
        gt_f = (tg == 1).float().unsqueeze(1)
        val_f = valid_mask.float().unsqueeze(1)

        p = probs * val_f
        t = gt_f * val_f
        tp = (p * t).sum()
        fp = (p * (1.0 - t) * val_f).sum()
        fn = ((1.0 - p) * t * val_f).sum()
        if float(t.sum().detach()) < _EPS:
            # 纯背景/无标线样本：直接压制假阳性激活概率
            tversky = fp / val_f.sum().clamp_min(1.0)
            return ce, tversky, zero

        tversky = 1.0 - tp / (tp + self.tversky_alpha * fp + self.tversky_beta * fn + _EPS)
        if not compute_cldice:
            # 面状符号（斑马线/停止线/箭头）没有拓扑骨架语义，跳过 soft-skeleton 省算力
            return ce, tversky, zero
        skel_p = soft_skeleton(p, iters=3)
        skel_t = soft_skeleton(t, iters=3)
        sp, st = skel_p.sum(), skel_t.sum()
        if float(sp.detach()) < _EPS or float(st.detach()) < _EPS:
            cldice = zero
        else:
            tprec = ((skel_p * t).sum() / (sp + _EPS)).clamp(0.0, 1.0)
            trec = ((skel_t * p).sum() / (st + _EPS)).clamp(0.0, 1.0)
            cldice = 1.0 - 2.0 * tprec * trec / (tprec + trec + _EPS)
        return ce, tversky, cldice

    def _subclass_term(
        self,
        logits: torch.Tensor,
        sub_target: torch.Tensor,
        line_target: torch.Tensor,
        qual: torch.Tensor,
    ) -> torch.Tensor:
        if not bool(qual.any()):
            return logits.sum() * 0.0
        lg = logits[qual].float()
        st = sub_target[qual].long().clone()
        lt = line_target[qual].long()
        st[lt == IGNORE_INDEX] = IGNORE_INDEX
        if not bool((st != IGNORE_INDEX).any()):
            return logits.sum() * 0.0
        w = self.sub_class_weights.to(device=lg.device, dtype=torch.float32)
        return F.cross_entropy(lg, st, weight=w, ignore_index=IGNORE_INDEX)

    def _tangent_term(
        self, pred_tan: torch.Tensor, line_target: torch.Tensor, qual: torch.Tensor
    ) -> torch.Tensor:
        if not bool(qual.any()):
            return pred_tan.sum() * 0.0
        pt = pred_tan[qual].float()
        lt = line_target[qual].long()
        gt_2t, mask = compute_gt_tangent_2theta(lt)
        if not bool(mask.any()):
            return pred_tan.sum() * 0.0
        cos_sim = (pt * gt_2t).sum(dim=1)
        return (1.0 - cos_sim[mask]).mean()

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        q = targets["qual_mask"].to(dtype=torch.bool, device=outputs["line_logits"].device)
        # C1：3 宽为旧契约 (road, line, subclass)；4 宽为 (road, line, symbol, subclass)。
        # symbol 插在索引 2，若把 4 宽错当 3 宽解包，subclass 损失会在 symbol 门上
        # 计算且 loss 照样下降——必须显式断言，绝不静默。
        assert q.shape[1] in (3, 4), (
            f"qual_mask 必须是 3 或 4 通道 (road,line[,symbol],subclass)，实得 {tuple(q.shape)}"
        )
        if q.shape[1] not in (3, 4):
            # ``python -O`` / ``PYTHONOPTIMIZE`` 会剥离上面的 assert；这条兜底
            # 保证 C1 描述的静默错位解包在任何运行模式下都不会发生。
            raise ValueError(
                "qual_mask 必须是 3 或 4 通道 (road,line[,symbol],subclass)，"
                f"实得 {tuple(q.shape)}"
            )
        if q.shape[1] == 3:
            q_road, q_line, q_sub = q[:, 0], q[:, 1], q[:, 2]
            q_sym = None
        else:
            q_road, q_line, q_sym, q_sub = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

        l_road = self._road_term(outputs["road_logits"], targets["road"], q_road)
        l_lce, l_tv, l_cld = self._line_terms(outputs["line_logits"], targets["line"], q_line)
        l_sub = self._subclass_term(
            outputs["subclass_logits"], targets["subclass"], targets["line"], q_sub
        )
        l_tan = self._tangent_term(outputs["tangent"], targets["line"], q_line)

        symbol_zero = outputs["line_logits"].sum() * 0.0
        symbol_supervised = q_sym is not None and "symbol" in targets
        if symbol_supervised and "symbol_logits" not in outputs:
            # 4 宽掩码 + symbol 真值却拿不到符号头：宁可 KeyError，也不能静默
            # 跳过符号监督（否则 loss 照样下降，符号头永远不训练）。
            raise KeyError(
                "targets 含 symbol 且 qual_mask 为 4 宽，但模型输出缺少 "
                "'symbol_logits'：符号头未接入或 outputs 来自旧模型。"
            )
        if symbol_supervised:
            l_sce, l_stv, _ = self._line_terms(
                outputs["symbol_logits"], targets["symbol"], q_sym, compute_cldice=False
            )
            l_sym = self.w_symbol_ce * l_sce + self.w_symbol_tversky * l_stv
        else:
            l_sym = symbol_zero

        total = (
            self.w_road * l_road
            + self.w_line_ce * l_lce
            + self.w_line_tversky * l_tv
            + self.w_line_cldice * l_cld
            + self.w_subclass * l_sub
            + self.w_tangent * l_tan
            + l_sym
        )
        metrics = {
            "total": float(total.detach()),
            "road": float(l_road.detach()),
            "line_ce": float(l_lce.detach()),
            "line_tversky": float(l_tv.detach()),
            "line_cldice": float(l_cld.detach()),
            "subclass": float(l_sub.detach()),
            "tangent": float(l_tan.detach()),
            # ``+ 0.0`` 把 ``-0.0`` 归一成 ``0.0``，避免 metrics JSON 里出现负零。
            "symbol": float(l_sym.detach()) + 0.0,
        }
        return total, metrics


def _kl_spatial(s_logits: torch.Tensor, t_logits: torch.Tensor, temp: float) -> torch.Tensor:
    s_logp = F.log_softmax(s_logits.float() / temp, dim=1)
    t_prob = F.softmax(t_logits.detach().float() / temp, dim=1)
    hw = float(max(1, s_logits.shape[-2] * s_logits.shape[-1]))
    return (F.kl_div(s_logp, t_prob, reduction="batchmean") / hw) * (temp * temp)


class DistillationRoadLoss(nn.Module):
    """跨域师生知识蒸馏损失：融合真值通道资格监督与教师全像素软伪标协同蒸馏。

    核心优势：在 RLMD（未标路面）与 BDD100K（未标路面油漆）的缺失监督通道上，
    冻结的 SegFormer-B2 教师网络为轻量实时学生网络提供连续致密的跨模态软概率指导。

    ## 符号头蒸馏（``kd_symbol``，Phase 3-B）

    双头教师（C5-Rev 之后的所有臂，含 V4）额外输出 ``symbol_logits``。学生如果
    只从真值学符号，那么 CeyMo 的 1847 张训练样本要同时撑起"斑马线/停止线"与
    "导向箭头"两个子语义；教师的软概率里带着它对整幅图的先验，是更密的监督。

    **兼容旧单头教师**：``teacher_out`` 没有 ``symbol_logits`` 或学生没有时，
    ``kd_symbol`` 恒为 0 且**权重一并去除**（不是乘 0 后再归一化），这样旧单头
    蒸馏臂的 kd_total 与历史逐位一致——否则加一路 0 权重也会通过重新分配
    剩余权重悄悄改变历史臂的损失尺度。
    """

    #: 各路的默认权重。符号路只在师生都有 symbol_logits 时启用。
    _BASE_WEIGHTS = {"road": 0.30, "line": 0.40, "sub": 0.22, "tan": 0.08}
    _SYMBOL_WEIGHT = 0.10

    def __init__(
        self,
        base_loss: ChannelQualifiedRoadLoss | None = None,
        *,
        alpha_kd: float = 0.45,
        temperature: float = 2.0,
    ):
        super().__init__()
        self.base = base_loss if base_loss is not None else ChannelQualifiedRoadLoss()
        self.alpha_kd = float(alpha_kd)
        self.temperature = float(temperature)

    def forward(
        self,
        student_out: dict[str, torch.Tensor],
        teacher_out: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        gt_loss, metrics = self.base(student_out, targets)
        t = self.temperature
        kd_road = _kl_spatial(student_out["road_logits"], teacher_out["road_logits"], t)
        kd_line = _kl_spatial(student_out["line_logits"], teacher_out["line_logits"], t)
        kd_sub = _kl_spatial(student_out["subclass_logits"], teacher_out["subclass_logits"], t)
        kd_tan = (
            1.0
            - (
                student_out["tangent"].float()
                * teacher_out["tangent"].detach().float()
            ).sum(dim=1)
        ).mean()

        parts = {
            "road": (kd_road, self._BASE_WEIGHTS["road"]),
            "line": (kd_line, self._BASE_WEIGHTS["line"]),
            "sub": (kd_sub, self._BASE_WEIGHTS["sub"]),
            "tan": (kd_tan, self._BASE_WEIGHTS["tan"]),
        }
        # 符号路：师生都必须有 symbol_logits 才启用。权重不参与归一化时，
        # 旧单头臂的四路权重和仍是 1.00，与历史逐位一致。
        kd_symbol_zero = student_out["line_logits"].sum() * 0.0
        if "symbol_logits" in student_out and "symbol_logits" in teacher_out:
            kd_symbol = _kl_spatial(
                student_out["symbol_logits"], teacher_out["symbol_logits"], t)
            parts["symbol"] = (kd_symbol, self._SYMBOL_WEIGHT)
            wsum = sum(w for _, w in parts.values())
            # 保持 kd_total 的量纲：把五路权重归一化回 1，避免"多一路"变成
            # "整体放大 1.10 倍"，那会让学生臂的 kd 项相对真值项变重。
            kd_total = sum(v * (w / wsum) for v, w in parts.values())
            metrics["kd_symbol"] = float(kd_symbol.detach())
        else:
            kd_symbol = kd_symbol_zero
            kd_total = sum(v * w for v, w in parts.values())
            metrics["kd_symbol"] = 0.0
        total = (1.0 - self.alpha_kd) * gt_loss + self.alpha_kd * kd_total
        metrics["kd"] = float(kd_total.detach())
        metrics["total"] = float(total.detach())
        return total, metrics
