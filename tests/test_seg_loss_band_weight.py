# -*- coding: utf-8 -*-
"""行带加权损失（Stage 5a W1 臂）的单元测试。

预注册：docs/T16_STAGE5A_PREREG_20261115.md。

**语义（本文件锁定，预注册 §3 已同步）**：加权是**空间先验**——
带内**全部像素**（含背景）乘以 ``band_weight``，带外为 1.0。
不是"只加权带内的 line 像素"：后者等价于类权重，而类层面的
召回压力已由 Tversky(beta=0.7) 承担；本臂要检验的是"模型在该
深度带整体训练信号不足"这一假设。

要求：
1. 默认（band_weight=1.0）与旧行为**逐位相同**；
2. 带内像素乘子 = band_weight，带外 = 1.0；
3. 行带按**归一化高度**定义，与输入分辨率无关；
4. 全 ignore 帧仍返回零损失且不 NaN；
5. ignore 像素不参与损失；
6. 加权 CE 与手工计算一致。
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from beamng_autopilot.vision.seg_losses import LineSegLoss, band_weight_map


def _logits(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, 3, 16, 16, generator=g, requires_grad=True)


def test_default_band_weight_is_bit_identical():
    """band_weight=1.0（默认）必须与不传该参数逐位相同。"""
    tgt = torch.zeros(1, 16, 16, dtype=torch.long)
    tgt[0, 6:10, 4:12] = 2
    a = LineSegLoss(w_tversky=0.0, w_cldice=0.0)
    b = LineSegLoss(w_tversky=0.0, w_cldice=0.0, band_weight=1.0)
    la = a(_logits(), tgt)
    lb = b(_logits(), tgt)
    assert torch.equal(la, lb), f"{la.item()} != {lb.item()}"


def test_band_weight_map_rows():
    """band_weight_map：带内 = weight，带外 = 1.0，按归一化高度取整。"""
    m = band_weight_map(16, 16, band=(0.35, 0.60), weight=4.0)
    assert m.shape == (1, 16, 16)
    # 16*0.35=5.6→6, 16*0.60=9.6→10 ⇒ 行 6..9
    assert m[0, 5, 0].item() == 1.0
    assert m[0, 6, 0].item() == 4.0
    assert m[0, 9, 0].item() == 4.0
    assert m[0, 10, 0].item() == 1.0
    assert sorted(m.unique().tolist()) == [1.0, 4.0]


def test_band_weight_map_rejects_bad_args():
    """非法 band / weight 必须报错，不静默钳制。"""
    import pytest
    with pytest.raises(ValueError, match="band"):
        band_weight_map(8, 8, band=(0.6, 0.35), weight=2.0)
    with pytest.raises(ValueError, match="band"):
        band_weight_map(8, 8, band=(0.0, 1.5), weight=2.0)
    with pytest.raises(ValueError, match="weight"):
        band_weight_map(8, 8, band=(0.35, 0.60), weight=0.5)


def test_band_weighted_ce_matches_manual():
    """加权 CE = Σ(per_px_ce × band × valid) / Σ(valid)，与手工一致。"""
    tgt = torch.zeros(1, 16, 16, dtype=torch.long)
    tgt[0, 6:9, 4:12] = 2
    lg = _logits(11)
    loss = LineSegLoss(w_tversky=0.0, w_cldice=0.0, band_weight=3.0,
                       band_range=(0.35, 0.60))
    got = float(loss(lg, tgt).detach())

    per_px = F.cross_entropy(lg, tgt, reduction="none")
    bw = band_weight_map(16, 16, band=(0.35, 0.60), weight=3.0)
    valid = (tgt != 255).float()
    want = float(((per_px * bw * valid).sum() / valid.sum()).detach())
    assert abs(got - want) < 1e-6, f"{got} != {want}"


def test_band_weight_weights_background_inside_band():
    """带内的**背景**像素也被加权（空间先验，非类权重）。

    真值全在带外时，加权版与未加权版**不相等**——因为带内背景
    乘子不是 1。这条测试把语义钉死，防止后续误改成"只加权 line"。
    """
    tgt = torch.zeros(1, 16, 16, dtype=torch.long)
    tgt[0, 13:15, 4:12] = 2          # 行 13-14 → 带外
    base = LineSegLoss(w_tversky=0.0, w_cldice=0.0)
    w4 = LineSegLoss(w_tversky=0.0, w_cldice=0.0, band_weight=4.0,
                     band_range=(0.35, 0.60))
    lg = _logits(4)
    a = float(base(lg, tgt).detach())
    b = float(w4(lg, tgt).detach())
    assert abs(a - b) > 1e-3, (
        f"带内背景未被加权：{a} vs {b}（若相等说明实现退化成只加权 line）")


def test_band_weight_is_resolution_independent():
    """同一相对位置、不同分辨率，带内像素比例一致（按归一化高度）。"""
    def _share(h: int) -> float:
        m = band_weight_map(h, h, band=(0.35, 0.60), weight=2.0)
        return float((m > 1.0).float().mean())

    s16, s32, s144 = _share(16), _share(32), _share(144)
    # 允许取整误差：0.25 是理论占比，离散化后在 ±0.05 内
    for s in (s16, s32, s144):
        assert abs(s - 0.25) < 0.05, f"带占比 {s} 偏离 0.25 过多"
    assert abs(s16 - s144) < 0.06, f"{s16} vs {s144} 分辨率依赖过强"


def test_band_weight_all_ignore_still_zero():
    """全 ignore 帧：零损失、不 NaN、保留计算图。"""
    tgt = torch.full((1, 16, 16), 255, dtype=torch.long)
    loss = LineSegLoss(w_tversky=0.0, w_cldice=0.0, band_weight=4.0)
    lg = _logits(2)
    val = loss(lg, tgt)
    assert float(val) == 0.0
    assert not torch.isnan(val)
    assert val.requires_grad


def test_band_weight_keeps_ignore_excluded():
    """ignore 像素不参与损失：改动 ignore 区域的 logits 不影响结果。"""
    tgt = torch.zeros(1, 16, 16, dtype=torch.long)
    tgt[0, 6:9, 4:12] = 2
    tgt[0, :4, :] = 255              # 顶部 ignore
    loss = LineSegLoss(w_tversky=0.0, w_cldice=0.0, band_weight=2.0)
    lg1 = _logits(3)
    lg2 = lg1.detach().clone()
    lg2[:, :, :4, :] += 50.0         # 只改 ignore 区
    a = float(loss(lg1, tgt).detach())
    b = float(loss(lg2, tgt).detach())
    assert abs(a - b) < 1e-6, f"ignore 区影响了损失：{a} vs {b}"


@pytest.mark.parametrize("class_mask", [None, [True, False, True],
                                         [[True, False, True]]])
def test_weighted_band_ce_and_gradients(class_mask):
    """类权重分母不含 ignore 或空间乘子，梯度也与手工公式一致。"""
    target = torch.tensor([[[0, 2], [255, 0], [2, 255], [0, 2]]])
    weight = torch.tensor([0.5, 2.0, 3.0])
    logits = torch.randn(1, 3, 4, 2, generator=torch.Generator().manual_seed(42),
                         requires_grad=True)
    reference_logits = logits.detach().clone().requires_grad_()
    loss = LineSegLoss(weight=weight, w_tversky=0, w_cldice=0,
                       band_weight=3, band_range=(0.25, 0.75))
    actual = loss(logits, target, class_mask=class_mask)
    ref = reference_logits
    if class_mask is not None:
        ref = ref.masked_fill(torch.tensor([False, True, False]).view(1, 3, 1, 1),
                              float('-inf'))
    per_pixel = F.cross_entropy(ref, target, weight=weight, ignore_index=255,
                                reduction='none')
    band = band_weight_map(4, 2, band=(0.25, 0.75), weight=3)
    expected = (per_pixel * band).sum() / weight[target[target != 255]].sum()
    torch.testing.assert_close(actual, expected)
    actual.backward()
    expected.backward()
    torch.testing.assert_close(logits.grad, reference_logits.grad)
    assert torch.count_nonzero(logits.grad.permute(0, 2, 3, 1)[target == 255]) == 0
    if class_mask is not None:
        assert torch.count_nonzero(logits.grad[:, 1]) == 0


def test_weighted_band_zero_denominator_raises():
    loss = LineSegLoss(weight=torch.tensor([0., 1., 0.]), w_tversky=0,
                       w_cldice=0, band_weight=2)
    target = torch.tensor([[[0, 2], [255, 0]]])
    with pytest.raises(ValueError, match="类权重之和为零"):
        loss(torch.randn(1, 3, 2, 2), target)


def test_weighted_band_all_ignore_backward():
    loss = LineSegLoss(weight=torch.zeros(3), w_tversky=0, w_cldice=0,
                       band_weight=2)
    logits = torch.randn(1, 3, 2, 2, requires_grad=True)
    result = loss(logits, torch.full((1, 2, 2), 255, dtype=torch.long))
    result.backward()
    assert result.item() == 0
    assert torch.count_nonzero(logits.grad) == 0


@pytest.mark.parametrize("band_weight", [1., 2.])
@pytest.mark.parametrize("class_mask", [[True, False, True],
                                         [[True, False, True]]])
def test_mask_conflict_raises_in_both_paths(band_weight, class_mask):
    loss = LineSegLoss(w_tversky=0, w_cldice=0, band_weight=band_weight)
    with pytest.raises(ValueError, match="被屏蔽的类出现在目标里"):
        loss(torch.randn(1, 3, 2, 2), torch.ones(1, 2, 2, dtype=torch.long),
             class_mask=class_mask)


@pytest.mark.parametrize("band_weight", [1., 2.])
def test_mask_ignores_class_id_used_as_ignore_index(band_weight):
    loss = LineSegLoss(ignore_index=1, w_tversky=0, w_cldice=0,
                       band_weight=band_weight)
    logits = torch.randn(1, 3, 2, 2, requires_grad=True)
    target = torch.tensor([[[0, 1], [2, 1]]])
    result = loss(logits, target, class_mask=[True, False, True])
    result.backward()
    assert torch.isfinite(result)
    assert torch.count_nonzero(logits.grad[:, 1]) == 0


def test_default_weighted_ce_matches_pytorch():
    logits = _logits(9)
    target = torch.randint(0, 3, (1, 16, 16), generator=torch.Generator().manual_seed(8))
    target[:, :2] = 255
    weight = torch.tensor([0.5, 2., 3.])
    loss = LineSegLoss(weight=weight, w_tversky=0, w_cldice=0)
    assert torch.equal(loss(logits, target),
                       F.cross_entropy(logits, target, weight=weight, ignore_index=255))
