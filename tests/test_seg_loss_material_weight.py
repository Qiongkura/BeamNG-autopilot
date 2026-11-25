# -*- coding: utf-8 -*-
"""材质平衡 M1/M2/M3 的回归测试。

预注册 ``docs/T16_MATERIAL_BALANCE_PREREG_20261116.md``。三条硬要求：

1. **默认关**：``white_weight=1.0`` 时损失与旧版逐位相同（不读 rgb）；
2. **M1 只改 CE 类内像素权重**：不改类权重、不改空间权重、不改区域损失；
3. **与 Stage 5a W1 互斥**：同时打开必须抛错（不得混用两个维度）。
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from beamng_autopilot.vision.seg_losses import (
    WHITE_MX_MIN, WHITE_RB_MAX, LineSegLoss, material_weight_map,
    white_line_mask,
)


def _rgb_with_white_and_yellow():
    """构造一帧：白线像素、黄线像素、路面、背景各一块。"""
    rgb = torch.zeros((1, 3, 4, 4), dtype=torch.float32)
    label = torch.zeros((1, 4, 4), dtype=torch.long)
    # 第 0 行：白线（近中性、亮）
    rgb[0, :, 0, :] = torch.tensor([0.76, 0.76, 0.76]).view(3, 1)
    label[0, 0, :] = 2
    # 第 1 行：黄线（R-B 大）
    rgb[0, :, 1, :] = torch.tensor([0.64, 0.60, 0.55]).view(3, 1)
    label[0, 1, :] = 2
    # 第 2 行：路面
    rgb[0, :, 2, :] = torch.tensor([0.2, 0.2, 0.2]).view(3, 1)
    label[0, 2, :] = 1
    # 第 3 行：暗线（亮度不够，不应算白线）
    rgb[0, :, 3, :] = torch.tensor([0.3, 0.3, 0.3]).view(3, 1)
    label[0, 3, :] = 2
    return rgb, label


def test_white_line_mask_selects_only_bright_neutral():
    rgb, label = _rgb_with_white_and_yellow()
    m = white_line_mask(rgb * 255.0, label)
    assert m[0, 0].all(), "白线行应全部命中"
    assert not m[0, 1].any(), "黄线行不应命中（R-B 超阈值）"
    assert not m[0, 2].any(), "路面不是 line 类"
    assert not m[0, 3].any(), "暗线亮度不足"


def test_white_line_mask_ignores_non_line_pixels():
    """即使像素很白，只要不是 line 类就不算。"""
    rgb = torch.full((1, 3, 2, 2), 0.9)
    label = torch.zeros((1, 2, 2), dtype=torch.long)
    label[0, 0, 0] = 2
    m = white_line_mask(rgb * 255.0, label)
    assert int(m.sum()) == 1


def test_material_weight_map_values():
    rgb, label = _rgb_with_white_and_yellow()
    mw = material_weight_map(rgb * 255.0, label, weight=3.0)
    assert mw.shape == (1, 1, 4, 4)
    assert torch.allclose(mw[0, 0, 0], torch.full((4,), 3.0))
    assert torch.allclose(mw[0, 0, 1], torch.ones(4))
    assert torch.allclose(mw[0, 0, 3], torch.ones(4))


def test_material_weight_map_rejects_below_one():
    rgb, label = _rgb_with_white_and_yellow()
    with pytest.raises(ValueError, match=">=1"):
        material_weight_map(rgb * 255.0, label, weight=0.5)


@pytest.mark.parametrize("rgb_layout", ["hwc", "chw"])
def test_material_weight_map_2d_label_shape(rgb_layout):
    """2D label 必须返回 ``(1,H,W)``，不是 ``(H,1,W)``。

    2026-11-25 实测复现：``out.unsqueeze(1)`` 对 2 维张量插在 H 与 W 之间，
    产出 ``(H,1,W)``——形状看着是 3 维、语义全错，与 docstring 承诺的
    ``(1,H,W)`` 不符。当时无生产调用方走这条路径（``_material_weighted_ce``
    恒传 ``(B,3,H,W)``），所以是潜伏契约缺陷，不是现行 bug。这是回归锁。
    """
    rgb, label = _rgb_with_white_and_yellow()
    label2d = label[0]                              # (4,4)
    # rgb 是 (1,3,H,W)，所以 rgb[0] 已是 CHW；HWC 由 permute 得到
    rgb_in = rgb[0] if rgb_layout == "chw" else rgb[0].permute(1, 2, 0)
    mw = material_weight_map(rgb_in * 255.0, label2d, weight=3.0)
    assert mw.shape == (1, 4, 4), (
        f"{rgb_layout}: 2D label 应返回 (1,H,W)，实得 {tuple(mw.shape)}")
    # 第 0 行是白线，必须被放大；形状对了但语义错也能通过 shape 断言，
    # 所以同时核对取值落点。
    assert torch.allclose(mw[0, 0], torch.full((4,), 3.0))
    assert torch.allclose(mw[0, 1], torch.ones(4))


def test_white_weight_default_is_bit_identical():
    """默认 white_weight=1.0 时，传不传 rgb 结果完全相同。"""
    torch.manual_seed(0)
    logits = torch.randn(1, 3, 4, 4, requires_grad=True)
    rgb, label = _rgb_with_white_and_yellow()
    loss = LineSegLoss(w_tversky=0.0, w_cldice=0.0)
    a = loss(logits, label)
    b = loss(logits, label, rgb=rgb)
    assert torch.equal(a, b)


def test_white_weight_requires_rgb():
    torch.manual_seed(0)
    logits = torch.randn(1, 3, 4, 4)
    _rgb, label = _rgb_with_white_and_yellow()
    loss = LineSegLoss(w_tversky=0.0, w_cldice=0.0, white_weight=3.0)
    with pytest.raises(ValueError, match="需要 rgb"):
        loss(logits, label)


def test_white_weight_changes_loss_and_gradients():
    torch.manual_seed(0)
    logits = torch.randn(1, 3, 4, 4, requires_grad=True)
    rgb, label = _rgb_with_white_and_yellow()
    base = LineSegLoss(w_tversky=0.0, w_cldice=0.0)
    weighted = LineSegLoss(w_tversky=0.0, w_cldice=0.0, white_weight=3.0)
    a = base(logits, label)
    b = weighted(logits, label, rgb=rgb)
    assert not torch.isclose(a, b), "白线加权应改变损失值"
    b.backward()
    assert torch.isfinite(logits.grad).all()


def test_white_weight_matches_manual():
    """手算：白线像素 CE ×3，其余 ×1；**分母也乘材质乘子**（加权平均）。

    用 B=2：B=1 时 ``(B,H,W) * (B,1,H,W)`` 的广播恰好无害，抓不到
    "批次维被复制"的缺陷（2026-11-16 实测：B=2 时 CE 正好翻倍）。
    """
    torch.manual_seed(0)
    logits = torch.randn(2, 3, 4, 4)
    rgb, label = _rgb_with_white_and_yellow()
    rgb = rgb.repeat(2, 1, 1, 1)
    label = label.repeat(2, 1, 1)
    loss = LineSegLoss(w_tversky=0.0, w_cldice=0.0, white_weight=3.0)
    got = loss(logits, label, rgb=rgb)

    per_px = torch.nn.functional.cross_entropy(logits, label, reduction="none")
    mw = material_weight_map(rgb * 255.0, label, weight=3.0).squeeze(1)
    assert mw.shape == per_px.shape, "材质乘子必须与逐像素 CE 同形"
    want = (per_px * mw).sum() / mw.sum()
    assert torch.isclose(got, want, atol=1e-6)


def test_white_weight_does_not_scale_with_batch_size():
    """批次维不得被广播复制：B=1 与 B=4 的单样本 CE 应一致。

    这是 2026-11-16 缺陷的直接回归测试——旧实现里 ``mw`` 是
    ``(B,1,H,W)``、``per_px`` 是 ``(B,H,W)``，相乘广播成
    ``(B,B,H,W)``，损失随 B 线性放大。
    """
    torch.manual_seed(0)
    rgb1, label1 = _rgb_with_white_and_yellow()
    logits1 = torch.randn(1, 3, 4, 4)
    loss = LineSegLoss(w_tversky=0.0, w_cldice=0.0, white_weight=3.0)
    one = float(loss(logits1, label1, rgb=rgb1))

    logits4 = logits1.repeat(4, 1, 1, 1)
    rgb4 = rgb1.repeat(4, 1, 1, 1)
    label4 = label1.repeat(4, 1, 1)
    four = float(loss(logits4, label4, rgb=rgb4))
    assert abs(four - one) < 1e-6, (
        f"B=1 得 {one:.6f}、B=4 得 {four:.6f}：批次维被广播复制了")


def test_white_weight_keeps_loss_scale():
    """关键性质：加权后的 CE 与未加权 CE 同量级（不是 ×w 倍、也不是 ×B 倍）。

    2026-11-16 实测教训（两个缺陷叠加）：``mw`` 为 ``(B,1,H,W)`` 与
    ``per_px`` 的 ``(B,H,W)`` 广播成 ``(B,B,H,W)``，B=2 时 CE 正好翻倍；
    分母又不含材质乘子，``white_weight=3.0`` 时训练 loss 从 0.483 升到
    1.777，白线覆盖率反而从 0.389 掉到 0.081。本测试锁定修复后的行为。
    """
    torch.manual_seed(0)
    logits = torch.randn(2, 3, 16, 16)
    rgb = torch.rand(2, 3, 16, 16) * 0.5 + 0.3
    label = torch.zeros((2, 16, 16), dtype=torch.long)
    label[:, :3, :] = 2                       # 前 3 行是线
    label[:, 3:6, :] = 1                      # 中间是路面
    base = LineSegLoss(w_tversky=0.0, w_cldice=0.0)
    a = float(base(logits, label))
    for w in (2.0, 3.0, 5.0):
        weighted = LineSegLoss(w_tversky=0.0, w_cldice=0.0, white_weight=w)
        b = float(weighted(logits, label, rgb=rgb))
        # 加权平均必然落在逐像素 CE 的 [min, max] 内，与未加权值的差异
        # 不应随 w 放大；用 1.5 倍作宽松上界。
        assert b <= a * 1.5 + 1e-6, f"w={w}: {b} 相对未加权 {a} 尺度过大"
        assert b >= a * 0.5 - 1e-6, f"w={w}: {b} 相对未加权 {a} 尺度过小"


def test_white_weight_with_class_mask():
    torch.manual_seed(0)
    logits = torch.randn(1, 3, 4, 4, requires_grad=True)
    rgb, label = _rgb_with_white_and_yellow()
    loss = LineSegLoss(w_tversky=0.0, w_cldice=0.0, white_weight=2.0)
    out = loss(logits, label, class_mask=[True, True, True], rgb=rgb)
    out.backward()
    assert torch.isfinite(out)
    assert torch.isfinite(logits.grad).all()


def test_white_weight_all_ignore_is_zero():
    logits = torch.randn(1, 3, 2, 2, requires_grad=True)
    rgb = torch.full((1, 3, 2, 2), 0.8)
    label = torch.full((1, 2, 2), 255, dtype=torch.long)
    loss = LineSegLoss(w_tversky=0.0, w_cldice=0.0, white_weight=3.0)
    val = loss(logits, label, rgb=rgb)
    assert float(val.detach()) == 0.0
    val.backward()
    assert torch.isfinite(logits.grad).all()


def test_white_weight_rejects_bad_rgb_shape():
    logits = torch.randn(1, 3, 4, 4)
    _rgb, label = _rgb_with_white_and_yellow()
    loss = LineSegLoss(w_tversky=0.0, w_cldice=0.0, white_weight=2.0)
    with pytest.raises(ValueError, match="B,3,H,W"):
        loss(logits, label, rgb=torch.zeros((3, 4, 4)))


def test_white_weight_rejects_below_one():
    with pytest.raises(ValueError, match=">=1"):
        LineSegLoss(white_weight=0.5)


def test_white_and_band_weight_are_mutually_exclusive():
    """预注册 §7：空间带加权与材质加权必须分别验证，不得混用。"""
    torch.manual_seed(0)
    logits = torch.randn(1, 3, 4, 4)
    rgb, label = _rgb_with_white_and_yellow()
    loss = LineSegLoss(w_tversky=0.0, w_cldice=0.0,
                       band_weight=2.0, white_weight=2.0)
    with pytest.raises(ValueError, match="不能同时"):
        loss(logits, label, rgb=rgb)


def test_white_weight_does_not_touch_region_terms():
    """M1 只改 CE；区域项（Tversky/clDice）不受白线权重影响。"""
    torch.manual_seed(0)
    logits = torch.randn(1, 3, 4, 4)
    rgb, label = _rgb_with_white_and_yellow()
    ce_only = LineSegLoss(w_tversky=0.0, w_cldice=0.0, white_weight=3.0)
    with_region = LineSegLoss(w_tversky=1.0, w_cldice=1.0, white_weight=3.0)
    a = ce_only(logits, label, rgb=rgb)
    b = with_region(logits, label, rgb=rgb)
    assert not torch.isclose(a, b), "区域项应仍然生效"
    # 区域项本身与 white_weight 无关：用同一 logits 比两个权重下的差值
    w1 = LineSegLoss(w_tversky=1.0, w_cldice=1.0, white_weight=1.0)
    c = w1(logits, label, rgb=rgb)
    # b - a 应等于 c - a_ce_only_1.0
    a1 = LineSegLoss(w_tversky=0.0, w_cldice=0.0, white_weight=1.0)
    d = a1(logits, label, rgb=rgb)
    assert torch.isclose(b - a, c - d, atol=1e-6)


def test_white_weight_respects_ignore_index():
    """ignore 像素不计入分母，也不被加权。"""
    torch.manual_seed(0)
    logits = torch.randn(1, 3, 4, 4)
    rgb, label = _rgb_with_white_and_yellow()
    label_ig = label.clone()
    label_ig[0, 0, 0] = 255          # 把一个白线像素改成 ignore
    loss = LineSegLoss(w_tversky=0.0, w_cldice=0.0, white_weight=3.0)
    out = loss(logits, label_ig, rgb=rgb)
    per_px = torch.nn.functional.cross_entropy(
        logits, label_ig, ignore_index=255, reduction="none")
    mw = material_weight_map(rgb * 255.0, label_ig, weight=3.0).squeeze(1)
    valid = label_ig != 255
    want = (per_px * mw).sum() / (mw * valid).sum()
    assert torch.isclose(out, want, atol=1e-6)


def test_white_weight_with_class_weight_and_ignore():
    """类权重 + ignore_index 同时存在：分母为 sum(mw*valid*w[target])。

    2026-11-16 实测：``self.weight[target.clamp(min=0)]`` 对 ignore=255 无效，
    训练时在 CUDA 上触发 device-side assert。本测试锁住修复。
    """
    torch.manual_seed(0)
    logits = torch.randn(1, 3, 4, 4)
    rgb, label = _rgb_with_white_and_yellow()
    label[0, 0, 0] = 255
    cw = torch.tensor([0.3, 1.0, 8.7])
    loss = LineSegLoss(w_tversky=0.0, w_cldice=0.0, weight=cw, white_weight=3.0)
    out = loss(logits, label, rgb=rgb)

    per_px = torch.nn.functional.cross_entropy(
        logits, label, weight=cw, ignore_index=255, reduction="none")
    mw = material_weight_map(rgb * 255.0, label, weight=3.0).squeeze(1)
    valid = label != 255
    safe = torch.where(valid, label, torch.zeros_like(label))
    want = (per_px * mw).sum() / (mw * valid * cw[safe]).sum()
    assert torch.isclose(out, want, atol=1e-6)


def test_constants_match_prereg():
    """阈值必须与预注册 §2 冻结值一致（10 / 150）。"""
    assert WHITE_RB_MAX == 10.0
    assert WHITE_MX_MIN == 150.0
