"""SegUNet 的编码器旁路（``adapters``，Stage 4h 预注册
T16_P4_TRAINING_STAGE4H_PREREG_20261115）。

钉住三件事：
1. 默认 ``adapters=False`` 时**不创建任何新参数**、state_dict 逐键不变
   → 旧 checkpoint 照旧加载；
2. ``adapters=True`` 且未训练时，前向输出与原模型**逐位相同**
   （零初始化 up 层 ⇒ 旁路贡献恒为 0）；
3. ``set_adapter_scale(0)`` 完全关闭旁路（推理时按域切换用）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beamng_autopilot.vision.segmentation import SegUNet  # noqa: E402


def _n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def test_adapters_off_adds_no_parameters():
    a = SegUNet()
    assert not any(k.startswith("ad_e") for k in a.state_dict())
    assert _n_params(a) == 834931


def test_adapters_on_zero_init_matches_base_output():
    """零初始化旁路必须让带旁路模型的输出与原模型逐位相同。"""
    torch.manual_seed(11)
    base = SegUNet()
    torch.manual_seed(11)
    ad = SegUNet(adapters=True)
    # 把基础权重拷过去（旁路额外键单独保留其零初始化）
    missing = ad.load_state_dict(base.state_dict(), strict=False)
    assert all(k.startswith("ad_e") for k in missing.missing_keys)
    assert not missing.unexpected_keys

    x = torch.rand(2, 3, 64, 96)
    base.eval()
    ad.eval()
    with torch.no_grad():
        yb = base(x)
        ya = ad(x)
    assert torch.equal(yb, ya), "零初始化旁路不得改变前向输出"


def test_adapter_scale_zero_disables_the_branch():
    torch.manual_seed(3)
    ad = SegUNet(adapters=True)
    # 把 up 层改成非零，确认 scale=0 时仍等价于原路径
    with torch.no_grad():
        for name in ("ad_e1", "ad_e2", "ad_e3"):
            getattr(ad, name).up.weight.normal_(0, 0.05)
    x = torch.rand(1, 3, 64, 96)
    ad.eval()
    with torch.no_grad():
        ad.set_adapter_scale(0.0)
        y0 = ad(x)
        ad.set_adapter_scale(1.0)
        y1 = ad(x)
    assert not torch.equal(y0, y1), "非零旁路在 scale=1 时必须改变输出"
    # scale=0 的输出必须与"旁路权重全零"的等价模型一致
    torch.manual_seed(3)
    ad2 = SegUNet(adapters=True)
    ad2.load_state_dict(ad.state_dict())
    with torch.no_grad():
        for name in ("ad_e1", "ad_e2", "ad_e3"):
            getattr(ad2, name).up.weight.zero_()
    ad2.eval()
    with torch.no_grad():
        assert torch.equal(y0, ad2(x))


def test_adapters_are_lightweight():
    """旁路参数量必须远小于主干（预注册实测 +1.07%，上限 2%）。"""
    base = _n_params(SegUNet())
    ad = _n_params(SegUNet(adapters=True))
    extra = ad - base
    assert extra > 0
    assert extra / base < 0.02, f"旁路参数占比 {extra / base:.4f} 超出 2%"
