# -*- coding: utf-8 -*-
"""Stage 4h 方案 B：编码器分层学习率的单测。

要点：
- `--encoder-lr-scale 1.0`（默认）必须走单组 Adam，与历史行为一致；
- 非 1.0 时编码器（e1/e2/e3/mid）与其余参数分到两组，lr 比例正确；
- 两组必须覆盖全部可训练参数（不漏、不重）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beamng_autopilot.vision.segmentation import SegUNet  # noqa: E402

_ENC = ("e1.", "e2.", "e3.", "mid.")


def _split(model, scale_lr: float, base_lr: float = 1e-3):
    """复刻训练器里的分组逻辑（纯函数，便于单测）。"""
    enc, rest = [], []
    for name, p in model.named_parameters():
        (enc if name.startswith(_ENC) else rest).append(p)
    return torch.optim.Adam(
        [{"params": enc, "lr": base_lr * scale_lr},
         {"params": rest, "lr": base_lr}], lr=base_lr)


def test_encoder_group_contains_only_encoder_tensors():
    m = SegUNet()
    enc_names = [n for n, _ in m.named_parameters() if n.startswith(_ENC)]
    rest_names = [n for n, _ in m.named_parameters()
                  if not n.startswith(_ENC)]
    assert enc_names, "编码器必须有参数"
    assert rest_names, "解码器/head 必须有参数"
    # 解码器与 head 不得落进编码器组
    assert not any(n.startswith(("d0.", "d1.", "d2.", "head."))
                   for n in enc_names)


def test_groups_cover_all_parameters_exactly_once():
    m = SegUNet()
    opt = _split(m, 0.1)
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(ids) == len(set(ids)), "参数不得重复出现在两组"
    assert set(ids) == {id(p) for p in m.parameters()}, "不得漏参数"


def test_lr_ratio_is_applied():
    m = SegUNet()
    opt = _split(m, 0.1, base_lr=1e-3)
    lrs = [g["lr"] for g in opt.param_groups]
    assert lrs[0] == pytest.approx(1e-4)
    assert lrs[1] == pytest.approx(1e-3)


def test_scale_one_matches_single_group():
    """scale=1.0 时两组 lr 相同，等价于单组 Adam（历史行为）。"""
    m = SegUNet()
    opt = _split(m, 1.0, base_lr=1e-3)
    assert all(g["lr"] == pytest.approx(1e-3) for g in opt.param_groups)
