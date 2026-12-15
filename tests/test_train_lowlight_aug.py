# -*- coding: utf-8 -*-
"""低光训练侧改进的单测（预注册 T16_TRAINING_SIDE_LOWLIGHT_20261111）。

覆盖两项新功能：
- `--aug-lowlight`：天空锚点光照再映射 + 前照灯光锥 + 低光噪声；
- `--line-boundary-weight`：边界带 Dice 损失项。
两项都必须**默认关闭时逐位保持既有行为**。
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

from beamng_autopilot.vision.seg_losses import (
    LineSegLoss, boundary_band, boundary_line_loss)

ROOT = Path(__file__).resolve().parents[1]


def _load_train_module():
    """只解析 m5_train_seg 的 AST，不 import（它依赖 torch 之外的运行时）。"""
    src = (ROOT / "scripts" / "m5_train_seg.py").read_text(encoding="utf-8")
    return ast.parse(src)


# ---------------------------------------------------------------- boundary

def test_boundary_band_is_the_outer_ring():
    """4x4 方块膨胀成 6x6，环带 = 36-16 = 20 像素。"""
    m = torch.zeros(1, 1, 8, 8)
    m[0, 0, 2:6, 2:6] = 1.0
    assert float(boundary_band(m).sum()) == 20.0


def test_boundary_band_excludes_the_mask_itself():
    m = torch.zeros(1, 1, 8, 8)
    m[0, 0, 2:6, 2:6] = 1.0
    band = boundary_band(m)
    assert not (band * m).any()


def test_perfect_prediction_has_zero_boundary_loss():
    m = torch.zeros(1, 1, 8, 8)
    m[0, 0, 2:6, 2:6] = 1.0
    p = m.squeeze(1)
    assert float(boundary_line_loss(p, p, torch.ones(1, 8, 8))) == 0.0


def test_one_pixel_dilation_is_penalised():
    """1px 线宽膨胀——正是 T16 量到的假线形态——必须产生非零损失。"""
    t = torch.zeros(1, 1, 8, 8)
    t[0, 0, 2:6, 2:6] = 1.0
    p = torch.zeros(1, 1, 8, 8)
    p[0, 0, 1:7, 1:7] = 1.0                    # 每侧多 1px
    loss = float(boundary_line_loss(p.squeeze(1), t.squeeze(1),
                                    torch.ones(1, 8, 8)))
    assert loss > 0.5, f"1px 膨胀的边界损失应显著，得到 {loss}"


def test_empty_target_returns_zero_not_nan():
    p = torch.zeros(1, 8, 8)
    t = torch.zeros(1, 8, 8)
    loss = boundary_line_loss(p, t, torch.ones(1, 8, 8))
    assert torch.isfinite(loss) and float(loss) == 0.0


def test_boundary_weight_defaults_to_zero():
    """默认 0：LineSegLoss 的行为与加入本项之前逐位一致。"""
    sig = inspect.signature(LineSegLoss.__init__)
    assert sig.parameters["w_boundary"].default == 0.0


def test_zero_weight_matches_legacy_loss():
    torch.manual_seed(0)
    logits = torch.randn(2, 3, 16, 16)
    target = torch.randint(0, 3, (2, 16, 16))
    w = torch.tensor([1.0, 1.0, 2.0])
    legacy = LineSegLoss(weight=w, w_tversky=1.0, w_cldice=1.0)
    with_b = LineSegLoss(weight=w, w_tversky=1.0, w_cldice=1.0, w_boundary=0.0)
    assert torch.allclose(legacy(logits, target), with_b(logits, target))


def test_positive_weight_changes_the_loss():
    torch.manual_seed(0)
    logits = torch.randn(2, 3, 16, 16)
    target = torch.randint(0, 3, (2, 16, 16))
    w = torch.tensor([1.0, 1.0, 2.0])
    a = LineSegLoss(weight=w, w_tversky=1.0, w_cldice=1.0, w_boundary=0.0)
    b = LineSegLoss(weight=w, w_tversky=1.0, w_cldice=1.0, w_boundary=0.5)
    assert not torch.allclose(a(logits, target), b(logits, target))


def test_all_region_terms_zero_reduces_to_ce():
    """三项全关 = 纯加权 CE（历史行为）。"""
    torch.manual_seed(0)
    logits = torch.randn(2, 3, 16, 16)
    target = torch.randint(0, 3, (2, 16, 16))
    w = torch.tensor([1.0, 1.0, 2.0])
    crit = LineSegLoss(weight=w, w_tversky=0.0, w_cldice=0.0, w_boundary=0.0)
    ce = torch.nn.functional.cross_entropy(logits, target, weight=w)
    assert torch.allclose(crit(logits, target), ce)


# ------------------------------------------------------------- augmentation

def test_aug_lowlight_cli_defaults_off():
    tree = _load_train_module()
    found = {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and getattr(node.func, "attr", "") == "add_argument"):
            for a in node.args:
                if isinstance(a, ast.Constant) and isinstance(a.value, str):
                    found[a.value] = node
    assert "--aug-lowlight" in found
    kw = {k.arg: k.value for k in found["--aug-lowlight"].keywords}
    assert isinstance(kw.get("action"), ast.Constant)
    assert kw["action"].value == "store_true"


def test_line_boundary_weight_cli_defaults_zero():
    tree = _load_train_module()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and getattr(node.func, "attr", "") == "add_argument"):
            for a in node.args:
                if (isinstance(a, ast.Constant)
                        and a.value == "--line-boundary-weight"):
                    kw = {k.arg: k.value for k in node.keywords}
                    assert isinstance(kw["default"], ast.Constant)
                    assert kw["default"].value == 0.0
                    return
    pytest.fail("--line-boundary-weight 未定义")


def test_lowlight_remap_lands_sky_in_target_band():
    """再映射后天空 p90 必须落在 [80,120]（真低光区间）。"""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from m5_train_seg import _lowlight_remap
    rng = np.random.default_rng(0)
    frame = np.full((64, 64, 3), 200, np.uint8)     # 明亮白天
    frame[:16] = 220                                # 天空更亮
    out = _lowlight_remap(frame, rng)
    sky = float(np.percentile(out[:16].max(axis=2), 90))
    assert 80.0 <= sky <= 120.0, f"天空 p90={sky} 不在目标区间"


def test_headlight_cone_brightens_near_field_more_than_far():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from m5_train_seg import _headlight_cone
    rng = np.random.default_rng(0)
    frame = np.full((80, 80, 3), 60, np.uint8)
    out = _headlight_cone(frame, rng).astype(np.float32)
    near = out[-8:].mean()                          # 画面底部
    far = out[:8].mean()                            # 画面顶部
    assert near > far, f"近场 {near} 应亮于远场 {far}"


def test_lowlight_noise_is_stronger_in_dark_regions():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from m5_train_seg import _lowlight_noise
    rng = np.random.default_rng(0)
    frame = np.full((64, 64, 3), 30, np.uint8)
    frame[:32] = 220                                # 上半亮、下半暗
    out = _lowlight_noise(frame, rng).astype(np.float32)
    dark_std = float((out[32:] - 30.0).std())
    bright_std = float((out[:32] - 220.0).std())
    assert dark_std > bright_std, (
        f"暗区噪声 {dark_std} 应大于亮区 {bright_std}")


def test_augment_lowlight_off_is_bitwise_identical():
    """lowlight=False 时 `_augment` 不得改变输出（默认行为不变）。"""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from m5_train_seg import _augment
    rng = np.random.default_rng(7)
    frame = (np.full((32, 32, 3), 128, np.uint8),
             np.zeros((32, 32), np.uint8))
    a = _augment(frame, np.random.default_rng(7), lowlight=False)
    b = _augment(frame, np.random.default_rng(7))
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])


def test_augment_lowlight_on_changes_colour_not_label():
    """开启后只改颜色，标签必须逐位不变（几何增强之后才做）。"""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from m5_train_seg import _augment
    frame = (np.full((32, 32, 3), 200, np.uint8),
             np.zeros((32, 32), np.uint8))
    a = _augment(frame, np.random.default_rng(3), lowlight=False)
    b = _augment(frame, np.random.default_rng(3), lowlight=True)
    assert np.array_equal(a[1], b[1]), "标签被低光增强改动了"
    assert not np.array_equal(a[0], b[0]), "低光增强没有改变颜色"


def test_lowlight_switch_is_recorded_in_both_checkpoints(tmp_path) -> None:
    """Round-3 provenance: checkpoint_last and best must show the flag."""
    import os
    import subprocess
    import sys
    import torch
    d = tmp_path / "runs" / "front_main"
    d.mkdir(parents=True, exist_ok=True)
    for i in range(4):
        colour = np.full((16, 20, 3), 40 + i * 5, np.uint8)
        label = np.zeros((16, 20), np.uint8)
        label[4:12, :] = 1
        np.savez(d / f"frame_{i:05d}.npz", colour=colour, label=label)
    env = dict(os.environ)
    env["BEAMNG_LOGS_DIR"] = str(tmp_path / "logs")
    common = [sys.executable, str(ROOT / "scripts" / "m5_train_seg.py"),
              "--runs", str(d), "--split", "tail", "--val-frac", "0.5",
              "--epochs", "1", "--batch", "2", "--device", "cpu",
              "--ignore-line-class", "--line-tversky-weight", "0",
              "--line-cldice-weight", "0"]
    for name, extra, expected in (("out_off", [], False),
                                  ("out_on", ["--aug-lowlight"], True)):
        out = tmp_path / name
        r = subprocess.run(
            common + ["--out", str(out), "--metrics-run", name] + extra,
            capture_output=True, text=True, env=env, timeout=900)
        assert r.returncode == 0, r.stdout[-800:] + r.stderr[-400:]
        for ckpt in ("checkpoint_last.pt", "best.pt"):
            blob = torch.load(out / ckpt, map_location="cpu",
                              weights_only=True)
            assert blob["train_args"]["aug_lowlight"] is expected, (
                name, ckpt)
