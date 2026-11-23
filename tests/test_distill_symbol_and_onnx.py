# -*- coding: utf-8 -*-
"""Phase 3-B 代码准备：符号头蒸馏、ONNX 五路导出、教师加载。

守四件事：

1. **``kd_symbol`` 只在师生都有 ``symbol_logits`` 时启用**，并且**旧单头
   路径的 kd_total 与历史公式逐位一致**——多一路权重如果参与归一化，
   历史单头蒸馏臂的损失尺度会被悄悄改变，那不是"兼容旧教师"，那是
   把旧实验的口径改了。
2. **ONNX 五路导出的数值与 PyTorch 对齐**（max diff < 1e-3）。导出"成功"
   但输出错位是部署端最难查的一类故障：输出名对、shape 对，值不对。
3. **无符号头的旧权重不能导出符号路**，必须抛 ValueError，不允许静默
   导出一个随机初始化的头。
4. **V4 教师能被 ``--teacher-ckpt`` 的加载方式原样载入**（strict=True），
   否则开训后第一个 step 才炸。
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from road_perception import (
    CQRoadNet,
    ChannelQualifiedRoadLoss,
    DistillationRoadLoss,
    IGNORE_INDEX,
    RoadPerceptionConfig,
    RoadRecognizer,
)
from road_perception.model import _ONNXExportWrapper


def _targets(b: int, h: int, w: int, *, symbol: bool = True) -> dict:
    t = {
        "road": torch.full((b, h, w), IGNORE_INDEX, dtype=torch.long),
        "line": torch.randint(0, 2, (b, h, w), dtype=torch.long),
        "subclass": torch.randint(0, 7, (b, h, w), dtype=torch.long),
        "qual_mask": torch.tensor([[False, True, True], [False, True, True]]),
    }
    if symbol:
        t["symbol"] = torch.randint(0, 2, (b, h, w), dtype=torch.long)
    return t


def _pair(fpn: int = 16):
    student = CQRoadNet(backbone="resnet18", fpn_channels=fpn, pretrained=False)
    teacher = CQRoadNet(backbone="resnet18", fpn_channels=fpn, pretrained=False).eval()
    return student, teacher


# ---------------------------------------------------------------------------
# 1. kd_symbol
# ---------------------------------------------------------------------------

def test_kd_symbol_activates_when_both_sides_have_the_head():
    student, teacher = _pair()
    kd = DistillationRoadLoss(alpha_kd=0.45, temperature=2.0)
    x = torch.rand(2, 3, 64, 64)
    s_out = student(x)
    with torch.no_grad():
        t_out = teacher(x)
    assert "symbol_logits" in s_out and "symbol_logits" in t_out

    loss, metrics = kd(s_out, t_out, _targets(2, 64, 64))
    assert "kd_symbol" in metrics
    assert metrics["kd_symbol"] >= 0.0
    assert not torch.isnan(loss)


def test_kd_symbol_gives_gradient_to_the_symbol_head():
    """符号路必须真的产生梯度，否则它只是个记数项。"""
    student, teacher = _pair()
    kd = DistillationRoadLoss(alpha_kd=0.45, temperature=2.0)
    x = torch.rand(2, 3, 64, 64)
    s_out = student(x)
    with torch.no_grad():
        t_out = teacher(x)
    loss, _ = kd(s_out, t_out, _targets(2, 64, 64))
    loss.backward()
    grads = [p.grad.abs().max() for p in student.symbol_head.parameters()
             if p.grad is not None]
    assert grads and float(max(grads)) > 0.0


def test_single_head_path_matches_the_historical_formula_bit_for_bit():
    """旧单头教师的 kd 必须与加 ``kd_symbol`` 之前的公式完全一致。

    这不是"差不多"的问题：如果五路权重参与归一化，历史单头蒸馏臂的
    kd_total 会整体缩放，之前所有单头实验的数字都不再可复现。
    """
    student, teacher = _pair()
    kd = DistillationRoadLoss(alpha_kd=0.45, temperature=2.0)
    x = torch.rand(2, 3, 64, 64)
    s_out = {k: v for k, v in student(x).items() if k != "symbol_logits"}
    with torch.no_grad():
        t_out = {k: v for k, v in teacher(x).items() if k != "symbol_logits"}

    _, metrics = kd(s_out, t_out, _targets(2, 64, 64, symbol=False))
    assert metrics["kd_symbol"] == 0.0

    # 历史公式（kd_symbol 之前的那五行）原地重算一遍
    import torch.nn.functional as F

    def _kl(a, b, temp=2.0):
        sl = F.log_softmax(a.float() / temp, dim=1)
        tp = F.softmax(b.detach().float() / temp, dim=1)
        hw = float(max(1, a.shape[-2] * a.shape[-1]))
        return (F.kl_div(sl, tp, reduction="batchmean") / hw) * (temp * temp)

    expected = (
        0.30 * _kl(s_out["road_logits"], t_out["road_logits"])
        + 0.40 * _kl(s_out["line_logits"], t_out["line_logits"])
        + 0.22 * _kl(s_out["subclass_logits"], t_out["subclass_logits"])
        + 0.08 * (1.0 - (s_out["tangent"].float()
                         * t_out["tangent"].detach().float()).sum(dim=1)).mean()
    )
    assert metrics["kd"] == pytest.approx(float(expected.detach()), abs=1e-6)


def test_five_way_weights_are_renormalised_not_inflated():
    """多一路不能让学生臂的 kd 项相对真值项变重。

    这是**行为**断言，不是断言常量表：直接按定义重算五路归一化加权和，
    与 ``metrics["kd"]`` 对齐。如果哪天有人把 ``w / wsum`` 改回 ``w``，
    这里立刻变红（已验证：变异后此测试失败）。
    """
    student, teacher = _pair()
    kd = DistillationRoadLoss(alpha_kd=0.45, temperature=2.0)
    x = torch.rand(2, 3, 64, 64)
    s_out = student(x)
    with torch.no_grad():
        t_out = teacher(x)
    _, metrics = kd(s_out, t_out, _targets(2, 64, 64))

    w = dict(DistillationRoadLoss._BASE_WEIGHTS)
    w["symbol"] = DistillationRoadLoss._SYMBOL_WEIGHT
    wsum = sum(w.values())
    assert wsum > 1.0, "五路原始权重和应大于 1，归一化才不是空操作"

    # 按归一化定义重算；未归一化的话 kd_total 会整体放大 wsum 倍。
    import torch.nn.functional as F

    def _kl(a, b, temp=2.0):
        sl = F.log_softmax(a.float() / temp, dim=1)
        tp = F.softmax(b.detach().float() / temp, dim=1)
        hw = float(max(1, a.shape[-2] * a.shape[-1]))
        return float((F.kl_div(sl, tp, reduction="batchmean") / hw).detach()) * (temp * temp)

    per_path = {
        "road": _kl(s_out["road_logits"], t_out["road_logits"]),
        "line": _kl(s_out["line_logits"], t_out["line_logits"]),
        "sub": _kl(s_out["subclass_logits"], t_out["subclass_logits"]),
        "tan": float((1.0 - (s_out["tangent"].float()
                             * t_out["tangent"].detach().float()).sum(dim=1)).mean()),
        "symbol": _kl(s_out["symbol_logits"], t_out["symbol_logits"]),
    }
    expected = sum(per_path[k] * (w[k] / wsum) for k in w)
    unnormalised = sum(per_path[k] * w[k] for k in w)
    assert metrics["kd"] == pytest.approx(expected, abs=1e-6)
    # 归一化与不归一化必须可分辨，否则这条测试是空转
    assert unnormalised > expected * 1.05


# ---------------------------------------------------------------------------
# 2/3. ONNX 五路导出 + 无符号头拒绝
# ---------------------------------------------------------------------------

def _onnx_ckpt(tmp_path: Path, *, fpn: int = 16, with_symbol_head: bool = True) -> Path:
    cfg = RoadPerceptionConfig(backbone="resnet18", fpn_channels=fpn,
                              infer_long_side=128, use_half=False)
    net = CQRoadNet(backbone="resnet18", fpn_channels=fpn, pretrained=False)
    state = net.state_dict()
    if not with_symbol_head:
        state = {k: v for k, v in state.items() if not k.startswith("symbol_head")}
    ckpt = tmp_path / ("sym.pt" if with_symbol_head else "legacy.pt")
    torch.save({"backbone": "resnet18", "fpn_channels": fpn,
                "config": cfg.to_dict(), "state_dict": state}, ckpt)
    return ckpt


def test_onnx_five_way_export_matches_pytorch(tmp_path: Path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")   # torch.onnx.export 本身依赖 onnx 包

    rec = RoadRecognizer(checkpoint_path=_onnx_ckpt(tmp_path),
                         device="cpu", pretrained_backbone=False)
    hw = (96, 128)
    out_path = tmp_path / "five.onnx"
    rec.export_onnx(out_path, sample_hw=hw, include_symbol=True)

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    assert names == _ONNXExportWrapper.output_names(True)

    x = torch.rand(1, 3, *hw)
    got = sess.run(None, {"rgb_01": x.numpy()})
    cpu = CQRoadNet(backbone="resnet18", fpn_channels=16, pretrained=False)
    cpu.load_state_dict(rec.model.state_dict())
    cpu.eval()
    with torch.no_grad():
        expect = cpu(x)

    for value, name in zip(got, names):
        diff = float(np.abs(value - expect[name].detach().numpy()).max())
        assert diff < 1e-3, f"{name} 的 ONNX 与 PyTorch 最大差 {diff:.2e} 超阈值"


def test_onnx_four_way_contract_is_unchanged(tmp_path: Path):
    """默认导出必须仍然是历史四输出契约（名字 + 顺序）。"""
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")

    rec = RoadRecognizer(checkpoint_path=_onnx_ckpt(tmp_path),
                         device="cpu", pretrained_backbone=False)
    out_path = tmp_path / "four.onnx"
    rec.export_onnx(out_path, sample_hw=(96, 128))

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    assert [o.name for o in sess.get_outputs()] == [
        "road_logits", "line_logits", "subclass_logits", "tangent"]
    assert _ONNXExportWrapper.output_names(False) == [
        "road_logits", "line_logits", "subclass_logits", "tangent"]


def test_onnx_symbol_export_refuses_weights_without_a_symbol_head(tmp_path: Path):
    """旧四输出权重 + include_symbol=True 必须拒绝，不能导出随机头。"""
    rec = RoadRecognizer(checkpoint_path=_onnx_ckpt(tmp_path, with_symbol_head=False),
                         device="cpu", pretrained_backbone=False)
    assert rec._has_symbol_head is False
    with pytest.raises(ValueError, match="symbol_head"):
        rec.export_onnx(tmp_path / "bad.onnx", sample_hw=(96, 128),
                        include_symbol=True)
    # 拒绝发生在写盘之前：不能留下半个文件
    assert not (tmp_path / "bad.onnx").exists()
    # 同一份权重导四路仍然可以（既有契约不受影响）
    rec.export_onnx(tmp_path / "ok.onnx", sample_hw=(96, 128))


def test_torchscript_export_keeps_the_four_way_contract(tmp_path: Path):
    """TorchScript 走的是同一个包装器默认分支，不能被五路改动波及。"""
    rec = RoadRecognizer(checkpoint_path=_onnx_ckpt(tmp_path),
                         device="cpu", pretrained_backbone=False)
    p = rec.export_torchscript(tmp_path / "m.pt", sample_hw=(96, 128))
    traced = torch.jit.load(str(p))
    out = traced(torch.zeros(1, 3, 96, 128))
    assert isinstance(out, (tuple, list)) and len(out) == 4


# ---------------------------------------------------------------------------
# 4. V4 教师的加载方式
# ---------------------------------------------------------------------------

def test_teacher_ckpt_loads_a_dual_head_v4_style_checkpoint(tmp_path: Path):
    """复刻 ``--teacher-ckpt`` 的加载代码路径：必须 strict=True 成功。

    这里不用真实的 V4 权重（103 MB，测试不该依赖它），而是构造一个与 V4
    同构的双头 checkpoint——如果加载逻辑或模型结构漂移，这里先红。
    """
    cfg = RoadPerceptionConfig(backbone="resnet18", fpn_channels=32,
                              infer_long_side=128, use_half=False)
    net = CQRoadNet(backbone="resnet18", fpn_channels=32, pretrained=False)
    ckpt = tmp_path / "teacher.pt"
    torch.save({"backbone": "resnet18", "fpn_channels": 32,
                "config": cfg.to_dict(), "state_dict": net.state_dict()}, ckpt)

    t_ckpt = torch.load(ckpt, map_location="cpu", weights_only=False)
    teacher = CQRoadNet(
        backbone=str(t_ckpt.get("backbone", "segformer_b2")),
        fpn_channels=int(t_ckpt.get("fpn_channels", 128)),
        pretrained=False,
    )
    teacher.load_state_dict(t_ckpt["state_dict"], strict=True)   # 关键：不许降级
    teacher.eval()
    out = teacher(torch.rand(1, 3, 64, 64))
    assert "symbol_logits" in out


def test_kd_rejects_nothing_when_teacher_has_label_tensors_only():
    """教师输出缺 symbol 时降级为四路，不抛错——旧教师必须能继续用。"""
    student, teacher = _pair()
    kd = DistillationRoadLoss()
    x = torch.rand(2, 3, 64, 64)
    s_out = student(x)
    with torch.no_grad():
        t_out = teacher(x)
    t_no_sym = {k: v for k, v in t_out.items() if k != "symbol_logits"}
    loss, metrics = kd(s_out, t_no_sym, _targets(2, 64, 64))
    assert metrics["kd_symbol"] == 0.0
    assert not torch.isnan(loss)
