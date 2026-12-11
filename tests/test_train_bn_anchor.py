# -*- coding: utf-8 -*-
"""Stage 4f `--bn-anchor-orig` 的单测（预注册
T16_P4_TRAINING_STAGE4F_PREREG_20261114）。

要点：
- 锚定必须把 BN running stats 换成**给定帧集**的精确统计（不是动量近似）；
- 锚定只改统计缓冲，不改任何可训练权重；
- 锚定后 BN 的 momentum/training 标志恢复原状（不污染后续流程）；
- 默认不请求时不产生任何变化（逐位保持既有行为）。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def _load_trainer():
    spec = importlib.util.spec_from_file_location(
        "m5_train_seg_bn", ROOT / "scripts" / "m5_train_seg.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["m5_train_seg_bn"] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_net():
    return torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 3, padding=1),
        torch.nn.BatchNorm2d(4),
        torch.nn.ReLU(),
        torch.nn.Conv2d(4, 3, 1),
    )


def _frames(n: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return [torch.rand(3, 16, 16, generator=g) for _ in range(n)]


def _to_tensor(frame, _device):
    return frame, None


def test_anchor_replaces_running_stats_with_target_statistics():
    """锚定后 running_mean 必须等于目标帧集的真实批均值。"""
    m = _load_trainer()
    net = _tiny_net()
    # 先把统计推到"错误"的位置：用一批大偏移数据训练模式前向
    net.train()
    with torch.no_grad():
        net(torch.rand(8, 3, 16, 16) * 5.0 + 100.0)
    bn = net[1]
    before = bn.running_mean.clone()

    frames = _frames(12, seed=3)
    rep = m.bn_anchor_orig(net, frames, _to_tensor, "cpu", max_frames=12,
                           batch=4)
    assert rep["applied"] is True
    assert rep["frames"] == 12
    assert not torch.allclose(bn.running_mean, before), \
        "锚定必须改变统计（否则等于没生效）"

    # 参照：同一批帧在全新 BN 上做一次全量前向得到的统计
    ref = _tiny_net()
    ref.load_state_dict(net.state_dict())
    ref_bn = ref[1]
    ref_bn.reset_running_stats()
    ref_bn.momentum = None
    ref.train()
    with torch.no_grad():
        for i in range(0, len(frames), 4):
            ref(torch.stack(frames[i:i + 4]))
    assert torch.allclose(bn.running_mean, ref_bn.running_mean, atol=1e-5)
    assert torch.allclose(bn.running_var, ref_bn.running_var, atol=1e-5)


def test_anchor_leaves_weights_untouched():
    """锚定只动统计缓冲：所有可训练参数逐位不变。"""
    m = _load_trainer()
    net = _tiny_net()
    net.train()
    with torch.no_grad():
        net(torch.rand(4, 3, 16, 16))
    params = {k: v.clone() for k, v in net.state_dict().items()
              if not k.endswith(("running_mean", "running_var",
                                 "num_batches_tracked"))}
    m.bn_anchor_orig(net, _frames(8), _to_tensor, "cpu", max_frames=8,
                     batch=4)
    for k, v in net.state_dict().items():
        if k in params:
            assert torch.equal(v, params[k]), f"{k} 被锚定改动"


def test_anchor_restores_momentum_and_mode():
    """锚定后 BN 的 momentum 与 train/eval 标志恢复原状。"""
    m = _load_trainer()
    net = _tiny_net()
    net.eval()
    bn = net[1]
    mom = bn.momentum
    m.bn_anchor_orig(net, _frames(4), _to_tensor, "cpu", max_frames=4,
                     batch=2)
    assert bn.momentum == mom
    assert bn.training is False, "eval 模型锚定后必须回到 eval"


def test_anchor_reports_no_bn_as_not_applied():
    """没有 BatchNorm 的网络必须显式报告未应用，而不是静默成功。"""
    m = _load_trainer()
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 3, 1))
    rep = m.bn_anchor_orig(net, _frames(2), _to_tensor, "cpu")
    assert rep["applied"] is False
    assert "BatchNorm" in rep["why"]


def test_anchor_respects_max_frames():
    """max_frames 必须真的限制遍历帧数（证据字段与实际一致）。"""
    m = _load_trainer()
    net = _tiny_net()
    rep = m.bn_anchor_orig(net, _frames(50), _to_tensor, "cpu",
                           max_frames=7, batch=3)
    assert rep["frames"] == 7


def test_orig_pool_frames_slices_only_original_runs():
    """混练池里只切出前 N 段（原池），proving 段必须被排除。"""
    m = _load_trainer()
    frames = [f"f{i}" for i in range(10)]
    bounds = [(0, 3), (3, 6), (6, 10)]      # 两个原池 run + 一个 proving run
    got = m.orig_pool_frames(frames, bounds, {}, n_orig_runs=2)
    assert got == ["f0", "f1", "f2", "f3", "f4", "f5"]


def test_orig_pool_frames_keeps_all_when_count_not_given():
    """没给原池 run 数（纯原池训练）时不得丢帧。"""
    m = _load_trainer()
    frames = [f"f{i}" for i in range(6)]
    bounds = [(0, 3), (3, 6)]
    assert m.orig_pool_frames(frames, bounds, {}, n_orig_runs=0) == frames
    assert m.orig_pool_frames(frames, bounds, {}, n_orig_runs=9) == frames


def test_reanchor_pair_keeps_each_checkpoints_own_weights(tmp_path):
    """best.pt 必须用自身权重重锚，不能被最后一轮 state_dict 覆盖。

    2026-12-10 的缺陷：锚定块把内存中的最后一轮 ``model.state_dict()``
    同时写进 ``checkpoint_last.pt`` 和 ``best.pt``。当 best 来自更早的
    epoch 时，best 的权重被静默换掉。该测试让两个 checkpoint 的权重明显
    不同，要求重锚后非 BN 参数逐位保持各自原值。
    """
    m = _load_trainer()
    last = _tiny_net()
    with torch.no_grad():
        for p in last.parameters():
            p.fill_(0.25)
    last_state = {k: v.clone() for k, v in last.state_dict().items()}
    best = _tiny_net()
    with torch.no_grad():
        for p in best.parameters():
            p.fill_(0.75)
    best_state = {k: v.clone() for k, v in best.state_dict().items()}

    torch.save({"state_dict": last_state, "train_args": {"tag": "last"}},
               tmp_path / "checkpoint_last.pt")
    torch.save({"state_dict": best_state, "train_args": {"tag": "best"}},
               tmp_path / "best.pt")

    reps = m.reanchor_checkpoint_pair(
        tmp_path, last, _frames(8), _to_tensor, "cpu", max_frames=8, batch=4)
    assert reps["checkpoint_last"]["applied"] is True
    assert reps["best"]["applied"] is True

    last_doc = torch.load(tmp_path / "checkpoint_last.pt",
                          map_location="cpu", weights_only=False)
    best_doc = torch.load(tmp_path / "best.pt",
                          map_location="cpu", weights_only=False)

    def params_only(state):
        return {k: v for k, v in state.items()
                if not k.endswith(("running_mean", "running_var",
                                   "num_batches_tracked"))}

    for k, v in params_only(last_state).items():
        assert torch.equal(last_doc["state_dict"][k], v), f"last {k} 被改动"
    for k, v in params_only(best_state).items():
        assert torch.equal(best_doc["state_dict"][k], v), f"best {k} 被覆盖"

    assert not torch.equal(best_doc["state_dict"]["0.weight"],
                           last_doc["state_dict"]["0.weight"])
    # 两个模型的权重不同，BN 重估后的统计也必须不同；若 best 的统计
    # 与 last 相同，说明第二次锚定实际用的是 last 的权重。
    assert not torch.allclose(best_doc["state_dict"]["1.running_mean"],
                              last_doc["state_dict"]["1.running_mean"])

    assert best_doc["train_args"]["tag"] == "best"
    assert best_doc["train_args"]["bn_anchor_orig"]["applied"] is True


def test_anchor_empty_frames_keeps_running_stats():
    """空候选集必须不碰 BN 统计（旧实现会清成 0/1 后直接返回）。"""
    m = _load_trainer()
    net = _tiny_net()
    net.train()
    with torch.no_grad():
        net(torch.rand(8, 3, 16, 16) * 3.0 + 7.0)
    bn = net[1]
    mean_before = bn.running_mean.clone()
    var_before = bn.running_var.clone()
    rep = m.bn_anchor_orig(net, [], _to_tensor, "cpu", max_frames=10)
    assert rep["applied"] is False
    assert rep["frames"] == 0
    assert torch.equal(bn.running_mean, mean_before)
    assert torch.equal(bn.running_var, var_before)


def test_anchor_zero_max_frames_keeps_running_stats():
    """max_frames<=0 等同空集：不得 reset 统计。"""
    m = _load_trainer()
    net = _tiny_net()
    net.train()
    with torch.no_grad():
        net(torch.rand(4, 3, 16, 16) * 2.0 - 1.0)
    bn = net[1]
    mean_before = bn.running_mean.clone()
    rep = m.bn_anchor_orig(net, _frames(6), _to_tensor, "cpu", max_frames=0)
    assert rep["applied"] is False
    assert rep["frames"] == 0
    assert torch.equal(bn.running_mean, mean_before)


def test_reanchor_is_idempotent_and_skips_write_when_not_applied(tmp_path):
    """重复锚定结果一致；未应用时不得回写 checkpoint。"""
    m = _load_trainer()
    net = _tiny_net()
    torch.save({"state_dict": net.state_dict(),
                "train_args": {"arch_args": {"width": 1.0}}},
               tmp_path / "checkpoint_last.pt")

    frames = _frames(8)
    first = m.reanchor_checkpoint_pair(tmp_path, net, frames, _to_tensor,
                                       "cpu", max_frames=8, batch=4)
    assert first["checkpoint_last"]["applied"] is True
    doc1 = torch.load(tmp_path / "checkpoint_last.pt", map_location="cpu",
                      weights_only=False)
    mean1 = doc1["state_dict"]["1.running_mean"].clone()

    second = m.reanchor_checkpoint_pair(tmp_path, net, frames, _to_tensor,
                                        "cpu", max_frames=8, batch=4)
    assert second["checkpoint_last"]["applied"] is True
    doc2 = torch.load(tmp_path / "checkpoint_last.pt", map_location="cpu",
                      weights_only=False)
    assert torch.allclose(doc2["state_dict"]["1.running_mean"], mean1,
                          atol=1e-6)

    # 空集：报告 not applied，且文件逐字节不变（跳过回写）
    raw_before = (tmp_path / "checkpoint_last.pt").read_bytes()
    third = m.reanchor_checkpoint_pair(tmp_path, net, [], _to_tensor, "cpu",
                                       max_frames=8, batch=4)
    assert third["checkpoint_last"]["applied"] is False
    assert (tmp_path / "checkpoint_last.pt").read_bytes() == raw_before
    doc3 = torch.load(tmp_path / "checkpoint_last.pt", map_location="cpu",
                      weights_only=False)
    assert doc3["train_args"]["bn_anchor_orig"]["applied"] is True
    assert doc3["train_args"]["arch_args"]["width"] == 1.0


def test_write_no_val_best_inherits_train_args_and_reanchors(tmp_path):
    """无 val 的 best.pt 必须继承完整 train_args，并可在随后被锚定。"""
    m = _load_trainer()
    net = _tiny_net()
    torch.save({"state_dict": net.state_dict(),
                "train_args": {"arch_args": {"width": 1.0, "arch": "plain"},
                               "aug_dappled_shadow": True,
                               "n_val": 0}},
               tmp_path / "checkpoint_last.pt")
    doc = m.write_no_val_best(tmp_path, [0.1, 0.2, 0.7])
    best = torch.load(tmp_path / "best.pt", map_location="cpu",
                      weights_only=False)
    assert doc["train_args"] == best["train_args"]
    assert best["train_args"]["arch_args"]["width"] == 1.0
    assert best["train_args"]["aug_dappled_shadow"] is True
    assert best["train_args"]["n_val"] == 0
    assert best["val_miou"] is None
    assert best["weights"] == [0.1, 0.2, 0.7]

    reps = m.reanchor_checkpoint_pair(tmp_path, net, _frames(8), _to_tensor,
                                      "cpu", max_frames=8, batch=4)
    assert reps["checkpoint_last"]["applied"] is True
    assert reps["best"]["applied"] is True
    best2 = torch.load(tmp_path / "best.pt", map_location="cpu",
                       weights_only=False)
    assert best2["train_args"]["arch_args"]["width"] == 1.0
    assert best2["train_args"]["bn_anchor_orig"]["applied"] is True
