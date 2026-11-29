# -*- coding: utf-8 -*-
"""双通道解耦（纵向车道线 vs 横向/符号标线）与旧权重向后兼容的契约测试。

对应 ``docs/T16_CN_ROAD_V1_PREREG_20261121.md`` 的 C1 / C3 / C4 / C5 / C6 / C8：

1. ``symbol_head`` 与 ``line_head`` 并列挂在 ``detail`` 上，前向输出
   ``symbol_logits`` 且 shape 与 ``line_logits`` 一致；
2. 整批 ``q_symbol=False``（comma10k 场景）时 ``symbol_head`` 梯度严格为 0/None，
   而 ``line_head`` 梯度非零——即符号头不会从正文标线损失里偷学；
3. ``q_symbol=True`` 时双头联合反传，``symbol_head`` 梯度非零且总 loss 有限；
4. 旧 checkpoint（无 ``symbol_head.*`` 键）能加载并标记 ``_has_symbol_head=False``，
   且只有“缺失键全部是 ``symbol_head.``、无 unexpected key”时才降级；
5. ``FastCacheDataset`` 读契约 1 的 ``.npz`` 返回正确 shape/dtype/4 维资格掩码，
   ``.samples`` 是三元组（train_road_perception.py:352/381 的解包契约）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from road_perception import (
    CQRoadNet,
    ChannelQualifiedRoadLoss,
    RoadPerceptionConfig,
    RoadRecognizer,
    SampleQualification,
)
from road_perception.contracts import (
    IGNORE_INDEX,
    STATUS_MEASURED,
    STATUS_UNKNOWN,
    SYMBOL_SUBCLASS_IDS,
)
from road_perception.datasets import FastCacheDataset

STAGE8_CKPT = (
    Path(__file__).resolve().parents[1]
    / "data" / "road_perception_models" / "stage8_realfull_s43" / "best.pt"
)


# ---------------------------------------------------------------------------
# 1. symbol_logits 结构与 shape
# ---------------------------------------------------------------------------


def test_forward_emits_symbol_logits_with_line_shape():
    torch.manual_seed(0)
    net = CQRoadNet(backbone="resnet18", fpn_channels=32, pretrained=False).eval()
    x = torch.rand(2, 3, 96, 128)
    with torch.no_grad():
        out = net(x)

    assert "symbol_logits" in out
    assert out["symbol_logits"].shape == (2, 2, 96, 128)
    # 既有四路的键名与 shape 必须完全不变（C6：subclass_head 输入通道未改）
    assert out["road_logits"].shape == (2, 3, 96, 128)
    assert out["line_logits"].shape == (2, 2, 96, 128)
    assert out["subclass_logits"].shape == (2, 7, 96, 128)
    assert out["tangent"].shape == (2, 2, 96, 128)
    assert set(out) == {
        "road_logits", "line_logits", "symbol_logits", "subclass_logits", "tangent",
    }
    # C6：subclass_head 第一层输入通道仍是 detail_c + n_line_classes
    detail_c = max(32, net.fpn_channels // 2)
    assert net.subclass_head[0].block[0].in_channels == detail_c + 2
    assert net.symbol_head[0].block[0].in_channels == detail_c


def test_symbol_head_is_parallel_to_line_head_not_fed_into_subclass():
    """symbol_h 必须直吃 detail：subclass 头权重 shape 与旧模型逐位一致。"""
    torch.manual_seed(0)
    net = CQRoadNet(backbone="resnet18", fpn_channels=32, pretrained=False)
    detail_c = max(32, net.fpn_channels // 2)
    sub_in = net.subclass_head[0].block[0].in_channels
    sym_in = net.symbol_head[0].block[0].in_channels
    assert sub_in == detail_c + 2  # 只多 line_logits 的 2 通道，symbol 未被拼接
    assert sym_in == detail_c
    assert net.symbol_head[1].out_channels == 2
    # symbol_head 的结构与 line_head 完全相同
    assert [
        (type(m), getattr(m, "in_channels", None), getattr(m, "out_channels", None))
        for m in net.symbol_head.modules()
    ] == [
        (type(m), getattr(m, "in_channels", None), getattr(m, "out_channels", None))
        for m in net.line_head.modules()
    ]


# ---------------------------------------------------------------------------
# 2. 梯度零泄漏：q_symbol 全 False
# ---------------------------------------------------------------------------


def _targets(batch: int, h: int, w: int, qual: torch.Tensor) -> dict:
    g = torch.Generator().manual_seed(1234)
    line = torch.randint(0, 2, (batch, h, w), generator=g)
    sub = torch.randint(0, 7, (batch, h, w), generator=g)
    sub[line == 0] = 0
    return {
        "road": torch.randint(0, 3, (batch, h, w), generator=g),
        "line": line,
        "subclass": sub,
        "symbol": torch.randint(0, 2, (batch, h, w), generator=g),
        "qual_mask": qual,
    }


def test_symbol_head_gets_zero_gradient_when_symbol_unmeasured():
    """comma10k 场景：4 维掩码里 symbol 门全 False，符号头不得获得任何梯度。"""
    torch.manual_seed(0)
    net = CQRoadNet(backbone="resnet18", fpn_channels=32, pretrained=False)
    loss_fn = ChannelQualifiedRoadLoss()

    x = torch.rand(2, 3, 64, 64)
    qual = torch.tensor(
        [[True, True, False, False], [True, True, False, False]]
    )
    targets = _targets(2, 64, 64, qual)
    out = net(x)
    net.zero_grad(set_to_none=True)
    loss, metrics = loss_fn(out, targets)

    assert metrics["symbol"] == 0.0
    assert torch.isfinite(loss)
    loss.backward()

    sym_grads = [
        float(p.grad.abs().max())
        for p in net.symbol_head.parameters()
        if p.grad is not None
    ]
    assert all(g == 0.0 for g in sym_grads), f"symbol_head 泄漏梯度: {sym_grads}"
    line_grads = [
        float(p.grad.abs().max())
        for p in net.line_head.parameters()
        if p.grad is not None
    ]
    assert any(g > 0.0 for g in line_grads), "line_head 竟无梯度"


def test_three_wide_qual_mask_still_means_road_line_subclass():
    """C1 防错锁：3 维掩码的索引 2 必须是 subclass 门，不是 symbol 门。"""
    torch.manual_seed(0)
    net = CQRoadNet(backbone="resnet18", fpn_channels=32, pretrained=False)
    loss_fn = ChannelQualifiedRoadLoss()
    x = torch.rand(2, 3, 64, 64)
    out = net(x)

    # 3 维：subclass 门全 False -> subclass 损失为 0；symbol 无 target -> 0
    targets = _targets(2, 64, 64, torch.tensor([[True, True, False], [True, True, False]]))
    targets.pop("symbol")
    _loss, metrics = loss_fn(out, targets)
    assert metrics["subclass"] == 0.0
    assert metrics["symbol"] == 0.0

    # 4 维：同样的 bit 模式落在索引 2 -> 那是 symbol 门，subclass 门仍为 True
    targets4 = dict(targets)
    targets4["symbol"] = torch.randint(0, 2, (2, 64, 64))
    targets4["qual_mask"] = torch.tensor(
        [[True, True, False, True], [True, True, False, True]]
    )
    _loss4, metrics4 = loss_fn(out, targets4)
    assert metrics4["subclass"] > 0.0, "4 维索引 2 被误读成 subclass 门"
    assert metrics4["symbol"] == 0.0


def test_qual_mask_rejects_other_widths():
    net = CQRoadNet(backbone="resnet18", fpn_channels=32, pretrained=False).eval()
    with torch.no_grad():
        out = net(torch.rand(1, 3, 32, 32))
    targets = {
        "road": torch.zeros((1, 32, 32), dtype=torch.long),
        "line": torch.zeros((1, 32, 32), dtype=torch.long),
        "subclass": torch.zeros((1, 32, 32), dtype=torch.long),
        "qual_mask": torch.zeros((1, 5), dtype=torch.bool),
    }
    with pytest.raises((AssertionError, ValueError)):
        ChannelQualifiedRoadLoss()(out, targets)


# ---------------------------------------------------------------------------
# 3. 双头联合反传
# ---------------------------------------------------------------------------


def test_joint_symbol_backward_is_finite_and_nonzero():
    """双头联合反传：q_symbol=True 时 symbol_head 梯度非零、line_head 也有梯度。"""
    torch.manual_seed(0)
    net = CQRoadNet(backbone="resnet18", fpn_channels=32, pretrained=False)
    loss_fn = ChannelQualifiedRoadLoss()
    x = torch.rand(2, 3, 64, 64)
    qual = torch.tensor(
        [[False, True, True, True], [False, True, True, True]]
    )
    targets = _targets(2, 64, 64, qual)
    out = net(x)
    net.zero_grad(set_to_none=True)
    loss, metrics = loss_fn(out, targets)

    assert metrics["symbol"] > 0.0
    assert torch.isfinite(loss)
    assert not torch.isnan(loss)
    loss.backward()

    sym_grads = [
        float(p.grad.abs().max())
        for p in net.symbol_head.parameters()
        if p.grad is not None
    ]
    assert any(g > 0.0 for g in sym_grads), "q_symbol=True 时符号头没有梯度"
    line_grads = [
        float(p.grad.abs().max())
        for p in net.line_head.parameters()
        if p.grad is not None
    ]
    assert any(g > 0.0 for g in line_grads)


def test_symbol_terms_skip_cldice_and_zero_when_target_absent():
    """C3：符号损失不含 clDice 项；无 symbol target 时 symbol=0 且总 loss 有限。"""
    torch.manual_seed(0)
    net = CQRoadNet(backbone="resnet18", fpn_channels=32, pretrained=False)
    out = net(torch.rand(1, 3, 48, 48))
    qual = torch.tensor([[False, True, True, True]])
    targets = _targets(1, 48, 48, qual)
    targets["symbol"] = torch.zeros_like(targets["symbol"])
    loss_fn = ChannelQualifiedRoadLoss()

    _loss_all_neg, metrics_neg = loss_fn(out, targets)
    # 全负例帧走 fp 压制项（t=0 分支提前返回），仍应为有界的非负数
    assert metrics_neg["symbol"] >= 0.0

    targets.pop("symbol")
    loss_no_sym, metrics_no_sym = loss_fn(out, targets)
    assert metrics_no_sym["symbol"] == 0.0
    assert torch.isfinite(loss_no_sym)
    # 没有 symbol target 时，4 维掩码与 3 维掩码的其它指标必须逐项一致
    targets3 = dict(targets)
    targets3["qual_mask"] = torch.tensor([[False, True, True]])
    loss3, metrics3 = loss_fn(out, targets3)
    assert float(loss_no_sym.detach()) == float(loss3.detach())
    assert metrics_no_sym["line_ce"] == metrics3["line_ce"]
    assert metrics_no_sym["subclass"] == metrics3["subclass"]


# ---------------------------------------------------------------------------
# 4. 旧权重兼容（C4）
# ---------------------------------------------------------------------------


def _dummy_ckpt(path: Path, *, drop_symbol: bool = True, drop_other: str | None = None) -> Path:
    cfg = RoadPerceptionConfig(
        backbone="resnet18", fpn_channels=32, infer_long_side=128, use_half=False
    )
    torch.manual_seed(0)
    net = CQRoadNet(backbone="resnet18", fpn_channels=32, pretrained=False)
    state = {k: v.clone() for k, v in net.state_dict().items()}
    if drop_symbol:
        state = {k: v for k, v in state.items() if not k.startswith("symbol_head.")}
    if drop_other is not None:
        state = {k: v for k, v in state.items() if not k.startswith(drop_other)}
    torch.save(
        {
            "backbone": "resnet18",
            "fpn_channels": 32,
            "config": cfg.to_dict(),
            "state_dict": state,
        },
        path,
    )
    return path


def test_legacy_state_dict_loads_and_marks_no_symbol_head(tmp_path: Path):
    ckpt = _dummy_ckpt(tmp_path / "legacy.pt")
    rec = RoadRecognizer(checkpoint_path=ckpt, device="cpu", pretrained_backbone=False)

    assert rec._has_symbol_head is False
    out = rec.recognize(np.full((96, 160, 3), 90, dtype=np.uint8))
    assert out.line_prob.shape == (96, 160)
    assert out.lane_prob is None and out.symbol_prob is None
    assert out.meta["dual_head"] is False


def test_strict_load_still_fails_on_non_symbol_key_errors(tmp_path: Path):
    """只有“缺失键全部是 symbol_head.”才降级；其它缺失必须原样抛出。"""
    ckpt = _dummy_ckpt(tmp_path / "broken.pt", drop_symbol=True, drop_other="line_head.")
    with pytest.raises(RuntimeError, match="line_head"):
        RoadRecognizer(checkpoint_path=ckpt, device="cpu", pretrained_backbone=False)


def test_strict_load_rejects_unexpected_keys(tmp_path: Path):
    ckpt = _dummy_ckpt(tmp_path / "unexpected.pt")
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    blob["state_dict"]["bogus_branch.weight"] = torch.zeros(1)
    torch.save(blob, ckpt)
    with pytest.raises(RuntimeError, match="bogus_branch"):
        RoadRecognizer(checkpoint_path=ckpt, device="cpu", pretrained_backbone=False)


def test_new_checkpoint_keeps_symbol_head_enabled(tmp_path: Path):
    ckpt = _dummy_ckpt(tmp_path / "dual.pt", drop_symbol=False)
    rec = RoadRecognizer(checkpoint_path=ckpt, device="cpu", pretrained_backbone=False)
    assert rec._has_symbol_head is True
    out = rec.recognize(np.full((96, 160, 3), 90, dtype=np.uint8))
    assert out.line_prob.shape == (96, 160)
    assert out.symbol_prob is not None and out.symbol_prob.shape == (96, 160)
    assert out.lane_prob is not None and out.lane_prob.shape == (96, 160)


def test_forward_probs_keeps_line_head_unfused():
    """C5-Rev：``_forward_probs`` 的 ``l_prob`` 必须是**纯 line 头**，不融合符号。

    原 C5 在这里做 ``max(line_fg, symbol_fg)``。符号头在 comma10k 上饱和到
    77%~80% 的像素（该域的 symbol 通道是 IGNORE_INDEX，裁决 #4），融合后把
    纵向标线通道整体淹没：comma 封存集 line IoU 从 0.6484 掉到 0.0049。
    融合改由 ``recognize()`` 在熔断检查之后按帧决定，所以这里必须"不相等"。
    """
    cfg = RoadPerceptionConfig(
        backbone="resnet18", fpn_channels=32, infer_long_side=128, use_half=False
    )
    rec = RoadRecognizer(config=cfg, device="cpu", pretrained_backbone=False)
    assert rec._has_symbol_head is True

    rgb = np.random.default_rng(5).integers(0, 255, size=(64, 96, 3), dtype=np.uint8)
    r_prob, l_prob, _s, _u, lane_prob, sym_prob = rec._forward_probs(rgb)
    assert r_prob.shape == (3, 64, 96)
    assert l_prob.shape == (2, 64, 96)
    assert lane_prob is not None and sym_prob is not None
    np.testing.assert_allclose(l_prob.sum(axis=0), np.ones((64, 96)), atol=1e-5)
    # 仍然是 2 通道的合法分布，但前景不再被符号头抬高。
    np.testing.assert_allclose(l_prob[1], lane_prob[1], atol=1e-6)
    union = np.maximum(lane_prob[1], sym_prob[1])
    assert np.abs(l_prob[1] - union).max() > 1e-3, (
        "l_prob 仍等于 max(line, symbol)：C5 的融合还留在 _forward_probs 里")

    cfg_tta = RoadPerceptionConfig(
        backbone="resnet18", fpn_channels=32, infer_long_side=128,
        use_half=False, use_tta_flip=True,
    )
    rec_tta = RoadRecognizer(config=cfg_tta, device="cpu", pretrained_backbone=False)
    _r, l_tta, _s, _u, lane_tta, sym_tta = rec_tta._forward_probs(rgb)
    assert l_tta.shape == (2, 64, 96)
    np.testing.assert_allclose(l_tta[1], lane_tta[1], atol=1e-6)


@pytest.mark.skipif(not STAGE8_CKPT.is_file(), reason="Stage 8 checkpoint absent")
def test_real_stage8_checkpoint_loads_as_legacy():
    rec = RoadRecognizer(
        checkpoint_path=STAGE8_CKPT, device="cpu", pretrained_backbone=False
    )
    assert rec._has_symbol_head is False
    out = rec.recognize(np.full((64, 96, 3), 90, dtype=np.uint8))
    assert out.line_prob.shape == (64, 96)
    assert out.symbol_prob is None


def test_legacy_forward_probs_matches_manual_softmax(tmp_path: Path):
    """零回归：无符号头时 l_prob 必须逐位等于旧的 softmax(line_logits)。"""
    import torch.nn.functional as F

    ckpt = _dummy_ckpt(tmp_path / "legacy_probs.pt")
    rec = RoadRecognizer(checkpoint_path=ckpt, device="cpu", pretrained_backbone=False)
    assert rec._has_symbol_head is False

    rgb = np.random.default_rng(17).integers(0, 255, size=(64, 96, 3), dtype=np.uint8)
    r_prob, l_prob, s_cls, unc, lane_prob, sym_prob = rec._forward_probs(rgb)
    assert lane_prob is None and sym_prob is None

    x = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
    with torch.no_grad():
        ref = rec.model(x)
    ref_r = F.softmax(ref["road_logits"].float(), dim=1)[0].numpy()
    ref_l = F.softmax(ref["line_logits"].float(), dim=1)[0].numpy()
    np.testing.assert_array_equal(r_prob, ref_r)
    np.testing.assert_array_equal(l_prob, ref_l)
    assert l_prob.shape[1:] == (64, 96) and l_prob.shape[0] == 2
    assert unc.shape == (64, 96)


# ---------------------------------------------------------------------------
# 5. FastCacheDataset（契约 1 的 .npz）
# ---------------------------------------------------------------------------


def _write_npz(
    path: Path,
    *,
    h: int = 24,
    w: int = 32,
    with_symbol_truth: bool = True,
) -> None:
    rng = np.random.default_rng(11)
    rgb = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    road = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
    road[:, :] = 0
    road[h // 2:, :] = 1
    lane = np.zeros((h, w), dtype=np.uint8)
    lane[:, w // 3: w // 3 + 2] = 1
    sub = np.zeros((h, w), dtype=np.uint8)
    sub[:, w // 3: w // 3 + 2] = 1
    if with_symbol_truth:
        symbol = np.zeros((h, w), dtype=np.uint8)
        symbol[h - 4:h, :] = 1
        sub[h - 4:h, :] = 5
    else:
        symbol = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
    np.savez_compressed(
        path, rgb=rgb, road=road, lane=lane, symbol=symbol, sub=sub
    )


def test_fast_cache_dataset_reads_contract_npz(tmp_path: Path):
    cache = tmp_path / "cache"
    (cache / "train").mkdir(parents=True)
    _write_npz(cache / "train" / "frame_a.npz")
    _write_npz(cache / "train" / "frame_b.npz")
    qual = SampleQualification(
        road=STATUS_MEASURED,
        line=STATUS_MEASURED,
        subclass=STATUS_MEASURED,
        symbol=STATUS_MEASURED,
        domain="rlmd",
        source_id="",
    )
    ds = FastCacheDataset(cache, "train", qual, out_h=48, out_w=64)
    assert len(ds) == 2
    assert ds.samples == [
        ("frame_a", cache / "train" / "frame_a.npz", cache / "train" / "frame_a.npz"),
        ("frame_b", cache / "train" / "frame_b.npz", cache / "train" / "frame_b.npz"),
    ]
    assert all(isinstance(s, tuple) and len(s) == 3 for s in ds.samples)

    item = ds[0]
    assert item["image"].shape == (3, 48, 64)
    assert item["image"].dtype == torch.float32
    for key in ("road", "line", "subclass", "lane", "symbol"):
        assert item[key].shape == (48, 64), key
        assert item[key].dtype == torch.int64, key
    assert item["qual_mask"].shape == (4,)
    assert item["qual_mask"].dtype == torch.bool
    assert item["qual_mask"].tolist() == [True, True, True, True]
    assert item["domain"] == "rlmd"
    assert item["source_id"].startswith("fastcache:train:")
    # 契约 1 的 npz 没有 line 键：line = lane ∪ symbol
    union = ((item["lane"] == 1) | (item["symbol"] == 1)).long()
    valid = item["line"] != IGNORE_INDEX
    assert torch.equal(item["line"][valid], union[valid])


def test_fast_cache_unannotated_symbol_is_not_truth(tmp_path: Path):
    """symbol 全 255 的缓存文件：资格降为 unknown，掩码仍全 IGNORE_INDEX。"""
    cache = tmp_path / "cache"
    cache.mkdir()
    _write_npz(cache / "frame_x.npz", with_symbol_truth=False)
    qual = SampleQualification(
        road=STATUS_MEASURED,
        line=STATUS_MEASURED,
        subclass=STATUS_MEASURED,
        symbol=STATUS_MEASURED,
        domain="comma10k",
    )
    ds = FastCacheDataset(cache, "train", qual, out_h=24, out_w=32)
    item = ds[0]
    assert item["qual_mask"].tolist() == [True, True, False, True]
    assert bool((item["symbol"] == IGNORE_INDEX).all())
    # lane 仍保留全部 line==1 像素（没有符号通道接手时不能丢真标线）
    assert int((item["lane"] == 1).sum()) > 0


def test_fast_cache_accepts_domain_mapping(tmp_path: Path):
    cache = tmp_path / "cache"
    (cache / "rlmd" / "train").mkdir(parents=True)
    (cache / "comma10k" / "train").mkdir(parents=True)
    _write_npz(cache / "rlmd" / "train" / "a.npz", with_symbol_truth=True)
    _write_npz(cache / "comma10k" / "train" / "b.npz", with_symbol_truth=False)
    ds = FastCacheDataset(
        cache,
        "train",
        {
            "rlmd": SampleQualification(
                road=STATUS_UNKNOWN, line=STATUS_MEASURED,
                subclass=STATUS_MEASURED, symbol=STATUS_MEASURED, domain="real_rlmd",
            ),
            "comma10k": SampleQualification(
                road=STATUS_MEASURED, line=STATUS_MEASURED,
                subclass=STATUS_UNKNOWN, symbol=STATUS_UNKNOWN, domain="real_comma10k",
            ),
        },
        out_h=24,
        out_w=32,
    )
    assert len(ds) == 2
    items = {ds[i]["domain"]: ds[i] for i in range(len(ds))}
    assert set(items) == {"real_rlmd", "real_comma10k"}
    assert items["real_rlmd"]["qual_mask"].tolist() == [False, True, True, True]
    assert items["real_comma10k"]["qual_mask"].tolist() == [True, True, False, False]


def test_fast_cache_raises_on_missing_contract_keys(tmp_path: Path):
    cache = tmp_path / "cache"
    cache.mkdir()
    h, w = 8, 8
    np.savez_compressed(
        cache / "bad.npz",
        rgb=np.zeros((h, w, 3), dtype=np.uint8),
        road=np.zeros((h, w), dtype=np.uint8),
        sub=np.zeros((h, w), dtype=np.uint8),
    )
    ds = FastCacheDataset(
        cache, "train", SampleQualification(), out_h=8, out_w=8
    )
    with pytest.raises(KeyError, match="lane"):
        _ = ds[0]


def test_fast_cache_all_ignore_line_is_legal_empty_frame(tmp_path: Path):
    """全 IGNORE 的 lane/symbol 是合法的“无标线/全路面”帧，不能当成缓存损坏。

    BDD100K 一帧若整幅都是路面/人行道（``tid 0..1``），注入的硬负例为 0 像素时
    line 通道就只能全是 IGNORE——这与 RLMD 合法空帧同类，必须正常返回而不是报错。
    """
    cache = tmp_path / "cache"
    cache.mkdir()
    h, w = 8, 8
    np.savez_compressed(
        cache / "empty.npz",
        rgb=np.zeros((h, w, 3), dtype=np.uint8),
        road=np.zeros((h, w), dtype=np.uint8),
        lane=np.full((h, w), IGNORE_INDEX, dtype=np.uint8),
        symbol=np.full((h, w), IGNORE_INDEX, dtype=np.uint8),
        sub=np.full((h, w), IGNORE_INDEX, dtype=np.uint8),
    )
    qual = SampleQualification(
        road=STATUS_MEASURED, line=STATUS_MEASURED,
        subclass=STATUS_MEASURED, symbol=STATUS_MEASURED,
    )
    ds = FastCacheDataset(cache, "train", qual, out_h=8, out_w=8)
    item = ds[0]
    assert bool((item["line"] == IGNORE_INDEX).all())
    assert bool((item["lane"] == IGNORE_INDEX).all())
    assert bool((item["symbol"] == IGNORE_INDEX).all())
    assert item["qual_mask"].tolist() == [True, True, False, True]


def test_fast_cache_rejects_symbol_pixels_without_symbol_subclass(tmp_path: Path):
    """增强路径只能用 4 参数接口；sub 若没标 5/6，符号像素会被静默改判为 lane。"""
    from road_perception.augmentations import CrossDomainAugmentor

    cache = tmp_path / "cache"
    cache.mkdir()
    h, w = 16, 16
    symbol = np.zeros((h, w), dtype=np.uint8)
    symbol[12:16, :] = 1
    sub = np.zeros((h, w), dtype=np.uint8)  # 故意不标 5/6
    lane = np.zeros((h, w), dtype=np.uint8)
    lane[:, 6:8] = 1
    np.savez_compressed(
        cache / "nosub.npz",
        rgb=np.zeros((h, w, 3), dtype=np.uint8),
        road=np.zeros((h, w), dtype=np.uint8),
        lane=lane,
        symbol=symbol,
        sub=sub,
    )
    qual = SampleQualification(
        road=STATUS_MEASURED, line=STATUS_MEASURED,
        subclass=STATUS_MEASURED, symbol=STATUS_MEASURED,
    )
    aug = CrossDomainAugmentor(out_h=16, out_w=16, enable_perspective=False)
    ds = FastCacheDataset(cache, "train", qual, augmentor=aug, out_h=16, out_w=16)
    with pytest.raises(ValueError, match="symbol"):
        _ = ds[0]


def test_symbol_subclass_ids_contract():
    from road_perception.contracts import (
        SUB_ARROW_SYMBOL,
        SUB_CROSSWALK_STOP,
    )

    assert SYMBOL_SUBCLASS_IDS == frozenset((SUB_CROSSWALK_STOP, SUB_ARROW_SYMBOL))
    q = SampleQualification(
        road=STATUS_MEASURED, line=STATUS_MEASURED,
        subclass=STATUS_MEASURED, symbol=STATUS_MEASURED,
    )
    assert q.has_symbol is True
    assert q.mask_tuple() == (True, True, True)
    assert q.mask_tuple4() == (True, True, True, True)
    q2 = SampleQualification(symbol=STATUS_UNKNOWN)
    assert q2.mask_tuple4() == (False, False, False, False)


# ---------------------------------------------------------------------------
# 6. 数据集资格裁决（C13）
# ---------------------------------------------------------------------------


def test_comma10k_subclass_and_symbol_are_unmeasured(tmp_path: Path):
    """裁决 #4：comma10k 的 subclass/symbol 只能是 unknown，两路掩码全 IGNORE。"""
    import cv2
    from road_perception.datasets import Comma10KDataset

    root = tmp_path / "comma"
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    img = np.full((24, 32, 3), 120, dtype=np.uint8)
    img[12:, :] = (64, 32, 32)  # BGR of comma10k road colour
    mask = np.full((24, 32, 3), (128, 128, 96), dtype=np.uint8)  # BGR 路外背景
    mask[12:, :] = (32, 32, 64)  # BGR -> RGB (64,32,32) = road
    mask[20:24, 10:14] = (0, 0, 255)  # BGR -> RGB (255,0,0) = line
    cv2.imwrite(str(root / "images" / "train" / "a.png"), img)
    cv2.imwrite(str(root / "labels" / "train" / "a.png"), mask)

    ds = Comma10KDataset(root, "train", out_h=24, out_w=32)
    item = ds[0]
    # qual = (road, line, symbol, subclass)
    assert item["qual_mask"].tolist() == [True, True, False, False]
    assert bool((item["symbol"] == IGNORE_INDEX).all())
    assert bool((item["lane"] == IGNORE_INDEX).all())
    assert item["line"].shape == (24, 32)


def test_bdd_symbol_is_offroad_hard_negative_copy_of_line(tmp_path: Path):
    """裁决 #5：BDD symbol=measured，内容与 line 同源（tid 0..1 ignore，2..18 为 0）。"""
    import cv2
    from road_perception.datasets import BDD100KSegDataset

    root = tmp_path / "bdd"
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    cv2.imwrite(
        str(root / "images" / "train" / "f1.jpg"),
        np.full((16, 20, 3), 100, dtype=np.uint8),
    )
    tid = np.zeros((16, 20), dtype=np.uint8)
    tid[:, 10:] = 8  # 树木 -> line/symbol=0
    tid[0:4, 0:10] = 255  # 未标区 -> IGNORE
    cv2.imwrite(str(root / "labels" / "train" / "f1_train_id.png"), tid)

    ds = BDD100KSegDataset(root, "train", out_h=16, out_w=20)
    item = ds[0]
    assert item["qual_mask"].tolist() == [True, True, True, True]
    assert torch.equal(item["symbol"], item["line"])
    assert torch.equal(item["lane"], item["line"])
    assert int((item["symbol"] == 0).sum()) > 0


def test_beamng_splits_lane_and_symbol_without_symbol_truth(tmp_path: Path):
    """BeamNG 无符号标注：symbol 资格 unknown 且全 IGNORE，lane 保留全部真标线。"""
    from road_perception.datasets import BeamNGSegDataset

    run = tmp_path / "run" / "front_main"
    run.mkdir(parents=True)
    h, w = 16, 24
    rgb = np.full((h, w, 3), 90, dtype=np.uint8)
    lab = np.zeros((h, w), dtype=np.uint8)
    lab[4:12, 8:10] = 2  # 纵向白线材质
    rgb[4:12, 8:10] = (230, 230, 230)
    np.savez_compressed(run / "frame_00001.npz", colour=rgb, label=lab)

    ds = BeamNGSegDataset([run], out_h=16, out_w=24)
    item = ds[0]
    # qual = (road, line, symbol, subclass)
    assert item["qual_mask"].tolist() == [True, True, False, True]
    assert bool((item["symbol"] == IGNORE_INDEX).all())
    assert int((item["lane"] == 1).sum()) == int((item["line"] == 1).sum()) > 0
    assert int((item["subclass"] == 1).sum()) > 0  # 白线材质 -> solid_white


def test_rlmd_splits_crosswalk_into_symbol_channel(tmp_path: Path):
    """RLMD：lane/symbol 都 measured；斑马线像素进 symbol，纵向线进 lane。"""
    import cv2
    from road_perception.datasets import RLMDDataset

    root = tmp_path / "rlmd"
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    h, w = 16, 24
    cv2.imwrite(
        str(root / "images" / "train" / "s1.png"),
        np.full((h, w, 3), 100, dtype=np.uint8),
    )
    lab_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    # cv2.imwrite 按 BGR 落盘、cv2.imread 再转回 RGB，因此这里写 BGR 三元组。
    lab_rgb[4:12, 8:10] = (36, 28, 237)  # BGR -> RGB (237,28,36) = solid white
    lab_rgb[12:16, 2:22] = (76, 117, 34)  # BGR -> RGB (34,117,76) = crosswalk
    cv2.imwrite(str(root / "labels" / "train" / "s1.png"), lab_rgb)

    ds = RLMDDataset(root, "train", out_h=16, out_w=24)
    item = ds[0]
    assert item["qual_mask"].tolist() == [False, True, True, True]
    assert int((item["lane"] == 1).sum()) > 0
    assert int((item["symbol"] == 1).sum()) > 0
    # line 仍是两者并集（旧语义不变）
    union = ((item["lane"] == 1) | (item["symbol"] == 1))
    assert torch.equal((item["line"] == 1), union)


# ---------------------------------------------------------------------------
# C5-Rev：符号头融合 + 域外饱和熔断
# ---------------------------------------------------------------------------


class _FixedHeadModel(torch.nn.Module):
    """固定输出的假模型：只用于把 line/symbol 头的概率精确钉死。

    真实 resnet18 在随机初始化下两个头都接近 0.5，无法构造"符号头饱和"
    这种输入，所以熔断逻辑必须用可控 logits 来测。

    ``symbol_frac`` 控制符号头"开启"的像素比例：前 ``symbol_frac`` 比例的
    像素取 ``symbol_fg``，其余取 ``symbol_off``。这样同一套假模型既能造
    "符号头正常激活"，也能造"符号头判满整帧"。
    """

    def __init__(self, *, line_fg: float, symbol_fg: float,
                 symbol_frac: float = 1.0, symbol_off: float = -8.0):
        super().__init__()
        self.line_fg = line_fg
        self.symbol_fg = symbol_fg
        self.symbol_frac = symbol_frac
        self.symbol_off = symbol_off
        self.backbone_name = "fixed"

    def forward(self, x):
        b, _c, h, w = x.shape
        road = torch.zeros(b, 3, h, w)
        # 全图判为铺装路面：_decode_pixel_masks 在 road_mask 为空时会把 line 全清，
        # 那样就测不到"融合是否生效"了。
        road[:, 1] = 5.0
        line = torch.zeros(b, 2, h, w)
        line[:, 1] = self.line_fg
        sym = torch.zeros(b, 2, h, w)
        sym[:, 1] = self.symbol_off
        n_on = int(round(h * w * self.symbol_frac))
        sym[:, 1].view(b, -1)[:, :n_on] = self.symbol_fg
        sub = torch.zeros(b, 7, h, w)
        sub[:, 1] = 5.0
        return {
            "road_logits": road, "line_logits": line, "symbol_logits": sym,
            "subclass_logits": sub, "tangent": torch.zeros(b, 2, h, w),
        }


def _fixed_recognizer(*, line_fg: float, symbol_fg: float,
                      symbol_frac: float = 1.0, **cfg_kw):
    rec = RoadRecognizer(
        config=RoadPerceptionConfig(
            backbone="resnet18", fpn_channels=32, infer_long_side=64,
            use_half=False, constrain_to_road=False, **cfg_kw,
        ),
        device="cpu", pretrained_backbone=False,
    )
    rec.model = _FixedHeadModel(
        line_fg=line_fg, symbol_fg=symbol_fg, symbol_frac=symbol_frac,
    ).eval()
    rec._has_symbol_head = True
    return rec


# 全黑图会命中 _decode_pixel_masks 的 extreme_blind 门（gray <= 4），整帧被判成
# 盲区、road 与 line 全灭，测不到融合。用中灰避开它。
_MIDGRAY = np.full((32, 48, 3), 120, dtype=np.uint8)


def test_symbol_head_is_fused_when_within_bounds():
    """符号头在可信范围内时照常并入，斑马线/箭头不会从 line 通道消失。

    注意占比只有 2%——2026-11-22 第二版裁决把默认熔断线从 0.35 收到 0.05，
    所以"可信范围"现在是 <5%。这是有代价的：离自车很近的斑马线在物理上
    完全可能占到画面的 20%，那种帧现在会被熔断（宁可整帧标不确定，也不
    让符号头灌满 line 通道）。这个代价是在 RLMD 上量过的——crosswalk
    子类 IoU 只从 0.4490 掉到 0.4481——所以不是凭空取舍，但确实是取舍。
    """
    # 符号头在 2% 的像素上开启（< 0.05 阈值），line 头几乎全关。
    rec = _fixed_recognizer(line_fg=-6.0, symbol_fg=6.0, symbol_frac=0.02)
    out = rec.recognize(_MIDGRAY)
    assert out.meta["symbol_fused"] is True
    assert out.meta["symbol_saturated"] is False
    assert out.meta["symbol_frac"] == pytest.approx(0.02, abs=0.01)
    assert out.meta["symbol_saturation_frac"] == pytest.approx(0.05, abs=1e-9)
    # 融合生效：符号头那部分落进了 line 通道。
    assert float(out.line_mask.mean()) > 0.01


def test_moderate_symbol_frac_is_now_saturated_at_the_lowered_default():
    """20% 的符号占比在旧阈值(0.35)下会融合，在新阈值(0.05)下必须熔断。

    这条把 0.35 -> 0.05 的收紧锁进测试：如果有人把默认改回去，这里会红。
    20% 对应的正是"近距离斑马线"这种合法但占画面很大的场景——它被熔断
    是本次收紧刻意接受的代价，不是 bug。
    """
    rec = _fixed_recognizer(line_fg=-6.0, symbol_fg=6.0, symbol_frac=0.20)
    out = rec.recognize(_MIDGRAY)
    assert out.meta["symbol_saturated"] is True
    assert out.meta["symbol_fused"] is False
    assert out.meta["symbol_frac"] == pytest.approx(0.20, abs=0.02)


def test_saturated_symbol_head_is_not_fused_and_raises_uncertainty():
    """符号头判满整帧时必须熔断：不并进 line，且整帧标高不确定。

    这是本轮的实测故障复现：comma 封存集上符号头判 77%~80% 的像素为前景，
    融合后 line IoU 从 0.6484 掉到 0.0049。
    """
    rec = _fixed_recognizer(line_fg=-6.0, symbol_fg=6.0, symbol_frac=1.0)
    out = rec.recognize(_MIDGRAY)

    assert out.meta["symbol_fused"] is False, "饱和符号头仍被并入 line 通道"
    assert out.meta["symbol_saturated"] is True
    assert out.meta["symbol_frac"] == pytest.approx(1.0, abs=1e-6)
    # 上报的不确定度必须被抬到门限以上：调用方要能看出"符号通道不可信"。
    assert float(out.uncertainty_map.mean()) >= float(
        rec.config.uncertainty_gate) - 1e-6
    # 但 unknown_mask **不得**因此覆盖全帧：它由解码用的 unc_s 生成，而
    # line_mask = (prob>=thr) & ~unknown_mask。抬高解码用的 unc 会让 line
    # 直接归零（2026-11-22 实测 line_px=0、unknown_frac=1.0），那等于
    # "为了保护 line 而不输出 line"。熔断只标记，不吞掉可判定结果。
    assert float(out.unknown_mask.mean()) < 0.99
    # line 通道没有被符号头灌满：只剩 line 头自己的结果（此处 line 全关）。
    assert float(out.line_mask.mean()) < 0.01


def test_no_symbol_head_never_fuses(tmp_path: Path):
    """旧权重（无符号头）必须逐位保持旧行为，meta 里也要说清楚。

    注意不能用 "RoadRecognizer(config=...)" 来构造无符号头：不加载 checkpoint
    时模型自带 symbol_head，``_has_symbol_head`` 是 True。只有 strict-load 一条
    "缺失键全部是 symbol_head.*" 的旧权重才会降级。
    """
    ckpt = _dummy_ckpt(tmp_path / "legacy_nofuse.pt")
    rec = RoadRecognizer(checkpoint_path=ckpt, device="cpu", pretrained_backbone=False)
    assert rec._has_symbol_head is False
    out = rec.recognize(_MIDGRAY)
    assert out.meta["symbol_fused"] is False
    assert out.meta["symbol_saturated"] is False
    assert out.meta["symbol_frac"] == 0.0
    assert out.symbol_prob is None


def test_saturation_threshold_is_configurable():
    """阈值来自 config，不是硬编码：调到 1.0 后同一帧就不再熔断。"""
    rec = _fixed_recognizer(
        line_fg=-6.0, symbol_fg=6.0, symbol_frac=1.0,
        symbol_saturation_frac=1.0,
    )
    out = rec.recognize(_MIDGRAY)
    assert out.meta["symbol_saturated"] is False
    assert out.meta["symbol_fused"] is True
