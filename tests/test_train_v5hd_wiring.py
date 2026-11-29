"""§12.4.2 / §12.4.3 三件训练器改动的契约测试。

1. ``--init-full-ckpt``：严格加载整个模型；键缺失/多余/形状不符必须**硬错**，
   绝不部分加载（否则实验看起来是精调、实际一半随机初始化）。
2. ``--grad-accum N``：与真实 ``N×B`` 大 batch 的损失等价（``|Δloss| < 1e-6``）。
3. ``--per-domain-val-guard``：任一域退化超容忍度就否决 best；全局分数再高
   也不行（"不降门"的落地）。

**BN 陷阱（用户明确提醒过）**：``CQRoadNet`` 内含 ``BatchNorm2d``。若比对时
模型处于 ``train()``，BN 会用**微批自身**的统计量归一化并更新 running stats，
于是 N 个微批各算各的统计、与一次性 N×B 的统计必然不同 —— 损失对不上，
但这**不是**梯度累积的 bug。所以等价性测试必须把 BN 冻在 ``eval()``
（用固定的 running stats），此时前向对每个样本独立、与批大小无关，
累积与整批才在数学上严格可等价。
"""
from __future__ import annotations

import ast
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "train_road_perception", ROOT / "scripts" / "train_road_perception.py")
trp = importlib.util.module_from_spec(_SPEC)
sys.modules["train_road_perception"] = trp
_SPEC.loader.exec_module(trp)

from road_perception.contracts import N_SUBCLASSES  # noqa: E402
from road_perception.model import CQRoadNet  # noqa: E402


def _tiny_model() -> CQRoadNet:
    return CQRoadNet(backbone="segformer_b2", fpn_channels=32, pretrained=False)


# ---------------------------------------------------------------------------
# 1. --init-full-ckpt 严格加载
# ---------------------------------------------------------------------------


class TestInitFullCkpt:
    def test_roundtrip_loads_every_tensor(self, tmp_path: Path):
        src = _tiny_model()
        ckpt = tmp_path / "v4.pt"
        torch.save({"backbone": "segformer_b2", "fpn_channels": 32, "mode": "joint_cq",
                    "seed": 43, "epoch": 7, "state_dict": src.state_dict()}, ckpt)

        dst = _tiny_model()
        report = trp._init_full_ckpt_load(dst, ckpt)

        assert report["matched_keys"] == len(dst.state_dict())
        assert report["missing"] == [] and report["unexpected"] == []
        assert report["shape_mismatch"] == {}
        assert report["source_seed"] == 43 and report["source_epoch"] == 7
        assert len(report["sha256"]) == 64
        for k, v in src.state_dict().items():
            assert torch.equal(dst.state_dict()[k], v), f"{k} 没有真正加载"

    def test_missing_key_is_hard_error(self, tmp_path: Path):
        state = _tiny_model().state_dict()
        dropped = sorted(state)[0]
        del state[dropped]
        ckpt = tmp_path / "broken.pt"
        torch.save({"state_dict": state}, ckpt)
        with pytest.raises(ValueError, match="不兼容"):
            trp._init_full_ckpt_load(_tiny_model(), ckpt)

    def test_unexpected_key_is_hard_error(self, tmp_path: Path):
        state = _tiny_model().state_dict()
        state["bogus.weight"] = torch.zeros(3)
        ckpt = tmp_path / "extra.pt"
        torch.save({"state_dict": state}, ckpt)
        with pytest.raises(ValueError, match="不兼容"):
            trp._init_full_ckpt_load(_tiny_model(), ckpt)

    def test_shape_mismatch_is_hard_error(self, tmp_path: Path):
        state = _tiny_model().state_dict()
        k = next(k for k in sorted(state) if state[k].dim() >= 2)
        state[k] = torch.zeros(1)
        ckpt = tmp_path / "shape.pt"
        torch.save({"state_dict": state}, ckpt)
        with pytest.raises(ValueError, match="不兼容"):
            trp._init_full_ckpt_load(_tiny_model(), ckpt)

    def test_missing_state_dict_key_is_hard_error(self, tmp_path: Path):
        ckpt = tmp_path / "nostate.pt"
        torch.save({"backbone": "segformer_b2"}, ckpt)
        with pytest.raises(ValueError, match="state_dict"):
            trp._init_full_ckpt_load(_tiny_model(), ckpt)

    def test_nonexistent_path_is_hard_error(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            trp._init_full_ckpt_load(_tiny_model(), tmp_path / "nope.pt")

    def test_rejects_partial_load(self, tmp_path: Path):
        """**残缺的 checkpoint 绝不能悄悄加载一半。** 这是本测试的重点。

        若实现写成 ``load_state_dict(strict=False)``，半随机初始化的模型会
        通过检查，而指标变化会被误归因到增强改动上。
        """
        full = _tiny_model().state_dict()
        half = {k: v for k, v in list(sorted(full.items()))[: len(full) // 2]}
        ckpt = tmp_path / "half.pt"
        torch.save({"state_dict": half}, ckpt)
        model = _tiny_model()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        with pytest.raises(ValueError):
            trp._init_full_ckpt_load(model, ckpt)
        # 失败后模型必须**完全没被改动**（不能有"改了一半再抛异常"）
        for k, v in model.state_dict().items():
            assert torch.equal(v, before[k]), f"抛出异常前已改动了 {k}"


# ---------------------------------------------------------------------------
# 2. --grad-accum 与真实大 batch 等价（BN 冻结！）
# ---------------------------------------------------------------------------


def _fake_batch(bs: int, h: int, w: int, seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "image": torch.randn(bs, 3, h, w, generator=g),
        "road": torch.randint(0, 2, (bs, h, w), generator=g),
        "line": torch.randint(0, 2, (bs, h, w), generator=g),
        "subclass": torch.randint(0, N_SUBCLASSES, (bs, h, w), generator=g),
        "symbol": torch.randint(0, 2, (bs, h, w), generator=g),
        "qual_mask": torch.ones(bs, 4, dtype=torch.bool),
    }


def _concat(batches: list[dict]) -> dict:
    return {k: torch.cat([b[k] for b in batches], dim=0) for k in batches[0]}


def _freeze_bn(model: CQRoadNet) -> None:
    """把模型切到 eval：一次性冻结 BN 批统计**和** Dropout。

    **踩过的坑（两次）**：

    1. 用户提醒过 BN 会在微批间用各自的统计量，导致 ``--grad-accum N`` 与
       真实 ``N×B`` 的等价性检查假失败。这个提醒是对的方向，但本仓的
       ``CQRoadNet`` 里 **Dropout 有 32 个实例**（SegFormer 的 attention /
       MixMLP 里），``train()`` 下每个微批的 dropout 掩码不同 —— 那才是
       5e-3 量级差异的主因，只处理 BN 不够。
    2. 一开始我还写成 ``track_running_stats=False`` + 把 running_mean/var
       置 None，那会让 BN 退回"批统计"分支，等于反着来。

    实测依据：``model.eval()`` 后 ``CQRoadNet`` 的前向对批大小不变
    （同输入在 bs=1 与 bs=4 里的输出最大差 7.3e-8），这正是等价性成立
    的前提。
    """
    model.eval()


def _loss_on(model: CQRoadNet, batch: dict) -> float:
    crit = trp.ChannelQualifiedRoadLoss()
    with torch.no_grad():
        preds = model(batch["image"])
        loss, _ = crit(preds, {
            "road": batch["road"], "line": batch["line"],
            "subclass": batch["subclass"], "symbol": batch["symbol"],
            "qual_mask": batch["qual_mask"],
        })
    return float(loss)


def _additive_loss_tensor(model: CQRoadNet, batch: dict) -> torch.Tensor:
    """**可加**的参考损失：整批均值 == 各切片均值的平均。

    用它做梯度累积的等价性验证，因为本仓的 ``ChannelQualifiedRoadLoss``
    含 OHEM-topk 与全批 Tversky，批内容一变值就变（见
    ``test_batch_dependent_loss_cannot_satisfy_the_criterion``）。
    """
    preds = model(batch["image"])
    # 路面头 + 标线头的纯交叉熵，均值归约 -> 按样本可加
    road = torch.nn.functional.cross_entropy(preds["road_logits"].float(),
                                             batch["road"].long())
    line = torch.nn.functional.cross_entropy(preds["line_logits"].float(),
                                             batch["line"].long())
    return road + line


def _additive_loss_on(model: CQRoadNet, batch: dict) -> float:
    with torch.no_grad():
        return float(_additive_loss_tensor(model, batch))


class TestAccumDecision:
    """钉住 4 条语义。变异测试确认：把 ``1/n`` 改成 1.0 这条会红。"""

    def test_grad_accum_1_degenerates_to_historical_behaviour(self):
        assert trp._accum_decision(0, 1) == (1.0, True, 0)

    def test_every_microbatch_is_scaled_by_one_over_n(self):
        for n in (2, 3, 4, 8):
            for used in range(n):
                scale, _, _ = trp._accum_decision(used, n)
                assert scale == 1.0 / n, (
                    f"grad_accum={n} 的第 {used} 个微批缩放是 {scale}，"
                    f"必须是 1/{n} —— 否则等效学习率被放大 {n} 倍")

    def test_only_window_end_steps(self):
        n = 3
        steps = [trp._accum_decision(i, n)[1] for i in range(n)]
        assert steps == [False, False, True], f"第 {steps.index(True)+1} 个微批就 step 了"

    def test_counter_resets_after_step(self):
        _, end, new = trp._accum_decision(2, 3)
        assert end and new == 0, "step 之后计数必须归零，否则窗口永远滑下去"

    def test_counter_increments_mid_window(self):
        _, end, new = trp._accum_decision(0, 3)
        assert not end and new == 1
        _, end, new = trp._accum_decision(1, 3)
        assert not end and new == 2

    def test_full_window_cycle(self):
        n = 4
        ends = []
        cur = 0
        for _ in range(2 * n):
            _, end, cur = trp._accum_decision(cur, n)
            ends.append(end)
        # 8 个微批、窗口 4 -> 第 4 与第 8 个微批 step
        assert ends == [False, False, False, True] * 2, f"窗口节奏不对: {ends}"

    def test_grad_accum_zero_or_negative_is_treated_as_one(self):
        assert trp._accum_decision(0, 0) == (1.0, True, 0)
        assert trp._accum_decision(0, -5) == (1.0, True, 0)


class TestGradAccumEquivalence:
    def test_accumulated_loss_matches_real_batch(self):
        """N 个微批的平均损失 == 一次性 N×B 的损失（``|Δ| < 1e-6``）。

        用**可加**损失（纯 CE）做夹具，理由见
        ``test_batch_dependent_loss_cannot_satisfy_the_criterion``：本仓的
        ``ChannelQualifiedRoadLoss`` 含 OHEM-topk 与全批 Tversky，其值依赖
        批内容，任何梯度累积实现都不可能让"微批平均 == 整批"。

        BN 已冻结为 eval + 固定 running stats。不冻结的话这条必然假失败：
        微批各自归一化，和整批归一化不是同一个函数。
        """
        h = w = 32
        n, bs = 3, 2
        torch.manual_seed(0)
        model = _tiny_model()
        _freeze_bn(model)

        micro = [_fake_batch(bs, h, w, seed=100 + i) for i in range(n)]
        big = _concat(micro)

        loss_big = _additive_loss_on(model, big)
        loss_micro = sum(_additive_loss_on(model, b) for b in micro) / n

        assert abs(loss_big - loss_micro) < 1e-6, (
            f"累积等效性不成立: big={loss_big!r} micro_avg={loss_micro!r} "
            f"Δ={abs(loss_big - loss_micro):.3e}")

    def test_batch_dependent_loss_cannot_satisfy_the_criterion(self):
        """**记录一个不可满足的判据，而不是改判据换通过。**

        §12.4.3 冻结了 ``|Δloss| < 1e-6``。这条对**同一条数据**切片也不成立：
        ``ChannelQualifiedRoadLoss`` 的 ``line_ce`` 走 OHEM（topk 取最难的
        20% 像素），``line_tversky`` 对全批 ``tp/fp/fn`` 求和后归一化；两者
        都依赖"这一批里有哪些像素"，所以 8 个单样本微批的平均**不等于**
        一次 8 样本的损失。实测 Δ=1.4e-2。

        这不是梯度累积的缺陷，是损失函数的性质。本测试的作用是把这个事实
        钉住：将来若有人把判据改成"能过"的松弛值，或者反过来把实现改成
        迎合这条判据，都会在这里看到原因。
        """
        h = w = 32
        torch.manual_seed(0)
        model = _tiny_model()
        _freeze_bn(model)
        crit = trp.ChannelQualifiedRoadLoss()

        base = _fake_batch(8, h, w, seed=7)
        with torch.no_grad():
            l_big, _ = crit(model(base["image"]), {
                k: base[k] for k in ("road", "line", "subclass", "symbol", "qual_mask")})
            parts = []
            for i in range(8):
                s = {k: v[i:i + 1] for k, v in base.items()}
                l, _ = crit(model(s["image"]), {
                    k: s[k] for k in ("road", "line", "subclass", "symbol", "qual_mask")})
                parts.append(float(l))
        delta = abs(float(l_big) - sum(parts) / 8)
        assert delta > 1e-6, (
            "同一数据切片后损失完全一致 —— 损失可能是可加的，"
            "那么 §12.4.3 的判据可以原样使用，本说明需要更新")

    def test_additive_reference_loss_is_batch_invariant(self):
        """对照：纯 CE 是**可加**的（Δ≈1e-9），证明上一条的差异来自损失设计
        而不是我的测量方法或模型前向的批依赖。"""
        torch.manual_seed(0)
        model = _tiny_model()
        _freeze_bn(model)
        h = w = 32
        base = _fake_batch(8, h, w, seed=11)
        l_big = _additive_loss_on(model, base)
        parts = []
        for i in range(8):
            parts.append(_additive_loss_on(model, {k: v[i:i + 1] for k, v in base.items()}))
        assert abs(l_big - sum(parts) / 8) < 1e-6

    def test_without_freezing_bn_the_naive_check_would_fail(self):
        """反向验证：``train()`` 下等价性确实不成立，说明冻结是必要的。

        不冻结时 BN 用微批统计、32 个 Dropout 各抽各的掩码，两条路径不是
        同一个函数。这条钉住"为什么必须 ``model.eval()``"——防止将来有人把它
        当成冗余删掉，然后发现测试"莫名其妙"变红。
        """
        h = w = 32
        n, bs = 3, 2
        torch.manual_seed(0)
        model = _tiny_model()
        model.train()          # 故意不冻结
        micro = [_fake_batch(bs, h, w, seed=200 + i) for i in range(n)]
        big = _concat(micro)
        # 用同一份 dropout 的随机状态做多次前向本身就是不确定的，
        # 这里只要求"两条路径的差异明显大于 1e-6"。
        with torch.no_grad():
            d = abs(_additive_loss_on(model, big)
                    - sum(_additive_loss_on(model, b) for b in micro) / n)
        assert d > 1e-6, (
            "train() 模式下 BN/Dropout 都是批/次相关的，差异却小于 1e-6 —— "
            "本测试的前提（模型存在批相关层）失效")

    def test_gradient_scaling_by_one_over_n(self):
        """损失要除以 N 再反传，累积梯度才等于大 batch 的平均损失梯度。

        除以 1 的话梯度是 N 倍，等效学习率被放大 N 倍——训练会"看起来能跑"
        但和对照臂完全不可比。

        同样用可加损失：批依赖的损失连梯度都对不上（OHEM 的 topk 在切片后
        选的是不同的像素），那样测出来的差异无法归因。
        """
        h = w = 32
        n, bs = 2, 2
        torch.manual_seed(0)
        model = _tiny_model()
        _freeze_bn(model)
        micro = [_fake_batch(bs, h, w, seed=300 + i) for i in range(n)]

        # 累积路径：缩放系数取自**实现里的同一个纯函数**，而不是在测试里
        # 手写 `loss / n`。手写的版本会让"实现忘了除 N"这类变异逃逸
        # （实测逃逸过一次），因为测试根本没走那条代码。
        model.zero_grad(set_to_none=True)
        cur = 0
        for b in micro:
            scale, _end, cur = trp._accum_decision(cur, n)
            (_additive_loss_tensor(model, b) * scale).backward()
            if _end:
                pass   # 真实循环在这里 optimizer.step()，梯度比对不需要
        g_accum = [p.grad.clone() for p in model.parameters() if p.grad is not None]

        # 整批路径
        model.zero_grad(set_to_none=True)
        _additive_loss_tensor(model, _concat(micro)).backward()
        g_big = [p.grad.clone() for p in model.parameters() if p.grad is not None]

        assert len(g_accum) == len(g_big) and len(g_accum) > 0
        for a, b in zip(g_accum, g_big):
            assert torch.allclose(a, b, atol=1e-6, rtol=1e-4), (
                f"累积梯度与整批梯度不一致，最大差 {(a - b).abs().max():.3e}")


# ---------------------------------------------------------------------------
# 3. --per-domain-val-guard
# ---------------------------------------------------------------------------


def _metrics(line_iou: float, line_union_px: int = 10000,
             frames_with_gt_line: int = 100) -> dict[str, float]:
    return {"line_iou": line_iou, "line_precision": 0.8, "road_iou": 0.9,
            "subclass_macro_iou": 0.5, "symbol_iou": 0.4,
            "empty_line_rate": 0.01,
            "frames_with_gt_line": frames_with_gt_line,
            "line_union_px": line_union_px, "n_frames": 100,
            "selection_score": 0.7}


class TestPerDomainGuard:
    def test_no_change_passes(self):
        base = {"rlmd": _metrics(0.30), "comma": _metrics(0.50)}
        ok, d, st = trp._per_domain_guard(base, base, 0.005)
        assert ok and all(v == 0.0 for v in d.values())
        assert all(v == "ok" for v in st.values())

    def test_small_regression_within_tolerance_passes(self):
        base = {"rlmd": _metrics(0.300), "comma": _metrics(0.500)}
        cur = {"rlmd": _metrics(0.296), "comma": _metrics(0.500)}
        ok, d, _st = trp._per_domain_guard(cur, base, 0.005)
        assert ok, f"0.004 的退化在 0.005 容忍内，不该否决: {d}"

    def test_regression_beyond_tolerance_vetoes(self):
        base = {"rlmd": _metrics(0.300), "comma": _metrics(0.500)}
        cur = {"rlmd": _metrics(0.280), "comma": _metrics(0.500)}
        ok, d, _st = trp._per_domain_guard(cur, base, 0.005)
        assert not ok
        assert d["rlmd"] < -0.005 and d["comma"] == 0.0

    def test_global_improvement_cannot_mask_domain_regression(self):
        """**核心断言**：comma 大涨不能抵消 rlmd 大跌。

        这正是"不降门"——不能靠牺牲一个域去换全局分数。如果实现改成比较
        平均值，这条会失败。
        """
        base = {"rlmd": _metrics(0.30), "comma": _metrics(0.40)}
        cur = {"rlmd": _metrics(0.20), "comma": _metrics(0.70)}
        ok, d, _st = trp._per_domain_guard(cur, base, 0.005)
        assert not ok, "comma 的改善把 rlmd 的退化盖过去了 —— 守卫被做成了平均"
        assert d["rlmd"] == -0.1

    def test_missing_domain_fails_closed(self):
        """基线里有、当前缺 -> 无法评估 -> **不算通过**（不能默认没退化）。"""
        base = {"rlmd": _metrics(0.30), "comma": _metrics(0.50)}
        cur = {"comma": _metrics(0.50)}
        ok, d, _st = trp._per_domain_guard(cur, base, 0.005)
        assert not ok and np.isnan(d["rlmd"])

    def test_symmetric_no_privileged_domain(self):
        for dom in ("rlmd", "comma", "bdd", "sim"):
            base = {"rlmd": _metrics(0.3), "comma": _metrics(0.5),
                    "bdd": _metrics(0.4), "sim": _metrics(0.6)}
            cur = {k: _metrics(v["line_iou"]) for k, v in base.items()}
            cur[dom] = _metrics(base[dom]["line_iou"] - 0.02)
            ok, _d, _st = trp._per_domain_guard(cur, base, 0.005)
            assert not ok, f"{dom} 退化没有被抓住 —— 存在特权域"

    def test_domain_without_line_gt_is_unknown_not_pass(self):
        """**实测缺陷的回归测试（2026-11-24，训练中途发现）。**

        缓存里 ``bdd100k_seg`` 与 ``ceymo`` 的 val **完全没有标线 GT**
        （``lane == 1`` 为 0 像素；BDD val 758 张里 0 张有），所以
        ``line_iou`` 恒为 0.0。旧实现把 0.0 当基线：之后任何非零值都变成
        "改善"，这两个域从未被守住，而日志显示 ``guard=ok`` —— 把 UNKNOWN
        报成了 PASS。

        现在它们必须被标成 ``unknown(no_line_gt)``，且**不参与** ok/否决。
        """
        base = {"comma": _metrics(0.50),
                "bdd": _metrics(0.0, frames_with_gt_line=0),
                "ceymo": _metrics(0.0, line_union_px=0, frames_with_gt_line=0)}
        cur = {"comma": _metrics(0.50),
               "bdd": _metrics(0.0, frames_with_gt_line=0),
               "ceymo": _metrics(0.33, line_union_px=0, frames_with_gt_line=0)}
        ok, d, st = trp._per_domain_guard(cur, base, 0.005)
        assert ok, "没有标线 GT 的域不该否决（它们根本没被评估）"
        assert st["bdd"] == "unknown(no_line_gt)"
        assert st["ceymo"] == "unknown(no_line_gt)"
        assert st["comma"] == "ok"
        assert np.isnan(d["bdd"]) and np.isnan(d["ceymo"]), (
            f"无 GT 的域不该给出 Δ（0.0 -> 0.33 会被读成巨大的改善）: {d}")

    def test_bdd_shape_no_gt_but_nonzero_pred_union_is_unknown(self):
        """**第二版缺陷的回归测试（2026-11-24，全量 epoch 1 暴露）。**

        BDD 的 ``line_union_px`` 实测是 **9271**（不是 0）：``line_union =
        |pred ∪ gt|``，GT 为空时它等于预测像素数。所以拿
        ``line_union_px == 0`` 判"没有 GT"会漏判 BDD，日志里它照样显示成
        正常的 0.0000 基线。判据必须是 ``frames_with_gt_line == 0``。
        """
        base = {"bdd": _metrics(0.0, line_union_px=9271, frames_with_gt_line=0)}
        cur = {"bdd": _metrics(0.0, line_union_px=50000, frames_with_gt_line=0)}
        ok, d, st = trp._per_domain_guard(cur, base, 0.005)
        assert st["bdd"] == "unknown(no_line_gt)", (
            f"BDD 那种'有预测 union 但零 GT 帧'的情况没被识别: {st}")
        assert ok and np.isnan(d["bdd"])

    def test_no_line_gt_cannot_mask_a_real_regression_elsewhere(self):
        base = {"comma": _metrics(0.50),
                "bdd": _metrics(0.0, frames_with_gt_line=0)}
        cur = {"comma": _metrics(0.40), "bdd": _metrics(0.9, frames_with_gt_line=0)}
        ok, d, st = trp._per_domain_guard(cur, base, 0.005)
        assert not ok, "bdd 的 0->0.9 假改善把 comma 的退化掩盖了"
        assert st["comma"] == "regressed"

    def test_line_union_zero_on_current_side_is_also_unknown(self):
        """基线有 GT、这一轮没了（数据集变动/切分出错）：同样标 UNKNOWN，
        而不是当成 0 分退化去否决——那会把配置错误伪装成模型退化。"""
        base = {"comma": _metrics(0.50)}
        cur = {"comma": _metrics(0.0, frames_with_gt_line=0)}
        ok, d, st = trp._per_domain_guard(cur, base, 0.005)
        assert st["comma"] == "unknown(no_line_gt)"
        assert ok and np.isnan(d["comma"])


# ---------------------------------------------------------------------------
# 4. 按域拆分
# ---------------------------------------------------------------------------


class TestPerDomainSplit:
    def test_loader_names_map_to_domains(self, monkeypatch):
        """``val_rlmd_in`` -> ``rlmd``；``val_real_comma_in`` -> ``real_comma``。

        **第二类是本测试的重点**：``real_only`` 路径产出的名字全都以 ``real``
        开头。若实现只取 `parts[1]`，comma/bdd/rlmd/ceymo 会被合并成单个
        ``real`` 域，守卫就变成"只守一个合并域"而完全失效——smoke 实测
        ``domains[real=0.6350]`` 只有一个条目，正是这个 bug。
        """
        seen: list[str] = []

        class _Acc:
            def __init__(self):
                seen.append("new")

            def update(self, *a, **k):
                pass

            def metrics(self, *a, **k):
                return _metrics(0.1)

        monkeypatch.setattr(trp, "_ValAccumulator", _Acc)

        class _M:
            def eval(self):
                return None

        out = trp._evaluate_per_domain(
            _M(), [("val_rlmd_in", []), ("val_sim_in", []),
                   ("val_real_comma_in", []), ("val_real_bdd_in", []),
                   ("val_real_rlmd_in", []), ("val_real_ceymo_in", []),
                   ("weird", [])], "cpu", False)
        assert "real_comma" in out and "real_bdd" in out, (
            f"real_only 的四个域被合并了，实际只有 {sorted(out)}")
        assert set(out) == {"rlmd", "sim", "real_comma", "real_bdd",
                            "real_rlmd", "real_ceymo", "other"}, sorted(out)
        assert len(out) == 7, "不同域必须各自独立，不能被合并"


# ---------------------------------------------------------------------------
# 5. §12.9.2 退火总步数必须按**优化步**算
# ---------------------------------------------------------------------------


class TestSchedulerAccountsForGradAccum:
    """``--grad-accum N`` 下余弦退火必须仍走完，末轮 lr 落到 ``eta_min`` 附近。

    V5-HD 的实测根因（§12.9.2）：``total_steps = epochs * steps_per_epoch``
    没除以 ``grad_accum``。35×200=7000 步的表对着 3500 次 ``scheduler.step()``，
    余弦只走一半，末轮 ``lr_head`` 停在 **1.83e-4**（``eta_min`` 是 7e-6）。
    这些测试钉住"末轮必须到 eta_min"，并且在 ``grad_accum=1`` 时逐位不变。
    """

    @staticmethod
    def _run(epochs: int, steps_per_epoch: int, grad_accum: int,
             base_lr: float = 3.5e-4):
        opt = torch.optim.AdamW(
            [torch.nn.Parameter(torch.zeros(1))], lr=base_lr)
        spec = trp._build_scheduler(
            opt, epochs=epochs, steps_per_epoch=steps_per_epoch,
            grad_accum=grad_accum, base_lr=base_lr)
        return opt, spec

    def test_opt_steps_divides_by_grad_accum(self):
        """``total_steps`` 必须等于实际会发生的 ``scheduler.step()`` 次数。"""
        for ga in (1, 2, 3, 4):
            _opt, (per_ep, total, _warm, _s) = self._run(35, 200, ga)
            assert per_ep == -(-200 // ga), f"ga={ga}: opt/ep 应为 ceil(200/ga)"
            assert total == 35 * per_ep, (
                f"ga={ga}: total_steps={total} 与实际 step 次数 {35*per_ep} 不符")

    def test_final_lr_anneals_to_eta_min_with_grad_accum(self):
        """核心断言：末轮末尾 lr 必须接近 ``eta_min``，不是半程。

        V5-HD 的值是 1.83e-4 = ``eta_min`` 的 26 倍，任何"接近"的定义都能
        把那个 bug 判失败；这里用 1.05 倍作为上界，留出浮点余量。

        **驱动步数必须由测试独立算出，不能取实现返回的 ``total``。**
        取 ``total`` 会让这条测试对"total 本身算错"完全免疫——bug 版本里
        实现说 total=7000，测试就喂 7000 次 step，余弦自然走完，测试通过。
        实测过：第一版就是这么写的，变异 M1（删掉除以 grad_accum）只被
        另一条测试抓到，这条逃逸了。
        """
        for ga in (1, 2, 4):
            base_lr = 3.5e-4
            eta_min = base_lr * 0.02
            opt, (_per_ep, _total, _warm, sched) = self._run(35, 200, ga)
            # 训练循环里真正会发生的 step 次数，与实现无关：
            real_steps = 35 * math.ceil(200 / ga)
            for _ in range(real_steps):
                sched.step()
            final = opt.param_groups[0]["lr"]
            assert final <= eta_min * 1.05, (
                f"ga={ga}: 走了真实的 {real_steps} 步后 lr={final:.3e}，"
                f"远高于 eta_min={eta_min:.3e}（{final/eta_min:.1f}×）"
                f"——退火没走完，正是 §12.9.2 的 bug")

    def test_the_buggy_formula_would_fail_the_assertion(self):
        """反证：把 ``total_steps`` 改回 ``epochs*steps_per_epoch`` 后必须失败。

        没有这一条，上面那个测试可能因为"阈值太松"而永远通过。
        """
        base_lr = 3.5e-4
        eta_min = base_lr * 0.02
        opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=base_lr)
        total_steps = 35 * 200                  # 旧的错误算法
        warmup = max(1, min(120, total_steps // 10))
        warm = torch.optim.lr_scheduler.LinearLR(
            opt, start_factor=0.15, end_factor=1.0, total_iters=warmup)
        cos = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, total_steps - warmup), eta_min=eta_min)
        sched = torch.optim.lr_scheduler.SequentialLR(
            opt, schedulers=[warm, cos], milestones=[warmup])
        for _ in range(35 * 100):               # 实际只走 ga=2 的 3500 步
            sched.step()
        final = opt.param_groups[0]["lr"]
        assert final > eta_min * 20, (
            f"旧算法末轮 lr={final:.3e} 竟然接近 eta_min={eta_min:.3e}，"
            f"那说明本测试没有把 bug 复现出来")
        # 且与归档里观测到的 0.000183 一致
        assert abs(final - 1.83e-4) < 5e-6, f"应为 1.83e-4，实测 {final:.3e}"

    def test_grad_accum_1_is_bit_identical_to_history(self):
        """``grad_accum=1`` 必须与历史臂逐位一致（不能因修复而改变老臂）。"""
        base_lr = 3.5e-4
        opt, (_per_ep, total, warm, sched) = self._run(35, 200, 1)
        assert total == 7000 and warm == 120
        for _ in range(total):
            sched.step()
        assert opt.param_groups[0]["lr"] == pytest.approx(base_lr * 0.02, rel=1e-6)


# ---------------------------------------------------------------------------
# 6. §12.9.4 --freeze-bn
# ---------------------------------------------------------------------------


class _BnProbe(torch.nn.Module):
    """最小可观测网络：Conv -> BN -> Conv。"""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, 8, 3, padding=1)
        self.bn = torch.nn.BatchNorm2d(8)
        self.conv2 = torch.nn.Conv2d(8, 4, 1)

    def forward(self, x):
        return self.conv2(self.bn(self.conv1(x)))


class TestFreezeBn:
    """``--freeze-bn``：BN 的 running stats 训练前后逐字节不变，仿射权重仍有梯度。

    V5-HD 的实测根因（§12.9.4）：``batch=4`` 微批下 BN running stats 漂移，
    35 轮后 15 层里 9 层 ``running_mean`` 偏移 > 1.0，``running_var`` 最大
    偏移 181。``eval()`` 是修复方向；``track_running_stats=False`` 是错的
    （会退回批统计分支，见 12.8.5 与 `_freeze_bn` 的 docstring）。
    """

    def test_freeze_returns_bn_count(self):
        net = _BnProbe()
        assert trp._freeze_bn(net) == 1

    def test_only_bn_is_switched_not_the_whole_model(self):
        """只冻 BN：卷积层仍是 train 态，Dropout 也不受影响。

        整模型 ``eval()`` 会把 32 个 Dropout 一起关掉；那是另一种（更强的）
        改动，不属于本 flag 的语义。
        """
        net = torch.nn.Sequential(
            torch.nn.Conv2d(3, 4, 3, padding=1),
            torch.nn.BatchNorm2d(4),
            torch.nn.Dropout(0.5),
        )
        net.train()
        trp._freeze_bn(net)
        assert net[0].training is True, "卷积层不该被冻"
        assert net[1].training is False, "BN 必须被冻"
        assert net[2].training is True, "Dropout 不该被冻（它不是本 flag 的职责）"

    def test_train_then_freeze_each_epoch_is_required(self):
        """``model.train()`` 是递归的，会把 BN 切回训练态。

        这条钉住"每个 epoch 都要重调"的调用约定：只在开头调一次的话，
        第二个 epoch 的 BN 就是活的。
        """
        net = _BnProbe()
        net.train()
        trp._freeze_bn(net)
        assert net.bn.training is False
        net.train()                       # 模拟下一个 epoch 开头
        assert net.bn.training is True, (
            "train() 没有把 BN 切回训练态？那本测试的前提不成立")
        trp._freeze_bn(net)
        assert net.bn.training is False

    def test_running_stats_are_byte_identical_after_training(self):
        """核心断言：跑若干步训练后，``running_mean``/``running_var`` 逐字节不变。"""
        torch.manual_seed(0)
        net = _BnProbe()
        net.train()
        # 先让 BN 有非平凡的 running stats，再把它们当作"V4 的固化统计量"
        with torch.no_grad():
            for _ in range(5):
                net(torch.randn(8, 3, 16, 16))
        before_mean = net.bn.running_mean.clone()
        before_var = net.bn.running_var.clone()
        before_count = net.bn.num_batches_tracked.clone()

        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        trp._freeze_bn(net)
        for step in range(4):
            opt.zero_grad(set_to_none=True)
            out = net(torch.randn(4, 3, 16, 16) * (step + 1))   # 刻意异构的微批
            out.mean().backward()
            opt.step()

        assert torch.equal(net.bn.running_mean, before_mean), (
            f"running_mean 被改了，最大差 "
            f"{(net.bn.running_mean - before_mean).abs().max():.3e}")
        assert torch.equal(net.bn.running_var, before_var), "running_var 被改了"
        assert torch.equal(net.bn.num_batches_tracked, before_count), (
            "num_batches_tracked 被改了，说明 BN 仍在训练态累加")

    def test_affine_weights_still_receive_gradients(self):
        """冻结 BN 只关统计量更新，``weight``/``bias`` 必须照常拿到梯度。"""
        torch.manual_seed(0)
        net = _BnProbe()
        net.train()
        trp._freeze_bn(net)
        out = net(torch.randn(4, 3, 16, 16))
        out.mean().backward()

        assert net.bn.weight.grad is not None, "BN 仿射 weight 没有梯度"
        assert net.bn.bias.grad is not None, "BN 仿射 bias 没有梯度"
        assert net.bn.weight.grad.abs().sum() > 0, "BN weight 梯度全零"
        # 卷积同样要正常
        assert net.conv1.weight.grad is not None
        assert net.conv2.weight.grad is not None
        assert net.conv1.weight.grad.abs().sum() > 0

    def test_without_freeze_the_stats_would_drift(self):
        """反证：不冻结时同一段训练必须让 running stats 变化。

        没有这一条，"字节不变"可能只是因为测试里的输入太小/步数太少而
        永远成立，那样就测不出回归。
        """
        torch.manual_seed(0)
        net = _BnProbe()
        net.train()
        before_mean = net.bn.running_mean.clone()
        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        for step in range(4):
            opt.zero_grad(set_to_none=True)
            out = net(torch.randn(4, 3, 16, 16) * (step + 1))
            out.mean().backward()
            opt.step()
        drift = (net.bn.running_mean - before_mean).abs().max()
        assert drift > 1e-3, (
            f"未冻结时 running_mean 只漂了 {drift:.3e}，反证不成立")

    def test_freeze_on_real_model_covers_all_bn_layers(self):
        """``CQRoadNet`` 里 BN 的实际个数（15）必须都被冻上。

        真实模型上条数写死是有意的：若有人新增/删除了 BN，这条会失败并
        提醒重核 §12.8.5 里记录的 15 BN / 32 Dropout。
        """
        model = CQRoadNet(backbone="segformer_b2", fpn_channels=32,
                          pretrained=False)
        model.train()
        n = trp._freeze_bn(model)
        assert n == 15, f"CQRoadNet 的 BatchNorm2d 数变了：{n}（记录是 15）"
        bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        assert all(not m.training for m in bns)
        # Dropout 仍活跃（本 flag 不负责它）
        drops = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]
        assert len(drops) == 32, f"Dropout 数变了：{len(drops)}（记录是 32）"
        assert any(m.training for m in drops), "Dropout 不该被 _freeze_bn 关掉"


class TestFreezeBnCallSite:
    """AST 钉住 ``_freeze_bn`` 在训练循环里的**调用位置与时机**。

    为什么需要：``--freeze-bn`` 的正确性有两个纯单测覆盖不到的条件：

    1. 必须**每个 epoch** 都调。``model.train()`` 是递归的，只调一次的话
       第二个 epoch 的 BN 就是活的（变异 M3 实测逃逸：把 ``if args.freeze_bn:``
       改成 ``if args.freeze_bn and epoch == 1:``，所有纯单测照样通过）。
    2. 必须在 ``model.train()`` **之后**调。放前面会被 ``train()`` 覆盖掉。

    这两点都只存在于训练循环的语句顺序里，纯函数单测拿不到，所以用 AST 钉。

    另外钉住按域守卫的基线必须在训练**开始前**算（§12.9.5 根因 4）：若它仍
    写在 ``for epoch`` 循环体内，就会退回"第一个 epoch 当基线"的旧行为。
    """

    @staticmethod
    def _tree():
        import ast
        src = (ROOT / "scripts" / "train_road_perception.py").read_text(
            encoding="utf-8")
        return ast.parse(src)

    def _epoch_loop(self, tree):
        """找到 ``for epoch in range(1, args.epochs + 1):`` 那个 For 节点。"""
        import ast
        for node in ast.walk(tree):
            if not isinstance(node, ast.For):
                continue
            tgt = node.target
            if not (isinstance(tgt, ast.Name) and tgt.id == "epoch"):
                continue
            it = node.iter
            # range(...) 的 func 是 ast.Name（不是 Attribute）
            if (isinstance(it, ast.Call)
                    and getattr(it.func, "id", "") == "range"):
                return node
        raise AssertionError("没找到 for epoch 循环，训练脚本结构变了")

    def _calls_in(self, node, name: str):
        import ast
        return [n for n in ast.walk(node)
                if isinstance(n, ast.Call)
                and getattr(n.func, "id", getattr(n.func, "attr", "")) == name]

    def test_freeze_bn_is_called_inside_the_epoch_loop(self):
        """调用点必须在 ``for epoch`` 循环体里，且**不受 epoch 值限制**。"""
        import ast
        loop = self._epoch_loop(self._tree())
        calls = self._calls_in(loop, "_freeze_bn")
        assert calls, (
            "_freeze_bn 没在 epoch 循环里调用；模型会在第一个 epoch 后解冻")

        # 任何 `if <cond>: _freeze_bn(...)` 的 cond 都不能引用 epoch
        # （比如 `epoch == 1`），否则只有第一轮冻结。
        for node in ast.walk(loop):
            if not isinstance(node, ast.If):
                continue
            if not self._calls_in(node, "_freeze_bn"):
                continue
            names = {n.id for n in ast.walk(node.test)
                     if isinstance(n, ast.Name)}
            assert "epoch" not in names, (
                f"冻结条件引用了 epoch（{ast.dump(node.test)}），"
                f"会让后续 epoch 的 BN 解冻")

    def test_freeze_bn_runs_after_model_train(self):
        """``_freeze_bn`` 在循环体里的语句序号必须**晚于** ``model.train()``。"""
        loop = self._epoch_loop(self._tree())
        train_idx = None
        freeze_idx = None
        for i, stmt in enumerate(loop.body):
            for node in ast.walk(stmt):
                if (isinstance(node, ast.Call)
                        and getattr(node.func, "attr", "") == "train"
                        and node.args == []):
                    train_idx = i if train_idx is None else train_idx
                if (isinstance(node, ast.Call)
                        and getattr(node.func, "id", "") == "_freeze_bn"):
                    freeze_idx = i if freeze_idx is None else freeze_idx
        assert train_idx is not None, "循环体里没找到 model.train()"
        assert freeze_idx is not None, "循环体里没找到 _freeze_bn()"
        assert freeze_idx >= train_idx, (
            f"_freeze_bn 在第 {freeze_idx} 条语句，model.train() 在第 "
            f"{train_idx} 条——顺序反了会被 train() 覆盖")

    def test_guard_baseline_is_computed_before_the_epoch_loop(self):
        """按域基线必须在 ``for epoch`` **之前**算，不能在循环体里判 None。"""
        import ast
        tree = self._tree()
        loop = self._epoch_loop(tree)
        loop_calls = self._calls_in(loop, "_evaluate_per_domain")
        # 循环体里可以有评测（每轮都要评），但不能有"第一次当基线"的赋值
        loop_src = ast.dump(loop)
        assert "per_domain_baseline = per_domain" not in loop_src, (
            "循环体里仍有 `per_domain_baseline = per_domain`，即是 §12.9.5 "
            "的旧行为（拿 epoch 1 训练后的状态当基线）")

        # 整个模块里必须有一处循环外的 _evaluate_per_domain 赋值给基线
        loop_nodes = {id(n) for n in ast.walk(loop)}
        found_outside = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            if not any(isinstance(t, ast.Name) and t.id == "per_domain_baseline"
                       for t in node.targets):
                continue
            assert id(node) not in loop_nodes, "基线赋值仍在 epoch 循环内"
            # 而且右侧必须真的调用 _evaluate_per_domain（不能只是置 None）
            rhs = ast.dump(node.value)
            if "_evaluate_per_domain" in rhs:
                found_outside = True
        assert found_outside, (
            "循环外没有 `per_domain_baseline = _evaluate_per_domain(...)`："
            "预训练基线整段被删了（变异 M4 就是这样逃逸的），"
            "守卫会退回“第一个 epoch 当基线”的旧行为")
        assert loop_calls is not None
