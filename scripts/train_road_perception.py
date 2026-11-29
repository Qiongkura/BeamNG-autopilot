"""CQ-RoadNet 多臂可复现实验训练器（支持 sim_only / real_only / joint_cq 消融臂）。

严格遵循预注册协议（docs/ROAD_PERCEPTION_DESIGN_AND_PREREG_20261118.md）：
1. 训练阶段严格隔离测试留出集（RLMD val、BDD100K val、BeamNG C 折留出集永不进训练与选模）；
2. BeamNG 训练目录采用 ``stratified_beamng_split`` 按路面与白/黄标线分层切出内部验证集，
   消除旧管线 ``val 白线帧=0`` 导致的选模塌陷；
3. 采用骨干差分学习率（预训练骨干 0.25x lr，FPN 与任务头 1.0x lr）+ CosineAnnealingLR + AMP 混合精度；
4. 所有模型产物落盘至 gitignore 的 ``data/road_perception_models/<arm>/``，绝不修改 ``logs/`` 或 ``weights/``。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
from datetime import datetime, timezone
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from road_perception.augmentations import CrossDomainAugmentor
from road_perception.contracts import (
    IGNORE_INDEX, N_SUBCLASSES, RoadPerceptionConfig,
    SampleQualification, STATUS_MEASURED, STATUS_UNKNOWN,
)
from road_perception.datasets import (
    BDD100KSegDataset,
    BeamNGSegDataset,
    Comma10KDataset,
    DomainQuotaBatchSampler,
    MultiDomainDataset,
    RLMDDataset,
    stratified_beamng_split,
)
from road_perception.losses import ChannelQualifiedRoadLoss, DistillationRoadLoss
from road_perception.model import CQRoadNet, SUPPORTED_BACKBONES
from road_perception.splits import bdd_split, collapse_guard, comma_split


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


_STAGE6_SOURCES = {
    "imagenet": ("nvidia/mit-b2", "3bb39e8739149c3777d0325349b2a6c32c6413db", "4500b5665471b593e6757e15bcca5034f433fe3902fe8ec2b7230774a57f264f", "classifier."),
    "cityscapes": ("nvidia/segformer-b2-finetuned-cityscapes-1024-1024", "d633b2072669ca68d8f8e309de9b52bfdbf6bf72", "584d72ace8c17c5683c198e1a4c3eda2e1026bafc02711ac5e5a4dc097bd05fe", "decode_head."),
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stage6_config() -> dict:
    from transformers import SegformerConfig
    return SegformerConfig(
        num_channels=3, depths=[3, 4, 6, 3], hidden_sizes=[64, 128, 320, 512],
        patch_sizes=[7, 3, 3, 3], strides=[4, 2, 2, 2],
        num_attention_heads=[1, 2, 5, 8], mlp_ratios=[4, 4, 4, 4],
        sr_ratios=[8, 4, 2, 1],
    ).to_dict()


def _tensor_hash(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        t = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([key, str(t.dtype), list(t.shape)], separators=(",", ":")).encode())
        digest.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _stage6_load(model: CQRoadNet, source: str, weight: Path | None) -> dict:
    report = {"source": source, "missing": [], "unexpected": [], "shape_mismatch": {}, "excluded_head": []}
    if source == "scratch":
        if weight is not None:
            raise ValueError("scratch must not specify weights")
        return report
    if weight is None or not weight.is_file():
        raise FileNotFoundError("stage6 requires an explicit local weight file")
    name, revision, expected, head_prefix = _STAGE6_SOURCES[source]
    actual = _sha256_file(weight)
    report.update({"model_id": name, "revision": revision, "weight_path": str(weight.resolve()),
                   "sha256": actual, "expected_sha256": expected})
    if actual != expected:
        raise ValueError("stage6 weight SHA-256 mismatch")
    raw = torch.load(weight, map_location="cpu", weights_only=True)
    target = model.encoder.mit.state_dict()
    prefix = "segformer."
    def convert(key: str) -> str:
        # Hugging Face SegformerModel legacy checkpoint naming conversion.
        for pattern, replacement in (
            (r"^encoder\.patch_embeddings\.(\d+)\.", r"stages.\1.patch_embeddings."),
            (r"^encoder\.block\.(\d+)\.", r"stages.\1.blocks."),
            (r"^encoder\.layer_norm\.(\d+)", r"stages.\1.layer_norm"),
            (r"attention\.self\.query", "attention.q_proj"),
            (r"attention\.self\.key", "attention.k_proj"),
            (r"attention\.self\.value", "attention.v_proj"),
            (r"attention\.self\.sr", "attention.sequence_reduction.sequence_reduction"),
            (r"attention\.self\.layer_norm", "attention.sequence_reduction.layer_norm"),
            (r"attention\.output\.dense", "attention.o_proj"),
            (r"mlp\.dense1", "mlp.fc1"), (r"mlp\.dense2", "mlp.fc2"),
            (r"layer_norm_1", "layernorm_before"), (r"layer_norm_2", "layernorm_after"),
        ):
            key = re.sub(pattern, replacement, key)
        return key
    encoder = {}
    for key, value in raw.items():
        if key.startswith(prefix):
            converted = convert(key[len(prefix):])
            if converted in encoder:
                raise ValueError(f"duplicate encoder key after conversion: {converted}")
            encoder[converted] = value
    report["excluded_head"] = sorted(k for k in raw if k.startswith(head_prefix))
    report["unexpected"] = sorted([k for k in raw if not k.startswith((prefix, head_prefix))] +
                                  [prefix + k for k in encoder.keys() - target.keys()])
    report["missing"] = sorted(target.keys() - encoder.keys())
    report["shape_mismatch"] = {k: [list(encoder[k].shape), list(target[k].shape)]
                                for k in encoder.keys() & target.keys() if encoder[k].shape != target[k].shape}
    if report["missing"] or report["unexpected"] or report["shape_mismatch"]:
        raise ValueError(f"stage6 encoder incompatible: {report}")
    model.encoder.mit.load_state_dict(encoder, strict=True)
    return report


def _init_full_ckpt_load(model: CQRoadNet, ckpt_path: Path) -> dict:
    """从完整 checkpoint 严格加载**整个模型**权重（§12.4.2）。

    与 ``_stage6_load`` 只换 encoder 不同，这里要换的是包括 FPN、三个任务头
    在内的全部权重——V5-HD 就是"V4 权重 + 640 分辨率 + 新增强"的精调，必须
    确保除了分辨率以外没有任何随机初始化残留。

    严格到什么程度：**键集合与形状必须完全一致**，任何 missing / unexpected /
    shape_mismatch 都是硬错误。绝不做"部分加载 + 静默跳过"——那会让实验看起来
    是精调、实际一半是随机初始化，而指标变化又会被误归因到增强改动上。

    返回报告（matched 数、来源哈希、源训练信息），由调用方写进 run manifest。
    """
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"--init-full-ckpt 不存在: {ckpt_path}")
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise ValueError(
            f"--init-full-ckpt 不是 dict（拿到 {type(raw).__name__}），"
            f"不是本仓 train_road_perception.py 产出的 checkpoint")
    state = raw.get("state_dict")
    if not isinstance(state, dict):
        raise ValueError(
            f"--init-full-ckpt 缺少 'state_dict' 键；可用键: {sorted(raw)}")

    target = model.state_dict()
    src_keys, tgt_keys = set(state), set(target)
    missing = sorted(tgt_keys - src_keys)
    unexpected = sorted(src_keys - tgt_keys)
    shape_mismatch = {
        k: [list(state[k].shape), list(target[k].shape)]
        for k in sorted(src_keys & tgt_keys)
        if tuple(state[k].shape) != tuple(target[k].shape)
    }
    if missing or unexpected or shape_mismatch:
        detail = {
            "ckpt": str(ckpt_path),
            "missing": missing[:20],
            "unexpected": unexpected[:20],
            "shape_mismatch": dict(list(shape_mismatch.items())[:20]),
            "n_missing": len(missing),
            "n_unexpected": len(unexpected),
            "n_shape_mismatch": len(shape_mismatch),
        }
        raise ValueError(
            f"--init-full-ckpt 与当前模型结构不兼容（拒绝部分加载）: {detail}")

    model.load_state_dict(state, strict=True)
    return {
        "ckpt": str(ckpt_path.resolve()),
        "sha256": _sha256_file(ckpt_path),
        "matched_keys": len(tgt_keys),
        "source_backbone": raw.get("backbone"),
        "source_fpn_channels": raw.get("fpn_channels"),
        "source_mode": raw.get("mode"),
        "source_seed": raw.get("seed"),
        "source_epoch": raw.get("epoch"),
        "source_val_metrics": raw.get("val_metrics"),
        "missing": [],
        "unexpected": [],
        "shape_mismatch": {},
    }


def _accum_decision(step_in_window: int, grad_accum: int) -> tuple[float, bool, int]:
    """梯度累积窗口的纯决策函数：``(损失缩放系数, 是否在此微批 step, 新计数)``。

    抽成纯函数是为了**可测**：训练循环里那段若写错（例如忘了除以 N），
    在端到端跑通时完全看不出来，只能靠事后发现"等效学习率被放大 N 倍"。
    纯函数让单测能直接钉住这三条语义：

    1. 每个微批的损失都要除以 ``grad_accum``，累积梯度才等于"大 batch 的
       平均损失"的梯度，而不是 N 倍。
    2. 只有窗口末尾才 ``optimizer.step()``。
    3. 计数在 step 之后归零（否则窗口会一直滑下去）。

    ``grad_accum <= 1`` 时退化为历史行为：缩放 1.0、每批都 step。
    ``step_in_window`` 传的是"这一批之前"已累积的微批数。
    """
    n = max(1, int(grad_accum))
    if n == 1:
        return 1.0, True, 0
    used = step_in_window + 1
    return 1.0 / float(n), (used >= n), (0 if used >= n else used)


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    epochs: int,
    steps_per_epoch: int,
    grad_accum: int,
    base_lr: float,
) -> tuple[int, int, int, torch.optim.lr_scheduler.SequentialLR]:
    """按**优化步**（而非微批数）搭 warmup+cosine，返回
    ``(opt_steps_per_epoch, total_steps, warmup_steps, scheduler)``。

    抽成函数的唯一原因是**可测**：退火是否走完只能从 lr 曲线看出来，而曲线
    错了训练照样"跑完"。V5-HD 就是活教材——``--grad-accum 2`` 下
    ``total_steps`` 仍按 35×200=7000 算，实际只走 3500 次 step，余弦只走了
    一半，35 轮结束时 ``lr_head`` 停在 1.83e-4（应为 eta_min 7e-6）。
    """
    n = max(1, int(grad_accum))
    opt_steps_per_epoch = math.ceil(int(steps_per_epoch) / n)
    total_steps = int(epochs) * opt_steps_per_epoch
    warmup_steps = max(1, min(120, total_steps // 10))
    warmup_sched = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.15, end_factor=1.0, total_iters=warmup_steps
    )
    cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=base_lr * 0.02
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_steps]
    )
    return opt_steps_per_epoch, total_steps, warmup_steps, scheduler


def _freeze_bn(model: torch.nn.Module) -> int:
    """把模型里所有 ``nn.BatchNorm2d`` 置为 ``eval()``，返回被冻结的个数。

    **为什么需要**：梯度累积只累加梯度，不累加 BN 统计量。``--batch 4`` +
    ``--grad-accum 2`` 时每次前向都用 4 个异构域样本（外加
    ``lowconfidence_appearance``）更新 ``running_mean/var``，而 ``eval()``
    用的正是这两个量——于是"训练的模型"和"验证的模型"不是同一个。V5-HD 实测
    35 轮后 15 层里 9 层的 ``running_mean`` 最大偏移 > 1.0，
    ``running_var`` 最大偏移 181（V4 的方差范围 0.014–80.7，V5 涨到 0.007–248）。

    **为什么是 ``module.eval()`` 而不是 ``track_running_stats=False``**：后者
    会让 BN 在训练时退回"用当前批统计量归一化"的分支，等于把 V4 学到的统计量
    彻底丢掉，方向正好相反。``eval()`` 走的是 running-stats 分支，参数梯度照常
    回传（``weight``/``bias`` 的 autograd 图不受 mode 影响）。

    **它不管 Dropout。** 只对 BN 模块调 ``eval()``，模型里 32 个 ``Dropout``
    （多于 15 个 BN）仍然按 ``model.train()`` 的设定保持活跃。这是**有意的**：
    Dropout 是精调阶段的正则项，且它不产生"训练/推理不一致"的状态——每次前向
    重新采样，不累积。§12.8.5 说"``model.eval()`` 冻结两者"只在**整模型**
    eval 时成立，与本函数无关。

    **调用时机**：必须在 ``model.train()`` 之后，并且**每个 epoch 都要重调**，
    因为 ``train()`` 是递归的，会把 BN 一起切回训练态。
    """
    n = 0
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()
            n += 1
    return n


def _load_beamng_fold_runs(folds_json: Path, fold: str) -> list[Path]:
    blob = json.loads(folds_json.read_text(encoding="utf-8"))
    rel_runs = blob["folds"][fold]["runs"]
    out: list[Path] = []
    for r in rel_runs:
        p = Path(r)
        if not p.is_absolute():
            p = ROOT / p
        if p.is_dir():
            out.append(p)
    return out


def _write_history_atomic(path: Path, payload: dict) -> None:
    """原子写 ``train_history.json``（契约 C9）。

    面板每 10s 轮询这个文件；直接 ``write_text`` 会让轮询读到半截 JSON，
    于是这一轮曲线凭空消失一次。``.tmp`` + ``os.replace`` 保证读者要么看到
    旧的全量内容、要么看到新的全量内容。**绝不**用 ``metrics.jsonl``
    （C9 已取消它，单一事实源就是这个文件）。
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class _ValAccumulator:
    """内部验证的混淆计数累加器（可跨 loader 复用）。

    拆成类是为了让 ``--per-domain-val-guard`` 能对**每个域**独立累加，而不必
    复制一遍统计逻辑（复制出来的第二份必然与第一份漂移，历史教训是子类门
    在 4 宽掩码下读错索引，两处都得改）。
    """

    def __init__(self) -> None:
        self.road_inter = 0
        self.road_union = 0
        self.line_inter = 0
        self.line_union = 0
        self.line_fp = 0
        self.sym_inter = 0
        self.sym_union = 0
        self.sub_inter = np.zeros(N_SUBCLASSES, dtype=np.int64)
        self.sub_union = np.zeros(N_SUBCLASSES, dtype=np.int64)
        # Empty-frame accounting for the Stage 8 collapse guard. "Empty" means
        # the model emitted zero line pixels on a frame whose GT *has* line
        # pixels -- the degenerate predictor the historical score rewarded with
        # precision 1.0.
        self.empty_pred = 0
        self.frames_with_gt_line = 0
        self.n_frames = 0

    def update(self, model: CQRoadNet, batch: dict, device: str,
               use_amp: bool) -> None:
        imgs = batch["image"].to(device, non_blocking=True)
        q = batch["qual_mask"]
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(imgs)
        pred_road = out["road_logits"].argmax(dim=1).cpu().numpy()
        pred_line = (torch.softmax(out["line_logits"].float(), dim=1)[:, 1] >= 0.54).cpu().numpy()
        # 契约 C2：双通道解耦后，斑马线/停止线/箭头这些子类像素落在
        # symbol_head 上而不是 line_head 上。若仍用 pred_line 兜住子类，
        # 这些像素会被一律清零，其 IoU 恒为 0——subclass_macro_iou 带着
        # 0.16 的选模权重，会静默改变 is_best 的判定。故取并集。
        pred_symbol: np.ndarray | None = None
        if "symbol_logits" in out:
            pred_symbol = (
                torch.softmax(out["symbol_logits"].float(), dim=1)[:, 1] >= 0.54
            ).cpu().numpy()
        pred_fg = pred_line if pred_symbol is None else (pred_line | pred_symbol)
        pred_sub_fg = (out["subclass_logits"][:, 1:].argmax(dim=1) + 1).cpu().numpy()
        pred_sub = np.where(pred_fg, pred_sub_fg, 0)

        gt_road = batch["road"].numpy()
        gt_line = batch["line"].numpy()
        gt_sub = batch["subclass"].numpy()
        gt_symbol = batch["symbol"].numpy() if "symbol" in batch else None

        for b in range(len(imgs)):
            self.n_frames += 1
            if bool(q[b, 0]):
                valid = gt_road[b] != IGNORE_INDEX
                pr = (pred_road[b] == 1) & valid
                gr = (gt_road[b] == 1) & valid
                self.road_inter += int(np.logical_and(pr, gr).sum())
                self.road_union += int(np.logical_or(pr, gr).sum())
            if bool(q[b, 1]):
                valid = gt_line[b] != IGNORE_INDEX
                pl = pred_line[b] & valid
                gl = (gt_line[b] == 1) & valid
                self.line_inter += int(np.logical_and(pl, gl).sum())
                self.line_union += int(np.logical_or(pl, gl).sum())
                self.line_fp += int(np.logical_and(pl, ~gl).sum())
                if gl.any():
                    self.frames_with_gt_line += 1
                    if not pl.any():
                        self.empty_pred += 1
            if bool(q[b, 2]) and pred_symbol is not None and gt_symbol is not None:
                # 契约 C2：4 宽掩码下索引 2 是 symbol 门，子类门移到了索引 3。
                # 旧代码在此读 q[b, 2]，一旦掩码变 4 宽，comma10k（symbol=
                # UNKNOWN）会让整个子类统计被跳过，subclass_macro_iou 归零
                # 却看不出异常。符号通道本身**只报告不打分**（裁决 #3）。
                valid = (gt_symbol[b] != IGNORE_INDEX) & (gt_line[b] != IGNORE_INDEX)
                ps = pred_symbol[b] & valid
                gs = (gt_symbol[b] == 1) & valid
                self.sym_inter += int(np.logical_and(ps, gs).sum())
                self.sym_union += int(np.logical_or(ps, gs).sum())
            if bool(q[b, 3] if q.shape[1] >= 4 else q[b, 2]):
                valid = (gt_sub[b] != IGNORE_INDEX) & (gt_line[b] != IGNORE_INDEX)
                for cid in range(1, N_SUBCLASSES):
                    ps = (pred_sub[b] == cid) & valid
                    gs = (gt_sub[b] == cid) & valid
                    self.sub_inter[cid] += int(np.logical_and(ps, gs).sum())
                    self.sub_union[cid] += int(np.logical_or(ps, gs).sum())

    def metrics(self, collapse_guard_enabled: bool = False) -> dict[str, float]:
        road_iou = float(self.road_inter / self.road_union) if self.road_union > 0 else 0.0
        line_iou = float(self.line_inter / self.line_union) if self.line_union > 0 else 0.0
        line_prec = (float(self.line_inter / (self.line_inter + self.line_fp))
                     if (self.line_inter + self.line_fp) > 0 else 0.0)
        sym_iou = (float(self.sym_inter / self.sym_union)
                   if self.sym_union > 0 else 0.0)
        present_subs = [
            float(self.sub_inter[c] / self.sub_union[c])
            for c in range(1, N_SUBCLASSES)
            if self.sub_union[c] > 0
        ]
        sub_macro = float(np.mean(present_subs)) if present_subs else 0.0
        empty_rate = (float(self.empty_pred / self.frames_with_gt_line)
                      if self.frames_with_gt_line else 0.0)
        # 综合选模分：兼顾标线 IoU、抗误检精确率、路面 IoU 与细粒度类别，严防夜间背景虚警
        score = (
            0.48 * line_iou
            + 0.14 * line_prec
            + (0.22 * road_iou if self.road_union > 0 else 0.0)
            + 0.16 * sub_macro
        )
        if collapse_guard_enabled:
            # Stage 8: the linear score alone is maximised by predicting nothing
            # (no false positives -> precision 1.0). The guard multiplies by a
            # geometric mean and hard-zeroes degenerate checkpoints.
            score = collapse_guard(
                {"line_iou": line_iou, "line_precision": line_prec,
                 "road_iou": road_iou if self.road_union > 0 else 0.0,
                 "subclass_macro_iou": sub_macro},
                empty_rate=empty_rate, empty_rate_cap=0.35,
                line_iou_floor=0.01)
        return {
            "road_iou": round(road_iou, 4),
            "line_iou": round(line_iou, 4),
            "line_precision": round(line_prec, 4),
            "subclass_macro_iou": round(sub_macro, 4),
            # 符号通道：**只报告，不进 score**（预注册裁决 #3，无历史基线）。
            # Stage 8 的 score 公式因此逐字不变，跨轮可比。
            "symbol_iou": round(sym_iou, 4),
            "empty_line_rate": round(empty_rate, 4),
            "frames_with_gt_line": self.frames_with_gt_line,
            # 暴露分母：``line_iou == 0.0`` 既可能是"真的一个都没检出"，
            # 也可能是"这个域根本没有标线 GT"（line_union == 0）。两者在
            # 数值上完全相同，但在守卫里必须区别对待——见 _per_domain_guard。
            "line_union_px": int(self.line_union),
            "n_frames": int(self.n_frames),
            "selection_score": round(score, 4),
        }


@torch.no_grad()
def _evaluate_internal_val(
    model: CQRoadNet,
    loaders: list[tuple[str, DataLoader]],
    device: str,
    use_amp: bool,
    collapse_guard_enabled: bool = False,
) -> dict[str, float]:
    model.eval()
    acc = _ValAccumulator()
    for _name, loader in loaders:
        for batch in loader:
            acc.update(model, batch, device, use_amp)
    return acc.metrics(collapse_guard_enabled)


@torch.no_grad()
def _evaluate_per_domain(
    model: CQRoadNet,
    loaders: list[tuple[str, DataLoader]],
    device: str,
    use_amp: bool,
) -> dict[str, dict[str, float]]:
    """把 ``val_xxx_in`` 按 ``xxx`` 拆成**每个域独立**的指标（§12.4.3）。

    为什么要按域拆：全局 line_iou 是各域像素的加权平均，某个域严重退化
    完全可能被另一个域的改善掩盖（V5-HD 正是提高了 comma 更要保住 rlmd）。
    ``--per-domain-val-guard`` 要求"任何域都不许退"，前提就是先能看到
    每个域各自的数。

    loader 名形如 ``val_rlmd_in`` / ``val_real_comma_in`` / ``val_sim_in``。
    **``real_only`` 路径下是 ``val_real_comma_in`` 这种三段式**，四个真实域
    全都以 ``real`` 开头——所以绝不能只取 `parts[1]`，那会把 comma/bdd/rlmd/
    ceymo 合并成一个 ``real`` 域，守卫就完全失效了（smoke 实测
    ``domains[real=0.6350]`` 只有一个条目，正是这个 bug）。

    规则：剥掉前缀 ``val`` 与后缀 ``in``，中间全部保留。识别不了的名字归到
    ``other``，不静默丢弃。
    """
    model.eval()
    buckets: dict[str, _ValAccumulator] = {}
    for name, loader in loaders:
        parts = name.split("_")
        if len(parts) >= 3 and parts[0] == "val" and parts[-1] == "in":
            dom = "_".join(parts[1:-1])
        else:
            dom = "other"
        acc = buckets.setdefault(dom, _ValAccumulator())
        for batch in loader:
            acc.update(model, batch, device, use_amp)
    return {dom: acc.metrics(False) for dom, acc in sorted(buckets.items())}


def _per_domain_guard(
    current: dict[str, dict[str, float]],
    baseline: dict[str, dict[str, float]],
    tolerance: float,
) -> tuple[bool, dict[str, float], dict[str, str]]:
    """任何一个域的 ``line_iou`` 掉超过 ``tolerance`` 就否决（对称，无特权域）。

    只比 ``line_iou``：它承载 0.48 的选模权重，是最能反映"标线检不出"的
    单一指标；``line_precision`` 在零检出时会虚高（Stage 8 的塌陷就是这个
    形状），拿它做守卫反而会奖励退化。

    ``tolerance=0.005`` 是 §12.4.3 的冻结值。

    **没有标线 GT 的域必须显式标 UNKNOWN，且判据是 ``frames_with_gt_line``
    而不是 ``line_union_px``。** 实测（2026-11-24，全量训练 epoch 1 暴露）：

    * ``bdd100k_seg`` val 758 张里 **0 张**有 ``lane == 1``（symbol 也是 0）；
    * 但它的 ``line_union_px`` 是 **9271**，不是 0 —— 因为
      ``line_union = |pred ∪ gt|``，GT 为空时 union 就等于**预测的像素数**。
      拿 ``line_union_px == 0`` 当判据会漏判：BDD 会显示成正常的 ``0.0000``
      基线（第一版就是这么错的，smoke 用 24 张样本时恰好 union=0 才蒙对）；
    * ``ceymo`` 的 ``line_union_px`` 确实是 0，所以两种判据都判得出来。

    正确的门是 ``frames_with_gt_line == 0``：它统计的是"GT 里真的出现标线
    像素的帧数"，与预测无关。没 GT 时它恒为 0。

    这与"UNKNOWN ≠ PASS"的红线直接冲突，所以状态分三档：
    ``ok`` / ``regressed`` / ``unknown(no_line_gt)``。

    返回 ``(是否通过, 各域 Δ, 各域状态)``。Δ 一律原样上报（含负值与 nan）。
    """
    deltas: dict[str, float] = {}
    status: dict[str, str] = {}
    ok = True

    def _has_gt(m: dict) -> bool:
        # 优先用 GT 帧计数（与预测无关）；旧记录没有这个键时退回 union。
        if "frames_with_gt_line" in m:
            return int(m["frames_with_gt_line"] or 0) > 0
        return int(m.get("line_union_px", 0) or 0) > 0

    for dom, base in baseline.items():
        if dom not in current:
            # 基线里有、这一轮没有 -> 该域无法评估，不能当作"没退化"
            ok = False
            deltas[dom] = float("nan")
            status[dom] = "unknown(missing)"
            continue
        if not _has_gt(base) or not _has_gt(current[dom]):
            # 没有标线 GT：line_iou 恒 0，比较它没有意义。既不算通过也不算
            # 退化，如实标 UNKNOWN，不让它把整体 OK 混成"已验证"。
            deltas[dom] = float("nan")
            status[dom] = "unknown(no_line_gt)"
            continue
        d = float(current[dom]["line_iou"]) - float(base["line_iou"])
        deltas[dom] = round(d, 4)
        if d < -abs(tolerance):
            ok = False
            status[dom] = "regressed"
        else:
            status[dom] = "ok"
    return ok, deltas, status


def _build_fast_cache_datasets(
    cache_root: Path,
    mode: str,
    train_h: int,
    train_w: int,
    seed: int,
    aug: CrossDomainAugmentor,
    group_split: bool,
    compliant_only: bool,
    val_workers: int,
    max_samples: int = 0,
    domain_quotas: dict[str, float] | None = None,
    comma_symbol_negatives: bool = False,
) -> tuple[MultiDomainDataset, list[tuple[str, DataLoader]], dict[str, float]]:
    """用 ``scripts/prepare_fast_cache.py`` 产出的 npz 构建训练池。

    与在线路径的差别只在"读"：不再解码 jpg/png，直接读 npz。切分逻辑、
    域配额、资格凭证都必须与在线路径**逐字一致**，否则缓存臂与在线臂不可比。

    资格凭证这里刻意抄成字面量而不是从在线数据集里取：在线数据集的 qual
    是 ``__getitem__`` 里构造的，拿不到；写死在同一处并附上对应的行号，
    任何一边改动都会在对照测试里立刻暴露。
    """
    from road_perception.datasets import FastCacheDataset

    # 每个域的可信通道，与在线数据集逐项对齐：
    #   rlmd     datasets.py:435  road=UNKNOWN  line/sub/symbol=MEASURED
    #   bdd100k  datasets.py:528  全 MEASURED（symbol 作为路面外硬负样本，裁决 #5）
    #   comma10k datasets.py:606  sub/symbol=UNKNOWN（裁决 #4）
    #   ceymo    V4：只有符号标注——road/lane 全 255，故两者 UNKNOWN；
    #            symbol/sub 是全帧标注，MEASURED。
    QUAL = {
        "rlmd": SampleQualification(
            road=STATUS_UNKNOWN, line=STATUS_MEASURED,
            subclass=STATUS_MEASURED, symbol=STATUS_MEASURED,
            domain="real_rlmd"),
        "bdd100k_seg": SampleQualification(
            road=STATUS_MEASURED, line=STATUS_MEASURED,
            subclass=STATUS_MEASURED, symbol=STATUS_MEASURED,
            domain="real_bdd100k"),
        "comma10k": SampleQualification(
            road=STATUS_MEASURED, line=STATUS_MEASURED,
            subclass=STATUS_UNKNOWN, symbol=STATUS_UNKNOWN,
            domain="real_comma10k"),
        # 关键：line=UNKNOWN 而不是 MEASURED。CeyMo 未标纵向线，若声明
        # MEASURED，路面上未标注的纵向线会被当成"确定没有标线"的负例，
        # 直接打压 line_head——而那是这一轮唯一还在涨的头。
        "ceymo": SampleQualification(
            road=STATUS_UNKNOWN, line=STATUS_UNKNOWN,
            subclass=STATUS_MEASURED, symbol=STATUS_MEASURED,
            domain="real_ceymo"),
    }
    DOMAIN_TAG = {
        "rlmd": "real_rlmd", "bdd100k_seg": "real_bdd",
        "comma10k": "real_comma", "ceymo": "real_ceymo",
    }
    SPLITTER = {"comma10k": comma_split, "bdd100k_seg": bdd_split}

    def _val_loader(ds) -> DataLoader:
        return DataLoader(
            ds, batch_size=8, shuffle=False,
            num_workers=val_workers, pin_memory=False,
            persistent_workers=False,
        )

    def _split(ds_all, ds_val, domain: str, samples):
        """与在线路径同一个切分：group_split 用组约束，否则取末尾 12%。

        ``samples`` 必须由调用方传进来：``--fast-cache-max`` 会把 ``ds_all``
        包成 ``torch.utils.data.Subset``，而 Subset 上没有 ``samples`` 属性，
        在里面 ``getattr(..., [])`` 恒为空——于是每个域都被判成"样本不足"
        而跳过，最后抛 ``没有任何可用域``。这条自检路径曾经 100% 走不通。
        """
        n = len(samples)
        if n < 16:
            return None
        if group_split and domain in SPLITTER:
            stems = [s[0] for s in samples]
            tr, va = SPLITTER[domain](stems, val_frac=0.12, seed=seed)
            idx = {s: i for i, s in enumerate(stems)}
            return (torch.utils.data.Subset(ds_all, [idx[s] for s in tr]),
                    torch.utils.data.Subset(ds_val, [idx[s] for s in va]))
        n_v = max(8, int(round(0.12 * n)))
        return (torch.utils.data.Subset(ds_all, list(range(0, n - n_v))),
                torch.utils.data.Subset(ds_val, list(range(n - n_v, n))))

    train_parts: list[tuple[str, torch.utils.data.Dataset]] = []
    val_loaders: list[tuple[str, DataLoader]] = []
    quotas: dict[str, float] = {}

    domains: list[str] = []
    if mode in ("real_only", "joint_cq"):
        if compliant_only:
            print("[cache] compliant-only: RLMD not instantiated", flush=True)
        else:
            domains.append("rlmd")
        domains += ["comma10k", "bdd100k_seg"]
        # V4：CeyMo 只在缓存里存在时才加入。它是可选域——没有它也能训，
        # 但有了它才有箭头/斑马线监督，判据 7/8 才可能达成。
        # 判据是"缓存目录确实有 npz"，不是"目录存在"：空目录会让下面的
        # 缺域检查抛出 FileNotFoundError，把一次可选缺失变成硬失败。
        ceymo_root = cache_root / "ceymo"
        if ceymo_root.is_dir() and any(ceymo_root.glob("*/")):
            domains.append("ceymo")
        else:
            print("[cache] ceymo: 缓存里没有该域，跳过（symbol 监督将缺席）",
                  flush=True)

    for domain in domains:
        split_root = cache_root / domain
        if not any(split_root.glob("*/")) and not any(split_root.glob("*.npz")):
            # 缺域直接报错而不是静默跳过：少一个域会悄悄改变域配额比例，
            # 结果不可与在线臂相比。
            raise FileNotFoundError(
                f"快速缓存缺少域 {domain!r}: {split_root} 下没有 npz")
        qual = QUAL[domain]
        # V3c：只对 comma10k 域开启确定性符号负样本；其它域保持原资格。
        # 传的是 bool 而不是掩码，真正的构造在 FastCacheDataset.__getitem__ 里，
        # 因为那里才有增强后的 (road, line)，在原始分辨率上算会与增强后的几何错位。
        domain_symbol_negs = bool(comma_symbol_negatives and domain == "comma10k")
        try:
            ds_all = FastCacheDataset(split_root, "train", qual=qual,
                                      augmentor=aug, out_h=train_h, out_w=train_w,
                                      seed=seed,
                                      comma_symbol_negatives=domain_symbol_negs)
            ds_val = FastCacheDataset(split_root, "train", qual=qual,
                                      augmentor=None, out_h=train_h, out_w=train_w,
                                      seed=seed,
                                      comma_symbol_negatives=domain_symbol_negs)
        except FileNotFoundError:
            if mode == "joint_cq" and domain == "rlmd":
                print(f"[cache] {domain}: no train split, skipped", flush=True)
                continue
            raise
        samples = list(getattr(ds_all, "samples", []))
        if max_samples:
            keep = min(int(max_samples), len(ds_all))
            ds_all = torch.utils.data.Subset(ds_all, list(range(keep)))
            ds_val = torch.utils.data.Subset(ds_val, list(range(keep)))
            samples = samples[:keep]
        pair = _split(ds_all, ds_val, domain, samples)
        if pair is None:
            print(f"[cache] {domain}: only {len(samples)} samples, skipped "
                  f"(need >= 16 to split train/val)", flush=True)
            continue
        tr, va = pair
        tag = DOMAIN_TAG[domain]
        train_parts.append((tag, tr))
        val_loaders.append((f"val_{tag}_in", _val_loader(va)))
        print(f"[cache] {domain}: train={len(tr)} val={len(va)}", flush=True)

    if not train_parts:
        raise RuntimeError(f"快速缓存里没有任何可用域: {cache_root}")

    quotas = _resolve_domain_quotas(
        mode, compliant_only, domain_quotas, {tag for tag, _ds in train_parts},
        known_tags=set(DOMAIN_TAG.values()))
    print(f"[cache] quotas={quotas}", flush=True)
    return MultiDomainDataset(train_parts), val_loaders, quotas


def _resolve_domain_quotas(
    mode: str,
    compliant_only: bool,
    domain_quotas: dict[str, float] | None,
    present: set[str],
    known_tags: set[str] | None = None,
) -> dict[str, float]:
    """按 mode 取默认配额，再用显式覆盖，最后裁剪到实际存在的域并归一化。

    抽成纯函数只为一件事：让"这轮到底用了什么配额"可被直接断言。
    在它是内联代码的时候，唯一能验证它的方式是跑完整条训练启动路径。
    """
    known = known_tags if known_tags is not None else {
        "real_rlmd", "real_comma", "real_bdd", "real_ceymo"}
    quotas: dict[str, float] = {}
    if mode == "joint_cq":
        quotas.update({"real_rlmd": 0.38, "real_comma": 0.24, "real_bdd": 0.16})
    elif mode == "real_only":
        quotas.update({"real_rlmd": 0.48, "real_comma": 0.30, "real_bdd": 0.22})
    if compliant_only:
        # 阶段 8 的 compliant 配额。必须放在覆盖**之前**：compliant_only 的语义
        # 只是"不许用 RLMD"，它不该顺手把另外两域的比例也钉死；否则显式覆盖
        # 给了 0.5/0.5 也会被这里悄悄改回 0.65/0.35。
        quotas.update({"real_comma": 0.65, "real_bdd": 0.35, "real_rlmd": 0.0})
    if domain_quotas:
        # 显式配额覆盖上面按 mode 写死的默认值（CN-Road-V2 用 0.45/0.35/0.20）。
        unknown = {k for k in domain_quotas if k not in known}
        if unknown:
            raise ValueError(
                f"--domain-quotas 里有未知域 {sorted(unknown)}；"
                f"可用域: {sorted(known)}")
        quotas.update({k: float(v) for k, v in domain_quotas.items()})
    if compliant_only:
        # 许可硬约束放在最后，无论覆盖写了什么都不能把 RLMD 加回来。
        if float(quotas.get("real_rlmd", 0.0)) > 0.0:
            raise ValueError(
                "compliant_only 与 real_rlmd > 0 同时给出：RLMD 没有权利人许可，"
                "可发布模型不得使用它")
        quotas["real_rlmd"] = 0.0
    # 只保留实际存在的域，并归一化，避免缺失域把配额算错。
    quotas = {k: v for k, v in quotas.items() if k in present}
    total = sum(quotas.values())
    if total <= 0:
        raise RuntimeError(f"域配额为空: present={present}")
    return {k: v / total for k, v in quotas.items()}


def build_datasets_for_mode(
    mode: str,
    real_root: Path,
    folds_json: Path,
    beamng_fold: str,
    train_h: int,
    train_w: int,
    seed: int,
    whiten_p: float = 0.0,
    group_split: bool = False,
    compliant_only: bool = False,
    cache_in_ram: bool = True,
    num_workers: int = 0,
    fast_cache: Path | None = None,
    fast_cache_max: int = 0,
    colored_pavement_p: float = 0.0,
    portrait_p: float = 0.0,
    yellow_paint_p: float = 0.0,
    domain_quotas: dict[str, float] | None = None,
    comma_symbol_negatives: bool = False,
    lowconfidence_appearance_p: float = 0.0,
    lowconfidence_seed: int | None = None,
) -> tuple[MultiDomainDataset, list[tuple[str, DataLoader]], dict[str, float]]:
    """Build the training pool and internal validation loaders.

    ``group_split``  (Stage 8): replace the historical "last 12%" split with the
    group-aware stratified split from ``road_perception.splits`` so a comma clip
    or a BDD scene prefix can never straddle train/validation. Default False
    keeps every historical arm bit-identical.

    ``compliant_only`` (Stage 8): drop the RLMD arm entirely. RLMD has no
    rights-holder licence instrument (its MIT tag is a redistributor claim), so a
    publishable model must not be trained on it. RLMD is then evaluation-only.

    ``cache_in_ram`` / ``num_workers`` (Stage 8 I/O): on Windows the DataLoader
    uses ``spawn``, and every worker process gets its own copy of the dataset
    object -- including its ``_cache`` dict. Six workers therefore keep six
    independent multi-GB caches and the machine OOMs. ``cache_in_ram=False``
    leaves the on-disk decode path (and the ``cache_max_side`` downscale) exactly
    as it was and only stops the per-process dict from being populated; the
    workers then pay the decode cost in parallel instead of the main process
    paying it serially.
    """
    aug = CrossDomainAugmentor(
        out_h=train_h, out_w=train_w, whiten_p=whiten_p,
        # CN-Road-V1 中国场景增强：彩色铺装（翠绿/砖红/浅蓝）与 9:16 竖屏裁窗。
        # 两者默认 0.0，历史臂逐位不变；只有显式传参才生效。
        colored_pavement_p=colored_pavement_p,
        portrait_9x16_p=portrait_p,
        # CN-Road-V4 夜间黄线干预：白漆 -> 国标暖黄漆。默认 0.0，历史臂不变。
        yellow_p_paint=yellow_paint_p,
        # CN-Road-V5-HD 桥洞低曝光外观（§12.4.1）。默认 0.0，历史臂逐位不变。
        # 独立 seed 由调用方给（V5-HD 冻结 43），保证两臂配对的增强流一致。
        lowconfidence_appearance_p=lowconfidence_appearance_p,
        lowconfidence_seed=lowconfidence_seed,
    )
    train_parts: list[tuple[str, torch.utils.data.Dataset]] = []
    val_loaders: list[tuple[str, DataLoader]] = []
    quotas: dict[str, float] = {}
    val_workers = min(4, num_workers)

    if fast_cache is not None:
        return _build_fast_cache_datasets(
            fast_cache, mode, train_h, train_w, seed, aug, group_split,
            compliant_only, val_workers, max_samples=fast_cache_max,
            domain_quotas=domain_quotas,
            comma_symbol_negatives=comma_symbol_negatives,
        )

    def _val_loader(ds) -> DataLoader:
        """Internal-validation loader.

        The 1,080-frame internal validation set is re-read every epoch; at
        ``num_workers=0`` that was the hidden half of the per-epoch cost. Batch
        size stays 8 and shuffle stays False so the metric values are unchanged
        -- only the reading is parallel.

        ``persistent_workers`` is deliberately NOT enabled anywhere: on Windows
        the loader uses ``spawn``, and the resident children would never see the
        main process's ``multi_ds.set_epoch(epoch)``. Every epoch would then
        augment with ``epoch=0`` and the 30 epochs would be the same 30 passes.
        """
        return DataLoader(
            ds, batch_size=8, shuffle=False,
            num_workers=val_workers, pin_memory=False,
            persistent_workers=False,
        )

    if mode in ("real_only", "joint_cq"):
        if compliant_only:
            # Do not even construct the RLMD datasets: under spawn each worker
            # would copy the sample list and pay the directory scan for an arm
            # that is excluded from both training and validation.
            print("[data] compliant-only: RLMD not instantiated", flush=True)
        else:
            rlmd_all = RLMDDataset(
                real_root / "rlmd", "train", out_h=train_h, out_w=train_w,
                augmentor=aug, seed=seed, cache_max_side=768,
                cache_in_ram=cache_in_ram,
            )
            rlmd_val_in = RLMDDataset(
                real_root / "rlmd", "train", out_h=train_h, out_w=train_w,
                augmentor=None, seed=seed, cache_max_side=768,
                cache_in_ram=cache_in_ram,
            )
            # 严格只从 RLMD train 内部切最后 12% 作训练期选模验证，绝不偷看 RLMD val 留出测试集！
            n_r = len(rlmd_all)
            n_rv = max(8, int(round(0.12 * n_r)))
            rlmd_tr = torch.utils.data.Subset(rlmd_all, list(range(0, n_r - n_rv)))
            rlmd_va = torch.utils.data.Subset(rlmd_val_in, list(range(n_r - n_rv, n_r)))
            train_parts.append(("real_rlmd", rlmd_tr))
            val_loaders.append(("val_rlmd_in", _val_loader(rlmd_va)))
            quotas["real_rlmd"] = 0.38 if mode == "joint_cq" else 0.48

        comma_dir = real_root / "comma10k"
        if (comma_dir / "images" / "train").is_dir():
            cm_all = Comma10KDataset(
                comma_dir, "train", out_h=train_h, out_w=train_w,
                augmentor=aug, seed=seed, cache_max_side=768,
                cache_in_ram=cache_in_ram,
            )
            cm_val_in = Comma10KDataset(
                comma_dir, "train", out_h=train_h, out_w=train_w,
                augmentor=None, seed=seed, cache_max_side=768,
                cache_in_ram=cache_in_ram,
            )
            if len(cm_all) >= 16:
                n_c = len(cm_all)
                if group_split:
                    stems = [s for s, _i, _l in cm_all.samples]
                    tr_stems, va_stems = comma_split(stems, val_frac=0.12, seed=seed)
                    index = {s: i for i, s in enumerate(stems)}
                    cm_tr = torch.utils.data.Subset(
                        cm_all, [index[s] for s in tr_stems])
                    cm_va = torch.utils.data.Subset(
                        cm_val_in, [index[s] for s in va_stems])
                    print(f"[split] comma group-aware: train={len(tr_stems)} "
                          f"val={len(va_stems)}", flush=True)
                else:
                    n_cv = max(8, int(round(0.12 * n_c)))
                    cm_tr = torch.utils.data.Subset(cm_all, list(range(0, n_c - n_cv)))
                    cm_va = torch.utils.data.Subset(cm_val_in, list(range(n_c - n_cv, n_c)))
                train_parts.append(("real_comma", cm_tr))
                val_loaders.append(("val_comma_in", _val_loader(cm_va)))
                quotas["real_comma"] = 0.24 if mode == "joint_cq" else 0.30

        bdd_all = BDD100KSegDataset(
            real_root / "bdd100k_seg", "train", out_h=train_h, out_w=train_w,
            augmentor=aug, seed=seed, cache_max_side=768,
            cache_in_ram=cache_in_ram,
        )
        bdd_val_in = BDD100KSegDataset(
            real_root / "bdd100k_seg", "train", out_h=train_h, out_w=train_w,
            augmentor=None, seed=seed, cache_max_side=768,
            cache_in_ram=cache_in_ram,
        )
        n_b = len(bdd_all)
        if group_split:
            stems_b = [s for s, _i, _l in bdd_all.samples]
            tr_b, va_b = bdd_split(stems_b, val_frac=0.12, seed=seed)
            ib = {s: i for i, s in enumerate(stems_b)}
            bdd_tr = torch.utils.data.Subset(bdd_all, [ib[s] for s in tr_b])
            bdd_va = torch.utils.data.Subset(bdd_val_in, [ib[s] for s in va_b])
            print(f"[split] bdd group-aware: train={len(tr_b)} val={len(va_b)}",
                  flush=True)
        else:
            n_bv = max(8, int(round(0.12 * n_b)))
            bdd_tr = torch.utils.data.Subset(bdd_all, list(range(0, n_b - n_bv)))
            bdd_va = torch.utils.data.Subset(bdd_val_in, list(range(n_b - n_bv, n_b)))
        train_parts.append(("real_bdd", bdd_tr))
        val_loaders.append(("val_bdd_in", _val_loader(bdd_va)))
        quotas["real_bdd"] = 0.16 if mode == "joint_cq" else 0.22

    if mode in ("sim_only", "joint_cq"):
        sim_runs = _load_beamng_fold_runs(folds_json, beamng_fold)
        tr_dirs, va_dirs = stratified_beamng_split(sim_runs, val_frac=0.18, seed=seed)
        sim_tr = BeamNGSegDataset(tr_dirs, out_h=train_h, out_w=train_w, augmentor=aug, seed=seed)
        sim_va = BeamNGSegDataset(va_dirs, out_h=train_h, out_w=train_w, augmentor=None, seed=seed)
        train_parts.append(("sim_beamng", sim_tr))
        val_loaders.append(("val_sim_in", _val_loader(sim_va)))
        quotas["sim_beamng"] = 0.22 if mode == "joint_cq" else 1.0

    if compliant_only:
        # Stage 8 freezes 0.65 comma / 0.35 BDD: comma is the only source of
        # line POSITIVES, so the historical 0.30/0.22 (which favoured RLMD's
        # 0.48) would starve the very signal this arm exists to learn. The
        # historical ratios are deliberately NOT reused here.
        quotas["real_comma"] = 0.65
        quotas["real_bdd"] = 0.35
        quotas["real_rlmd"] = 0.0
        print(f"[quota] compliant-only realfull: {quotas}", flush=True)

    multi_ds = MultiDomainDataset(train_parts)
    return multi_ds, val_loaders, quotas


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("sim_only", "real_only", "joint_cq"), required=True)
    ap.add_argument("--backbone", choices=SUPPORTED_BACKBONES, default="segformer_b2")
    ap.add_argument("--fpn-channels", type=int, default=128)
    ap.add_argument("--real-root", default=str(ROOT / "data" / "real_datasets"))
    ap.add_argument("--folds-json", default=r"I:\projects\tmp_stage3p\out_final71_groups.json")
    ap.add_argument("--beamng-fold", default="C")
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--steps-per-epoch", type=int, default=75)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--train-h", type=int, default=448)
    ap.add_argument("--train-w", type=int, default=448)
    ap.add_argument("--infer-long-side", type=int, default=None)
    ap.add_argument("--teacher-ckpt", default=None, help="可选冻结教师模型权重（开启师生跨模态知识蒸馏）")
    ap.add_argument("--no-pretrained", action="store_true",
                    help="骨干从零训练（预训练对照臂；默认保持 Cityscapes 预训练）")
    ap.add_argument("--stage6-source", choices=("scratch", "imagenet", "cityscapes"), default=None)
    ap.add_argument("--stage6-weight", default=None, help="阶段6固定来源本地 PyTorch 权重文件")
    ap.add_argument(
        "--init-imagenet-weight", default=None,
        help="从 ImageNet MiT-B2 权重初始化编码器，但**不**走 Stage 6/8 白名单"
             "（预注册 D1-b）。与 --stage6-source 互斥。")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--whiten-p", type=float, default=0.0,
                    help="阶段7颜色干预：以该概率把黄漆渲染为白漆（0=关闭，默认）")
    ap.add_argument("--colored-pavement-p", type=float, default=0.0,
                    help="CN-Road-V1：以该概率把铺装路面染成中国本土彩色铺装"
                         "（翠绿/砖红/浅蓝），标线像素不动。0=关闭（默认）")
    ap.add_argument("--portrait-p", type=float, default=0.0,
                    help="CN-Road-V1：以该概率把横图裁成 9:16 竖屏构图。"
                         "竖图本身是恒等变换；0=关闭（默认）")
    ap.add_argument("--yellow-paint-p", type=float, default=0.0,
                    help="CN-Road-V4：以该概率把白漆染成国标暖黄漆（R232/G178/B56），"
                         "并同步把 sub 的白实->黄实、白虚->黄虚。只处理 line==1 的"
                         "核心及其 3px 抗锯齿过渡带，IGNORE_INDEX=255 绝不污染。"
                         "0=关闭（默认），V4 拟用 0.25")
    ap.add_argument("--comma-symbol-negatives", action="store_true",
                    help="V3c/V4：给 comma10k 的 symbol_head 补确定性负样本。"
                         "V4 起掩码收窄为**仅 road==0**（背景/树/建筑/天空/灯杆/"
                         "车辆/自车车头）；road==1 全部保持 IGNORE_INDEX（含纵向"
                         "标线——V3c 把 line==1 也算负样本，实测打掉了 RLMD 的 "
                         "arrow_or_symbol 0.1598->0.0803）。默认关闭")
    ap.add_argument("--lowconf-appearance-p", type=float, default=0.0,
                    help="CN-Road-V5-HD：以该概率施加'中低均值 + 高 p99 局部反光 "
                         "+ 高饱和'的桥洞低曝光外观（§12.4.1）。只改路面可涂区，"
                         "标线像素逐字节不变。0=关闭（默认），V5-HD 拟用 0.35")
    ap.add_argument("--lowconf-appearance-seed", type=int, default=None,
                    help="上一条增强的独立 RNG seed（V5-HD 冻结 43）。"
                         "不给则从主 rng 状态只读派生，基线臂不受影响")
    ap.add_argument("--init-full-ckpt", default=None,
                    help="§12.4.2：从完整 checkpoint 严格加载**整个模型**权重"
                         "（含 FPN 与三个任务头）做精调。键/形状必须完全一致，"
                         "任何不匹配都是硬错误，绝不部分加载。与 --stage6-* 互斥")
    ap.add_argument("--group-split", action="store_true",
                    help="阶段8：真实域内部验证改用组约束分层切分（同一 clip / "
                         "同一 BDD 前缀绝不跨训练/验证）。默认关闭，保持历史臂不变")
    ap.add_argument("--compliant-only", action="store_true",
                    help="阶段8：训练池剔除 RLMD（无权利人许可文书）。"
                         "RLMD 随后仅作零样本评测")
    ap.add_argument("--collapse-guard", action="store_true",
                    help="阶段8：选模分乘几何均值并硬零化退化 checkpoint"
                         "（防止'什么都不预测'拿满精确率的塌陷）")
    ap.add_argument("--grad-accum", type=int, default=1,
                    help="累积 N 个微批再做一次优化步（等效 batch = batch*N）")
    ap.add_argument("--freeze-bn", action="store_true",
                    help="训练时把所有 BatchNorm2d 置 eval() 锁住 running stats"
                         "（微批精调必开；只冻 BN，Dropout 仍活跃）")
    ap.add_argument("--per-domain-val-guard", action="store_true",
                    help="§12.4.3：按域（sim/comma/bdd/rlmd）各自跟踪 line_iou，"
                         "任何域相对基线退化超过 --per-domain-val-tolerance 就"
                         "否决该 checkpoint 选为 best")
    ap.add_argument("--per-domain-val-tolerance", type=float, default=0.005,
                    help="上一条的容忍度，默认 0.005（§12.4.3 冻结值）")
    ap.add_argument("--num-workers", type=int, default=0,
                    help="DataLoader 工作进程数（默认 0，保持历史臂逐位一致）")
    ap.add_argument("--no-ram-cache", action="store_true",
                    help="阶段8 I/O：不在各进程内驻留样本缓存。Windows spawn 下 "
                         "N 个 worker 各持一份缓存，6 worker × 数 GB 会直接 OOM")
    ap.add_argument("--fast-cache", default=None,
                    help="用 scripts/prepare_fast_cache.py 产出的 npz 缓存训练"
                         "（跳过图像解码）。切分/配额/资格凭证与在线路径一致")
    ap.add_argument("--fast-cache-max", type=int, default=0,
                    help="每个域只取前 N 个样本（0=全量）。仅用于接线自检")
    ap.add_argument("--domain-quotas", default=None,
                    help="覆盖快速缓存的域配额，格式 real_comma=0.45,real_bdd=0.35,"
                         "real_rlmd=0.20（不传则用按 mode 写死的默认值）。只对 "
                         "--fast-cache 生效；compliant_only 下 real_rlmd>0 会被拒绝")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.num_workers < 0:
        ap.error("--num-workers must be >= 0")

    domain_quotas: dict[str, float] | None = None
    if args.domain_quotas:
        if not args.fast_cache:
            ap.error("--domain-quotas 只对 --fast-cache 生效")
        domain_quotas = {}
        for chunk in args.domain_quotas.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            if "=" not in chunk:
                ap.error(f"--domain-quotas 项格式应为 name=value, 收到 {chunk!r}")
            name, _, raw = chunk.partition("=")
            try:
                domain_quotas[name.strip()] = float(raw)
            except ValueError:
                ap.error(f"--domain-quotas 数值无法解析: {chunk!r}")
        if any(v < 0 for v in domain_quotas.values()):
            ap.error("--domain-quotas 不能为负数")
        if sum(domain_quotas.values()) <= 0:
            ap.error("--domain-quotas 之和必须 > 0")

    stage6 = args.stage6_source is not None
    if args.stage6_weight and not stage6:
        ap.error("--stage6-weight requires --stage6-source")
    if args.init_imagenet_weight and stage6:
        # 两条初始化路径互斥：同时给出等于让调用者以为两者叠加，实际只会生效一个。
        ap.error("--init-imagenet-weight 与 --stage6-source 互斥")
    if stage6:
        # Two distinct preregistered configurations may use a pinned init:
        #   * Stage 6 (frozen): sim_only, Fold C, 20x50 -- the historical 15 arms.
        #   * Stage 8 (frozen): real_only, compliant pool, 30x200, 3 seeds.
        # Everything else is rejected, so this gate keeps protecting the
        # historical arms instead of being loosened to make Stage 8 fit.
        stage8_config = (args.mode, args.backbone, args.epochs, args.steps_per_epoch,
                         args.batch, args.lr, args.train_h, args.train_w,
                         args.fpn_channels) == (
                             "real_only", "segformer_b2", 30, 200, 8, 3.5e-4,
                             448, 448, 128)
        if stage8_config:
            if args.seed not in (42, 43, 44) or args.teacher_ckpt or args.no_pretrained:
                ap.error("stage8 requires seeds 42-44 and no distillation")
            if not (args.group_split and args.compliant_only and args.collapse_guard):
                ap.error("stage8 requires --group-split --compliant-only --collapse-guard")
        elif (args.mode, args.backbone, args.beamng_fold, args.epochs, args.steps_per_epoch,
              args.batch, args.lr, args.train_h, args.train_w, args.fpn_channels) != (
                "sim_only", "segformer_b2", "C", 20, 50, 8, 3.5e-4, 448, 448, 128):
            ap.error("stage6 requires the preregistered training configuration")
        elif args.seed not in (42, 43, 44, 45, 46):
            ap.error("invalid stage6 seed or incompatible option")
        if args.teacher_ckpt or args.no_pretrained:
            ap.error("stage6/stage8 forbid distillation and --no-pretrained")
        if (args.stage6_source == "scratch") != (args.stage6_weight is None):
            ap.error("scratch forbids weights; pretrained sources require a local weight")

    _seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=not stage6)

    multi_ds, val_loaders, quotas = build_datasets_for_mode(
        args.mode,
        Path(args.real_root),
        Path(args.folds_json),
        args.beamng_fold,
        args.train_h,
        args.train_w,
        args.seed,
        whiten_p=args.whiten_p,
        group_split=args.group_split,
        compliant_only=args.compliant_only,
        cache_in_ram=not args.no_ram_cache,
        num_workers=args.num_workers,
        fast_cache=Path(args.fast_cache) if args.fast_cache else None,
        fast_cache_max=args.fast_cache_max,
        colored_pavement_p=args.colored_pavement_p,
        portrait_p=args.portrait_p,
        yellow_paint_p=args.yellow_paint_p,
        domain_quotas=domain_quotas,
        comma_symbol_negatives=args.comma_symbol_negatives,
        lowconfidence_appearance_p=args.lowconf_appearance_p,
        lowconfidence_seed=args.lowconf_appearance_seed,
    )
    sampler = DomainQuotaBatchSampler(
        multi_ds,
        batch_size=args.batch,
        steps_per_epoch=args.steps_per_epoch,
        quotas=quotas,
        seed=args.seed,
    )
    # `persistent_workers` stays False on purpose: under Windows `spawn` the
    # resident workers hold their own copy of `multi_ds`, so the main process's
    # per-epoch `multi_ds.set_epoch(epoch)` never reaches them. With it enabled
    # all 30 epochs would silently reuse epoch=0's augmentation. Re-spawning each
    # epoch costs a few seconds and guarantees every augmentation is distinct.
    train_loader = DataLoader(
        multi_ds, batch_sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=use_amp,
        persistent_workers=False,
        prefetch_factor=(2 if args.num_workers > 0 else None),
    )
    if args.num_workers > 0:
        print(f"[io] num_workers={args.num_workers} "
              f"ram_cache={not args.no_ram_cache} prefetch=2", flush=True)

    # 预注册 D1-b：--init-imagenet-weight 复用 Stage 6 的"冻结配置 + 严格加载"
    # 路径，但**不**设 stage6=True，所以 Stage 6/8 的参数白名单不受影响。
    imagenet_init = args.init_imagenet_weight is not None
    pinned_init = stage6 or imagenet_init
    model = CQRoadNet(
        backbone=args.backbone,
        fpn_channels=args.fpn_channels,
        pretrained=False if pinned_init else not args.no_pretrained,
        segformer_config=_stage6_config() if pinned_init else None,
    )
    provenance = None
    if pinned_init:
        import transformers
        non_mit = {k: v for k, v in model.state_dict().items() if not k.startswith("encoder.mit.")}
        init_hash = _tensor_hash(non_mit)
        init_source = "imagenet" if imagenet_init else args.stage6_source
        init_weight = (Path(args.init_imagenet_weight) if imagenet_init
                       else (Path(args.stage6_weight) if args.stage6_weight else None))
        try:
            load_report = _stage6_load(model, init_source, init_weight)
        except Exception as exc:
            with (out_dir / "stage6_load_failure.json").open("x", encoding="utf-8") as f:
                json.dump({"source": init_source, "arguments": vars(args),
                           "error": str(exc)}, f, ensure_ascii=False, indent=2)
            raise
        train_ds = multi_ds.entries[0][1]
        val_ds = val_loaders[0][1].dataset

        def _ds_rows(ds):
            """(source_path, stem) per sample for any wrapper.

            `samples` tuples are `(stem, image_path, label_path)` in every real
            dataset here, but a dataset added later could differ, so the path is
            found by looking for the first Path-like element rather than
            assuming index 1. A Subset is resolved through its own indices --
            peeling it and returning every sample would report the whole pool
            as both train and val (measured once: 2400/2400 on a 2110/290 split).
            """
            subset_idx = None
            while hasattr(ds, "dataset") and not hasattr(ds, "items"):
                if hasattr(ds, "indices"):
                    subset_idx = (list(ds.indices) if subset_idx is None
                                  else [list(ds.indices)[i] for i in subset_idx])
                ds = ds.dataset
            items = getattr(ds, "items", None)
            if items is None:
                items = getattr(ds, "samples", None)
            if items is None:
                raise AttributeError(
                    f"cannot enumerate samples for provenance: {type(ds).__name__}")
            rows = list(items)
            if subset_idx is not None:
                rows = [rows[i] for i in subset_idx]
            out = []
            for row in rows:
                stem = None
                path = None
                for field in row:
                    if isinstance(field, str) and stem is None:
                        stem = field
                    elif isinstance(field, (str, Path)) and Path(str(field)).suffix:
                        path = Path(str(field))
                        break
                if path is None:
                    raise AttributeError(
                        f"no path-like field in sample tuple: {row!r}")
                out.append((path, stem))
            return out

        split = {}
        for name, ds in (("train", train_ds), ("val", val_ds)):
            rows = _ds_rows(ds)
            split[name] = {
                "runs": sorted({str(p.parent.resolve()) for p, _s in rows}),
                "frames": [str(p.resolve()) for p, _s in rows],
                "stems": [s for _p, s in rows],
                "count": len(rows),
            }
        provenance = {
            "source": load_report, "segformer_config": model.encoder.mit.config.to_dict(),
            "non_mit_initial_sha256": init_hash, "mit_initial_sha256": _tensor_hash(model.encoder.mit.state_dict()),
            "split": split, "arguments": vars(args), "command": sys.argv,
            # ``real_only`` 从不读这个文件（只有 sim_only/joint_cq 会在
            # build_datasets_for_mode 里解析它），而默认值指向的
            # tmp_stage3p/ 已被删除。无条件下调用 _sha256_file 会让
            # real_only + imagenet 初始化在写 provenance 时崩掉——那不是
            # 任何真实的严格性要求，只是把一个"用不到的输入"记进哈希。
            # 仍然只在文件确实缺失时记 None：文件在就照旧哈希，sim 模式
            # 因为更早就会因缺文件失败，走不到这里。
            "folds_sha256": (_sha256_file(Path(args.folds_json))
                             if Path(args.folds_json).is_file() else None),
            "code_sha256": {str(p.relative_to(ROOT)): _sha256_file(p) for p in
                            (Path(__file__).resolve(), ROOT / "road_perception" / "model.py",
                             ROOT / "road_perception" / "datasets.py", ROOT / "road_perception" / "augmentations.py",
                             ROOT / "road_perception" / "losses.py")},
            "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                            "transformers": transformers.__version__, "numpy": np.__version__, "device": device},
            "training_rng_reset_seed": args.seed,
        }
        with (out_dir / "stage6_provenance.json").open("x", encoding="utf-8") as f:
            json.dump(provenance, f, ensure_ascii=False, indent=2)
        _seed_everything(args.seed)

    # §12.4.2 --init-full-ckpt：在**任何** 预训练/阶段6 路径之后施加，且必须
    # 在 model.to(device) 之前（CPU 上加载，避免多占一份显存）。
    #
    # 与 --stage6-source 互斥：stage6 是"只换 encoder、其余随机初始化"，
    # 这里是"整模型精调"，两条路径同时给会把谁覆盖谁变成隐式行为。
    init_full_report = None
    if args.init_full_ckpt:
        if pinned_init:
            ap.error("--init-full-ckpt 与 --stage6-source/--init-imagenet-weight 互斥")
        try:
            init_full_report = _init_full_ckpt_load(model, Path(args.init_full_ckpt))
        except BaseException as exc:
            # 失败证据必须留痕（红线）：否则事后只能看到"训练没启动"，
            # 不知道是键不匹配、形状不符还是文件不存在。
            with (out_dir / "init_full_ckpt_failure.json").open("x",
                                                               encoding="utf-8") as f:
                json.dump({"ckpt": args.init_full_ckpt,
                           "arguments": vars(args),
                           "error_type": type(exc).__name__,
                           "error": str(exc)}, f, ensure_ascii=False, indent=2)
            raise
        print(f"[init-full] 严格加载 {init_full_report['matched_keys']} 个张量 <- "
              f"{init_full_report['ckpt']} (sha256={init_full_report['sha256'][:12]}…, "
              f"源: {init_full_report['source_mode']}/seed={init_full_report['source_seed']}"
              f"/ep={init_full_report['source_epoch']})", flush=True)
        # 加载后重新播种：保证"精调起点"本身可复现，不受 torch.load 影响。
        _seed_everything(args.seed)

    model = model.to(device)
    base_criterion = ChannelQualifiedRoadLoss().to(device)

    teacher_model: CQRoadNet | None = None
    kd_criterion: DistillationRoadLoss | None = None
    if args.teacher_ckpt:
        t_ckpt = torch.load(args.teacher_ckpt, map_location=device, weights_only=False)
        teacher_model = CQRoadNet(
            backbone=str(t_ckpt.get("backbone", "segformer_b2")),
            fpn_channels=int(t_ckpt.get("fpn_channels", 128)),
            pretrained=False,
        ).to(device)
        teacher_model.load_state_dict(t_ckpt["state_dict"], strict=True)
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        kd_criterion = DistillationRoadLoss(base_loss=base_criterion, alpha_kd=0.45, temperature=2.0).to(device)

    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    head_params = [p for p in model.parameters() if id(p) not in enc_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": args.lr * 0.30, "weight_decay": 1e-4},
            {"params": head_params, "lr": args.lr, "weight_decay": 1e-4},
        ]
    )
    # 调度器每**优化步**走一次，而微批数 = steps_per_epoch。漏掉这一除法会让
    # ``--grad-accum N`` 的退火只走完 1/N 个余弦周期（V5-HD 就是如此：7000
    # 步的表对着 3500 次 step，35 轮结束 lr 停在 1.83e-4 而非 eta_min 7e-6）。
    opt_steps_per_epoch, total_steps, warmup_steps, scheduler = _build_scheduler(
        optimizer,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        grad_accum=args.grad_accum,
        base_lr=args.lr,
    )
    use_bf16 = bool(use_amp and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    default_long_side = 512 if args.backbone == "resnet18" else 768
    cfg = RoadPerceptionConfig(
        backbone=args.backbone,
        fpn_channels=args.fpn_channels,
        infer_long_side=int(args.infer_long_side or default_long_side),
    )

    history: list[dict] = []
    best_score = -1.0
    # 按域守卫的基线必须来自**训练开始前**的权重，而不是第 1 轮跑完之后。
    # 旧实现取第一个 epoch 的按域指标当基线，但那时 epoch 1 的优化步已经落下去
    # 了；在 --lr 3.5e-4 下 epoch 1 恰恰是最伤的一轮（V5-HD：comma Δ −0.040、
    # rlmd Δ −0.055 都发生在 epoch 1 之后），于是守卫拿一个"已经坏掉的状态"
    # 当参照，整轮都报 guard=ok。修复：开训前先评测一次，作为不可变的参照。
    per_domain_baseline: dict[str, dict[str, float]] | None = None
    t_start = time.time()
    history_path = out_dir / "train_history.json"

    def _history_payload(status: str, current_epoch: int) -> dict:
        """契约 C9：旧字段原样保留，只**追加** status/current_epoch/updated_at/dual_head。

        13 个历史 ``train_history.json`` 都是 ``{mode, seed, epochs:int,
        history:[{..., val:{...}}]}``，没有 status。面板把缺 status 的文件读成
        ``done``，所以追加这四个键不会让历史文件变味。
        """
        return {
            "mode": args.mode,
            "backbone": args.backbone,
            "seed": args.seed,
            "pretrained": (args.stage6_source != "scratch" if stage6
                           else (True if imagenet_init else not args.no_pretrained)),
            "stage6_provenance": provenance,
            "epochs": args.epochs,
            "steps_per_epoch": args.steps_per_epoch,
            # 训练分辨率必须落盘。V5-HD 归档时发现它既不在 train_history 也不在
            # train.log 里，事后只能靠推断——§12.5 冻结的是 640×640，但证据链
            # 断了就没法复核，等于这一条不可复现。
            "train_hw": [int(args.train_h), int(args.train_w)],
            # 记录实际优化步数而不是微批数：调度器的周期是按前者算的
            # （§12.9.2），事后复核 lr 曲线必须知道这两个数。
            "opt_steps_per_epoch": opt_steps_per_epoch,
            "total_opt_steps": total_steps,
            "grad_accum": max(1, int(args.grad_accum)),
            "effective_batch": args.batch * max(1, int(args.grad_accum)),
            "freeze_bn": bool(args.freeze_bn),
            "lowconf_appearance_p": float(args.lowconf_appearance_p),
            "lowconf_appearance_seed": args.lowconf_appearance_seed,
            "init_full_ckpt": args.init_full_ckpt,
            "fast_cache": args.fast_cache,
            "argv": sys.argv[1:],
            "total_elapsed_s": round(time.time() - t_start, 2),
            "best_selection_score": best_score,
            "history": history,
            "status": status,
            "current_epoch": current_epoch,
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "dual_head": True,
        }

    grad_accum = max(1, int(args.grad_accum))
    print(
        f"[train] mode={args.mode} backbone={args.backbone} kd={bool(teacher_model)} "
        f"samples={len(multi_ds)} quotas={quotas} epochs={args.epochs}x{args.steps_per_epoch} "
        f"device={device} bf16={use_bf16}",
        flush=True,
    )
    # 先把 running 落盘，面板第一次轮询就能看到"正在训练"，而不是等一整轮。
    _write_history_atomic(history_path, _history_payload("running", 0))

    # 按域守卫的参照：**开训前**评测一次，此后不再变。
    # ``_evaluate_per_domain`` 内部会 ``model.eval()`` 且**不恢复** train 态；
    # 这没关系，因为每个 epoch 开头都会 ``model.train()``（+ 可选 _freeze_bn）。
    if args.per_domain_val_guard:
        per_domain_baseline = _evaluate_per_domain(
            model, val_loaders, device, use_amp)
        n_unknown = sum(
            1 for v in per_domain_baseline.values()
            if int(v.get("frames_with_gt_line", 0) or 0) == 0)
        print(
            f"[guard] pre-train baseline: "
            + " ".join(f"{d}={v['line_iou']:.4f}" for d, v in per_domain_baseline.items())
            + f" (unknown/no-line-GT: {n_unknown})",
            flush=True,
        )

    try:
        for epoch in range(1, args.epochs + 1):
            ep_t0 = time.time()
            multi_ds.set_epoch(epoch)
            sampler.set_epoch(epoch)
            model.train()
            if args.freeze_bn:
                # model.train() 是递归的，会把 BN 一起切回训练态，所以每个
                # epoch 都要重新冻结；只调一次的话 BN 在本轮第一个前向就解冻。
                _freeze_bn(model)
            loss_sums: dict[str, float] = {}
            n_batches = 0
            # 累积窗口计数器。跨 epoch 重置：一个窗口绝不跨 epoch 边界，
            # 否则"等效 batch"会混进上/下轮不同增强策略的样本。
            step_in_window = 0

            for batch in train_loader:
                imgs = batch["image"].to(device, non_blocking=True)
                targets = {
                    "road": batch["road"].to(device, non_blocking=True),
                    "line": batch["line"].to(device, non_blocking=True),
                    "subclass": batch["subclass"].to(device, non_blocking=True),
                    "qual_mask": batch["qual_mask"].to(device, non_blocking=True),
                }
                # 契约 C7：4 宽掩码下 losses.forward 会读 targets["symbol"]；缺键会直接
                # KeyError 在第一个 batch。只有数据集真的产出了 symbol 才传，3 宽旧
                # 路径保持键集合不变。
                if "symbol" in batch:
                    targets["symbol"] = batch["symbol"].to(device, non_blocking=True)
                # §12.4.3 梯度累积：只在**每个累积窗口的第一个微批**清零梯度，
                # 其余微批把梯度累加进来，窗口末尾才 step。缩放/step 判定走
                # ``_accum_decision`` 这个纯函数，单测才能钉住"必须除以 N"
                # 这条容易写错又看不出来的语义。
                scale, is_window_end, step_in_window = _accum_decision(
                    step_in_window, grad_accum)
                if step_in_window == 0:
                    optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    preds = model(imgs)
                    if teacher_model is not None and kd_criterion is not None:
                        with torch.no_grad():
                            t_preds = teacher_model(imgs)
                        loss, parts = kd_criterion(preds, t_preds, targets)
                    else:
                        loss, parts = base_criterion(preds, targets)
                scaled_loss = loss * scale
                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                    if is_window_end:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
                        prev_scale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        if scaler.get_scale() >= prev_scale:
                            scheduler.step()
                else:
                    scaled_loss.backward()
                    if is_window_end:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
                        optimizer.step()
                        scheduler.step()

                for k, v in parts.items():
                    loss_sums[k] = loss_sums.get(k, 0.0) + v
                n_batches += 1

            # 窗口没走满就换了 epoch（steps_per_epoch 不整除 grad_accum）：
            # 残余梯度必须提交，否则最后几个微批的样本被静默丢弃。
            if step_in_window > 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
                    prev_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= prev_scale:
                        scheduler.step()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
                    optimizer.step()
                    scheduler.step()
                step_in_window = 0

            avg_losses = {k: round(v / max(1, n_batches), 4) for k, v in loss_sums.items()}
            val_metrics = _evaluate_internal_val(model, val_loaders, device, use_amp,
                                                 collapse_guard_enabled=args.collapse_guard)
            # §12.4.3 按域守卫：全局 line_iou 是各域像素的加权平均，一个域的
            # 严重退化可以被另一个域的改善掩盖。开启后额外算**每个域**的指标，
            # 任何域相对基线掉超容忍度就否决 best。
            per_domain = None
            guard_ok = True
            guard_deltas: dict[str, float] = {}
            guard_status: dict[str, str] = {}
            if args.per_domain_val_guard:
                per_domain = _evaluate_per_domain(model, val_loaders, device, use_amp)
                # 基线已在开训前算好（见 try 之前那段）。这里不再"第一个 epoch
                # 当基线"——那会把 epoch 1 的优化步算进参照里，而 epoch 1 恰恰
                # 是 V5-HD 最伤的一轮（§12.9.5）。
                guard_ok, guard_deltas, guard_status = _per_domain_guard(
                    per_domain, per_domain_baseline or {},
                    args.per_domain_val_tolerance)
            ep_sec = round(time.time() - ep_t0, 2)
            rec = {
                "epoch": epoch,
                "sec": ep_sec,
                "lr_head": round(float(optimizer.param_groups[1]["lr"]), 6),
                "train_loss": avg_losses,
                "val": val_metrics,
            }
            if per_domain is not None:
                rec["val_per_domain"] = per_domain
                rec["per_domain_guard"] = {"ok": guard_ok,
                                           "deltas": guard_deltas,
                                           "status": guard_status}
            history.append(rec)
            if per_domain_baseline is not None:
                rec["per_domain_baseline"] = per_domain_baseline

            ckpt_payload = {
                "backbone": args.backbone,
                "fpn_channels": args.fpn_channels,
                "mode": args.mode,
                "seed": args.seed,
                "pretrained": (args.stage6_source != "scratch" if stage6
                               else (True if imagenet_init else not args.no_pretrained)),
                "stage6_provenance": provenance,
                "init_full_report": init_full_report,
                "grad_accum": grad_accum,
                "effective_batch": args.batch * grad_accum,
                "freeze_bn": bool(args.freeze_bn),
                "train_hw": [int(args.train_h), int(args.train_w)],
                "opt_steps_per_epoch": opt_steps_per_epoch,
                "total_opt_steps": total_steps,
                "per_domain_baseline": per_domain_baseline,
                "epoch": epoch,
                "config": cfg.to_dict(),
                "val_metrics": val_metrics,
                "val_per_domain": per_domain,
                "state_dict": model.state_dict(),
            }
            torch.save(ckpt_payload, out_dir / "last.pt")
            # 守卫否决的轮次**不允许**成为 best，即使 selection_score 更高。
            # 这正是"不降门"的落地：不能靠牺牲某个域去换全局分数。
            is_best = (val_metrics["selection_score"] >= best_score) and guard_ok
            if is_best:
                best_score = val_metrics["selection_score"]
                torch.save(ckpt_payload, out_dir / "best.pt")
            # 每轮结束就落一次盘，面板才能看到逐轮增长的曲线而不是训练完才出现。
            _write_history_atomic(history_path, _history_payload("running", epoch))

            if epoch == 1 or epoch % 3 == 0 or epoch == args.epochs or is_best:
                star = " *BEST*" if is_best else ""
                guard_note = ""
                if per_domain is not None:
                    parts = " ".join(
                        f"{d}={v['line_iou']:.4f}"
                        + ("(UNKNOWN)" if guard_status.get(d, "").startswith("unknown")
                           else "")
                        for d, v in per_domain.items())
                    n_unk = sum(1 for s in guard_status.values()
                                if s.startswith("unknown"))
                    guard_note = (f" domains[{parts}]"
                                  f" guard={'ok' if guard_ok else 'VETO'}"
                                  f"{f' unk={n_unk}' if n_unk else ''}")
                print(
                    f"[ep {epoch:02d}/{args.epochs}] loss={avg_losses['total']:.4f} "
                    f"val(line={val_metrics['line_iou']:.4f}, prec={val_metrics['line_precision']:.4f}, "
                    f"road={val_metrics['road_iou']:.4f}, sub={val_metrics['subclass_macro_iou']:.4f}, "
                    f"score={val_metrics['selection_score']:.4f}) {ep_sec:.1f}s"
                    f"{guard_note}{star}",
                    flush=True,
                )
    except BaseException:
        # 失败也要留痕：否则面板会一直显示 running（看似在训练、实际已死）。
        # 失败证据按红线保留，绝不删除。
        _write_history_atomic(history_path, _history_payload("failed", len(history)))
        raise

    summary = _history_payload("done", args.epochs)
    _write_history_atomic(history_path, summary)
    if stage6:
        checkpoint_hashes = {name: _sha256_file(out_dir / name) for name in ("best.pt", "last.pt")}
        with (out_dir / "stage6_checkpoint_sha256.json").open("x", encoding="utf-8") as f:
            json.dump(checkpoint_hashes, f, indent=2)
    print(
        f"[done] {args.mode} 训练完成 ({summary['total_elapsed_s']}s), best_score={best_score:.4f} -> {out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
