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
import platform
import re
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
from road_perception.contracts import IGNORE_INDEX, N_SUBCLASSES, RoadPerceptionConfig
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


@torch.no_grad()
def _evaluate_internal_val(
    model: CQRoadNet,
    loaders: list[tuple[str, DataLoader]],
    device: str,
    use_amp: bool,
    collapse_guard_enabled: bool = False,
) -> dict[str, float]:
    model.eval()
    road_inter, road_union = 0, 0
    line_inter, line_union, line_fp = 0, 0, 0
    sub_inter = np.zeros(N_SUBCLASSES, dtype=np.int64)
    sub_union = np.zeros(N_SUBCLASSES, dtype=np.int64)
    # Empty-frame accounting for the Stage 8 collapse guard. "Empty" means the
    # model emitted zero line pixels on a frame whose GT *has* line pixels --
    # the degenerate predictor the historical score rewarded with precision 1.0.
    empty_pred = 0
    frames_with_gt_line = 0

    for _name, loader in loaders:
        for batch in loader:
            imgs = batch["image"].to(device, non_blocking=True)
            q = batch["qual_mask"]
            amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(imgs)
            pred_road = out["road_logits"].argmax(dim=1).cpu().numpy()
            pred_line = (torch.softmax(out["line_logits"].float(), dim=1)[:, 1] >= 0.54).cpu().numpy()
            pred_sub_fg = (out["subclass_logits"][:, 1:].argmax(dim=1) + 1).cpu().numpy()
            pred_sub = np.where(pred_line, pred_sub_fg, 0)

            gt_road = batch["road"].numpy()
            gt_line = batch["line"].numpy()
            gt_sub = batch["subclass"].numpy()

            for b in range(len(imgs)):
                if bool(q[b, 0]):
                    valid = gt_road[b] != IGNORE_INDEX
                    pr = (pred_road[b] == 1) & valid
                    gr = (gt_road[b] == 1) & valid
                    road_inter += int(np.logical_and(pr, gr).sum())
                    road_union += int(np.logical_or(pr, gr).sum())
                if bool(q[b, 1]):
                    valid = gt_line[b] != IGNORE_INDEX
                    pl = pred_line[b] & valid
                    gl = (gt_line[b] == 1) & valid
                    line_inter += int(np.logical_and(pl, gl).sum())
                    line_union += int(np.logical_or(pl, gl).sum())
                    line_fp += int(np.logical_and(pl, ~gl).sum())
                    if gl.any():
                        frames_with_gt_line += 1
                        if not pl.any():
                            empty_pred += 1
                if bool(q[b, 2]):
                    valid = (gt_sub[b] != IGNORE_INDEX) & (gt_line[b] != IGNORE_INDEX)
                    for cid in range(1, N_SUBCLASSES):
                        ps = (pred_sub[b] == cid) & valid
                        gs = (gt_sub[b] == cid) & valid
                        sub_inter[cid] += int(np.logical_and(ps, gs).sum())
                        sub_union[cid] += int(np.logical_or(ps, gs).sum())

    road_iou = float(road_inter / road_union) if road_union > 0 else 0.0
    line_iou = float(line_inter / line_union) if line_union > 0 else 0.0
    line_prec = float(line_inter / (line_inter + line_fp)) if (line_inter + line_fp) > 0 else 0.0
    present_subs = [
        float(sub_inter[c] / sub_union[c])
        for c in range(1, N_SUBCLASSES)
        if sub_union[c] > 0
    ]
    sub_macro = float(np.mean(present_subs)) if present_subs else 0.0
    empty_rate = (float(empty_pred / frames_with_gt_line)
                  if frames_with_gt_line else 0.0)
    # 综合选模分：兼顾标线 IoU、抗误检精确率、路面 IoU 与细粒度类别，严防夜间背景虚警
    score = (
        0.48 * line_iou
        + 0.14 * line_prec
        + (0.22 * road_iou if road_union > 0 else 0.0)
        + 0.16 * sub_macro
    )
    if collapse_guard_enabled:
        # Stage 8: the linear score alone is maximised by predicting nothing
        # (no false positives -> precision 1.0). The guard multiplies by a
        # geometric mean and hard-zeroes degenerate checkpoints.
        score = collapse_guard(
            {"line_iou": line_iou, "line_precision": line_prec,
             "road_iou": road_iou if road_union > 0 else 0.0,
             "subclass_macro_iou": sub_macro},
            empty_rate=empty_rate, empty_rate_cap=0.35,
            line_iou_floor=0.01)
    return {
        "road_iou": round(road_iou, 4),
        "line_iou": round(line_iou, 4),
        "line_precision": round(line_prec, 4),
        "subclass_macro_iou": round(sub_macro, 4),
        "empty_line_rate": round(empty_rate, 4),
        "frames_with_gt_line": frames_with_gt_line,
        "selection_score": round(score, 4),
    }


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
    aug = CrossDomainAugmentor(out_h=train_h, out_w=train_w, whiten_p=whiten_p)
    train_parts: list[tuple[str, torch.utils.data.Dataset]] = []
    val_loaders: list[tuple[str, DataLoader]] = []
    quotas: dict[str, float] = {}
    val_workers = min(4, num_workers)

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
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--whiten-p", type=float, default=0.0,
                    help="阶段7颜色干预：以该概率把黄漆渲染为白漆（0=关闭，默认）")
    ap.add_argument("--group-split", action="store_true",
                    help="阶段8：真实域内部验证改用组约束分层切分（同一 clip / "
                         "同一 BDD 前缀绝不跨训练/验证）。默认关闭，保持历史臂不变")
    ap.add_argument("--compliant-only", action="store_true",
                    help="阶段8：训练池剔除 RLMD（无权利人许可文书）。"
                         "RLMD 随后仅作零样本评测")
    ap.add_argument("--collapse-guard", action="store_true",
                    help="阶段8：选模分乘几何均值并硬零化退化 checkpoint"
                         "（防止'什么都不预测'拿满精确率的塌陷）")
    ap.add_argument("--num-workers", type=int, default=0,
                    help="DataLoader 工作进程数（默认 0，保持历史臂逐位一致）")
    ap.add_argument("--no-ram-cache", action="store_true",
                    help="阶段8 I/O：不在各进程内驻留样本缓存。Windows spawn 下 "
                         "N 个 worker 各持一份缓存，6 worker × 数 GB 会直接 OOM")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.num_workers < 0:
        ap.error("--num-workers must be >= 0")

    stage6 = args.stage6_source is not None
    if args.stage6_weight and not stage6:
        ap.error("--stage6-weight requires --stage6-source")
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

    model = CQRoadNet(
        backbone=args.backbone,
        fpn_channels=args.fpn_channels,
        pretrained=False if stage6 else not args.no_pretrained,
        segformer_config=_stage6_config() if stage6 else None,
    )
    provenance = None
    if stage6:
        import transformers
        non_mit = {k: v for k, v in model.state_dict().items() if not k.startswith("encoder.mit.")}
        init_hash = _tensor_hash(non_mit)
        try:
            load_report = _stage6_load(model, args.stage6_source, Path(args.stage6_weight) if args.stage6_weight else None)
        except Exception as exc:
            with (out_dir / "stage6_load_failure.json").open("x", encoding="utf-8") as f:
                json.dump({"source": args.stage6_source, "arguments": vars(args),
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
            "folds_sha256": _sha256_file(Path(args.folds_json)),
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
    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = max(1, min(120, total_steps // 10))
    warmup_sched = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.15, end_factor=1.0, total_iters=warmup_steps
    )
    cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=args.lr * 0.02
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_steps]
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
    t_start = time.time()
    print(
        f"[train] mode={args.mode} backbone={args.backbone} kd={bool(teacher_model)} "
        f"samples={len(multi_ds)} quotas={quotas} epochs={args.epochs}x{args.steps_per_epoch} "
        f"device={device} bf16={use_bf16}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        multi_ds.set_epoch(epoch)
        sampler.set_epoch(epoch)
        model.train()
        loss_sums: dict[str, float] = {}
        n_batches = 0

        for batch in train_loader:
            imgs = batch["image"].to(device, non_blocking=True)
            targets = {
                "road": batch["road"].to(device, non_blocking=True),
                "line": batch["line"].to(device, non_blocking=True),
                "subclass": batch["subclass"].to(device, non_blocking=True),
                "qual_mask": batch["qual_mask"].to(device, non_blocking=True),
            }
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                preds = model(imgs)
                if teacher_model is not None and kd_criterion is not None:
                    with torch.no_grad():
                        t_preds = teacher_model(imgs)
                    loss, parts = kd_criterion(preds, t_preds, targets)
                else:
                    loss, parts = base_criterion(preds, targets)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
                prev_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= prev_scale:
                    scheduler.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
                optimizer.step()
                scheduler.step()

            for k, v in parts.items():
                loss_sums[k] = loss_sums.get(k, 0.0) + v
            n_batches += 1

        avg_losses = {k: round(v / max(1, n_batches), 4) for k, v in loss_sums.items()}
        val_metrics = _evaluate_internal_val(model, val_loaders, device, use_amp,
                                             collapse_guard_enabled=args.collapse_guard)
        ep_sec = round(time.time() - ep_t0, 2)
        rec = {
            "epoch": epoch,
            "sec": ep_sec,
            "lr_head": round(float(optimizer.param_groups[1]["lr"]), 6),
            "train_loss": avg_losses,
            "val": val_metrics,
        }
        history.append(rec)

        ckpt_payload = {
            "backbone": args.backbone,
            "fpn_channels": args.fpn_channels,
            "mode": args.mode,
            "seed": args.seed,
            "pretrained": args.stage6_source != "scratch" if stage6 else not args.no_pretrained,
            "stage6_provenance": provenance,
            "epoch": epoch,
            "config": cfg.to_dict(),
            "val_metrics": val_metrics,
            "state_dict": model.state_dict(),
        }
        torch.save(ckpt_payload, out_dir / "last.pt")
        is_best = val_metrics["selection_score"] >= best_score
        if is_best:
            best_score = val_metrics["selection_score"]
            torch.save(ckpt_payload, out_dir / "best.pt")

        if epoch == 1 or epoch % 3 == 0 or epoch == args.epochs or is_best:
            star = " *BEST*" if is_best else ""
            print(
                f"[ep {epoch:02d}/{args.epochs}] loss={avg_losses['total']:.4f} "
                f"val(line={val_metrics['line_iou']:.4f}, prec={val_metrics['line_precision']:.4f}, "
                f"road={val_metrics['road_iou']:.4f}, sub={val_metrics['subclass_macro_iou']:.4f}, "
                f"score={val_metrics['selection_score']:.4f}) {ep_sec:.1f}s{star}",
                flush=True,
            )

    summary = {
        "mode": args.mode,
        "backbone": args.backbone,
        "seed": args.seed,
        "pretrained": args.stage6_source != "scratch" if stage6 else not args.no_pretrained,
        "stage6_provenance": provenance,
        "epochs": args.epochs,
        "steps_per_epoch": args.steps_per_epoch,
        "total_elapsed_s": round(time.time() - t_start, 2),
        "best_selection_score": best_score,
        "history": history,
    }
    (out_dir / "train_history.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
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
