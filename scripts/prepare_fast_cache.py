"""一次性构建 CN-Road-V1 高速预解码缓存（长边 <= N 的无压缩 ``.npz``）。

背景（``docs/T16_CN_ROAD_V1_PREREG_20261121.md`` §1 C11）：数据集真实路径是
``data/real_datasets/{rlmd,bdd100k_seg,comma10k}``，缓存子目录名必须用同一组
真实名字。每个样本落盘为 ``data/fast_cache_768/{dataset}/{split}/{stem}.npz``，
含 5 个同尺寸 ``uint8`` 数组：

* ``rgb``    ``(H, W, 3)`` RGB 图像；
* ``road``   ``(H, W)`` 三分类路面 ``{0, 1, 2, 255}``；
* ``lane``   ``(H, W)`` **纵向**车道线（白/黄 实线 + 虚线）``{0, 1, 255}``；
* ``symbol`` ``(H, W)`` **横向/符号**标线（斑马线、停止线、导向箭头、网格线）
  ``{0, 1, 255}``；
* ``sub``    ``(H, W)`` 7 类细粒度子标线 ``{0..6, 255}``。

解码一律复用 ``road_perception/datasets.py`` 里既有函数（颜色 LUT 只有一份，
不在本脚本里重写）。``lane``/``symbol`` 的拆分契约：

* RLMD 无路面真值，``road`` 全 ``255``；``decode_rlmd_mask_rgb`` 的
  ``line = (sub > 0)``，再按 ``LONGITUDINAL_SUBCLASS_IDS`` / 符号子类拆开。
  未被拆到的 ``line == 1`` 像素（理论上没有）保守留作 ``lane = 1``。
* comma10k 的 ``line`` 直接搬运（``255`` 仍是忽略），``symbol`` 全 ``255``；
  其 ``sub`` 只是白/黄色度猜测，按 C13 仍是 ``STATUS_UNKNOWN``。
* BDD100K 只提供非标线硬负样本（C13 ruling #5）：``tid 2..18`` 是确定的
  ``lane=0, symbol=0, sub=0``；``tid 0..1``（路面/人行道）与 ``tid 255`` 未标注，
  三通道全 ``255``。

标线判断一律写 ``mask == 1``：``IGNORE_INDEX=255`` 是旋转/填充黑边，用
``mask > 0`` 会把忽略区当成正例（这是已知事故，见合同 C1 与白化单测）。

用法::

    .venv\\Scripts\\python.exe scripts\\prepare_fast_cache.py
    .venv\\Scripts\\python.exe scripts\\prepare_fast_cache.py --limit 2 --datasets rlmd
    .venv\\Scripts\\python.exe scripts\\prepare_fast_cache.py --datasets rlmd --overwrite
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from road_perception.contracts import (  # noqa: E402
    IGNORE_INDEX,
    LONGITUDINAL_SUBCLASS_IDS,
    SYMBOL_SUBCLASS_IDS,
)
from road_perception.datasets import (  # noqa: E402
    BDD100KSegDataset,
    Comma10KDataset,
    RLMDDataset,
    decode_bdd100k_offroad_negatives,
    decode_bdd100k_train_id,
    decode_comma10k_mask_rgb,
    decode_rlmd_mask_rgb,
    decode_apolloscape_lane,
    decode_ceymo_mask_rgb,
)

DATASET_NAMES = ("rlmd", "bdd100k_seg", "comma10k")
SPLIT_NAMES = ("train", "val")
DATASET_ROOTS = {
    "rlmd": ROOT / "data" / "real_datasets" / "rlmd",
    "bdd100k_seg": ROOT / "data" / "real_datasets" / "bdd100k_seg",
    "comma10k": ROOT / "data" / "real_datasets" / "comma10k",
    # V4：数据尚未下载（官方 CDN 当前全部 403）。目录约定为
    # <root>/ColorImage_roadNN/... 与 <root>/Labels_roadNN/...
    "apolloscape": ROOT / "data" / "real_datasets" / "apolloscape",
    # V4：CeyMo 只有符号标注（无路面、无纵向车道线），解码见
    # decode_ceymo_sample。目录约定为 <root>/{train,test}/...
    "ceymo": ROOT / "data" / "real_datasets" / "ceymo",
}
# 与 datasets.py 的 train/val 目录布局一致；用其 Dataset 类只做 (stem, img, lab)
# 配对，避免在这里复制 *_train_id.png 后缀剥离等细节。
DATASET_CLASSES = {
    "rlmd": RLMDDataset,
    "bdd100k_seg": BDD100KSegDataset,
    "comma10k": Comma10KDataset,
}


class SampleDecodeError(RuntimeError):
    """单样本解码失败（由调用方计数，不吞掉、不落半成品文件）。"""


@dataclass(frozen=True)
class CacheTask:
    dataset: str
    split: str
    stem: str
    image_path: Path
    label_path: Path
    out_path: Path


def _require_image(path: Path, flags: int) -> np.ndarray:
    img = cv2.imread(str(path), flags)
    if img is None:
        raise SampleDecodeError(f"图像读取失败: {path}")
    return img


def decode_rlmd_sample(image_path: Path, label_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """返回 ``(rgb, road, lane, symbol, sub)``（未缩放）。"""
    bgr = _require_image(image_path, cv2.IMREAD_COLOR)
    lab_bgr = _require_image(label_path, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    line, sub = decode_rlmd_mask_rgb(cv2.cvtColor(lab_bgr, cv2.COLOR_BGR2RGB))
    if line.shape != rgb.shape[:2]:
        raise SampleDecodeError(
            f"RLMD 图像与标注尺寸不一致: {image_path} {rgb.shape[:2]} vs {line.shape}")

    core = line == 1                      # 255 是忽略，必须 == 1
    longitudinal_px = np.isin(sub, tuple(LONGITUDINAL_SUBCLASS_IDS)) & core
    symbol_px = np.isin(sub, tuple(SYMBOL_SUBCLASS_IDS)) & core
    # decode_rlmd_mask_rgb 的 line 就是 (sub > 0)，所以 core 里剩下的只可能是
    # 未被映射进 7 类的未知前景（当前解码器不会产生）。这部分保守留作纵向线。
    unsplit_px = core & ~longitudinal_px & ~symbol_px
    lane = np.zeros(core.shape, dtype=np.uint8)
    lane[longitudinal_px | unsplit_px] = 1
    symbol = np.zeros(core.shape, dtype=np.uint8)
    symbol[symbol_px] = 1
    road = np.full(core.shape, IGNORE_INDEX, dtype=np.uint8)  # RLMD 无路面标注
    return rgb, road, lane, symbol, sub


def decode_comma10k_sample(image_path: Path, label_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """返回 ``(rgb, road, lane, symbol, sub)``（未缩放）。"""
    bgr = _require_image(image_path, cv2.IMREAD_COLOR)
    mask_bgr = _require_image(label_path, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
    if mask_rgb.shape[:2] != rgb.shape[:2]:
        raise SampleDecodeError(
            f"comma10k 图像与标注尺寸不一致: {image_path} "
            f"{rgb.shape[:2]} vs {mask_rgb.shape[:2]}")
    road, line, sub = decode_comma10k_mask_rgb(rgb, mask_rgb)
    lane = np.array(line, dtype=np.uint8, copy=True)   # 0/1 原样，255 保持忽略
    symbol = np.full(line.shape, IGNORE_INDEX, dtype=np.uint8)
    return rgb, road, lane, symbol, sub


def decode_bdd100k_sample(image_path: Path, label_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """返回 ``(rgb, road, lane, symbol, sub)``（未缩放）。"""
    bgr = _require_image(image_path, cv2.IMREAD_COLOR)
    tid = _require_image(label_path, cv2.IMREAD_UNCHANGED)
    if tid.ndim == 3:
        tid = tid[:, :, 0]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if tid.shape != rgb.shape[:2]:
        raise SampleDecodeError(
            f"BDD100K 图像与标注尺寸不一致: {image_path} "
            f"{rgb.shape[:2]} vs {tid.shape}")

    road = decode_bdd100k_train_id(tid)
    line, sub = decode_bdd100k_offroad_negatives(tid)
    lane = np.array(line, dtype=np.uint8, copy=True)   # 0/255，路面处为忽略
    symbol = np.full(tid.shape, IGNORE_INDEX, dtype=np.uint8)
    # 确定性非标线硬负例：建筑/天空/车辆等物理上不可能是地面标线。
    offroad = (tid >= 2) & (tid <= 18)
    lane[offroad] = 0
    symbol[offroad] = 0
    return rgb, road, lane, symbol, sub


DECODERS = {
    "rlmd": decode_rlmd_sample,
    "bdd100k_seg": decode_bdd100k_sample,
    "comma10k": decode_comma10k_sample,
    # "apolloscape" 在文件末尾注册（其解码函数定义在 ApolloScape 工具段之后）。
}


# ---------------------------------------------------------------------------
# ApolloScape（V4 准备阶段）
# ---------------------------------------------------------------------------
# 目录契约与另三个域**不同**：ApolloScape 官方发布是
# ``{type}_{road id}/{type}/{record id}/{camera id}/{timestamp}_{camera id}.{ext}``
# 这种深层按路段/相机/时间戳分组的树，没有 ``images/<split>`` 与
# ``labels/<split>`` 的同名配对。因此这里不复用 ``DATASET_CLASSES`` 的配对
# 逻辑，而是自己遍历：``ColorImage_roadNN`` 与 ``Labels_roadNN`` 按
# **相对路径**配对（去掉 ``ColorImage``/``Labels`` 前缀后路径必须相同）。
#
# 抽帧：ApolloScape 是 10 Hz 视频流，相邻帧几乎相同。``--apollo-stride``
# 按 (road, record, camera) 分组后每 N 帧取 1，避免用几乎重复的帧灌满
# 训练池（这会让"有效样本量"虚高，也会让内部验证泄漏近重复帧）。
APOLLO_DEFAULT_STRIDE = 10


def collect_apolloscape_tasks(
    root: Path,
    out_dir: Path,
    stride: int,
    limit: int,
    skip_reasons: list[str],
) -> list[CacheTask]:
    """遍历 ApolloScape lane segmentation 树，按 stride 抽帧后生成缓存任务。

    配对契约：``Labels_roadNN/`` 下的每个 PNG，按**相对路径**去
    ``ColorImage_roadNN/`` 找同路径同名的 ``.jpg``/``.png``。ApolloScape 的
    两棵树结构完全镜像，所以相对路径配对是唯一不会错配的方式——按
    stem 全局搜索会在多路段同名时间戳上撞车。
    """
    if stride < 1:
        raise ValueError(f"apollo stride 必须 >= 1: {stride}")
    if not root.is_dir():
        skip_reasons.append(f"apolloscape: 数据根目录不存在 ({root})")
        return []

    tasks: list[CacheTask] = []
    found_any_road = False
    for label_root in sorted(root.glob("Labels_road*")):
        if not label_root.is_dir():
            continue
        found_any_road = True
        road = label_root.name.split("_", 1)[1]        # Labels_road02 -> road02
        color_root = root / f"ColorImage_{road}"
        if not color_root.is_dir():
            skip_reasons.append(f"apolloscape/{road}: 缺 ColorImage_{road}/")
            continue
        # 兼容 "Labels_road02/Labels/..." 与 "Labels_road02/..." 两种布局
        lab_inner = label_root / "Labels"
        lab_base = lab_inner if lab_inner.is_dir() else label_root
        col_inner = color_root / "ColorImage"
        col_base = col_inner if col_inner.is_dir() else color_root

        # 按 (record, camera) 分组后再按时间戳排序，stride 才是"每 N 帧取 1"。
        groups: dict[tuple[str, ...], list[Path]] = {}
        for lab in sorted(lab_base.rglob("*.png")):
            rel = lab.relative_to(lab_base)
            groups.setdefault(rel.parts[:-1], []).append(lab)

        missing = 0
        for group in sorted(groups):
            labs = sorted(groups[group], key=lambda p: p.name)
            picked = labs[::stride]
            if limit > 0:
                picked = picked[:limit]
            prefix = "__".join((road, *group))
            for lab in picked:
                rel = lab.relative_to(lab_base)
                img = None
                for ext in (".jpg", ".jpeg", ".png"):
                    cand = col_base / rel.with_suffix(ext)
                    if cand.is_file():
                        img = cand
                        break
                if img is None:
                    missing += 1
                    continue
                tasks.append(CacheTask(
                    dataset="apolloscape",
                    split=road,
                    stem=f"{prefix}__{lab.stem}",
                    image_path=img,
                    label_path=lab,
                    out_path=(out_dir / "apolloscape" / road
                              / f"{prefix}__{lab.stem}.npz"),
                ))
        if missing:
            skip_reasons.append(
                f"apolloscape/{road}: {missing} 个标注在同路径下找不到原图")
    if not found_any_road:
        skip_reasons.append(
            f"apolloscape: 未找到 Labels_road*/ 目录（{root}）")
    return tasks


def decode_apolloscape_sample(
    image_path: Path, label_path: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """返回 ``(rgb, road, lane, symbol, sub)``（未缩放）。

    label PNG 像素值是 ``Label.id``（200-250 离散值），**不是** trainId；
    解码由 ``decode_apolloscape_lane`` 统一负责，避免第二份 ID 表。
    """
    bgr = _require_image(image_path, cv2.IMREAD_COLOR)
    lab = _require_image(label_path, cv2.IMREAD_UNCHANGED)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    road, lane, symbol, sub = decode_apolloscape_lane(lab)
    if lane.shape != rgb.shape[:2]:
        raise SampleDecodeError(
            f"ApolloScape 图像与标注尺寸不一致: {image_path} "
            f"{rgb.shape[:2]} vs {lane.shape}")
    return rgb, road, lane, symbol, sub


# 在这里注册而不是文件顶部：解码函数定义在本段之后，顶部注册会 NameError。
DECODERS["apolloscape"] = decode_apolloscape_sample
#: 该域不在 ``DATASET_NAMES`` 里：默认清单保持历史上三个域不变，
#: 只有显式 ``--datasets apolloscape`` 才会启用（数据未下载时也不影响
#: 既有命令的默认行为）。
APOLLO_DATASET_NAME = "apolloscape"


# ---------------------------------------------------------------------------
# CeyMo（V4）
# ---------------------------------------------------------------------------
# 解压后的真实布局（已从 zip 中央目录逐条核对，2099 组一一对应）：
#   <root>/train/images/*.jpg
#   <root>/train/mask_annotations/*.png      11 类彩色分割
#   <root>/train/polygon_annotations/*.json  GT 多边形
#   <root>/train/bbox_annotations/*.xml
# test.zip 同构，目录名为 test/。
#
# **CeyMo 只有符号标注**：没有路面、没有纵向车道线。解码器据此把
# road/lane 全填 255，只让 symbol/sub 携带监督——见
# ``road_perception.datasets.decode_ceymo_mask_rgb`` 的说明。
CEYMO_DATASET_NAME = "ceymo"
CEYMO_SPLITS = ("train", "test")


def decode_ceymo_sample(
    image_path: Path, label_path: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """返回 ``(rgb, road, lane, symbol, sub)``（未缩放）。"""
    bgr = _require_image(image_path, cv2.IMREAD_COLOR)
    mask_bgr = _require_image(label_path, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
    if mask_rgb.shape[:2] != rgb.shape[:2]:
        raise SampleDecodeError(
            f"CeyMo 图像与分割尺寸不一致: {image_path} "
            f"{rgb.shape[:2]} vs {mask_rgb.shape[:2]}")
    road, lane, symbol, sub = decode_ceymo_mask_rgb(mask_rgb)
    return rgb, road, lane, symbol, sub


DECODERS[CEYMO_DATASET_NAME] = decode_ceymo_sample


def collect_ceymo_tasks(
    root: Path,
    out_dir: Path,
    limit: int,
    skip_reasons: list[str],
) -> list[CacheTask]:
    """遍历 ``<root>/{train,test}/images`` 与 ``mask_annotations``，按 stem 配对。

    CeyMo 的两个目录同名同 stem（2099/788 组，已核对）,所以按 stem 配对是
    安全的；不按相对路径是因为两边就在同一层。
    """
    if not root.is_dir():
        skip_reasons.append(f"ceymo: 数据根目录不存在 ({root})")
        return []

    tasks: list[CacheTask] = []
    for split in CEYMO_SPLITS:
        img_dir = root / split / "images"
        mask_dir = root / split / "mask_annotations"
        if not img_dir.is_dir() or not mask_dir.is_dir():
            skip_reasons.append(
                f"ceymo/{split}: 缺目录 "
                f"({img_dir if not img_dir.is_dir() else mask_dir})")
            continue
        images = {p.stem: p for p in sorted(img_dir.glob("*.jpg"))}
        masks = {p.stem: p for p in sorted(mask_dir.glob("*.png"))}
        if not images:
            skip_reasons.append(f"ceymo/{split}: images/ 下没有 .jpg")
            continue
        only_img = sorted(set(images) - set(masks))
        if only_img:
            # 可见失败：只计数不静默跳过，否则"有效样本量"会莫名其妙变少
            skip_reasons.append(
                f"ceymo/{split}: {len(only_img)} 张图缺分割 mask")
        picked = sorted(set(images) & set(masks))
        if limit > 0:
            picked = picked[:limit]
        for stem in picked:
            tasks.append(CacheTask(
                dataset=CEYMO_DATASET_NAME,
                split=split,
                stem=stem,
                image_path=images[stem],
                label_path=masks[stem],
                out_path=out_dir / CEYMO_DATASET_NAME / split / f"{stem}.npz",
            ))
    return tasks


def resize_long_side(
    rgb: np.ndarray,
    road: np.ndarray,
    lane: np.ndarray,
    symbol: np.ndarray,
    sub: np.ndarray,
    max_long_side: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """长边缩到 ``<= max_long_side``，图像 ``INTER_AREA``、掩码 ``INTER_NEAREST``。"""
    h, w = rgb.shape[:2]
    long_side = max(h, w)
    if long_side <= int(max_long_side):
        return rgb, road, lane, symbol, sub
    sc = float(max_long_side) / float(long_side)
    nh = max(1, int(round(h * sc)))
    nw = max(1, int(round(w * sc)))
    return (
        cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA),
        cv2.resize(road, (nw, nh), interpolation=cv2.INTER_NEAREST),
        cv2.resize(lane, (nw, nh), interpolation=cv2.INTER_NEAREST),
        cv2.resize(symbol, (nw, nh), interpolation=cv2.INTER_NEAREST),
        cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_NEAREST),
    )


def build_task(task: CacheTask, max_long_side: int, overwrite: bool) -> str:
    """执行单个样本；返回 ``"written"`` / ``"skipped"``，失败抛异常。"""
    if task.out_path.exists() and not overwrite:
        return "skipped"
    rgb, road, lane, symbol, sub = DECODERS[task.dataset](
        task.image_path, task.label_path)
    rgb, road, lane, symbol, sub = resize_long_side(
        rgb, road, lane, symbol, sub, max_long_side)
    task.out_path.parent.mkdir(parents=True, exist_ok=True)
    # 先写同目录临时文件再原子替换：进程中途被杀不会留下一份能被 skip 逻辑
    # 当成"已完成"的截断 npz（C9 之后全仓库统一的写盘纪律）。临时文件用
    # ``.part`` 后缀而不是 ``.npz``，任何 ``*.npz`` 扫描都不会把它配成一个
    # 样本。必须传文件句柄：``np.savez`` 遇到不以 ``.npz`` 结尾的路径会自动补
    # 后缀，直接把 Path 传进去会写出 ``xxx.npz.part.npz``。
    tmp_path = task.out_path.with_name(task.out_path.name + ".part")
    try:
        with open(tmp_path, "wb") as fh:
            # np.savez 使用 ZIP_STORED（无压缩），与契约 1 一致。
            np.savez(
                fh,
                rgb=np.ascontiguousarray(rgb, dtype=np.uint8),
                road=np.ascontiguousarray(road, dtype=np.uint8),
                lane=np.ascontiguousarray(lane, dtype=np.uint8),
                symbol=np.ascontiguousarray(symbol, dtype=np.uint8),
                sub=np.ascontiguousarray(sub, dtype=np.uint8),
            )
        tmp_path.replace(task.out_path)
    except (OSError, ValueError):
        tmp_path.unlink(missing_ok=True)
        raise
    return "written"


def collect_tasks(
    datasets: list[str],
    out_dir: Path,
    limit: int,
    skip_reasons: list[str],
    real_root: Path | None = None,
    apollo_stride: int = APOLLO_DEFAULT_STRIDE,
) -> list[CacheTask]:
    """收集待缓存的样本。

    ``real_root`` 覆盖 ``DATASET_ROOTS`` 的父目录：Stage 8 用的是
    ``data/real_datasets/stage8_realfull/{comma10k,bdd100k_seg}`` 这套更大的
    镜像（2400 + 6580，而默认根只有 260 + 420）。掩码格式两边同源
    （2026-11-21 已逐像素核对），所以只需换根，不需要第二套解码器。

    覆盖是**逐域**的：``real_root`` 下没有该域时回退默认根并打印一行，
    因为 rlmd 只有默认根那一份（stage8_realfull 里没有 rlmd）。
    回退必须可见——静默换根会让"用了哪份数据"从日志里消失。
    """
    tasks: list[CacheTask] = []
    for name in datasets:
        if name == CEYMO_DATASET_NAME:
            # CeyMo 是 {train,test}/{images,mask_annotations} 两层布局，
            # 与 rlmd/bdd/comma 的 images/<split> 不同，走自己的遍历器。
            ceymo_root = (Path(real_root) / name
                          if real_root is not None
                          and (Path(real_root) / name).is_dir()
                          else DATASET_ROOTS[name])
            tasks.extend(collect_ceymo_tasks(
                ceymo_root, out_dir, limit, skip_reasons))
            continue
        if name == APOLLO_DATASET_NAME:
            # ApolloScape 的目录契约与另三个域不同（见 collect_apolloscape_tasks），
            # 走自己的遍历器；root 同样支持 real_root 覆盖。
            apollo_root = (Path(real_root) / name
                           if real_root is not None
                           and (Path(real_root) / name).is_dir()
                           else DATASET_ROOTS[name])
            tasks.extend(collect_apolloscape_tasks(
                apollo_root, out_dir, apollo_stride, limit, skip_reasons))
            continue
        if real_root is not None and (Path(real_root) / name).is_dir():
            root = Path(real_root) / name
        else:
            root = DATASET_ROOTS[name]
            if real_root is not None:
                print(f"[root] {name}: 未在 --real-root 下找到，回退默认根 {root}",
                      flush=True)
        if not root.is_dir():
            skip_reasons.append(f"{name}: 数据根目录不存在 ({root})")
            continue
        for split in SPLIT_NAMES:
            img_dir = root / "images" / split
            lab_dir = root / "labels" / split
            if not img_dir.is_dir() or not lab_dir.is_dir():
                skip_reasons.append(
                    f"{name}/{split}: 缺目录 ({img_dir if not img_dir.is_dir() else lab_dir})")
                continue
            samples = DATASET_CLASSES[name](root, split).samples
            if not samples:
                skip_reasons.append(f"{name}/{split}: images/labels 无同名配对样本")
                continue
            picked = samples[:limit] if limit > 0 else samples
            for stem, image_path, label_path in picked:
                tasks.append(CacheTask(
                    dataset=name,
                    split=split,
                    stem=str(stem),
                    image_path=Path(image_path),
                    label_path=Path(label_path),
                    out_path=out_dir / name / split / f"{stem}.npz",
                ))
    return tasks


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="把 RLMD/BDD100K/comma10k 的 train+val 缩放到长边 <= N 并落盘为无压缩 npz 缓存。")
    parser.add_argument("--out-dir", default="data/fast_cache_768",
                        help="缓存根目录（默认 data/fast_cache_768）")
    parser.add_argument("--max-long-side", type=int, default=768,
                        help="缩放后长边上限（默认 768，不放大）")
    parser.add_argument("--datasets", default=",".join(DATASET_NAMES),
                        help="逗号分隔的数据集子集（默认全部三个）")
    parser.add_argument("--limit", type=int, default=0,
                        help="每个 split 只处理前 N 个样本（0 = 全量；2 用于快速自检）")
    parser.add_argument("--workers", type=int, default=6,
                        help="线程数（默认 6，I/O 与 cv2 缩放可并行）")
    parser.add_argument("--real-root", default=None,
                        help="覆盖数据根父目录。指向 "
                             "data/real_datasets/stage8_realfull 可使用 Stage 8 "
                             "的 2400+6580 大镜像（默认根只有 260+420）")
    parser.add_argument("--overwrite", action="store_true",
                        help="覆盖已存在的 npz（默认幂等跳过）")
    parser.add_argument("--apollo-stride", type=int, default=APOLLO_DEFAULT_STRIDE,
                        help=f"ApolloScape 抽帧间隔：每个 (路段, record, camera) "
                             f"内每 N 帧取 1（默认 {APOLLO_DEFAULT_STRIDE}，即 10 Hz "
                             f"视频按 1 Hz 取帧）。只在该域被请求时生效")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    requested = [d.strip() for d in args.datasets.split(",") if d.strip()]
    allowed = (*DATASET_NAMES, APOLLO_DATASET_NAME, CEYMO_DATASET_NAME)
    unknown = [d for d in requested if d not in allowed]
    if unknown:
        print(f"[error] 未知数据集: {', '.join(unknown)}（可选: {', '.join(allowed)}）")
        return 2
    if args.limit < 0:
        print(f"[error] --limit 不能为负: {args.limit}")
        return 2
    if args.workers < 1:
        print(f"[error] --workers 必须 >= 1: {args.workers}")
        return 2
    if args.max_long_side < 32:
        print(f"[error] --max-long-side 过小: {args.max_long_side}")
        return 2
    if args.apollo_stride < 1:
        print(f"[error] --apollo-stride 必须 >= 1: {args.apollo_stride}")
        return 2

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    started = time.perf_counter()
    skip_reasons: list[str] = []
    tasks = collect_tasks(requested, out_dir, args.limit, skip_reasons,
                          real_root=(Path(args.real_root) if args.real_root else None),
                          apollo_stride=args.apollo_stride)
    for reason in skip_reasons:
        print(f"[skip] {reason}")
    if not tasks:
        print("[error] 没有任何可处理的样本，未生成缓存。")
        return 1

    written = 0
    skipped = 0
    failures: list[tuple[CacheTask, str]] = []
    split_started: dict[tuple[str, str], float] = {}
    split_finished: dict[tuple[str, str], float] = {}

    with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
        futures = {}
        for task in tasks:
            key = (task.dataset, task.split)
            split_started.setdefault(key, time.perf_counter())
            futures[pool.submit(build_task, task, args.max_long_side, args.overwrite)] = task

        for future in as_completed(futures):
            task = futures[future]
            key = (task.dataset, task.split)
            try:
                status = future.result()
            except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                # 单张失败只计数，不中断整批；结尾统一汇总并以非零码报告。
                failures.append((task, f"{type(exc).__name__}: {exc}"))
                split_finished[key] = time.perf_counter()
                continue
            split_finished[key] = time.perf_counter()
            if status == "written":
                written += 1
            else:
                skipped += 1

    total_elapsed = time.perf_counter() - started

    print("")
    print("[cache] out_dir=" + str(out_dir) + " max_long_side="
          + str(args.max_long_side) + " workers=" + str(args.workers))
    failures_by_split: dict[tuple[str, str], int] = {}
    planned_by_split: dict[tuple[str, str], int] = {}
    for task in tasks:
        planned_by_split[(task.dataset, task.split)] = \
            planned_by_split.get((task.dataset, task.split), 0) + 1
    for task, _reason in failures:
        key = (task.dataset, task.split)
        failures_by_split[key] = failures_by_split.get(key, 0) + 1
    for name in requested:
        for split in SPLIT_NAMES:
            key = (name, split)
            planned = planned_by_split.get(key, 0)
            if planned == 0:
                continue
            failed = failures_by_split.get(key, 0)
            elapsed = max(0.0, split_finished.get(key, time.perf_counter())
                          - split_started[key])
            print(f"[split] {name}/{split}: {planned - failed}/{planned} samples ready "
                  f"(failed {failed}) in {elapsed:.1f}s")
    print(f"[total] written={written} skipped_existing={skipped} "
          f"failed={len(failures)} elapsed={total_elapsed:.1f}s")

    if failures:
        print("[failures] 以下样本未写入缓存：")
        for task, reason in failures:
            print(f"  - {task.dataset}/{task.split}/{task.stem}: {reason}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
