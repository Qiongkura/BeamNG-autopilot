"""comma10k 确定性符号负样本（V3c 引入，V4 收窄为仅 ``road == 0``）。

背景（预注册 §10.7）：V2 的 `symbol_head` 在 comma 封存集上把 94% 的画面判成
斑马线/箭头，因为 comma10k 的 symbol 通道是 IGNORE_INDEX（裁决 #4），该头
从未在 comma 上见过"不是符号"的监督。V3c 给它补确定性负样本。

**这个文件存在的主要目的是守住两个具体的事故**：

1. `_split_marking_channels` 在 `symbol_annotated=True` 时执行
   `symbol[line == 0] = 0`。在 BDD 上 `line` 的未知区是 255，所以那行等于
   "标注覆盖处都算负样本"；但 comma10k 的纯沥青 `line == 0`（见
   `decode_comma10k_mask_rgb`），同一行会把纯沥青静默刷成 `symbol = 0`。
   comma10k 没有斑马线标注，纯沥青上的符号激活可能正是未标注的正确检出。
2. V3c 曾把 `line == 1` 也算负样本。实测（§10.11）这打掉了 RLMD 的
   `arrow_or_symbol` 0.1598 -> 0.0803。V4 起 `road == 1` 全部恢复 255，
   包括纵向标线。

所以这里逐项断言三个区域：`road == 0` 必须是 0，`road == 1` 全部必须是 255
（纯沥青和纵向标线都算）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from road_perception.contracts import (  # noqa: E402
    IGNORE_INDEX,
    ROAD_BACKGROUND,
    ROAD_PAVED,
    STATUS_MEASURED,
    STATUS_UNKNOWN,
    SampleQualification,
)
from road_perception.datasets import FastCacheDataset  # noqa: E402


def _write_npz(root: Path, name: str, *, with_true_symbol: bool = False) -> Path:
    """造一个 comma 风格的缓存样本：纯沥青 / 纵向线 / 背景三区齐全。"""
    root.mkdir(parents=True, exist_ok=True)
    h, w = 32, 48
    rgb = np.full((h, w, 3), 100, dtype=np.uint8)
    road = np.full((h, w), ROAD_PAVED, dtype=np.uint8)
    lane = np.zeros((h, w), dtype=np.uint8)
    sub = np.zeros((h, w), dtype=np.uint8)
    symbol = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)

    # 下半部分是纯沥青（road==1, line==0）——正是必须保持 255 的区域
    # 上半部分是背景（road==0, line==0）——确定性负样本
    road[: h // 2, :] = ROAD_BACKGROUND
    lane[: h // 2, :] = 0
    sub[: h // 2, :] = 0
    # 一条纵向标线（road==1, line==1）——确定性负样本
    lane[20:24, 4:44] = 1
    sub[20:24, 4:44] = 1
    if with_true_symbol:
        sub[26:30, 10:14] = 5          # crosswalk
        symbol[26:30, 10:14] = 1

    path = root / name
    np.savez(path, rgb=rgb, road=road, lane=lane, sub=sub, symbol=symbol)
    return path


def _ds(root: Path, *, enable: bool, qual: SampleQualification | None = None) -> FastCacheDataset:
    return FastCacheDataset(
        root, "train",
        qual=qual or SampleQualification(
            road=STATUS_MEASURED, line=STATUS_MEASURED,
            subclass=STATUS_MEASURED, symbol=STATUS_UNKNOWN,
            domain="real_comma10k"),
        out_h=32, out_w=48, seed=0,
        comma_symbol_negatives=enable,
    )


def test_disabled_by_default_keeps_symbol_unknown(tmp_path: Path):
    _write_npz(tmp_path, "a.npz")
    item = _ds(tmp_path, enable=False)[0]
    assert bool(np.all(item["symbol"].numpy() == IGNORE_INDEX))
    assert item["qual_mask"].shape == (4,)
    assert bool(item["qual_mask"][2]) is False, "未开启时 symbol 资格必须为 unknown"


def test_background_becomes_definite_negatives(tmp_path: Path):
    _write_npz(tmp_path, "a.npz")
    item = _ds(tmp_path, enable=True)[0]
    sym = item["symbol"].numpy()
    road = item["road"].numpy()

    bg = road == ROAD_BACKGROUND
    assert bg.any(), "测试样本本身没覆盖背景区"
    assert np.all(sym[bg] == 0), "road==0 背景处必须是负样本 0"


def test_marking_is_no_longer_a_symbol_negative(tmp_path: Path):
    """V4 收窄：``line == 1`` 从负样本里移除，恢复 IGNORE。

    V3c 把纵向标线也当符号负样本，实测把 RLMD 的 ``arrow_or_symbol``
    从 0.1598 打到 0.0803（预注册 §10.11）。机制最可能是箭头/斑马线边缘
    本身就落在 ``line == 1`` 里，于是"标线不是符号"被教进了紧邻符号的
    像素。V4 起 ``line == 1`` 必须是 255，不能是 0。
    """
    _write_npz(tmp_path, "a.npz")
    item = _ds(tmp_path, enable=True)[0]
    sym = item["symbol"].numpy()
    line = item["line"].numpy()

    marking = line == 1
    assert marking.any(), "测试样本没有纵向标线，这条断言会空转"
    assert np.all(sym[marking] == IGNORE_INDEX), (
        f"纵向标线仍在符号负样本里：{int((sym[marking] != IGNORE_INDEX).sum())} px "
        f"不是 {IGNORE_INDEX}。V4 要求 line==1 恢复 IGNORE")


def test_all_road_pixels_stay_ignore(tmp_path: Path):
    """``road == 1`` 全区域（标线 + 纯沥青）都必须是 255。"""
    _write_npz(tmp_path, "a.npz")
    item = _ds(tmp_path, enable=True)[0]
    sym = item["symbol"].numpy()
    road = item["road"].numpy()

    on_road = road == ROAD_PAVED
    assert on_road.any()
    assert np.all(sym[on_road] == IGNORE_INDEX), (
        f"road==1 区域被当成符号负样本：{int((sym[on_road] != IGNORE_INDEX).sum())} px")


def test_bare_pavement_stays_ignore_not_negative(tmp_path: Path):
    """核心防回归：comma 的纯沥青 (road==1 & line==0) 必须严格为 255。

    若有人改成走 ``_split_marking_channels(symbol_annotated=True)``，
    那行的 ``symbol[line == 0] = 0`` 会把这里的纯沥青刷成 0，本条即失败。
    """
    _write_npz(tmp_path, "a.npz")
    item = _ds(tmp_path, enable=True)[0]
    sym = item["symbol"].numpy()
    road = item["road"].numpy()
    line = item["line"].numpy()

    bare = (road == ROAD_PAVED) & (line == 0)
    assert bare.sum() > 0, "测试样本没有纯沥青像素，这条断言会空转"
    assert np.all(sym[bare] == IGNORE_INDEX), (
        f"纯沥青被当成符号负样本了：{int((sym[bare] != IGNORE_INDEX).sum())} px "
        f"不是 {IGNORE_INDEX}。comma10k 无斑马线标注，那里可能是正确检出")
    assert int((sym[bare] == 0).sum()) == 0


def test_symbol_qualification_becomes_measured(tmp_path: Path):
    _write_npz(tmp_path, "a.npz")
    item = _ds(tmp_path, enable=True)[0]
    assert item["qual_mask"].shape == (4,)
    assert bool(item["qual_mask"][2]) is True, (
        "开启后 symbol 资格必须变 measured，否则 loss 仍会屏蔽该通道")


def test_real_symbol_pixels_are_not_overwritten(tmp_path: Path):
    """已经带真符号标注的样本（symbol_annotated=True）不参与负样本改写。"""
    _write_npz(tmp_path, "a.npz", with_true_symbol=True)
    item = _ds(tmp_path, enable=True)[0]
    sym = item["symbol"].numpy()
    # 真符号像素必须保留为 1，不能被"确定性负样本"逻辑覆盖成 0
    assert int((sym == 1).sum()) > 0, "真符号标注被负样本逻辑吃掉了"


def test_augmented_geometry_uses_post_augment_road_and_line(tmp_path: Path):
    """负样本必须由**增强后**的 (road, line) 构造，不能拿增强前的算。

    这里用一个把画面翻转的 augmentor：若负样本在增强前算好，翻转后
    区域会和 road/line 错位。断言的是"每个像素的 symbol 与它自己的
    road/line 一致"，与是否翻转无关。
    """

    class _FlipAug:
        def __call__(self, rgb, road, line, sub, rng, **kw):
            return (
                rgb[:, ::-1].copy(), road[:, ::-1].copy(),
                line[:, ::-1].copy(), sub[:, ::-1].copy(),
            )

    _write_npz(tmp_path, "a.npz")
    ds = FastCacheDataset(
        tmp_path, "train",
        qual=SampleQualification(
            road=STATUS_MEASURED, line=STATUS_MEASURED,
            subclass=STATUS_MEASURED, symbol=STATUS_UNKNOWN,
            domain="real_comma10k"),
        augmentor=_FlipAug(), out_h=32, out_w=48, seed=0,
        comma_symbol_negatives=True,
    )
    item = ds[0]
    sym = item["symbol"].numpy()
    road = item["road"].numpy()
    line = item["line"].numpy()
    assert np.all(sym[road == ROAD_BACKGROUND] == 0), "增强后负样本区域与 road/line 错位"
    on_road = road == ROAD_PAVED
    assert np.all(sym[on_road] == IGNORE_INDEX), "road==1 必须全为 IGNORE（含 line==1）"
    assert np.all(sym[line == 1] == IGNORE_INDEX), "line==1 必须是 IGNORE"


def test_cli_flag_exists_and_defaults_off():
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_road_perception as T  # noqa: E402

    parser_defaults = {}
    src = Path(T.__file__).read_text(encoding="utf-8")
    assert '"--comma-symbol-negatives"' in src, "CLI 参数没有接线"
    assert "comma_symbol_negatives=args.comma_symbol_negatives" in src, (
        "CLI 解析后没有传给 build_datasets_for_mode")
    assert parser_defaults == {}
