"""CeyMo 解码与缓存往返（V4），重点是**防污染契约**。

CeyMo 只标地面符号：没有路面，也没有纵向车道线。用错方式接入会静默毁掉
两个已有头：

* 把未标注的路面当 ``road=0`` 背景 → 教 ``road_head`` "路面不是路面"；
* 把未标注的纵向白/黄线当 ``lane=0`` 负例 → 直接打压 ``line_head``，
  而 ``line_head`` 是这一轮唯一还在涨的指标。

因此 ``road`` / ``lane`` 必须全 255，只让 ``symbol`` / ``sub`` 携带监督。
本文件把这条契约按通道逐个断言，并检查缓存往返后 ``qual_mask`` 真的是
``[F, F, T, T]``。
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from road_perception.contracts import (  # noqa: E402
    IGNORE_INDEX,
    STATUS_MEASURED,
    STATUS_UNKNOWN,
    SUB_ARROW_SYMBOL,
    SUB_CROSSWALK_STOP,
    SUB_NONE,
    SampleQualification,
)
from road_perception.datasets import (  # noqa: E402
    CEYMO_COLOR_TO_SUBCLASS,
    FastCacheDataset,
    decode_ceymo_mask_rgb,
)

import prepare_fast_cache as P  # noqa: E402

# README 的 11 类色表（RGB）
PC = (255, 255, 0)        # 斑马线
JB = (255, 255, 51)       # 路口网格
SA = (255, 0, 255)        # 直行箭头
LA = (255, 102, 178)      # 左转箭头
DM = (178, 102, 255)      # 菱形


def _mask(h: int = 20, w: int = 30) -> np.ndarray:
    """黑底 + 三块前景：斑马线、路口网格、直行箭头。"""
    m = np.zeros((h, w, 3), dtype=np.uint8)
    m[2:6, 2:10] = PC
    m[8:12, 2:10] = JB
    m[14:18, 18:26] = SA
    return m


# --------------------------------------------------------------------------
# 1. 防污染：road / lane 必须全 255
# --------------------------------------------------------------------------

def test_road_is_all_ignore():
    road, *_ = decode_ceymo_mask_rgb(_mask())
    assert np.all(road == IGNORE_INDEX), (
        "CeyMo 没有路面标注，road 必须是 255；填 0/1 会污染 road_head")


def test_lane_is_all_ignore_not_zero():
    """核心防回归：lane 全 255。填 0 会把真实纵向线当负例打压 line_head。"""
    _road, lane, _symbol, _sub = decode_ceymo_mask_rgb(_mask())
    assert np.all(lane == IGNORE_INDEX), (
        f"lane 有 {int((lane != IGNORE_INDEX).sum())} px 不是 255 —— "
        "CeyMo 未标纵向线，标 0 就是伪造负例")
    assert int((lane == 0).sum()) == 0


# --------------------------------------------------------------------------
# 2. symbol / sub
# --------------------------------------------------------------------------

def test_symbol_foreground_is_one_and_background_is_zero():
    _road, _lane, symbol, _sub = decode_ceymo_mask_rgb(_mask())
    fg = np.any(_mask() != 0, axis=2)
    assert np.all(symbol[fg] == 1), "前景必须全 1"
    assert np.all(symbol[~fg] == 0), "背景必须全 0（CeyMo 是全帧标注）"


def test_sub_background_stays_ignore_not_none():
    """核心防回归：``symbol == 0`` 的背景必须 255，不能是 SUB_NONE。

    背景里压着未标注的纵向白/黄线；标成 SUB_NONE 等于告诉模块
    "这些像素确定不是任何漆"，与这些像素真实存在的漆相矛盾。
    """
    _road, _lane, symbol, sub = decode_ceymo_mask_rgb(_mask())
    bg = symbol == 0
    assert bg.any()
    assert np.all(sub[bg] == IGNORE_INDEX), (
        f"背景 sub 有 {int((sub[bg] != IGNORE_INDEX).sum())} px 不是 255")
    assert int((sub[bg] == SUB_NONE).sum()) == 0


def test_pc_and_jb_map_to_crosswalk_class():
    _road, _lane, _symbol, sub = decode_ceymo_mask_rgb(_mask())
    assert sub[3, 5] == SUB_CROSSWALK_STOP, "PC 斑马线"
    assert sub[9, 5] == SUB_CROSSWALK_STOP, "JB 路口网格"


def test_arrows_and_other_symbols_map_to_arrow_class():
    _road, _lane, _symbol, sub = decode_ceymo_mask_rgb(_mask())
    assert sub[15, 20] == SUB_ARROW_SYMBOL, "SA 直行箭头"
    for colour, cls in ((LA, SUB_ARROW_SYMBOL), (DM, SUB_ARROW_SYMBOL)):
        m = np.zeros((4, 4, 3), np.uint8)
        m[1:3, 1:3] = colour
        assert decode_ceymo_mask_rgb(m)[3][2, 2] == cls


def test_all_eleven_documented_colours_are_mapped():
    """防漂移：README 的 11 类颜色必须一个不少，且只落 5 或 6。"""
    documented = {
        (0, 255, 255), (0, 128, 255), (178, 102, 255), (255, 255, 51),
        (255, 102, 178), (255, 255, 0), (255, 0, 127), (255, 0, 255),
        (0, 255, 0), (255, 128, 0), (255, 0, 0),
    }
    assert set(CEYMO_COLOR_TO_SUBCLASS) == documented, (
        f"多 {set(CEYMO_COLOR_TO_SUBCLASS) - documented}，"
        f"少 {documented - set(CEYMO_COLOR_TO_SUBCLASS)}")
    assert set(CEYMO_COLOR_TO_SUBCLASS.values()) <= {
        SUB_CROSSWALK_STOP, SUB_ARROW_SYMBOL}


def test_greyscale_mask_is_conservatively_all_ignore():
    road, lane, symbol, sub = decode_ceymo_mask_rgb(
        np.zeros((5, 5), dtype=np.uint8))
    for arr in (road, lane, symbol, sub):
        assert np.all(arr == IGNORE_INDEX)


# --------------------------------------------------------------------------
# 3. 缓存往返 + qual_mask == [F, F, T, T]
# --------------------------------------------------------------------------

def _write_ceymo_tree(root: Path, n: int = 3) -> None:
    for split in ("train", "test"):
        img_dir = root / split / "images"
        mask_dir = root / split / "mask_annotations"
        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            stem = f"{split}_img{i:03d}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"),
                        np.full((20, 30, 3), 95, np.uint8))
            cv2.imwrite(str(mask_dir / f"{stem}.png"), _mask())


def test_collect_pairs_train_and_test(tmp_path: Path):
    root = tmp_path / "ceymo"
    _write_ceymo_tree(root, n=3)
    skips: list[str] = []
    tasks = P.collect_ceymo_tasks(root, tmp_path / "c", limit=0,
                                  skip_reasons=skips)
    assert len(tasks) == 6, [t.stem for t in tasks]
    assert {t.split for t in tasks} == {"train", "test"}
    assert not skips, skips
    for t in tasks:
        assert t.image_path.is_file() and t.label_path.is_file()


def test_missing_mask_is_reported(tmp_path: Path):
    root = tmp_path / "ceymo"
    _write_ceymo_tree(root, n=2)
    victim = sorted((root / "train" / "mask_annotations").glob("*.png"))[0]
    victim.unlink()
    skips: list[str] = []
    tasks = P.collect_ceymo_tasks(root, tmp_path / "c", limit=0,
                                  skip_reasons=skips)
    assert len(tasks) == 3
    assert any("缺分割 mask" in s for s in skips), skips


def test_cache_roundtrip_preserves_the_pollution_contract(tmp_path: Path):
    root = tmp_path / "ceymo"
    _write_ceymo_tree(root, n=2)
    out = tmp_path / "cache"
    tasks = P.collect_ceymo_tasks(root, out, limit=0, skip_reasons=[])
    for t in tasks:
        assert P.build_task(t, max_long_side=768, overwrite=False) == "written"

    npz = sorted((out / "ceymo" / "train").glob("*.npz"))
    assert npz
    with np.load(npz[0], allow_pickle=False) as z:
        assert np.all(z["road"] == IGNORE_INDEX)
        assert np.all(z["lane"] == IGNORE_INDEX), "缓存里 lane 必须是 255"
        assert z["symbol"].max() == 1 and z["symbol"].min() == 0
        bg = z["symbol"] == 0
        assert np.all(z["sub"][bg] == IGNORE_INDEX)


def test_qual_mask_is_false_false_true_true(tmp_path: Path):
    """最终契约：路/线两条通道不参与 loss，符号与子类参与。"""
    root = tmp_path / "ceymo"
    _write_ceymo_tree(root, n=2)
    out = tmp_path / "cache"
    for t in P.collect_ceymo_tasks(root, out, limit=0, skip_reasons=[]):
        P.build_task(t, max_long_side=768, overwrite=False)

    ds = FastCacheDataset(
        out / "ceymo", "train",
        qual=SampleQualification(
            road=STATUS_UNKNOWN, line=STATUS_UNKNOWN,
            symbol=STATUS_MEASURED, subclass=STATUS_MEASURED,
            domain="real_ceymo"),
        out_h=20, out_w=30, seed=0,
    )
    item = ds[0]
    mask = [bool(v) for v in item["qual_mask"].tolist()]
    assert mask == [False, False, True, True], (
        f"qual_mask 应为 [F,F,T,T] (road,line,symbol,subclass)，实得 {mask}")
    assert item["qual_mask"].shape == (4,)


def test_augmented_ceymo_sample_does_not_gain_fake_lane_negatives(tmp_path: Path):
    """增强路径也要守住：翻转/缩放后 lane 仍全 255。"""
    from road_perception.augmentations import CrossDomainAugmentor

    root = tmp_path / "ceymo"
    _write_ceymo_tree(root, n=2)
    out = tmp_path / "cache"
    for t in P.collect_ceymo_tasks(root, out, limit=0, skip_reasons=[]):
        P.build_task(t, max_long_side=768, overwrite=False)

    ds = FastCacheDataset(
        out / "ceymo", "train",
        qual=SampleQualification(
            road=STATUS_UNKNOWN, line=STATUS_UNKNOWN,
            symbol=STATUS_MEASURED, subclass=STATUS_MEASURED,
            domain="real_ceymo"),
        augmentor=CrossDomainAugmentor(out_h=20, out_w=30),
        out_h=20, out_w=30, seed=1,
    )
    item = ds[0]
    assert bool(item["qual_mask"][1]) is False
