"""ApolloScape lane segmentation 解码与缓存写入（V4 准备阶段骨架）。

数据**尚未下载**（官方 CDN 当前全部 403，见预注册 §11.1），所以这里不碰
真实数据，只用合成 PNG 验证三件事：

1. **label ID 映射**：API 发布的 PNG 像素值是 ``Label.id``（200-250 离散值），
   **不是** trainId（1-35 连续）。把 PNG 当 trainId 读会让整个子类监督静默
   错位——这是本文件最主要守住的事故。
2. **目录配对**：``Labels_roadNN/`` 与 ``ColorImage_roadNN/`` 必须按**相对
   路径**配对，不能按 stem 全局搜索（多路段会撞同名时间戳）。
3. **抽帧**：``--apollo-stride`` 在每个 (路段, record, camera) 内等间隔取帧，
   而不是全树每 N 个取 1——后者会让某些相机被整段跳过。
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from road_perception.contracts import (  # noqa: E402
    IGNORE_INDEX,
    SUB_ARROW_SYMBOL,
    SUB_CROSSWALK_STOP,
    SUB_DASHED_WHITE,
    SUB_DASHED_YELLOW,
    SUB_NONE,
    SUB_SOLID_WHITE,
    SUB_SOLID_YELLOW,
)
from road_perception.datasets import (  # noqa: E402
    APOLLO_IGNORE_IDS,
    APOLLO_LABEL_TO_SUBCLASS,
    decode_apolloscape_lane,
)

import prepare_fast_cache as P  # noqa: E402


# --------------------------------------------------------------------------
# 1. label ID -> 子类
# --------------------------------------------------------------------------

def test_solid_and_dashed_white_and_yellow_map_correctly():
    lab = np.array([[200, 204, 213, 209]], dtype=np.uint8)
    _road, line, symbol, sub = decode_apolloscape_lane(lab)
    assert sub[0].tolist() == [SUB_SOLID_WHITE, SUB_SOLID_YELLOW,
                               SUB_DASHED_WHITE, SUB_DASHED_YELLOW]
    assert line[0].tolist() == [1, 1, 1, 1]
    assert symbol[0].tolist() == [0, 0, 0, 0]


def test_crosswalk_and_stop_line_go_to_symbol_not_line():
    lab = np.array([[214, 217]], dtype=np.uint8)      # c_wy_z, s_w_s
    _road, line, symbol, sub = decode_apolloscape_lane(lab)
    assert sub[0].tolist() == [SUB_CROSSWALK_STOP, SUB_CROSSWALK_STOP]
    assert symbol[0].tolist() == [1, 1]
    assert line[0].tolist() == [0, 0], "面状符号不能进纵向线通道"


def test_every_arrow_variant_maps_to_arrow_symbol():
    arrows = [202, 220, 221, 222, 231, 224, 225, 226, 230, 228, 229, 233]
    lab = np.array([arrows], dtype=np.uint8)
    _road, line, symbol, sub = decode_apolloscape_lane(lab)
    assert sub[0].tolist() == [SUB_ARROW_SYMBOL] * len(arrows)
    assert symbol[0].tolist() == [1] * len(arrows)
    assert line[0].tolist() == [0] * len(arrows)


def test_label_ids_are_not_train_ids():
    """把 trainId 当 label 读必须解不出东西——这条守住"别用 1..35"的误解。"""
    train_ids = np.arange(1, 36, dtype=np.uint8).reshape(1, -1)
    _road, line, symbol, sub = decode_apolloscape_lane(train_ids)
    assert np.all(sub == IGNORE_INDEX), "trainId 值域不应命中任何 label ID"


def test_void_and_known_non_target_are_definite_negatives():
    # 0=void, 205=减速标线, 212=注意区, 223=其他
    lab = np.array([[0, 205, 212, 223]], dtype=np.uint8)
    _road, line, symbol, sub = decode_apolloscape_lane(lab)
    assert line[0].tolist() == [0, 0, 0, 0]
    assert symbol[0].tolist() == [0, 0, 0, 0]
    assert sub[0].tolist() == [SUB_NONE] * 4


def test_noise_and_ignored_ids_stay_ignore():
    lab = np.array([list(APOLLO_IGNORE_IDS)], dtype=np.uint8)
    _road, line, symbol, sub = decode_apolloscape_lane(lab)
    assert np.all(line == IGNORE_INDEX)
    assert np.all(symbol == IGNORE_INDEX)
    assert np.all(sub == IGNORE_INDEX)


def test_road_is_always_ignore():
    """ApolloScape 无路面语义标注，road 必须全 IGNORE——不能假装 0 或 1。"""
    lab = np.full((4, 4), 200, dtype=np.uint8)
    road, *_ = decode_apolloscape_lane(lab)
    assert np.all(road == IGNORE_INDEX)


def test_unknown_id_is_conservatively_ignore():
    lab = np.array([[199, 240]], dtype=np.uint8)      # 表里没有的离散值
    _road, line, symbol, sub = decode_apolloscape_lane(lab)
    assert np.all(sub == IGNORE_INDEX), "未知 ID 不能猜"
    assert np.all(line == IGNORE_INDEX)
    assert np.all(symbol == IGNORE_INDEX)


def test_three_channel_label_uses_first_channel():
    lab = np.dstack([np.full((2, 2), 200, np.uint8)] * 3)
    _road, line, _symbol, sub = decode_apolloscape_lane(lab)
    assert np.all(sub == SUB_SOLID_WHITE)
    assert np.all(line == 1)


def test_every_mapped_id_is_in_the_documented_table():
    """防漂移：映射表里不能出现未在注释中登记的 ID。"""
    documented = {200, 204, 213, 209, 217, 214, 202, 220, 221, 222,
                  231, 224, 225, 226, 230, 228, 229, 233}
    assert set(APOLLO_LABEL_TO_SUBCLASS) == documented, (
        f"多出 {set(APOLLO_LABEL_TO_SUBCLASS) - documented}，"
        f"少了 {documented - set(APOLLO_LABEL_TO_SUBCLASS)}")


# --------------------------------------------------------------------------
# 2. 目录配对 + 3. 抽帧
# --------------------------------------------------------------------------

def _write_png(path: Path, arr: np.ndarray, colour: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), arr)


def _make_apollo_tree(root: Path, *, n_frames: int = 10, road: str = "road02",
                      record: str = "Record001", camera: str = "Camera 5") -> None:
    """造一棵最小的 ApolloScape 镜像树（两路段 × 一相机）。"""
    for rd in (road, "road03"):
        lab_dir = root / f"Labels_{rd}" / "Labels" / record / camera
        img_dir = root / f"ColorImage_{rd}" / "ColorImage" / record / camera
        for i in range(n_frames):
            stem = f"17000000{i:04d}"
            lab = np.full((16, 24), 0, dtype=np.uint8)
            lab[2:6, 4:20] = 200          # 白实线
            lab[8:12, 4:20] = 214         # 斑马线
            _write_png(lab_dir / f"{stem}.png", lab)
            _write_png(img_dir / f"{stem}.jpg",
                       np.full((16, 24, 3), 90, dtype=np.uint8), colour=True)


def test_collect_pairs_by_relative_path_and_applies_stride(tmp_path: Path):
    root = tmp_path / "apolloscape"
    _make_apollo_tree(root, n_frames=10)
    out = tmp_path / "cache"
    skips: list[str] = []

    tasks = P.collect_apolloscape_tasks(root, out, stride=5, limit=0,
                                        skip_reasons=skips)
    # 2 路段 × 1 相机 × (10 帧 / stride 5) = 4
    assert len(tasks) == 4, [t.stem for t in tasks]
    assert not skips, skips
    # 每个任务都真的找到了同名原图（不是 None / 空路径）
    for t in tasks:
        assert t.image_path.is_file(), t.image_path
        assert t.label_path.is_file(), t.label_path
        assert t.dataset == "apolloscape"
        assert t.out_path.parent.name in ("road02", "road03")


def test_stride_picks_evenly_not_first_n(tmp_path: Path):
    root = tmp_path / "apolloscape"
    _make_apollo_tree(root, n_frames=10)
    tasks = P.collect_apolloscape_tasks(root, tmp_path / "c", stride=5, limit=0,
                                        skip_reasons=[])
    stems = sorted(t.label_path.stem for t in tasks if "road02" in str(t.out_path))
    assert stems == ["170000000000", "170000000005"], (
        f"stride 不是等间隔抽帧：{stems}")


def test_limit_applies_after_stride(tmp_path: Path):
    root = tmp_path / "apolloscape"
    _make_apollo_tree(root, n_frames=10)
    tasks = P.collect_apolloscape_tasks(root, tmp_path / "c", stride=2, limit=1,
                                        skip_reasons=[])
    # 每路段每相机取 1 帧 → 2 路段各 1
    assert len(tasks) == 2


def test_missing_root_is_reported_not_silently_empty(tmp_path: Path):
    skips: list[str] = []
    tasks = P.collect_apolloscape_tasks(tmp_path / "nope", tmp_path / "c",
                                        stride=1, limit=0, skip_reasons=skips)
    assert tasks == []
    assert skips, "根目录缺失必须留下可见原因"


def test_missing_image_counterpart_is_counted(tmp_path: Path):
    root = tmp_path / "apolloscape"
    _make_apollo_tree(root, n_frames=4)
    # 删掉一张原图
    victim = sorted((root / "ColorImage_road02").rglob("*.jpg"))[0]
    victim.unlink()
    skips: list[str] = []
    tasks = P.collect_apolloscape_tasks(root, tmp_path / "c", stride=1, limit=0,
                                        skip_reasons=skips)
    assert len(tasks) == 7, len(tasks)          # 8 - 1
    assert any("找不到原图" in s for s in skips), skips


def test_bad_stride_rejected(tmp_path: Path):
    with pytest.raises(ValueError):
        P.collect_apolloscape_tasks(tmp_path, tmp_path / "c", stride=0,
                                    limit=0, skip_reasons=[])


def test_cache_contract_roundtrip(tmp_path: Path):
    """契约 1：写出 5 个同尺寸 uint8 数组，且能被 FastCacheDataset 读回。"""
    from road_perception.datasets import FastCacheDataset
    from road_perception.contracts import STATUS_MEASURED, SampleQualification

    root = tmp_path / "apolloscape"
    _make_apollo_tree(root, n_frames=2)
    out = tmp_path / "cache"
    tasks = P.collect_apolloscape_tasks(root, out, stride=1, limit=1,
                                        skip_reasons=[])
    assert tasks
    for t in tasks:
        status = P.build_task(t, max_long_side=768, overwrite=False)
        assert status == "written"

    npz = sorted(out.rglob("*.npz"))
    assert npz, "没有写出 npz"
    with np.load(npz[0], allow_pickle=False) as z:
        assert set(z.files) >= {"rgb", "road", "lane", "symbol", "sub"}
        shapes = {z[k].shape[:2] for k in ("road", "lane", "symbol", "sub")}
        assert len(shapes) == 1, "掩码通道尺寸不一致"
        assert z["rgb"].shape[:2] == next(iter(shapes))
        for k in ("rgb", "road", "lane", "symbol", "sub"):
            assert z[k].dtype == np.uint8

    ds = FastCacheDataset(
        out, "road02",
        qual=SampleQualification(line=STATUS_MEASURED, subclass=STATUS_MEASURED),
        out_h=16, out_w=24, seed=0,
    )
    item = ds[0]
    # _pack_tensors 用 "image"（(3,H,W) 张量），不是 "rgb"
    assert item["image"].shape == (3, 16, 24), item["image"].shape
    assert int(item["symbol"].sum()) > 0, "斑马线没有进 symbol 通道"


def test_decoder_surfaces_size_mismatch(tmp_path: Path):
    lab_p = tmp_path / "l.png"
    img_p = tmp_path / "i.jpg"
    cv2.imwrite(str(lab_p), np.zeros((8, 8), np.uint8))
    cv2.imwrite(str(img_p), np.zeros((10, 12, 3), np.uint8))
    with pytest.raises(P.SampleDecodeError):
        P.decode_apolloscape_sample(img_p, lab_p)
