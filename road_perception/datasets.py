"""多源异构道路数据集适配器与配额均衡采样器（RLMD + BDD100K + BeamNG）。

严格执行通道资格契约（Channel Qualification）：
1. ``RLMDDataset``（MIT 许可，25 类精细标线）：
   ``ROAD=unknown``（不惩罚未标沥青），``LINE=measured``，``SUBCLASS=measured``；
2. ``BDD100KSegDataset``（BDD100K 研究许可，19 类街景）：
   ``ROAD=measured``（0->paved_road, 1->curb_or_sidewalk），``LINE=unknown``，``SUBCLASS=unknown``；
3. ``BeamNGSegDataset``（引擎真值）：
   自动识别冻结的 14 个「无铺装草地目录」（``T16_NO_ROAD_SURFACE_PREREG``），
   将其 ``ROAD`` 降为 ``unknown`` 而保留 ``LINE/SUBCLASS``，其余 57 个正常目录三通道全 ``measured``；
   同时提供 ``stratified_beamng_split`` 按地图与白/黄材质分层切分，根治验证集白线帧=0 盲区。
"""
from __future__ import annotations

import glob
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .augmentations import CrossDomainAugmentor, resize_sample_fixed
from .contracts import (
    IGNORE_INDEX,
    ROAD_BACKGROUND,
    ROAD_CURB_SIDEWALK,
    ROAD_PAVED,
    STATUS_MEASURED,
    STATUS_UNKNOWN,
    SUB_ARROW_SYMBOL,
    SUB_CROSSWALK_STOP,
    SUB_DASHED_WHITE,
    SUB_DASHED_YELLOW,
    SUB_NONE,
    SUB_SOLID_WHITE,
    SUB_SOLID_YELLOW,
    SampleQualification,
)

# 预注册冻结的 14 个无路面目录后缀（见 docs/T16_NO_ROAD_SURFACE_PREREG_20261117.md）
FROZEN_NO_ROAD_SUFFIXES = frozenset((
    "t16_east_expand_export_20261102_off20/m5auto_a2_known_line_a2s0",
    "t16_east_expand_export_20261102_off65/m5auto_a0_known_line_a0s0",
    "t16_utah2_export_20261101/m5auto_a3_known_line_a3s0",
    "t16_utah2_export_20261101_offset5/m5auto_a4_known_line_a4s0",
    "t16_utah_expand_export_20261102_offset15/m5auto_a2_known_line_a2s0",
    "t16_utah_expand_export_20261102_offset20/m5auto_a4_known_line_a4s0",
    "t16_utah_expand_export_20261102_offset30/m5auto_a1_known_line_a1s0",
    "t16_utah_strengthen_export_20261102_off0/m5auto_a3_known_line_a3s0",
    "t16_utah_strengthen_export_20261102_off5/m5auto_a4_known_line_a4s0",
    "t16_west_coast_usa_10x_export_20261102_off75/m5auto_a0_known_line_a0s0",
    "t16_west_expand_export_20261102_off35/m5auto_a2_known_line_a2s0",
    "t16_west_expand_export_20261102_off45/m5auto_a3_known_line_a3s0",
    "t16_west_expand_export_20261102_off50/m5auto_a4_known_line_a4s0",
    "t16_west_export_20261102_off20/m5auto_a0_known_line_a0s0",
))

# RLMD 25 类精确 RGB 调色板 -> 统一 7 类子语义映射
RLMD_RGB_TO_SUBCLASS: list[tuple[tuple[int, int, int], int]] = [
    ((237, 28, 36), SUB_SOLID_WHITE),       # 4: solid single white
    ((136, 0, 21), SUB_SOLID_WHITE),        # 7: solid double white
    ((181, 230, 29), SUB_DASHED_WHITE),     # 9: dashed single white
    ((163, 73, 164), SUB_SOLID_YELLOW),     # 5: solid single yellow
    ((112, 146, 190), SUB_SOLID_YELLOW),    # 8: solid double yellow
    ((153, 217, 234), SUB_DASHED_YELLOW),   # 10: dashed single yellow
    ((255, 242, 0), SUB_CROSSWALK_STOP),    # 1: box junction
    ((34, 117, 76), SUB_CROSSWALK_STOP),    # 2: crosswalk
    ((61, 72, 204), SUB_CROSSWALK_STOP),    # 3: stop line
    ((185, 122, 87), SUB_ARROW_SYMBOL),     # 6: solid single red
    ((158, 159, 76), SUB_ARROW_SYMBOL),     # 11: left arrow
    ((121, 138, 134), SUB_ARROW_SYMBOL),    # 12: straight arrow
    ((41, 64, 96), SUB_ARROW_SYMBOL),       # 13: right arrow
    ((7, 102, 146), SUB_ARROW_SYMBOL),      # 14: left straight arrow
    ((247, 153, 255), SUB_ARROW_SYMBOL),    # 15: right straight arrow
    ((255, 204, 153), SUB_ARROW_SYMBOL),    # 16: channelizing line
    ((155, 255, 153), SUB_ARROW_SYMBOL),    # 17: motor prohibited
    ((255, 153, 173), SUB_ARROW_SYMBOL),    # 18: slow
    ((230, 224, 147), SUB_ARROW_SYMBOL),    # 19: motor priority lane
    ((35, 27, 87), SUB_ARROW_SYMBOL),       # 20: motor waiting zone
    ((193, 158, 155), SUB_ARROW_SYMBOL),    # 21: left turn box
    ((109, 29, 78), SUB_ARROW_SYMBOL),      # 22: motor icon
    ((3, 164, 204), SUB_ARROW_SYMBOL),      # 23: bike icon
    ((175, 157, 185), SUB_ARROW_SYMBOL),    # 24: parking lot
]


def _build_rlmd_color_lut() -> dict[int, int]:
    """将 RGB 打包成 24-bit 整数查找表，向量化毫秒级解码 1080p 标注图。"""
    lut: dict[int, int] = {0: SUB_NONE}
    for (r, g, b), sub_id in RLMD_RGB_TO_SUBCLASS:
        code = (int(r) << 16) | (int(g) << 8) | int(b)
        lut[code] = int(sub_id)
    return lut


_RLMD_CODE_MAP = _build_rlmd_color_lut()


def decode_rlmd_mask_rgb(mask_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """将 RLMD RGB 彩色掩码 ``(H, W, 3)`` 解码为 ``(line_u8, subclass_u8)``。"""
    arr = np.asarray(mask_rgb, dtype=np.int32)
    codes = (arr[:, :, 0] << 16) | (arr[:, :, 1] << 8) | arr[:, :, 2]
    sub = np.zeros(codes.shape, dtype=np.uint8)
    for code, sub_id in _RLMD_CODE_MAP.items():
        if code != 0:
            sub[codes == code] = sub_id
    # 任何非零未知前景仍归入可见标线与符号类，不漏真值
    unmapped_fg = (codes != 0) & (sub == 0)
    sub[unmapped_fg] = SUB_ARROW_SYMBOL
    line = (sub > 0).astype(np.uint8)
    return line, sub


def decode_bdd100k_train_id(train_id: np.ndarray) -> np.ndarray:
    """将 BDD100K ``train_id`` 映射为 3 类道路掩码（0=背景, 1=铺装路面, 2=路缘/人行道, 255=ignore）。"""
    tid = np.asarray(train_id, dtype=np.uint8)
    road = np.zeros_like(tid, dtype=np.uint8)
    road[tid == 0] = ROAD_PAVED
    road[tid == 1] = ROAD_CURB_SIDEWALK
    road[tid == IGNORE_INDEX] = IGNORE_INDEX
    return road


def decode_bdd100k_offroad_negatives(
    train_id: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """提取 BDD100K 中的确定性非标线硬负样本：
    建筑(2)、围墙(3)、栅栏(4)、灯杆(5)、红绿灯(6)、路牌(7)、树木植被(8)、土坡(9)、
    天空(10)、行人骑手(11-12)、机动车非机动车(13-18) 物理上绝不可能是地面标线 (line=0)；
    仅路面(0)、人行道(1)与未标区(255)因未标油漆设为 IGNORE_INDEX。
    """
    tid = np.asarray(train_id, dtype=np.uint8)
    is_offroad_obj = (tid >= 2) & (tid <= 18)
    line = np.full(tid.shape, IGNORE_INDEX, dtype=np.uint8)
    sub = np.full(tid.shape, IGNORE_INDEX, dtype=np.uint8)
    line[is_offroad_obj] = 0
    sub[is_offroad_obj] = SUB_NONE
    return line, sub


def decode_comma10k_mask_rgb(
    rgb: np.ndarray, mask_rgb: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """解码 comma10k 全景标注图（含真实夜间/雨天/眩光/车头遮挡）：
    * (64, 32, 32)  #402020 -> 铺装路面 (road=1, line=0)
    * (255, 0, 0)   #ff0000 -> 可见车道标线 (road=1, line=1)
    * (128, 128, 96)#808060 -> 不可行驶背景：树木/建筑/天空/灯杆/路外 (road=0, line=0)
    * (0, 255, 102) #00ff66 -> 动态车辆/自行车/行人 (road=0, line=0)
    * (204, 0, 255) #cc00ff -> 自车车头/把手/后视镜遮挡 (road=0, line=0)
    """
    m = np.asarray(mask_rgb, dtype=np.int32)
    codes = (m[:, :, 0] << 16) | (m[:, :, 1] << 8) | m[:, :, 2]

    c_road = (64 << 16) | (32 << 8) | 32
    c_line = (255 << 16) | (0 << 8) | 0
    c_undriv = (128 << 16) | (128 << 8) | 96
    c_mov = (0 << 16) | (255 << 8) | 102
    c_ego = (204 << 16) | (0 << 8) | 255

    is_r = (codes == c_road) | (codes == c_line)
    is_l = codes == c_line
    is_bg = (codes == c_undriv) | (codes == c_mov) | (codes == c_ego)

    # `known` == codes in {road, line, undriv, mov, ego} == is_r | is_bg.
    # Written as the union of the masks we already need instead of np.isin:
    # np.isin sorts/hashes the whole (H*W) code array per call, which was the
    # dominant cost of a cold sample load on 1920x1080 masks.
    known = is_r | is_bg
    road = np.full(codes.shape, IGNORE_INDEX, dtype=np.uint8)
    line = np.full(codes.shape, IGNORE_INDEX, dtype=np.uint8)
    sub = np.full(codes.shape, IGNORE_INDEX, dtype=np.uint8)

    road[is_r] = ROAD_PAVED
    road[is_bg] = ROAD_BACKGROUND
    line[known & ~is_l] = 0
    line[is_l] = 1
    sub[known & ~is_l] = SUB_NONE

    if np.any(is_l):
        # 仅在色度特征极其明确时标注白/黄子类，模糊/夜灯偏色标线置 IGNORE 不强猜
        r_ch = rgb[:, :, 0].astype(np.float32)
        g_ch = rgb[:, :, 1].astype(np.float32)
        b_ch = rgb[:, :, 2].astype(np.float32)
        rb = r_ch - b_ch
        chroma = np.maximum(np.maximum(r_ch, g_ch), b_ch) - np.minimum(np.minimum(r_ch, g_ch), b_ch)
        sure_white = is_l & (chroma <= 22.0) & (rb <= 12.0)
        sure_yellow = is_l & (rb >= 32.0) & (r_ch >= 90.0)
        sub[sure_white] = SUB_SOLID_WHITE
        sub[sure_yellow] = SUB_SOLID_YELLOW
    return road, line, sub


def is_beamng_no_road_dir(run_dir: str | Path) -> bool:
    """检查 BeamNG 目录是否属于预注册冻结的 14 个无铺装草地目录。"""
    norm = Path(run_dir).as_posix().rstrip("/")
    if norm.endswith("/front_main"):
        norm = norm[: -len("/front_main")]
    return any(norm.endswith(suf) for suf in FROZEN_NO_ROAD_SUFFIXES)


def derive_beamng_subclass(rgb: np.ndarray, label: np.ndarray) -> np.ndarray:
    """在 BeamNG 真值标线像素 ``label == 2`` 上由材质色差推导白/黄子类别。

    间隔带 ``10 < R - B < 15`` 标记为 ``IGNORE_INDEX``（遵循材质平衡预注册“间隔带不猜”原则）。
    """
    lab = np.asarray(label, dtype=np.uint8)
    sub = np.zeros_like(lab, dtype=np.uint8)
    sub[lab == IGNORE_INDEX] = IGNORE_INDEX
    is_line = lab == 2
    if not np.any(is_line):
        return sub
    r = rgb[:, :, 0].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    rb = r - b
    white = is_line & (rb <= 10.0)
    yellow = is_line & (rb >= 15.0)
    ambiguous = is_line & ~white & ~yellow
    sub[white] = SUB_SOLID_WHITE
    sub[yellow] = SUB_SOLID_YELLOW
    sub[ambiguous] = IGNORE_INDEX
    return sub


def _pack_tensors(
    rgb: np.ndarray,
    road: np.ndarray,
    line: np.ndarray,
    sub: np.ndarray,
    qual: SampleQualification,
) -> dict:
    img_t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
    q_tuple = qual.mask_tuple()
    return {
        "image": img_t,
        "road": torch.from_numpy(np.ascontiguousarray(road)).long(),
        "line": torch.from_numpy(np.ascontiguousarray(line)).long(),
        "subclass": torch.from_numpy(np.ascontiguousarray(sub)).long(),
        "qual_mask": torch.tensor(q_tuple, dtype=torch.bool),
        "domain": qual.domain,
        "source_id": qual.source_id,
    }


def _downscale_for_cache(
    rgb: np.ndarray,
    road: np.ndarray,
    line: np.ndarray,
    sub: np.ndarray,
    max_side: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not max_side or max(rgb.shape[:2]) <= int(max_side):
        return rgb, road, line, sub
    sc = float(max_side) / float(max(rgb.shape[:2]))
    nh = max(32, int(round(rgb.shape[0] * sc)))
    nw = max(32, int(round(rgb.shape[1] * sc)))
    return (
        cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA),
        cv2.resize(road, (nw, nh), interpolation=cv2.INTER_NEAREST),
        cv2.resize(line, (nw, nh), interpolation=cv2.INTER_NEAREST),
        cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_NEAREST),
    )


class RLMDDataset(Dataset):
    """RLMD 真实道路标线分割数据集适配器。"""

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        *,
        out_h: int = 384,
        out_w: int = 512,
        augmentor: CrossDomainAugmentor | None = None,
        seed: int = 42,
        cache_max_side: int | None = None,
        cache_in_ram: bool = True,
    ):
        self.root = Path(root_dir)
        self.split = split
        self.out_h = int(out_h)
        self.out_w = int(out_w)
        self.augmentor = augmentor
        self.seed = int(seed)
        self.epoch = 0
        self.cache_max_side = cache_max_side
        self.cache_in_ram = bool(cache_in_ram)
        self._cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        img_dir = self.root / "images" / split
        lab_dir = self.root / "labels" / split
        imgs = {p.stem: p for p in sorted(img_dir.glob("*.*")) if p.is_file()}
        labs = {p.stem: p for p in sorted(lab_dir.glob("*.png")) if p.is_file()}
        stems = sorted(set(imgs) & set(labs))
        self.samples = [(s, imgs[s], labs[s]) for s in stems]

    def __len__(self) -> int:
        return len(self.samples)

    def _load_raw(self, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        use_cache = self.cache_in_ram and self.cache_max_side is not None
        if use_cache and idx in self._cache:
            return self._cache[idx]
        _stem, ip, lp = self.samples[idx]
        bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        lab_bgr = cv2.imread(str(lp), cv2.IMREAD_COLOR)
        if bgr is None or lab_bgr is None:
            raise RuntimeError(f"RLMD 图像读取失败: {ip} / {lp}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lab_rgb = cv2.cvtColor(lab_bgr, cv2.COLOR_BGR2RGB)
        line, sub = decode_rlmd_mask_rgb(lab_rgb)
        road = np.full(line.shape, IGNORE_INDEX, dtype=np.uint8)
        item = _downscale_for_cache(rgb, road, line, sub, self.cache_max_side)
        if use_cache:
            self._cache[idx] = item
        return item

    def __getitem__(self, idx: int) -> dict:
        stem, _ip, _lp = self.samples[idx]
        rgb, road, line, sub = self._load_raw(idx)
        if self.augmentor is not None:
            rng = np.random.default_rng(self.seed * 100003 + self.epoch * 7919 + idx)
            rgb, road, line, sub = self.augmentor(rgb, road, line, sub, rng)
        else:
            rgb, road, line, sub = resize_sample_fixed(
                rgb, road, line, sub, self.out_h, self.out_w
            )
        qual = SampleQualification(
            road=STATUS_UNKNOWN,
            line=STATUS_MEASURED,
            subclass=STATUS_MEASURED,
            domain="real_rlmd",
            source_id=f"rlmd:{self.split}:{stem}",
        )
        return _pack_tensors(rgb, road, line, sub, qual)


class BDD100KSegDataset(Dataset):
    """BDD100K 真实街景可行驶路面/路缘语义分割数据集适配器。"""

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        *,
        out_h: int = 384,
        out_w: int = 512,
        augmentor: CrossDomainAugmentor | None = None,
        seed: int = 42,
        cache_max_side: int | None = None,
        cache_in_ram: bool = True,
    ):
        self.root = Path(root_dir)
        self.split = split
        self.out_h = int(out_h)
        self.out_w = int(out_w)
        self.augmentor = augmentor
        self.seed = int(seed)
        self.epoch = 0
        self.cache_max_side = cache_max_side
        self.cache_in_ram = bool(cache_in_ram)
        self._cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        img_dir = self.root / "images" / split
        lab_dir = self.root / "labels" / split
        imgs = {p.stem: p for p in sorted(img_dir.glob("*.jpg")) if p.is_file()}
        labs = {
            p.stem[: -len("_train_id")]: p
            for p in sorted(lab_dir.glob("*_train_id.png"))
            if p.is_file()
        }
        stems = sorted(set(imgs) & set(labs))
        self.samples = [(s, imgs[s], labs[s]) for s in stems]

    def __len__(self) -> int:
        return len(self.samples)

    def _load_raw(self, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        use_cache = self.cache_in_ram and self.cache_max_side is not None
        if use_cache and idx in self._cache:
            return self._cache[idx]
        _stem, ip, lp = self.samples[idx]
        bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        tid = cv2.imread(str(lp), cv2.IMREAD_UNCHANGED)
        if bgr is None or tid is None:
            raise RuntimeError(f"BDD100K 图像读取失败: {ip} / {lp}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if tid.ndim == 3:
            tid = tid[:, :, 0]
        road = decode_bdd100k_train_id(tid)
        line, sub = decode_bdd100k_offroad_negatives(tid)
        item = _downscale_for_cache(rgb, road, line, sub, self.cache_max_side)
        if use_cache:
            self._cache[idx] = item
        return item

    def __getitem__(self, idx: int) -> dict:
        stem, _ip, _lp = self.samples[idx]
        rgb, road, line, sub = self._load_raw(idx)
        if self.augmentor is not None:
            rng = np.random.default_rng(self.seed * 200003 + self.epoch * 7919 + idx)
            rgb, road, line, sub = self.augmentor(rgb, road, line, sub, rng)
        else:
            rgb, road, line, sub = resize_sample_fixed(
                rgb, road, line, sub, self.out_h, self.out_w
            )
        qual = SampleQualification(
            road=STATUS_MEASURED,
            line=STATUS_MEASURED,
            subclass=STATUS_MEASURED,
            domain="real_bdd100k",
            source_id=f"bdd100k:{self.split}:{stem}",
        )
        return _pack_tensors(rgb, road, line, sub, qual)


class Comma10KDataset(Dataset):
    """Comma10K 全景道路+标线+车体遮挡数据集适配器（覆盖大量真实夜拍/眩光/无标线街巷）。"""

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        *,
        out_h: int = 448,
        out_w: int = 448,
        augmentor: CrossDomainAugmentor | None = None,
        seed: int = 42,
        cache_max_side: int | None = None,
        cache_in_ram: bool = True,
    ):
        self.root = Path(root_dir)
        self.split = split
        self.out_h = int(out_h)
        self.out_w = int(out_w)
        self.augmentor = augmentor
        self.seed = int(seed)
        self.epoch = 0
        self.cache_max_side = cache_max_side
        self.cache_in_ram = bool(cache_in_ram)
        self._cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        img_dir = self.root / "images" / split
        lab_dir = self.root / "labels" / split
        imgs = {p.stem: p for p in sorted(img_dir.glob("*.png")) if p.is_file()}
        labs = {p.stem: p for p in sorted(lab_dir.glob("*.png")) if p.is_file()}
        stems = sorted(set(imgs) & set(labs))
        self.samples = [(s, imgs[s], labs[s]) for s in stems]

    def __len__(self) -> int:
        return len(self.samples)

    def _load_raw(self, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        use_cache = self.cache_in_ram and self.cache_max_side is not None
        if use_cache and idx in self._cache:
            return self._cache[idx]
        _stem, ip, lp = self.samples[idx]
        bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        mbgr = cv2.imread(str(lp), cv2.IMREAD_COLOR)
        if bgr is None or mbgr is None:
            raise RuntimeError(f"Comma10K 图像读取失败: {ip} / {lp}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mrgb = cv2.cvtColor(mbgr, cv2.COLOR_BGR2RGB)
        road, line, sub = decode_comma10k_mask_rgb(rgb, mrgb)
        item = _downscale_for_cache(rgb, road, line, sub, self.cache_max_side)
        if use_cache:
            self._cache[idx] = item
        return item

    def __getitem__(self, idx: int) -> dict:
        stem, _ip, _lp = self.samples[idx]
        rgb, road, line, sub = self._load_raw(idx)
        if self.augmentor is not None:
            rng = np.random.default_rng(self.seed * 400009 + self.epoch * 7919 + idx)
            rgb, road, line, sub = self.augmentor(rgb, road, line, sub, rng)
        else:
            rgb, road, line, sub = resize_sample_fixed(
                rgb, road, line, sub, self.out_h, self.out_w
            )
        qual = SampleQualification(
            road=STATUS_MEASURED,
            line=STATUS_MEASURED,
            subclass=STATUS_MEASURED,
            domain="real_comma10k",
            source_id=f"comma10k:{self.split}:{stem}",
        )
        return _pack_tensors(rgb, road, line, sub, qual)


class BeamNGSegDataset(Dataset):
    """BeamNG 引擎真值帧适配器（自动对 14 个无路面目录屏蔽 road 监督）。"""

    def __init__(
        self,
        run_dirs: list[str | Path],
        *,
        out_h: int = 384,
        out_w: int = 512,
        augmentor: CrossDomainAugmentor | None = None,
        seed: int = 42,
        cache_in_ram: bool = True,
    ):
        self.out_h = int(out_h)
        self.out_w = int(out_w)
        self.augmentor = augmentor
        self.seed = int(seed)
        self.epoch = 0
        self.cache_in_ram = bool(cache_in_ram)
        self._cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self.items: list[tuple[Path, bool, str]] = []
        for rd in run_dirs:
            p = Path(rd)
            no_road = is_beamng_no_road_dir(p)
            frames = sorted(glob.glob(str(p / "frame_*.npz")))
            for fp in frames:
                fpath = Path(fp)
                self.items.append((fpath, not no_road, f"{p.parent.name}/{fpath.stem}"))

    def __len__(self) -> int:
        return len(self.items)

    def _load_raw(self, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.cache_in_ram and idx in self._cache:
            return self._cache[idx]
        fpath, has_road, _sid = self.items[idx]
        with np.load(fpath, allow_pickle=False) as z:
            rgb = np.asarray(
                z["colour"] if "colour" in z.files else z["rgb"], dtype=np.uint8
            )
            lab = np.asarray(z["label"], dtype=np.uint8)
        road = np.full(lab.shape, IGNORE_INDEX, dtype=np.uint8)
        if has_road:
            road[lab == 0] = ROAD_BACKGROUND
            road[(lab == 1) | (lab == 2)] = ROAD_PAVED
        line = np.zeros(lab.shape, dtype=np.uint8)
        line[lab == 2] = 1
        line[lab == IGNORE_INDEX] = IGNORE_INDEX
        sub = derive_beamng_subclass(rgb, lab)
        item = (rgb, road, line, sub)
        if self.cache_in_ram:
            self._cache[idx] = item
        return item

    def __getitem__(self, idx: int) -> dict:
        _fpath, has_road, sid = self.items[idx]
        rgb, road, line, sub = self._load_raw(idx)
        if self.augmentor is not None:
            rng = np.random.default_rng(self.seed * 300007 + self.epoch * 7919 + idx)
            rgb, road, line, sub = self.augmentor(rgb, road, line, sub, rng)
        else:
            rgb, road, line, sub = resize_sample_fixed(
                rgb, road, line, sub, self.out_h, self.out_w
            )
        qual = SampleQualification(
            road=STATUS_MEASURED if has_road else STATUS_UNKNOWN,
            line=STATUS_MEASURED,
            subclass=STATUS_MEASURED,
            domain="sim_beamng",
            source_id=f"beamng:{sid}",
        )
        return _pack_tensors(rgb, road, line, sub, qual)


def stratified_beamng_split(
    run_dirs: list[str | Path],
    *,
    val_frac: float = 0.2,
    seed: int = 42,
) -> tuple[list[Path], list[Path]]:
    """按『有路面/无路面 × 含白线/纯黄线』分层抽样切分目录，确保验证集绝不缺失白线样本。"""
    buckets: dict[tuple[bool, bool], list[Path]] = {}
    for rd in run_dirs:
        p = Path(rd)
        frames = sorted(p.glob("frame_*.npz"))
        if not frames:
            continue
        has_road = not is_beamng_no_road_dir(p)
        has_white = False
        with np.load(frames[0], allow_pickle=False) as z:
            rgb = np.asarray(z["colour"] if "colour" in z.files else z["rgb"], dtype=np.uint8)
            lab = np.asarray(z["label"], dtype=np.uint8)
        sub = derive_beamng_subclass(rgb, lab)
        line_px = int(np.count_nonzero(lab == 2))
        white_px = int(np.count_nonzero(sub == SUB_SOLID_WHITE))
        if line_px > 0 and (white_px / float(line_px)) >= 0.25:
            has_white = True
        buckets.setdefault((has_road, has_white), []).append(p)

    rng = np.random.default_rng(seed)
    train_dirs: list[Path] = []
    val_dirs: list[Path] = []
    for key in sorted(buckets.keys()):
        group = list(buckets[key])
        perm = rng.permutation(len(group))
        shuffled = [group[int(i)] for i in perm]
        if len(shuffled) <= 1:
            train_dirs.extend(shuffled)
            continue
        n_val = max(1, int(round(len(shuffled) * float(val_frac))))
        n_val = min(n_val, len(shuffled) - 1)
        val_dirs.extend(shuffled[:n_val])
        train_dirs.extend(shuffled[n_val:])
    return train_dirs, val_dirs


class MultiDomainDataset(Dataset):
    """合并多个域数据集并维护域范围切片，供配额采样器读取。"""

    def __init__(self, datasets: list[tuple[str, Dataset]]):
        self.entries: list[tuple[str, Dataset, int, int]] = []
        offset = 0
        for name, ds in datasets:
            n = len(ds)
            if n > 0:
                self.entries.append((name, ds, offset, offset + n))
                offset += n
        self.total_len = offset

    def __len__(self) -> int:
        return self.total_len

    def set_epoch(self, epoch: int) -> None:
        for _name, ds, _lo, _hi in self.entries:
            if hasattr(ds, "epoch"):
                ds.epoch = int(epoch)

    def __getitem__(self, idx: int) -> dict:
        if idx < 0 or idx >= self.total_len:
            raise IndexError(idx)
        for _name, ds, lo, hi in self.entries:
            if lo <= idx < hi:
                return dict(ds[idx - lo])
        raise IndexError(idx)


class DomainQuotaBatchSampler(Sampler[list[int]]):
    """确定性跨域配额批采样器：保证每批同时覆盖各已启用数据域，防止大数据集淹没小数据集。"""

    def __init__(
        self,
        multi_ds: MultiDomainDataset,
        batch_size: int = 8,
        steps_per_epoch: int = 100,
        quotas: dict[str, float] | None = None,
        seed: int = 42,
    ):
        self.multi_ds = multi_ds
        self.batch_size = max(1, int(batch_size))
        self.steps_per_epoch = max(1, int(steps_per_epoch))
        self.seed = int(seed)
        self.epoch = 0

        names = [e[0] for e in multi_ds.entries]
        if quotas is None:
            raw_q = [1.0 for _ in names]
        else:
            raw_q = [max(0.0, float(quotas.get(n, 1.0))) for n in names]
        tot_q = sum(raw_q) or 1.0
        counts = [max(1, int(round(self.batch_size * q / tot_q))) for q in raw_q]
        while sum(counts) > self.batch_size and max(counts) > 1:
            counts[int(np.argmax(counts))] -= 1
        while sum(counts) < self.batch_size:
            counts[int(np.argmin(counts))] += 1
        self.counts = counts

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch * 9973)
        for _step in range(self.steps_per_epoch):
            batch: list[int] = []
            for (_name, _ds, lo, hi), k in zip(self.multi_ds.entries, self.counts):
                chosen = rng.integers(lo, hi, size=k)
                batch.extend(int(c) for c in chosen)
            rng.shuffle(batch)
            yield batch[: self.batch_size]
