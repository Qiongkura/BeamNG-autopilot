"""多源异构道路数据集适配器与配额均衡采样器（RLMD + BDD100K + BeamNG + 快速缓存）。

严格执行通道资格契约（Channel Qualification）：
1. ``RLMDDataset``（MIT 许可，25 类精细标线）：
   ``ROAD=unknown``（不惩罚未标沥青），``LINE=measured``，``SYMBOL=measured``，
   ``SUBCLASS=measured``；并额外输出 ``lane``（纵向车道边界）与 ``symbol``
   （斑马线/停止线/箭头等面状符号）两路解耦掩码，``line`` 键仍是二者的并集；
2. ``BDD100KSegDataset``（BDD100K 研究许可，19 类街景）：
   ``ROAD=measured``（0->paved_road, 1->curb_or_sidewalk），``LINE=measured``，
   ``SYMBOL=measured``，``SUBCLASS=measured``。**symbol 只有路外硬负例**：
   ``tid 0..1``（路面/人行道）是 ``IGNORE_INDEX``，只有 ``tid 2..18``（建筑、
   灯杆、树木、天空、车辆等物理上不可能是地面标线的物体）才是 ``0``；
3. ``Comma10KDataset``：
   ``ROAD=measured``，``LINE=measured``，``SUBCLASS=unknown``（裁决 #4：
   ``decode_comma10k_mask_rgb`` 只按色度粗猜白/黄，无法区分虚实、找不到斑马线，
   不是子类真值），``SYMBOL=unknown`` 且 ``symbol`` 掩码全为 ``IGNORE_INDEX``；
4. ``BeamNGSegDataset``（引擎真值）：
   自动识别冻结的 14 个「无铺装草地目录」（``T16_NO_ROAD_SURFACE_PREREG``），
   将其 ``ROAD`` 降为 ``unknown`` 而保留 ``LINE/SUBCLASS``，其余 57 个正常目录
   ``ROAD/LINE/SUBCLASS`` 全 ``measured``；
   按已有 ``sub`` 拆出 ``lane``/``symbol``，BeamNG 没有符号标注故 ``SYMBOL=unknown``
   且 ``symbol`` 掩码全为 ``IGNORE_INDEX``；
5. ``FastCacheDataset``：直接读取契约 1 的 ``.npz``（``rgb/road/lane/symbol/sub``），
   零 PNG/JPEG 解码，``symbol`` 可信度按 ``symbol != IGNORE_INDEX`` 逐文件判定；
   同时提供 ``stratified_beamng_split`` 按地图与白/黄材质分层切分，根治验证集白线帧=0 盲区。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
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
    SYMBOL_SUBCLASS_IDS,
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
    *,
    lane: np.ndarray | None = None,
    symbol: np.ndarray | None = None,
) -> dict:
    """打包单样本张量。

    ``symbol`` 非 ``None`` 时使用 4 通道资格掩码 ``(road, line, symbol, subclass)``
    并把 ``symbol`` 掩码加入返回字典；否则保持旧 3 通道掩码与旧键集合，
    使所有未升级的调用点继续工作。
    """
    img_t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
    q_tuple: tuple[bool, ...] = (
        qual.mask_tuple4() if symbol is not None else qual.mask_tuple()
    )
    out = {
        "image": img_t,
        "road": torch.from_numpy(np.ascontiguousarray(road)).long(),
        "line": torch.from_numpy(np.ascontiguousarray(line)).long(),
        "subclass": torch.from_numpy(np.ascontiguousarray(sub)).long(),
        "qual_mask": torch.tensor(q_tuple, dtype=torch.bool),
        "domain": qual.domain,
        "source_id": qual.source_id,
    }
    if lane is not None:
        out["lane"] = torch.from_numpy(np.ascontiguousarray(lane)).long()
    if symbol is not None:
        out["symbol"] = torch.from_numpy(np.ascontiguousarray(symbol)).long()
    return out


def _split_marking_channels(
    line: np.ndarray, sub: np.ndarray, *, symbol_annotated: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """按子类别把可见标线 ``line`` 拆成 ``(lane, symbol)`` 两路解耦掩码。

    ``symbol_annotated=True``（该数据集有符号真值）：

    * ``line == IGNORE_INDEX``（未标注）→ 两路都是 ``IGNORE_INDEX``；
    * ``line == 0``（明确无漆画）→ 两路都是 ``0``；
    * ``line == 1`` 且 ``sub ∈ SYMBOL_SUBCLASS_IDS``（斑马线/停止线/箭头）
      → ``symbol=1, lane=0``；
    * ``line == 1`` 的其余像素 → ``lane=1``。对 RLMD 而言这与“``sub ∈
      LONGITUDINAL_SUBCLASS_IDS``”逐像素等价（RLMD 25 类解码后非符号前景
      全部落在 4 个纵向子类里）；对 BeamNG 还能保住材质色差间隔带
      （``sub=IGNORE_INDEX``）那些形状已知、只是颜色未定的纵向线。

    ``symbol_annotated=False``（该数据集根本没有符号标注，如 BeamNG）：

    * ``symbol`` 全填 ``IGNORE_INDEX``，即“未标注”而不是“全为负例”；
    * ``lane`` 保留**全部** ``line == 1`` 像素（包括子类为斑马线/箭头的
      那些——没有符号通道可以接手，丢掉它们就等于丢掉真标线）。

    判标线一律用 ``== 1``，严禁 ``> 0``（旋转黑边/未标注为 255）。
    """
    line_u8 = np.asarray(line, dtype=np.uint8)
    sub_u8 = np.asarray(sub, dtype=np.uint8)
    lane = np.full(line_u8.shape, IGNORE_INDEX, dtype=np.uint8)
    symbol = np.full(line_u8.shape, IGNORE_INDEX, dtype=np.uint8)

    no_line = line_u8 == 0
    lane[no_line] = 0

    is_line = line_u8 == 1
    sym_mask = is_line & np.isin(sub_u8, tuple(SYMBOL_SUBCLASS_IDS))
    lane[is_line] = 1

    if symbol_annotated:
        lane[sym_mask] = 0
        symbol[no_line] = 0
        symbol[is_line] = 0
        symbol[sym_mask] = 1
    return lane, symbol


# ---------------------------------------------------------------------------
# ApolloScape Lane Segmentation（V4 准备阶段 —— 尚未下载数据，解码器先就位）
# ---------------------------------------------------------------------------
# 官方 label ID 表来自 ``ApolloScapeAuto/dataset-api`` 的
# ``lane_segmentation/helpers/laneMarkDetection.py``（35 类，published 2019）。
# **关键坑**：label PNG 里的像素值是 ``Label.id``（200-250 一段离散值），
# **不是** ``trainId``（1-35 连续）。把 PNG 当 trainId 读会把 s_w_d(200) 当成
# 越界值、把 a_w_tl(221) 当成别的类，整个子类监督静默错位。
#
# 本次只覆盖 V4 需要的六类（纵向白/黄实虚、斑马线、停止线、箭头）。
# ApolloScape 无 `road` 语义分割标注（只有标线），所以 road 全 IGNORE；
# 标线之外的每个像素都是 ``line=0, symbol=0, sub=SUB_NONE``——该数据集是
# 全帧标注的（每个像素要么是某类标线，要么是 void=0），所以这层负样本
# 是**确定**的，不像 comma10k 那样需要躲开未标注区。
APOLLO_LABEL_TO_SUBCLASS: dict[int, int] = {
    200: SUB_SOLID_WHITE,       # s_w_d   白实线（dividing）
    204: SUB_SOLID_YELLOW,      # s_y_d   黄实线（dividing）
    213: SUB_DASHED_WHITE,      # ds_w_dn 白虚线（dividing）
    209: SUB_DASHED_YELLOW,     # ds_y_dn 黄虚线（dividing）
    217: SUB_CROSSWALK_STOP,    # s_w_s   停止线（stopping）
    214: SUB_CROSSWALK_STOP,    # c_wy_z  斑马线（zebra）
    202: SUB_ARROW_SYMBOL,      # a_w_u   直行箭头
    220: SUB_ARROW_SYMBOL,      # a_w_t   直行+掉头（Apollo 原文 thru/turn）
    221: SUB_ARROW_SYMBOL,      # a_w_tl  直行+左转
    222: SUB_ARROW_SYMBOL,      # a_w_tr  直行+右转
    231: SUB_ARROW_SYMBOL,      # a_w_tlr 直行+左右转
    224: SUB_ARROW_SYMBOL,      # a_w_l   左转箭头
    225: SUB_ARROW_SYMBOL,      # a_w_r   右转箭头
    226: SUB_ARROW_SYMBOL,      # a_w_lr  左右转箭头
    230: SUB_ARROW_SYMBOL,      # a_n_lu  掉头箭头
    228: SUB_ARROW_SYMBOL,      # a_w_tu  直行+掉头（thru/turn）
    229: SUB_ARROW_SYMBOL,      # a_w_m   合并（merge）
    233: SUB_ARROW_SYMBOL,      # a_y_t   黄直行箭头
}

#: ApolloScape 里**不是**我们要的标线、但确实是"已知非目标"的类别。
#: 这些像素必须是确定负样本（line=0, symbol=0），不能留 IGNORE —— 否则
#: 导流线/停车位/禁停网格会被当成"未标注"而失去负样本价值。
APOLLO_KNOWN_NON_TARGET: frozenset[int] = frozenset({
    0,      # void
    201, 203, 211, 208,          # b_w_g / b_y_g / db_w_g / db_y_g  引导线
    215, 216,                    # ds_w_s / db_w_s                 停止线（虚线型）
    218, 219,                    # s_w_c / s_y_c                   导向箭头区（chevron 导流）
    210, 232,                    # s_w_p / s_n_p                   停车位
    205,                         # b_n_sr                          减速标线
    212,                         # d_wy_za                         注意区
    227,                         # r_wy_np                         禁停
    223, 250,                    # vom_wy_n / om_n_n               其他
})

#: 必须忽略的：249 = noise，255 = ignored。
APOLLO_IGNORE_IDS: frozenset[int] = frozenset({249, 255})


def decode_apolloscape_lane(
    label_gray: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """解码 ApolloScape 车道标线 label PNG。

    返回 ``(road, lane, symbol, sub)``，与 ``decode_rlmd_mask_rgb`` 同样的四通道
    语义，供缓存写入与 ``FastCacheDataset`` 直接消费：

    * ``road``   全 ``IGNORE_INDEX``（ApolloScape 无路面语义标注）；
    * ``lane``   ``{0, 1, 255}``，只有纵向白/黄实虚是 1；
    * ``symbol`` ``{0, 1, 255}``，斑马线/停止线/箭头是 1；
    * ``sub``    ``{0..6, 255}``，白实/黄实/白虚/黄虚/斑马线或停止线/箭头。

    ``label_gray`` 是 ``cv2.IMREAD_UNCHANGED`` 读出的单通道图；若传入三通道
    会按第一通道处理（ApolloScape 的 PNG 是调色板/灰度，三通道读法等价）。

    未在 ``APOLLO_LABEL_TO_SUBCLASS`` 与 ``APOLLO_KNOWN_NON_TARGET`` 里的
    ID（理论上只有 ``APOLLO_IGNORE_IDS``）保守设为 ``IGNORE_INDEX`` —— 不猜。
    """
    lab = np.asarray(label_gray)
    if lab.ndim == 3:
        lab = lab[:, :, 0]
    lab_u8 = lab.astype(np.uint8)

    line = np.full(lab_u8.shape, IGNORE_INDEX, dtype=np.uint8)
    symbol = np.full(lab_u8.shape, IGNORE_INDEX, dtype=np.uint8)
    sub = np.full(lab_u8.shape, IGNORE_INDEX, dtype=np.uint8)

    ignored = np.isin(lab_u8, np.fromiter(APOLLO_IGNORE_IDS, dtype=np.uint8))
    known_non_target = np.isin(
        lab_u8, np.fromiter(APOLLO_KNOWN_NON_TARGET, dtype=np.uint8)
    )
    # 确定负样本：void/引导线/导流/停车位等全帧标注里明确"不是目标标线"的像素
    definite_neg = known_non_target & ~ignored
    line[definite_neg] = 0
    symbol[definite_neg] = 0
    sub[definite_neg] = SUB_NONE

    for label_id, sub_cls in APOLLO_LABEL_TO_SUBCLASS.items():
        m = lab_u8 == np.uint8(label_id)
        if not m.any():
            continue
        sub[m] = np.uint8(sub_cls)
        if sub_cls in SYMBOL_SUBCLASS_IDS:
            symbol[m] = 1
            line[m] = 0          # 符号不参与纵向线通道（与 _split_marking_channels 一致）
        else:
            line[m] = 1
            symbol[m] = 0

    road = np.full(lab_u8.shape, IGNORE_INDEX, dtype=np.uint8)
    return road, line, symbol, sub


# ---------------------------------------------------------------------------
# CeyMo road marking dataset（V4）
# ---------------------------------------------------------------------------
# 11 类，颜色取自官方 README 的 segmentation-mask 色表（RGB）。
# **CeyMo 只标地面符号，不标路面、也不标纵向车道线**——这是使用它时最容易
# 犯的错：把未标注的纵向线当成 ``lane=0`` 负例会直接把 ``line_head`` 打坏。
# 因此本解码器把 ``road`` / ``lane`` 全填 ``IGNORE_INDEX``，只让 ``symbol``
# 与 ``sub`` 携带监督。
#
# 子类映射（预注册 §12.2 冻结）：
#   PC 斑马线 / JB 路口网格 -> SUB_CROSSWALK_STOP
#   其余 9 类（箭头/菱形/Slow/Bus/Cycle）-> SUB_ARROW_SYMBOL
CEYMO_COLOR_TO_SUBCLASS: dict[tuple[int, int, int], int] = {
    (0, 255, 255): SUB_ARROW_SYMBOL,      # BL  Bus Lane
    (0, 128, 255): SUB_ARROW_SYMBOL,      # CL  Cycle Lane
    (178, 102, 255): SUB_ARROW_SYMBOL,    # DM  Diamond
    (255, 255, 51): SUB_CROSSWALK_STOP,   # JB  Junction Box（路口网格）
    (255, 102, 178): SUB_ARROW_SYMBOL,    # LA  Left Arrow
    (255, 255, 0): SUB_CROSSWALK_STOP,    # PC  Pedestrian Crossing
    (255, 0, 127): SUB_ARROW_SYMBOL,      # RA  Right Arrow
    (255, 0, 255): SUB_ARROW_SYMBOL,      # SA  Straight Arrow
    (0, 255, 0): SUB_ARROW_SYMBOL,        # SL  Slow
    (255, 128, 0): SUB_ARROW_SYMBOL,      # SLA Straight-Left Arrow
    (255, 0, 0): SUB_ARROW_SYMBOL,        # SRA Straight-Right Arrow
}


def decode_ceymo_mask_rgb(
    mask_rgb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """解码 CeyMo 分割 mask。

    返回 ``(road, lane, symbol, sub)``：

    * ``road`` 全 ``IGNORE_INDEX``（CeyMo 无路面标注）；
    * ``lane`` 全 ``IGNORE_INDEX``（CeyMo 无纵向车道线标注——**必须** 255，
      设成 0 会把真实纵向线当负例）；
    * ``symbol`` 前景 ``1``、其余 ``0``（CeyMo 是全帧标注，非符号像素是
      确定负样本）；
    * ``sub`` 前景按上表给 5/6，**背景保持 ``IGNORE_INDEX``**——原因是背景
      里可能压着未标注的纵向白/黄线，标成 ``SUB_NONE`` 会与 ``subclass``
      监督冲突（会让那些像素被当作"确定不是任何漆"的负例）。

    颜色按精确 RGB 匹配（README 给的是一组整数色值，PNG 是无损输出）。
    未命中任何已知颜色的像素按背景处理（symbol=0, sub=255）。
    """
    m = np.asarray(mask_rgb)
    if m.ndim == 2:
        # 灰度/P 模式：没有颜色信息，无法区分类别；保守全忽略。
        shape = m.shape
        return (np.full(shape, IGNORE_INDEX, dtype=np.uint8),
                np.full(shape, IGNORE_INDEX, dtype=np.uint8),
                np.full(shape, IGNORE_INDEX, dtype=np.uint8),
                np.full(shape, IGNORE_INDEX, dtype=np.uint8))
    if m.shape[2] == 4:
        m = m[:, :, :3]
    if m.shape[2] < 3:
        shape = m.shape[:2]
        return (np.full(shape, IGNORE_INDEX, dtype=np.uint8),
                np.full(shape, IGNORE_INDEX, dtype=np.uint8),
                np.full(shape, IGNORE_INDEX, dtype=np.uint8),
                np.full(shape, IGNORE_INDEX, dtype=np.uint8))

    rgb = np.asarray(m[:, :, :3], dtype=np.int32)
    codes = (rgb[:, :, 0] << 16) | (rgb[:, :, 1] << 8) | rgb[:, :, 2]
    shape = codes.shape

    symbol = np.zeros(shape, dtype=np.uint8)
    sub = np.full(shape, IGNORE_INDEX, dtype=np.uint8)
    for (r, g, b), sub_cls in CEYMO_COLOR_TO_SUBCLASS.items():
        code = (r << 16) | (g << 8) | b
        hit = codes == code
        if not hit.any():
            continue
        symbol[hit] = 1
        sub[hit] = np.uint8(sub_cls)

    road = np.full(shape, IGNORE_INDEX, dtype=np.uint8)
    lane = np.full(shape, IGNORE_INDEX, dtype=np.uint8)
    return road, lane, symbol, sub


def _union_line_channels(lane: np.ndarray, symbol: np.ndarray) -> np.ndarray:
    """把解耦的 ``lane`` / ``symbol`` 合回旧 ``line`` 语义（可见漆画并集）。"""
    lane_u8 = np.asarray(lane, dtype=np.uint8)
    symbol_u8 = np.asarray(symbol, dtype=np.uint8)
    line = np.full(lane_u8.shape, IGNORE_INDEX, dtype=np.uint8)
    known = (lane_u8 != IGNORE_INDEX) | (symbol_u8 != IGNORE_INDEX)
    line[known] = 0
    line[(lane_u8 == 1) | (symbol_u8 == 1)] = 1
    return line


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


def _resize_mask_like_fixed(
    mask: np.ndarray, src_h: int, src_w: int, out_h: int, out_w: int
) -> np.ndarray:
    """以 ``resize_sample_fixed`` 完全相同的几何（等比缩放 + 居中 IGNORE 填充）缩放单通道标签图。"""
    sc = min(out_h / float(src_h), out_w / float(src_w))
    nh = max(1, int(round(src_h * sc)))
    nw = max(1, int(round(src_w * sc)))
    r = cv2.resize(np.asarray(mask, dtype=np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
    pad_h = out_h - nh
    pad_w = out_w - nw
    top, bot = pad_h // 2, pad_h - pad_h // 2
    left, right = pad_w // 2, pad_w - pad_w // 2
    return cv2.copyMakeBorder(
        r, top, bot, left, right, cv2.BORDER_CONSTANT, value=IGNORE_INDEX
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
        # `line` 键保持旧语义（sub>0 的可见标线并集）；lane/symbol 是新增的解耦通道。
        lane, symbol = _split_marking_channels(line, sub)
        qual = SampleQualification(
            road=STATUS_UNKNOWN,
            line=STATUS_MEASURED,
            subclass=STATUS_MEASURED,
            symbol=STATUS_MEASURED,
            domain="real_rlmd",
            source_id=f"rlmd:{self.split}:{stem}",
        )
        return _pack_tensors(rgb, road, line, sub, qual, lane=lane, symbol=symbol)


class BDD100KSegDataset(Dataset):
    """BDD100K 真实街景可行驶路面/路缘语义分割数据集适配器。

    ``symbol`` 通道在本数据集上**只有路外硬负例**（裁决 #5）：``tid 0..1``
    （路面/人行道）是 ``IGNORE_INDEX``——这里没有油漆真值，不能当作负例；
    只有 ``tid 2..18``（建筑、围墙、栅栏、灯杆、红绿灯、路牌、植被、土坡、
    天空、行人骑手、机动车）物理上绝不可能是地面标线，才是 ``0``。
    ``_line_terms`` 已内置 ``fp / val_f.sum()`` 的纯负例压制项，因此这种
    “全 0 + 大面积 IGNORE”的帧不会退化成零梯度。
    """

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
        # BDD 的 line 只有路外硬负例（tid 0..1 = IGNORE，tid 2..18 = 0），
        # 没有任何正标线，因此 symbol 与 line 同源复制（裁决 #5）；lane 同样复制，
        # 保证跨域 batch 的字典键集合一致（DataLoader 默认 collate 取首个样本的键）。
        symbol = np.asarray(line, dtype=np.uint8).copy()
        lane = np.asarray(line, dtype=np.uint8).copy()
        qual = SampleQualification(
            road=STATUS_MEASURED,
            line=STATUS_MEASURED,
            subclass=STATUS_MEASURED,
            symbol=STATUS_MEASURED,
            domain="real_bdd100k",
            source_id=f"bdd100k:{self.split}:{stem}",
        )
        return _pack_tensors(rgb, road, line, sub, qual, lane=lane, symbol=symbol)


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
        # 裁决 #4：comma10k 没有可靠子类真值（色度粗猜不能区分虚实/找不到斑马线），
        # 因此 lane/symbol 两路均不可信，全填 IGNORE_INDEX 且资格为 unknown。
        lane = np.full(line.shape, IGNORE_INDEX, dtype=np.uint8)
        symbol = np.full(line.shape, IGNORE_INDEX, dtype=np.uint8)
        qual = SampleQualification(
            road=STATUS_MEASURED,
            line=STATUS_MEASURED,
            subclass=STATUS_UNKNOWN,
            symbol=STATUS_UNKNOWN,
            domain="real_comma10k",
            source_id=f"comma10k:{self.split}:{stem}",
        )
        return _pack_tensors(rgb, road, line, sub, qual, lane=lane, symbol=symbol)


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
        # BeamNG 真值只有 lab==2 的标线像素与白/黄材质推导，没有斑马线/箭头
        # 符号标注：按已有 sub 拆 lane，symbol 全 IGNORE_INDEX 且资格 unknown。
        lane, symbol = _split_marking_channels(line, sub, symbol_annotated=False)
        qual = SampleQualification(
            road=STATUS_MEASURED if has_road else STATUS_UNKNOWN,
            line=STATUS_MEASURED,
            subclass=STATUS_MEASURED,
            symbol=STATUS_UNKNOWN,
            domain="sim_beamng",
            source_id=f"beamng:{sid}",
        )
        return _pack_tensors(rgb, road, line, sub, qual, lane=lane, symbol=symbol)


class FastCacheDataset(Dataset):
    """契约 1 快速缓存适配器：直接读取 ``.npz`` 的 ``rgb/road/lane/symbol/sub``，零图像解码。

    缓存由 ``scripts/prepare_fast_cache.py``（Worker A）生成。本类只读缓存，不做任何
    PNG/JPEG 解码，因此标注图、彩色掩码等冷路径开销消失。

    目录布局（按优先级，取第一个非空的）：

    * ``cache_dir/<split>/*.npz``；
    * ``cache_dir/*.npz``（``cache_dir`` 本身就是某个 split 的目录）；
    * ``cache_dir/<domain>/<split>/*.npz`` 的并集（多域合并缓存）。

    ``qual`` 支持两种形态：

    * ``SampleQualification``：整个缓存共用同一份域资格模板；
    * ``Mapping[str, SampleQualification | Mapping]``：按 ``.npz`` 相对路径中的
      各级目录名（``rlmd`` / ``bdd100k_seg`` / ``comma10k``，见契约 C11）选模板，
      再退到缓存根目录名，最后用 ``"default"`` 兜底。

    ``symbol`` 通道的可信度不取自模板，而是**逐文件按内容判定**：``.npz`` 里
    ``symbol != IGNORE_INDEX`` 存在任何像素才判为 ``STATUS_MEASURED``，
    否则为 ``STATUS_UNKNOWN`` 并把 ``symbol`` 掩码保持全 ``IGNORE_INDEX``
    （即“未标注”，不是“全负例”）。因此 comma10k 这类缓存即使写了 ``symbol`` 键，
    只要全 255 就不会被当作符号真值。

    ``line`` 键不缺省：契约 1 的 ``.npz`` 没有 ``line``，由 ``lane``（纵向线）与
    ``symbol``（面状符号）按旧语义求并集得到；``symbol`` 无监督时直接取 ``lane``。

    并行约束（裁决 #6）：``augmentor`` 仍按现有 4 参数 + ``rng`` 调用，**不**传
    ``symbol=``。此时 ``lane``/``symbol`` 由增强后的 ``(line, sub)`` 重新派生
    （与 RLMD/BeamNG 在线路径同一套规则）；这要求缓存的 ``sub`` 对符号像素标注
    5/6（契约 1 的 ``.npz`` 同时存 ``lane``/``symbol``/``sub``，满足该前提）。
    符号通道与增强的第五参数由 Worker D 在合流时接线。
    """

    def __init__(
        self,
        cache_dir: str | Path,
        split: str,
        qual: SampleQualification | Mapping[str, SampleQualification | Mapping],
        augmentor: CrossDomainAugmentor | None = None,
        out_h: int = 384,
        out_w: int = 512,
        seed: int = 42,
        comma_symbol_negatives: bool = False,
    ):
        self.cache_root = Path(cache_dir)
        self.split = str(split)
        split_dir = self.cache_root / self.split
        if split_dir.is_dir() and any(split_dir.glob("*.npz")):
            npz_files = sorted(split_dir.glob("*.npz"))
        else:
            npz_files = sorted(self.cache_root.glob("*.npz"))
            if not npz_files:
                # 多域合并缓存：<root>/<domain>/<split>/*.npz
                npz_files = sorted(self.cache_root.glob(f"*/{self.split}/*.npz"))
        if not npz_files:
            raise FileNotFoundError(
                f"快速缓存目录中没有拆分 {self.split!r} 的 .npz 文件: {self.cache_root}"
            )
        # C8 冻结：train_road_perception.py:352/381 在 --group-split 下按
        # (stem, image_path, label_path) 三元组解包，缺这个属性会 AttributeError。
        self.samples = [(p.stem, p, p) for p in sorted(npz_files)]
        self.qual_source = qual
        self.augmentor = augmentor
        self.out_h = int(out_h)
        self.out_w = int(out_w)
        self.seed = int(seed)
        self.epoch = 0
        # V3c（2026-11-22 裁决）：为 symbol_head 提供 comma10k 的**确定性负样本**。
        # V4 收窄（同上裁决）：只给**仅** ``road == 0`` 的区域——树/建筑/天空/
        # 灯杆/车辆/自车车头，物理上不可能承载地面符号。
        # ``road == 1`` 全部保持 IGNORE_INDEX：comma10k 没有斑马线/箭头标注
        # （裁决 #4），把路面当负样本等于教模型"斑马线不是斑马线"。
        # V3c 曾额外把 ``line == 1`` 也算负样本，实测打掉了 RLMD 的箭头检出
        # （0.1598 -> 0.0803），V4 起移除，见预注册 §11.2。
        self.comma_symbol_negatives = bool(comma_symbol_negatives)

    def __len__(self) -> int:
        return len(self.samples)

    def _resolve_qual(self, npz_path: Path) -> SampleQualification:
        qual = self.qual_source
        if isinstance(qual, SampleQualification):
            return qual
        if not isinstance(qual, Mapping):
            raise TypeError(
                "qual 必须是 SampleQualification 或按域名为键的映射，"
                f"实得 {type(qual).__name__}"
            )
        rel = npz_path.relative_to(self.cache_root)
        # 候选域键：相对路径的各级目录名（``cache_dir/<domain>/<split>/x.npz`` 与
        # ``cache_dir/<split>/x.npz`` 两种布局都能命中）、缓存根目录名，最后是
        # ``default`` 兜底。按顺序取第一个存在的键。
        candidates: list[str] = list(rel.parts[:-1])
        candidates.append(self.cache_root.name)
        candidates.append("default")
        for key in candidates:
            value = qual.get(key)
            if value is None:
                continue
            if isinstance(value, SampleQualification):
                return value
            if isinstance(value, Mapping):
                return SampleQualification(**dict(value))
            raise TypeError(
                f"qual[{key!r}] 必须是 SampleQualification 或映射，实得 {type(value).__name__}"
            )
        raise KeyError(
            f"qual 映射缺少可用域键，候选 {candidates}: {sorted(map(str, qual.keys()))}"
        )

    @staticmethod
    def _as_mask(arr: np.ndarray, key: str, path: Path) -> np.ndarray:
        m = np.asarray(arr)
        if m.ndim == 3 and m.shape[-1] == 1:
            m = m[:, :, 0]
        if m.ndim != 2:
            raise ValueError(f"{path.name}: {key} 必须是 (H, W) 掩码，实得 {m.shape}")
        return np.ascontiguousarray(m, dtype=np.uint8)

    def _load_npz(self, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        _stem, npz_path, _lp = self.samples[idx]
        with np.load(npz_path, allow_pickle=False) as z:
            missing = [k for k in ("rgb", "road", "lane", "sub") if k not in z.files]
            if missing:
                raise KeyError(f"{npz_path.name}: 契约 1 缓存缺少键 {missing}，实有 {sorted(z.files)}")
            rgb = np.asarray(z["rgb"], dtype=np.uint8)
            road = self._as_mask(z["road"], "road", npz_path)
            lane = self._as_mask(z["lane"], "lane", npz_path)
            sub = self._as_mask(z["sub"], "sub", npz_path)
            if "symbol" in z.files:
                symbol = self._as_mask(z["symbol"], "symbol", npz_path)
            else:
                symbol = np.full(lane.shape, IGNORE_INDEX, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] < 3:
            raise ValueError(f"{npz_path.name}: rgb 必须是 (H, W, 3)，实得 {rgb.shape}")
        if not (road.shape == lane.shape == sub.shape == symbol.shape == rgb.shape[:2]):
            raise ValueError(
                f"{npz_path.name}: 各掩码尺寸不一致 "
                f"rgb={rgb.shape[:2]} road={road.shape} lane={lane.shape} "
                f"sub={sub.shape} symbol={symbol.shape}"
            )
        return rgb, road, lane, sub, symbol

    def __getitem__(self, idx: int) -> dict:
        stem, npz_path, _lp = self.samples[idx]
        rgb, road, lane, sub, symbol = self._load_npz(idx)
        # ``symbol != IGNORE_INDEX`` 是“该文件带有符号监督”的唯一判据。
        symbol_annotated = bool(np.any(symbol != IGNORE_INDEX))
        # 旧 ``line`` 语义 = lane ∪ symbol；symbol 未标注时并集自动退化为 lane。
        line = _union_line_channels(lane, symbol)

        base_qual = self._resolve_qual(npz_path)
        if (
            self.augmentor is not None
            and symbol_annotated
            and bool(np.any(symbol == 1))
            and not bool(np.isin(sub[symbol == 1], tuple(SYMBOL_SUBCLASS_IDS)).any())
        ):
            # 增强路径只能用 4 参数接口，符号掩码要靠增强后的 (line, sub) 重新派生；
            # 若 sub 没有把符号像素标成 5/6，这些像素会被静默改判为纵向线。
            # 注意这里不能反过来要求“lane 必须非空”：全 IGNORE 的 line 可能是
            # 合法空帧（如 BDD 一帧全是路面/人行道），不是缓存损坏。
            raise ValueError(
                f"{npz_path.name}: symbol 有正像素但 sub 在这些位置没有 "
                f"{sorted(SYMBOL_SUBCLASS_IDS)} 类值。FastCacheDataset 在并行阶段"
                "只能按 4 参数调用 augmentor，符号通道必须能从 sub 重新派生。"
            )

        if self.augmentor is not None:
            # 裁决 #6：并行阶段保持 4 参数调用，不传 symbol=，也不用 try/except 兜底。
            rng = np.random.default_rng(self.seed * 500009 + self.epoch * 7919 + idx)
            rgb, road, line, sub = self.augmentor(rgb, road, line, sub, rng)
            lane, symbol = _split_marking_channels(
                line, sub, symbol_annotated=symbol_annotated
            )
        else:
            src_h, src_w = rgb.shape[:2]
            rgb, road, line, sub = resize_sample_fixed(
                rgb, road, line, sub, self.out_h, self.out_w
            )
            lane = _resize_mask_like_fixed(lane, src_h, src_w, self.out_h, self.out_w)
            symbol = _resize_mask_like_fixed(symbol, src_h, src_w, self.out_h, self.out_w)

        # 逐文件按内容判定符号通道可信度（契约：symbol != IGNORE_INDEX）。
        if symbol_annotated:
            qual = base_qual
        else:
            qual = replace(base_qual, symbol=STATUS_UNKNOWN)
            symbol = np.full(symbol.shape, IGNORE_INDEX, dtype=np.uint8)
        qual = replace(
            qual,
            source_id=base_qual.source_id or f"fastcache:{self.split}:{stem}",
        )

        # V3c：为这个样本补 comma10k 的确定性符号负样本。
        # 必须在 augmentor/resize **之后**做：增强会改写 road/line 的几何，
        # 在原始分辨率上算完再增强会让两侧错位。
        # 同时**不走** ``_split_marking_channels(symbol_annotated=True)``：
        # 那条路径执行 ``symbol[line == 0] = 0``，而 comma10k 纯沥青的
        # ``line`` 恰好是 0（不是 255），会把纯沥青静默刷成 symbol=0，
        # 正是这里要严格排除的情况。
        if self.comma_symbol_negatives and not symbol_annotated:
            symbol = np.full(line.shape, IGNORE_INDEX, dtype=np.uint8)
            # V4（2026-11-22 裁决）：掩码从 ``(road == 0) | (line == 1)`` 收窄为
            # **仅** ``road == 0``。``line == 1`` 被拿掉，恢复为 IGNORE。
            #
            # 理由（V3c 实测，预注册 §10.11）：把纵向标线当符号负样本，代价
            # 是 RLMD 的 ``arrow_or_symbol`` 0.1598 -> 0.0803（腰斩）、
            # ``crosswalk_or_stop`` 0.4481 -> 0.4343。机制最可能是箭头/斑马线
            # 与 ``line == 1`` 相邻或交叠——地面符号的边缘像素本身就被标成
            # 纵向线，于是"标线不是符号"被教进了紧邻符号的像素里。
            #
            # ``road == 0`` 没有这个问题：树/建筑/天空/灯杆/车辆/自车车头在
            # 物理上不可能承载地面符号，无论数据集怎么标注。
            # ``road == 1`` 全部保持 IGNORE_INDEX：comma10k 没有斑马线/箭头
            # 标注（裁决 #4），路面上的任何符号激活都可能正是未标注的正确检出。
            certain_negative = np.asarray(road) == 0
            symbol[certain_negative] = 0
            qual = replace(qual, symbol=STATUS_MEASURED)

        return _pack_tensors(rgb, road, line, sub, qual, lane=lane, symbol=symbol)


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
