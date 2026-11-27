"""虚实跨域道路感知系统的数据、配置与结构化输出契约。

设计原则：
1. 零隐式环境变量读取：所有超参与行为开关统一封装在不可变的 ``RoadPerceptionConfig`` 中；
2. 零裸元组返回：所有预测与测量统一通过具名 ``dataclass`` 暴露，彻底杜绝将
   ``(road, line)`` 索引颠倒导致的测量事故；
3. 显式通道资格与 ``UNKNOWN``：区分“已测量实证（measured）”与“未标注/高不确定度（unknown）”。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import numpy as np

# ---------------------------------------------------------------------------
# 统一类别常量定义
# ---------------------------------------------------------------------------

ROAD_BACKGROUND = 0
ROAD_PAVED = 1
ROAD_CURB_SIDEWALK = 2
ROAD_CLASS_NAMES = ("background", "paved_road", "curb_or_sidewalk")
N_ROAD_CLASSES = len(ROAD_CLASS_NAMES)

LINE_NON_MARKING = 0
LINE_VISIBLE = 1
LINE_CLASS_NAMES = ("non_line", "visible_marking")
N_LINE_CLASSES = len(LINE_CLASS_NAMES)

SUB_NONE = 0
SUB_SOLID_WHITE = 1
SUB_DASHED_WHITE = 2
SUB_SOLID_YELLOW = 3
SUB_DASHED_YELLOW = 4
SUB_CROSSWALK_STOP = 5
SUB_ARROW_SYMBOL = 6
SUBCLASS_NAMES = (
    "none",
    "solid_white",
    "dashed_white",
    "solid_yellow",
    "dashed_yellow",
    "crosswalk_or_stop",
    "arrow_or_symbol",
)
N_SUBCLASSES = len(SUBCLASS_NAMES)

LONGITUDINAL_SUBCLASS_IDS = frozenset((
    SUB_SOLID_WHITE,
    SUB_DASHED_WHITE,
    SUB_SOLID_YELLOW,
    SUB_DASHED_YELLOW,
))

#: 面状/符号标线子类（斑马线·停止线·导向箭头·地面文字），与纵向车道边界线解耦监督。
SYMBOL_SUBCLASS_IDS = frozenset((SUB_CROSSWALK_STOP, SUB_ARROW_SYMBOL))

IGNORE_INDEX = 255

STATUS_MEASURED = "measured"
STATUS_UNKNOWN = "unknown"


def subclass_lut(ids) -> np.ndarray:
    """把一组子类别 ID 变成 256 元 bool 查找表，供 ``lut[smap]`` 直接用。

    ``np.isin(smap, ids)`` 每次调用都要对整张 ``H*W`` 类别图排序/哈希
    （实测全图 4.45 ms）；``subclass_map`` 是 ``uint8``，取值必在 0..255，
    所以查表在任何输入上都等价，且只花一次全图 gather（实测 0.74 ms）。

    表长固定 256 而不是按 ``N_SUBCLASSES``：若哪天出现越界值，
    ``lut[smap]`` 会直接抛 ``IndexError``，而不是静默当成"不属于该类"——
    宁可炸，也不要悄悄放宽判定。
    """
    lut = np.zeros(256, dtype=bool)
    lut[np.fromiter(sorted(int(i) for i in ids), dtype=np.intp)] = True
    return lut


def subclass_color_and_style(sub_id: int) -> tuple[str, str, bool]:
    """将细粒度子类别 ID 映射为 ``(color, style, is_lane_boundary)``。"""
    mapping = {
        SUB_NONE: ("unknown", "unknown", False),
        SUB_SOLID_WHITE: ("white", "solid", True),
        SUB_DASHED_WHITE: ("white", "dashed", True),
        SUB_SOLID_YELLOW: ("yellow", "solid", True),
        SUB_DASHED_YELLOW: ("yellow", "dashed", True),
        SUB_CROSSWALK_STOP: ("white", "transversal", False),
        SUB_ARROW_SYMBOL: ("white", "symbol", False),
    }
    return mapping.get(int(sub_id), ("unknown", "unknown", False))


@dataclass(frozen=True)
class SampleQualification:
    """单样本各监督通道的可信资格凭证。

    字段顺序是契约的一部分：``symbol`` 放在 ``subclass`` **之后**并带默认值，
    保证所有旧的位置参数/关键字参数调用保持有效。
    """

    road: str = STATUS_UNKNOWN
    line: str = STATUS_UNKNOWN
    subclass: str = STATUS_UNKNOWN
    symbol: str = STATUS_UNKNOWN
    domain: str = "unknown"
    source_id: str = ""

    @property
    def has_road(self) -> bool:
        return self.road == STATUS_MEASURED

    @property
    def has_line(self) -> bool:
        return self.line == STATUS_MEASURED

    @property
    def has_symbol(self) -> bool:
        return self.symbol == STATUS_MEASURED

    @property
    def has_subclass(self) -> bool:
        return self.subclass == STATUS_MEASURED

    def mask_tuple(self) -> tuple[bool, bool, bool]:
        """旧 3 通道资格掩码 ``(road, line, subclass)``，语义与顺序保持不变。"""
        return (self.has_road, self.has_line, self.has_subclass)

    def mask_tuple4(self) -> tuple[bool, bool, bool, bool]:
        """4 通道资格掩码 ``(road, line, symbol, subclass)``（symbol 固定在索引 2）。"""
        return (self.has_road, self.has_line, self.has_symbol, self.has_subclass)


@dataclass(frozen=True)
class RoadPerceptionConfig:
    """推理与后处理显式配置（冻结契约，不读 os.environ）。"""

    backbone: str = "segformer_b2"
    fpn_channels: int = 128
    infer_long_side: int = 640
    use_half: bool = True
    use_tta_flip: bool = False
    line_prob_threshold: float = 0.54
    road_prob_threshold: float = 0.45
    min_instance_confidence: float = 0.60
    constrain_to_road: bool = True
    road_contain_min_frac: float = 0.62
    uncertainty_gate: float = 0.82
    min_instance_pixels: int = 24
    min_polyline_span_px: float = 18.0
    polyline_simplify_eps_px: float = 2.0
    group_dashed_lanes: bool = True
    max_metric_sigma_m: float = 0.65
    enable_vp_compensation: bool = True
    # 符号头域外饱和熔断（C5-Rev，2026-11-22 裁决）。符号头只在 RLMD/BDD 上
    # 拿到过真值；comma10k 的 symbol 通道是 IGNORE_INDEX（裁决 #4），所以它在
    # 没见过的路面上会把 77%~80% 的像素判成斑马线/箭头（实测 comma 封存集
    # 200 帧：V1 0.8035 / V2 0.7698，同域 line 头只有 0.005）。单帧符号前景
    # 占比超过该阈值即判定出分布：不把符号叠加进 line 通道，整帧标高不确定。
    #
    # 2026-11-22 第二版裁决：0.35 → 0.05。0.35 会漏掉 3/200 帧，而这三帧
    # 合计贡献约 22 万假阳性像素（00013_f 单帧 9.8 万、TP=0），V2 的 comma
    # line IoU 因此只有 0.2558；收到 0.05 后升到 0.4791，五门全过。
    # symbol_frac 分布（同批复测）：comma 中位数 0.9406，BDD 中位数 0.0
    # p95 0.0022，RLMD p95 0.0451——域内代价可忽略（RLMD crosswalk 0.4490
    # → 0.4481）。注意 V1 在 BDD 有 20/200 帧过 0.05（V2 只有 1/200），
    # 所以这个默认值是按 V2/V3 谱系调的，换臂必须重测。
    symbol_saturation_frac: float = 0.05

    # 悬空路面碎片过滤（V4-post，2026-11-23）。
    # 只做绝对面积过滤（0.4% * H * W）时，夜间/立交场景会把远处天空暗区、
    # 仪表台、广告牌等孤立块保留成"路面"，在实拍图上留下明显的绿色孤岛。
    # 这里再加一道**相对主路面**的约束：面积小于
    # 「最大连通域面积 × road_fragment_min_rel_area」的分量丢弃。
    #
    # 取值 0.05 的来由（`scripts/diag_road_fragments.py` 在 4 张实拍图上实测）：
    # 真实近处路面被车道线切断后会剩下主路面的 9.83%（夜景大箭头那张），
    # 因此阈值**必须低于 0.098**，否则会砍掉真实路面。0.05 只清 <5% 的孤岛。
    # 设得过高的代价比留一点孤岛更严重——这条已在单测里钉住。
    # 设为 0.0 即完全关闭，逐位保持旧行为。
    road_fragment_min_rel_area: float = 0.05

    # 连通域子类别一致性平滑（Phase 4 模块 1b，2026-11-24）。
    #
    # 解码时 ``subclass_map`` 是逐像素裸 argmax，于是同一条双黄线会半截黄
    # 半截紫、斑马线里夹着零星箭头像素——这就是"花脸"。矢量化器**之后**会
    # 按连通笔划做一次概率加权多数投票，所以对外输出的实例子类别已经是干净
    # 的；但 ``subclass_map`` 本身（诊断四联图第 2 格、下游按像素取子类的
    # 消费端）仍然是花的。
    #
    # 这道平滑只改 ``subclass_map`` 的像素归属，不改 ``line_mask`` 的拓扑：
    # 对细长且纵向类占优的分量，把混进来的符号像素并回纵向多数类；对紧凑
    # 分量，只把占比 < 8% 的零星类别并回多数类。真实的结构性混合
    # （斑马线里同时有停止线）不受影响。
    #
    # 设为 False 时逐位保持旧行为。
    smooth_component_subclass: bool = True

    # 面状符号多边形实例提取（Phase 4 模块 1a，2026-11-24）。
    #
    # 旧路径对**所有**子类别统一走骨架细化 + 交点拆分。这对细长车道线是
    # 对的（保拓扑、防跨空地拉弦），但对近处大白箭头和斑马线是一场灾难：
    # 骨架会把分叉箭头剁成 3 根短棍、把短翼按 ``min_span`` 删掉，而且
    # ``median(skel_d) > 15`` 那条防反光水渍规则会把宽 16–25 px 的近处箭头
    # 整个判成水渍丢弃。
    #
    # 打开后，横向/符号组改走 ``findContours + approxPolyDP`` 提取**完整
    # 闭合外轮廓**，整根组合箭头保持为 1 个实例（``is_closed_contour=True``）。
    # 纵向车道线组的处理一字不动。
    #
    # 设为 False 时逐位保持旧行为。
    polygon_symbol_instances: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MarkingInstance:
    """单条矢量化道路标线实例（兼容任意 0°–360° 拍摄角度）。"""

    instance_id: int
    pixels_uv: np.ndarray          # (N, 2) float32 图像坐标 (u, v)
    subclass_id: int
    subclass: str
    color: str                     # "white" | "yellow" | "unknown"
    style: str                     # "solid" | "dashed" | "transversal" | "symbol"
    is_lane_boundary: bool
    confidence: float
    pixel_count: int
    arc_length_px: float
    mean_tangent_rad: float
    ego_xy: np.ndarray | None = None          # (N, 2) 自车系 (x_fwd_m, y_left_m)
    ego_valid: np.ndarray | None = None       # (N,) bool 可靠射程内标记
    ego_sigma_m: np.ndarray | None = None     # (N,) float32 雅可比横向标准差

    #: 该实例是否来自闭合外轮廓（面状符号/斑马线的多边形提取路径）。
    #: 默认 ``False``，对全部旧折线调用点保持兼容——它们构造实例时不传这个字段。
    is_closed_contour: bool = False

    def summary(self) -> dict:
        valid_ego = (
            int(np.count_nonzero(self.ego_valid))
            if self.ego_valid is not None
            else 0
        )
        return {
            "id": int(self.instance_id),
            "subclass": self.subclass,
            "color": self.color,
            "style": self.style,
            "is_lane_boundary": bool(self.is_lane_boundary),
            "is_closed_contour": bool(self.is_closed_contour),
            "confidence": round(float(self.confidence), 4),
            "points": int(len(self.pixels_uv)),
            "pixel_count": int(self.pixel_count),
            "arc_length_px": round(float(self.arc_length_px), 2),
            "valid_ego_points": valid_ego,
        }


@dataclass
class RoadPerceptionOutput:
    """道路标线与可行驶面感知的唯一具名输出结构。"""

    road_mask: np.ndarray               # (H, W) bool 铺装路面掩码
    curb_mask: np.ndarray               # (H, W) bool 路缘/人行道掩码
    line_mask: np.ndarray               # (H, W) bool 全部可见漆画标线掩码
    lane_line_mask: np.ndarray          # (H, W) bool 仅纵向车道边界线掩码（剔除斑马线/箭头）
    subclass_map: np.ndarray            # (H, W) uint8 0..6 细粒度标线类别图
    road_prob: np.ndarray               # (H, W) float32 铺装路面概率
    line_prob: np.ndarray               # (H, W) float32 可见标线概率
    uncertainty_map: np.ndarray         # (H, W) float32 [0, 1] 归一化预测熵
    unknown_mask: np.ndarray            # (H, W) bool 高不确定度/眩光/不可判定区域
    instances: list[MarkingInstance] = field(default_factory=list)
    road_contour_uv: list[np.ndarray] = field(default_factory=list)
    vanishing_point_uv: tuple[float, float] | None = None
    estimated_pitch_delta_rad: float = 0.0
    estimated_yaw_delta_rad: float = 0.0
    timing_ms: dict[str, float] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    #: ``line_head`` 前景概率（训练目标仍是 lane ∪ symbol 并集，故不是纯纵向线）。
    #: 纯旧权重或无符号头时为 ``None``。
    lane_prob: np.ndarray | None = None
    #: ``symbol_head`` 的**符号**前景概率（斑马线·停止线·箭头）；无符号头时为 ``None``。
    #: 注意 ``line_prob`` 是二者融合后的并集（``max``），与这两个解耦通道不同。
    symbol_prob: np.ndarray | None = None

    @property
    def lane_instances(self) -> list[MarkingInstance]:
        """仅返回可作为车道边界的纵向标线实例（不含斑马线/停止线/箭头）。"""
        return [inst for inst in self.instances if inst.is_lane_boundary]

    def digest(self) -> dict:
        h, w = self.line_mask.shape[:2]
        tot = float(max(1, h * w))
        return {
            "height": int(h),
            "width": int(w),
            "road_frac": round(float(self.road_mask.sum()) / tot, 5),
            "curb_frac": round(float(self.curb_mask.sum()) / tot, 5),
            "line_frac": round(float(self.line_mask.sum()) / tot, 5),
            "lane_line_frac": round(float(self.lane_line_mask.sum()) / tot, 5),
            "unknown_frac": round(float(self.unknown_mask.sum()) / tot, 5),
            "n_instances": len(self.instances),
            "n_lane_instances": len(self.lane_instances),
            "vanishing_point_uv": (
                [round(self.vanishing_point_uv[0], 2), round(self.vanishing_point_uv[1], 2)]
                if self.vanishing_point_uv is not None
                else None
            ),
            "pitch_delta_deg": round(float(np.rad2deg(self.estimated_pitch_delta_rad)), 3),
            "yaw_delta_deg": round(float(np.rad2deg(self.estimated_yaw_delta_rad)), 3),
            "timing_ms": {k: round(float(v), 3) for k, v in self.timing_ms.items()},
            "instances": [inst.summary() for inst in self.instances],
        }
