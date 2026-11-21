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

IGNORE_INDEX = 255

STATUS_MEASURED = "measured"
STATUS_UNKNOWN = "unknown"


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
    """单样本各监督通道的可信资格凭证。"""

    road: str = STATUS_UNKNOWN
    line: str = STATUS_UNKNOWN
    subclass: str = STATUS_UNKNOWN
    domain: str = "unknown"
    source_id: str = ""

    @property
    def has_road(self) -> bool:
        return self.road == STATUS_MEASURED

    @property
    def has_line(self) -> bool:
        return self.line == STATUS_MEASURED

    @property
    def has_subclass(self) -> bool:
        return self.subclass == STATUS_MEASURED

    def mask_tuple(self) -> tuple[bool, bool, bool]:
        return (self.has_road, self.has_line, self.has_subclass)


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
