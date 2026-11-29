"""虚实跨域（BeamNG + 任意真实道路照片）标线与路面结构化感知子包。

核心入口：
* :class:`RoadRecognizer` — 零模拟器依赖的单图/批量感知引擎
* :class:`RoadPerceptionConfig` / :class:`RoadPerceptionOutput` — 显式配置与具名结构化输出
* :class:`CalibratedCamera` — 支持畸变参数与自车系投影及消失点动态外参补偿的通用相机
* :class:`CQRoadNet` / :class:`ChannelQualifiedRoadLoss` — 通道资格对齐多任务网络与损失
* :class:`RoadPerceptionSegmenterAdapter` — 无缝接入 BeamNG FSD 驾驶栈的兼容桥接器
"""
from __future__ import annotations

from .beamng_bridge import (
    CQRoadSemanticHead,
    RoadPerceptionSegmenterAdapter,
    to_beamng_lane_markings,
)
from .camera import (
    CalibratedCamera,
    ego_to_world,
    estimate_vanishing_point,
    pitch_yaw_delta_from_vp,
    project_uv_to_ego,
)
from .contracts import (
    IGNORE_INDEX,
    LONGITUDINAL_SUBCLASS_IDS,
    MarkingInstance,
    N_LINE_CLASSES,
    N_ROAD_CLASSES,
    N_SUBCLASSES,
    ROAD_CLASS_NAMES,
    RoadPerceptionConfig,
    RoadPerceptionOutput,
    STATUS_MEASURED,
    STATUS_UNKNOWN,
    SUBCLASS_NAMES,
    SampleQualification,
)
from .losses import ChannelQualifiedRoadLoss, DistillationRoadLoss, compute_gt_tangent_2theta
from .model import CQRoadNet, SUPPORTED_BACKBONES
from .recognizer import (
    RoadRecognizer,
    render_diagnostic_quad,
    render_perception_overlay,
)
from .temporal import TemporalRoadTracker
from .vectorizer import (
    extract_marking_instances,
    extract_road_contours,
    group_dashed_lane_segments,
)

__all__ = [
    "CQRoadNet",
    "CQRoadSemanticHead",
    "CalibratedCamera",
    "ChannelQualifiedRoadLoss",
    "DistillationRoadLoss",
    "IGNORE_INDEX",
    "LONGITUDINAL_SUBCLASS_IDS",
    "MarkingInstance",
    "N_LINE_CLASSES",
    "N_ROAD_CLASSES",
    "N_SUBCLASSES",
    "ROAD_CLASS_NAMES",
    "RoadPerceptionConfig",
    "RoadPerceptionOutput",
    "RoadPerceptionSegmenterAdapter",
    "RoadRecognizer",
    "TemporalRoadTracker",
    "STATUS_MEASURED",
    "STATUS_UNKNOWN",
    "SUBCLASS_NAMES",
    "SUPPORTED_BACKBONES",
    "SampleQualification",
    "compute_gt_tangent_2theta",
    "ego_to_world",
    "estimate_vanishing_point",
    "extract_marking_instances",
    "extract_road_contours",
    "group_dashed_lane_segments",
    "pitch_yaw_delta_from_vp",
    "project_uv_to_ego",
    "render_diagnostic_quad",
    "render_perception_overlay",
    "to_beamng_lane_markings",
]
