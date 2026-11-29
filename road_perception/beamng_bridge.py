"""BeamNG 双向桥接器：将新一代跨域 ``RoadRecognizer`` 无缝接入现有 FSD 感知与配对链。

无需任何硬编码 RGB/HSV 阈值门（不调用 ``paint_appearance``、``yellow_line_mask``、
``_classic_cv_line_masks`` 或 ``strip_soil_from_road``）：
1. ``to_beamng_lane_markings``：只将纵向车道边界（``is_lane_boundary=True``）转换
   为 ``beamng_autopilot.vision.lanes.LaneMarking``，自动过滤斑马线/停止线/箭头干扰；
2. ``RoadPerceptionSegmenterAdapter``：兼容现有 ``Segmenter`` 的 ``predict`` / ``detect_lines`` /
   ``offroad_mask`` 接口，可直接插入 ``SemanticHead`` 与 ``m5_pairing_probe``。
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from .camera import CalibratedCamera, ego_to_world
from .contracts import RoadPerceptionConfig, RoadPerceptionOutput
from .recognizer import RoadRecognizer


def _densify_polyline_uv(uv: np.ndarray, step_px: float = 4.0) -> np.ndarray:
    """将简化后的折线按固定像素步长加密采样，确保世界反投影拥有充足近/远场站点供 LanePairer 插值。"""
    if len(uv) < 2:
        return uv
    segs: list[np.ndarray] = []
    for k in range(len(uv) - 1):
        p0, p1 = uv[k], uv[k + 1]
        d = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        n_sub = max(2, int(np.ceil(d / max(1.0, step_px))) + 1)
        t = np.linspace(0.0, 1.0, n_sub, endpoint=(k == len(uv) - 2))
        pts = p0[None, :] + t[:, None] * (p1 - p0)[None, :]
        segs.append(pts)
    return np.vstack(segs).astype(float)


def to_beamng_lane_markings(
    out: RoadPerceptionOutput,
    cam_model,
    pos,
    heading: float,
    *,
    ground_z: float | None = None,
    rotation=None,
) -> list:
    """将 ``RoadPerceptionOutput`` 中的纵向标线实例转换为加密世界站点 ``LaneMarking`` 列表。"""
    from beamng_autopilot.vision.lanes import LaneMarking, _back_project_many
    from beamng_autopilot.vision.segmentation import merge_close_candidates

    p = np.asarray(pos, dtype=float)
    gz = float(p[2]) - 0.17 if ground_z is None and p.size > 2 else float(ground_z or 0.0)

    markings: list[LaneMarking] = []
    for inst in out.lane_instances:
        raw_uv = np.asarray(inst.pixels_uv, dtype=float)
        if len(raw_uv) < 2:
            continue
        uv = _densify_polyline_uv(raw_uv, step_px=4.0)
        if cam_model is not None:
            if rotation is None:
                world_pts, ok = _back_project_many(
                    uv[:, 0], uv[:, 1], cam_model, p, float(heading), gz
                )
            else:
                world_pts, ok = _back_project_many(
                    uv[:, 0], uv[:, 1], cam_model, p, float(heading), gz, rotation=rotation
                )
            rel = world_pts[ok] - p[:2][None, :]
            dist = np.hypot(rel[:, 0], rel[:, 1]) if len(rel) else np.zeros(0)
            in_range = (dist >= 1.5) & (dist <= 45.0)
            w_valid = world_pts[ok][in_range]
            p_valid = uv[ok][in_range]
        elif inst.ego_xy is not None and inst.ego_valid is not None:
            w_valid = ego_to_world(inst.ego_xy[inst.ego_valid], p, float(heading))
            p_valid = raw_uv[inst.ego_valid]
        else:
            continue

        if len(w_valid) < 2:
            continue
        kind = "dashed" if inst.style == "dashed" else "solid"
        color = inst.color if inst.color in ("white", "yellow") else "white"
        markings.append(
            LaneMarking(
                world=np.asarray(w_valid, dtype=float),
                pixels=np.asarray(p_valid, dtype=float),
                color=color,
                kind=kind,
                confidence=float(inst.confidence),
                meta={
                    "source": "cq_roadnet",
                    "subclass": inst.subclass,
                    "learned_frac": 1.0,
                    "on_road_frac": 1.0,
                },
            )
        )
    if len(markings) > 1:
        markings, _ = merge_close_candidates(markings, pos=p, heading=float(heading))
    return markings


class RoadPerceptionSegmenterAdapter:
    """实现 ``Segmenter`` 兼容协议的适配器，供 ``SemanticHead`` 零改动挂载新模型。"""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        config: RoadPerceptionConfig | None = None,
        device: str | None = None,
    ):
        self.recognizer = RoadRecognizer(
            checkpoint_path=checkpoint_path, config=config, device=device
        )
        self.model_path = Path(checkpoint_path)
        self.device = self.recognizer.device
        self.route_is_dirt = False
        self.last_timing_ms: dict[str, float | None] = {}
        self._last_output: RoadPerceptionOutput | None = None

    def reset(self) -> None:
        self._last_output = None

    def recognize_structured(
        self, frame_rgb: np.ndarray, cam_model=None
    ) -> RoadPerceptionOutput:
        cal = CalibratedCamera.from_beamng_camera(cam_model) if cam_model is not None else None
        out = self.recognizer.recognize(frame_rgb, camera=cal)
        self._last_output = out
        self.last_timing_ms = {
            "preprocess": out.timing_ms.get("preprocess"),
            "inference_decode": out.timing_ms.get("inference"),
            "postprocess": out.timing_ms.get("postprocess"),
            "probabilities": 0.0,
            "total": out.timing_ms.get("total"),
        }
        return out

    def predict(self, frame_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """保持旧接口返回 ``(road_mask, lane_line_mask)``，但推荐使用 ``recognize_structured``。"""
        out = self.recognize_structured(frame_rgb)
        return out.road_mask, out.lane_line_mask

    def detect_lines(
        self,
        frame_rgb: np.ndarray,
        cam_model,
        pos,
        heading: float,
        ground_z: float | None = None,
        *,
        line_mask: np.ndarray | None = None,
        road_mask: np.ndarray | None = None,
        rotation=None,
        debug: dict | None = None,
    ) -> list:
        _ = (line_mask, road_mask)
        out = self.recognize_structured(frame_rgb, cam_model=cam_model)
        marks = to_beamng_lane_markings(
            out, cam_model, pos, heading, ground_z=ground_z, rotation=rotation
        )
        if debug is not None:
            debug["cq_roadnet"] = out.digest()
        return marks

    def offroad_mask(self, frame_rgb: np.ndarray) -> np.ndarray:
        out = self.recognize_structured(frame_rgb)
        return ~out.road_mask


class CQRoadSemanticHead:
    """原生适配 ``beamng_autopilot.vision.hydra.HydraNet`` 与 ``FSDStack`` 的跨域语义感知头。

    相比旧 ``SemanticHead`` 的优势：
    1. 单次前向同时产出 ``road / line / offroad / curb / crosswalk`` 五路掩码；
    2. 零手工 HSV 黄线先验与经典边缘回退污染，全天候（黎明/浓雾/雨天）一致稳定；
    3. 原生输出每条车道边界的 ``solid / dashed`` 与 ``white / yellow`` 属性，
       直接赋能 ``LaneTopologyHead`` 判定实线禁越与虚线允许变道，并暴露前方斑马线/停止线信号。
    """

    name = "semantic"

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        config: RoadPerceptionConfig | None = None,
        device: str | None = None,
    ):
        self.adapter = RoadPerceptionSegmenterAdapter(
            checkpoint_path=checkpoint_path, config=config, device=device
        )

    def reset(self) -> None:
        self.adapter.reset()

    def run(self, ctx) -> object:
        from beamng_autopilot.vision.hydra import TaskOutput
        from .contracts import SUB_CROSSWALK_STOP

        res = TaskOutput()
        perc = self.adapter.recognize_structured(ctx.frame_rgb, cam_model=ctx.cam)
        crosswalk_mask = perc.subclass_map == SUB_CROSSWALK_STOP
        res.masks["road"] = perc.road_mask
        res.masks["line"] = perc.lane_line_mask
        res.masks["offroad"] = ~perc.road_mask
        res.masks["curb"] = perc.curb_mask
        res.masks["crosswalk"] = crosswalk_mask

        markings: list = []
        if getattr(ctx, "role", "front_main") == "front_main":
            markings = to_beamng_lane_markings(
                perc,
                ctx.cam,
                ctx.pos,
                ctx.heading,
                ground_z=getattr(ctx, "ground_z", 0.0),
                rotation=getattr(ctx, "rotation", None),
            )
        res.meta["markings"] = markings
        res.meta["has_crosswalk_or_stop"] = bool(np.count_nonzero(crosswalk_mask) >= 60)
        res.meta["semantic_ms"] = {
            "prediction": perc.timing_ms.get("inference", 0.0),
            "markings": perc.timing_ms.get("postprocess", 0.0),
            "total": perc.timing_ms.get("total", 0.0),
        }
        res.meta["cq_digest"] = perc.digest()
        return res
