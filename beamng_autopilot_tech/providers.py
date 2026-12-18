"""BeamNG.tech sensor providers built on beamngpy Camera/LiDAR sensors."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from beamng_autopilot.config import EGO_ORIGIN_GROUND_GAP_M
from beamng_autopilot.vehicle_body import CORRIDOR_HALF_WIDTH_M
from beamng_autopilot.perception import (
    LIDAR_GROUND_CLEARANCE_M,
    LIDAR_MAX_HEIGHT_M,
    LidarClusterTracker,
    Obstacle,
    _cluster_points,
    _local_ground_z,
    _split_raycast_sectors,
    downsample_cloud,
    last_error,
    lidar_obstacles,
    merge_obstacles,
    scan_obstacles_all,
)
from beamng_autopilot.runtime import CameraProvider, RangeProvider, RangeSample
from beamng_autopilot.vision.ring import (
    CAMERA_RING,
    FRONT_MAIN,
    CameraMount,
    camera_ring_models,
)
from beamng_autopilot.vision.projection import CameraModel

# Sensor names must be unique per game instance: two Python processes
# attaching to the same BeamNG.tech (e.g. the lane viewer and the autopilot,
# or a stale viewer left running) would collide on a shared name and one of
# them gets None/empty polls.  A per-process suffix makes cross-process
# collisions impossible; within one process the name stays stable so
# reconnects do not leak sensors.
_PID = os.getpid()


CAMERA_POS = (0.0, -1.216, 1.386)
CAMERA_DIR = (0.0, -0.99994, -0.0112)
CAMERA_UP = (0.0, -0.0112, 0.99994)
CAMERA_FOV_DEG = 65.0

LIDAR_POS = (0.0, 0.0, 1.7)
LIDAR_VERTICAL_RES = 16
# The pipeline already filters the cloud to <=55 m, so a 120 m sensor
# just returns more terrain points to read and downsample on the mountain
# route.  80 m keeps the full usable range and roughly halves the cloud.
LIDAR_MAX_DIST = 80.0
LIDAR_DENSITY = 8
LIDAR_POLL_RETRIES = 3  # (kept for reference; scan() now polls once per
                        # worker cycle and retries on the next cycle)
LIDAR_MAX_POINTS = 4500
LIDAR_SELF_MARGIN = 0.3
# Cluster obstacles only inside 30 m (5 s at 6 m/s): the planner's
# brake band is 25 m and the safety stop band is 8 m, so nothing
# actionable lives beyond it; the 40 m radius fed ~40% more points to
# the clusterer for no decision value.
LIDAR_OBSTACLE_RADIUS = 30.0

BLACK_FRAME_MAX_MEAN = 1.0
BLACK_FRAME_RETRIES = 2
BLACK_FRAME_RETRY_DELAY_S = 0.1


# ── 图形质量前置检查 ──────────────────────────────────────────────
# BeamNG.tech 的 Camera/LiDAR 传感器依赖 GPU prepass buffer：当画质
# 处于 'Lowest' 时引擎不生成该 buffer，传感器一旦创建，GPU Request
# Manager 会以每秒数千条的频率刷 "Failed to get prepass buffer"，渲染
# 线程被拖死，游戏窗口直接卡成"未响应"（实测 4 份 beamng.log 全部复现）。
# 因此在创建任何 Tech 传感器之前先读 settings.json，命中 Lowest 就打印
# 明确的中文提示并中止启动，而不是让游戏默默卡死。
_GRAPHICS_QUALITY_KEYS = (
    "GraphicLightingQuality",
    "GraphicShaderQuality",
    "GraphicMeshQuality",
    "GraphicTextureQuality",
    "GraphicShadowsQuality",
)


def check_graphics_quality(user_dir) -> None:
    """Raise RuntimeError when the Tech user's graphics preset is 'Lowest'.

    读取 ``<user_dir>/current/settings/settings.json``，只要任一关键画质项
    为 ``Lowest`` 就中止（该画质下 Tech 传感器会刷爆 GPU prepass buffer，
    导致游戏窗口未响应）。设置文件缺失/不可读时只打印警告并放行。
    """
    path = Path(user_dir) / "current" / "settings" / "settings.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        print("[tech] WARNING: 无法读取图形设置 "
              f"{path}（继续创建传感器，若卡死请检查画质是否为 Lowest）")
        return
    lowest = [k for k in _GRAPHICS_QUALITY_KEYS
              if str(data.get(k, "")).strip().lower() == "lowest"]
    if not lowest:
        return
    print("[tech] ✗ 检测到图形质量为 'Lowest'，无法创建 Camera/LiDAR 传感器：")
    for k in lowest:
        print(f"[tech]   - {k} = Lowest")
    print("[tech] 'Lowest' 画质下引擎不生成 GPU prepass buffer，Tech 传感器")
    print("[tech] 一创建就会把游戏卡成窗口未响应（实测稳定复现）。")
    print("[tech] 请在游戏 选项 → 图形 里把 光照质量(Lighting Quality) 至少")
    print("[tech] 调到 Low（建议 Normal 或更高），然后重启游戏再试。")
    raise RuntimeError(
        "graphics quality is 'Lowest' which breaks Tech camera/LiDAR "
        "sensors; raise Lighting Quality to Low+ in the game settings "
        "and restart BeamNG.tech first")


def _frame_is_black(frame, max_mean: float = BLACK_FRAME_MAX_MEAN) -> bool:
    """True when a camera frame is an all-black/stale shared-memory read."""
    if frame is None or frame.size == 0:
        return True
    return float(np.mean(np.asarray(frame, dtype=np.float32))) < max_mean


class TechCameraProvider(CameraProvider):
    """Front camera attached to the ego vehicle on BeamNG.tech."""

    def __init__(self, conn, width: int = 1076, height: int = 806,
                 annotations: bool = False) -> None:
        check_graphics_quality(conn.user_dir)
        from beamngpy.sensors import Camera

        self.conn = conn
        self.name = f"autopilot_front_{_PID}"
        self.annotations = bool(annotations)
        with conn.io_lock:
            self.camera = Camera(
                self.name,
                conn.bng,
                conn.vehicle,
                requested_update_time=0.05,
                pos=CAMERA_POS,
                dir=CAMERA_DIR,
                up=CAMERA_UP,
                resolution=(int(width), int(height)),
                field_of_view_y=CAMERA_FOV_DEG,
                near_far_planes=(0.05, 150.0),
                is_using_shared_memory=True,
                is_render_colours=True,
                is_render_annotations=self.annotations,
                is_render_instance=False,
                is_render_depth=False,
                is_visualised=False,
            )
        self.width = int(width)
        self.height = int(height)

    def _poll(self) -> dict:
        last_error: RuntimeError | None = None
        for attempt in range(BLACK_FRAME_RETRIES):
            with self.conn.io_lock:
                data = self.camera.poll()
            image = data.get("colour")
            if image is None:
                last_error = RuntimeError(
                    "tech camera returned no colour frame")
            else:
                frame = np.ascontiguousarray(
                    np.asarray(image), dtype=np.uint8).copy()
                if not _frame_is_black(frame):
                    return data
                last_error = RuntimeError(
                    "tech camera returned a black frame")
            if attempt + 1 < BLACK_FRAME_RETRIES:
                time.sleep(BLACK_FRAME_RETRY_DELAY_S)
        raise last_error

    def grab(self) -> np.ndarray:
        data = self._poll()
        return np.ascontiguousarray(
            np.asarray(data.get("colour")), dtype=np.uint8).copy()

    def grab_annotated(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (RGB frame, annotation frame); requires annotations=True."""
        data = self._poll()
        rgb = np.ascontiguousarray(
            np.asarray(data.get("colour")), dtype=np.uint8).copy()
        ann = data.get("annotation")
        if ann is None:
            raise RuntimeError("tech camera returned no annotation frame "
                               "(annotations mode not enabled)")
        return rgb, np.ascontiguousarray(
            np.asarray(ann), dtype=np.uint8).copy()

    def camera_model(self, pos, heading, width, height,
                     fallback: CameraModel | None = None,
                     rotation=None) -> CameraModel:
        # Real-vehicle logic (Tesla / Xpeng style): sensor extrinsics are
        # fixed by calibration and only the vehicle's full 6-DOF pose (the
        # rotation quaternion) is fed in at runtime.  The pose is applied
        # inside CameraModel.camera_pose(), so slopes (pitch/roll) are
        # handled correctly and no per-frame GE round-trips are needed.
        # (The earlier get_position/get_direction approach cost two
        # round-trips per frame and its 0.15 s cache could not survive the
        # 6 Hz viewer loop, so it was replaced by this zero-query design.)
        #
        # CAMERA_* are in BeamNG vehicle-local axes (forward = -Y); the
        # core CameraModel uses (right, fwd, up) local axes, so the y
        # components are negated.
        return CameraModel(
            offset=np.array([CAMERA_POS[0], -CAMERA_POS[1], CAMERA_POS[2]]),
            fwd_local=np.array([CAMERA_DIR[0], -CAMERA_DIR[1],
                                CAMERA_DIR[2]]),
            up_local=np.array([CAMERA_UP[0], -CAMERA_UP[1], CAMERA_UP[2]]),
            fov_deg=CAMERA_FOV_DEG,
            width=int(width),
            height=int(height),
        )

    def close(self) -> None:
        with self.conn.io_lock:
            self.camera.remove()


@dataclass
class _RawRange:
    """Connection-read payload handed from ``fetch`` to ``process``."""

    cloud: np.ndarray = field(
        default_factory=lambda: np.empty((0, 3), dtype=float))
    lua_obstacles: list = field(default_factory=list)
    ray_hits: list = field(default_factory=list)
    heading: float | None = None
    radius: float = 55.0
    meta: dict = field(default_factory=dict)
    tracker_epoch: int | None = None  # live payload only, not replay data


def _process_meta(payload):
    """Worker diagnostics must never mutate the acquisition receipt."""
    meta = dict(payload.meta)
    meta["source_errors"] = dict(meta.get("source_errors", {}))
    for field in ("source_started_t", "lua_fan", "source_valid"):
        if field in meta:
            meta[field] = dict(meta[field])
    meta["process_started_t"] = time.time()
    return meta


def _near_returns(points, ox, oy):
    """Filter the local ground plane before merging close hits with Lua."""
    near = downsample_cloud(points)
    if len(near) >= 4:
        height = near[:, 2] - _local_ground_z(near, ox, oy)
        near = near[(height >= LIDAR_GROUND_CLEARANCE_M) & (height <= LIDAR_MAX_HEIGHT_M)]
    return [(float(x), float(y)) for x, y, _ in near]


def _corridor_returns(cloud, along, across, mask, ground_z, grade):
    """Keep the nearest elevated return per forward XY cell, before voxel thinning.

    Work in grade-corrected height. A wall can be the only thing seen in a
    range slice, so its own lowest point cannot prove a raised road surface.
    Use neighbouring sampled ground where available. Do not extrapolate a
    distant hillside down to the height of the road under the car.
    """
    ix = np.flatnonzero(mask)
    if not len(ix):
        return []
    x, y = along[ix], across[ix]
    z = cloud[ix, 2] - (ground_z + grade * x)
    station = np.floor(x * 2).astype(np.intp)
    low = np.full(station.max() + 1, np.inf)
    np.minimum.at(low, station, z)
    # Carry a lower neighbouring road return into a vertical face, but
    # never use an unseen slice as evidence of clear road.
    prev = np.r_[np.inf, low[:-1]]
    base = np.minimum(low, prev)[station]
    # In the brake band and in isolated slices without road returns,
    # preserve a sparse obstacle above the local vehicle tangent.
    base = np.where((x <= 8.) | ~np.isfinite(prev[station]), np.minimum(base, 0.), base)
    height = z - base
    valid = (height >= LIDAR_GROUND_CLEARANCE_M) & (height <= LIDAR_MAX_HEIGHT_M)
    if not valid.any():
        return []
    x, y, ix = x[valid], y[valid], ix[valid]
    # At 0.20 x 0.10 m the number of representatives is bounded independently of
    # cloud density. Preserve actual points (not cell centres or means).
    col = np.floor((y + CORRIDOR_HALF_WIDTH_M) * 10).astype(np.intp)
    key = np.floor(x * 5).astype(np.intp) * (int(col.max()) + 1) + col
    closest = np.full(key.max() + 1, np.inf)
    np.minimum.at(closest, key, x)
    first = np.full(len(closest), len(ix), dtype=np.intp)
    hit = x == closest[key]
    np.minimum.at(first, key[hit], np.flatnonzero(hit))
    return [(float(a), float(b)) for a, b in cloud[ix[first[first < len(ix)]], :2]]


def _front_margin_return(cloud, along, across, band, front_m, half_w, ground_z, grade):
    """Retain a raised return just outside the measured nose.

    The padded rectangle protects the clustering layer from wheel and body
    echoes. Its front margin is outside the vehicle. Check the original
    points there before any XY voxel can merge a post into the ground.
    """
    ix = np.flatnonzero(band & (along > front_m + 1e-6)
                        & (np.abs(across) <= half_w))
    if not len(ix):
        return None
    height = cloud[ix, 2] - (ground_z + grade * along[ix])
    ix = ix[(height >= LIDAR_GROUND_CLEARANCE_M) & (height <= LIDAR_MAX_HEIGHT_M)]
    if not len(ix):
        return None
    i = ix[np.argmin(along[ix])]
    return (float(cloud[i, 0]), float(cloud[i, 1])), float(along[i] - front_m)


class TechRangeProvider(RangeProvider):
    """LiDAR plus scenario/vehicle obstacle sources on BeamNG.tech.

    Declares the two-phase range split: ``fetch`` holds ``io_lock`` for
    sensor reads, ``process`` clusters without that lock. Per-sample timings
    distinguish IO from CPU work; socket access remains on the caller thread.
    """

    range_split = True
    range_source_receipts = True

    def __init__(self, conn) -> None:
        check_graphics_quality(conn.user_dir)
        from beamngpy.sensors import Damage, Lidar

        self.conn = conn
        self.name = f"autopilot_lidar_{_PID}"
        self.damage_name = "damage"
        with conn.io_lock:
            conn.vehicle.sensors.poll()
            self._ego_front_m, self._ego_rear_m, self._ego_half_w = self._ego_extents()
            # Legacy replay headers contain the half-length. New samples
            # also freeze both measured offsets in the acquisition metadata.
            self._ego_half_len = (self._ego_front_m + self._ego_rear_m) / 2
            self.lidar = Lidar(
                self.name,
                conn.bng,
                conn.vehicle,
                requested_update_time=0.1,
                pos=LIDAR_POS,
                dir=CAMERA_DIR,
                up=CAMERA_UP,
                vertical_resolution=LIDAR_VERTICAL_RES,
                max_distance=LIDAR_MAX_DIST,
                density=LIDAR_DENSITY,
                is_360_mode=True,
                is_using_shared_memory=True,
                is_visualised=False,
            )
        self._lidar_tracker = LidarClusterTracker()
        # Damage sensor (plan §12 gate #1): beamngpy's ground-truth body
        # deformation readout, polled with the rest of the sensors and
        # logged per frame so collision_count is measurable.  It is
        # attached here (Tech only) and read through Connector.read_damage_total.
        try:
            with conn.io_lock:
                self.damage = Damage()
                # the ONLY attach path in beamngpy 1.35:
                # vehicle.sensors.attach(name, sensor) - it calls the
                # sensor's own attach(vehicle, name) hook internally, so
                # calling that hook by hand (wrong signature) would raise
                # and silently leave the metric unmeasured
                conn.vehicle.sensors.attach(self.damage_name, self.damage)
        except Exception as exc:  # never block driving on a metric sensor
            print(f"[tech] damage sensor unavailable: {exc}")

    def reset_tracking(self) -> None:
        """Fence delayed pre-teleport clustering without joining a worker."""
        self._tracker_epoch = getattr(self, "_tracker_epoch", 0) + 1
        self._lidar_tracker = LidarClusterTracker()

    def _ego_extents(self) -> tuple[float, float, float]:
        """Horizontal nose, tail and lateral reach from the *state* origin."""
        st = self.conn.vehicle.state
        origin = np.asarray(st["pos"][:2], dtype=float)
        fwd = np.asarray(st["dir"][:2], dtype=float)
        norm = np.linalg.norm(fwd)
        if not np.isfinite(norm) or norm < 1e-6:
            raise ValueError("invalid vehicle axis for LiDAR calibration")
        fwd = fwd / norm
        bbox = self.conn.vehicle.get_bbox()
        corners = np.array([bbox[f"{end}_bottom_{side}"][:2]
                            for end in ("front", "rear") for side in ("left", "right")],
                           dtype=float) - origin
        along = corners @ fwd
        across = corners @ np.array([-fwd[1], fwd[0]])
        if (not np.isfinite(corners).all() or not (along.min() < 0 < along.max())
                or not (across.min() < 0 < across.max())):
            raise ValueError("vehicle origin outside measured LiDAR footprint")
        return float(along.max()), float(-along.min()), float(np.abs(across).max())

    def _ego_heading(self) -> float | None:
        """Heading of the last polled vehicle state, if available."""
        try:
            st = self.conn.vehicle.state
            d = st.get("dir") if st else None
            if d is None:
                return None
            return float(np.arctan2(float(d[1]), float(d[0])))
        except Exception:
            return None

    def _ego_grade(self) -> float:
        """Slope of the vehicle axis, from the same polled state as yaw."""
        try:
            x, y, z = self.conn.vehicle.state["dir"][:3]
            length = np.hypot(float(x), float(y))
            if length > 1e-6 and np.isfinite(length) and np.isfinite(float(z)):
                return float(z) / float(length)
        except (AttributeError, KeyError, IndexError, TypeError, ValueError, OverflowError):
            return 0.
        return 0.

    def arm_replay_capture(self, directory) -> None:
        """Opt-in first valid warmup payload; never enabled by normal driving."""
        self._replay_capture_lock = threading.Lock()
        self._replay_capture_dir = directory
        self._replay_capture_result = {"status": "pending"}

    def disarm_replay_capture(self) -> dict:
        """Join any diagnostic write before measurement, including async warmup."""
        lock = getattr(self, "_replay_capture_lock", None)
        if lock is None:
            return {}
        with lock:
            self._replay_capture_dir = None
            return dict(getattr(self, "_replay_capture_result", {}) or {})

    def _capture_replay(self, payload, pos) -> None:
        with self._replay_capture_lock:
            capture_dir = self._replay_capture_dir
            if capture_dir is None:
                return
            # Disarm BEFORE the write: a failed/partial diagnostic may not
            # repeatedly tax the control loop or overwrite evidence.
            self._replay_capture_dir = None
            try:
                from beamng_autopilot.experiments.range_replay import write_replay
                self._replay_capture_result = write_replay(
                    capture_dir, payload, pos=pos,
                    ego_half_len=self._ego_half_len, ego_half_width=self._ego_half_w)
            except Exception as exc:
                self._replay_capture_result = {"status": "failed", "reason": str(exc)}
            payload.meta["replay_capture"] = dict(self._replay_capture_result)

    def fetch(self, pos, ego_vid=None, radius: float = 55.0):
        """Connection-only phase: LiDAR poll + Lua fan, under ``io_lock``.

        Returns a payload for :meth:`process`.  Every CPU-side step
        (corridor/near masks, downsampling, ground removal) moved out of
        the lock so the heavy half can run on a worker thread while the
        control loop keeps stepping through that same lock.  ``scan()``
        stays exactly ``process(fetch(...))``.
        """
        cloud = np.empty((0, 3), dtype=float)
        fetch_t0 = time.perf_counter()
        meta = {"schema": "range-timing-v1", "source_poll_started_t": time.time(),
                "age_basis": "poll_start_proxy",
                "sensor_capture_t": None, "lidar_unpack_ms": None, "source_errors": {},
                "source_started_t": {}, "scan_radius_m": float(radius)}
        lua_obstacles: list[Obstacle] = []
        ray_hits: list[tuple[float, float]] = []
        fan: dict = {}
        heading: float | None = None
        with self.conn.io_lock:
            meta["lock_wait_ms"] = 1000.0 * (time.perf_counter() - fetch_t0)
            lidar_t0 = time.perf_counter()
            meta["source_started_t"]["lidar"] = time.time()
            try:
                data = self.lidar.poll()
                meta["lidar_poll_ms"] = 1000.0 * (time.perf_counter() - lidar_t0)
                unpack_t0 = time.perf_counter()
                cloud = np.asarray(data.get("pointCloud"), dtype=float)
                if cloud.size == 0:
                    cloud = np.empty((0, 3), dtype=float)
                elif cloud.ndim != 2 or cloud.shape[1] < 3:
                    raise ValueError("malformed LiDAR point cloud")
                else:
                    cloud = cloud[:, :3]
                    cloud = cloud[np.isfinite(cloud).all(axis=1)]
                    if not len(cloud):
                        raise ValueError("no finite LiDAR points")
                heading = self._ego_heading()
                if heading is None or not np.isfinite(heading):
                    raise ValueError("missing LiDAR heading")
                meta["ego_front_m"] = getattr(self, "_ego_front_m", self._ego_half_len)
                meta["ego_rear_m"] = getattr(self, "_ego_rear_m", self._ego_half_len)
                meta["ego_grade"] = self._ego_grade()
                meta["lidar_unpack_ms"] = 1000.0 * (time.perf_counter() - unpack_t0)
            except Exception as exc:
                cloud = np.empty((0, 3), dtype=float)
                meta["source_errors"]["lidar"] = str(exc)
                print(f"[tech] lidar scan failed: {exc}")
            finally:
                meta.setdefault("lidar_poll_ms", 1000.0 * (time.perf_counter() - lidar_t0))
            lua_t0 = time.perf_counter()
            meta["source_started_t"]["lua"] = time.time()
            try:
                # Scenario / vehicle registry / raycast fan (shared with
                # Steam).  The dense 360 LiDAR is a first-class obstacle
                # channel on top of this (lidar_obstacles in process())
                # instead of a fallback, so vehicles / pedestrians /
                # unexpected objects stay covered even without the camera.
                probe = None
                if hasattr(self, "_ego_front_m") and heading is not None:
                    probe = (heading, self._ego_front_m, self._ego_half_w, meta["ego_grade"])
                lua_obstacles, ray_hits = scan_obstacles_all(
                    self.conn.bng, ego_vid, pos, radius=radius,
                    return_hits=True, raycast_status=fan, bumper_probe=probe)
                if fan.get("bumper_m") is not None:
                    meta["lua_bumper_m"] = fan["bumper_m"]
                # A transport error is swallowed by the legacy scanner.
                # Use this request's receipt, never a shared last_error.
                if fan.get("ok") is not True:
                    meta["source_errors"]["lua"] = fan.get("error") or "missing raycast receipt"
            except Exception as exc:
                meta["source_errors"]["lua"] = str(exc)
                last_error["raycast"] = str(exc)
                print(f"[tech] raycast scan failed: {exc}")
            finally:
                meta["lua_poll_ms"] = 1000.0 * (time.perf_counter() - lua_t0)
        meta["fetch_ms"] = 1000.0 * (time.perf_counter() - fetch_t0)
        meta["fetch_finished_t"] = time.time()
        meta["finite_cloud_points"] = len(cloud)
        meta["source_valid"] = {
            "lidar": len(cloud) > 0 and "lidar" not in meta["source_errors"],
            "lua": fan.get("ok") is True and "lua" not in meta["source_errors"],
        }
        meta["lua_hits"] = len(ray_hits)
        meta["lua_fan"] = dict(fan)
        payload = _RawRange(cloud=cloud, lua_obstacles=list(lua_obstacles),
                            ray_hits=list(ray_hits), heading=heading,
                            radius=float(radius), meta=meta,
                            tracker_epoch=getattr(self, "_tracker_epoch", 0))
        capture_dir = getattr(self, "_replay_capture_dir", None)
        if capture_dir is not None and len(cloud) >= 4 and not meta["source_errors"]:
            self._capture_replay(payload, pos)
        return payload

    def _corridor(self, payload, pos, meta, radius):
        """Return raw hits and the shared self mask in acquisition coordinates."""
        cloud, heading = payload.cloud, payload.heading
        ox, oy = float(pos[0]), float(pos[1])
        oz = float(pos[2])
        dist = np.hypot(cloud[:, 0] - ox, cloud[:, 1] - oy)
        keep = ((dist >= 2.5) & (dist <= radius)
                & (np.abs(cloud[:, 2] - oz) <= 4.0))
        # Near-field 360-LiDAR points (1-2.5 m) are kept ONLY for the
        # raw-sensor emergency-stop / approach-speed layer
        # (forward_clearance_m).  The cluster/corridor pool still starts
        # at 2.5 m so the own car's tail / wheel guards do not become
        # road obstacles, but a wall 1-2 m off the bonnet must remain
        # visible or the car floors the throttle into it while standing
        # still (throttle=94.7% at v=0).
        near_keep = ((dist >= 1.0) & (dist < 2.5)
                     & (np.abs(cloud[:, 2] - oz) <= 4.0))
        front = None
        front_m = float(meta.get("ego_front_m", self._ego_half_len))
        rear_m = float(meta.get("ego_rear_m", self._ego_half_len))
        if not (0 < front_m < np.inf and 0 < rear_m < np.inf):
            raise ValueError("invalid LiDAR footprint")
        corridor = []
        on_car = np.zeros(len(cloud), dtype=bool)
        if heading is not None:
            uf = np.array([np.cos(heading), np.sin(heading)])
            ur = np.array([-uf[1], uf[0]])
            local = cloud[:, :2] - np.asarray(pos[:2], dtype=float)
            along, across = local @ uf, local @ ur
            on_car = ((along <= front_m + LIDAR_SELF_MARGIN)
                      & (along >= -rear_m - LIDAR_SELF_MARGIN)
                      & (np.abs(across) <= self._ego_half_w + LIDAR_SELF_MARGIN))
            # A short nose may end before the 2.5 m radial cut. Cover
            # both exclusions and avoid re-adding their ground as raw hits.
            band = on_car | (near_keep & (along > front_m)
                             & (np.abs(across) <= self._ego_half_w))
            front = _front_margin_return(
                cloud, along, across, band, front_m, self._ego_half_w,
                oz - EGO_ORIGIN_GROUND_GAP_M, meta.get("ego_grade", 0.))
            keep = keep & ~on_car
            near_keep = near_keep & ~band
            strip = ((along > front_m) & (along <= LIDAR_OBSTACLE_RADIUS)
                     & (np.abs(across) <= CORRIDOR_HALF_WIDTH_M))
            corridor = _corridor_returns(
                cloud, along, across, keep & strip,
                oz - EGO_ORIGIN_GROUND_GAP_M, meta.get("ego_grade", 0.))
            keep &= ~strip
        if payload.ray_hits:
            # Avoid downsampling the entire 360 cloud when Lua supplies the
            # sides. Its hits cannot establish that the road ahead is empty.
            pts = list(payload.ray_hits)
            meta["corridor_source"] = "lua+lidar" if corridor else "existing_ray_hits"
            meta["corridor_downsampled"] = False
        else:
            kept = downsample_cloud(cloud[keep])
            pts = [(float(x), float(y)) for x, y, _ in kept]
            meta["corridor_source"] = "lidar"
            meta["corridor_downsampled"] = True
        meta["lidar_corridor_start"] = len(pts)
        meta["lidar_corridor_points"] = len(corridor)
        pts.extend(corridor)
        # Keep close raised returns even when Lua already supplied the far fan.
        pts.extend(_near_returns(cloud[near_keep], ox, oy))
        return pts, front, on_car

    def process(self, payload, pos, ego_vid=None,
                radius: float = 55.0) -> RangeSample:
        """CPU-only phase: masks, downsampling, clustering, fusion.

        Never touches the connection, so this is the half that may leave
        the caller's thread: the same math the synchronous scan always
        ran, in the same order.
        """
        if payload is None:
            payload = _RawRange()
        # Bind to the old tracker before checking the epoch. If the pose
        # resets mid-call, late writes cannot affect the replacement.
        tracker = getattr(self, "_lidar_tracker", None)
        epoch = getattr(payload, "tracker_epoch", None)
        if epoch is not None and epoch != getattr(self, "_tracker_epoch", 0):
            raise ValueError("range payload predates pose reset")
        process_t0 = time.perf_counter()
        meta = _process_meta(payload)
        cloud = payload.cloud
        radius = float(payload.radius or radius)
        obstacles: list[Obstacle] = list(payload.lua_obstacles)
        pts, front, on_car = self._corridor(payload, pos, meta, radius)
        ox, oy = float(pos[0]), float(pos[1])
        meta["prepare_ms"] = 1000.0 * (time.perf_counter() - process_t0)
        fusion_t0 = time.perf_counter()
        # Tech-native LiDAR obstacles: cluster the dense 360 cloud (with
        # local ground removal) and fuse with the Lua sources.  Lua boxes
        # come first so a vehicle's registry velocity survives the merge;
        # lidar-only clusters carry a tracker velocity estimate instead.
        if len(cloud) >= 4:
            try:
                # Reuse the identical asymmetric mask for clustering. A
                # symmetric second filter would censor the real nose again.
                boxes = lidar_obstacles(cloud[~on_car], pos,
                                        radius=min(radius, LIDAR_OBSTACLE_RADIUS))
                processed_t = time.time()
                source_t = meta.get("source_poll_started_t")
                if (isinstance(source_t, (int, float)) and not isinstance(source_t, bool)
                        and np.isfinite(source_t)
                        and 0 < source_t <= processed_t):
                    tracker_t = float(source_t)
                    meta["tracker_time_basis"] = "poll_start_proxy"
                else:
                    tracker_t = processed_t
                    meta["tracker_time_basis"] = "processing_time_fallback"
                meta["tracker_timestamp_t"] = tracker_t
                tracker.update(boxes, tracker_t)
                obstacles = merge_obstacles(obstacles + boxes)
            except Exception as exc:
                meta["source_errors"]["lidar_fusion"] = str(exc)
                if "source_valid" in meta:
                    meta["source_valid"]["lidar"] = False
                print(f"[tech] lidar obstacle fusion failed: {exc}")
        elif not obstacles and pts:
            # Last-resort fallback when both the Lua scan and the fused
            # lidar channel are unavailable: cluster the corridor hits.
            for sector in _split_raycast_sectors(pts, (ox, oy)):
                obstacles.extend(_cluster_points(sector, split_walls=True))
        meta["fusion_ms"] = 1000.0 * (time.perf_counter() - fusion_t0)
        if front is not None:
            point, meta["lidar_bumper_m"] = front
            pts.append(point)
        meta["process_ms"] = 1000.0 * (time.perf_counter() - process_t0)
        meta["process_finished_t"] = time.time()
        return RangeSample(obstacles=obstacles, ray_hits=pts, meta=meta)

    def scan(self, pos, ego_vid=None, radius: float = 55.0) -> RangeSample:
        """Synchronous contract: exactly ``process(fetch(...))``.

        Kept as the fallback and as the equivalence reference for the
        split (tests pin that both paths return the same sample).  The
        drive loop may instead run ``fetch`` on this thread and
        ``process`` on a worker - the same work with the clustering off
        the control path.
        """
        return self.process(self.fetch(pos, ego_vid, radius), pos,
                            ego_vid, radius)

    def close(self) -> None:
        with self.conn.io_lock:
            self.lidar.remove()


def _mount_to_tp(mount: CameraMount) -> tuple[tuple, tuple, tuple]:
    """Map a ring mount into BeamNG vehicle-local Sensor inputs.

    BeamNG vehicle-local axes use forward = -Y; the ring defines forward
    on the +Y axis (matching ``CameraModel``), so the Y components of the
    position and of the direction/up vectors are negated here - the same
    convention the existing front ``CAMERA_POS/DIR/UP`` use.
    """
    pos = (float(mount.offset[0]), -float(mount.offset[1]),
           float(mount.offset[2]))
    d = mount.fwd_local
    direction = (float(d[0]), -float(d[1]), float(d[2]))
    u = mount.up_local
    up = (float(u[0]), -float(u[1]), float(u[2]))
    return pos, direction, up


class TechCameraRingProvider(CameraProvider):
    """The full eight-camera FSD-style ring on BeamNG.tech.

    One beamngpy ``Camera`` per ring mount, all polled from the same
    snapshot so the multi-view frames are close in time (the shared-memory
    sensors are queried back to back under the connector lock).  ``grab()``
    returns the front-main frame for the legacy front-only consumers;
    ``grab_ring()`` returns ``{role: (rgb, CameraModel)}`` for the
    perception pipeline.
    """

    def __init__(self, conn, width: int = 1076, height: int = 806,
                 roles: tuple[str, ...] | None = None,
                 annotations: bool = False,
                 mounts: tuple[CameraMount, ...] | None = None,
                 cam_dx_off: float = 0.0) -> None:
        check_graphics_quality(conn.user_dir)
        from beamngpy.sensors import Camera

        self.conn = conn
        self.width = int(width)
        self.height = int(height)
        # Calibration Stage 3M shared lateral mount offset, applied to every
        # ring model.  Default 0.0 = the nominal mount, i.e. unchanged
        # geometry; see ``CameraMount.camera_model`` for the measurement.
        self.cam_dx_off = float(cam_dx_off)
        # Annotation rendering is off by default: it costs an extra render
        # target per camera and driving never consumes it.  A LABEL
        # COLLECTION pass turns it on for every mount at once, so one
        # drive round yields pixel ground truth for all eight views
        # (``grab_ring_labels``) - otherwise every camera added to the ring
        # would need its own hand labeling.
        self.annotations = bool(annotations)
        # ``mounts`` is the calibration escape hatch: the default is the
        # production eight-mount ring, while a calibration capture may pass
        # extra high/rolled mounts.  In that mode the requested set is used
        # verbatim (no implicit front_main), so a calibration-only ring is
        # possible.
        available = tuple(CAMERA_RING) if mounts is None else tuple(mounts)
        if roles is None:
            self._roles = tuple(m.role for m in available)
        else:
            wanted = set(roles)
            self._roles = tuple(m.role for m in available
                                if m.role in wanted)
        if mounts is None and FRONT_MAIN not in self._roles:
            self._roles = (FRONT_MAIN,) + self._roles
        self._mounts: dict[str, CameraMount] = {
            m.role: m for m in available if m.role in self._roles}
        # Ring warm-up is one-shot: the GPU prepass buffer is re-authored
        # right after sensor creation, so the first polls can be black.
        # Re-doing the throwaway pass on EVERY grab_ring would double the
        # poll cost (16 camera polls per FSD tick); individual black
        # frames are still retried inside _poll afterwards.
        self._warmed = False
        with conn.io_lock:
            self.cameras: dict[str, object] = {}
            for mount in available:
                if mount.role not in self._roles:
                    continue
                name = f"autopilot_ring_{mount.role}_{_PID}"
                pos, direction, up = _mount_to_tp(mount)
                self.cameras[mount.role] = Camera(
                    name, conn.bng, conn.vehicle,
                    requested_update_time=0.05,
                    pos=pos, dir=direction, up=up,
                    resolution=(int(width), int(height)),
                    field_of_view_y=mount.fov_deg,
                    near_far_planes=(0.05, 150.0),
                    is_using_shared_memory=True,
                    is_render_colours=True,
                    is_render_annotations=self.annotations,
                    is_visualised=False,
                )

    def _poll(self, cam: object) -> np.ndarray:
        # Ring cameras share the GPU prepass buffer with the other Tech
        # sensors; a single frame can come back black right after the
        # buffer is re-authored (fresh sensor creation, scenario load).
        # Retry a few times with a small delay (the next poll usually
        # returns a real frame) and only give up after several
        # consecutive failures.  The shared-memory camera keeps the
        # latest valid image, so a genuinely black mount would fail every
        # attempt and surface as an error instead of silently feeding a
        # black frame to the perception pipeline.
        last_error: RuntimeError | None = None
        for attempt in range(BLACK_FRAME_RETRIES + 4):
            with self.conn.io_lock:
                data = cam.poll()
            image = data.get("colour")
            if image is None:
                last_error = RuntimeError(f"{cam} returned no colour frame")
            else:
                frame = np.ascontiguousarray(
                    np.asarray(image), dtype=np.uint8).copy()
                if not _frame_is_black(frame):
                    return frame
                last_error = RuntimeError(f"{cam} returned a black frame")
            time.sleep(0.1)
        raise last_error

    def grab(self) -> np.ndarray:
        if FRONT_MAIN not in self.cameras:
            raise RuntimeError("front_main is not part of this camera set")
        return self._poll(self.cameras[FRONT_MAIN])

    def grab_ring(self) -> dict[str, tuple[np.ndarray, CameraModel]]:
        """Poll the whole ring; ``{role: (rgb, CameraModel)}``."""
        # Build models from the mounts this provider actually created, not
        # from the global eight-mount registry: calibration-only views must
        # come back with their own offset/FOV basis.
        models = {role: mount.camera_model(self.width, self.height,
                                           cam_dx_off=self.cam_dx_off)
                  for role, mount in self._mounts.items()}
        # Warm-up only ONCE per provider (first grab after creation): the
        # GPU prepass buffer is re-authored on a fresh ring and the first
        # polls frequently come back black.  A throwaway pass on every
        # tick would double the ring poll cost; per-frame black frames are
        # still retried inside _poll, so a later black streak recovers.
        if not self._warmed:
            for cam in self.cameras.values():
                try:
                    self._poll(cam)
                except RuntimeError:
                    pass
            self._warmed = True
        out: dict[str, tuple[np.ndarray, CameraModel]] = {}
        for role, cam in self.cameras.items():
            out[role] = (self._poll(cam), models[role])
        return out

    def grab_ring_labels(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Poll the ring returning ``{role: (rgb, annotation)}``.

        The multi-view LABEL pass: every mount's annotated render target in
        one round, so a dataset covering all eight cameras is collected by
        driving once - no hand labeling per view.  Requires the provider to
        have been created with ``annotations=True``; without it the
        annotation frames do not exist and the dict comes back empty (a
        silently empty label would be worse than a missing one).
        """
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if not self.annotations:
            return out
        for role, cam in self.cameras.items():
            for _attempt in range(BLACK_FRAME_RETRIES + 2):
                with self.conn.io_lock:
                    data = cam.poll()
                colour = data.get("colour")
                ann = data.get("annotation")
                if colour is None or ann is None:
                    time.sleep(0.1)
                    continue
                colour = np.ascontiguousarray(
                    np.asarray(colour)[..., :3], dtype=np.uint8)
                ann = np.ascontiguousarray(
                    np.asarray(ann)[..., :3], dtype=np.uint8)
                # An annotation that renders nothing (a freshly authored
                # buffer, or one flat colour) is not a label: saving it
                # would teach "no road here" for a frame nobody saw.
                # Measured 2026-09-21: the first grab after sensor
                # creation returned an all-empty front_main annotation.
                if (_frame_is_black(colour)
                        or len(np.unique(ann.reshape(-1, 3), axis=0)) < 2):
                    time.sleep(0.1)
                    continue
                out[role] = (colour, ann)
                break
        return out

    def camera_model(self, pos, heading, width, height,
                     fallback: CameraModel | None = None,
                     rotation=None) -> CameraModel:
        # Front-main model for the legacy single-camera consumers.
        return camera_ring_models(int(width), int(height),
                                  cam_dx_off=self.cam_dx_off)[FRONT_MAIN]

    def close(self) -> None:
        with self.conn.io_lock:
            for cam in self.cameras.values():
                cam.remove()
        self.cameras = {}
