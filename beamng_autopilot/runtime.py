"""Runtime-neutral sensor providers for Steam and BeamNG.tech builds."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import sys

import numpy as np

from . import config
from .perception import Obstacle, scan_obstacles_all
from .vision.detection import live_camera_model
from .vision.projection import CameraModel


@dataclass
class RangeSample:
    """Obstacles plus the raw 2D ray/lidar hits from one range scan."""

    obstacles: list[Obstacle] = field(default_factory=list)
    ray_hits: list[tuple[float, float]] = field(default_factory=list)
    # Per-sample diagnostics survive caching/worker adoption; never a shared
    # provider timing side channel. Empty for providers without measurements.
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RangeQuality:
    """Validity of a *new* acquisition, separate from transport/job success."""

    state: str
    reason: str = ""

    @property
    def usable(self) -> bool:
        return self.state != "invalid"


def _range_geometry_error(sample):
    try:
        if sample.ray_hits is None or sample.obstacles is None:
            return "missing range data"
        if len(sample.ray_hits):
            xy = np.asarray(sample.ray_hits, dtype=float)
            if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
                return "invalid range hits"
        for ob in sample.obstacles:
            box = (ob.x, ob.y, ob.half_w, ob.half_h)
            if min(box[2:]) < 0 or not all(math.isfinite(v) for v in box):
                return "invalid range obstacle"
    except (AttributeError, TypeError, ValueError, OverflowError):
        return "malformed range data"
    return None


def _source_quality(valid, errors):
    if (not isinstance(valid, dict)
            or not all(isinstance(valid.get(k), bool) for k in ("lidar", "lua"))):
        return RangeQuality("invalid", "missing range source receipts")
    if errors.keys() - {"lidar", "lidar_fusion", "lua"}:
        return RangeQuality("invalid", "unclassified range source error")
    lidar = valid["lidar"] and not ({"lidar", "lidar_fusion"} & errors.keys())
    lua = valid["lua"] and "lua" not in errors
    if not lidar and not lua:
        return RangeQuality("invalid", "no valid range source")
    if not (lidar and lua):
        return RangeQuality("single", "lidar" if lidar else "lua")
    return RangeQuality("valid")


def _tech_coverage_valid(meta):
    if meta.get("schema") != "range-timing-v1" or meta.get("source_errors") != {}:
        return False
    bumper = meta.get("lidar_bumper_m", 0.)
    if type(bumper) not in (int, float) or not 0 <= bumper <= sys.float_info.max:
        return False
    stamps = meta.get("source_started_t")
    if not isinstance(stamps, dict) or not isinstance(meta.get("lua_fan"), dict):
        return False
    values = (meta.get("source_poll_started_t"), stamps.get("lidar"), stamps.get("lua"),
              meta.get("fetch_finished_t"))
    radius = meta.get("scan_radius_m")
    return (all(type(v) in (int, float) and 0 < v <= sys.float_info.max for v in values)
            and all(a <= b for a, b in zip(values, values[1:]))
            and type(radius) in (int, float) and 0 < radius <= sys.float_info.max
            and type(meta.get("finite_cloud_points")) is int
            and meta["finite_cloud_points"] > 0 and meta["lua_fan"].get("ok") is True)


def range_receipt_quality(meta, *, require_sources=True) -> RangeQuality:
    """Check IO receipts immediately, even before clustering completes."""
    if not isinstance(meta, dict) or not isinstance(meta.get("source_errors", {}), dict):
        return RangeQuality("invalid", "malformed range metadata")
    errors = meta.get("source_errors", {})
    if require_sources or "source_valid" in meta or "source_poll_started_t" in meta:
        t = meta.get("source_poll_started_t")
        if type(t) not in (float, int) or not 0 < t <= sys.float_info.max:
            return RangeQuality("invalid", "invalid range timestamp")
    if not require_sources and "source_valid" not in meta:
        # Old recordings with errors cannot establish a newly clear road.
        return (RangeQuality("invalid", "range source error") if errors else
                RangeQuality("legacy"))
    quality = _source_quality(meta.get("source_valid"), errors)
    # A version-less or unknown receipt must not bypass coverage checks
    # just because two flags happen to be true.
    if quality.state == "valid" and not _tech_coverage_valid(meta):
        return RangeQuality("invalid", "missing or inconsistent range coverage")
    return quality


def range_quality(sample: RangeSample | None, *, require_sources: bool = False
                  ) -> RangeQuality:
    """An empty but successful scan and a missing reply have different meanings."""
    if sample is None:
        return RangeQuality("invalid", "no range sample")
    error = _range_geometry_error(sample)
    if error:
        return RangeQuality("invalid", error)
    return range_receipt_quality(getattr(sample, "meta", {}), require_sources=require_sources)


class CameraProvider:
    """Returns front-camera frames and the matching CameraModel."""

    def grab(self) -> np.ndarray:
        raise NotImplementedError

    def camera_model(self, pos, heading, width, height,
                     fallback: CameraModel | None = None,
                     rotation=None) -> CameraModel:
        """Camera model for the latest frame.

        ``rotation`` is the optional (x, y, z, w) vehicle quaternion: when
        given, the calibrated extrinsics are rotated by the full 6-DOF
        pose (real-vehicle sensor-fusion logic); without it the provider
        falls back to its own pose source (yaw-only or live camera query).
        """
        raise NotImplementedError

    def close(self) -> None:
        return None


class RangeProvider:
    """Returns merged obstacle boxes and raw ray hits for one scan.

    ``scan()`` is the synchronous contract every provider satisfies.  A
    provider whose scan mixes CONNECTION I/O with CPU-side processing may
    additionally declare ``range_split = True`` and implement the
    two-phase form, so the heavy half can run on a worker thread (plan
    phase A4) without ever putting socket access on two threads:

    * ``fetch(pos, ego_vid, radius)`` - ONLY the connection reads, taken
      under the connector's ``io_lock``; returns an opaque payload (or
      None when the read failed / no split is available);
    * ``process(payload, pos, ego_vid, radius)`` - ONLY CPU work
      (filtering, clustering, fusion); never touches the connection, so
      it is the half that may leave the caller's thread.

    ``scan()`` must stay exactly ``process(fetch(...))`` for such a
    provider - the split is a threading boundary, not a behaviour change.
    """

    range_split = False

    def scan(self, pos, ego_vid=None, radius: float = 55.0) -> RangeSample:
        raise NotImplementedError

    def fetch(self, pos, ego_vid=None, radius: float = 55.0):
        """Connection-only phase; None when the provider has no split."""
        return None

    def process(self, payload, pos, ego_vid=None,
                radius: float = 55.0) -> RangeSample:
        """CPU-only phase for a payload produced by ``fetch``."""
        raise NotImplementedError

    def close(self) -> None:
        return None


class SteamCameraProvider(CameraProvider):
    """Steam runtime: existing window/Lua screen capture plus live camera."""

    def __init__(self, conn) -> None:
        self.conn = conn

    def grab(self) -> np.ndarray:
        return self.conn.grab_screen()

    def camera_model(self, pos, heading, width, height,
                     fallback: CameraModel | None = None,
                     rotation=None) -> CameraModel:
        # Steam path: the frame shows whatever the player's camera sees
        # (free-look included), so the live Lua camera query stays the
        # pose source; ``rotation`` is ignored here on purpose.
        with self.conn.io_lock:
            return live_camera_model(
                self.conn.bng, int(width), int(height), pos, heading,
                fallback=fallback)

    def close(self) -> None:
        return None


class SteamRangeProvider(RangeProvider):
    """Steam runtime: Lua raycast plus scenario/vehicle obstacle sources."""

    def __init__(self, conn) -> None:
        self.conn = conn

    def scan(self, pos, ego_vid=None, radius: float = 55.0) -> RangeSample:
        with self.conn.io_lock:
            obstacles, hits = scan_obstacles_all(
                self.conn.bng, ego_vid, pos, radius=radius, return_hits=True)
        return RangeSample(obstacles=obstacles, ray_hits=hits)

    def close(self) -> None:
        return None


def resolve_runtime(conn, mode: str | None = None) -> str:
    """Resolve auto to steam/tech after the BeamNGpy connection exists."""
    mode = (mode or config.RUNTIME_MODE).lower()
    if mode != "auto":
        return mode
    if getattr(conn.bng, "tech_enabled", lambda: None)() is True:
        return "tech"
    return "steam"


def build_camera_provider(conn, mode, width: int = 1076, height: int = 806,
                          annotations: bool = False):
    """Return (CameraProvider, resolved runtime) for the connected session.

    ``annotations`` enables Tech annotation rendering (pixel truth) on the
    camera; it is ignored on Steam.
    """
    mode = resolve_runtime(conn, mode)
    if mode == "tech":
        from beamng_autopilot_tech.providers import TechCameraProvider

        return TechCameraProvider(conn, width, height,
                                  annotations=annotations), mode
    return SteamCameraProvider(conn), mode


def build_range_provider(conn, mode):
    """Return (RangeProvider, resolved runtime) for the connected session."""
    mode = resolve_runtime(conn, mode)
    if mode == "tech":
        from beamng_autopilot_tech.providers import TechRangeProvider

        return TechRangeProvider(conn), mode
    return SteamRangeProvider(conn), mode


def build_camera_ring_provider(conn, mode, width: int = 1076,
                               height: int = 806,
                               roles: tuple[str, ...] | None = None,
                               annotations: bool = False, cam_dx_off: float = 0.0):
    """Return a multi-camera ring provider, or None on Steam.

    The FSD-style surround camera ring is a Tech capability (beamngpy
    Camera sensors); on Steam only the front camera exists, so callers
    fall back to ``build_camera_provider``.  ``annotations=True`` asks
    every mount for its annotated render target - the label-collection
    path (``grab_ring_labels``); driving leaves it off.
    """
    mode = resolve_runtime(conn, mode)
    if mode == "tech":
        from beamng_autopilot_tech.providers import TechCameraRingProvider

        # ``cam_dx_off``: Stage 3M lateral mount offset (0.0 = nominal).
        return TechCameraRingProvider(conn, width, height, roles=roles,
            annotations=annotations, cam_dx_off=cam_dx_off), mode
    return None, mode
