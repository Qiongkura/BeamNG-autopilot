"""Multi-camera surround ring, aligned with the Tesla FSD camera layout.

FSD (AI Day 2021) perceives with eight cameras around the car: a front
main/narrow pair looking far ahead, a front fisheye covering the side
blind zones, left/right B-pillar cameras, left/right rear-wing mirrors,
and a rear camera.  Every camera is a fixed extrinsic calibration (its
pose relative to the vehicle) - at runtime only the vehicle's full
6-DoF pose is fed in.

This module is the pure, game-free definition of that ring:

* ``CameraMount``: one camera's calibration (offset + local axes + FOV),
  which is exactly what ``CameraModel`` needs.
* ``CAMERA_RING``: the default eight-mount layout (FSD-style roles).
* ``CALIBRATION_RING``: calibration-only extra views (high / low / rolled);
  explicitly excluded from the production ring.
* ``camera_ring_models()``: the matching ``CameraModel`` list/registry.

The Steam front-only path stays the fallback; this ring is the Tech-side
perception source.  Nothing here touches the game.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .projection import CameraModel

# Calibration Stage 3M measured a shared LATERAL mount offset of
# -0.327857 m (8-fold spread 0.0087 m, three-start spread 0.0023 m) that
# the live camera path never applied.  Back-projecting paint with the
# nominal mount leaves the left line at +0.000 m but the right line at
# -0.166 m; a 2-D sweep showed one lateral plus one vertical parameter
# zeroes BOTH sides.  Applying the shift moves EVERY lateral measurement
# (pairing width, body_cross, line crossing), so it stays behind an
# explicit switch and defaults to 0.0 = the nominal geometry, bit for bit.
CAM_DX_OFF_NOTE = "calibration Stage 3M shared lateral mount offset (m)"


def shift_mount_offset(offset, cam_dx_off: float = 0.0) -> np.ndarray:
    """Offset (right, fwd, up) shifted along vehicle-right by metres.

    Returns the input array unchanged when the shift is zero, so the
    default path allocates nothing and compares equal to the shipped
    geometry.
    """
    off = np.asarray(offset, dtype=float)
    if not cam_dx_off:
        return off
    off = off.copy()
    off[0] += float(cam_dx_off)
    return off

# Camera roles (FSD nomenclature, ordered around the car).
FRONT_MAIN = "front_main"
FRONT_NARROW = "front_narrow"
FRONT_FISHEYE = "front_fisheye"
PILLAR_LEFT = "pillar_left"
PILLAR_RIGHT = "pillar_right"
REAR_LEFT = "rear_left"
REAR_RIGHT = "rear_right"
REAR = "rear"

# Calibration-only roles.  They deliberately stay out of ``CAMERA_RING`` /
# ``RING_ROLES``: the production perception stack must keep its eight-camera
# contract, while the offline calibration capture may request these extra
# geometries for one experiment.
CAL_HIGH = "cal_high"
CAL_LOW = "cal_low"
CAL_ROLL = "cal_roll"

RING_ROLES = (
    FRONT_MAIN,
    FRONT_NARROW,
    FRONT_FISHEYE,
    PILLAR_LEFT,
    PILLAR_RIGHT,
    REAR_LEFT,
    REAR_RIGHT,
    REAR,
)

RING_DEF = RING_ROLES


@dataclass(frozen=True)
class CameraMount:
    """One camera in the ring.

    ``offset`` / ``fwd_local`` / ``up_local`` are in the vehicle's local
    frame using the (right, forward, up) axis convention of
    ``CameraModel`` (forward = the direction the front camera looks),
    matching the calibrated front-camera extrinsics so slopes and yaw
    are handled the same way.
    """

    role: str
    # Pan angle around the vertical axis, 0 = vehicle forward, positive to
    # the right, degrees.  Pure documentation/telemetry; the actual pointing
    # comes from ``fwd_local``.
    pan_deg: float
    # Vertical FOV in degrees.
    fov_deg: float
    offset: np.ndarray
    fwd_local: np.ndarray
    up_local: np.ndarray

    def camera_model(self, width: int = 1076, height: int = 806,
                     cam_dx_off: float = 0.0) -> CameraModel:
        """This mount's model; see ``CAM_DX_OFF_NOTE`` for ``cam_dx_off``."""
        return CameraModel(
            offset=shift_mount_offset(self.offset, cam_dx_off),
            fwd_local=np.asarray(self.fwd_local, dtype=float),
            up_local=np.asarray(self.up_local, dtype=float),
            fov_deg=self.fov_deg,
            width=width,
            height=height,
        )


def _fwd(pan_deg: float, pitch_deg: float = 0.0) -> np.ndarray:
    """Local forward vector from a horizontal pan and a vertical pitch.

    pan 0 -> straight ahead, +90 -> the vehicle's right (the +x local
    axis), +180 -> straight back, matching the CameraModel axis
    convention used by ``project``.
    """
    r = math.radians(pan_deg)
    p = math.radians(pitch_deg)
    return np.array([
        math.sin(r) * math.cos(p),
        math.cos(r) * math.cos(p),
        math.sin(p),
    ])


def _mount_with_basis(role: str, pan_deg: float, fov_deg: float,
                      fx_offset: float, fy_offset: float, z: float,
                      fwd: np.ndarray, up: np.ndarray) -> CameraMount:
    """Build one mount from an explicit local basis."""
    return CameraMount(
        role=role,
        pan_deg=pan_deg,
        fov_deg=fov_deg,
        offset=np.array([fx_offset, fy_offset, z], dtype=float),
        fwd_local=fwd,
        up_local=up,
    )


def _mount(role: str, pan_deg: float, fov_deg: float,
           fx_offset: float, fy_offset: float, z: float,
           pitch_deg: float = 0.0) -> CameraMount:
    """Build one mount with a level ``up_local`` axis."""
    return _mount_with_basis(
        role, pan_deg, fov_deg, fx_offset, fy_offset, z,
        _fwd(pan_deg, pitch_deg), np.array([0.0, 0.0, 1.0], dtype=float))


def _level_basis(pan_deg: float, pitch_deg: float) -> tuple:
    """Return ``(fwd, right, up)`` for an unrolled view."""
    fwd = _fwd(pan_deg, pitch_deg)
    fwd = fwd / float(np.linalg.norm(fwd))
    up = np.array([0.0, 0.0, 1.0]) - fwd * float(fwd[2])
    up = up / float(np.linalg.norm(up))
    right = np.cross(fwd, up)
    return fwd, right / float(np.linalg.norm(right)), up


def _rolled_mount(role: str, pan_deg: float, fov_deg: float,
                  fx_offset: float, fy_offset: float, z: float,
                  pitch_deg: float = 0.0,
                  roll_deg: float = 0.0) -> CameraMount:
    """Mount with ``up_local`` rolled about the view axis."""
    fwd, right, level_up = _level_basis(pan_deg, pitch_deg)
    r = math.radians(roll_deg)
    up = -right * math.sin(r) + level_up * math.cos(r)
    return _mount_with_basis(role, pan_deg, fov_deg, fx_offset, fy_offset,
                             z, fwd, up / float(np.linalg.norm(up)))


# Default eight-mount ring.  Footprints are those of an ETK800-class sedan
# (about 1.9 m wide, 4.8 m long); offsets are rough but the pan/FOV are the
# calibrated part - the exact mm placement has negligible effect at this
# scale, exactly as with real sensor calibration.
CAMERA_RING: tuple[CameraMount, ...] = (
    # Front, looking far ahead at two magnifications (main + narrow) and a
    # fisheye that sees the sides of the car / corner blind zones.
    _mount(FRONT_MAIN, 0.0, 65.0, 0.0, 1.5, 1.4, pitch_deg=-2.0),
    _mount(FRONT_NARROW, 0.0, 35.0, 0.0, 1.5, 1.4, pitch_deg=-2.0),
    _mount(FRONT_FISHEYE, 0.0, 120.0, 0.0, 1.5, 1.35, pitch_deg=-2.0),
    # B-pillar / side cameras: see the lane to the side and slightly ahead.
    # pan is positive to the right, so the left camera has negative pan.
    _mount(PILLAR_LEFT, -118.0, 90.0, -0.9, 0.4, 1.45),
    _mount(PILLAR_RIGHT, 118.0, 90.0, 0.9, 0.4, 1.45),
    # Rear wing mirrors: cover the side-rear blind zones (outward + back).
    _mount(REAR_LEFT, -155.0, 90.0, -0.95, -1.4, 1.3),
    _mount(REAR_RIGHT, 155.0, 90.0, 0.95, -1.4, 1.3),
    # Rear window: straight backward.
    _mount(REAR, 180.0, 65.0, 0.0, -2.0, 1.35, pitch_deg=-2.0),
)


# Calibration Stage 2b views (see
# ``docs/T16_CALIBRATION_STAGE2B_PREREG_20261113.md``).  ``cal_high`` raises
# the camera and pitches it down; ``cal_low`` sits just ahead of the front
# bumper (fwd 2.6 m) so the body does not occlude it; ``cal_roll`` keeps the
# front-main height but rolls +12 degrees.  They are requested explicitly by
# the calibration capture and never enter the default ring.
CALIBRATION_RING: tuple[CameraMount, ...] = (
    _rolled_mount(CAL_HIGH, 0.0, 65.0, 0.0, 1.5, 2.2, pitch_deg=-8.0),
    _mount(CAL_LOW, 0.0, 65.0, 0.0, 2.6, 0.8, pitch_deg=-6.0),
    _rolled_mount(CAL_ROLL, 0.0, 65.0, 0.0, 1.5, 1.4, pitch_deg=-2.0,
                  roll_deg=12.0),
)


def camera_ring_models(width: int = 1076, height: int = 806,
                       cam_dx_off: float = 0.0) -> dict[str, CameraModel]:
    """Registry of ``{role: CameraModel}`` for the default ring."""
    return {m.role: m.camera_model(width, height, cam_dx_off=cam_dx_off)
            for m in CAMERA_RING}


def pan_deg_of(cam: CameraModel) -> float:
    """Horizontal pan of a camera model relative to vehicle forward.

    Computed from the local forward vector so tests and telemetry can
    tell which way each ring camera actually points (0 = forward,
    +90 = right, 180 = back, -90 = left).  Returns None when the forward
    vector has no horizontal component.
    """
    f = np.asarray(cam.fwd_local, dtype=float)[:2]
    n = float(np.linalg.norm(f))
    if n < 1e-9:
        return None
    return math.degrees(math.atan2(f[0], f[1]))