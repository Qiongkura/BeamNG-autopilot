"""通用含畸变相机模型、自车局部系反投影、雅可比米制不确定度与在线消失点外参补偿。

核心改进：
1. 支持完整针孔内参 ``(fx, fy, cx, cy)`` 与径向/切向畸变 ``(k1, k2, p1, p2, k3)``；
2. 解耦世界位姿依赖：直接投影到自车局部地面系 ``(x_fwd_m, y_left_m)``，无需全局 ``pos/heading``；
3. 解析雅可比不确定度 ``sigma_lat_m``：量化远场单像素误差与微俯仰抖动造成的米制放大，
   自动标记超差远点为不可信（解决 20–40m 远带 2–4m 伪精度问题）；
4. 在线消失点（Vanishing Point）估计器：从平行纵向车道线交点估计瞬时 ``(delta_pitch, delta_yaw)``。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import cv2
import numpy as np


@dataclass(frozen=True)
class CalibratedCamera:
    """支持现实广角镜头畸变与模拟器针孔的统一标定相机模型。

    自车局部坐标系约定（ISO 8855 / 右手系对齐）：
    * ``x_fwd``：自车正前方（米）
    * ``y_left``：自车正左方（米）
    * ``z_up``：垂直地面向上（米，地面为 ``z = 0``）
    """

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    cam_height_m: float = 1.556
    cam_fwd_m: float = 1.216
    cam_left_m: float = 0.0
    pitch_rad: float = 0.0112      # 正值表示光轴向下俯视地面
    yaw_rad: float = 0.0           # 正值表示光轴向左偏转
    roll_rad: float = 0.0          # 正值表示顺时针滚转
    dist_coeffs: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)
    pixel_sigma_px: float = 1.5
    pitch_sigma_rad: float = 0.005  # ~0.29° 动态悬架俯仰不确定度

    @property
    def intrinsic_matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def has_distortion(self) -> bool:
        return any(abs(float(c)) > 1e-12 for c in self.dist_coeffs)

    @classmethod
    def from_beamng_camera(
        cls, cam_model, *, ego_ground_gap_m: float = 0.17
    ) -> CalibratedCamera:
        """从现有 ``beamng_autopilot.vision.projection.CameraModel`` 零损转换。

        注意：BeamNG 车辆原点离地间隙 ``ego_ground_gap_m=0.17m``（阶段 2 已实证验证）。
        ``cam_model.offset`` 为 ``(right, fwd, up)``。
        """
        off = np.asarray(cam_model.offset, dtype=float)
        fwd_l = np.asarray(cam_model.fwd_local, dtype=float)
        fwd_l = fwd_l / max(1e-12, float(np.linalg.norm(fwd_l)))
        pitch_down = float(math.asin(np.clip(-fwd_l[2], -1.0, 1.0)))
        yaw_left = float(math.atan2(-fwd_l[0], fwd_l[1]))
        return cls(
            fx=float(cam_model.fx),
            fy=float(cam_model.fy),
            cx=float(cam_model.cx),
            cy=float(cam_model.cy),
            width=int(cam_model.width),
            height=int(cam_model.height),
            cam_height_m=float(off[2]) + float(ego_ground_gap_m),
            cam_fwd_m=float(off[1]),
            cam_left_m=float(-off[0]),
            pitch_rad=pitch_down,
            yaw_rad=yaw_left,
            roll_rad=0.0,
        )

    def undistort_normalized(self, uv: np.ndarray) -> np.ndarray:
        """像素坐标 ``(N, 2)`` -> 去畸变归一化相机平面坐标 ``(x_n, y_n)``（右正、下正）。"""
        pts = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return np.empty((0, 2), dtype=np.float64)
        if not self.has_distortion:
            xn = (pts[:, 0] - self.cx) / self.fx
            yn = (pts[:, 1] - self.cy) / self.fy
            return np.column_stack([xn, yn])
        undist = cv2.undistortPoints(
            pts.reshape(-1, 1, 2),
            self.intrinsic_matrix,
            np.asarray(self.dist_coeffs, dtype=np.float64),
        )
        return undist.reshape(-1, 2)

    def camera_axes_in_ego(
        self, *, delta_pitch_rad: float = 0.0, delta_yaw_rad: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回自车坐标系 ``(fwd, left, up)`` 下的相机正交基 ``(cam_right, cam_fwd, cam_up)``。"""
        pitch = float(self.pitch_rad + delta_pitch_rad)
        yaw = float(self.yaw_rad + delta_yaw_rad)
        roll = float(self.roll_rad)

        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)

        # 光轴前向：pitch>0 向下(-z)，yaw>0 向左(+y)
        f = np.array([cp * cy, cp * sy, -sp], dtype=np.float64)
        r0 = np.array([sy, -cy, 0.0], dtype=np.float64)
        u0 = np.cross(r0, f)
        u0 /= max(1e-12, float(np.linalg.norm(u0)))
        if abs(roll) > 1e-12:
            cr, sr = math.cos(roll), math.sin(roll)
            r = cr * r0 + sr * u0
            u = -sr * r0 + cr * u0
        else:
            r, u = r0, u0
        return r, f, u


def _project_rays_core(
    xn: np.ndarray,
    yn: np.ndarray,
    cam: CalibratedCamera,
    delta_pitch_rad: float,
    delta_yaw_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """内部纯几何投影：归一化图像平面坐标 -> 自车地面交点 ``(x_fwd, y_left)``。"""
    r, f, u = cam.camera_axes_in_ego(
        delta_pitch_rad=delta_pitch_rad, delta_yaw_rad=delta_yaw_rad
    )
    # xn 向右为正，yn 向下为正 => 沿 -u 方向
    rays = f[None, :] + xn[:, None] * r[None, :] - yn[:, None] * u[None, :]
    dz = rays[:, 2]
    ok = dz < -1e-6
    t = np.zeros(len(xn), dtype=np.float64)
    t[ok] = -float(cam.cam_height_m) / dz[ok]
    ok &= (t > 0.1) & (t < 150.0)
    ego = np.full((len(xn), 2), np.nan, dtype=np.float64)
    origin_xy = np.array([cam.cam_fwd_m, cam.cam_left_m], dtype=np.float64)
    ego[ok] = origin_xy[None, :] + t[ok, None] * rays[ok, :2]
    return ego, ok


def project_uv_to_ego(
    uv: np.ndarray,
    cam: CalibratedCamera,
    *,
    delta_pitch_rad: float = 0.0,
    delta_yaw_rad: float = 0.0,
    max_sigma_m: float = 0.65,
    max_ahead_m: float = 60.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """像素坐标 ``(N, 2)`` 反投影到自车地面坐标系，并计算雅可比米制不确定度。

    返回 ``(ego_xy, valid_mask, sigma_lat_m)``：
    * ``ego_xy``: ``(N, 2)`` ``[x_fwd_m, y_left_m]``；
    * ``valid_mask``: ``(N,)`` bool，满足前方正向交点、射程上限且 ``sigma_lat_m <= max_sigma_m``；
    * ``sigma_lat_m``: ``(N,)`` float32，综合像素定位误差与相机动态俯仰角误差的横向米制标准差。
    """
    pts = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return (
            np.empty((0, 2), dtype=np.float32),
            np.zeros(0, dtype=bool),
            np.empty(0, dtype=np.float32),
        )
    norm_xy = cam.undistort_normalized(pts)
    xn, yn = norm_xy[:, 0], norm_xy[:, 1]
    ego, ok = _project_rays_core(xn, yn, cam, delta_pitch_rad, delta_yaw_rad)

    # 中心差分计算像素 (du, dv) 与俯仰角 dpitch 对横向坐标 y_left 的雅可比灵敏度
    du_n = float(cam.pixel_sigma_px) / max(1.0, float(cam.fx))
    dv_n = float(cam.pixel_sigma_px) / max(1.0, float(cam.fy))
    dp = float(cam.pitch_sigma_rad)

    ego_du, ok_du = _project_rays_core(xn + du_n, yn, cam, delta_pitch_rad, delta_yaw_rad)
    ego_dv, ok_dv = _project_rays_core(xn, yn + dv_n, cam, delta_pitch_rad, delta_yaw_rad)
    ego_dp, ok_dp = _project_rays_core(xn, yn, cam, delta_pitch_rad + dp, delta_yaw_rad)

    sigma = np.full(len(pts), np.inf, dtype=np.float64)
    both = ok & ok_du & ok_dv & ok_dp
    if np.any(both):
        dy_u = ego_du[both, 1] - ego[both, 1]
        dy_v = ego_dv[both, 1] - ego[both, 1]
        dy_p = ego_dp[both, 1] - ego[both, 1]
        dx_v = ego_dv[both, 0] - ego[both, 0]
        dx_p = ego_dp[both, 0] - ego[both, 0]
        var_lat = dy_u * dy_u + dy_v * dy_v + dy_p * dy_p
        # 远场地平线附近即使落在光轴中心列 (y_left=0)，纵向射程对像素/俯仰也极度敏感；
        # 按自车轨迹最大局部偏角耦合系数 0.12 将纵向不确定度折算进综合定位标准差。
        var_lon_coupled = (0.12 ** 2) * (dx_v * dx_v + dx_p * dx_p)
        sigma[both] = np.sqrt(var_lat + var_lon_coupled)

    reliable = (
        both
        & (ego[:, 0] >= 0.5)
        & (ego[:, 0] <= float(max_ahead_m))
        & (sigma <= float(max_sigma_m))
    )
    return ego.astype(np.float32), reliable, sigma.astype(np.float32)


def ego_to_world(
    ego_xy: np.ndarray, pos_xyz: np.ndarray, heading_rad: float
) -> np.ndarray:
    """可选适配器：将自车局部系 ``(x_fwd, y_left)`` 变换到模拟器世界坐标系 ``(X, Y)``。"""
    pts = np.asarray(ego_xy, dtype=np.float64).reshape(-1, 2)
    p = np.asarray(pos_xyz, dtype=np.float64)[:2]
    c, s = math.cos(float(heading_rad)), math.sin(float(heading_rad))
    fwd = np.array([c, s], dtype=np.float64)
    left = np.array([-s, c], dtype=np.float64)
    return p[None, :] + pts[:, 0:1] * fwd[None, :] + pts[:, 1:2] * left[None, :]


def estimate_vanishing_point(
    polylines_uv: list[np.ndarray],
    image_shape: tuple[int, int],
) -> tuple[float, float] | None:
    """从图像中至少两条非共线纵向车道折线估计透视消失点 ``(u_vp, v_vp)``。

    对任意拍摄角度照片适用：对每条长折线做主轴直线拟合 ``a*u + b*v + c = 0``，
    枚举成对交点并采用加权中位一致性选出主消失点；证据不足（<2 条有效斜线或平行发散）
    时诚实返回 ``None``。
    """
    h, w = int(image_shape[0]), int(image_shape[1])
    lines: list[tuple[np.ndarray, float]] = []
    for poly in polylines_uv:
        pts = np.asarray(poly, dtype=np.float64)
        if pts.ndim != 2 or len(pts) < 4:
            continue
        span = float(np.linalg.norm(pts[-1] - pts[0]))
        if span < 24.0:
            continue
        mean = pts.mean(axis=0)
        centered = pts - mean
        _u, svals, vt = np.linalg.svd(centered, full_matrices=False)
        if len(svals) < 2 or svals[0] < 1e-6:
            continue
        # 弯曲过大则只取近端直段或跳过
        linearity = 1.0 - float(svals[1] / svals[0])
        if linearity < 0.72:
            continue
        direction = vt[0]
        # 过滤近似纯水平线（停止线/横线不指向道路远方消失点）
        if abs(float(direction[1])) < 0.22:
            continue
        normal = np.array([-direction[1], direction[0]], dtype=np.float64)
        c_val = -float(normal @ mean)
        lines.append((np.array([normal[0], normal[1], c_val]), span * linearity))

    if len(lines) < 2:
        return None

    intersections: list[tuple[float, float, float]] = []
    for i in range(len(lines)):
        l1, w1 = lines[i]
        for j in range(i + 1, len(lines)):
            l2, w2 = lines[j]
            cross = np.cross(l1, l2)
            if abs(float(cross[2])) < 1e-4:
                continue
            sin_ang = abs(float(l1[0] * l2[1] - l1[1] * l2[0]))
            if sin_ang < 0.12:  # 夹角 < ~7° 的近平行线交点数值不稳定
                continue
            ix = float(cross[0] / cross[2])
            iy = float(cross[1] / cross[2])
            if -0.5 * w <= ix <= 1.5 * w and -0.5 * h <= iy <= 1.2 * h:
                intersections.append((ix, iy, w1 * w2 * sin_ang))

    if not intersections:
        return None

    arr = np.asarray(intersections, dtype=np.float64)
    best_score = -1.0
    best_uv = (float(arr[0, 0]), float(arr[0, 1]))
    tol = 0.08 * math.hypot(w, h)
    for k in range(len(arr)):
        d = np.hypot(arr[:, 0] - arr[k, 0], arr[:, 1] - arr[k, 1])
        inliers = d <= tol
        score = float(arr[inliers, 2].sum())
        if score > best_score:
            best_score = score
            wts = arr[inliers, 2]
            wts = wts / max(1e-12, float(wts.sum()))
            best_uv = (
                float(np.sum(arr[inliers, 0] * wts)),
                float(np.sum(arr[inliers, 1] * wts)),
            )
    return best_uv


def pitch_yaw_delta_from_vp(
    vp_uv: tuple[float, float],
    cam: CalibratedCamera,
    *,
    max_delta_rad: float = 0.14,  # 限幅 ±8° 防止异常交点失控
) -> tuple[float, float]:
    """由观测消失点 ``(u_vp, v_vp)`` 反解相机相对标定外参的 ``(delta_pitch, delta_yaw)``。"""
    norm_vp = cam.undistort_normalized(np.array([[vp_uv[0], vp_uv[1]]], dtype=np.float64))[0]
    xn, yn = float(norm_vp[0]), float(norm_vp[1])
    # 水平直路远方无穷远点满足：pitch_total = atan(yn), yaw_total = -atan(xn)
    obs_pitch = math.atan(yn)
    obs_yaw = -math.atan(xn)
    dp = float(np.clip(obs_pitch - cam.pitch_rad, -max_delta_rad, max_delta_rad))
    dy = float(np.clip(obs_yaw - cam.yaw_rad, -max_delta_rad, max_delta_rad))
    return dp, dy
