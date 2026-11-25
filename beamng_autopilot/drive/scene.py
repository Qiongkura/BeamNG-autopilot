"""Scenario reference and probe-frame helpers for the drive loop.

Extracted verbatim from ``fsd_drive.py`` on 2026-11-11.  They read a
scenario file or save a frame; neither touches the session state.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def _save_probe_frame(out, pos, heading, path, t) -> None:
    """按探针 npz 格式保存一帧 live 画面（采集/诊断；失败不阻断驾驶）。"""
    if out is None or getattr(out, "frame", None) is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, frame=np.asarray(out.frame, dtype=np.uint8),
            pos=np.asarray(pos, dtype=float), heading=float(heading),
            cam=np.array([out.cam], dtype=object), t=float(t))
    except (OSError, ValueError, TypeError):
        return


def _scenario_along_extent(doc) -> float | None:
    """场景声明的沿路覆盖终点（相对 ``scene.mid`` 的米数），无则 None。

    场景 JSON 的 ``scene.lines[].nodes`` 是贴花线的真实节点；最远节点就是
    这条路在游戏里被生成到的位置。没有节点（无线场景/手写最小 JSON）时
    退到可选的 ``scene.length_m``；两者都没有才返回 None，调用方保持旧
    的固定窗口行为。
    """
    try:
        sc = doc["scene"]
        mid = np.asarray(sc["mid"][:2], dtype=float)
        d = np.asarray(sc["dir"][:2], dtype=float)
        n = float(np.linalg.norm(d))
        if n <= 1e-9:
            return None
        hi = _lines_max_extent(sc, mid, d / n)
        return hi if hi is not None else _declared_length(sc)
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _lines_max_extent(sc, mid, d) -> float | None:
    """最远的 ``scene.lines[].nodes`` 沿 ``d`` 的投影距离。"""
    best = None
    for ln in sc.get("lines") or []:
        arr = np.asarray(ln.get("nodes") or [], dtype=float)
        if arr.ndim != 2 or arr.shape[0] < 2:
            continue
        hi = float(np.max((arr[:, :2] - mid) @ d))
        best = hi if best is None else max(best, hi)
    return best


def _declared_length(sc) -> float | None:
    """无节点场景的显式 ``scene.length_m``；缺失/非法/非正 -> None。"""
    try:
        length = float(sc.get("length_m"))
    except (TypeError, ValueError):
        return None
    return length if math.isfinite(length) and length > 0.0 else None


def _scenario_road_reference(scenario_json, pos, *, back_m: float = 10.0,
                             ahead_m: float = 80.0):
    """试车场参考线：场景 JSON 声明的道路中线（局部窗口）。

    只作 ``route_ref``，不设 ``nav_route``：snap 会把自车从车道中心拉回
    道路中心。没有它时 stack 用"过自车的直线"当路线，strict 侧向门要求
    本车道中心在参考线右侧 ≥0.2m，必然拒绝（2026-11-05 试车场 reject=side
    根因）。返回 None 表示场景文件不可用/方向退化/自车已在场景末端之外。

    窗口的前端**按场景实际生成长度裁剪**：旧的固定 +80m 会让参考线在贴花
    已经结束的 50m 里继续声称有路，strict 侧向门据此放行，属于 fail-open
    （TRANSITION_20261107 §6.3）。裁剪后自车驶出场景末端时参考线覆盖不足，
    由调用方 fail-closed。
    """
    try:
        doc = json.loads(Path(scenario_json).read_text(encoding="utf-8"))
        return _scenario_reference_window(
            doc, pos, back_m=back_m, ahead_m=ahead_m)
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _scenario_reference_window(doc, pos, *, back_m: float, ahead_m: float):
    """沿 ``scene.dir`` 生成 ``[s0-back, min(s0+ahead, extent))`` 的中线点。"""
    sc = doc["scene"]
    mid = np.asarray(sc["mid"][:2], dtype=float)
    d = np.asarray(sc["dir"][:2], dtype=float)
    n = float(np.linalg.norm(d))
    if n <= 1e-9:
        return None
    d = d / n
    p0 = np.asarray(pos[:2], dtype=float)
    s0 = float((p0 - mid) @ d)
    hi = s0 + float(ahead_m)
    extent = _scenario_along_extent(doc)
    if extent is not None:
        hi = min(hi, extent)
    ss = np.arange(s0 - float(back_m), hi, 1.0)
    if len(ss) < 4:
        return None
    return mid[None, :] + ss[:, None] * d[None, :]


def scenario_extent_geometry(scenario_json):
    """场景声明的 ``(extent_m, mid, dir)``，供 ``scenario_reference_exhausted`` 用。

    返回 ``None`` 表示场景 JSON 不可用或没有可用的延伸声明（调用方保持旧的
    窗口弧长判据）。``extent_m`` 的含义与 ``_scenario_along_extent`` 一致：
    自 ``scene.mid`` 起算的沿路米数。
    """
    try:
        doc = json.loads(Path(scenario_json).read_text(encoding="utf-8"))
        sc = doc["scene"]
        mid = np.asarray(sc["mid"][:2], dtype=float)
        d = np.asarray(sc["dir"][:2], dtype=float)
        n = float(np.linalg.norm(d))
        extent = _scenario_along_extent(doc)
        if n <= 1e-9 or extent is None:
            return None
        return float(extent), mid, d / n
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return None


def _scene_along_m(scene_end_m, scene_mid, scene_dir, pos, min_ahead_m):
    """自车到场景声明末端的剩余沿路米数是否不足 ``min_ahead_m``。

    几何读不出来时返回 ``None``，让调用方回退到它自己的弧长判据：算不出来
    不等于耗尽。
    """
    try:
        end = float(scene_end_m)
        mid = np.asarray(scene_mid[:2], dtype=float)
        d = np.asarray(scene_dir[:2], dtype=float)
        n = float(np.linalg.norm(d))
        if n <= 1e-9 or not math.isfinite(end):
            return None
        s = float((np.asarray(pos[:2], dtype=float) - mid) @ (d / n))
        return (end - s) < float(min_ahead_m)
    except (TypeError, ValueError, IndexError):
        return None


#: ``scenario_reference_exhausted`` 的 ``scene_end_m`` 参数：``ref`` 是
#: ``_scenario_reference_window`` 造的固定前视窗口（默认只前看 80 m），
#: 拿它的末端当场景末端会让长贴花被提前掐断（2026-11-25 阶段 11：136 m
#: 的线跑到 75 m 就报 exhausted）。给了场景声明的延伸就按它判。
def scenario_reference_exhausted(ref, pos, *, min_ahead_m: float = 2.0,
                                 scene_end_m: float | None = None,
                                 scene_mid=None, scene_dir=None) -> bool:
    """场景参考线在自车前方还剩多少可用长度。

    返回 True 表示剩余前向弧长不足 ``min_ahead_m``：自车已经在场景末端
    （或参考线不可用）。此时 ``local_route`` 会退化成"过自车的直线"，strict
    侧向门会重新 reject=side；调用方必须先停车（fail-closed）。
    """
    r = None if ref is None else np.asarray(ref, dtype=float)
    if r is None or r.ndim != 2 or len(r) < 2:
        return True
    if scene_end_m is not None and scene_mid is not None:
        by_extent = _scene_along_m(
            scene_end_m, scene_mid, scene_dir, pos, min_ahead_m)
        if by_extent is not None:
            return by_extent
    arc, total = _closest_arc_and_length(r, np.asarray(pos[:2], float))
    return (total - arc) < float(min_ahead_m)


def _closest_arc_and_length(r, pos):
    """Return ``(arc_at_closest_point, total_arc_length)`` for a polyline."""
    a = r[:-1, :2]
    b = r[1:, :2]
    ab = b - a
    denom = np.einsum("ij,ij->i", ab, ab)
    t = np.zeros(len(ab), dtype=float)
    ok = denom > 1e-12
    t[ok] = np.clip(
        np.einsum("ij,ij->i", pos[None, :] - a[ok], ab[ok]) / denom[ok],
        0.0, 1.0)
    proj = a + t[:, None] * ab
    i = int(np.argmin(np.linalg.norm(proj - pos[None, :], axis=1)))
    seg = np.linalg.norm(np.diff(r[:, :2], axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    return float(arc[i]) + float(t[i]) * float(seg[i]), float(arc[-1])
