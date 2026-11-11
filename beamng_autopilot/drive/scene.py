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


def _scenario_road_reference(scenario_json, pos, *, back_m: float = 10.0,
                             ahead_m: float = 80.0):
    """试车场参考线：场景 JSON 声明的道路中线（局部窗口）。

    只作 ``route_ref``，不设 ``nav_route``：snap 会把自车从车道中心拉回
    道路中心。没有它时 stack 用"过自车的直线"当路线，strict 侧向门要求
    本车道中心在参考线右侧 ≥0.2m，必然拒绝（2026-11-05 试车场 reject=side
    根因）。返回 None 表示场景文件不可用/方向退化。
    """
    try:
        doc = json.loads(Path(scenario_json).read_text(encoding="utf-8"))
        sc = doc["scene"]
        mid = np.asarray(sc["mid"][:2], dtype=float)
        d = np.asarray(sc["dir"][:2], dtype=float)
        n = float(np.linalg.norm(d))
        if n <= 1e-9:
            return None
        d = d / n
        p0 = np.asarray(pos[:2], dtype=float)
        s0 = float((p0 - mid) @ d)
        ss = np.arange(s0 - float(back_m), s0 + float(ahead_m), 1.0)
        return mid[None, :] + ss[:, None] * d[None, :]
    except (OSError, ValueError, TypeError, KeyError):
        return None
