"""空间隔离：同地点重采与同曝光多视角都不能绕过训练/开发隔离（方案 W2 §7.3）。

为什么单靠"组"（``map_name/source_id``）不够：两次采集可能走同一段路、只是
``source_id`` 不同（本项目实测：`diverse_town` 与 `holdout_town` 首帧相距 30 m、
`diverse_straightstreet` 与 `ident_probe_straight` 相距 **0 m**）——整组隔离的
字面实现会放过这种泄漏。另外同一次采集的 8 个视角共享 ``exposure``：它们必须
**同组**（方案原文："同曝光多视角必须同组"）。

判据（冻结在协议里，可复算）：

* ``same_group``：两边组键相同（已有的整组隔离）；
* ``same_exposure_cross_view``：同一 ``source_id`` + 同一 ``exposure`` 出现在两边
  （多视角被拆开 = 同一瞬间同时进训练与开发）；
* ``within_buffer``：两帧位置距离 < 空间缓冲（默认 50 m，依据前向相机在
  536×403 下的可见范围取保守值；相机或分辨率变了要重新标定并升协议版本）。

本模块只做**几何与分组判定**（纯函数），不读盘、不做 I/O 决策。
"""

from __future__ import annotations

import math

#: 空间缓冲（米）。冻结值：前向相机 536×403 在典型路段上可见约 40–60 m，
#: 取保守的 50 m；改相机/分辨率必须重新标定并递增协议版本。
SPATIAL_BUFFER_M = 50.0


def _xy(pos) -> tuple | None:
    if pos is None:
        return None
    try:
        return (float(pos[0]), float(pos[1]))
    except (TypeError, ValueError, IndexError):
        return None


def distance_m(a, b) -> float | None:
    """两个位置的水平距离；任一缺失返回 ``None``（不猜）。"""
    pa, pb = _xy(a), _xy(b)
    if pa is None or pb is None:
        return None
    return math.hypot(pa[0] - pb[0], pa[1] - pb[1])


def frame_key(rec) -> dict:
    """从 manifest 记录里取判定需要的字段（缺失就是缺失）。"""
    return {"path": str(getattr(rec, "path", "") or ""),
            "group": str(getattr(rec, "group", "") or ""),
            "source_id": str(getattr(rec, "source_id", "") or ""),
            "exposure": getattr(rec, "exposure", None),
            "view": str(getattr(rec, "view", "") or ""),
            "pos": getattr(rec, "pos", None)}


def spatial_conflicts(train_records, dev_records, *,
                     buffer_m: float = SPATIAL_BUFFER_M,
                     max_report: int = 50) -> dict:
    """训练侧 × 开发侧的空间/曝光冲突清单（每条都带证据）。

    返回 ``{buffer_m, violations, n_pairs_checked, min_distance_m,
    n_missing_position}``；``violations`` 每项含 ``why`` 与距离，
    ``min_distance_m`` 是**有位置**的帧对里的最小距离（用于复核缓冲是否合适）。
    """
    tr = [frame_key(r) for r in train_records]
    dv = [frame_key(r) for r in dev_records]
    violations: list = []
    missing = 0
    best: float | None = None
    n_pairs = 0
    for a in tr:
        for b in dv:
            n_pairs += 1
            if a["group"] and a["group"] == b["group"]:
                violations.append({"why": "same_group", "train": a["path"],
                                   "dev": b["path"], "group": a["group"],
                                   "distance_m": distance_m(a["pos"],
                                                            b["pos"])})
                continue
            if (a["source_id"] and a["source_id"] == b["source_id"]
                    and a["exposure"] is not None
                    and a["exposure"] == b["exposure"]):
                violations.append({
                    "why": "same_exposure_cross_view", "train": a["path"],
                    "dev": b["path"], "source_id": a["source_id"],
                    "exposure": a["exposure"],
                    "views": [a["view"], b["view"]]})
                continue
            d = distance_m(a["pos"], b["pos"])
            if d is None:
                missing += 1
                continue
            best = d if best is None or d < best else best
            if d < float(buffer_m):
                violations.append({"why": "within_buffer", "train": a["path"],
                                   "dev": b["path"],
                                   "distance_m": round(d, 2)})
            if len(violations) >= int(max_report):
                break
        if len(violations) >= int(max_report):
            break
    return {"buffer_m": float(buffer_m), "violations": violations,
            "n_pairs_checked": n_pairs,
            "min_distance_m": None if best is None else round(best, 2),
            "n_missing_position": missing,
            "truncated": len(violations) >= int(max_report)}


def group_exposure_leak(records) -> list:
    """同一次采集里，同一 ``exposure`` 的多视角是否被拆到不同组（必须同组）。"""
    by_exp: dict = {}
    for r in records:
        k = frame_key(r)
        if k["exposure"] is None or not k["source_id"]:
            continue
        by_exp.setdefault((k["source_id"], k["exposure"]), set()).add(
            k["group"])
    return [{"source_id": sid, "exposure": e, "groups": sorted(g)}
            for (sid, e), g in sorted(by_exp.items()) if len(g) > 1]
