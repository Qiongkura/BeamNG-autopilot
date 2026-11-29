# -*- coding: utf-8 -*-
"""只读诊断：``boundary_lateral`` 的 ``covered`` 语义改了谁。

## 为什么需要这个脚本

2026-11-29 的 STEP4 复核暴露了两个互相缠绕的问题：

1. ``lane_left`` 折线是**传感器点集**，不是描出的折线。原实现按
   "到车的距离"排序，把 0.13 m 宽漆带的两排点交错在一起，产生大量
   逆行段；``boundary_lateral`` 的符号依赖段方向，于是车原地不动时
   横向偏移会在 -2.9 / +6.0 之间跳。修复见 ``0e67d64``。
2. ``boundary_lateral`` 的内部顶点松弛比较的是**未裁剪**的投影参数
   ``t``，所以 ``t=32``/``t=41`` 也满足 ``t >= 0.98``，把漆线延长线
   上 6 m 外的角点判成"覆盖"。修复见 ``1452b18``。

第 2 项有过一次错误修复（``01dafbf``）：把判据夹成 ``0.98 <= t <= 1.0``
确实消掉了 6 m 幽灵，但同时让 15° 弯凸侧 0.2–1.0 m 的**真实压线**变成
``covered=False``——漏报压线。这个脚本存在的意义之一，是把三种语义
并排跑出来，让"消掉误报"和"消掉漏报"不会被混为一谈。

## 它回答什么

给定一个已落盘的 ``*_verify_r*`` 帧序列，对每一帧：

* 用 probe 里保存的 ``lane_left`` / ``lane_right`` 与 14 条候选路径，
  按运行时的门链顺序跑 ``lane_cross`` → ``body_cross``，统计三种
  ``covered`` 语义下的**放行集合**；
* 打印集合差异。若 OLD 与 NEW 放行集合相同，则该帧的可行集没有
  被修复改动——这是回答"某退化是否与修复有关"的唯一干净做法，
  运行时快照（``road_off`` / ``body_cross_current``）不能替代它，
  因为 ``boundary_lateral`` 在候选筛选阶段就被调用了。

## 已知边界（不要当成完整重放）

只覆盖 ``lane_cross`` 与 ``body_cross`` 两道门。``blind_path``、
``off_drivable_*``、``ref_start_yaw``、``no_forward_progress`` 都没有
复刻，所以这里的"放行数"**不等于**运行时的 ``n_eval``。本脚本只比较
**同一帧内 OLD 与 NEW 的差**，不比较绝对值。

只读：不写任何已落盘产物。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beamng_autopilot import vehicle_body as vb  # noqa: E402

VARIANTS = ("OLD", "CLAMP", "NEW")


def _project(wx: float, wy: float, pts: np.ndarray):
    """最近段投影，返回 ``(lat, covered, best_k, best_t)``。

    ``covered`` 用**未裁剪**的 ``t`` 判定——这正是缺陷二的来源，
    保留原样以便后三个变体各自修正它。
    """
    best, sign, covered, best_k, best_t = float("inf"), 1.0, False, None, 0.0
    for k in range(len(pts) - 1):
        ax, ay = pts[k]
        bx, by = pts[k + 1]
        abx, aby = bx - ax, by - ay
        l2 = abx * abx + aby * aby
        if l2 < 1e-12:
            continue
        t = float(((wx - ax) * abx + (wy - ay) * aby) / l2)
        tc = min(1.0, max(0.0, t))
        cx, cy = ax + tc * abx, ay + tc * aby
        d = math.hypot(wx - cx, wy - cy)
        s = float((abx * (wy - ay) - aby * (wx - ax)) / math.sqrt(l2))
        if d < best:
            best, sign, covered = d, s, 0.02 < t < 0.98
            best_k, best_t = k, t
    lat = 0.0 if best == float("inf") else (best if sign < 0.0 else -best)
    return lat, covered, best_k, best_t


def bl_old(wx, wy, pts, fwd=None):
    """原实现：顶点松弛用未裁剪 ``t``（缺陷二）。"""
    lat, covered, k, t = _project(wx, wy, pts)
    if k is not None and not covered:
        if 0.0 <= t <= 0.02 and k > 0:
            covered = True
        elif t >= 0.98 and k < len(pts) - 2:
            covered = True
    return lat, covered


def bl_clamp(wx, wy, pts, fwd=None):
    """``01dafbf``：夹成 ``[0.98, 1.0]``。消掉误报也消掉真实压线。"""
    lat, covered, k, t = _project(wx, wy, pts)
    if k is not None and not covered:
        if 0.0 <= t <= 0.02 and k > 0:
            covered = True
        elif 0.98 <= t <= 1.0 and k < len(pts) - 2:
            covered = True
    return lat, covered


def bl_new(wx, wy, pts, fwd=None, slack: float = 2.0):
    """``1452b18``：保留 ``t`` 带宽，用**到顶点的实测距离**设界。"""
    lat, covered, k, t = _project(wx, wy, pts)
    if k is not None and not covered:
        d_k = math.hypot(wx - pts[k][0], wy - pts[k][1])
        d_k1 = math.hypot(wx - pts[k + 1][0], wy - pts[k + 1][1])
        if min(d_k, d_k1) <= slack:
            if t >= 0.98 and k < len(pts) - 2:
                covered = True
            elif t <= 0.02 and k > 0:
                covered = True
    return lat, covered


BL = {"OLD": bl_old, "CLAMP": bl_clamp, "NEW": bl_new}


def lane_cross_m(pos, path, left, right, max_cross: float = 0.35) -> float:
    """``constraints.lane_cross_dist_m`` 的复刻（保留 2.5–15 m 窗口）。

    边界覆盖标志的语义由调用方预先换好的 ``vb.boundary_lateral`` 决定；
    这里必须走模块级符号，才能让三个变体作用于同一份实现。
    """
    if len(path) >= 2:
        v = np.asarray(path[1], dtype=float) - np.asarray(path[0], dtype=float)
        n = float(np.linalg.norm(v))
        fwd = v / n if n > 1e-9 else np.array([1.0, 0.0])
    else:
        fwd = np.array([1.0, 0.0])

    def ego_lat(bnd):
        if bnd is None:
            return None
        return vb.boundary_lateral(float(pos[0]), float(pos[1]), bnd, fwd)[0]

    e_l, e_r = ego_lat(left), ego_lat(right)
    l_beyond = e_l is not None and e_l > max_cross
    r_beyond = e_r is not None and e_r < -max_cross
    cum = 0.0
    for i in range(len(path) - 1):
        ax, ay = path[i]
        bx, by = path[i + 1]
        seg = math.hypot(bx - ax, by - ay)
        if seg < 1e-9:
            continue
        n = max(2, int(seg / 0.5) + 1)
        for k in range(n):
            t = k / (n - 1) if n > 1 else 0.0
            px, py = ax + t * (bx - ax), ay + t * (by - ay)
            d0 = math.hypot(px - pos[0], py - pos[1])
            if d0 < 2.5 or d0 > 15.0:
                continue
            if left is not None:
                lat_l, cov_l = vb.boundary_lateral(px, py, left, fwd)
                if cov_l:
                    if l_beyond:
                        if lat_l > e_l + 0.3:
                            return cum + t * seg
                    elif lat_l > max_cross:
                        return cum + t * seg
            if right is not None:
                lat_r, cov_r = vb.boundary_lateral(px, py, right, fwd)
                if cov_r:
                    if r_beyond:
                        if lat_r < e_r - 0.3:
                            return cum + t * seg
                    elif lat_r < -max_cross:
                        return cum + t * seg
        cum += seg
    return 0.0


def body_cross_m(pos, path, left, right) -> float:
    """走真实的 swept 判定，内部同样调用模块级 ``boundary_lateral``。"""
    return vb.first_boundary_crossing_m(
        tuple(pos), path, left, right,
        vb.HALF_LENGTH_M, vb.HALF_WIDTH_M, 0.05)


def _tag(meta: dict) -> str:
    kind = meta.get("kind")
    if "steer" in meta:
        return f"{kind}({float(meta['steer']):+.3f})"
    return f"{kind}(off={meta.get('offset')})"


def feasible_set(pos, cands, left, right) -> tuple[list, list, list]:
    """按门链顺序返回 ``(放行, lane_cross 拒, body_cross 拒)``。"""
    ok, rej_lane, rej_body = [], [], []
    for c in cands:
        path = np.asarray(c["path"], dtype=float)[:, :2]
        if lane_cross_m(pos, path, left, right) > 0.0:
            rej_lane.append(_tag(c["meta"]))
            continue
        if body_cross_m(pos, path, left, right) > 0.0:
            rej_body.append(_tag(c["meta"]))
            continue
        ok.append(_tag(c["meta"]))
    return ok, rej_lane, rej_body


def v2_frames(rows) -> list[int]:
    """预注册的 V-2 判据：有速、偏心、却几乎不转向。"""
    hits = []
    for i, r in enumerate(rows):
        sp, dbg = r.get("speed"), r.get("lane_pair_debug")
        dbg = dbg if isinstance(dbg, dict) else {}
        c0, st = dbg.get("center0"), r.get("steer")
        if sp is None or c0 is None or st is None:
            continue
        if (float(sp) > 1.0 and abs(float(c0)) > 0.35
                and abs(float(st)) < 1e-3):
            hits.append(i)
    return hits


def replay(prefix: str, run: str, only_v2: bool, out) -> int:
    path = ROOT / "logs" / "stage16" / f"{prefix}_verify_{run}"
    if not path.exists():
        out.write(f"  (missing) {path}\n")
        return 0
    rows = json.load(open(path, encoding="utf-8"))
    frames = v2_frames(rows) if only_v2 else list(range(len(rows)))
    out.write(f"\n===== {prefix} {run}  帧 {len(rows)}  检查 {len(frames)} =====\n")
    original = vb.boundary_lateral
    try:
        for i in frames:
            r = rows[i]
            probe = r.get("geometry_probe") or {}
            left = probe.get("lane_left")
            right = probe.get("lane_right")
            left = None if left is None else np.asarray(left, dtype=float)
            right = None if right is None else np.asarray(right, dtype=float)
            pos = probe.get("pos")
            cands = probe.get("candidates") or []
            if pos is None or not cands:
                continue
            pos = np.asarray(pos, dtype=float)[:2]
            results = {}
            for name in VARIANTS:
                vb.boundary_lateral = BL[name]
                results[name] = feasible_set(pos, cands, left, right)
            out.write(
                f"\n  i={i:>2} n_cand={len(cands)} "
                f"runtime n_eval={r.get('n_eval')} "
                f"plan_rejects={r.get('plan_rejects')}\n")
            for name in VARIANTS:
                ok, rl, rb = results[name]
                out.write(f"    {name:5s} 放行 {len(ok):>2} | "
                          f"lane_cross 拒 {len(rl):>2} | "
                          f"body_cross 拒 {len(rb):>2}\n")
                out.write(f"             放行: {ok}\n")
            sets = {n: set(results[n][0]) for n in VARIANTS}
            if sets["OLD"] == sets["NEW"]:
                out.write("    >>> OLD 与 NEW 可行集完全相同\n")
            else:
                out.write(f"    >>> NEW 多放行: "
                          f"{sorted(sets['NEW'] - sets['OLD'])}\n")
                out.write(f"    >>> NEW 少放行: "
                          f"{sorted(sets['OLD'] - sets['NEW'])}\n")
            if sets["CLAMP"] != sets["NEW"]:
                out.write(f"    >>> CLAMP 与 NEW 不同（01dafbf 的回退）: "
                          f"clamp 独有={sorted(sets['CLAMP'] - sets['NEW'])} "
                          f"new 独有={sorted(sets['NEW'] - sets['CLAMP'])}\n")
    finally:
        vb.boundary_lateral = original
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prefix", default="s24s5",
                    help="verify 文件名前缀，例如 s24s4 / s24s5 / s24s6")
    ap.add_argument("--runs", nargs="+", default=["r2"])
    ap.add_argument("--all-frames", action="store_true",
                    help="默认只看 V-2 命中帧；此开关改为逐帧")
    ap.add_argument("--out", default=None,
                    help="把报告写到文件；默认 stdout")
    args = ap.parse_args(argv)

    stream = (open(args.out, "w", encoding="utf-8") if args.out else sys.stdout)
    try:
        n = sum(replay(args.prefix, run, not args.all_frames, stream)
                for run in args.runs)
    finally:
        if args.out:
            stream.close()
    sys.stderr.write(f"[replay] 处理了 {n} 个 run\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
