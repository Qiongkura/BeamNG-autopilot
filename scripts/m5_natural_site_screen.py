# -*- coding: utf-8 -*-
"""自然路段粗筛：从 road network 里挑**本来就有车道分隔线**的候选起点。

阶段 10/11 的闭环全部建立在人工铺的受控场景上（``m5_controlled_scenes.py``
贴白线+黄线）。选项 C 的验收要求是**自然路段**上也能跑通，所以第一步
是证明候选路段本身"像一条有标线的路"——不是先跑车再猜为什么没线。

筛选口径（全部来自路网自身，不看渲染、不靠人工目测）：

1. **铺装够宽**：``half_width_m >= min_half_width_m``。四轮车在 3.5 m
   半宽（7 m 全宽）以下很难摆开一条车道 + 两侧余量；
2. **够直**：沿路依次取行，相邻行的方向夹角累计/最大曲率受限。曲率大的
   路段上"车道中心"本身在转，横向偏移的符号会来回翻，单帧探针定不了性；
3. **够长**：连续满足 1+2 的路段长度 ``>= min_length_m``，否则 30 s ×
   7 m/s 的持续巡航还没起速就到头；
4. **不是路口**：相邻行的 ``left/right`` 边界宽度突变（> ``junction_ratio``）
   视为路口/匝道分叉，那里本来就没有连续车道线。

输出每个候选的 ``road_id`` / 起点 ``pos`` / ``dir`` / 可用长度，供
``--attach`` 探针逐点拍照验证。**本脚本只做筛选，不做判定**：能不能配出
``paired=True`` 的车道要实拍才算数（阶段 9 §6.2 的教训：路网元数据
不知道漆线画在哪）。

用法::

    python scripts/m5_natural_site_screen.py --map west_coast_usa \
        --min-half-width 3.5 --min-length 80 --top 5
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

#: 相邻行宽度的相对变化超过这个比例就算路口/分叉。
JUNCTION_WIDTH_RATIO = 0.25
#: 相邻行方向夹角超过这个角度就算弯道（每行约 1–2 m，5° 已是缓弯上限）。
MAX_ROW_TURN_DEG = 5.0


def _unit(v) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-9 else a


def _row_half_width(row) -> float | None:
    """一行铺装的半宽（左右边界点间距的一半）。"""
    try:
        l2 = np.asarray(row["left"], dtype=float)[:2]
        r2 = np.asarray(row["right"], dtype=float)[:2]
        return 0.5 * float(np.linalg.norm(l2 - r2))
    except (KeyError, TypeError, ValueError, IndexError):
        return None


def _row_turn_deg(a, b, c) -> float:
    """三行连续点在中行处的转角（度）。"""
    v1 = np.asarray(b, dtype=float)[:2] - np.asarray(a, dtype=float)[:2]
    v2 = np.asarray(c, dtype=float)[:2] - np.asarray(b, dtype=float)[:2]
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 <= 1e-9 or n2 <= 1e-9:
        return 180.0
    cos = float(np.clip((v1 @ v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cos))


def screen_road(meta: dict, *, min_half_width_m: float,
                min_length_m: float) -> list[dict]:
    """一条道路里所有满足条件的连续段（按可用长度降序）。"""
    edges = meta.get("edges") if isinstance(meta, dict) else None
    if not isinstance(edges, list) or len(edges) < 4:
        return []
    rows = []
    for row in edges:
        try:
            mid = np.asarray(row["middle"], dtype=float)
        except (KeyError, TypeError, ValueError):
            rows.append(None)
            continue
        rows.append({"mid": mid, "half": _row_half_width(row)})

    # 逐行打"合格"标记：宽够 + 不是路口（宽度突变）
    ok = []
    for i, r in enumerate(rows):
        if r is None or r["half"] is None or r["half"] < float(min_half_width_m):
            ok.append(False)
            continue
        prev = rows[i - 1] if i > 0 else None
        nxt = rows[i + 1] if i + 1 < len(rows) else None
        junction = False
        for nb in (prev, nxt):
            if nb is not None and nb["half"]:
                if abs(nb["half"] - r["half"]) / max(r["half"], 1e-6) > JUNCTION_WIDTH_RATIO:
                    junction = True
        ok.append(not junction)

    # 再打"够直"标记：相邻两段转角
    straight = [False] * len(rows)
    for i in range(len(rows) - 1):
        for j in (i, i + 1):
            straight[j] = True
        if i == 0 or i + 2 > len(rows) - 1:
            continue
        if rows[i - 1] is None or rows[i] is None or rows[i + 1] is None:
            straight[i] = straight[i + 1] = False
            continue
        turn = _row_turn_deg(rows[i - 1]["mid"], rows[i]["mid"],
                             rows[i + 1]["mid"])
        if turn > MAX_ROW_TURN_DEG:
            straight[i] = straight[i + 1] = False

    runs: list[dict] = []
    start = None
    for i in range(len(rows) + 1):
        good = i < len(rows) and ok[i] and straight[i]
        if good and start is None:
            start = i
        elif not good and start is not None:
            runs.append((start, i - 1))
            start = None

    out: list[dict] = []
    for a, b in runs:
        pts = [rows[k]["mid"] for k in range(a, b + 1) if rows[k] is not None]
        if len(pts) < 3:
            continue
        seg = np.asarray(pts, dtype=float)
        length = float(np.sum(np.linalg.norm(np.diff(seg[:, :2], axis=0), axis=1)))
        if length < float(min_length_m):
            continue
        d = _unit(seg[min(2, len(seg) - 1), :2] - seg[0, :2])
        if float(np.linalg.norm(d)) < 1e-9:
            continue
        out.append({
            "pos": [float(v) for v in seg[0, :2]],
            "dir": [float(d[0]), float(d[1])],
            "length_m": round(length, 1),
            "half_width_m": round(float(np.median(
                [rows[k]["half"] for k in range(a, b + 1)
                 if rows[k] is not None and rows[k]["half"]])), 3),
            "rows": [a, b],
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="west_coast_usa")
    ap.add_argument("--min-half-width", type=float, default=3.5,
                    help="铺装半宽下限（米）。7 m 全宽是四轮车摆得开的底线")
    ap.add_argument("--min-length", type=float, default=80.0,
                    help="连续可用长度下限（米）。30 s × 7 m/s 需要 ~210 m，"
                         "但 80 m 起速已能判定配线质量")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--out", default=None, help="候选表写到哪里（JSON）")
    ap.add_argument("--attach", action="store_true", help="连已跑的实例")
    args = ap.parse_args()

    import time  # noqa: E402

    from beamng_autopilot.connector import BeamNGConnector  # noqa: E402
    from beamng_autopilot.experiments.collection import (  # noqa: E402
        close_started_game, game_pids)

    sys.path.insert(0, str(ROOT / "scripts"))
    from m5_controlled_scenes import (  # noqa: E402
        _load_probe, prepare_initial_scene, read_road_network)

    _before = game_pids()
    _launched_after = time.time()
    probe = _load_probe()
    conn = BeamNGConnector(str(args.map), "etk800",
                           port=probe._runtime_port(args),
                           home=probe._runtime_home(args))
    try:
        prepare_initial_scene(conn, attach=bool(args.attach))
        roads = read_road_network(conn)
        print(f"[screen] {args.map}: {len(roads)} 条可行驶道路", flush=True)
        cands: list[dict] = []
        for rid, meta in (roads or {}).items():
            for seg in screen_road(meta, min_half_width_m=args.min_half_width,
                                   min_length_m=args.min_length):
                cands.append({"road_id": str(rid), **seg})
        cands.sort(key=lambda c: -c["length_m"])
        # 空间去重：相邻 120 m 内只留最长的一条（同一段路的不同行）
        picked: list[dict] = []
        for c in cands:
            p = np.asarray(c["pos"], dtype=float)
            if any(float(np.linalg.norm(p - np.asarray(o["pos"], float))) < 120.0
                   for o in picked):
                continue
            picked.append(c)
            if len(picked) >= int(args.top):
                break
        print(f"[screen] 合格连续段 {len(cands)} 个，去重后取 {len(picked)} 个：",
              flush=True)
        for i, c in enumerate(picked):
            print(f"  [{i}] road={c['road_id']}  len={c['length_m']:.0f} m"
                  f"  half={c['half_width_m']:.1f} m"
                  f"  pos=({c['pos'][0]:.1f}, {c['pos'][1]:.1f})"
                  f"  dir=({c['dir'][0]:+.3f}, {c['dir'][1]:+.3f})", flush=True)
        out = Path(args.out) if args.out else (
            ROOT / "logs" / f"natural_sites_{args.map}.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "map": str(args.map),
            "min_half_width_m": float(args.min_half_width),
            "min_length_m": float(args.min_length),
            "n_roads": len(roads or {}),
            "n_segments": len(cands),
            "candidates": picked,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[screen] 候选表 -> {out}", flush=True)
    finally:
        close_started_game(_before, launched_after=_launched_after,
                           verify_timeout_s=20.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
