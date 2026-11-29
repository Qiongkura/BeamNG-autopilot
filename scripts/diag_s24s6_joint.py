# -*- coding: utf-8 -*-
"""只读联合诊断：V-2 零转向、r3 V-4 压线、r1 失锁，是否同源。

## 为什么把它们放在一个脚本里

Carbon 的裁定（2026-11-29）：不要把三段轨迹割裂成三轮各自猜。先改一个
局部 `cost_margin` 参数把 V-2 压下去，很可能 r3 的左偏压线和 r1 的
`i=21` 跳变还在，白跑一轮 3×40 s 验收。所以 A / B / C 三问共用一次
probe 解析，一次输出。

## 三问

**A. V-2 的 6 帧为什么选到零转向的 `arc`？**

probe 只存候选的 `path` + `meta`（`kind`/`steer`/`offset`），**不存
cost 分解**。所以这里用真实的 `PlannerConstraints.score` 逐候选复算总
cost，再按同一套权重把 5 项分量单独算一遍：
`col / body / curv / align / prog`。

要分清的两件事：
* `arc` 是**真的更便宜**（某项分量确实低），还是
* `cost_margin` **粘滞**把更贵的 `arc` 拖住了（则问题在
  `planning/hysteresis.py`，不在 `constraints.py`）。

**B. r3 的 V-4（i=25/26 真压线）是怎么一步步偏过去的？**

打印 `i=15..30` 的 `center0 / kind / steer / cand_reason / body_lat_left`，
看压线前几帧是否紧跟着 V-2 的零转向帧——若是，两问同源。

**C. r1 的 `i=21`（`lane_side_off=+4.203`）是车真偏了，还是选错漆线？**

对照 `lane_pair_debug.result` 的 `center_xy / width / inferred /
left_kind / right_kind`，以及 `lane_left` 与车身的几何距离。若配对
读到的宽度接近整路宽、或 `inferred=True` 只有单侧、或 `lane_left` 在
车的另一侧，则是"选错线"，归后续感知单独立项。

## 边界（不要当成完整重放）

`score()` 的复算依赖 probe 存下的 `grid`（稀疏格式）、`lane_left`、
`lane_right`、`lane_ref`、`scene_ref`。缺任一项的帧会被跳过并明确打印，
不静默当成"通过"。`hysteresis` 是**有状态**的，无法逐帧独立重放；
这里只复述遥测里的 `cand_reason` / `cand_age_s` / `cost`，不重算它。

只读：不写任何已落盘产物。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beamng_autopilot.occupancy import OccupancyGrid  # noqa: E402
from beamng_autopilot.planning.constraints import Constraints  # noqa: E402
from beamng_autopilot.planning.scene import Scene  # noqa: E402
from beamng_autopilot.planning.trajectory import Candidate  # noqa: E402


def _sparse(d, shape) -> np.ndarray:
    a = np.zeros(shape, dtype=np.float32)
    idx = d.get("indices") or []
    if idx:
        a.reshape(-1)[np.asarray(idx, dtype=int)] = np.asarray(
            d.get("values") or [], dtype=np.float32)
    return a


def scene_from_probe(probe: dict):
    """Rebuild the planner Scene from a saved probe, or ``None`` + reason."""
    grid_d = probe.get("grid")
    if not isinstance(grid_d, dict):
        return None, "no grid"
    shape = (int(grid_d["n_rows"]), int(grid_d["n_cols"]))
    grid = OccupancyGrid(n_rows=shape[0], n_cols=shape[1],
                         res=float(grid_d["res_m"]),
                         origin=tuple(grid_d["origin"]),
                         heading=float(grid_d["heading_rad"]))
    for key in ("drivable", "observed", "obstacle", "occupancy"):
        d = grid_d.get(key)
        if isinstance(d, dict):
            setattr(grid, key, _sparse(d, shape))
    pos = probe.get("pos")
    if pos is None:
        return None, "no pos"
    lane_left = probe.get("lane_left")
    lane_right = probe.get("lane_right")
    lane_ref = probe.get("scene_ref") or probe.get("lane_ref")
    return Scene(
        pos=np.asarray(pos, dtype=float)[:2],
        heading=float(probe["heading_rad"]),
        grid=grid,
        lane_ref=None if lane_ref is None else np.asarray(lane_ref, float),
        lane_left=None if lane_left is None else np.asarray(lane_left, float),
        lane_right=None if lane_right is None else np.asarray(lane_right, float),
        strict_perception=True,
    ), ""


def _components(constraints, scene, cand) -> dict:
    """Recompute the 5 cost terms exactly as ``score`` accumulates them.

    Mirrors ``constraints.score``: returns ``{}`` when a hard gate rejects
    (the component split is meaningless for a rejected candidate), with
    ``rejected`` set to the gate name.
    """
    from beamng_autopilot.planning import constraints as C

    path = np.asarray(cand.path, dtype=float)[:, :2]
    out: dict = {}
    # Hard gates, in score()'s order.
    if (getattr(scene, "strict_perception", False)
            and not C._has_lane_reference(scene)):
        return {"rejected": "strict_no_perception_lane"}
    _drv = getattr(scene.grid, "drivable", None) if scene.grid is not None else None
    if getattr(scene, "strict_perception", False):
        if _drv is None or not bool((np.asarray(_drv) > 0).any()):
            return {"rejected": "strict_empty_drivable_layer"}
    kind = str(cand.meta.get("kind", ""))
    min_m = (constraints.progress_min_m_ref if kind in constraints.ref_kinds
             else constraints.progress_min_m)
    if not constraints._has_forward_progress(scene, path, min_m):
        return {"rejected": "no_forward_progress"}
    if C.lane_cross_dist_m(scene, path,
                           max_cross_m=constraints.lane_cross_max_m) > 0.0:
        return {"rejected": "lane_cross"}
    if C.body_lane_cross_dist_m(scene, path) > 0.0:
        return {"rejected": "body_cross"}
    # Cost terms.
    col = C.cost_collision(scene, path, constraints.collision_fraction_max)
    bad, tot = C._path_infractions(scene, path)
    frac = (bad / tot) if tot else 0.0
    bbad, btot, bnear = C._path_body_collision(scene, path)
    body_term = 0.0
    if btot:
        if bbad:
            body_term = constraints.w_body_collision * min(
                1.0, (bbad / max(1, btot)) / constraints.body_collision_full_frac)
        elif bnear:
            body_term = constraints.w_body_near * min(
                1.0, bnear / max(1, btot))
    curv = C.cost_curvature(path)
    align = C.cost_lane_align(scene, path) if C._has_lane_reference(scene) else 0.0
    prog = constraints._shortfall(path)
    out.update({
        "col": constraints.w_collision * col,
        "body": body_term,
        "curv": constraints.w_curvature * curv,
        "align": constraints.w_lane_align * align,
        "prog": constraints.w_progress * prog,
        "frac_stop": frac > constraints.collision_fraction_stop,
        "align_over": align > constraints.lane_dev_max_m,
        "len_m": float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))),
    })
    total = out["col"] + out["body"] + out["curv"] + out["align"] + out["prog"]
    out["total"] = total
    return out


def _tag(meta: dict) -> str:
    kind = meta.get("kind")
    if "steer" in meta:
        return f"{kind}({float(meta['steer']):+.3f})"
    return f"{kind}(off={meta.get('offset')})"


def diag_a(prefix: str, run: str, frames, out, cache: dict) -> None:
    rows = cache[run]
    out.write(f"\n{'=' * 78}\nA. {prefix} {run} — V-2 帧的 cost 分解\n{'=' * 78}\n")
    constraints = Constraints()
    for i in frames:
        r = rows[i]
        probe = r.get("geometry_probe") or {}
        scene, why = scene_from_probe(probe)
        if scene is None:
            out.write(f"\n  i={i}: 跳过（{why}）\n")
            continue
        cands = probe.get("candidates") or []
        out.write(f"\n  i={i} speed={r.get('speed')} kind={r.get('kind')} "
                  f"steer={r.get('steer')} reason={r.get('cand_reason')} "
                  f"age={r.get('cand_age_s')} runtime_cost={r.get('cost')}\n")
        computed = []
        for c in cands:
            cand = Candidate(path=np.asarray(c["path"], float),
                             meta=dict(c["meta"]))
            comp = _components(constraints, scene, cand)
            if "rejected" in comp:
                out.write(f"    {_tag(c['meta']):<18} 拒: {comp['rejected']}\n")
                continue
            computed.append((comp["total"], _tag(c["meta"]), comp))
        computed.sort(key=lambda t: t[0])
        out.write("    --- 可行候选按复算 cost 升序 ---\n")
        for total, tag, comp in computed:
            out.write(
                f"    {tag:<18} total={total:8.4f} | "
                f"col={comp['col']:.4f} body={comp['body']:.4f} "
                f"curv={comp['curv']:.4f} align={comp['align']:.4f} "
                f"prog={comp['prog']:.4f} | len={comp['len_m']:.1f}m\n")
        if len(computed) >= 2:
            lo, hi = computed[0], computed[1]
            out.write(f"    最优 {lo[1]} 领先次优 {hi[1]} "
                      f"{hi[0] - lo[0]:.4f}\n")


def diag_b(prefix: str, run: str, lo: int, hi: int, out, cache: dict) -> None:
    rows = cache[run]
    out.write(f"\n{'=' * 78}\nB. {prefix} {run} — i={lo}..{hi} 压线前的选线链\n"
              f"{'=' * 78}\n")
    out.write(f"  {'i':>3} {'t':>6} {'sp':>5} {'center0':>8} {'width':>6} "
              f"{'kind':>12} {'steer':>8} {'reason':>18} "
              f"{'bll':>7} {'road_off':>8}\n")
    for i in range(lo, min(hi + 1, len(rows))):
        r = rows[i]
        dbg = r.get("lane_pair_debug") or {}
        if not isinstance(dbg, dict):
            dbg = {}
        c0 = dbg.get("center0")
        out.write(
            f"  {i:>3} {str(r.get('t')):>6} "
            f"{('%.2f' % r['speed']) if r.get('speed') is not None else '-':>5} "
            f"{('%.2f' % c0) if c0 is not None else '-':>8} "
            f"{('%.2f' % dbg['width']) if dbg.get('width') else '-':>6} "
            f"{str(r.get('kind')):>12} "
            f"{('%.4f' % r['steer']) if r.get('steer') is not None else '-':>8} "
            f"{str(r.get('cand_reason')):>18} "
            f"{str(r.get('body_lat_left')):>7} "
            f"{str(r.get('road_off')):>8}\n")


def diag_c(prefix: str, run: str, lo: int, hi: int, out, cache: dict) -> None:
    rows = cache[run]
    out.write(f"\n{'=' * 78}\nC. {prefix} {run} — i={lo}..{hi} 是选错线还是车真偏\n"
              f"{'=' * 78}\n")
    for i in range(lo, min(hi + 1, len(rows))):
        r = rows[i]
        dbg = r.get("lane_pair_debug") or {}
        if not isinstance(dbg, dict):
            dbg = {}
        res = dbg.get("result") or {}
        probe = r.get("geometry_probe") or {}
        pos = probe.get("pos")
        ll = probe.get("lane_left")
        gap = ""
        side = ""
        if pos is not None and ll is not None:
            p = np.asarray(pos, float)[:2]
            arr = np.asarray(ll, float)[:, :2]
            gap = f"{np.min(np.linalg.norm(arr - p[None, :], axis=1)):.2f} m"
            h = float(probe.get("heading_rad") or 0.0)
            fwd = np.array([np.cos(h), np.sin(h)])
            lft = np.array([-fwd[1], fwd[0]])
            side = ("左侧" if np.median((arr - p[None, :]) @ lft) > 0
                    else "右侧")
        out.write(
            f"\n  i={i} mode={dbg.get('mode')} sel={r.get('lane_sel')} "
            f"rej={r.get('lane_reject')} from={r.get('lane_from')} "
            f"side_off={r.get('lane_side_off_m')}\n")
        out.write(f"    paired={res.get('paired')} conf={res.get('confidence')} "
                  f"width={res.get('width_m')} span={res.get('span_m')} "
                  f"inferred={res.get('inferred')} "
                  f"L={res.get('left_kind')} R={res.get('right_kind')}\n")
        out.write(f"    车到 lane_left 最近={gap or 'n/a'}，"
                  f"该线在车身{side or '?'}\n")
        pc = dbg.get("pair_candidates") or []
        if pc:
            out.write(f"    配对候选: {pc}\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prefix", default="s24s6")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    stream = open(args.out, "w", encoding="utf-8") if args.out else sys.stdout
    cache: dict = {}
    for run in ("r1", "r2", "r3"):
        p = ROOT / "logs" / "stage16" / f"{args.prefix}_verify_{run}"
        if not p.exists():
            stream.write(f"(missing) {p}\n")
            continue
        cache[run] = json.load(open(p, encoding="utf-8"))

    # A：预注册的 V-2 判据命中的帧
    v2 = {"r1": [17], "r2": [], "r3": []}
    for run, rows in cache.items():
        v2[run] = [i for i, r in enumerate(rows)
                   if (r.get("speed") or 0) > 1.0
                   and isinstance(r.get("lane_pair_debug"), dict)
                   and r["lane_pair_debug"].get("center0") is not None
                   and abs(r["lane_pair_debug"]["center0"]) > 0.35
                   and r.get("steer") is not None
                   and abs(r["steer"]) < 1e-3]
    for run in ("r1", "r2", "r3"):
        if run in cache and v2[run]:
            diag_a(args.prefix, run, v2[run], stream, cache)
        elif run in cache:
            stream.write(f"\nA. {run}: 无 V-2 命中帧\n")

    # B：r3 的 V-4 前后
    if "r3" in cache:
        diag_b(args.prefix, "r3", 15, 30, stream, cache)
    # C：r1 的 i=21 前后
    if "r1" in cache:
        diag_c(args.prefix, "r1", 15, 22, stream, cache)

    if args.out:
        stream.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
