# -*- coding: utf-8 -*-
"""一次实车运行的横向摆动指标（固定口径，供修改前后的对照使用）。只读。

    python scripts/m5_lateral_sway.py logs/stage16/s46_ff_r1 [更多运行记录…]
    python scripts/m5_lateral_sway.py --json <输出> <运行记录…>

口径（T16 §8.50.2）：

* 横向位置用运行记录里的 ``route_dist``（车辆位置到导航路线的垂直距离，仅用于
  评估，不参与控制）。不用「起点到终点的连线」作轴线：那段路有轻微弯曲，连线
  的方向随停车位置变化，道路的弯曲会被算成车的摆动（§8.50.1）。
* 巡航：``speed > 3 m/s``。
* 稳定行驶段：巡航且 ``x <= -185``（起点在 x ≈ -163，即起步约 22 m 之后）。
  这个 x 值只适用于评测路线；其它路线请用 ``--steady-x`` 指定。
* 起步段：``x > -185`` 的全部帧，不限车速；报告到路线距离的最大绝对值。
* 「范围」是最大值减最小值，对单个离群值敏感；判断是否变差以标准差为主。
* ``route_dist`` 缺失或不是有限数的帧不计入。
* 车头偏离路线方向的角度：``heading``（弧度）换成度后与 ``route_bear``（度）相减，
  取绝对值，只在巡航帧上统计；``route_bear`` 缺失的帧不计入。

运行记录是 ``logs/stage16/<运行名>``（无扩展名的 JSON 列表，每帧一条）。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "sd": None, "range": None, "min": None, "max": None}
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / n)
    return {"n": n, "mean": mean, "sd": sd, "range": max(values) - min(values),
            "min": min(values), "max": max(values)}


def evaluate(run: list[dict], cruise_speed: float, steady_x: float) -> dict:
    cruise, steady, launch = [], [], []
    heading_err, yaw_rate, curvature = [], [], []
    clamped = steered = 0
    tick_ms, substeps = [], []
    for r in run:
        d = r.get("route_dist")
        if not finite(d):
            continue
        x = r["pos"][0] if isinstance(r.get("pos"), (list, tuple)) and len(r["pos"]) else None
        # 起步段：x 在稳定段起点之前的所有帧，不限车速
        if x is not None and x > steady_x:
            launch.append(d)
        sp = r.get("speed")
        if not finite(sp) or sp <= cruise_speed:
            continue
        cruise.append(d)
        if x is not None and x <= steady_x:
            steady.append(d)
        # 运行记录里 heading 是弧度，route_bear 是度：先换成同一种单位再相减
        h = r.get("heading")
        b = r.get("route_bear")
        if finite(h) and finite(b):
            e = (math.degrees(h) - b + 180.0) % 360.0 - 180.0
            heading_err.append(abs(e))
        if finite(r.get("yaw_rate")):
            yaw_rate.append(r["yaw_rate"])
        if finite(r.get("ff_steer")):
            curvature.append(r["ff_steer"])
        clamped += 1 if r.get("steer_authority_clamped") else 0
        if finite(r.get("steer")) and abs(r["steer"]) >= 0.03:
            steered += 1
        if finite(r.get("tick_wall_ms")):
            tick_ms.append(r["tick_wall_ms"])
        if finite(r.get("substeps")):
            substeps.append(r["substeps"])
    out = {
        "frames": len(run),
        "cruise": stats(cruise),
        "steady": stats(steady),
        "launch": {"n": len(launch), "max_abs": max((abs(v) for v in launch), default=None)},
        "heading_err_deg": stats(heading_err),
        "yaw_rate": stats(yaw_rate),
        "steer_authority_clamped_share": (clamped / len(cruise)) if cruise else None,
        "tick_wall_ms": stats(tick_ms),
        "substeps": stats(substeps),
    }
    # 曲率用运行记录的路径曲率（规划器输出的 ``bc_curv``），RMS 口径
    curv = [r["bc_curv"] for r in run if finite(r.get("bc_curv")) and finite(r.get("speed")) and r["speed"] > cruise_speed]
    out["path_curvature_rms"] = math.sqrt(sum(v * v for v in curv) / len(curv)) if curv else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--cruise-speed", type=float, default=3.0)
    ap.add_argument("--steady-x", type=float, default=-185.0,
                    help="稳定行驶段：x 不大于此值（评测路线起点 x ≈ -163）")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    results = {}
    for name in args.runs:
        p = Path(name)
        run = load(p)
        res = evaluate(run, args.cruise_speed, args.steady_x)
        results[p.name if p.name else str(p)] = res
        print("%-20s 帧 %3d | 巡航 %3d：sd %.3f m，范围 %.3f m | 稳定段 %3d：sd %.3f m，范围 %.3f m | 起步段最大偏离 %s m"
              % (p.name, res["frames"], res["cruise"]["n"], res["cruise"]["sd"] or 0, res["cruise"]["range"] or 0,
                 res["steady"]["n"], res["steady"]["sd"] or 0, res["steady"]["range"] or 0,
                 "%.3f" % res["launch"]["max_abs"] if res["launch"]["max_abs"] is not None else "—"))
    if args.json:
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
