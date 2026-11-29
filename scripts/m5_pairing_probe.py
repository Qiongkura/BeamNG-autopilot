"""配对鲁棒性研究臂探针（预注册 T16_LANE_PAIRING_ROBUSTNESS_PREREG_20261104）。

两种用法：

1) 采集（需要 BeamNG.tech；只放置、不驾驶）：
   .venv\\Scripts\\python.exe scripts\\m5_pairing_probe.py \\
       --scene logs\\experiments\\t16_scenes_20261102_181708\\scene_known_line_a1s0.json \\
       --map italy --model logs\\m5_seg\\seg_model_v28_sslA\\best.pt \\
       --tod 12:00 --frames 40 --out logs\\m5_seg\\pairing_probe_italy_a1s0.json

   工具按场景的站心/方向生成 teleport 位姿，复用 `m5_fsd_drive.py` 的
   严格感知放置回路（`--pairing-probe-out` 只读 JSONL），逐 tick 记录
   配对决策与拒绝计数；放置不会成功也没关系——本工具只看配对，不驾驶。

2) 离线重算（无引擎）：
   ... --analyze logs\\m5_seg\\pairing_probe_italy_a1s0.jsonl \\
       --scene <scene.json> --out <report.json>

真值：认证场景 `scene.lines` 的左右线节点（engine_verified 几何），按每条
记录的 ego 位姿投影到车体系插值出车道中心与宽度；配对结果用
`pair.result.center_xy` + `width_m` 做同样的投影。判据（预注册）：
中心/宽度误差 ≤0.75m = true；中心 >1.5m 或宽度 >1.5m = phantom；其余
ambiguous。研究开关默认全部 False（= 现行行为），只记录不生效。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: 采集矩阵的"非 clear"天气预设：clear 格的天气读回不得命中其中之一
#: （每格全新引擎实例，引擎默认预设即 clear 的证据）。
_CLEAR_EXCLUDE_PRESETS = ("rainy", "foggy_morning")

#: 运动学采集的落稳等待：每 0.1s 查一次位姿，连续两次位移 < 1mm 即认为
#: 车已落稳（最多 5s）。固定 sleep 会采到悬空帧——相机抬高后地面反投影
#: 把线的横向位置读偏（2026-11-08 实测 0.074m 悬空 → 0.23m 误读）。
_SETTLE_POLL_S = 0.1
_SETTLE_MAX_POLLS = 50

from beamng_autopilot.lane.pairing import DEFAULT_PAIRING_RESEARCH  # noqa: E402

CENTER_TOL_M = 0.75
PHANTOM_TOL_M = 1.5
REF_OFFSET_TOL_M = 1.0  # ego 距认证车道中心超过此值 -> 参考系无效


# ---------------------------------------------------------------------------
# 纯函数（单测覆盖）
# ---------------------------------------------------------------------------
def load_scene(path: Path) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    scene = d.get("scene") or {}
    if "mid" not in scene or "dir" not in scene:
        raise ValueError(f"场景缺少 mid/dir: {path}")
    return d


def scene_pose(scene_doc: dict) -> tuple[float, float, float]:
    """场景站心 + 方向 -> (x, y, yaw_deg)。yaw 供 teleport 使用；真值
    计算只依赖实际位姿（JSONL 里的 pos/heading），不依赖该 yaw。"""
    s = scene_doc["scene"]
    x, y = float(s["mid"][0]), float(s["mid"][1])
    dx, dy = float(s["dir"][0]), float(s["dir"][1])
    return x, y, math.degrees(math.atan2(dy, dx))


def scene_goal(scene_doc: dict, ahead_m: float = 60.0) -> tuple[float, float]:
    s = scene_doc["scene"]
    return (float(s["mid"][0]) + float(s["dir"][0]) * ahead_m,
            float(s["mid"][1]) + float(s["dir"][1]) * ahead_m)


def scene_lines(scene_doc: dict) -> dict[str, np.ndarray]:
    """从场景规格取左右线节点（世界 2D）。"""
    out: dict[str, np.ndarray] = {}
    for ln in (scene_doc.get("scene") or {}).get("lines") or []:
        role = str(ln.get("role") or "")
        nodes = ln.get("nodes") or []
        if role in ("left", "right") and len(nodes) >= 2:
            out[role] = np.asarray(nodes, dtype=float)[:, :2]
    return out


def _side_lat(nodes: np.ndarray, ego: np.ndarray, fwd: np.ndarray,
              left: np.ndarray) -> float | None:
    """线节点在 ego 体系里 s=0 处的横向坐标（左正）。"""
    if nodes is None or len(nodes) == 0:
        return None
    rel = nodes - ego
    s = rel @ fwd
    lat = rel @ left
    order = np.argsort(s)
    s, lat = s[order], lat[order]
    if len(s) >= 2 and s[0] <= 0.0 <= s[-1]:
        return float(np.interp(0.0, s, lat))
    return float(lat[int(np.argmin(np.abs(s)))])


def gt_lane(scene_doc: dict, ego_xy, heading: float):
    """-> (center_lat, width) 或 None（缺左右真值）。"""
    lines = scene_lines(scene_doc)
    if "left" not in lines or "right" not in lines:
        return None
    ego = np.asarray(ego_xy, dtype=float)[:2]
    fwd = np.array([math.cos(heading), math.sin(heading)])
    left = np.array([-fwd[1], fwd[0]])
    ll = _side_lat(lines["left"], ego, fwd, left)
    rl = _side_lat(lines["right"], ego, fwd, left)
    if ll is None or rl is None:
        return None
    return (0.5 * (ll + rl), abs(ll - rl))


def lateral_of(xy, ego_xy, heading: float) -> float:
    ego = np.asarray(ego_xy, dtype=float)[:2]
    fwd = np.array([math.cos(heading), math.sin(heading)])
    left = np.array([-fwd[1], fwd[0]])
    return float((np.asarray(xy, dtype=float)[:2] - ego) @ left)


def classify_pair(center_lat: float, width: float,
                  gt_center: float, gt_width: float) -> dict:
    ce = abs(float(center_lat) - float(gt_center))
    we = abs(float(width) - float(gt_width))
    if ce <= CENTER_TOL_M and we <= CENTER_TOL_M:
        label = "true"
    elif ce > PHANTOM_TOL_M or we > PHANTOM_TOL_M:
        label = "phantom"
    else:
        label = "ambiguous"
    return {"center_err_m": round(ce, 3), "width_err_m": round(we, 3),
            "label": label}


def gt_side_lats(scene_doc: dict, ego_xy, heading: float):
    """-> (left_lat, right_lat) 或 None（左正约定）。"""
    lines = scene_lines(scene_doc)
    if "left" not in lines or "right" not in lines:
        return None
    ego = np.asarray(ego_xy, dtype=float)[:2]
    fwd = np.array([math.cos(heading), math.sin(heading)])
    left = np.array([-fwd[1], fwd[0]])
    ll = _side_lat(lines["left"], ego, fwd, left)
    rl = _side_lat(lines["right"], ego, fwd, left)
    if ll is None or rl is None:
        return None
    return (ll, rl)


def cert_line_recall(records: list[dict], scene_doc: dict,
                     tol_m: float = 0.6) -> dict:
    """认证线召回：候选横向坐标是否落在 GT 左右线 ±tol 内。

    这是比配对门更上游的指标：薄线若根本没成为候选，F1/F2/M1 都无从生效。
    """
    ticks = 0
    left_ok = right_ok = both_ok = 0
    for rec in records:
        pair = rec.get("pair") or {}
        cands = pair.get("cands") or []
        gt = gt_side_lats(scene_doc, rec.get("pos"), float(rec.get("heading")))
        if gt is None:
            continue
        ticks += 1
        lats = [float(c["med_lat"]) for c in cands
                if c.get("med_lat") is not None]
        l = any(abs(x - gt[0]) <= tol_m for x in lats)
        r = any(abs(x - gt[1]) <= tol_m for x in lats)
        left_ok += int(l)
        right_ok += int(r)
        both_ok += int(l and r)
    return {
        "ticks_with_gt": ticks,
        "left_hit_rate": round(left_ok / max(1, ticks), 4),
        "right_hit_rate": round(right_ok / max(1, ticks), 4),
        "both_hit_rate": round(both_ok / max(1, ticks), 4),
    }


def summarize(records: list[dict], scene_doc: dict) -> dict:
    """逐 tick 记录 -> 配对/真配对/幻影率与拒绝直方图。"""
    n = len(records)
    n_mark = 0
    n_pairs = 0
    n_true = 0
    n_phantom = 0
    n_amb = 0
    n_off = 0
    rejects: dict[str, int] = {}
    modes: dict[str, int] = {}
    collect_drops: dict[str, int] = {}
    thin_side = 0
    per_frame = []
    for rec in records:
        pair = rec.get("pair") or {}
        if int(pair.get("marking_count") or 0) > 0:
            n_mark += 1
        mode = pair.get("mode") or "none"
        modes[mode] = modes.get(mode, 0) + 1
        for k, v in (pair.get("rejects") or {}).items():
            rejects[k] = rejects.get(k, 0) + int(v)
        for k, v in (pair.get("collect_drops") or {}).items():
            collect_drops[k] = collect_drops.get(k, 0) + int(v)
        thin_side += int((pair.get("collect_drops") or {}).get("thin:side", 0))
        res = pair.get("result")
        if not res or res.get("center_xy") is None or res.get("width_m") is None:
            per_frame.append({"t": rec.get("t"), "label": "unpaired"})
            continue
        n_pairs += 1
        gt = gt_lane(scene_doc, rec["pos"], float(rec["heading"]))
        if gt is None:
            per_frame.append({"t": rec.get("t"), "label": "no_gt"})
            continue
        cl = lateral_of(res["center_xy"], rec["pos"], float(rec["heading"]))
        # 直接按配对中心 vs 认证车道中心判：right_lane 场景里自车可能被
        # nav 路由拉回道路中线（认证车道合法偏 1.7m），不应因此拒判。
        cls = classify_pair(cl, float(res["width_m"]), gt[0], gt[1])
        per_frame.append({"t": rec.get("t"), **cls})
        if cls["label"] == "true":
            n_true += 1
        elif cls["label"] == "phantom":
            n_phantom += 1
        else:
            n_amb += 1
    return {
        "ticks": n,
        "ticks_with_candidates": n_mark,
        "accepted_pairs": n_pairs,
        "pair_rate_of_candidates": round(n_pairs / max(1, n_mark), 4),
        "true_pairs": n_true,
        "phantom_pairs": n_phantom,
        "ambiguous_pairs": n_amb,
        "off_reference_pairs": n_off,
        "off_reference_rate_of_pairs": round(n_off / max(1, n_pairs), 4),
        "true_pair_rate_of_pairs": round(n_true / max(1, n_pairs), 4),
        "phantom_rate_of_pairs": round(n_phantom / max(1, n_pairs), 4),
        "true_pair_rate_of_candidates": round(n_true / max(1, n_mark), 4),
        "phantom_rate_of_candidates": round(n_phantom / max(1, n_mark), 4),
        "rejects": dict(sorted(rejects.items())),
        "modes": dict(sorted(modes.items())),
        "collect_drops": dict(sorted(collect_drops.items())),
        "collect_by_kind": _by_kind(collect_drops),
        "thin_span_drops": int(collect_drops.get("thin:span", 0)),
        "thin_span_drop_rate_of_ticks": round(
            collect_drops.get("thin:span", 0) / max(1, n), 4),
        "thin_side_drops": thin_side,
        "thin_side_drop_rate_of_ticks": round(thin_side / max(1, n), 4),
        "cert_line_recall": cert_line_recall(records, scene_doc),
        "per_frame": per_frame,
    }


def _arm_env(arm: str) -> dict:
    """研究臂 -> 只读环境开关（默认不改任何生产阈值）。"""
    import os
    env = os.environ.copy()
    if arm == "yellow":
        env["BEAMNG_YELLOW_GATE"] = "rel"
    elif arm == "span":
        env["BEAMNG_THIN_SPAN"] = "relax"
    elif arm == "clahe":
        env["BEAMNG_CAND_CLAHE"] = "1"
    return env


def _arm_policy(arm: str):
    from beamng_autopilot.lane.pairing import PairingResearchPolicy
    return PairingResearchPolicy(
        far_thin_allow=(str(arm) == "far_thin"),
        thin_near_relax=(str(arm) == "thin_near"))


def _by_kind(drops: dict[str, int]) -> dict[str, dict[str, int]]:
    """{"thin:span": 3, ...} -> {"thin": {"span": 3}, ...}（只读归因）。"""
    out: dict[str, dict[str, int]] = {}
    for key, val in (drops or {}).items():
        kind, _, reason = str(key).partition(":")
        out.setdefault(kind or "?", {})[reason or "?"] = int(val)
    return out


def read_jsonl(path: Path) -> list[dict]:
    recs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            recs.append(json.loads(line))
        except ValueError:
            continue
    return recs


# ---------------------------------------------------------------------------
# 采集（engine）：自带引擎 -> 构建并加载贴花 Scenario -> drive --attach
# ---------------------------------------------------------------------------
def _load_collector():
    """复用采集器的场景构建器（同一脚本模块，避免复制场景定义）。"""
    import importlib.util
    entry = ROOT / "scripts" / "m5_controlled_scenes.py"
    spec = importlib.util.spec_from_file_location("m5_controlled_scenes", entry)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["m5_controlled_scenes"] = mod
    spec.loader.exec_module(mod)
    return mod


def _site_from_scene(scene_doc: dict) -> dict:
    s = scene_doc["scene"]
    return {
        "station_m": float(s.get("station_m", 0.0)),
        "road_id": str(s.get("road_id", "")),
        "mid": [float(x) for x in s["mid"]],
        "dir": [float(x) for x in s["dir"]],
        "half_width_m": float(s.get("half_width_m", 2.5)),
        "slope_pct": float(s.get("slope_pct", 0.0)),
        "curve_deg": float(s.get("curve_deg", 0.0)),
    }


def _tod_match(requested, observed, *, tolerance_seconds=1):
    """Compare clock readback using circular seconds; missing/invalid is UNKNOWN.

    ``None`` denotes UNKNOWN, not a pass. The default one-second tolerance
    covers second-resolution rounding, including 23:59:59 ↔ 00:00:00.
    """
    def seconds(value):
        if not isinstance(value, str):
            return None
        parts = value.strip().split(":")
        if len(parts) not in (2, 3) or any(not p.isdigit() for p in parts):
            return None
        h, m = int(parts[0]), int(parts[1])
        s = int(parts[2]) if len(parts) == 3 else 0
        if not (0 <= h < 24 and 0 <= m < 60 and 0 <= s < 60):
            return None
        return h * 3600 + m * 60 + s

    a, b = seconds(requested), seconds(observed)
    if a is None or b is None:
        return None
    diff = abs(a - b)
    return min(diff, 86400 - diff) <= tolerance_seconds


def _weather_readback(conn) -> str | None:
    """引擎侧当前天气预设（非请求回声）。nil/空 → None。"""
    resp = conn.bng.control.queue_lua_command(
        "return tostring(extensions.core_weather"
        ".getCurrentWeatherPreset())", response=True)
    readback = str(resp) if resp is not None else ""
    return None if readback in ("", "nil") else readback


def _settle_weather(conn, weather: str | None, *, deadline_s: float,
                    poll_s: float = 0.5) -> str | None:
    """等天气预设动画落定，返回最后一次读回。

    2026-11-07 实测：``set_weather_preset`` 是动画，动画期间会持续回写
    TOD——设完天气立刻设 tod 再立刻读回，读到的是动画写的墙钟（14:2x）
    而不是请求值（06:30），9/9 天气格因此判 INVALID。
    """
    import time as _time
    deadline = _time.monotonic() + max(0.0, deadline_s)
    readback = _weather_readback(conn)
    while True:
        if weather is None:
            # clear：无预设选中，或当前预设不是矩阵里的雨/雾
            done = (readback is None
                    or readback not in _CLEAR_EXCLUDE_PRESETS)
        else:
            done = readback == weather
        if done or _time.monotonic() >= deadline:
            return readback
        _time.sleep(poll_s)
        readback = _weather_readback(conn)


def _apply_environment(conn, tod: str | None, weather: str | None,
                       *, settle_s: float = 20.0,
                       poll_s: float = 0.5) -> dict:
    """应用并读回条件；失败/读回缺失都返回 invalid，不伪造成功。

    天气读回走**引擎侧**状态查询（core_weather.getCurrentWeatherPreset，
    独立于请求回声）；clear 格的 matches = 引擎当前预设不是本矩阵的
    雨/雾预设（每格全新引擎实例，默认态即 clear 证据）。

    顺序（§7 的坑，2026-11-07 落成代码）：设天气 → 等预设落定 → 设 tod
    → 轮询读回直到容差内（不匹配就重设，直到 deadline）。天气动画期间
    设 tod 会被动画回写，所以必须等它结束再设。
    """
    import time as _time
    rec = {"tod_requested": tod, "weather_requested": weather,
           "tod_after": None, "weather_after": None,
           "weather_readback": None, "weather_readback_error": None,
           "tod_matches": None, "weather_matches": None, "valid": False}
    # Validate before any game-side mutation, including setting weather.
    if _tod_match(tod, tod) is not True:
        rec["error"] = "invalid_or_missing_requested_tod"
        return rec
    if weather is not None and (not isinstance(weather, str) or not weather.strip()):
        rec["error"] = "invalid_requested_weather"
        return rec
    try:
        if weather:
            conn.bng.env.set_weather_preset(weather)
        rec["weather_readback"] = _settle_weather(
            conn, weather, deadline_s=settle_s, poll_s=poll_s)
        rec["weather_after"] = rec["weather_readback"]
        if weather:
            rec["weather_matches"] = (rec["weather_readback"] == weather)
        else:
            rec["weather_matches"] = (rec["weather_readback"] is None
                                      or rec["weather_readback"]
                                      not in _CLEAR_EXCLUDE_PRESETS)
        # 天气落定后再设 tod，并轮询到容差内（动画尾巴仍可能回写）
        parts = str(tod).split(":")
        hms = (f"{int(parts[0]):02d}:"
               f"{int(parts[1]) if len(parts) > 1 else 0:02d}:00")
        deadline = _time.monotonic() + max(0.0, settle_s)
        while True:
            conn.bng.env.set_tod(tod=hms)
            _time.sleep(poll_s)
            read = conn.bng.env.get_tod() or {}
            rec["tod_after"] = str(read.get("timeStr") or "") or None
            rec["tod_matches"] = _tod_match(tod, rec["tod_after"])
            if rec["tod_matches"] is True or _time.monotonic() >= deadline:
                break
        rec["valid"] = (rec["tod_matches"] is True
                        and rec["weather_matches"] is True)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def _apply_panel_post_load(conn, collector, rec: dict) -> dict:
    """Apply the shipped instance color after scenario load (Stage 3i).

    Stage 3h showed creation-time ``instanceColor`` makes a TSStatic vanish;
    this follows the game's own ``useInstanceRenderData`` + ``setField``
    sequence.  A missing object or Lua error is recorded, never reported as
    success.
    """
    try:
        chunk = collector.panel_post_load_lua(rec)
    except AttributeError:
        return {"applied": False, "reason": "collector_without_post_load"}
    if not chunk:
        return {"applied": False, "reason": "no_post_load_color"}
    from beamngpy.logging import BNGError
    try:
        with conn.io_lock:
            resp = conn.bng.control.queue_lua_command(chunk, response=True)
        return {"applied": True, "response": resp}
    except (OSError, RuntimeError, ValueError, TypeError, KeyError,
            AttributeError, BNGError) as exc:
        return {"applied": False, "error": f"{type(exc).__name__}: {exc}"}


def target_materials_lua(path: str, material: str) -> str:
    """Lua chunk that registers a mod material before the scene loads it.

    ``loadDirRec("art/")`` runs before zip mods are mounted, so a mod's
    ``main.materials.json`` is present in the VFS but not registered; the
    COLLADA importer then reports ``NO-MATERIAL`` and falls back to the
    DAE's diffuse color.  Loading it explicitly here runs before the
    scenario's TSStatic import.
    """
    return (
        "local ok, res = pcall(loadJsonMaterialsFile, "
        f"{json.dumps(str(path))})\n"
        "if not ok then return 'load_error:' .. tostring(res) end\n"
        "if res == false then return 'load_failed' end\n"
        "if scenetree.findObject(" + json.dumps(str(material)) + ") == nil then\n"
        "  return 'missing'\n"
        "end\n"
        "return 'ok'\n"
    )


def _apply_target_materials(conn, args) -> dict:
    path = getattr(args, "calibration_target_materials", None)
    if not path:
        return {"required": False}
    name = str(getattr(args, "calibration_target_material", None) or "")
    from beamngpy.logging import BNGError
    try:
        with conn.io_lock:
            resp = conn.bng.control.queue_lua_command(
                target_materials_lua(str(path), name), response=True)
        return {"required": True, "applied": str(resp) == "ok",
                "response": resp, "path": str(path), "material": name}
    except (OSError, RuntimeError, ValueError, TypeError, KeyError,
            AttributeError, BNGError) as exc:
        return {"required": True, "applied": False,
                "error": f"{type(exc).__name__}: {exc}",
                "path": str(path), "material": name}


def collect(args) -> int:
    if getattr(args, "kinematic_capture", False):
        # 运动学采集由编排侧（m5_proving_capture）门禁调用：引擎状态预检、
        # 环境读回核对、帧清单核对与进程清理都在编排侧闭环；探针自身负责
        # 环境读回（tod/天气）与逐帧清单落盘。
        pass
    import time

    from beamng_autopilot import config
    from beamng_autopilot.connector import BeamNGConnector

    scene_doc = load_scene(Path(args.scene))
    scene_name = Path(args.scene).stem
    if scene_name.startswith("scene_"):
        scene_name = scene_name[len("scene_"):]
    gx, gy = scene_goal(scene_doc, ahead_m=float(args.goal_ahead_m))
    if args.goal:
        gx, gy = args.goal

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    jsonl = Path(args.jsonl) if args.jsonl else out.with_suffix(".jsonl")
    if jsonl.exists():
        jsonl.unlink()

    wall_s = 90.0 + float(args.frames) * 0.8 + 30.0
    conn = BeamNGConnector(args.map, "etk800",
                           port=config.runtime_port(args.runtime),
                           home=config.runtime_home(args.runtime))
    engine_pid = None
    out.parent.mkdir(parents=True, exist_ok=True)
    # 启动 stub：编排侧在探针超时/崩溃/连接挂起时也知道 attempt 已启动；
    # 引擎 PID 在 conn.open 返回后补写（归属清理另有编排侧差分清扫兜底）
    out.write_text(json.dumps(
        {"schema": "pairing-probe-v2", "phase": "launching",
         "engine_pid": None, "scene": str(args.scene)},
        ensure_ascii=False), encoding="utf-8")
    try:
        conn.open(launch=True)
        proc = getattr(conn.bng, "process", None)
        if proc is not None and getattr(proc, "pid", None):
            engine_pid = int(proc.pid)
        out.write_text(json.dumps(
            {"schema": "pairing-probe-v2", "phase": "started",
             "engine_pid": engine_pid, "scene": str(args.scene)},
            ensure_ascii=False), encoding="utf-8")
        _materials_load = _apply_target_materials(conn, args)
        conn.load_scenario()
        _cal_target = None
        _post_load = {"applied": False, "reason": "no_scenario"}
        if not args.no_scenario:
            collector = _load_collector()
            # 关键：按地图切换材质档案（采集器在入口做；探针此前漏了，
            # east/west 的贴花因此用 italy 材质 → 引擎找不到 → 贴花不可见）。
            _ov = {}
            for k in ("white", "yellow", "pave", "gravel"):
                v = getattr(args, f"mat_{k}", None)
                if v:
                    _ov[k] = v
            _profile = collector.apply_map_profile(str(args.map), overrides=_ov or None)
            print(f"[pairing-probe] material profile: "
                  f"white={_profile.get('white')} "
                  f"yellow={_profile.get('yellow')} "
                  f"width={_profile.get('line_width')}", flush=True)
            site = _site_from_scene(scene_doc)
            _cal_target = ({
                "id": "cal_target",
                "kind": str(args.calibration_target_kind),
                "station_m": float(args.calibration_target_station),
                "lateral_m": float(args.calibration_target_lateral),
                "yaw_deg": float(args.calibration_target_yaw),
                "model": str(args.calibration_target_model),
                "color": str(args.calibration_target_color),
                "asset": str(args.calibration_target_asset),
            } if getattr(args, "calibration_target", False) else None)
            scen, _rec = collector.build_scenario(
                conn, [site], map_name=args.map,
                scene_types=[str(args.scene_type)], scene_names=[scene_name],
                line_convention=str(args.line_convention),
                edge_margin_m=float(args.edge_margin_m),
                cal_target=_cal_target)
            _built_lines = (_rec.get("sites", {}).get(scene_name, {})
                            .get("lines") or [])
            try:
                # 构建记录落盘：导出侧必须用**实际生成的节点**做真值，不能
                # 重新推算（否则 right_lane 的边距/材质差异不可追）。
                (out.parent / (out.stem + ".built.json")).write_text(
                    json.dumps({"scene": scene_name, "lines": _built_lines},
                               ensure_ascii=False, indent=1),
                    encoding="utf-8")
            except (OSError, ValueError, TypeError):
                pass
            if _built_lines:
                # GT 用构建记录里的真实节点（right_lane 约定下与规格不同）
                scene_doc = dict(scene_doc)
                scene_doc["scene"] = dict(scene_doc["scene"])
                scene_doc["scene"]["lines"] = [
                    {"role": ln.get("role"), "nodes": ln.get("nodes")}
                    for ln in _built_lines]
            with conn.io_lock:
                scen.make(conn.bng)
                conn.bng.scenario.load(scen)
                conn.bng.scenario.start()
            time.sleep(2.0)
            conn.attach_vehicle(already_open=True)
            _post_load = _apply_panel_post_load(conn, collector, _rec)
            # GROUND_ALIGN（与采集器一致）：east/west 的地图路面 z 与 roadnet
            # 的中间 z 可差数十米；不对齐会让贴花埋在真实地面下（live 帧在
            # GT 位置只有沥青灰），ego 却被 ensure_above_ground 抬起。
            _ga = {"applied": False}
            if str(args.map) in getattr(collector, "GROUND_ALIGN_MAPS", set()):
                try:
                    _gz = conn.ground_z_at(float(site["mid"][0]),
                                           float(site["mid"][1]))
                except Exception:  # noqa: BLE001
                    _gz = None
                _delta = (None if _gz is None
                          else float(_gz) - float(site["mid"][2]))
                _ga = {"applied": False, "ground_z": _gz,
                       "road_z": float(site["mid"][2]), "delta_m": _delta}
                if _delta is not None and abs(_delta) > 2.0:
                    collector._align_sites_to_ground(conn, [site], str(args.map))
                    scen, _rec = collector.build_scenario(
                        conn, [site], map_name=args.map,
                        scene_types=[str(args.scene_type)],
                        scene_names=[scene_name],
                        line_convention=str(args.line_convention),
                        edge_margin_m=float(args.edge_margin_m),
                        cal_target=_cal_target)
                    with conn.io_lock:
                        scen.make(conn.bng)
                        conn.bng.scenario.load(scen)
                        conn.bng.scenario.start()
                    time.sleep(2.0)
                    conn.attach_vehicle(already_open=True)
                    _post_load = _apply_panel_post_load(conn, collector, _rec)
                    _ga["applied"] = True
            print(f"[pairing-probe] scenario loaded: {scen.name} "
                  f"(lines={len(site and scene_doc['scene'].get('lines') or [])}) "
                  f"ground_align={_ga}", flush=True)
        if getattr(args, "calibration_capture", False):
            # 独立物理标定：同一姿态同时抓多个视角（不同 vfov/高度），
            # 用同一批已知线节点检验 fx/gz 是否可识别。门禁/清理/清单
            # 由 scripts/m5_calibration_capture.py 编排，本分支只负责
            # 环境读回、逐姿态取帧与逐帧清单。
            _env = _apply_environment(conn, args.tod, args.weather_preset)
            if not _env["valid"]:
                print(f"[pairing-probe] BLOCKED: environment readback invalid {_env}",
                      file=sys.stderr)
                out.write_text(json.dumps({"schema": "pairing-probe-v2",
                                           "environment": _env,
                                           "engine_pid": engine_pid},
                                          ensure_ascii=False),
                               encoding="utf-8")
                return 3
            _kdir = out.with_suffix(".frames")
            _k = calibration_capture(
                conn, scene_doc, _kdir,
                stations=tuple(float(v) for v in
                               str(args.calibration_stations).split(",")),
                laterals=tuple(float(v) for v in
                               str(args.calibration_laterals).split(",")),
                yaws=tuple(float(v) for v in
                           str(args.calibration_yaws).split(",")),
                roles=tuple(str(v) for v in
                            str(args.calibration_roles).split(",")),
                frames_per_pose=int(args.calibration_frames_per_pose),
                settle_s=float(args.calibration_settle_s),
                target=_cal_target)
            print(f"[pairing-probe] calibration capture: {_k['saved']} frames",
                  flush=True)
            report = {
                "schema": "pairing-probe-v2",
                "scene": str(args.scene),
                "map": args.map,
                "scenario_mode": True,
                "calibration": _k,
                "calibration_target": _cal_target,
                "calibration_target_materials": _materials_load,
                "calibration_target_post_load": _post_load,
                "environment": _env,
                "engine_pid": engine_pid,
                "tod": args.tod,
                "weather_preset": args.weather_preset,
                "frames": int(_k.get("saved", 0)),
            }
            out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                           encoding="utf-8")
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
        if getattr(args, "kinematic_capture", False):
            # 运动学步进采集：不启动 fsd_drive，与模型能力完全解耦。
            # 环境读回（tod 请求 vs 引擎读回 + 引擎侧天气状态）失败即失败，
            # probe.json 照写（编排侧按 rc 与 environment 判定）。
            _env = _apply_environment(conn, args.tod, args.weather_preset)
            if not _env["valid"]:
                print(f"[pairing-probe] BLOCKED: environment readback invalid {_env}",
                      file=sys.stderr)
                out.write_text(json.dumps({"schema": "pairing-probe-v2",
                                           "environment": _env,
                                           "engine_pid": engine_pid},
                                          ensure_ascii=False),
                               encoding="utf-8")
                return 3
            _kdir = (out.with_suffix(".frames")
                     if getattr(args, "save_frames", False) else out.parent)
            _k = kinematic_capture(
                conn, scene_doc, _kdir,
                step_m=float(args.kinematic_step_m),
                span_m=float(args.kinematic_span_m),
                lateral_jitter=float(args.kinematic_lateral_jitter),
                yaw_jitter_deg=float(args.kinematic_yaw_jitter),
                settle_s=float(args.kinematic_settle_s))
            print(f"[pairing-probe] kinematic capture: {_k}", flush=True)
            report = {
                "schema": "pairing-probe-v2",
                "scene": str(args.scene),
                "map": args.map,
                "scenario_mode": True,
                "kinematic": _k,
                "environment": _env,
                "engine_pid": engine_pid,
                "tod": args.tod,
                "weather_preset": args.weather_preset,
                "frames": int(_k.get("saved", 0)),
            }
            out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                           encoding="utf-8")
            # 探针写完报告后直接退出：beamngpy/相机的非守护线程实测会挂住
            # 解释器退出（2026-11-07 两轮采集：报告落盘后进程滞留 8+ 分钟，
            # 编排侧 1200s 超时把成功采集误判 INCOMPLETE）。此刻所有产物
            # 已持久化，显式清理连接后强制退出。
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
        cmd = [sys.executable, str(ROOT / "scripts" / "m5_fsd_drive.py"),
               "--runtime", args.runtime, "--attach",
               "--seconds", f"{float(args.drive_seconds):.1f}",
               "--max-wall-s", f"{wall_s:.1f}",
               "--seg-model", args.model,
               "--pairing-probe-out", str(jsonl),
               "--out", str(out.with_suffix(".telemetry.json"))]
        if not args.no_goal:
            cmd += ["--goal", f"{gx:.3f}", f"{gy:.3f}"]
        if getattr(args, "post_norm_width", None):
            cmd += ["--seg-post-norm-width", str(int(args.post_norm_width))]
        if getattr(args, "model2", None):
            cmd += ["--seg-model2", str(args.model2)]
        _frames_dir = None
        if getattr(args, "save_frames", False):
            _frames_dir = str(out.with_suffix(".frames"))
            cmd += ["--pairing-probe-frames-dir", _frames_dir]
        if str(args.arm) in ("far_thin", "thin_near"):
            cmd += ["--pairing-research", str(args.arm)]
        env = _arm_env(str(args.arm))
        if args.tod:
            cmd += ["--tod", str(args.tod)]
        if args.weather_preset:
            cmd += ["--weather-preset", str(args.weather_preset)]
        print(f"[pairing-probe] scene={Path(args.scene).name} "
              f"scenario_mode={not args.no_scenario} frames<={args.frames}",
              flush=True)
        # 不能 capture_output：BeamNG 会继承 drive 的 stdout 句柄，drive
        # 退出后管道仍被引擎握着，subprocess.run 会等到 timeout（2026-11-12
        # 实测 noon_clear 卡满 309.6s）。直接写 .run.log，按进程结束返回。
        with open(out.with_suffix(".run.log"), "w", encoding="utf-8",
                  errors="replace") as _run_log:
            subprocess.run(cmd, cwd=str(ROOT), stdout=_run_log,
                           stderr=subprocess.STDOUT, text=True,
                           encoding="utf-8", errors="replace",
                           timeout=wall_s + 180, env=env)
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass
        # No reliable process handle or job-object ownership is available.
        # A PID appearing after launch could belong to the user; never kill it.
        print("[pairing-probe] game process ownership unverified; no process terminated",
              file=sys.stderr, flush=True)

    if not jsonl.exists():
        print("[pairing-probe] 探针 JSONL 未生成；见 "
              f"{out.with_suffix('.run.log')}", flush=True)
        return 2
    records = read_jsonl(jsonl)[: int(args.frames)]
    report = {
        "schema": "pairing-probe-v2",
        "scene": str(args.scene),
        "map": args.map,
        "scenario_mode": not args.no_scenario,
        "material_profile": (_profile if not args.no_scenario else None),
        "model": args.model,
        "model2": getattr(args, "model2", None),
        "tod": args.tod,
        "weather_preset": args.weather_preset,
        "goal": [gx, gy],
        "post_norm_width": getattr(args, "post_norm_width", None),
        "frames_dir": (_frames_dir if getattr(args, "save_frames", False)
                       else None),
        "policy": _arm_policy(args.arm).as_dict(),
        "policy_is_default": _arm_policy(args.arm).is_default(),
        "arm": str(args.arm),
        "summary": summarize(records, scene_doc),
    }
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    s = report["summary"]
    print(f"[pairing-probe] ticks={s['ticks']} cand={s['ticks_with_candidates']} "
          f"pairs={s['accepted_pairs']} true={s['true_pairs']} "
          f"phantom={s['phantom_pairs']} amb={s['ambiguous_pairs']} "
          f"cert_both={s['cert_line_recall']['both_hit_rate']} "
          f"rejects={s['rejects']}", flush=True)
    print(f"[pairing-probe] -> {out}", flush=True)
    # 报告已落盘；beamngpy/相机的非守护线程会让解释器卡在退出阶段，
    # 编排侧会误判超时（2026-11-12 实测：报告 10:13 写完，进程拖到
    # 480s 硬超时）。与 kinematic 分支一样强制退出。
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def analyze(args) -> int:
    scene_doc = load_scene(Path(args.scene))
    # 与采集口径对齐：只分析前 --frames 个 tick
    records = read_jsonl(Path(args.analyze))[: int(args.frames)]
    report = {
        "schema": "pairing-probe-v1",
        "scene": str(args.scene),
        "jsonl": str(args.analyze),
        "policy": DEFAULT_PAIRING_RESEARCH.as_dict(),
        "policy_is_default": DEFAULT_PAIRING_RESEARCH.is_default(),
        "summary": summarize(records, scene_doc),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=1))
    return 0


_KINEMATIC_ENABLED = True  # 归属/环境/帧清单闭环由编排侧门禁（m5_proving_capture）强制


def calibration_poses(stations: tuple[float, ...],
                      laterals: tuple[float, ...],
                      yaws: tuple[float, ...]) -> list[dict]:
    """显式标定位姿：先按站点取中心线，再在 18 m 处取横向×yaw 网格。"""
    poses: list[dict] = []
    seen: set[tuple[float, float, float]] = set()
    for s_m in stations:
        key = (round(float(s_m), 3), 0.0, 0.0)
        if key not in seen:
            seen.add(key)
            poses.append({"station_m": float(s_m), "lateral_m": 0.0,
                          "yaw_deg": 0.0})
    for lat in laterals:
        for dyaw in yaws:
            key = (18.0, round(float(lat), 3), round(float(dyaw), 3))
            if key not in seen:
                seen.add(key)
                poses.append({"station_m": 18.0,
                              "lateral_m": float(lat),
                              "yaw_deg": float(dyaw)})
    return poses


def calibration_capture(conn, scene_doc: dict, out_dir: Path, *,
                        stations: tuple[float, ...] = (10.0, 14.0, 18.0, 26.0),
                        laterals: tuple[float, ...] = (-2.0, 0.0, 2.0),
                        yaws: tuple[float, ...] = (-6.0, 0.0, 6.0),
                        roles: tuple[str, ...] = (
                            "front_main", "front_narrow", "front_fisheye"),
                        frames_per_pose: int = 2,
                        settle_s: float = 0.6,
                        target: dict | None = None) -> dict:
    """同一姿态抓多个视角，用于独立相机-渲染标定（只读诊断）。

    与 ``kinematic_capture`` 的区别：位姿是**显式设计**的（站点 × 横向
    × yaw），每个姿态同时抓多个 vfov 的视角，帧里保存视角的局部安装
    参数。不跑模型、不写池；编排侧负责 attempt/清单/清理。
    """
    import time as _time
    import numpy as _np
    from beamng_autopilot.vision.ring import CALIBRATION_RING, CAMERA_RING
    from beamng_autopilot_tech.providers import TechCameraRingProvider

    values = (tuple(stations) + tuple(laterals) + tuple(yaws)
              + (float(frames_per_pose), float(settle_s)))
    if (not values or not all(_np.isfinite(float(v)) for v in values)
            or float(frames_per_pose) < 1
            or int(frames_per_pose) != float(frames_per_pose)
            or float(settle_s) < 0):
        raise ValueError("invalid calibration capture parameters")
    if not roles:
        raise ValueError("calibration capture requires at least one role")
    mounts = {m.role: m for m in CAMERA_RING + CALIBRATION_RING}
    mount_set = tuple(CAMERA_RING + CALIBRATION_RING)
    unknown = [r for r in roles if r not in mounts]
    if unknown:
        raise ValueError(f"unknown calibration roles: {unknown}")

    target_veh = None
    target_panel = bool(target and str(target.get("kind") or "vehicle")
                        == "panel")
    if target and not target_panel:
        from m5_vertical_target import bbox_array, bbox_depth
        tid = str(target.get("id") or "cal_target")
        deadline = _time.time() + 10.0
        while target_veh is None and _time.time() < deadline:
            vehicles = conn.bng.get_current_vehicles()
            target_veh = vehicles.get(tid)
            if target_veh is None:
                _time.sleep(0.5)
        if target_veh is None:
            raise RuntimeError(f"calibration target not in scenario: {tid}")
        target_veh.connect(conn.bng)

    sc = scene_doc["scene"]
    mid = _np.asarray(sc["mid"], dtype=float)
    d = _np.asarray(sc["dir"], dtype=float)[:2]
    if (mid.shape != (3,) or d.shape != (2,) or not _np.isfinite(mid).all()
            or not _np.isfinite(d).all() or float(_np.linalg.norm(d)) <= 1e-9):
        raise ValueError("invalid calibration scene geometry")
    d = d / float(_np.linalg.norm(d))
    left = _np.array([-d[1], d[0]])
    yaw0 = float(_np.degrees(_np.arctan2(d[1], d[0])))

    target_corners = None
    if target_panel:
        from m5_vertical_target import (DEFAULT_PANEL_ASSET, bbox_depth,
                                        panel_corners, panel_pose)
        from m5_controlled_scenes import _z_at
        asset = str(target.get("asset") or DEFAULT_PANEL_ASSET)
        tpos, tyaw = panel_pose(
            sc["mid"], sc["dir"],
            float(target.get("station_m", 35.0)),
            float(target.get("lateral_m", 0.0)),
            _z_at(sc, float(target.get("station_m", 35.0))),
            float(target.get("yaw_deg", 0.0)), asset)
        target_corners = panel_corners(tpos, tyaw, asset)

    poses = calibration_poses(stations, laterals, yaws)

    ring = TechCameraRingProvider(conn, width=536, height=403,
                                  roles=tuple(roles), mounts=mount_set)
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[dict] = []
    saved = 0
    for pi, pose in enumerate(poses):
        p = mid.copy()
        p[:2] = (mid[:2] + d * pose["station_m"]
                 + left * pose["lateral_m"])
        heading_deg = float(yaw0 + pose["yaw_deg"])
        ok = conn.safe_teleport(float(p[0]), float(p[1]),
                                heading_deg=heading_deg, settle=8)
        if not ok:
            continue
        _time.sleep(float(settle_s))
        prev = None
        for _w in range(_SETTLE_MAX_POLLS):
            st = conn.get_state()
            cur = _np.asarray(st.pos, dtype=float)
            if prev is not None and float(_np.linalg.norm(cur - prev)) < 1e-3:
                break
            prev = cur
            _time.sleep(_SETTLE_POLL_S)
        for k in range(int(frames_per_pose)):
            snap = ring.grab_ring()
            st = conn.get_state()
            tbbox = None
            tdepth = 0.0
            if target_veh is not None:
                try:
                    tbbox = bbox_array(target_veh.get_bbox())
                    tdepth = bbox_depth(st.pos, tbbox)
                except Exception:  # noqa: BLE001
                    tbbox = None
            elif target_corners is not None:
                tbbox = target_corners
                tdepth = bbox_depth(st.pos, tbbox)
            for role in roles:
                item = snap.get(role)
                if item is None:
                    continue
                frame, _cam = item
                mount = mounts[role]
                path = out_dir / f"frame_{pi:03d}_{role}_{k:02d}.npz"
                _np.savez_compressed(
                    path,
                    frame=_np.asarray(frame, dtype=_np.uint8),
                    pos=_np.asarray(st.pos, dtype=float),
                    heading=float(st.heading),
                    role=role,
                    mount_offset=_np.asarray(mount.offset, dtype=float),
                    mount_fwd=_np.asarray(mount.fwd_local, dtype=float),
                    mount_up=_np.asarray(mount.up_local, dtype=float),
                    fov_deg=float(mount.fov_deg),
                    pose_station_m=float(pose["station_m"]),
                    pose_lateral_m=float(pose["lateral_m"]),
                    pose_yaw_deg=float(pose["yaw_deg"]),
                    target_present=_np.array(tbbox is not None),
                    target_bbox=(_np.zeros((8, 3), float) if tbbox is None
                                 else tbbox),
                    target_depth_m=float(tdepth),
                    target_id=_np.array(
                        str(target.get("id") or "cal_target")
                        if target else ""),
                    t=float(_time.time()))
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                files.append({"file": path.name, "sha256": digest,
                              "pose_index": pi, "role": role,
                              "frame_in_pose": k,
                              "target_present": tbbox is not None,
                              "pos": [float(v) for v in st.pos],
                              "heading": float(st.heading)})
                saved += 1
    try:
        ring.close()
    except Exception:  # noqa: BLE001
        pass
    return {"saved": saved, "poses": poses, "roles": list(roles),
            "frames_per_pose": int(frames_per_pose),
            "settle_s": float(settle_s), "files": files,
            "target": target}


def kinematic_capture(conn, scene_doc: dict, out_dir: Path, *,
                      step_m: float = 1.0, span_m: float = 30.0,
                      lateral_jitter: float = 0.25,
                      yaw_jitter_deg: float = 2.0,
                      settle_s: float = 0.6,
                      frames_per_station: int = 1) -> dict:
    """沿站点中心线逐站传送取帧（不跑 FSD 驾驶）。

    与 FSD 采集的区别：这里的取帧**不依赖模型**——哪怕全黑画面、模型 0 检出，
    也能稳定采满整条里程。位姿多样性由 step_m 与两个 jitter 保证，导出侧
    再用"相邻入选帧位姿距离 >= 0.5 m"筛掉重复。
    """
    if not _KINEMATIC_ENABLED:
        raise RuntimeError("BLOCKED: 运动学采集的进程归属和环境尚未验证")
    import time as _time
    import numpy as _np

    values = (step_m, span_m, lateral_jitter, yaw_jitter_deg, settle_s)
    if (not all(_np.isfinite(float(v)) for v in values)
            or float(step_m) <= 0 or float(span_m) < 4.0
            or float(lateral_jitter) < 0 or float(yaw_jitter_deg) < 0
            or float(settle_s) < 0 or type(frames_per_station) is not int
            or frames_per_station <= 0):
        raise ValueError("invalid kinematic capture parameters")
    sc = scene_doc["scene"]
    mid = _np.asarray(sc["mid"], dtype=float)
    d = _np.asarray(sc["dir"], dtype=float)[:2]
    if (mid.shape != (3,) or d.shape != (2,) or not _np.isfinite(mid).all()
            or not _np.isfinite(d).all() or float(_np.linalg.norm(d)) <= 1e-9):
        raise ValueError("invalid kinematic scene geometry")
    d = d / float(_np.linalg.norm(d))
    left = _np.array([-d[1], d[0]])
    yaw0 = float(_np.degrees(_np.arctan2(d[1], d[0])))

    try:
        from beamng_autopilot_tech.providers import TechCameraRingProvider
        ring = TechCameraRingProvider(conn, width=536, height=403,
                                      roles=("front_main",))
    except Exception:  # noqa: BLE001
        ring = None

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = _np.random.default_rng(20261106)
    saved = 0
    files: list[dict] = []   # 逐帧 SHA-256 清单（编排侧核disk对用）
    stations = []
    s_m = 4.0
    while s_m <= float(span_m):
        stations.append(s_m)
        s_m += float(step_m)

    for s_m in stations:
        lat = float(rng.uniform(-lateral_jitter, lateral_jitter))
        dyaw = float(rng.uniform(-yaw_jitter_deg, yaw_jitter_deg))
        p = mid.copy()
        p[:2] = mid[:2] + d * s_m + left * lat
        heading_deg = float(yaw0 + dyaw)
        ok = conn.safe_teleport(float(p[0]), float(p[1]),
                                heading_deg=heading_deg, settle=8)
        if not ok:
            continue
        # 等车真正落稳再取帧：safe_teleport 把车放在 ground+0.6m 让它自由
        # 落下，固定 sleep 不够——2026-11-08 实测 settle=6 + 0.6s 时 ego
        # z=100.211（悬空 0.074m），A1 用 settle=8 时 z=100.137（贴地）。
        # 悬空让相机整体抬高，地面反投影把 0.15m 的线读成偏 0.23m。
        # 判据：位置变化 < 1mm/次 且 与上一姿态连续两次一致。
        _time.sleep(float(settle_s))
        prev = None
        for _w in range(_SETTLE_MAX_POLLS):
            st = conn.get_state()
            cur = _np.asarray(st.pos, dtype=float)
            if prev is not None and float(_np.linalg.norm(cur - prev)) < 1e-3:
                break
            prev = cur
            _time.sleep(_SETTLE_POLL_S)
        for _k in range(int(frames_per_station)):
            st = conn.get_state()
            frame = None
            cam = None
            if ring is not None:
                try:
                    snap = ring.grab_ring()
                    if snap:
                        role = ("front_main" if "front_main" in snap
                                else next(iter(snap)))
                        frame, cam = snap[role]
                except Exception:  # noqa: BLE001
                    frame = None
            if frame is None or cam is None:
                continue
            path = out_dir / f"frame_{saved:05d}.npz"
            _np.savez_compressed(
                path, frame=_np.asarray(frame, dtype=_np.uint8),
                pos=_np.asarray(st.pos, dtype=float),
                heading=float(st.heading),
                cam=_np.array([cam], dtype=object),
                t=float(_time.time()))
            # 逐帧 SHA-256 清单（§6.2-1/3：编排侧据此核对磁盘帧，重试残留
            # 与部分输出都逃不过比对）
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            files.append({"file": path.name, "sha256": digest})
            saved += 1
    if ring is not None:
        try:
            ring.close()
        except Exception:  # noqa: BLE001
            pass
    return {"saved": saved, "stations": len(stations),
            "step_m": float(step_m), "span_m": float(span_m),
            "lateral_jitter_m": float(lateral_jitter),
            "yaw_jitter_deg": float(yaw_jitter_deg),
            "files": files}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, help="认证场景 scene_*.json")
    ap.add_argument("--analyze", default=None,
                    help="离线重算已采集的 JSONL（不需要引擎）")
    ap.add_argument("--jsonl", default=None,
                    help="采集时的 JSONL 路径（默认与 --out 同名 .jsonl）")
    ap.add_argument("--out", required=True, help="报告 JSON 路径")
    ap.add_argument("--map", default="italy")
    ap.add_argument("--runtime", default="tech", choices=("tech", "steam", "auto"))
    ap.add_argument("--model", default="logs/m5_seg/seg_model_v28_sslA/best.pt")
    ap.add_argument("--model2", default=None,
                    help="部署集成的第二模型（与 --model 组成 EnsembleSegmenter）")
    ap.add_argument("--tod", default=None)
    ap.add_argument("--weather-preset", default=None)
    ap.add_argument("--frames", type=int, default=40,
                    help="最多分析的 tick 数（采集时按此估算墙钟）")
    ap.add_argument("--drive-seconds", type=float, default=1.0,
                    help="场景模式下 drive 的持续秒数（默认 1s=只覆盖放置；"
                         "采集扩池用 20-60s 以获得更多保存帧）")
    ap.add_argument("--goal-ahead-m", type=float, default=60.0)
    ap.add_argument("--no-goal", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="不建导航路线（避免 route snap 把自车从车道中心拉回"
                         "道路中线；配对探针默认用它）")
    ap.add_argument("--arm",
                    choices=("baseline", "far_thin", "thin_near",
                             "yellow", "span", "clahe"),
                    default="baseline",
                    help="研究臂：far_thin/thin_near 走 --pairing-research；"
                         "yellow/span/clahe 走环境变量（Y1/S1/I1）")
    ap.add_argument("--save-frames", action="store_true",
                    help="回放诊断：逐 tick 保存 live 帧+位姿+相机模型")
    ap.add_argument("--post-norm-width", type=int, default=None,
                    help="研究开关：透传 drive 的 --seg-post-norm-width")
    ap.add_argument("--mat-white", default=None)
    ap.add_argument("--mat-yellow", default=None)
    ap.add_argument("--mat-pave", default=None)
    ap.add_argument("--mat-gravel", default=None)
    ap.add_argument("--scene-type", default="known_line",
                    help="场景类型（known_line / known_no_line）——A/B 渲染校验用")
    ap.add_argument("--edge-margin-m", type=float, default=0.6,
                    help="right_lane 约定下右线距铺装边的余量（米）")
    ap.add_argument("--line-convention", default="right_lane",
                    help="贴花横向约定：right_lane=贴右侧铺装边（配对专用）；"
                         "symmetric=原认证约定")
    ap.add_argument("--no-scenario", action="store_true",
                    help="不构建贴花 Scenario（仅调试；认证线召回必然为 0）")
    ap.add_argument("--teleport", nargs=3, type=float, default=None,
                    metavar=("X", "Y", "YAW_DEG"))
    ap.add_argument("--kinematic-capture", action="store_true",
                    help="运动学步进采集：沿站点中心线逐站传送取帧，"
                         "不跑 FSD 驾驶（与模型能否看见线完全解耦）")
    ap.add_argument("--kinematic-step-m", type=float, default=1.0,
                    help="运动学采集的纵向步长（米）")
    ap.add_argument("--kinematic-span-m", type=float, default=30.0,
                    help="运动学采集的纵向跨度（米）")
    ap.add_argument("--kinematic-lateral-jitter", type=float, default=0.25,
                    help="每站横向抖动幅度（米，正负对称）")
    ap.add_argument("--kinematic-yaw-jitter", type=float, default=2.0,
                    help="每站偏航抖动幅度（度，正负对称）")
    ap.add_argument("--kinematic-settle-s", type=float, default=0.6,
                    help="每站传送后静置时间（秒）")
    ap.add_argument("--calibration-capture", action="store_true",
                    help="独立相机标定：同一姿态抓多个 vfov 视角")
    ap.add_argument("--calibration-stations", default="10,14,18,26",
                    help="标定站点（逗号分隔，米）")
    ap.add_argument("--calibration-laterals", default="-2,0,2",
                    help="标定横向偏移（逗号分隔，米）")
    ap.add_argument("--calibration-yaws", default="-6,0,6",
                    help="标定 yaw 偏移（逗号分隔，度）")
    ap.add_argument("--calibration-roles",
                    default="front_main,front_narrow,front_fisheye",
                    help="标定视角（逗号分隔）")
    ap.add_argument("--calibration-frames-per-pose", type=int, default=2,
                    help="每个姿态每视角抓帧数")
    ap.add_argument("--calibration-settle-s", type=float, default=0.6,
                    help="标定姿态传送后静置时间（秒）")
    ap.add_argument("--calibration-target", action="store_true",
                    help="Stage 3：生成标定目标并逐帧记录 bbox")
    ap.add_argument("--calibration-target-kind", default="vehicle",
                    choices=("vehicle", "panel"),
                    help="目标类型：车辆或静态蓝色靶面")
    ap.add_argument("--calibration-target-asset",
                    default="modular_01_blue",
                    help="静态靶面资产名（Stage 3b）")
    ap.add_argument("--calibration-target-station", type=float, default=35.0,
                    help="目标沿道路的站点（米）")
    ap.add_argument("--calibration-target-lateral", type=float, default=0.0,
                    help="目标车横向偏移（米，左正）")
    ap.add_argument("--calibration-target-yaw", type=float, default=0.0,
                    help="静态靶面额外 yaw（度；Stage 3d 用 -90）")
    ap.add_argument("--calibration-target-model", default="pickup",
                    help="目标车模型（默认 pickup）")
    ap.add_argument("--calibration-target-color", default="Blue",
                    help="目标车颜色（默认 Blue）")
    ap.add_argument("--calibration-target-materials", default=None,
                    help="靶面 mod 的 VFS materials.json（加载后显式注册）")
    ap.add_argument("--calibration-target-material", default=None,
                    help="显式注册后应存在的材质名")
    ap.add_argument("--goal", nargs=2, type=float, default=None,
                    metavar=("X", "Y"))
    args = ap.parse_args()
    if args.analyze:
        return analyze(args)
    return collect(args)


if __name__ == "__main__":
    raise SystemExit(main())
