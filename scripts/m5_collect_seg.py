"""M5 分割训练数据采集：Tech colour + annotation 同步保存。

游戏 AI 沿路行驶（span 模式），同时保存 RGB 帧与 3 类标签
（0=背景 / 1=路面 ASPHALT / 2=标线 SOLID+DASHED+ZEBRA），
半分辨率 (536, 403) 存储，每帧一个 npz。

--segments > 1 时为多样采集：每段从路网随机节点出发（远离当前点），
AI 沿路行驶 frames-per-seg 帧，覆盖不同路段，提升模型泛化。

地图身份以运行会话为准（`bng.scenario.get_current().level`），不靠参数猜。
`--launch --map <map>` 由本脚本启动并加载目标地图；不带 `--launch` 时
attach 到已运行会话，`--map` 只做期望值校验。

用法（Tech 实例需在运行，默认端口 47000）:
    .venv\Scripts\python.exe scripts/m5_collect_seg.py --segments 4 --frames-per-seg 225
    .venv\Scripts\python.exe scripts/m5_collect_seg.py --map west_coast_usa --launch
    .venv\Scripts\python.exe scripts/m5_collect_seg.py --warmup-s 3 --min-dist-m 8 ^
        --probe-tries 6

`--warmup-s` 为每段起步预热（秒，0=旧行为）；`--min-dist-m` 为相邻落盘帧
最小位移（米，0=旧行为）；`--probe-tries` 为每段起步探针（0=旧行为）。
三者默认 0，只有显式传入才改变采样。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from beamng_autopilot import config
from beamng_autopilot.connector import BeamNGConnector
from beamng_autopilot.roadnet import RoadNetwork
from beamng_autopilot.labeling.tech_annotation import (
    annotation_metadata, prepare_annotation_sample,
)
from beamng_autopilot_tech.annotations import annotation_palette

W, H = 536, 403  # 半分辨率（原始 1076x806）

MIN_SEGMENT_DIST_M = 200.0  # 新段起点至少离当前位置这么远

# Segment-start pose probe (opt-in via --probe-tries): random road-network
# nodes include parking lots and dirt tracks, and those segments produce no
# usable lane frames (2026-12-11 smoke5: 1 kept frame of 5).  After warm-up
# the probe requires paved road, painted line, and the line left of centre.
PROBE_MIN_ROAD_FRAC = 0.06
PROBE_MIN_LINE_PX = 30
PROBE_LINE_MIN_X = 0.06
PROBE_LINE_MAX_X = 0.44
PROBE_NO_LINE_MIN_ROAD_FRAC = 0.25


def session_map_name(bng, fallback: str) -> tuple[str, str]:
    """``(map_name, source)`` read from the RUNNING session, not the argument.

    Measured defect (m5_collect_seg_ring.py, 2026-11): a collector wrote the
    literal ``"italy"`` while the session had ``east_coast_usa`` loaded, so
    the run's map identity was wrong and could not be used for a leak-safe
    split.  ``--map`` is only what the loader was TOLD to load; on attach it
    says nothing about the live session.  The source is returned so a reader
    can tell a real identity from a fallback.
    """
    try:
        sc = getattr(bng, "scenario", None)
        cur = sc.get_current() if sc is not None else None
        level = str(getattr(cur, "level", "") or "")
        if level:
            return level, "session.get_current().level"
    except Exception:                        # noqa: BLE001
        pass
    return str(fallback), "argument-fallback"


def _random_road_point(roadnet: RoadNetwork, cur_xy, rng,
                       center=None, radius: float | None = None,
                       min_dist: float = MIN_SEGMENT_DIST_M,
                       pool=None) -> tuple:
    """随机选一个离当前点足够远（且在限定区域内）的路网节点。

    返回 (x, y, z, heading)。``center``/``radius`` 用于把采集限定在
    某个区域（城镇/高速），否则全图随机。
    """
    for _ in range(200):
        idxs = pool if pool is not None else range(roadnet.node_count)
        idx = idxs[int(rng.integers(0, len(idxs)))]
        xy = roadnet.nodes[idx]
        if np.hypot(*(xy - np.asarray(cur_xy[:2], dtype=float))) \
                < min_dist:
            continue
        if center is not None and np.hypot(
                *(xy - np.asarray(center, dtype=float))) > radius:
            continue
        z = float(roadnet.heights[idx]) if roadnet.heights is not None \
            else 0.0
        hdg = roadnet.road_heading_at(xy)
        return float(xy[0]), float(xy[1]), z, hdg
    raise RuntimeError("roadnet 中找不到足够远的随机节点")


def _teleport_to(conn, xyz, heading, lift: float = 0.6,
                 no_step: bool = False) -> None:
    """把车 teleport 到路网节点并按道路方向摆正。"""
    from beamngpy.misc.quat import angle_to_quat

    yaw_deg = -math.degrees(float(heading)) - 90.0
    quat = angle_to_quat((0.0, 0.0, yaw_deg))
    with conn.io_lock:
        conn.vehicle.teleport((float(xyz[0]), float(xyz[1]),
                               float(xyz[2]) + lift), rot_quat=quat)
        if no_step:
            time.sleep(1.0)  # 让持有 step 的客户端推进物理结算
        else:
            conn.step(30)


def _moved_far_enough(last_xy, xy, min_dist_m: float) -> bool:
    """True when the next frame is far enough from the last kept one."""
    if last_xy is None or min_dist_m <= 0:
        return True
    d = float(np.hypot(*(np.asarray(xy, dtype=float)
                         - np.asarray(last_xy, dtype=float))))
    return d >= float(min_dist_m)


def _road_id_at(roadnet, xy) -> str:
    """Raw road key of the nearest network node ('' without a roadnet)."""
    if roadnet is None or not getattr(roadnet, "node_roads", None):
        return ""
    nodes = np.asarray(roadnet.nodes, dtype=float)
    if len(nodes) == 0:
        return ""
    i = int(np.argmin(np.hypot(nodes[:, 0] - float(xy[0]),
                              nodes[:, 1] - float(xy[1]))))
    return str(roadnet.node_roads[i])


def _warmup(conn, seconds: float, no_step: bool) -> tuple[float, float]:
    """让 AI 先开 ``seconds`` 秒再开始录帧；返回 ``(wall_s, moved_m)``。

    ``drive_in_lane`` 生效需要时间，teleport 后立刻落盘的前几帧仍会骑线
    （§8.78 的 road29440 f86–f89 已实测）。这里按**仿真时间**步进
    ``seconds * 60`` tick，和真实驾驶的 3 s 等价；共享 step 模式只能
    墙钟等待，移动量由调用方如实记录。
    """
    if seconds <= 0:
        return 0.0, 0.0
    st0 = conn.get_state()
    p0 = np.asarray(st0.pos[:2], dtype=float)
    t0 = time.time()
    if no_step:
        time.sleep(float(seconds))
    else:
        conn.step(int(round(float(seconds) * 60.0)))
    st = conn.get_state()
    moved = float(np.hypot(*(np.asarray(st.pos[:2], dtype=float) - p0)))
    return time.time() - t0, moved


def _pose_probe(conn, cam, palette, no_step: bool,
                allow_no_line: bool = False) -> dict:
    """Poll one frame after warm-up and judge the lane pose.

    Random road nodes include parking lots / dirt tracks.  A segment that
    starts on those wastes every frame, so gate the segment before recording
    (opt-in with ``--probe-tries``).  The probe frame is not saved.

    Only left-half paint is used for the centre-line test: a normal right-lane
    pose has the double yellow left of centre, while a right white edge line
    or arrow must not pull the median right.  ``--probe-allow-no-line`` admits
    paved unmarked roads (validation maps) when no paint is present at all.
    """
    if not no_step:
        conn.step(10)
    with conn.io_lock:
        data = cam.poll()
    try:
        sample, audit = prepare_annotation_sample(
            data.get("colour"), data.get("annotation"),
            width=W, height=H, palette=palette)
    except Exception as exc:                         # noqa: BLE001
        return {"ok": False, "why": f"probe poll failed: {exc}",
                "road_frac": 0.0, "line_px": 0, "line_px_all": 0,
                "line_x": None}
    label = np.asarray(sample["label"])
    h, w = label.shape
    lower = label[int(h * 0.55):, :]
    all_mask = lower == 2
    line_px_all = int(all_mask.sum())
    left_mask = all_mask.copy()
    left_mask[:, int(w * 0.48):] = False
    line_px = int(left_mask.sum())
    line_x = None
    if line_px:
        _ys, xs = np.where(left_mask)
        line_x = float(np.median(xs)) / float(w)
    road_frac = float(audit["road_pixels"]) / float(W * H)
    line_ok = (line_px >= PROBE_MIN_LINE_PX
               and line_x is not None
               and PROBE_LINE_MIN_X <= line_x < PROBE_LINE_MAX_X)
    no_line_ok = (allow_no_line and line_px_all == 0
                  and road_frac >= PROBE_NO_LINE_MIN_ROAD_FRAC)
    ok = road_frac >= PROBE_MIN_ROAD_FRAC and (line_ok or no_line_ok)
    return {"ok": bool(ok),
            "road_frac": round(road_frac, 4), "line_px": line_px,
            "line_px_all": line_px_all,
            "line_x": None if line_x is None else round(line_x, 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description="分割数据采集")
    ap.add_argument("--port", type=int, default=None,
                    help="comms port (default: per-runtime - Steam 64256 / "
                         "Tech 47000)")
    ap.add_argument("--runtime", choices=("auto", "steam", "tech"),
                    default="tech",
                    help="game runtime: tech (default) or steam")
    ap.add_argument("--map", default=config.DEFAULT_MAP,
                    help="地图：--launch 时加载它；attach 时只做期望值校验")
    ap.add_argument("--launch", action="store_true",
                    help="启动游戏并加载 --map（默认 attach 运行中的会话）")
    ap.add_argument("--frames", type=int, default=None,
                    help="总帧数（默认 segments x frames-per-seg）")
    ap.add_argument("--segments", type=int, default=1,
                    help="多样采集段数（每段从路网随机节点出发，>1 提升泛化）")
    ap.add_argument("--frames-per-seg", type=int, default=225,
                    help="每段落盘帧数上限（默认 225；位移门会减少实际值）")
    ap.add_argument("--max-attempt-factor", type=int, default=4,
                    help="每段最大尝试次数 = frames-per-seg × 本值（默认 4）")
    ap.add_argument("--stall-attempts", type=int, default=0,
                    help="连续多少次尝试没有落盘就结束该段（0=旧行为；"
                         "新采集建议 90，避免卡死段烧掉整段预算）")
    ap.add_argument("--rate", type=float, default=4.0)
    ap.add_argument("--speed", type=float, default=8.0)
    ap.add_argument("--warmup-s", type=float, default=0.0,
                    help="每段起步预热秒数（新采集建议 3.0；0=兼容旧调用）")
    ap.add_argument("--min-dist-m", type=float, default=0.0,
                    help="相邻落盘帧最小位移米（0=不门控；新采集建议 8.0）")
    ap.add_argument("--probe-tries", type=int, default=0,
                    help="每段起步探针次数：预热后检查铺装/标线/右车道位姿，"
                         "失败则换点重试（0=旧行为；新采集建议 10）")
    ap.add_argument("--probe-allow-no-line", action="store_true",
                    help="探针允许完全无标线的铺装路（验证图有大量无标线路段）")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--town", action="store_true",
                    help="只采集 italy 城镇区域（(781,748) 半径 160m 内随机路点，"
                         "标线密集段）")
    ap.add_argument("--area-center", nargs=2, type=float, default=None,
                    help="限定采集区域中心 (x y)")
    ap.add_argument("--area-radius", type=float, default=160.0,
                    help="限定采集区域半径（米）")
    ap.add_argument("--run", default=None,
                    help="运行名（默认自动时间戳）")
    ap.add_argument("--no-step", action="store_true",
                    help="共享模式：不 blocking step（另一客户端如 "
                         "lane_state_view 在推进 sim），只 poll 相机")
    args = ap.parse_args()
    if args.rate <= 0 or (args.frames is not None and args.frames <= 0):
        ap.error("--rate and --frames must be positive")
    if args.warmup_s < 0 or args.min_dist_m < 0:
        ap.error("--warmup-s and --min-dist-m must be non-negative")
    if args.probe_tries < 0:
        ap.error("--probe-tries must be non-negative")
    if args.max_attempt_factor < 1:
        ap.error("--max-attempt-factor must be at least 1")
    if args.stall_attempts < 0:
        ap.error("--stall-attempts must be non-negative")

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    from beamngpy.sensors import Camera
    from beamng_autopilot_tech.providers import (
        CAMERA_POS, CAMERA_DIR, CAMERA_UP, CAMERA_FOV_DEG)

    segments = max(1, args.segments)
    area_center = None
    if args.town:
        area_center = np.array([781.0, 748.0], dtype=float)
    elif args.area_center is not None:
        area_center = np.asarray(args.area_center, dtype=float)
    area_radius = args.area_radius if area_center is not None else None
    node_pool = None  # 限定区域时的路网节点池（reject 采样太稀）
    # 限定区域内段间距按半径缩放（城镇半径 160m 内不可能有 200m 远
    # 的第二个节点，段间距跟着缩小才不会失败）
    min_seg_dist = (min(80.0, max(60.0, area_radius * 0.5))
                    if area_center is not None else MIN_SEGMENT_DIST_M)
    if area_center is not None:
        print(f"[collect] 采集区域中心=({area_center[0]:.0f}, "
              f"{area_center[1]:.0f}) 半径={area_radius:.0f}m "
              f"段间距>={min_seg_dist:.0f}m")
    per_seg = max(20, args.frames_per_seg)
    total = args.frames or segments * per_seg

    run = args.run or time.strftime("%Y%m%d_%H%M%S")
    if Path(run).name != run or run in (".", ".."):
        ap.error("--run must be a directory name, not a path")
    out_dir = config.LOGS_DIR / "m5_seg" / f"run_{run}"
    # Never mix a fresh annotation run with an existing/pseudo-label dataset.
    out_dir.mkdir(parents=True, exist_ok=False)

    conn = BeamNGConnector(
        str(args.map), "etk800",
        port=(args.port or config.runtime_port(args.runtime)),
        home=config.runtime_home(args.runtime))
    conn.open(launch=args.launch)
    try:
        conn.attach_vehicle(already_open=True)
    except Exception:
        # Attach 失败时按 --map 加载场景；地图身份随后仍从会话复核。
        conn.map_name = str(args.map)
        conn.load_scenario()
        conn.step(60)
    map_name, map_name_source = session_map_name(conn.bng, "")
    if not map_name:
        conn.close()
        raise SystemExit(
            "[collect] 无法从运行会话读取地图名；拒绝写入错标数据")
    if str(args.map) != map_name:
        print(f"[collect] WARNING: --map={args.map} 与会话地图={map_name} "
              f"不一致；以会话为准")
    # Resolve the live Tech palette once.  In the current italy session,
    # (128,196,255) is SKY; using the old static fallback would contaminate
    # the road class with sky pixels.
    get_annotations = getattr(conn.bng, "get_annotations", None)
    tech_annotations = None
    if callable(get_annotations):
        with conn.io_lock:
            tech_annotations = get_annotations()
    palette = annotation_palette(tech_annotations)

    cam = Camera("seg_collect_cam", conn.bng, conn.vehicle,
                 requested_update_time=0.05, pos=CAMERA_POS, dir=CAMERA_DIR,
                 up=CAMERA_UP, resolution=(1076, 806),
                 field_of_view_y=CAMERA_FOV_DEG, near_far_planes=(0.05, 150.0),
                 is_using_shared_memory=True, is_render_colours=True,
                 is_render_annotations=True, is_render_instance=False,
                 is_render_depth=False, is_visualised=False)

    # 多样采集：构建路网用于随机取点
    roadnet = None
    rng = np.random.default_rng(args.seed)
    if segments > 1:
        roadnet = RoadNetwork()
        t0 = time.time()
        while not roadnet.ready and time.time() - t0 < 90.0:
            with conn.io_lock:
                if roadnet.build(conn.bng):
                    print(f"[collect] roadnet ready: {roadnet.info}")
                    break
            time.sleep(1.0)
        if not roadnet.ready:
            print(f"[collect] WARNING: roadnet 不可用，"
                  f"退回单段采集（{roadnet.info}）")
            segments = 1
        elif area_center is not None:
            node_pool = [i for i in range(roadnet.node_count)
                         if np.hypot(*(roadnet.nodes[i] - area_center))
                         <= area_radius]
            print(f"[collect] 区域内路网节点 {len(node_pool)}")
            if not node_pool:
                raise SystemExit(
                    f"区域内没有路网节点: {area_center} 半径 {area_radius}")

    meta = {"port": args.port, "speed": args.speed, "w": W, "h": H,
            "classes": ["background", "asphalt", "line"],
            "segments": segments, "frames_per_seg": per_seg,
            "rate": args.rate, "seed": args.seed,
            "warmup_s": args.warmup_s, "min_dist_m": args.min_dist_m,
            "probe_tries": args.probe_tries,
            "probe_allow_no_line": bool(args.probe_allow_no_line),
            "max_attempt_factor": args.max_attempt_factor,
            "stall_attempts": args.stall_attempts,
            "drive_in_lane": False, "warmups": [], "min_dist_skips": 0,
            "segment_probes": [], "segment_attempts": [],
            "frames": [], "segment_starts": [], "segment_road_ids": [],
            "map_name": map_name,
            "map_name_source": map_name_source,
            "requested_map": str(args.map),
            "launched": bool(args.launch),
            "source_id": f"collect_{time.strftime('%Y%m%d_%H%M%S')}",
            **annotation_metadata(tech_annotations)}
    line_px_total = 0
    frame_i = 0
    seg_start_xy = None
    seg_road_id = ""

    def teleport_segment(seg: int, attempt: int = 0):
        """Pick a random node and put the car there; return (x, y, road_id)."""
        nonlocal seg_start_xy, seg_road_id
        node = None
        if roadnet is not None:
            st = conn.get_state()
            x, y, z, hdg = _random_road_point(
                roadnet, st.pos[:2], rng,
                center=area_center, radius=area_radius,
                min_dist=min_seg_dist, pool=node_pool)
            _teleport_to(conn, (x, y, z), hdg, no_step=args.no_step)
            seg_start_xy = (x, y)
            seg_road_id = _road_id_at(roadnet, (x, y))
            print(f"[collect] segment {seg}: teleport"
                  f"{' retry' if attempt else ''} -> "
                  f"({x:.0f}, {y:.0f}) road_id={seg_road_id}")
            node = (x, y, seg_road_id)
        else:
            seg_start_xy = None
            seg_road_id = ""
        try:
            with conn.io_lock:
                conn.vehicle.ai.set_mode("span")
                conn.vehicle.ai.set_speed(args.speed, mode="limit")
                lane = getattr(conn.vehicle.ai, "drive_in_lane", None)
                if callable(lane):
                    lane(True)
                    meta["drive_in_lane"] = True
        except Exception as exc:
            print(f"[collect] WARNING: AI 启动失败 ({exc})，原地采集")
        return node

    def record_segment_node(seg: int, node) -> None:
        if node is None:
            meta["segment_starts"].append(seg_start_xy)
            meta["segment_road_ids"].append("")
        else:
            meta["segment_starts"].append([round(node[0], 1), round(node[1], 1)])
            meta["segment_road_ids"].append(node[2])

    try:
        for seg in range(segments):
            if frame_i >= total:
                break
            tries = max(1, args.probe_tries)
            accepted = True
            node = None
            for attempt in range(tries):
                node = teleport_segment(seg, attempt)
                if args.warmup_s > 0:
                    w_s, w_m = _warmup(conn, args.warmup_s, args.no_step)
                    meta["warmups"].append({"seg": seg, "try": attempt,
                                            "s": round(w_s, 2),
                                            "m": round(w_m, 1)})
                    print(f"[collect] segment {seg}: warmup {w_s:.1f}s "
                          f"moved {w_m:.1f}m")
                if args.probe_tries <= 0:
                    break
                probe = _pose_probe(conn, cam, palette, args.no_step,
                                    allow_no_line=args.probe_allow_no_line)
                meta["segment_probes"].append(
                    {"seg": seg, "try": attempt, **probe})
                print(f"[collect] segment {seg}: probe try {attempt} "
                      f"{'OK' if probe['ok'] else 'FAIL'} "
                      f"road_frac={probe['road_frac']} "
                      f"line_px={probe['line_px']} "
                      f"line_x={probe['line_x']}")
                accepted = bool(probe["ok"])
                if accepted:
                    break
            record_segment_node(seg, node)
            if not accepted:
                print(f"[collect] segment {seg}: probe failed after {tries} "
                      f"tries, segment skipped")
                meta["segment_attempts"].append(
                    {"seg": seg, "saved": 0, "attempts": 0})
                continue
            last_xy = None
            if args.probe_tries > 0:
                st = conn.get_state()
                last_xy = np.asarray(st.pos[:2], dtype=float)
            seg_frames = min(per_seg, total - frame_i)
            max_attempts = max(seg_frames,
                               seg_frames * args.max_attempt_factor)
            saved = 0
            attempts = 0
            last_saved = 0
            while saved < seg_frames and attempts < max_attempts:
                attempts += 1
                if (args.stall_attempts > 0
                        and attempts - last_saved >= args.stall_attempts):
                    print(f"[collect] segment {seg}: stall "
                          f"({attempts - last_saved} attempts without a frame), "
                          f"moving on")
                    break
                t0 = time.time()
                if not args.no_step:
                    conn.step(10)
                st = conn.get_state()
                xy = np.asarray(st.pos[:2], dtype=float)
                if not _moved_far_enough(last_xy, xy, args.min_dist_m):
                    meta["min_dist_skips"] += 1
                    rem = 1.0 / args.rate - (time.time() - t0)
                    if rem > 0:
                        time.sleep(rem)
                    continue
                with conn.io_lock:
                    data = cam.poll()
                sample, audit = prepare_annotation_sample(
                    data.get("colour"), data.get("annotation"), width=W, height=H,
                    palette=palette)

                np.savez_compressed(
                    out_dir / f"frame_{frame_i:05d}.npz", **sample)
                meta["frames"].append({
                    "i": frame_i, "seg": seg,
                    "road_id": _road_id_at(roadnet, xy),
                    "pos": [round(float(v), 2) for v in st.pos],
                    "heading": round(float(st.heading), 4),
                    "t_wall": round(float(time.time()), 3),
                    **audit,
                })
                last_xy = xy
                line_px_total += audit["line_pixels"]
                frame_i += 1
                saved += 1
                last_saved = attempts

                if (frame_i) % 25 == 0 or frame_i == total:
                    print(f"[collect] {frame_i}/{total}  段 {seg + 1}/{segments}  "
                          f"标线px/帧={line_px_total / max(1, frame_i):.0f}")

                rem = 1.0 / args.rate - (time.time() - t0)
                if rem > 0:
                    time.sleep(rem)
                if frame_i >= total:
                    break
            meta["segment_attempts"].append(
                {"seg": seg, "saved": saved, "attempts": attempts})

    finally:
        try:
            with conn.io_lock:
                conn.vehicle.ai.set_mode("disabled")
        finally:
            try:
                with conn.io_lock:
                    cam.remove()
            finally:
                try:
                    conn.close()
                finally:
                    (out_dir / "meta.json").write_text(
                        json.dumps(meta, ensure_ascii=False, indent=1),
                        encoding="utf-8")

    print(f"[collect] 完成: {frame_i} 帧 / {segments} 段 -> {out_dir}")
    print(f"[collect] 标线像素总量 {line_px_total} "
          f"({line_px_total / max(1, frame_i):.0f}/帧)")


if __name__ == "__main__":
    main()