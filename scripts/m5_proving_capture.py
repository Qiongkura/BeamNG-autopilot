# -*- coding: utf-8 -*-
"""试车场低照度/雨天采集扩池（T16_PROVING_CAPTURE_PREREG_20261105）。

模式::

    python scripts/m5_proving_capture.py --plan
    python scripts/m5_proving_capture.py --build-sites
    python scripts/m5_proving_capture.py --capture --site S1 --cell noon_rain

采集通过既有 ``m5_pairing_probe.py``（场景模式 + ``--save-frames``）完成：
RGB 帧、位姿、相机模型逐 tick 落盘；环境读回与探针汇总一起写进
``capture.json``。本脚本不生成标签（导出/门禁见预注册 §3.3，pilot 下一步）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SITES_DIR = ROOT / "logs" / "m5_seg" / "proving_sites"
CAP_DIR = ROOT / "logs" / "m5_seg" / "proving_capture"
MODEL = "logs/m5_seg/seg_model_v28_sslA/best.pt"

#: 评测试车场 (500,500) 不参与采集；S1-S3 训练，P 留出（预注册 §2.1）
SITES = {
    "S1": {"mid": [300.0, 700.0, 100.0], "dir": [0.0, 1.0, 0.0],
           "edge_margin_m": 0.8, "split": "train"},
    "S2": {"mid": [700.0, 300.0, 100.0], "dir": [1.0, 0.0, 0.0],
           "edge_margin_m": 1.0, "split": "train"},
    # S3 方向 2026-11-08 修正：原 dir=[0,-1,0] 恰好沿 (500,900) 处的
    # 3.0m 土丘坡向（实测 +y/-y span=3.000m），坡道帧俯视几何退化
    # （残差 0.8-2.6m）、平地帧可见跨度不足（span 5-8m vs 门 10m），
    # 12 格 324 帧全废。同位置 +x/-x 方向实测 span=0.000m（36m 走廊
    # 10/10 采样点全平、z 恒 100.00），故只改方向、不动位置。
    "S3": {"mid": [500.0, 900.0, 100.0], "dir": [1.0, 0.0, 0.0],
           "edge_margin_m": 1.2, "split": "train"},
    "P": {"mid": [600.0, 800.0, 100.0], "dir": [0.0, 1.0, 0.0],
          "edge_margin_m": 0.6, "split": "holdout"},
    # ── v2 扩量站点（预注册修订 T16_PROVING_CAPTURE_PREREG_V2_20261108）──
    # 12 格矩阵实测物理上限 236 帧（12 fog 格 + 8 非 noon rain 格全 0），
    # 要突破只能加站点。以下 6 站全部选在**实测平地**（m5_terrain_probe.py
    # 网格 cast ray 143 点，x 300-900 / y 600-1100，这 6 点 span=0.000m），
    # 且逐点核实：
    #   - 距评测试车场 (500,500) >= 250m（最小 S9 602m）
    #   - 距已有采集站 >= 100m（最小 S7 206m）
    #   - 新站两两 >= 100m（最小 111.8m，S4/S8）
    #   - 方向覆盖 +x/-x/+y/-y 四种，edge_margin 0.8-1.2 轮转
    # 已排除候选：(550,750) 距 S1 仅 71m；(350,1000)/(450,800) 互距 70.7m。
    "S4": {"mid": [450.0, 1100.0, 100.0], "dir": [1.0, 0.0, 0.0],
           "edge_margin_m": 0.8, "split": "train"},
    "S5": {"mid": [600.0, 1100.0, 100.0], "dir": [0.0, 1.0, 0.0],
           "edge_margin_m": 1.0, "split": "train"},
    "S6": {"mid": [750.0, 1100.0, 100.0], "dir": [1.0, 0.0, 0.0],
           "edge_margin_m": 1.2, "split": "train"},
    "S7": {"mid": [300.0, 1100.0, 100.0], "dir": [0.0, -1.0, 0.0],
           "edge_margin_m": 0.8, "split": "train"},
    "S8": {"mid": [850.0, 1000.0, 100.0], "dir": [0.0, 1.0, 0.0],
           "edge_margin_m": 1.0, "split": "train"},
    "S9": {"mid": [900.0, 1100.0, 100.0], "dir": [1.0, 0.0, 0.0],
           "edge_margin_m": 1.2, "split": "train"},
}

TODS = {"dawn": "06:30", "noon": "12:00", "dusk": "18:30", "night": "21:30"}
WEATHERS = {"clear": None, "rain": "rainy", "fog": "foggy_morning"}

# 采集总开关（kill-switch）：门禁闭环已由 attempt 编排强制（环境读回核对、
# 帧清单核对、按记录 PID 清理引擎、独占清单与隔离目录）。出问题时拨回
# False 即整体停批，不影响既有证据。
_CAPTURE_ENABLED = True

PROVING_ENV = {
    "BEAMNG_CV_WHITE": "0",
    "BEAMNG_LINE_MERGE": "0",
    "BEAMNG_PAIR_WIDTH_NEAR": "1",
}


def cells() -> list[str]:
    return [f"{t}_{w}" for t in TODS for w in WEATHERS]

#: P 留出站只采预注册 §2.1 的 4 格
P_CELLS = ("noon_clear", "noon_rain", "dusk_clear", "night_clear")

#: v2 扩量只采**实测有产出**的 5 格（预注册修订 §1.2）。
#: 移除 4 个 fog（0 产出，物理不可用）与 3 个非 noon rain（0 产出，
#: 雨滴橙色噪点碎片化）。已有数据保留在 pool 里作为负证据，不删除。
CELLS_V2 = ("noon_clear", "noon_rain", "dawn_clear",
            "night_clear", "dusk_clear")

#: v2 新增的训练站点（预注册修订 §1.1）。这些站只采 ``CELLS_V2``。
V2_SITES = ("S4", "S5", "S6", "S7", "S8", "S9")

CELLS_PER_SITE = 12

#: 贴花线由 m5_controlled_scenes 沿 dir 生成 50m（LINE_NODE_SPAN_M）。
#: site JSON 没有 nodes，显式写 length_m，strict 参考线才能按实际道路末端
#: 裁剪（TRANSITION_20261107 §6.3 的 node-less 边界）。
PROVING_LANE_LENGTH_M = 50.0


def site_doc(site: str) -> dict:
    """站点 -> 探针可读的场景 JSON（right_lane 由 CLI 约定给定）。"""
    s = SITES[site]
    return {
        "asset": {"map": "gridmap_v2"},
        "scene_type": "proving_lane",
        "scene": {
            "station_m": 0.0,
            "road_id": f"proving_{site}",
            "mid": [float(x) for x in s["mid"]],
            "dir": [float(x) for x in s["dir"]],
            "half_width_m": 3.5,
            "length_m": PROVING_LANE_LENGTH_M,
            "slope_pct": 0.0,
            "curve_deg": 0.0,
            "lines": [{"role": "left", "nodes": []},
                      {"role": "right", "nodes": []}],
        },
        "capture": {"site": site, "split": s["split"],
                    "edge_margin_m": float(s["edge_margin_m"])},
    }


def build_sites() -> int:
    SITES_DIR.mkdir(parents=True, exist_ok=True)
    for name in SITES:
        p = SITES_DIR / f"{name}.json"
        p.write_text(json.dumps(site_doc(name), ensure_ascii=False, indent=1),
                     encoding="utf-8")
        print(f"[site] {p}")
    return 0


def cell_args(cell: str) -> tuple[str, str | None]:
    """``dawn_rain`` -> ("06:30", "rainy")；未知格 ValueError。"""
    tod, _, wx = str(cell).partition("_")
    if tod not in TODS or wx not in WEATHERS:
        raise ValueError(f"未知条件格 {cell!r}（可选 {cells()}）")
    return TODS[tod], WEATHERS[wx]


def capture_cmd(site: str, cell: str, out: Path, *, frames: int) -> list[str]:
    tod, preset = cell_args(cell)
    scene = SITES_DIR / f"{site}.json"
    if not scene.is_file():
        raise FileNotFoundError(f"缺站点场景 {scene}（先跑 --build-sites）")
    cmd = [
        sys.executable, str(ROOT / "scripts" / "m5_pairing_probe.py"),
        "--map", "gridmap_v2", "--scene", str(scene),
        "--scene-type", "proving_lane",
        "--line-convention", "right_lane",
        "--edge-margin-m", str(float(SITES[site]["edge_margin_m"])),
        "--mat-white", "line_yellow_double",
        "--mat-yellow", "line_yellow_double",
        "--mat-pave", "m_road_asphalt_rough_01",
        "--mat-gravel", "m_dirt_road_gravels",
        "--model", MODEL,
        "--frames", str(int(frames)), "--save-frames",
        # 运动学步进采集：沿站点中心线逐站传送取帧，不跑 FSD 驾驶。
        # 原 FSD 采集在低照度下永远出不了放置阶段（2026-11-06 实测：
        # S1 四格 1848 帧、位移 <=0.0007 m、独立位姿 1 个），已废弃。
        "--kinematic-capture",
        "--kinematic-step-m", "1.0",
        "--kinematic-span-m", "30.0",
        "--kinematic-lateral-jitter", "0.25",
        "--kinematic-yaw-jitter", "2.0",
        "--kinematic-settle-s", "0.6",
        "--tod", tod,
        "--out", str(out),
    ]
    if preset:
        cmd += ["--weather-preset", preset]
    return cmd


def _run_env() -> dict:
    env = dict(os.environ)
    env.update(PROVING_ENV)
    return env


def _env_evidence(run_log: Path) -> dict:
    """采集的 drive 日志里的环境读回（applied_tod / weather）。"""
    info = {"tod_after": None, "weather": None, "line": None}
    if not run_log.exists():
        return info
    for line in run_log.read_text(encoding="utf-8",
                                   errors="replace").splitlines():
        if "environment ->" in line:
            info["line"] = line.strip()
            for part in line.split():
                if part.startswith("applied_tod="):
                    v = part.split("=", 1)[1]
                    info["tod_after"] = None if v in ("", "?") else v
                elif part.startswith("weather="):
                    info["weather"] = part.split("=", 1)[1] or None
    return info


def assess_capture_result(*, returncode, timed_out, frame_count, environment,
                          ownership_verified, minimum_frames=20):
    """Classify one attempt without performing IO or authorising capture.

    Missing, malformed or non-boolean evidence is UNKNOWN, not success.
    ``weather_matches`` must come from an independent readback, never from
    echoing the requested weather. This helper does not establish ownership
    or certify frame provenance; those require separate evidence.
    """
    reasons = []
    if type(minimum_frames) is not int or minimum_frames < 20:
        # Preregistered minimum is 20: invalid or lowered thresholds cannot
        # make an incomplete attempt appear evidence-ready.
        reasons.append("invalid_minimum_frames")
        minimum_frames = 20
    if timed_out is not False:
        reasons.append("timeout_or_unknown")
    if type(returncode) is not int or returncode != 0:
        reasons.append("subprocess_failed_or_unknown")
    if type(frame_count) is not int or frame_count < minimum_frames:
        reasons.append("insufficient_or_unknown_frames")
    if ownership_verified is not True:
        reasons.append("ownership_unverified")
    env = environment if isinstance(environment, dict) else {}
    if env.get("tod_matches") is not True:
        reasons.append("tod_mismatch_or_unknown")
    if env.get("weather_matches") is not True:
        reasons.append("weather_mismatch_or_unknown")
    # Even matching environment and a successful process do not by themselves
    # prove actual frame identity, sensor freshness or training qualification.
    return {"status": "INCOMPLETE" if reasons else "EVIDENCE_READY",
            "reasons": reasons, "training_qualified": False}


def create_attempt_dir(parent: Path) -> Path:
    """Create a unique attempt directory under an existing parent.

    Never reuses, moves or deletes prior attempts. This only allocates a
    directory; it does not establish process ownership, run identity or
    permission to start a game. Caller must separately persist a manifest.
    """
    parent = Path(parent)
    if not parent.is_dir() or parent.is_symlink():
        raise ValueError("attempt parent must be an existing non-symlink directory")
    return Path(tempfile.mkdtemp(prefix="attempt_", dir=str(parent)))


def write_attempt_manifest(attempt_dir: Path, manifest: dict) -> Path:
    """Exclusively write one manifest, never replace existing evidence.

    Exclusive create prevents accidental overwrite; it does not promise an
    atomic publish under crash or disk failure. A partial file is an invalid
    attempt and requires explicit review, never automatic reuse.
    """
    directory = Path(attempt_dir)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("attempt directory must be an existing non-symlink directory")
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a dict")
    payload = json.dumps(manifest, ensure_ascii=False, sort_keys=True,
                         allow_nan=False, indent=2) + "\n"
    path = directory / "attempt_manifest.json"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return path


def verify_frame_manifest(frame_dir: Path, entries: list[dict]) -> dict:
    """只读验证声明的帧文件；这不是新鲜度或采集所有权证明。

    清单必须非空、文件名唯一且是目录内的普通 npz 文件，所有 SHA-256
    必须与文件内容一致。额外或缺失文件均失败，避免旧帧混入本次统计。
    不解压或加载不可信的 pickle，也不写任何产物。
    """
    root = Path(frame_dir).resolve()
    errors = []
    declared = set()
    declared_folded = set()
    if not root.is_dir() or not isinstance(entries, list) or not entries:
        return {"valid": False, "errors": ["missing_directory_or_entries"]}
    for entry in entries:
        if not isinstance(entry, dict):
            errors.append("invalid_entry")
            continue
        name, digest = entry.get("file"), entry.get("sha256")
        if (not isinstance(name, str) or not name or Path(name).name != name
                or "/" in name or "\\" in name or ":" in name
                or not name.lower().endswith(".npz")):
            errors.append("invalid_filename")
            continue
        if name.casefold() in declared_folded:
            errors.append(f"duplicate:{name}")
            continue
        declared.add(name)
        declared_folded.add(name.casefold())
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            errors.append(f"invalid_digest:{name}")
            continue
        path = root / name
        try:
            if path.is_symlink() or not path.is_file() or path.resolve().parent != root:
                errors.append(f"missing_or_unsafe:{name}")
                continue
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(chunk)
            if h.hexdigest() != digest:
                errors.append(f"digest_mismatch:{name}")
        except OSError:
            errors.append(f"unreadable:{name}")
    actual = {p.name for p in root.glob("*.npz")}
    for name in sorted(actual - declared):
        errors.append(f"unlisted:{name}")
    for name in sorted(declared - actual):
        errors.append(f"missing:{name}")
    return {"valid": not errors, "errors": errors,
            "declared_count": len(declared), "actual_count": len(actual)}


def _game_pids() -> set[int] | None:
    """游戏进程集合；探测失败返回 None，绝不伪装成空集合。"""
    try:
        from beamng_autopilot.experiments.collection import game_pids
        result = game_pids()
        return None if result is None else {int(p) for p in result}
    except (OSError, RuntimeError, ValueError, TypeError, ImportError):
        return None


def _kill_games() -> None:
    """Never kill by image name: ownership of those processes is unknown."""
    raise RuntimeError("BLOCKED: 无法证明游戏进程归属，拒绝清理")


def _kill_pid_tree(pid: int) -> bool:
    """按**记录归属**的 PID 清理进程树（探针报告的引擎 PID）。

    与按映像名清理的本质区别：该 PID 是我们自己的子进程（探针写入
    probe.json 的 engine_pid）——归属链条完整。GBK 输出必须
    errors="replace"（§7）。清理失败返回 False，调用方据此判
    ownership_unverified。
    """
    try:
        proc = subprocess.run(
            ["taskkill", "/PID", str(int(pid)), "/T", "/F"],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=60)
        # rc=128 是 taskkill 的 "process not found"：目标已经不在了，
        # 清理目的已达成。把它当失败会让"刚杀掉、枚举时还看得见"的引擎
        # 在紧跟的 diff 清扫里被判失败（S7/dawn_clear 实测：记录 PID
        # 38676 清理 rc=0，但清扫阶段同一 PID 已消失 → rc=128 →
        # sweep_ok=False → ownership_unverified → 整格作废）。
        return proc.returncode in (0, 128)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"[capture] pid-tree cleanup failed: {type(exc).__name__}: {exc}",
              flush=True)
        return False


def _engine_diff_cleanup(pre_pids: set[int] | None) -> bool:
    """清理 attempt 期间**新出现**的引擎进程（差分归属）。

    attempt 前引擎集合为空（wait_engine_gone 保证），期间出现的任何
    BeamNG 进程都属于本次尝试——按记录 PID 逐个清理。探测未知（None）
    时返回 False，不猜测。
    """
    cur = _game_pids()
    if cur is None:
        return False
    new = {p for p in cur if p not in (pre_pids or set())}
    ok = True
    for pid in sorted(new):
        ok = _kill_pid_tree(pid) and ok
    return ok


def _write_attempt_result(attempt_dir: Path, result: dict) -> Path:
    """独占写尝试结果（与启动清单不同名，互不覆盖）。"""
    directory = Path(attempt_dir)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("attempt directory must be an existing non-symlink directory")
    payload = json.dumps(result, ensure_ascii=False, sort_keys=True,
                         allow_nan=False, indent=2) + "\n"
    path = directory / "attempt_result.json"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return path


def wait_engine_gone(timeout_s: float = 30.0) -> bool:
    """只有明确读到空集合才返回 True；未知或超时返回 False。

    2026-11-10 修正：枚举偶发返回 ``None``（PowerShell ``Get-Process``
    抖动）时旧实现**立即**判 False。一次瞬时未知就足以让后续每格的
    预检全部拒绝（S7/dawn_clear 之后 10 格连锁 "engine state unknown"，
    331/540 帧的批次就这么断的）。改为在超时窗口内重试：安全性不变——
    仍然只认**明确读到**的空集合，绝不把 ``None`` 当空；只是不再把
    一次瞬时未知当终局。
    """
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        pids = _game_pids()
        if pids is not None and not pids:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))


def _recorded_leaked_engines() -> set[int] | None:
    """从历史 attempt 记录里取出**已知未清干净**的引擎 PID。

    归属链：该 PID 由我们自己的探针写入 ``attempt_result.json``，且当时
    明确记录了 ``engine_gone: false``。这不是按映像名猜测——记录本身
    就是归属证据。读取失败返回 ``None``（不确定就不动）。
    """
    recorded: set[int] = set()
    try:
        attempts = sorted(CAP_DIR.glob("*/**/attempt_*/attempt_result.json"))
        for path in attempts:
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            pid = rec.get("engine_pid")
            if pid is None or rec.get("engine_gone") is not False:
                continue
            try:
                recorded.add(int(pid))
            except (TypeError, ValueError):
                continue
    except OSError:
        return None
    return recorded


def reclaim_recorded_engines(*, settle_s: float = 20.0) -> bool:
    """清理有归属记录的残留引擎；返回"此刻引擎是否确定已空"。

    只杀 ``_recorded_leaked_engines()`` 里出现、且当前**仍然存活**的 PID。
    按映像名盲杀依旧禁止（``_kill_games`` 保持 BLOCKED）。
    """
    live = _game_pids()
    if live is None:
        return False
    if not live:
        return True
    recorded = _recorded_leaked_engines()
    if recorded is None:
        return False
    targets = sorted(live & recorded)
    for pid in targets:
        print(f"[reclaim] killing recorded leaked engine pid={pid}", flush=True)
        _kill_pid_tree(pid)
    if not targets:
        return False
    return wait_engine_gone(settle_s)


def _engine_ready() -> bool:
    """此刻引擎状态是否**可证明**为空。

    未知/占用时先尝试清理有归属记录的残留，清理后必须重新证明为空。
    两次判定都走 ``wait_engine_gone``，不拿别的证据抵充。
    """
    if wait_engine_gone():
        return True
    if not reclaim_recorded_engines():
        return False
    return wait_engine_gone()


def run_probe_attempt(cmd: list[str], log_path: Path,
                      *, timeout_s: float = 1200) -> tuple[int, bool]:
    """跑探针并把 stdout/stderr 直接落文件，返回 (returncode, timed_out)。

    绝不走管道：引擎进程会继承探针的 stdout/stderr 句柄，而管道模式下
    编排侧在超时后还会无超时地二次 drain 等 EOF——引擎不退出就永远等
    不到（2026-11-07 实测：探针 22:17 已写完报告，编排器 22:53 仍卡在
    二次 drain）。落文件后引擎继承与否都不影响返回；超时按探针进程树
    强杀（含它启动的引擎，超时态不留孤儿）。
    """
    timed_out = False
    rc = -1
    with open(log_path, "w", encoding="utf-8", errors="replace") as log_f:
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=log_f,
            stderr=subprocess.STDOUT, env=_run_env())
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True, text=True,
                encoding="utf-8", errors="replace")
            try:
                rc = proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                rc = -9
    if timed_out:
        with open(log_path, "a", encoding="utf-8", errors="replace") as log_f:
            log_f.write(f"\n--- timeout ({timeout_s:.0f}s) ---\n")
    return rc, timed_out


def capture(site: str, cell: str, *, frames: int = 60,
            reclaim: bool = False) -> int:
    """按 attempt 流程采集一格（§6.2 门 1/2/4 闭环）。

    每次尝试独立目录（隔离残留帧）、独占清单（不覆盖任何历史证据）、
    引擎按记录 PID 清理（归属链完整）、帧清单与磁盘核对、环境读回核对
    （tod + 引擎侧天气）。EVIDENCE_READY 才写格级 summary。
    """
    if not _CAPTURE_ENABLED:
        raise RuntimeError("BLOCKED: 采集门禁未启用")
    if site not in SITES:
        raise SystemExit(f"未知站点 {site!r}（可选 {sorted(SITES)}）")
    tod, preset = cell_args(cell)
    cell_dir = CAP_DIR / site / cell
    legacy_summary = cell_dir / "capture.json"
    if legacy_summary.exists() and not reclaim:
        # 只有 status=ok 的历史证据默认受保护；INCOMPLETE 的格本来就是要
        # 重试的（2026-11-10 实测：run_site 判定 dawn_clear 需重试，到了
        # 这里却被"存在 capture.json"一刀切挡住，永远无法自愈）。
        # 重试仍写新 attempt 目录；summary 只在 EVIDENCE_READY 时更新。
        try:
            prior = json.loads(legacy_summary.read_text(
                encoding="utf-8")).get("status")
        except (OSError, ValueError):
            prior = None
        if prior == "ok":
            print(f"[audit] {site}/{cell}: 存在 status=ok 的 capture.json，"
                  "默认跳过（--reclaim 显式重采，历史证据保留）", flush=True)
            return 1
        print(f"[retry] {site}/{cell}: 历史 status={prior!r}，"
              "开新 attempt 重试（旧证据保留）", flush=True)
    # 差分归属基线：此刻引擎集合必须为空（wait_engine_gone 已由调用侧保证；
    # 单格 CLI 途径这里再查一次，未知/残留直接拒绝，不建立含糊基线）
    if not _engine_ready():
        print("[FAIL] engine state unknown before attempt; refusing", flush=True)
        return 1
    pre_pids = _game_pids()
    if pre_pids is None:
        print("[FAIL] engine enumeration unknown before attempt; refusing",
              flush=True)
        return 1
    cell_dir.mkdir(parents=True, exist_ok=True)
    attempt = create_attempt_dir(cell_dir)
    write_attempt_manifest(attempt, {
        "schema": "proving_attempt_v1",
        "site": site, "cell": cell, "tod": tod,
        "weather_preset": preset,
        "split": SITES[site]["split"],
        "edge_margin_m": float(SITES[site]["edge_margin_m"]),
        "requested_frames": int(frames),
        "reclaim": bool(reclaim),
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                        time.gmtime()),
    })
    out = attempt / "probe.json"
    print(f"[capture] site={site} cell={cell} tod={tod} "
          f"weather={preset or '-'} frames={frames} attempt={attempt.name}",
          flush=True)
    # 探针输出落文件（run_probe_attempt）：引擎继承句柄不会卡住编排侧；
    # 超时按进程树强杀。
    rc, timed_out = run_probe_attempt(
        capture_cmd(site, cell, out, frames=frames), attempt / "probe.log")

    report = {}
    if out.exists():
        try:
            report = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report = {}
    engine_pid = report.get("engine_pid")

    # §6.2-1/3：帧清单与磁盘核对（声明缺失/多余/哈希不符都算 INVALID）
    kin = report.get("kinematic") or {}
    declared = kin.get("files") or []
    frames_dir = out.with_suffix(".frames")
    fver = verify_frame_manifest(frames_dir, declared)
    frame_count = int(fver.get("declared_count") or 0) if fver["valid"] \
        else int(fver.get("actual_count") or 0)

    # 归属链：探针记录的引擎 PID → 清理；再差分清扫 attempt 期间新出现的
    # 引擎进程（stub 早于 PID 记录的场景，如连接阶段挂起）
    cleanup_ok = None
    if engine_pid:
        cleanup_ok = _kill_pid_tree(int(engine_pid))
    sweep_ok = _engine_diff_cleanup(pre_pids)
    engine_gone = wait_engine_gone()
    ownership_verified = engine_gone is True and (
        cleanup_ok is True or sweep_ok is True)

    env = report.get("environment") or {}
    result = assess_capture_result(
        returncode=rc, timed_out=timed_out, frame_count=frame_count,
        environment=env, ownership_verified=ownership_verified,
        minimum_frames=20)
    if not fver["valid"]:
        result["reasons"].extend(f"frame_manifest:{e}"
                                 for e in fver["errors"][:8])
        result["status"] = "INCOMPLETE"

    _write_attempt_result(attempt, {
        "schema": "proving_attempt_result_v1",
        "status": result["status"],
        "reasons": result["reasons"],
        "probe": {"returncode": rc, "timed_out": timed_out},
        "environment": env,
        "frame_verification": {"valid": fver["valid"],
                               "declared": fver.get("declared_count") or 0,
                               "actual": fver.get("actual_count") or 0,
                               "errors": fver["errors"][:8]},
        "frame_count": frame_count,
        "engine_pid": engine_pid,
        "engine_cleanup_ok": cleanup_ok,
        "engine_sweep_ok": sweep_ok,
        "engine_gone": engine_gone,
        "ownership_verified": ownership_verified,
        "finished_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                         time.gmtime()),
    })

    # 格级 summary：EVIDENCE_READY 才更新（legacy 内容完整并入）；
    # INCOMPLETE 且无 legacy 时写指针 summary，绝不覆盖历史 ok 证据。
    new_summary = {
        "schema": "proving_capture_v2",
        "site": site, "cell": cell,
        # split 是预注册的**分区依据**（P=holdout，其余 train）。早期 summary
        # 只把它写进 attempt 清单，导出侧读不到 → pool manifest 里
        # split=null，池子无法按预注册分区。这里补写。
        "split": SITES[site]["split"],
        "status": ("ok" if result["status"] == "EVIDENCE_READY"
                   else "INCOMPLETE"),
        "attempt": attempt.name,
        "attempt_result": result,
        "tod": tod, "weather_preset": preset,
        "frames_saved": frame_count,
        "env": env,
        "probe_rc": rc,
    }
    if legacy_summary.exists():
        if result["status"] != "EVIDENCE_READY":
            print(f"[keep] {site}/{cell}: 尝试未过门，历史 capture.json 保留",
                  flush=True)
        else:
            new_summary["legacy"] = json.loads(
                legacy_summary.read_text(encoding="utf-8"))
            new_summary["superseded_legacy"] = True
            legacy_summary.write_text(
                json.dumps(new_summary, ensure_ascii=False, indent=1),
                encoding="utf-8")
            print(json.dumps({k: new_summary[k] for k in
                              ("site", "cell", "status", "frames_saved")},
                             ensure_ascii=False), flush=True)
    else:
        legacy_summary.write_text(
            json.dumps(new_summary, ensure_ascii=False, indent=1),
            encoding="utf-8")
        print(json.dumps({k: new_summary[k] for k in
                          ("site", "cell", "status", "frames_saved")},
                         ensure_ascii=False), flush=True)
    return 0 if result["status"] == "EVIDENCE_READY" else 1


def run_site(site: str, only: tuple[str, ...] | None = None,
             *, reclaim: bool = False) -> int:
    """顺序采一个站点的全部条件格（P 站默认只采 4 个留出格）。

    status=ok 的格默认跳过（历史证据不信任、不覆盖）；INCOMPLETE 或
    无 summary 的格自动重试（新 attempt 目录，§6.2-4 可恢复性）；
    ``reclaim=True`` 时 ok 格也重采（旧证据并入新 summary）。
    """
    if not _CAPTURE_ENABLED:
        raise RuntimeError("BLOCKED: 采集门禁未启用")
    if site not in SITES:
        raise SystemExit(f"未知站点 {site!r}（可选 {sorted(SITES)}）")
    todo = only or (P_CELLS if site == "P" else tuple(cells()))
    if only is None and site in V2_SITES:
        # v2 扩量站只采 5 个实测有产出的格（预注册修订 §1.2）；12 格里的
        # 4 fog + 3 非 noon rain 已知 0 产出，不再浪费采集时间。
        todo = CELLS_V2
    failed = False
    for cell in todo:
        summary = CAP_DIR / site / cell / "capture.json"
        if summary.exists() and not reclaim:
            status = None
            try:
                status = json.loads(summary.read_text(
                    encoding="utf-8")).get("status")
            except (OSError, ValueError):
                status = None
            if status == "ok":
                print(f"[audit] {site}/{cell}: status=ok 且未开 --reclaim，"
                      "跳过", flush=True)
                failed = True
                continue
            print(f"[retry] {site}/{cell}: status={status!r}，"
                  "开新 attempt 重试", flush=True)
        if not _engine_ready():
            # An unknown process state is not permission to attach or kill.
            print(f"[FAIL] {site}/{cell}: engine state unknown or busy", flush=True)
            failed = True
            break
        try:
            rc = capture(site, cell, reclaim=reclaim)
            if rc != 0:
                failed = True
                print(f"[FAIL] {site}/{cell}: capture returned {rc!r}", flush=True)
        except Exception as exc:  # noqa: BLE001 — preserve evidence and report
            failed = True
            print(f"[FAIL] {site}/{cell}: {type(exc).__name__}: {exc}",
                  flush=True)
        time.sleep(1.0)
    return 1 if failed else 0


def run_all(*, reclaim: bool = False) -> int:
    if not _CAPTURE_ENABLED:
        raise RuntimeError("BLOCKED: 采集门禁未启用")
    failed = False
    for site in ("S1", "S2", "S3", "P"):
        if run_site(site, reclaim=reclaim) != 0:
            failed = True
    return 1 if failed else 0


def plan() -> int:
    print(f"{'site':5s} {'split':8s} {'cell':12s} frames_dir")
    # Mirror ``run_all`` exactly: the v2 expansion sites (S4-S9) are captured
    # on demand with ``--run-site`` (5 cells each), not by the batch entry.
    # Keeping the old "all SITES x 12 cells" loop made --plan claim 120 cells
    # while --run-all captures 40 (2026-11-07 review, TRANSITION §3.4/§6.6).
    total = 0
    for name in ("S1", "S2", "S3", "P"):
        todo = P_CELLS if name == "P" else tuple(cells())
        for cell in todo:
            print(f"{name:5s} {SITES[name]['split']:8s} {cell:12s} "
                  f"{CAP_DIR / name / cell}")
            total += 1
    print(f"{total} cells; env={PROVING_ENV}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--build-sites", action="store_true")
    g.add_argument("--capture", action="store_true")
    g.add_argument("--run-site", action="store_true",
                   help="顺序采一个站点全部条件格（P 站只采 4 个留出格）")
    g.add_argument("--run-all", action="store_true",
                   help="S1/S2/S3 各 12 格 + P 4 格，共 40 格顺序采集")
    ap.add_argument("--site", choices=tuple(SITES), default=None)
    ap.add_argument("--cell", default=None, help="例如 dawn_rain")
    ap.add_argument("--frames", type=int, default=60,
                    help="探针分析 tick 数（约等于保存帧数；30 帧/格用 60）")
    ap.add_argument("--reclaim", action="store_true",
                    help="允许重采 status=ok 的格（旧证据并入新 summary）")
    args = ap.parse_args()
    if args.plan:
        return plan()
    if args.build_sites:
        return build_sites()
    if args.run_all:
        return run_all(reclaim=args.reclaim)
    if args.run_site:
        if not args.site:
            raise SystemExit("--run-site 需要 --site")
        return run_site(args.site, reclaim=args.reclaim)
    if not args.site or not args.cell:
        raise SystemExit("--capture 需要 --site 和 --cell")
    return capture(args.site, args.cell, frames=args.frames,
                   reclaim=args.reclaim)


if __name__ == "__main__":
    raise SystemExit(main())
