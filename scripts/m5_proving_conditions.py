# -*- coding: utf-8 -*-
"""试车场静止条件实验（T16_PROVING_GROUND_CONDITIONS_PREREG_20261105）。

固定 GridMap 无标线试车场（`proving_lane`、decal 双线、无铺装），只在
TOD×天气上变化。**静止采集**：不要求驾驶（试车场目前无可行驶参考），
只测放置阶段感知链路能否在恶劣环境下稳定给出双侧配对。

模式::

    .venv\\Scripts\\python.exe scripts/m5_proving_conditions.py --plan
    .venv\\Scripts\\python.exe scripts/m5_proving_conditions.py --run
    .venv\\Scripts\\python.exe scripts/m5_proving_conditions.py --score

§6.4 重核必须写新目录，保留旧证据（`--run` 会跳过已存在的格）::

    .venv\\Scripts\\python.exe scripts/m5_proving_conditions.py --run \\
        --out-dir logs/m5_seg/proving_conditions_recheck_20261112
    .venv\\Scripts\\python.exe scripts/m5_proving_conditions.py --score \\
        --out-dir logs/m5_seg/proving_conditions_recheck_20261112

纪束：产物只落 logs/；环境应用读回失败 → UNKNOWN（fail-closed）；
不降门、不改默认、不晋级模型。
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "logs" / "m5_seg" / "proving_conditions"
SCENE = ROOT / "logs" / "m5_seg" / "gridmap_scene.json"
MODEL = "logs/m5_seg/seg_model_v28_sslA/best.pt"

TODS = {"dawn": "06:30", "noon": "12:00", "dusk": "18:30", "night": "21:30"}
# clear = 引擎默认（不调预设）；rain/fog 用引擎库存名（见条件矩阵预注册）
WEATHERS = {"clear": None, "rain": "rainy", "fog": "foggy_morning"}

# 试车场诊断配置（预注册 §2）：非生产默认，必须逐格记录
PROVING_ENV = {
    "BEAMNG_CV_WHITE": "0",
    "BEAMNG_LINE_MERGE": "0",
    "BEAMNG_PAIR_WIDTH_NEAR": "1",
}

PASS_TRUE_RATE = 0.80       # 双侧配对真值率
PASS_CERT_BOTH = 0.80       # GT 左右线都命中
MIN_TICKS = 8               # 少于此 tick 数判 UNKNOWN
DEFAULT_CELL_TIMEOUT_S = 480.0  # 单格硬超时（防止引擎退出后探针挂死阻塞整批）
TOD_TOLERANCE_S = 60.0      # §6.4：请求时刻 vs 引擎读回容差
CLEAR_EXCLUDE_PRESETS = ("rainy", "foggy_morning")


def _cells():
    for tod_name, tod in TODS.items():
        for wx_name, preset in WEATHERS.items():
            yield tod_name, tod, wx_name, preset


def _cell_name(tod: str, wx: str) -> str:
    return f"gridmap_{tod}_{wx}"


def _out_dir(out_dir: Path | str | None) -> Path:
    """显式目录优先；None 用默认目录（重核写新目录以保留旧证据）。"""
    return OUT_DIR if out_dir is None else Path(out_dir)


def plan(out_dir: Path | str | None = None) -> int:
    target = _out_dir(out_dir)
    print(f"{'cell':28s} {'tod':6s} {'weather':8s} out")
    for tod_name, tod, wx_name, preset in _cells():
        name = _cell_name(tod_name, wx_name)
        print(f"{name:28s} {tod:6s} {wx_name:8s} {target / (name + '.json')}")
    print(f"共 {len(list(_cells()))} 格；配置 {PROVING_ENV}")
    return 0


def _run_env() -> dict:
    env = dict(os.environ)
    env.update(PROVING_ENV)
    return env


def _cell_cmd(tod: str, preset: str | None, out: Path) -> list[str]:
    cmd = [
        sys.executable, str(ROOT / "scripts" / "m5_pairing_probe.py"),
        "--map", "gridmap_v2", "--scene", str(SCENE),
        "--scene-type", "proving_lane",
        "--line-convention", "right_lane", "--edge-margin-m", "0.6",
        "--mat-white", "line_yellow_double",
        "--mat-yellow", "line_yellow_double",
        "--mat-pave", "m_road_asphalt_rough_01",
        "--mat-gravel", "m_dirt_road_gravels",
        "--model", MODEL,
        "--frames", "12", "--save-frames",
        # 预注册 §2：每格 12 tick、静止、无 goal。探针的 --no-goal 是
        # BooleanOptionalAction 且 default=True，显式传它反而把 no_goal
        # 设成 False（会生成 60m 目标并驶离），所以这里**不能传**；
        # 只给足 drive 秒数，让静止放置循环攒到 12 tick。
        "--drive-seconds", "12.0",
        "--tod", tod,
        "--out", str(out),
    ]
    if preset:
        cmd += ["--weather-preset", preset]
    return cmd


def _game_pids() -> set[int]:
    """引擎 PID 快照（用于超时后清理探针直接子进程之外的残留引擎）。"""
    try:
        from beamng_autopilot.experiments.collection import game_pids
        return {int(p) for p in game_pids()}
    except Exception:  # noqa: BLE001 — 清理是 best-effort，不能反过来阻断批跑
        return set()


def _kill_tree(pid: int) -> None:
    """杀一个进程及其全部子进程（Windows: taskkill /T；POSIX: killpg）。"""
    if os.name == "nt":
        try:
            # taskkill 的本地化输出是 GBK；不显式 decode 时在 UTF-8 模式下
            # 读取会抛 UnicodeDecodeError（2026-11-05 批跑实测，超时清理
            # 路径出现）。杀进程本身不受影响，但异常会盖住清理成功的日志。
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                           capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=30)
        except (OSError, subprocess.SubprocessError):
            pass
        return
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _kill_new_game_pids(before: set[int]) -> None:
    for pid in _game_pids() - before:
        _kill_tree(pid)


def _wait_engine_gone(timeout_s: float = 30.0) -> bool:
    """等上一格残留引擎退出（taskkill 返回是异步的，端口未释放会让下一格挂死）。"""
    deadline = time.time() + float(timeout_s)
    while time.time() < deadline:
        if not _game_pids():
            return True
        time.sleep(1.0)
    return not _game_pids()


def _run_cell_process(cmd: list[str], *, timeout_s: float, log_path: Path):
    """跑一格；超时/成功都清理本次新起的引擎，stdout/stderr 落文件。

    不能用 PIPE：BeamNG 会继承探针的 stdout 句柄，探针退出后管道仍被
    引擎握着，``communicate()`` 等 EOF 会一直挂到超时（2026-11-12 实测：
    报告 10:22 已写完，runner 仍卡在 read）。超时只杀直接子进程也不够，
    探针拉起的 drive/BeamNG 会继续占 RPC 端口（2026-11-05 实测）。
    """
    pids_before = _game_pids()
    extra: dict = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
                   if os.name == "nt" else {"start_new_session": True})
    timed_out = False
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            env=_run_env(), **extra)
        try:
            proc.wait(timeout=float(timeout_s))
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(proc.pid)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if timed_out:
            log.write(f"\n--- timeout ({float(timeout_s):.1f}s) ---\n")
        rc = -9 if timed_out else proc.returncode
    # attach 模式下 drive 不拥有引擎（probe 的 finally 明确不杀），所以
    # 编排侧必须在每格结束后清掉本次新起的引擎，避免下一格撞端口。
    _kill_new_game_pids(pids_before)
    return rc, "", "", timed_out


def run(preset_filter: str | None = None, *,
        cell_timeout_s: float = DEFAULT_CELL_TIMEOUT_S,
        out_dir: Path | str | None = None) -> int:
    target = _out_dir(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    rows = []
    for tod_name, tod, wx_name, preset in _cells():
        if preset_filter and wx_name != preset_filter:
            continue
        out = target / (_cell_name(tod_name, wx_name) + ".json")
        if out.exists():
            print(f"[skip] {out.name} 已存在")
            continue
        print(f"[run] {out.name} tod={tod} weather={preset or '-'}", flush=True)
        if not _wait_engine_gone():
            print(f"[warn] {out.name}: 上一格引擎未在 30s 内退出，仍尝试启动")
        # 注意：探针自己会写 <out>.run.log（内含 drive 的 environment 读回）；
        # runner 的 stdout/stderr 另存 .probe.log，不能覆盖 run.log。
        rc, _stdout, _stderr, timed_out = _run_cell_process(
            _cell_cmd(tod, preset, out), timeout_s=float(cell_timeout_s),
            log_path=target / (out.stem + ".probe.log"))
        row = {"cell": out.stem, "rc": rc, "out": str(out)}
        if timed_out:
            row["timeout"] = True
        rows.append(row)
    print(json.dumps(rows, ensure_ascii=False, indent=1))
    return 0


def _tod_seconds(value):
    """'HH:MM[:SS]' -> 秒；非法/缺失 -> None（不猜）。"""
    parts = value.strip().split(":") if isinstance(value, str) else []
    if len(parts) not in (2, 3) or any(not p.isdigit() for p in parts):
        return None
    h, m = int(parts[0]), int(parts[1])
    s = int(parts[2]) if len(parts) == 3 else 0
    if not (0 <= h < 24 and 0 <= m < 60 and 0 <= s < 60):
        return None
    return h * 3600 + m * 60 + s


def _tod_matches(requested, observed) -> bool | None:
    """请求时刻 vs 读回（容差 TOD_TOLERANCE_S）；缺任一侧 -> None。"""
    a, b = _tod_seconds(requested), _tod_seconds(observed)
    if a is None or b is None:
        return None
    diff = abs(a - b)
    return min(diff, 86400 - diff) <= TOD_TOLERANCE_S


def _weather_matches(requested, observed, checked) -> bool | None:
    """天气读回：rain/fog 必须等于请求；clear 允许引擎返回 nil（无预设）。

    ``checked`` 表示引擎查询本身成功；nil 只有在 checked 时才算 clear 证据，
    查询失败不能伪装成 clear（§6.4 fail-closed）。
    """
    if not checked:
        return None
    if requested is None:
        return observed is None or observed not in CLEAR_EXCLUDE_PRESETS
    return observed == requested


def _env_applied(log_path: Path) -> dict:
    """从 run.log 读请求与引擎读回（§6.4 fail-closed 依据）。"""
    info = {"tod_requested": None, "tod_after": None,
            "weather_requested": None, "weather_after": None,
            "weather_readback_ok": False,
            "tod_matches": None, "weather_matches": None,
            "applied_line": None}
    if not log_path.exists():
        return info
    for line in log_path.read_text(encoding="utf-8",
                                   errors="replace").splitlines():
        if "environment ->" not in line:
            continue
        info["applied_line"] = line.strip()
        for part in line.split():
            key, _, val = part.partition("=")
            if key == "tod" and val not in ("", "-"):
                info["tod_requested"] = val
            elif key == "applied_tod" and val not in ("", "?", "-"):
                info["tod_after"] = val
            elif key == "weather" and val not in ("", "-"):
                info["weather_requested"] = val
            elif key == "weather_after" and val not in (
                    "", "?", "-", "nil"):
                info["weather_after"] = val
            elif key == "weather_readback_ok":
                info["weather_readback_ok"] = val == "1"
    info["tod_matches"] = _tod_matches(info["tod_requested"],
                                       info["tod_after"])
    info["weather_matches"] = _weather_matches(
        info["weather_requested"], info["weather_after"],
        info["weather_readback_ok"])
    return info


def _env_reasons(env: dict) -> list[str]:
    """环境证据不成立的原因；空列表 = 请求与读回都对上。"""
    reasons = []
    if env["tod_requested"] is None:
        reasons.append("tod_request_missing")
    elif not env["tod_after"]:
        reasons.append("environment_readback_missing")
    elif env["tod_matches"] is not True:
        reasons.append("tod_readback_mismatch")
    if not env["weather_readback_ok"]:
        reasons.append("weather_readback_missing")
    elif env["weather_matches"] is not True:
        reasons.append("weather_readback_mismatch")
    return reasons


def _metric_status(ticks: int, true_rate: float,
                   cert_both: float) -> tuple[str, list[str]]:
    if ticks < MIN_TICKS:
        return "UNKNOWN", [f"ticks={ticks}<{MIN_TICKS}"]
    if true_rate < PASS_TRUE_RATE:
        return "FAIL", [f"true_rate={true_rate:.3f}<{PASS_TRUE_RATE}"]
    if cert_both < PASS_CERT_BOTH:
        return "FAIL", [f"cert_both={cert_both:.3f}<{PASS_CERT_BOTH}"]
    return "PASS", []


def _score_cell(report: dict, log_path: Path) -> dict:
    s = report.get("summary") or {}
    ticks = int(s.get("ticks") or 0)
    true_n = int(s.get("true_pairs") or 0)
    phantom = int(s.get("phantom_pairs") or 0)
    amb = int(s.get("ambiguous_pairs") or 0)
    cert = (s.get("cert_line_recall") or {})
    cert_both = float(cert.get("both_hit_rate") or 0.0)
    true_rate = (true_n / ticks) if ticks else 0.0
    env = _env_applied(log_path)
    env_reasons = _env_reasons(env)
    if env_reasons:
        status, reasons = "UNKNOWN", env_reasons
    else:
        status, reasons = _metric_status(ticks, true_rate, cert_both)
    return {
        "ticks": ticks, "true_pairs": true_n, "phantom_pairs": phantom,
        "ambiguous_pairs": amb, "true_rate": round(true_rate, 4),
        "cert_both": round(cert_both, 4),
        "modes": s.get("modes"), "cert": cert,
        "tod_requested": env["tod_requested"], "tod_after": env["tod_after"],
        "tod_matches": env["tod_matches"],
        "weather_requested": env["weather_requested"],
        "weather_after": env["weather_after"],
        "weather_readback_ok": env["weather_readback_ok"],
        "weather_matches": env["weather_matches"],
        "status": status, "reasons": reasons,
    }


def score(out_dir: Path | str | None = None) -> int:
    target = _out_dir(out_dir)
    table = {}
    for tod_name, _tod, wx_name, _preset in _cells():
        name = _cell_name(tod_name, wx_name)
        rep_path = target / (name + ".json")
        if not rep_path.exists():
            table[name] = {"status": "UNKNOWN", "reasons": ["no_report"]}
            continue
        try:
            report = json.loads(rep_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            table[name] = {"status": "UNKNOWN",
                           "reasons": [f"bad_report:{exc}"]}
            continue
        table[name] = _score_cell(report, target / (name + ".run.log"))
    counts: dict[str, int] = {}
    for v in table.values():
        counts[v["status"]] = counts.get(v["status"], 0) + 1
    summary = {"schema": "proving_conditions_v1", "cells": table,
               "counts": counts, "env": PROVING_ENV,
               "gates": {"true_rate": PASS_TRUE_RATE,
                         "cert_both": PASS_CERT_BOTH,
                         "min_ticks": MIN_TICKS}}
    (target / "conditions_table.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, row in table.items():
        print(f"{name:32s} {row['status']:8s} {row.get('reasons')}")
    print("counts", counts, "->", target / "conditions_table.json")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--score", action="store_true")
    ap.add_argument("--weather", choices=tuple(WEATHERS), default=None,
                    help="只跑某一档天气（省略=全部 12 格）")
    ap.add_argument("--cell-timeout-s", type=float,
                    default=DEFAULT_CELL_TIMEOUT_S,
                    help="单格硬超时秒数（默认 480s）")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="产物目录（默认 logs/m5_seg/proving_conditions；"
                         "§6.4 重核写新目录以保留旧证据）")
    args = ap.parse_args()
    if args.plan:
        return plan(args.out_dir)
    if args.run:
        return run(args.weather, cell_timeout_s=args.cell_timeout_s,
                   out_dir=args.out_dir)
    return score(args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
