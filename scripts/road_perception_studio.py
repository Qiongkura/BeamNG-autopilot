"""CQ-RoadNet 虚实跨域道路标线识别本地交互式工作台（FastAPI + 现代化单页 Web UI）。

功能亮点（专为学术汇报演示与简历作品展示设计）：
1. 支持拖拽上传任意真实道路照片（手机抓拍、街景、竖屏/横屏、路口）或一键加载内置 BeamNG / RLMD / BDD100K 样例；
2. 实时并排对比旧版 ``Legacy SegUNet`` 与新版 ``CQ-RoadNet`` 的识别效果；
3. 展示四联科研诊断图（实例折线矢量化、7 类细粒度语义着色、铺装路面与路缘轮廓、不确定度与显式 UNKNOWN 掩码）；
4. 实时调节标线阈值、推理分辨率与 TTA 开关，查看每条标线实例的属性表与推理耗时分解。

启动方式：
  .venv\\Scripts\\python.exe scripts\\road_perception_studio.py --port 7866
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
import time
import cv2
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
import numpy as np
from pydantic import BaseModel
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beamng_autopilot.vision.segmentation import Segmenter
from road_perception import (
    RoadPerceptionConfig,
    RoadRecognizer,
    render_diagnostic_quad,
    render_perception_overlay,
)

DEFAULT_STAGE8_CKPT = (
    ROOT / "data" / "road_perception_models" / "stage8_realfull_s43" / "best.pt"
)
# V3c（预注册 §10.11）：五门 5/5，line 0.4868 / night 0.4926，首个在两道标线
# 门上都超过 Stage 8 的臂；comma 域外 symbol_frac 中位数 0.9406 -> 0.0。
# **它不是合规旗舰**：训练配额里含 real_rlmd=0.20，而 RLMD 没有权利人授权文书，
# 所以只作内部研究/演示，不做部署、不再分发权重。默认旗舰仍是 Stage 8。
DEFAULT_V3C_CKPT = (
    ROOT / "data" / "road_perception_models" / "cn_road_v3c_s43" / "best.pt"
)
# V4（预注册 §11.5/§11.7）：五门 5/5 + comma symbol_frac p50 0.0，且 RLMD 符号
# 子类大幅回升（arrow 0.0803 -> 0.2062、crosswalk 0.4343 -> 0.4885）。
# **但这两项都没达到 §11.5 冻结的 0.25 / 0.50，所以 V4 未通过验收。**
# 它挂在工作台上只为能逐张对比"符号监督进来之后到底改善了多少"，
# 下拉标签里必须写明未过验收，否则会被误当成新旗舰。
# 训练池同样含 real_rlmd -> 内部研究口径，不部署、不分发权重。
DEFAULT_V4_CKPT = (
    ROOT / "data" / "road_perception_models" / "cn_road_v4_s43" / "best.pt"
)
DEFAULT_CQ_CKPT = ROOT / "data" / "road_perception_models" / "cq_joint" / "best.pt"
DEFAULT_FAST_CKPT = ROOT / "data" / "road_perception_models" / "cq_fast_s42" / "best.pt"
# V4-fast（Phase 3-B）：以 cn_road_v4_s43 为冻结教师蒸馏出的 resnet18/96 实时学生臂。
# 它把 V4 的**全标线**能力（含符号头）压进一个实时架构：网络前向 5.5 ms，
# 端到端 @768 约 36 ms，而 V4 是 15 ms / 49 ms。
# **合规口径同 V4**：训练池含 real_rlmd=0.17，RLMD 没有权利人授权文书，所以
# 该权重只作内部研究/本地工作台演示，不部署、不商用、不再分发。
# 合规旗舰仍是 Stage 8，本档位不得取代它。
DEFAULT_V4_FAST_CKPT = (
    ROOT / "data" / "road_perception_models" / "cn_road_v4_fast_s43" / "best.pt"
)
DEFAULT_LEGACY_CKPT = ROOT / "logs" / "m5_seg" / "seg_model_v28_sslC" / "best.pt"
DEFAULT_MODELS_DIR = ROOT / "data" / "road_perception_models"
DEFAULT_VIZ_DIR = ROOT / "data" / "training_viz"

_CURVES_MODULE = None


def _curves():
    """延迟导入 ``plot_training_curves``（它依赖 Matplotlib，不必进识别热路径）。"""
    global _CURVES_MODULE
    if _CURVES_MODULE is None:
        from scripts import plot_training_curves as mod
        _CURVES_MODULE = mod
    return _CURVES_MODULE


def _iso_mtime(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


def _safe_run_name(raw: object) -> str:
    """校验 run 名称；防路径穿越（``..`` / 分隔符 / 盘符）。"""
    return _curves().validate_run_name(str(raw or ""))


class ExportPlotRequest(BaseModel):
    """``POST /api/training/export_plot`` 的请求体。"""

    runs: list[str] = []
    format: str = "png"


class LoadCustomRequest(BaseModel):
    """``POST /api/model/load_custom`` 的请求体。"""

    run_name: str = ""


def _load_recognizer_tolerant(ckpt: Path) -> RoadRecognizer:
    """加载任意 run 的 ``best.pt``。

    历史：这是预注册 C4 的**临时桥接**。Worker B 落地 ``symbol_head`` 之后、
    ``recognizer.py`` 支持 C4 之前，Stage 4–8 的旧权重（没有 symbol_head）在这里
    会 raise，工作台起不来，所以本函数自带了一份"只缺 ``symbol_head.*`` 就降级"
    的兜底。**现在 ``recognizer.py:298-331`` 已实现 C4，那份兜底永远不会被触发**
    （``strict=True`` 成功，或由 recognizer 内部处理），留着只会变成第二份会
    漂移的实现。因此收敛为直通，加载语义只有一处定义。
    """
    return RoadRecognizer(checkpoint_path=ckpt)


def default_flagship_ckpt() -> Path:
    """Flagship weights: the Stage 8 compliant model, with a documented fallback.

    Stage 8 is the only arm whose training pool is 100% licence-clear
    (MIT comma10k + official BDD100K, RLMD removed), and it scores highest on
    the sealed holdout. `cq_joint` is kept as the fallback because it is the
    previous best and is still useful for side-by-side demos -- but it was
    trained on RLMD, which has no rights-holder instrument, so it must not be
    the default presented as the flagship.
    """
    if DEFAULT_STAGE8_CKPT.is_file():
        return DEFAULT_STAGE8_CKPT
    return DEFAULT_CQ_CKPT


def _encode_png_b64(rgb: np.ndarray) -> str:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("PNG 编码失败")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _discover_builtin_samples() -> list[dict]:
    samples: list[dict] = []
    comma_val = ROOT / "data" / "real_datasets" / "comma10k" / "images" / "val"
    if comma_val.is_dir():
        c_all = sorted(comma_val.glob("*.png"))
        night_c = [
            p for p in c_all
            if any(f"--{h:02d}-" in p.name for h in (19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5))
        ]
        for p in night_c[:4]:
            samples.append({"id": f"comma_night:{p.name}", "label": f"真实夜拍街景 (Comma10K) - {p.stem[-16:]}", "path": str(p), "kind": "img"})
        day_c = [p for p in c_all if p not in set(night_c)]
        for p in day_c[:2]:
            samples.append({"id": f"comma_day:{p.name}", "label": f"真实日间道路 (Comma10K) - {p.stem[-16:]}", "path": str(p), "kind": "img"})

    rlmd_val = ROOT / "data" / "real_datasets" / "rlmd" / "images" / "val"
    if rlmd_val.is_dir():
        for p in sorted(rlmd_val.glob("*.*"))[:5]:
            samples.append({"id": f"rlmd:{p.name}", "label": f"真实道路 (RLMD) - {p.stem}", "path": str(p), "kind": "img"})

    bdd_val = ROOT / "data" / "real_datasets" / "bdd100k_seg" / "images" / "val"
    if bdd_val.is_dir():
        for p in sorted(bdd_val.glob("*.jpg"))[:4]:
            samples.append({"id": f"bdd:{p.name}", "label": f"真实街景 (BDD100K) - {p.stem[:12]}", "path": str(p), "kind": "img"})

    cond_dawn = ROOT / "logs" / "m5_seg" / "proving_conditions_recheck_final_20261112" / "gridmap_dawn_clear.frames" / "frame_00001.npz"
    if cond_dawn.is_file():
        samples.append({"id": "sim:dawn", "label": "BeamNG 试车场 - 黎明低照度", "path": str(cond_dawn), "kind": "npz"})

    folds_p = Path(r"I:\projects\tmp_stage3p\out_final71_groups.json")
    if folds_p.is_file():
        blob = json.loads(folds_p.read_text(encoding="utf-8"))
        for g in ("west", "east", "italy"):
            rels = blob.get("groups", {}).get(g, [])
            if rels:
                f0 = ROOT / rels[0] / "frame_00001.npz"
                if f0.is_file():
                    samples.append({"id": f"sim:{g}", "label": f"BeamNG 留出场景 - {g.upper()}", "path": str(f0), "kind": "npz"})
    return samples


_HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>CQ-RoadNet | 虚实跨域道路标线识别工作台</title>
<style>
  /* 2026-11-21 全站统一：与既有训练监控 m5_seg_dashboard 同一套浅色卡片主题。
     识别页与训练页共用这些变量，避免两个标签页看起来像两代产品。 */
  :root {
    --bg: #f5f6f8; --card: #ffffff; --border: #e3e6ec;
    --text: #1f2430; --muted: #6b7280; --accent: #2f6df6; --accent2: #7c3aed;
    --ok: #2e9e6b; --warn: #c2410c; --bad: #b91c1c;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Segoe UI", "Microsoft YaHei", system-ui, sans-serif;
    background: var(--bg); color: var(--text); font-size: 13px; line-height: 1.5; }
  header { position: sticky; top: 0; z-index: 8; padding: 10px 16px;
    border-bottom: 1px solid var(--border); display: flex; justify-content: space-between;
    align-items: center; background: var(--card); }
  header h1 { margin: 0; font-size: 16px; letter-spacing: 0.2px; }
  .badge { background: #eef4ff; color: #1d4ed8; border: 1px solid #c7d9fb;
    padding: 2px 9px; border-radius: 999px; font-size: 12px; }
  /* 数据铺满：去掉 1480px 上限，只留左右 16px 呼吸；左栏固定 320px，
     右侧 viewer / 图表吃掉全部剩余宽度（minmax(0,1fr) 防止 canvas 撑破网格）。 */
  main { width: 100%; max-width: none; margin: 0; padding: 12px 16px 20px;
    display: grid; grid-template-columns: 320px minmax(0, 1fr); gap: 12px; align-items: start; }
  .panel { background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px; min-width: 0; }
  h2 { margin: 0 0 8px; font-size: 13.5px; color: var(--text); font-weight: 600; letter-spacing: 0.2px; }
  .dropzone { border: 2px dashed #cbd5e1; border-radius: 8px; padding: 18px 12px;
    text-align: center; cursor: pointer; transition: 0.2s; margin-bottom: 10px;
    color: var(--muted); background: #fafbfd; }
  .dropzone:hover { border-color: var(--accent); background: #f2f6ff; color: var(--accent); }
  label { display: block; font-size: 12px; color: var(--muted); margin: 8px 0 3px; }
  select, input[type="range"] { width: 100%; accent-color: var(--accent); }
  select { background: #fff; color: var(--text); border: 1px solid var(--border);
    padding: 6px 8px; border-radius: 6px; font-size: 12.5px; }
  button { width: 100%; margin-top: 10px; padding: 9px 12px; border: none;
    border-radius: 6px; background: var(--accent); color: #fff; font-weight: 600;
    cursor: pointer; font-size: 13px; }
  button:hover:not(:disabled) { background: #2560e0; }
  button:disabled { opacity: 0.5; cursor: wait; }
  .tabs { display: flex; gap: 6px; margin-bottom: 10px; flex-wrap: wrap; }
  .tab { padding: 5px 12px; border-radius: 6px; background: #fff;
    border: 1px solid var(--border); color: #4b5563; cursor: pointer;
    font-size: 12.5px; width: auto; margin: 0; font-weight: 600; }
  .tab.active { background: #eef4ff; color: #1d4ed8; border-color: #9dbdf7; }
  .viewer { min-width: 0; }
  .viewer img { width: 100%; border-radius: 8px; border: 1px solid var(--border);
    display: block; background: #f8fafc; }
  .compare-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 8px; margin: 10px 0; }
  .metric-box { background: #fafbfd; border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; }
  .metric-box .val { font-size: 17px; font-weight: 700; color: var(--text);
    font-variant-numeric: tabular-nums; }
  .metric-box .lbl { font-size: 11.5px; color: var(--muted); }
  table { width: 100%; border-collapse: collapse; font-size: 12.4px; margin-top: 6px; }
  th, td { padding: 5px 6px; border-bottom: 1px solid var(--border);
    text-align: left; vertical-align: middle; }
  th { background: #fafbfd; color: #4b5563; font-weight: 600; }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  .legend { display: flex; flex-wrap: wrap; gap: 8px; font-size: 11.5px;
    color: var(--muted); margin-top: 8px; }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 2px;
    margin-right: 4px; vertical-align: middle; }

  /* ---------- 顶部双标签 ---------- */
  .topnav { display: flex; gap: 6px; margin-top: 7px; }
  .navtab { width: auto; margin: 0; padding: 5px 14px; border-radius: 6px;
    background: #fff; border: 1px solid var(--border); color: #4b5563;
    cursor: pointer; font-size: 12.5px; font-weight: 600; }
  .navtab.active { background: #eef4ff; color: #1d4ed8; border-color: #9dbdf7; }

  /* ---------- 训练总览页（2026-11-21：与既有训练监控 m5_seg_dashboard 同风格） ----------
     既有的训练监控是浅色卡片式（白卡 / 细边 / Segoe UI 13px / 灰蓝 muted /
     pill 状态徽章 / sticky header）。这里沿用同一套 CSS 变量与排版，让两个
     面板看起来是同一套工具，而不是两代产品。变量只作用在训练页容器内，
     识别页的深色主题一字未动。 */
  main.training-main {
    --bg: #f5f6f8; --card: #ffffff; --ink: #1f2430; --muted-t: #6b7280;
    --line: #e3e6ec; --accent-t: #2f6df6; --ok-t: #2e9e6b; --warn-t: #c2410c; --bad-t: #b91c1c;
    /* 铺满：不再限制 1780px；训练页自己铺满视口，与识别页保持同一宽度语义。 */
    display: block; width: 100%; max-width: none; margin: 0; padding: 12px 16px 20px;
    background: var(--bg); color: var(--ink);
    font: 13px/1.5 "Segoe UI", "Microsoft YaHei", system-ui, sans-serif;
    border-radius: 10px;
  }
  main.training-main h2 { font-size: 14px; font-weight: 600; margin: 0 0 6px; color: var(--ink); }
  main.training-main .panel {
    background: var(--card); border: 1px solid var(--line); border-radius: 10px;
    padding: 10px 12px 10px; color: var(--ink);
  }
  .tr-statusbar { display: flex; justify-content: space-between; align-items: center; gap: 16px; padding: 8px 12px; margin-bottom: 12px; }
  .tr-statusbar .tr-status-left { display: flex; align-items: center; gap: 9px; font-size: 13px; font-weight: 600; }
  .tr-statusbar .tr-status-right { display: flex; align-items: center; gap: 8px; }
  .pulse-dot { width: 10px; height: 10px; border-radius: 50%; background: #c3c9d6; box-shadow: none; flex: 0 0 auto; }
  .pulse-dot.running { background: #2e9e6b; animation: trPulse 1.6s infinite; }
  .pulse-dot.idle { background: #9aa3b2; }
  .pulse-dot.failed { background: #b91c1c; }
  @keyframes trPulse {
    0%   { box-shadow: 0 0 0 0 rgba(46,158,107,0.55); }
    70%  { box-shadow: 0 0 0 10px rgba(46,158,107,0.0); }
    100% { box-shadow: 0 0 0 0 rgba(46,158,107,0.0); }
  }
  main.training-main .mini-btn {
    width: auto; margin: 0; padding: 4px 11px; border-radius: 6px;
    font-size: 12px; font-weight: 600; background: #fff; color: #374151;
    border: 1px solid var(--line); cursor: pointer;
  }
  main.training-main .mini-btn:hover { border-color: var(--accent-t); color: var(--accent-t); background: #f7f9ff; }
  main.training-main .mini-btn.active { background: #eef4ff; color: #1d4ed8; border-color: #9dbdf7; }
  .tr-hint { font-size: 12px; color: var(--muted-t); }
  .tr-count { font-size: 12px; font-weight: 400; color: var(--muted-t); margin-left: 8px; }
  /* 2026-11-21 改版：台账与图表改成**上下两层**，不再左右分栏。
     台账在上一行（可折叠），图表在下一行铺满整页宽度。
     历史教训保留在这里：这个网格里**绝不能**用 max-content —— 1680px 视口下
     曾量到 gridTemplateColumns = "666692px 0px"、table 撑到 666667px、
     图表列压成 25px、文档横向溢出 665303px（table-layout:fixed 的
     max-content 贡献会顶到 CSS 上限）。 */
  .tr-grid { display: flex; flex-direction: column; gap: 12px; align-items: stretch; }
  .tr-ledger { display: flex; flex-direction: column; width: 100%; min-width: 0; }
  /* 折叠：只隐藏表格本体，标题栏与"已选 N / 正在训练"摘要始终可见，
     否则收起后连状态都看不到。 */
  /* 折叠实现：用 max-height 而不是 grid-template-rows 的 0fr。
     实测 0fr 在这里**不生效** —— 父容器高度是 auto 时，grid 的 0fr 轨道会
     退回内容高度（量到 gridTemplateRows 仍是 "641.26px"，元素高度一动不动）。
     max-height 需要一个具体上限才能过渡，取 70vh 对 18 行台账足够，
     超出时表格本就该滚动。 */
  /* flex 子项默认 flex-shrink:1，父容器 auto 高度时 max-height 会被 flex
     尺寸算法压过去（实测 computedMaxHeight 恒为 70vh=504px，收起不动）。
     flex: 0 0 auto 让 max-height 重新说了算。 */
  .tr-collapsible { flex: 0 0 auto; max-height: 70vh; transition: max-height 0.2s ease; overflow: hidden; }
  .tr-collapsible.collapsed { max-height: 0; }
  .tr-ledger-head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .tr-collapse-btn { width: auto; margin: 0; padding: 2px 9px; font-size: 11.5px;
    font-weight: 600; background: #fff; color: #374151; border: 1px solid var(--line);
    border-radius: 6px; cursor: pointer; }
  .tr-collapse-btn:hover { border-color: var(--accent-t); color: var(--accent-t); }
  .tr-table-wrap { overflow: visible; flex: 1 1 auto; }
  .tr-ledger table { font-size: 12.4px; width: 100%; max-width: 100%; border-collapse: collapse; table-layout: fixed; }
  .tr-ledger th, .tr-ledger td {
    padding: 5px 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    border-bottom: 1px solid var(--line); text-align: left; vertical-align: middle;
  }
  /* run 名是这一列的主键，宁可换行也不省略——被截成 stage8_realfull_s… 时
     两个 seed 就分不清了。 */
  .tr-ledger td.run-cell { max-width: 210px; white-space: normal !important; word-break: break-all; line-height: 1.35; }
  .tr-ledger th { background: #fafbfd; color: #4b5563; font-weight: 600; position: sticky; top: 0; z-index: 2; }
  .tr-ledger td.num, .tr-ledger th.num { text-align: right; font-variant-numeric: tabular-nums; }
  .tr-ledger tbody tr:hover { background: #f7f9ff; }
  .tr-ledger tbody tr.sel { background: #eef4ff; }
  /* 指标列给足宽度（0.6366 不能截成 0.63…）；「加载」按钮列固定 42px 且
     不参与压缩，否则表格右缘会把它裁成半个字。 */
  /* 14 列（6 个指标 + 状态/进度/3 个数值 + 按钮）：固定列合计
     22+50+40+6×50+3×38+40 = 616px，run 名列仍能分到 ~150px。
     c-iou 不要加宽：0.6366 是 4 位小数，50px 刚好放得下。 */
  .tr-ledger col.c-sel { width: 22px; }
  .tr-ledger col.c-status { width: 50px; }
  .tr-ledger col.c-prog { width: 40px; }
  .tr-ledger col.c-iou { width: 50px; }
  .tr-ledger col.c-num { width: 38px; }
  .tr-ledger col.c-act { width: 40px; }
  .tr-ledger td:last-child, .tr-ledger th:last-child { overflow: visible; padding-right: 8px; }
  .run-name { font-family: Consolas, "Cascadia Mono", monospace; font-size: 11.6px; color: var(--ink); }
  .pill { display: inline-block; padding: 0 7px; border-radius: 999px; font-size: 11px; border: 1px solid var(--line); background: #fafbfd; color: #4b5563; }
  .pill.running { color: #1d4ed8; background: #e6f0ff; border-color: #c7d9fb; }
  .pill.done { color: #1d7a4d; background: #e7f7ee; border-color: #cfe6c6; }
  .pill.failed { color: #b91c1c; background: #fdeaea; border-color: #f0b4b4; }
  .pill.none { color: #8a6d1f; background: #f4efe3; border-color: #e6dcc4; }
  .cell-btn { width: auto; margin: 0; padding: 2px 6px; font-size: 11px; border-radius: 5px;
    font-weight: 600; background: #fff; color: #374151; border: 1px solid var(--line); cursor: pointer; }
  .cell-btn:hover:not(:disabled) { border-color: var(--accent-t); color: var(--accent-t); }
  .cell-btn:disabled { opacity: 0.4; cursor: not-allowed; }
  .tr-charts { min-height: 560px; }
  /* 12+ 张子图：固定两列会拉出很长的纵向滚动。改成按宽度自适应——
     宽屏 3 列、<1500px 2 列、<1000px 1 列。 */
  /* 图表现在是独立一层且铺满整页：1680px 下 auto-fit 自然落到 4 列，
     1280px 下 3 列，再窄 2/1 列。minmax 下限提到 360px 保证坐标轴不被挤歪。 */
  .chart-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 10px; width: 100%; }
  .chart-card { position: relative; background: #fff; border: 1px solid var(--line); border-radius: 8px; padding: 7px 7px 3px; }
  .chart-card .chart-title { font-size: 12.2px; font-weight: 600; color: #374151; padding: 0 3px 4px; }
  .chart-card canvas { width: 100%; height: 268px; display: block; cursor: crosshair; }
  .chart-tip { position: absolute; pointer-events: none; display: none; background: rgba(255,255,255,0.98);
    border: 1px solid #cbd5e1; border-radius: 6px; padding: 6px 9px; font-size: 11.5px;
    color: var(--ink); z-index: 20; white-space: nowrap; box-shadow: 0 6px 18px rgba(15,23,42,0.14); }
  .chart-tip .tip-row { display: flex; align-items: center; gap: 6px; }
  .chart-empty { color: var(--muted-t); font-size: 12px; padding: 24px 8px; text-align: center; }
  .tr-export { margin-top: 12px; }
  .tr-export .export-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .tr-export .mini-btn { padding: 6px 14px; font-size: 12.5px; }
  .export-meta { font-size: 12px; color: var(--muted-t); }
  #exportPreviewWrap { margin-top: 12px; display: none; }
  #exportPreviewWrap img { max-width: 100%; border-radius: 8px; border: 1px solid var(--line); background: #fff; }
  .export-actions { display: flex; gap: 8px; margin-top: 8px; }
  a.mini-btn { display: inline-block; text-decoration: none; }
  @media (max-width: 1280px) {
    .tr-grid { grid-template-columns: 1fr; }
    .chart-card canvas { height: 210px; }
  }
  @media (max-width: 900px) {
    main { grid-template-columns: 1fr; }
  }

  /* ---------- 视频流识别页（Phase 3-A） ----------
     与识别页共用同一套卡片/变量，避免第三个标签看起来又换了一代产品。 */
  main.video-main {
    width: 100%; max-width: none; margin: 0; padding: 12px 16px 20px;
    display: grid; grid-template-columns: 320px minmax(0, 1fr); gap: 12px; align-items: start;
  }
  .vprog-wrap { margin-bottom: 10px; }
  .vprog-outer { height: 10px; border-radius: 999px; background: #eef1f6;
    border: 1px solid var(--border); overflow: hidden; }
  .vprog-inner { height: 100%; width: 0%; border-radius: 999px;
    background: linear-gradient(90deg, #2f6df6, #7c3aed); transition: width 0.25s linear; }
  .vprog-inner.failed { background: #b91c1c; }
  .vprog-inner.done { background: #2e9e6b; }
  .vprog-meta { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 6px;
    font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
  .vnotice { margin: 8px 0 10px; padding: 8px 10px; border-radius: 8px;
    font-size: 12.2px; border: 1px solid; }
  .vnotice.warn { color: #8a4b0d; background: #fdf6e7; border-color: #eed9ac; }
  .vnotice.bad { color: #b91c1c; background: #fdeaea; border-color: #f0b4b4; }
  .vnotice.ok { color: #1d7a4d; background: #e7f7ee; border-color: #cfe6c6; }
  .vplaceholder { color: var(--muted); font-size: 12.5px; padding: 44px 12px;
    text-align: center; border: 1px dashed var(--border); border-radius: 8px;
    background: #fafbfd; }
  .v-hint { font-size: 12px; color: var(--muted); align-self: center; }
  a.video-dl { display: inline-block; width: auto; margin: 0; padding: 6px 12px;
    border-radius: 6px; text-decoration: none;
    background: #fff; color: #374151; border: 1px solid var(--border);
    font-size: 12.5px; font-weight: 600; }
  a.video-dl:hover { border-color: var(--accent); color: var(--accent); }
  @media (max-width: 900px) {
    main.video-main { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>CQ-RoadNet 虚实跨域道路标线与可行驶面识别工作台</h1>
    <div style="font-size:12px;color:var(--muted);margin-top:3px;">适配任意角度真实道路照片 &amp; BeamNG 模拟器 | 通道资格屏蔽多任务学习</div>
    <div class="topnav">
      <button class="navtab active" id="navRecog" onclick="switchPage('recog')">标线识别工作台</button>
      <button class="navtab" id="navVideo" onclick="switchPage('video')">视频流识别（MP4）</button>
      <button class="navtab" id="navTraining" onclick="switchPage('training')">训练总览与实时监控</button>
    </div>
  </div>
  <span class="badge" id="modelStatus">Model Ready</span>
</header>
<main id="pageRecog">
  <section class="panel">
    <h2>1. 图像输入源</h2>
    <div class="dropzone" onclick="document.getElementById('fileIn').click()">
      <input type="file" id="fileIn" accept="image/*" style="display:none" onchange="onFilePicked()" />
      <div style="font-weight:600;margin-bottom:4px;">点击或拖拽任意道路照片</div>
      <div style="font-size:12px;color:var(--muted);">支持手机街拍 / 行车记录仪 / 竖屏 / 路口 / 游戏截图</div>
      <div id="pickedName" style="font-size:12px;color:var(--accent);margin-top:6px;"></div>
    </div>
    <label>或选择内置真实/模拟测试样本：</label>
    <select id="sampleSel" onchange="onSampleSelected()">
      <option value="">-- 请选择内置样例 --</option>
    </select>

    <h2 style="margin-top:20px;">2. 推理参数与引擎控制</h2>
    <label>选择模型档位：</label>
    <select id="modelVariant" onchange="runInference()">
      <option value="stage8">Stage8-RealFull (合规旗舰 s43)</option>
      <option value="v3c">CN-Road-V3c (内部研究, 最高外测标线)</option>
      <option value="v4">CN-Road-V4 (符号监督, 未过验收 6/8)</option>
      <option value="v4fast">CN-Road-V4-Fast (V4 蒸馏实时, 内部研究不可商用)</option>
      <option value="joint">CQ-Joint (旧参考)</option>
      <option value="fast">CQ-Fast (64 FPS 实时)</option>
      <option value="custom" id="customVariantOpt" disabled>自定义训练 run（从训练总览加载）</option>
    </select>
    <label>可见标线概率阈值：<span id="thVal">0.54</span></label>
    <input type="range" id="lineThresh" min="0.25" max="0.85" step="0.02" value="0.54" oninput="document.getElementById('thVal').innerText=this.value" />
    <label>推理长边分辨率：<span id="resVal">768</span> px</label>
    <input type="range" id="longSide" min="448" max="1024" step="64" value="768" oninput="document.getElementById('resVal').innerText=this.value" />
    <label style="display:flex;align-items:center;gap:8px;margin-top:12px;cursor:pointer;">
      <input type="checkbox" id="paintChk" checked /> 显示半透明像素级油漆底色（关闭则仅显矢量线）
    </label>
    <label style="display:flex;align-items:center;gap:8px;margin-top:8px;cursor:pointer;">
      <input type="checkbox" id="dashGrpChk" checked /> 共线虚线段自动串联为整条车道线
    </label>
    <label style="display:flex;align-items:center;gap:8px;margin-top:8px;cursor:pointer;">
      <input type="checkbox" id="ttaChk" /> 启用水平翻转 TTA（高精度增强）
    </label>
    <label style="display:flex;align-items:center;gap:8px;margin-top:8px;cursor:pointer;">
      <input type="checkbox" id="labelsChk" /> 图上叠加文字标签（稀疏防重叠）
    </label>
    <button id="runBtn" onclick="runInference()">执行跨域标线识别</button>

    <div class="legend">
      <span><i class="dot" style="background:#00e6ff"></i>白实线</span>
      <span><i class="dot" style="background:#50ff64"></i>白虚线</span>
      <span><i class="dot" style="background:#ffd200"></i>黄实线</span>
      <span><i class="dot" style="background:#ff821e"></i>黄虚线</span>
      <span><i class="dot" style="background:#ff3cbe"></i>斑马线/停止线</span>
      <span><i class="dot" style="background:#af6eff"></i>导向箭头/符号</span>
    </div>
  </section>

  <section class="panel viewer">
    <div class="tabs">
      <button class="tab active" onclick="switchView('overlay', this)">结构化实例叠加图</button>
      <button class="tab" onclick="switchView('quad', this)">四联科研诊断面板</button>
      <button class="tab" onclick="switchView('compare', this)">新旧模型并排对比 (Legacy vs CQ-RoadNet)</button>
    </div>

    <div id="view_overlay"><img id="imgOverlay" alt="等待运行识别..." style="min-height:420px;background:#f8fafc;" /></div>
    <div id="view_quad" style="display:none"><img id="imgQuad" alt="四联诊断图" /></div>
    <div id="view_compare" style="display:none" class="compare-grid">
      <div><div style="font-size:13px;color:var(--muted);margin-bottom:6px;">旧版 Legacy SegUNet (214帧合成训练 + HSV门)</div><img id="imgLegacy" /></div>
      <div><div style="font-size:13px;color:var(--accent);margin-bottom:6px;">新版 CQ-RoadNet (通道资格跨域联合训练)</div><img id="imgCQCompare" /></div>
    </div>

    <div class="metrics">
      <div class="metric-box"><div class="val" id="mInst">-</div><div class="lbl">检出标线实例 (纵向车道线)</div></div>
      <div class="metric-box"><div class="val" id="mRoad">-</div><div class="lbl">铺装可行驶面占比</div></div>
      <div class="metric-box"><div class="val" id="mUnk">-</div><div class="lbl">显式 UNKNOWN 盲区占比</div></div>
      <div class="metric-box"><div class="val" id="mTime">-</div><div class="lbl">端到端推理耗时</div></div>
    </div>

    <h2>矢量化标线实例明细表 (Layer 1 零标定图像输出)</h2>
    <table>
      <thead><tr><th>ID</th><th>细粒度语义</th><th>颜色</th><th>线型</th><th>车道边界</th><th>置信度</th><th>折线弧长(px)</th></tr></thead>
      <tbody id="instBody"><tr><td colspan="7" style="color:var(--muted);">选择左侧样例或上传道路照片后点击「执行跨域标线识别」</td></tr></tbody>
    </table>
  </section>
</main>

<main class="training-main" id="pageTraining" style="display:none">
  <section class="panel tr-statusbar">
    <div class="tr-status-left">
      <span class="pulse-dot idle" id="trainPulse"></span>
      <span id="trainStatusText">正在读取训练记录...</span>
    </div>
    <div class="tr-status-right">
      <span class="tr-hint" id="trainPollHint">每 10 秒自动轮询</span>
      <button class="mini-btn" id="pollToggleBtn" onclick="togglePolling()">暂停轮询</button>
      <button class="mini-btn" onclick="refreshRuns(true)">手动刷新</button>
    </div>
  </section>

  <div class="tr-grid">
    <section class="panel tr-ledger">
      <div class="tr-ledger-head">
        <h2 style="margin:0;">实验台账
          <span class="tr-count" id="runCountBadge"></span>
        </h2>
        <button class="tr-collapse-btn" id="ledgerCollapseBtn"
                onclick="toggleLedger()" aria-expanded="true"
                title="收起 / 展开实验台账（收起后图表占满整屏）">收起台账</button>
        <span class="tr-hint" id="ledgerSummary"></span>
      </div>
      <div class="tr-collapsible" id="ledgerBody">
        <div class="tr-collapsible-inner">
      <div class="tr-hint" style="margin:8px 0;">
        勾选 2 个以上 run 可在下方叠加曲线；「加载到识别页」把该 run 的 best.pt 设为识别模型。
      </div>
      <div class="tr-table-wrap">
        <table>
          <colgroup>
            <col class="c-sel" /><col /><col class="c-status" /><col class="c-prog" />
            <col class="c-iou" /><col class="c-iou" /><col class="c-iou" />
            <col class="c-iou" /><col class="c-iou" /><col class="c-iou" />
            <col class="c-num" /><col class="c-num" /><col class="c-num" />
            <col class="c-act" />
          </colgroup>
          <thead>
            <tr>
              <th>
                <input type="checkbox" id="selectAllRuns" title="全选 / 全不选（只作用于有训练记录的 run）"
                       onchange="toggleSelectAll(this.checked)" />
              </th>
              <th>Run</th>
              <th>状态</th>
              <th>进度</th>
              <th>Line</th>
              <th>Road</th>
              <th>Sym</th>
              <th title="子类宏 IoU 最大值（0.16 选模权重）">Sub</th>
              <th title="标线精确率最大值（0.14 选模权重）">Prec</th>
              <th title="按 selection_score 取最大">选模</th>
              <th title="最佳 epoch（按 selection_score）">最佳</th>
              <th title="最后一轮单 epoch 耗时（秒）">秒/轮</th>
              <th title="累计训练时长（分钟）">分钟</th>
              <th>加载</th>
            </tr>
          </thead>
          <tbody id="runTableBody">
            <tr><td colspan="14" style="color:var(--muted);">正在加载训练记录...</td></tr>
          </tbody>
        </table>
      </div>
        </div>
      </div>
    </section>

    <section class="panel tr-charts">
      <h2>实时多子图曲线</h2>
      <div class="tr-hint" style="margin-bottom:10px;" id="chartHint">
        默认展示最近一次训练；勾选上方台账里的 run 可叠加。指标来自 train_history.json 内部验证集。
      </div>
      <div class="chart-grid" id="chartGrid"></div>
      <div class="tr-export panel" style="margin-top:12px;">
        <h2 style="font-size:13px;">导出高清 Matplotlib 论文图</h2>
        <div class="export-row">
          <button class="mini-btn" id="exportPngBtn" onclick="exportPlot('png')">导出 PNG 位图</button>
          <button class="mini-btn" id="exportSvgBtn" onclick="exportPlot('svg')">导出 SVG 矢量</button>
          <span class="export-meta" id="exportMeta"></span>
        </div>
        <div id="exportPreviewWrap">
          <img id="exportPreviewImg" alt="导出预览" />
          <div class="export-actions">
            <a class="mini-btn" id="exportDownloadLink" download>下载导出文件</a>
          </div>
        </div>
      </div>
    </section>
  </div>
</main>

<main class="video-main" id="pageVideo" style="display:none">
  <section class="panel">
    <h2>1. 视频输入</h2>
    <div class="dropzone" id="videoDrop" onclick="document.getElementById('videoIn').click()">
      <input type="file" id="videoIn" accept="video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,.mp4,.mov,.avi,.mkv"
             style="display:none" onchange="onVideoPicked()" />
      <div style="font-weight:600;margin-bottom:4px;">点击或拖拽行车视频</div>
      <div style="font-size:12px;color:var(--muted);">支持 MP4 / MOV / AVI / MKV，单文件上限 200 MB</div>
      <div id="videoPickedName" style="font-size:12px;color:var(--accent);margin-top:6px;"></div>
    </div>

    <h2 style="margin-top:16px;">2. 推理参数</h2>
    <label>选择模型档位：</label>
    <select id="videoModelVariant">
      <option value="v4" selected>CN-Road-V4 (符号监督, 未过验收 6/8)</option>
      <option value="v4fast">CN-Road-V4-Fast (V4 蒸馏实时, 内部研究不可商用)</option>
      <option value="v3c">CN-Road-V3c (内部研究, 最高外测标线)</option>
      <option value="stage8">Stage8-RealFull (合规旗舰 s43)</option>
      <option value="joint">CQ-Joint (旧参考)</option>
      <option value="fast">CQ-Fast (64 FPS 实时)</option>
    </select>
    <label>可见标线概率阈值：<span id="vThVal">0.54</span></label>
    <input type="range" id="videoLineThresh" min="0.25" max="0.85" step="0.01" value="0.54"
           oninput="document.getElementById('vThVal').innerText=this.value" />
    <label>推理长边分辨率：<span id="vResVal">768</span> px</label>
    <input type="range" id="videoLongSide" min="448" max="1024" step="64" value="768"
           oninput="document.getElementById('vResVal').innerText=this.value" />
    <label>抽帧步长（1 = 每帧都算）：</label>
    <select id="videoStride">
      <option value="1" selected>1（最细，最慢）</option>
      <option value="2">2（跳过一半帧）</option>
      <option value="3">3（每三帧取一帧）</option>
    </select>
    <label>最多处理帧数：</label>
    <select id="videoMaxFrames">
      <option value="150">150 帧（约 5 秒 @30fps）</option>
      <option value="300">300 帧（约 10 秒）</option>
      <option value="600" selected>600 帧（约 20 秒）</option>
      <option value="1200">1200 帧（约 40 秒）</option>
    </select>
    <label style="display:flex;align-items:center;gap:8px;margin-top:12px;cursor:pointer;">
      <input type="checkbox" id="videoTemporalChk" checked
             onchange="document.getElementById('vAlphaWrap').style.opacity=this.checked?1:0.4" />
      启用时序平滑（跨帧概率 EMA，抑制闪烁）
    </label>
    <label style="display:flex;align-items:center;gap:8px;margin-top:6px;cursor:pointer;">
      <input type="checkbox" id="videoMotionAlignChk" checked />
      运动对齐（光流 + RANSAC 单应，消除高速双影/桥下漏检）
      <span style="color:var(--muted);">单帧额外约 4 ms @768</span>
    </label>
    <div id="vAlphaWrap">
      <label>EMA 当前帧权重 α：<span id="vAlphaVal">0.55</span>
        <span style="color:var(--muted);">（越小越平滑，1.0 = 关闭）</span></label>
      <input type="range" id="videoEmaAlpha" min="0.1" max="1.0" step="0.05" value="0.55"
             oninput="document.getElementById('vAlphaVal').innerText=this.value" />
    </div>
    <label style="display:flex;align-items:center;gap:8px;margin-top:8px;cursor:pointer;">
      <input type="checkbox" id="videoPaintChk" checked /> 显示半透明像素级油漆底色
    </label>
    <button id="videoStartBtn" onclick="startVideoJob()" disabled>开始视频识别</button>
    <button id="videoCancelBtn" onclick="cancelVideoJob()" disabled
            style="background:#b91c1c;">取消当前作业</button>
  </section>

  <section class="panel viewer">
    <h2>识别结果预览</h2>
    <div class="vprog-wrap">
      <div class="vprog-outer"><div class="vprog-inner" id="videoProgBar"></div></div>
      <div class="vprog-meta">
        <span id="videoStatusText">尚未开始</span>
        <span id="videoFrameText"></span>
        <span id="videoMsText"></span>
      </div>
    </div>
    <div id="videoNotice" class="vnotice" style="display:none"></div>
    <div id="videoLiveWrap" style="display:none;margin-bottom:10px;">
      <img id="videoLiveFrame" alt="实时预览"
           style="width:100%;border-radius:8px;border:1px solid var(--border);background:#000;" />
      <div class="v-hint" style="margin-top:4px;">
        实时预览：当前已处理帧的标注结果；作业跑完会替换成完整 MP4。
      </div>
    </div>
    <div id="videoResultWrap" style="display:none">
      <video id="videoPlayer" controls playsinline preload="metadata"
             style="width:100%;border-radius:8px;border:1px solid var(--border);background:#000;"></video>
      <div style="display:flex;gap:8px;margin-top:8px;">
        <a class="video-dl" id="videoDownloadLink" download>下载识别视频 (MP4)</a>
        <span class="v-hint" id="videoEncoderText"></span>
      </div>
    </div>
    <div id="videoPlaceholder" class="vplaceholder">
      上传一段行车视频后点击「开始视频识别」；结果会在这里自动加载并可下载 MP4。
    </div>
  </section>
</main>

<script>
let currentMode = 'sample';
async function initSamples() {
  const r = await fetch('/api/samples');
  const d = await r.json();
  document.getElementById('modelStatus').innerText = d.model_info;
  const sel = document.getElementById('sampleSel');
  d.samples.forEach(s => {
    const o = document.createElement('option');
    o.value = s.id; o.innerText = s.label;
    sel.appendChild(o);
  });
  if (d.samples.length > 0) {
    sel.value = d.samples[0].id;
    runInference();
  }
}
function onFilePicked() {
  const f = document.getElementById('fileIn').files[0];
  if (f) {
    currentMode = 'upload';
    document.getElementById('pickedName').innerText = '已选本地图片: ' + f.name;
    document.getElementById('sampleSel').value = '';
    runInference();
  }
}
function onSampleSelected() {
  if (document.getElementById('sampleSel').value) {
    currentMode = 'sample';
    document.getElementById('pickedName').innerText = '';
    runInference();
  }
}
function switchView(name, btn) {
  ['overlay', 'quad', 'compare'].forEach(v => {
    document.getElementById('view_' + v).style.display = (v === name) ? (v === 'compare' ? 'grid' : 'block') : 'none';
  });
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  btn.classList.add('active');
}
async function runInference() {
  const btn = document.getElementById('runBtn');
  btn.disabled = true; btn.innerText = '正在推理...';
  try {
    const fd = new FormData();
    fd.append('model_variant', document.getElementById('modelVariant').value);
    fd.append('line_thresh', document.getElementById('lineThresh').value);
    fd.append('long_side', document.getElementById('longSide').value);
    fd.append('tta', document.getElementById('ttaChk').checked ? '1' : '0');
    fd.append('show_paint', document.getElementById('paintChk').checked ? '1' : '0');
    fd.append('group_dashed', document.getElementById('dashGrpChk').checked ? '1' : '0');
    fd.append('show_labels', document.getElementById('labelsChk').checked ? '1' : '0');
    if (currentMode === 'upload' && document.getElementById('fileIn').files[0]) {
      fd.append('file', document.getElementById('fileIn').files[0]);
    } else {
      fd.append('sample_id', document.getElementById('sampleSel').value);
    }
    const r = await fetch('/api/recognize', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || '推理请求失败');
    document.getElementById('imgOverlay').src = d.overlay_b64;
    document.getElementById('imgQuad').src = d.quad_b64;
    document.getElementById('imgLegacy').src = d.legacy_b64;
    document.getElementById('imgCQCompare').src = d.overlay_b64;
    if (d.model_info) document.getElementById('modelStatus').innerText = d.model_info;
    const p = d.perception;
    document.getElementById('mInst').innerText = `${p.n_instances} (${p.n_lane_instances})`;
    document.getElementById('mRoad').innerText = (p.road_frac * 100).toFixed(1) + '%';
    document.getElementById('mUnk').innerText = (p.unknown_frac * 100).toFixed(1) + '%';
    document.getElementById('mTime').innerText = p.timing_ms.total.toFixed(1) + ' ms';
    const tb = document.getElementById('instBody');
    tb.innerHTML = p.instances.length ? p.instances.map(i =>
      `<tr><td>#${i.id}</td><td><b>${i.subclass}</b></td><td>${i.color}</td><td>${i.style}</td><td>${i.is_lane_boundary ? '是' : '否(横向/符号)'}</td><td>${(i.confidence*100).toFixed(1)}%</td><td>${i.arc_length_px}</td></tr>`
    ).join('') : '<tr><td colspan="7" style="color:var(--muted);">当前画面未检出满足阈值的可见道路标线</td></tr>';
  } catch (e) {
    alert(e.message);
  } finally {
    btn.disabled = false; btn.innerText = '执行跨域标线识别';
  }
}
/* ===================== 页面切换 / hash 路由 ===================== */
const PAGES = {
  recog:    { main: 'pageRecog',    nav: 'navRecog',    hash: '#recognize', display: 'grid'  },
  video:    { main: 'pageVideo',    nav: 'navVideo',    hash: '#video',     display: 'grid'  },
  training: { main: 'pageTraining', nav: 'navTraining', hash: '#training',  display: 'block' }
};
function switchPage(name, opts) {
  const key = PAGES[name] ? name : 'recog';
  Object.keys(PAGES).forEach(k => {
    const spec = PAGES[k];
    const on = k === key;
    document.getElementById(spec.main).style.display = on ? spec.display : 'none';
    document.getElementById(spec.nav).classList.toggle('active', on);
  });
  if (!opts || !opts.silent) {
    if (key === 'recog') {
      if (location.hash === '#training' || location.hash === '#video') {
        history.replaceState(null, '', location.pathname + location.search);
      }
    } else if (location.hash !== PAGES[key].hash) {
      location.hash = PAGES[key].hash.slice(1);
    }
  }
  if (key === 'training') ensureTrainingStarted();
  if (key === 'video') ensureVideoStarted();
}
function pageFromHash() {
  if (location.hash === '#training') return 'training';
  if (location.hash === '#video' || location.hash === '#video-recog') return 'video';
  return 'recog';
}
function applyHashRoute() {
  switchPage(pageFromHash(), { silent: true });
}
window.addEventListener('hashchange', applyHashRoute);

/* ===================== 视频流识别（Phase 3-A） ===================== */
const VIDEO_POLL_MS = 1200;
let videoStarted = false;
let videoJobId = null;
let videoPollTimer = null;
let videoFile = null;
let videoPollFails = 0;

function ensureVideoStarted() {
  if (videoStarted) return;
  videoStarted = true;
  const drop = document.getElementById('videoDrop');
  if (drop) {
    // 拖拽上传：默认行为不阻止的话浏览器会直接打开视频文件、离开页面。
    ['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => {
      e.preventDefault(); drop.style.borderColor = '#2f6df6'; drop.style.background = '#f2f6ff';
    }));
    ['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => {
      e.preventDefault(); drop.style.borderColor = ''; drop.style.background = '';
    }));
    drop.addEventListener('drop', e => {
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) setVideoFile(f);
    });
  }
}

function setVideoFile(f) {
  const ext = (f.name.match(/\.[^.]+$/) || [''])[0].toLowerCase();
  const ok = ['.mp4', '.mov', '.avi', '.mkv'].includes(ext);
  const nameEl = document.getElementById('videoPickedName');
  if (!ok) {
    videoFile = null;
    nameEl.style.color = '#b91c1c';
    nameEl.innerText = '不支持的格式：' + (ext || '(无扩展名)') + '，仅支持 MP4 / MOV / AVI / MKV';
    document.getElementById('videoStartBtn').disabled = true;
    return;
  }
  if (f.size > 200 * 1024 * 1024) {
    videoFile = null;
    nameEl.style.color = '#b91c1c';
    nameEl.innerText = '文件 ' + (f.size / 1048576).toFixed(1) + ' MB，超过 200 MB 上限';
    document.getElementById('videoStartBtn').disabled = true;
    return;
  }
  videoFile = f;
  nameEl.style.color = '#2f6df6';
  nameEl.innerText = f.name + ' · ' + (f.size / 1048576).toFixed(1) + ' MB';
  document.getElementById('videoStartBtn').disabled = false;
}

function onVideoPicked() {
  const f = document.getElementById('videoIn').files[0];
  if (f) setVideoFile(f);
}

function setVideoNotice(kind, text) {
  const el = document.getElementById('videoNotice');
  if (!el) return;
  if (!text) { el.style.display = 'none'; el.innerText = ''; return; }
  el.className = 'vnotice ' + kind;
  el.style.display = 'block';
  el.innerText = text;
}

function setVideoProgress(pct, cls) {
  const bar = document.getElementById('videoProgBar');
  if (!bar) return;
  bar.style.width = Math.max(0, Math.min(100, pct)).toFixed(1) + '%';
  bar.className = 'vprog-inner' + (cls ? ' ' + cls : '');
}

async function startVideoJob() {
  if (!videoFile) return;
  const btn = document.getElementById('videoStartBtn');
  const cancelBtn = document.getElementById('videoCancelBtn');
  btn.disabled = true;
  setVideoNotice('', '');
  document.getElementById('videoResultWrap').style.display = 'none';
  document.getElementById('videoPlaceholder').style.display = 'block';
  document.getElementById('videoLiveWrap').style.display = 'none';
  document.getElementById('videoLiveFrame').removeAttribute('src');
  videoPollFails = 0;
  setVideoProgress(0, '');
  document.getElementById('videoStatusText').innerText = '正在上传并排队...';
  document.getElementById('videoFrameText').innerText = '';
  document.getElementById('videoMsText').innerText = '';

  const fd = new FormData();
  fd.append('file', videoFile);
  fd.append('model_variant', document.getElementById('videoModelVariant').value);
  fd.append('line_thresh', document.getElementById('videoLineThresh').value);
  fd.append('long_side', document.getElementById('videoLongSide').value);
  fd.append('frame_stride', document.getElementById('videoStride').value);
  fd.append('max_frames', document.getElementById('videoMaxFrames').value);
  fd.append('temporal_ema', document.getElementById('videoTemporalChk').checked ? '1' : '0');
  fd.append('ema_alpha', document.getElementById('videoEmaAlpha').value);
  fd.append('motion_align', document.getElementById('videoMotionAlignChk').checked ? '1' : '0');
  fd.append('show_paint', document.getElementById('videoPaintChk').checked ? '1' : '0');

  try {
    const r = await fetch('/api/video/start', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || ('HTTP ' + r.status));
    videoJobId = d.job_id;
    cancelBtn.disabled = false;
    // 右上角徽章初值是页面加载时的默认臂（Stage-8）。不切过来的话，用户
    // 选了 V4 却看到徽章写着 Stage-8，会以为跑错了模型。
    if (d.model_info) document.getElementById('modelStatus').innerText = d.model_info;
    document.getElementById('videoStatusText').innerText =
      '作业 ' + d.job_id + ' 已排队 · ' + d.model_arm;
    pollVideoJob();
    videoPollTimer = setInterval(pollVideoJob, VIDEO_POLL_MS);
  } catch (e) {
    setVideoNotice('bad', '启动作业失败：' + e.message);
    document.getElementById('videoStatusText').innerText = '启动失败';
    btn.disabled = false;
  }
}

async function pollVideoJob() {
  if (!videoJobId) return;
  try {
    const r = await fetch('/api/video/status/' + videoJobId);
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || ('HTTP ' + r.status));
    videoPollFails = 0;   // 一次成功就清零：短时抖动不该判死连接
    const total = d.total_frames || 0;
    const cur = d.current_frame || 0;
    const pct = total > 0 ? (100.0 * cur / total) : (d.status === 'done' ? 100 : 0);
    const cls = d.status === 'failed' ? 'failed' : (d.status === 'done' ? 'done' : '');
    setVideoProgress(pct, cls);
    const statusTxt = ({
      queued: '排队中', running: '推理中', cancelling: '正在取消',
      cancelled: '已取消', done: '已完成', failed: '失败'
    }[d.status] || d.status);
    // 臂名必须一直显示：之前每轮轮询都会把它覆盖掉，用户看不出跑的是哪个
    // 模型（页面顶部的徽章是页面加载时的默认臂，不代表本作业）。
    const armTxt = d.model_arm ? (' · ' + d.model_arm) : '';
    document.getElementById('videoStatusText').innerText =
      statusTxt + armTxt + ' · 作业 ' + d.job_id;
    document.getElementById('videoFrameText').innerText =
      total > 0 ? ('帧 ' + cur + ' / ' + total) : ('已产出 ' + (d.frames_written || 0) + ' 帧');
    // 瞬时速度比"全程平均"更能说明它还活着（平均会被冷启动拉高）。
    const etaTxt = (d.status === 'running' && total > 0 && d.avg_infer_ms != null)
      ? (' · 剩余约 ' + Math.max(1, Math.round((total - cur) * d.avg_infer_ms / 1000)) + ' s')
      : '';
    document.getElementById('videoMsText').innerText =
      d.avg_infer_ms != null ? ('平均 ' + d.avg_infer_ms + ' ms/帧' + etaTxt) : '';

    // 实时预览：作业运行期间每轮换一张（带时间戳破缓存）。
    const liveWrap = document.getElementById('videoLiveWrap');
    const liveImg = document.getElementById('videoLiveFrame');
    if (d.status === 'running' || d.status === 'queued') {
      if (d.preview_available) {
        liveWrap.style.display = 'block';
        liveImg.src = '/api/video/preview/' + d.job_id + '?t=' + Date.now();
      }
    } else {
      liveWrap.style.display = 'none';
    }

    if (d.status === 'failed') {
      stopVideoPolling();
      setVideoNotice('bad', '识别失败：' + (d.error || '未知原因'));
    } else if (d.status === 'cancelled') {
      stopVideoPolling();
      setVideoNotice('warn', '作业已取消，未保留半成品文件。');
    } else if (d.status === 'done' && d.has_file) {
      // 完成判定**必须以 status 为准**。曾经只判 d.has_file，而 ffmpeg 在
      // 第一帧就创建了输出文件，于是作业跑到第 6 帧就被当成"已完成"，
      // 轮询被停掉、播放器指向半成品 MP4 黑屏，界面就此冻结。
      stopVideoPolling();
      showVideoResult(d);
    }
  } catch (e) {
    // 单次查询失败不再永久停轮询：服务端在做重活时偶尔慢一拍是正常的，
    // 连续失败到阈值才判定连接断开。
    videoPollFails += 1;
    setVideoNotice('warn', '状态查询暂时失败（第 ' + videoPollFails + ' 次），正在重试…');
    if (videoPollFails >= 8) {
      stopVideoPolling();
      setVideoNotice('bad', '查询状态连续失败，已停止轮询：' + e.message);
    }
  }
}

function showVideoResult(d) {
  const wrap = document.getElementById('videoResultWrap');
  const player = document.getElementById('videoPlayer');
  const link = document.getElementById('videoDownloadLink');
  const url = '/api/video/file/' + d.job_id + '?t=' + Date.now();
  player.src = url;
  link.href = '/api/video/file/' + d.job_id + '?download=1';
  wrap.style.display = 'block';
  document.getElementById('videoPlaceholder').style.display = 'none';
  document.getElementById('videoLiveWrap').style.display = 'none';
  document.getElementById('videoEncoderText').innerText =
    (d.encoder || '') + (d.frames_written ? (' · ' + d.frames_written + ' 帧') : '');
  document.getElementById('videoStartBtn').disabled = false;
  document.getElementById('videoCancelBtn').disabled = true;
  if (d.status === 'done') {
    // mp4v 退回时浏览器放不出来，必须明说，不能让用户对着黑屏猜。
    if (d.browser_playable === false) {
      setVideoNotice('warn',
        '本次用的是 ' + (d.encoder || 'mp4v') + ' 编码，浏览器 <video> 可能无法播放（黑屏）。' +
        '请点下方「下载识别视频」用本地播放器观看。');
    } else {
      setVideoNotice('ok', '识别完成，可直接在下方播放，或下载 MP4。');
    }
  }
}

function stopVideoPolling() {
  if (videoPollTimer) { clearInterval(videoPollTimer); videoPollTimer = null; }
  document.getElementById('videoStartBtn').disabled = !videoFile;
  document.getElementById('videoCancelBtn').disabled = true;
}

async function cancelVideoJob() {
  if (!videoJobId) return;
  document.getElementById('videoCancelBtn').disabled = true;
  try {
    const r = await fetch('/api/video/cancel/' + videoJobId, { method: 'POST' });
    const d = await r.json();
    document.getElementById('videoStatusText').innerText = '正在取消 · ' + (d.status || '');
  } catch (e) {
    setVideoNotice('bad', '取消失败：' + e.message);
  }
}

/* ===================== 训练总览与实时监控 ===================== */
const TR_POLL_MS = 10000;
/* 每个 epoch 的 train_history.json 里有 16 个量（train_loss 8 个 + val 8 个），
   原来只画了 4 个，selection_score 这个真正决定 best.pt 的指标反而没画。
   2026-11-21 补全：16 个量全部可画，按"该组 run 实际有数据"过滤，
   没有数据的卡片直接不出现（而不是画一堆空白图）。 */
const TR_CHART_SPECS = [
  { key: 'loss', title: '训练总损失 Total Loss', ylabel: 'Loss', section: 'train_loss', field: 'total', maximize: false, digits: 4 },
  { key: 'selection_score', title: '选模分 (val.selection_score)', ylabel: 'Score', section: 'val', field: 'selection_score', maximize: true, digits: 4 },
  { key: 'road_iou', title: '路面 IoU (val.road_iou)', ylabel: 'IoU', section: 'val', field: 'road_iou', maximize: true, digits: 4 },
  { key: 'line_iou', title: '标线 IoU (val.line_iou)', ylabel: 'IoU', section: 'val', field: 'line_iou', maximize: true, digits: 4 },
  { key: 'line_precision', title: '标线精确率 (val.line_precision)', ylabel: 'Prec', section: 'val', field: 'line_precision', maximize: true, digits: 4 },
  { key: 'subclass_macro_iou', title: '子类宏 IoU (val.subclass_macro_iou)', ylabel: 'IoU', section: 'val', field: 'subclass_macro_iou', maximize: true, digits: 4 },
  { key: 'symbol_iou', title: '符号 IoU (val.symbol_iou)', ylabel: 'IoU', section: 'val', field: 'symbol_iou', maximize: true, digits: 4 },
  { key: 'empty_line_rate', title: '空帧率 (val.empty_line_rate)', ylabel: 'Ratio', section: 'val', field: 'empty_line_rate', maximize: false, digits: 4 },
  { key: 'loss_road', title: '路面损失 (train.road)', ylabel: 'Loss', section: 'train_loss', field: 'road', maximize: false, digits: 4 },
  { key: 'loss_line_ce', title: '标线 CE (train.line_ce)', ylabel: 'Loss', section: 'train_loss', field: 'line_ce', maximize: false, digits: 4 },
  { key: 'loss_line_tversky', title: '标线 Tversky (train.line_tversky)', ylabel: 'Loss', section: 'train_loss', field: 'line_tversky', maximize: false, digits: 4 },
  { key: 'loss_line_cldice', title: '标线 clDice (train.line_cldice)', ylabel: 'Loss', section: 'train_loss', field: 'line_cldice', maximize: false, digits: 4 },
  { key: 'loss_subclass', title: '子类损失 (train.subclass)', ylabel: 'Loss', section: 'train_loss', field: 'subclass', maximize: false, digits: 4 },
  { key: 'loss_tangent', title: '方向场损失 (train.tangent)', ylabel: 'Loss', section: 'train_loss', field: 'tangent', maximize: false, digits: 4 },
  { key: 'loss_symbol', title: '符号损失 (train.symbol)', ylabel: 'Loss', section: 'train_loss', field: 'symbol', maximize: false, digits: 4 },
  { key: 'loss_kd', title: '蒸馏损失 (train.kd)', ylabel: 'Loss', section: 'train_loss', field: 'kd', maximize: false, digits: 4 }
];
const TR_COLORS = ['#2563eb', '#d97706', '#7c3aed', '#059669', '#db2777', '#0891b2', '#dc2626', '#65a30d'];

let trRuns = [];
let trSelected = [];
let trHistoryCache = {};
let trPollTimer = null;
let trPollPaused = false;
let trStarted = false;
let trRenderSeq = 0;

function ensureTrainingStarted() {
  if (trStarted) { refreshRuns(false); return; }
  trStarted = true;
  restoreLedgerState();
  refreshRuns(false);
  startPolling();
}

function startPolling() {
  stopPolling();
  trPollTimer = setInterval(() => refreshRuns(false), TR_POLL_MS);
  trPollPaused = false;
  document.getElementById('pollToggleBtn').innerText = '暂停轮询';
  document.getElementById('pollToggleBtn').classList.remove('active');
  document.getElementById('trainPollHint').innerText = '每 10 秒自动轮询';
}
function stopPolling() {
  if (trPollTimer) { clearInterval(trPollTimer); trPollTimer = null; }
}
function togglePolling() {
  if (trPollPaused) { startPolling(); return; }
  stopPolling();
  trPollPaused = true;
  document.getElementById('pollToggleBtn').innerText = '继续轮询';
  document.getElementById('pollToggleBtn').classList.add('active');
  document.getElementById('trainPollHint').innerText = '已暂停轮询（可手动刷新）';
}

function fmtNum(v, digits) {
  if (v === null || v === undefined || Number.isNaN(v)) return '-';
  return Number(v).toFixed(digits === undefined ? 4 : digits);
}
function fmtTime(iso) {
  if (!iso) return '-';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const p = n => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}
function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

async function refreshRuns(manual) {
  try {
    const r = await fetch('/api/training/runs');
    if (!r.ok) throw new Error('训练记录读取失败 (HTTP ' + r.status + ')');
    const d = await r.json();
    trRuns = Array.isArray(d) ? d : (Array.isArray(d.runs) ? d.runs : []);
    reconcileSelection();
    renderStatusBar();
    renderRunTable();
    await renderCharts();
    if (manual) flashHint('已手动刷新 ' + new Date().toLocaleTimeString());
  } catch (e) {
    document.getElementById('trainStatusText').innerText = '训练记录读取失败：' + e.message;
    document.getElementById('trainPulse').className = 'pulse-dot failed';
  }
}
function flashHint(msg) {
  const el = document.getElementById('chartHint');
  el.innerText = msg;
  setTimeout(() => { if (el.innerText === msg) el.innerText = '指标来自 train_history.json 内部验证集；勾选左侧 run 可叠加。'; }, 4000);
}

function reconcileSelection() {
  const names = new Set(trRuns.filter(r => r.has_history !== false).map(r => r.run_name));
  trSelected = trSelected.filter(n => names.has(n));
  if (trSelected.length === 0 && trRuns.length > 0) {
    const newest = trRuns.find(r => r.has_history !== false);
    if (newest) trSelected = [newest.run_name];
  }
}

function renderStatusBar() {
  const running = trRuns.filter(r => r.status === 'running');
  const pulse = document.getElementById('trainPulse');
  const text = document.getElementById('trainStatusText');
  if (running.length > 0) {
    pulse.className = 'pulse-dot running';
    const lead = running[0];
    const prog = lead.current_epoch + '/' + (lead.target_epochs || '?');
    text.innerHTML = `正在训练：<b>${escapeHtml(lead.run_name)}</b>（epoch ${escapeHtml(prog)}`
      + (running.length > 1 ? `，另有 ${running.length - 1} 个任务在跑` : '') + '）';
  } else {
    const failed = trRuns.filter(r => r.status === 'failed').length;
    pulse.className = 'pulse-dot ' + (failed > 0 ? 'failed' : 'idle');
    text.innerText = `当前没有正在训练的任务 · 共 ${trRuns.length} 条记录`
      + (failed > 0 ? `（${failed} 条失败）` : '');
  }
}

function renderRunTable() {
  const tb = document.getElementById('runTableBody');
  if (!trRuns.length) {
    tb.innerHTML = '<tr><td colspan="14" style="color:var(--muted);">data/road_perception_models 下没有找到训练记录（无 train_history.json）</td></tr>';
    syncSelectAllBox();
    renderCountBadge();
    return;
  }
  tb.innerHTML = trRuns.map(r => {
    const sel = trSelected.includes(r.run_name);
    const noHist = r.has_history === false;
    const statusCls = noHist ? 'none' : (r.status || 'done');
    const statusTxt = noHist ? '无记录' : ({ running: '训练中', done: '已完成', failed: '失败' }[r.status] || r.status);
    const prog = r.target_epochs ? `${r.current_epoch || 0}/${r.target_epochs}` : (r.current_epoch || 0);
    const dual = r.dual_head ? ' <span class="pill done" title="双通道 (line + symbol)">dual</span>' : '';
    const canLoad = !!r.has_best_pt;
    const loadTip = canLoad ? '加载该 run 的 best.pt 到识别页' : '该 run 目录下没有 best.pt';
    const bestEp = (r.best_epoch === null || r.best_epoch === undefined || noHist)
      ? '-' : String(r.best_epoch);
    const secEp = (r.last_epoch_sec === null || r.last_epoch_sec === undefined || noHist)
      ? '-' : Number(r.last_epoch_sec).toFixed(1);
    const minTot = (r.total_elapsed_s === null || r.total_elapsed_s === undefined || noHist)
      ? '-' : (Number(r.total_elapsed_s) / 60).toFixed(1);
    const runTitle = [r.run_name, r.mode ? `mode=${r.mode}` : null,
                      (r.seed === null || r.seed === undefined) ? null : `seed=${r.seed}`,
                      r.backbone ? `backbone=${r.backbone}` : null,
                      (r.n_epochs === null || r.n_epochs === undefined) ? null : `n_epochs=${r.n_epochs}`]
                     .filter(Boolean).join(' · ');
    return `<tr class="${sel ? 'sel' : ''}">
      <td><input type="checkbox" ${sel ? 'checked' : ''} ${noHist ? 'disabled' : ''}
           onchange="toggleRun('${escapeHtml(r.run_name)}', this.checked)" /></td>
      <td class="run-cell" title="${escapeHtml(runTitle)}">
        <span class="run-name">${escapeHtml(r.run_name)}</span>${dual}</td>
      <td><span class="pill ${statusCls}">${escapeHtml(statusTxt)}</span></td>
      <td>${escapeHtml(String(prog))}</td>
      <td>${fmtNum(r.best_line_iou)}</td>
      <td>${fmtNum(r.best_road_iou)}</td>
      <td>${r.best_symbol_iou === null || r.best_symbol_iou === undefined ? '-' : fmtNum(r.best_symbol_iou)}</td>
      <td>${r.best_subclass_iou === null || r.best_subclass_iou === undefined ? '-' : fmtNum(r.best_subclass_iou)}</td>
      <td>${r.best_line_precision === null || r.best_line_precision === undefined ? '-' : fmtNum(r.best_line_precision)}</td>
      <td>${r.best_selection_score === null || r.best_selection_score === undefined ? '-' : fmtNum(r.best_selection_score)}</td>
      <td class="num">${bestEp}</td>
      <td class="num">${secEp}</td>
      <td class="num">${minTot}</td>
      <td><button class="cell-btn" title="${loadTip}" ${canLoad ? '' : 'disabled'}
           onclick="loadCustomModel('${escapeHtml(r.run_name)}')">加载</button></td>
    </tr>`;
  }).join('');
  syncSelectAllBox();
  renderCountBadge();
}

/* 全选 / 全不选：只作用于有训练记录的 run（无 record 的行本来就是 disabled，
   把它们算进"全选"会让框勾上却勾不动，属于自相矛盾的 UI）。 */
function selectableRunNames() {
  return trRuns.filter(r => r.has_history !== false).map(r => r.run_name);
}
function toggleSelectAll(checked) {
  if (checked) {
    trSelected = selectableRunNames();
  } else {
    trSelected = [];
  }
  renderRunTable();
  renderCharts();
}
function syncSelectAllBox() {
  const box = document.getElementById('selectAllRuns');
  if (!box) return;
  const names = selectableRunNames();
  const selCount = names.filter(n => trSelected.includes(n)).length;
  box.checked = names.length > 0 && selCount === names.length;
  box.indeterminate = selCount > 0 && selCount < names.length;
  box.disabled = names.length === 0;
}
function renderCountBadge() {
  const el = document.getElementById('runCountBadge');
  if (!el) return;
  const withHist = trRuns.filter(r => r.has_history !== false).length;
  const sel = trSelected.length;
  el.innerText = `共 ${trRuns.length} 条 · 有记录 ${withHist} · 已选 ${sel}`;
  renderLedgerSummary();
}

/* 收起台账后表格看不见了，这行摘要是唯一还能看到的状态来源：
   正在训练哪个 run / 到第几轮 / 已选几条。 */
function renderLedgerSummary() {
  const el = document.getElementById('ledgerSummary');
  if (!el) return;
  const running = trRuns.filter(r => r.status === 'running');
  const parts = [];
  if (running.length) {
    parts.push('训练中：' + running.map(r => {
      const prog = r.target_epochs ? ` ${r.current_epoch || 0}/${r.target_epochs}` : '';
      return r.run_name + prog;
    }).join('、'));
  } else {
    parts.push('当前没有正在训练的任务');
  }
  if (trSelected.length) parts.push(`已选 ${trSelected.length} 条`);
  el.innerText = parts.join(' · ');
}

/* 折叠状态存 localStorage：刷新页面时保持用户的选择。 */
function toggleLedger(force) {
  const body = document.getElementById('ledgerBody');
  const btn = document.getElementById('ledgerCollapseBtn');
  if (!body || !btn) return;
  const collapsed = (force === undefined)
    ? !body.classList.contains('collapsed')
    : !!force;
  body.classList.toggle('collapsed', collapsed);
  btn.innerText = collapsed ? '展开台账' : '收起台账';
  btn.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
  try { localStorage.setItem('trLedgerCollapsed', collapsed ? '1' : '0'); } catch (e) { /* 隐私模式忽略 */ }
  // 收起/展开能改变图表区高度，画布需要重算尺寸
  renderCharts();
}

function restoreLedgerState() {
  let collapsed = false;
  try { collapsed = localStorage.getItem('trLedgerCollapsed') === '1'; } catch (e) { /* ignore */ }
  if (collapsed) toggleLedger(true);
}

function toggleRun(name, checked) {
  if (checked) {
    if (!trSelected.includes(name)) trSelected.push(name);
  } else {
    trSelected = trSelected.filter(n => n !== name);
  }
  renderRunTable();
  renderCharts();
}async function fetchHistory(name) {
  if (trHistoryCache[name]) return trHistoryCache[name];
  const r = await fetch('/api/training/history?run=' + encodeURIComponent(name));
  if (!r.ok) {
    let detail = 'HTTP ' + r.status;
    try { const d = await r.json(); if (d.detail) detail = d.detail; } catch (err) { /* 非 JSON 错误体 */ }
    throw new Error(detail);
  }
  const d = await r.json();
  trHistoryCache[name] = d;
  return d;
}

function seriesOf(hist, spec) {
  const xs = [], ys = [];
  const eps = (hist && hist.epochs) || [];
  for (const rec of eps) {
    const bucket = spec.section === 'train_loss' ? rec.train_loss : rec.val;
    if (bucket && bucket[spec.field] !== null && bucket[spec.field] !== undefined) {
      xs.push(rec.epoch);
      ys.push(Number(bucket[spec.field]));
    }
  }
  return { xs, ys };
}

/* 只保留"该组 run 里至少有一条真有这个量"的卡片。
   历史臂没有 symbol / empty_line_rate / kd，若不过滤就会渲染出一排
   "该组 run 无此指标数据"的废卡，把真正有数据的图挤下去。 */
function specsWithData(histories) {
  return TR_CHART_SPECS.filter(spec =>
    histories.some(h => seriesOf(h, spec).xs.length > 0));
}

async function renderCharts() {
  const grid = document.getElementById('chartGrid');
  const seq = ++trRenderSeq;
  if (!trSelected.length) {
    grid.innerHTML = '<div class="chart-empty">还没有选中 run。左侧勾选至少一条有训练记录的 run。</div>';
    return;
  }
  const loaded = [];
  const errors = [];
  for (const name of trSelected) {
    try { loaded.push({ name, hist: await fetchHistory(name) }); }
    catch (e) { errors.push(name + '：' + e.message); }
  }
  if (seq !== trRenderSeq) return;  // 期间又有新的渲染请求，丢弃本次
  if (!loaded.length) {
    grid.innerHTML = `<div class="chart-empty">曲线加载失败：${escapeHtml(errors.join('；'))}</div>`;
    return;
  }
  const specs = specsWithData(loaded.map(e => e.hist));
  grid.innerHTML = specs.map(spec =>
    `<div class="chart-card" id="card_${spec.key}">
       <div class="chart-title">${escapeHtml(spec.title)}</div>
       <canvas id="cv_${spec.key}" height="218"></canvas>
       <div class="chart-tip" id="tip_${spec.key}"></div>
     </div>`).join('');
  specs.forEach(spec => drawChart(spec, loaded));
  if (errors.length) flashHint('部分 run 加载失败：' + errors.join('；'));
}

function niceRange(lo, hi) {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [0, 1];
  if (hi - lo < 1e-9) { hi = lo + Math.max(Math.abs(lo) * 0.08, 0.02); lo = lo - Math.max(Math.abs(lo) * 0.08, 0.02); }
  const pad = (hi - lo) * 0.1;
  return [lo - pad, hi + pad];
}

function drawChart(spec, loaded) {
  const canvas = document.getElementById('cv_' + spec.key);
  const card = document.getElementById('card_' + spec.key);
  const tip = document.getElementById('tip_' + spec.key);
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || 520;
  const cssH = 218;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const padL = 52, padR = 12, padT = 12, padB = 30;
  const plotW = Math.max(10, cssW - padL - padR);
  const plotH = Math.max(10, cssH - padT - padB);

  const series = loaded.map((entry, i) => ({
    name: entry.name,
    color: TR_COLORS[i % TR_COLORS.length],
    ...seriesOf(entry.hist, spec)
  })).filter(s => s.xs.length > 0);

  if (!series.length) {
    ctx.fillStyle = '#6b7280';
    ctx.font = '12px "Segoe UI", "Microsoft YaHei", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('该组 run 无此指标数据', cssW / 2, cssH / 2);
    return;
  }

  let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
  series.forEach(s => {
    s.xs.forEach(x => { if (x < xMin) xMin = x; if (x > xMax) xMax = x; });
    s.ys.forEach(y => { if (y < yMin) yMin = y; if (y > yMax) yMax = y; });
  });
  if (xMin === xMax) { xMin -= 1; xMax += 1; }
  const [yLo, yHi] = (spec.section === 'val' && spec.field.endsWith('_iou'))
    ? [Math.max(-0.02, yMin - (yMax - yMin) * 0.12 - 0.01), Math.min(1.04, yMax + (yMax - yMin) * 0.12 + 0.01)]
    : niceRange(yMin, yMax);
  const xOf = x => padL + (x - xMin) / (xMax - xMin) * plotW;
  const yOf = y => padT + (1 - (y - yLo) / (yHi - yLo)) * plotH;

  // 网格 + 坐标轴
  ctx.strokeStyle = 'rgba(227,230,236,1)';
  ctx.lineWidth = 1;
  ctx.font = '10.5px Consolas, "Segoe UI", sans-serif';
  ctx.fillStyle = '#6b7280';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  const yTicks = 5;
  for (let i = 0; i <= yTicks; i++) {
    const v = yLo + (yHi - yLo) * i / yTicks;
    const y = Math.round(yOf(v)) + 0.5;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + plotW, y); ctx.stroke();
    ctx.fillText(spec.field.endsWith('_iou') ? v.toFixed(2) : v.toFixed(3), padL - 7, y);
  }
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  const xTicks = Math.min(8, Math.max(2, Math.floor(plotW / 70)));
  for (let i = 0; i <= xTicks; i++) {
    const v = xMin + (xMax - xMin) * i / xTicks;
    const x = Math.round(xOf(v)) + 0.5;
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
    ctx.fillText(String(Math.round(v)), x, padT + plotH + 7);
  }
  ctx.strokeStyle = '#cbd5e1';
  ctx.strokeRect(padL + 0.5, padT + 0.5, plotW, plotH);

  // 每个 run 的选模最佳 epoch 竖虚线
  series.forEach(s => {
    const hist = loaded.find(e => e.name === s.name).hist;
    const sel = seriesOf(hist, { section: 'val', field: 'selection_score' });
    let bestEp = null;
    if (sel.xs.length) {
      let bi = 0;
      for (let i = 1; i < sel.ys.length; i++) if (sel.ys[i] > sel.ys[bi]) bi = i;
      bestEp = sel.xs[bi];
    } else {
      let bi = 0;
      for (let i = 1; i < s.ys.length; i++) if (s.ys[i] > s.ys[bi]) bi = i;
      bestEp = s.xs[bi];
    }
    ctx.save();
    ctx.setLineDash([2, 4]);
    ctx.strokeStyle = s.color + '66';
    ctx.beginPath();
    ctx.moveTo(xOf(bestEp), padT);
    ctx.lineTo(xOf(bestEp), padT + plotH);
    ctx.stroke();
    ctx.restore();
  });

  // 折线 + 数据点
  series.forEach(s => {
    ctx.strokeStyle = s.color;
    ctx.fillStyle = s.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    s.xs.forEach((x, i) => {
      const px = xOf(x), py = yOf(s.ys[i]);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
    s.xs.forEach((x, i) => {
      ctx.beginPath();
      ctx.arc(xOf(x), yOf(s.ys[i]), 2.2, 0, Math.PI * 2);
      ctx.fill();
    });
  });

  // 图内图例（2026-11-21：全选后最多 13 条 run，单列纵向会溢出画布并压住曲线。
  // 改成按可用宽度分栏的网格，并在文字后画一层半透明白底；超过 3 行时只画
  // 与画布等高的行数，其余用 "+N" 收尾——图例是辅助信息，不该盖住数据。）
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.font = '11px "Segoe UI", "Microsoft YaHei", sans-serif';
  const LEG_ROW_H = 14;
  const LEG_COL_W = 128;
  const legAvailW = Math.max(120, plotW - 16);
  const legCols = Math.max(1, Math.floor(legAvailW / LEG_COL_W));
  const legMaxRows = Math.max(1, Math.floor((plotH - 12) / LEG_ROW_H));
  const legSlots = legCols * legMaxRows;
  const legShown = series.length <= legSlots ? series : series.slice(0, Math.max(0, legSlots - 1));
  const legRows = Math.ceil((legShown.length + (legShown.length < series.length ? 1 : 0)) / legCols);
  const legW = Math.min(legAvailW, legCols * LEG_COL_W);
  if (legShown.length) {
    ctx.fillStyle = 'rgba(255,255,255,0.86)';
    ctx.fillRect(padL + 4, padT + 3, legW + 10, legRows * LEG_ROW_H + 4);
  }
  legShown.forEach((s, i) => {
    const col = i % legCols;
    const row = Math.floor(i / legCols);
    const lx = padL + 8 + col * LEG_COL_W;
    const ly = padT + 5 + row * LEG_ROW_H;
    ctx.fillStyle = s.color;
    ctx.fillRect(lx, ly + 3, 9, 3);
    ctx.fillStyle = '#334155';
    let label = s.name;
    if (label.length > 18) label = label.slice(0, 17) + '…';
    ctx.fillText(label, lx + 13, ly);
  });
  if (legShown.length < series.length) {
    const i = legShown.length;
    const col = i % legCols;
    const row = Math.floor(i / legCols);
    ctx.fillStyle = '#6b7280';
    ctx.fillText(`+${series.length - legShown.length} 条`, padL + 8 + col * LEG_COL_W, padT + 5 + row * LEG_ROW_H);
  }

  // 悬停读数：找最近 epoch，再按像素距离取最近的点
  canvas.onmousemove = ev => {
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    if (mx < padL - 4 || mx > padL + plotW + 4 || my < padT - 4 || my > padT + plotH + 4) {
      tip.style.display = 'none';
      return;
    }
    const epochF = xMin + (mx - padL) / plotW * (xMax - xMin);
    let best = null;
    series.forEach(s => {
      s.xs.forEach((x, i) => {
        const dist = Math.abs(xOf(x) - mx) + Math.abs(yOf(s.ys[i]) - my) * 0.35;
        if (!best || dist < best.dist) best = { dist, s, x, y: s.ys[i] };
      });
    });
    if (!best) { tip.style.display = 'none'; return; }
    const rows = [`<div style="color:#94a3b8;margin-bottom:3px;">Epoch ${best.x} · ${escapeHtml(spec.title)}</div>`];
    series.forEach(s => {
      const idx = s.xs.indexOf(best.x);
      if (idx >= 0) {
        rows.push(`<div class="tip-row"><span style="display:inline-block;width:9px;height:3px;background:${s.color};"></span>`
          + `<span>${escapeHtml(s.name)}</span><b style="margin-left:6px;">${s.ys[idx].toFixed(spec.digits)}</b></div>`);
      }
    });
    tip.innerHTML = rows.join('');
    tip.style.display = 'block';
    const tipW = tip.offsetWidth;
    let tx = mx + 14;
    if (tx + tipW > cssW - 6) tx = Math.max(4, mx - tipW - 14);
    tip.style.left = tx + 'px';
    tip.style.top = Math.max(4, my - 12) + 'px';
  };
  canvas.onmouseleave = () => { tip.style.display = 'none'; };
}

async function loadCustomModel(runName) {
  try {
    const r = await fetch('/api/model/load_custom', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ run_name: runName })
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || ('HTTP ' + r.status));
    // 关键：选中 custom，否则下一次识别会静默回落到 flagship
    const opt = document.getElementById('customVariantOpt');
    opt.disabled = false;
    opt.innerText = `自定义：${d.run_name} (${d.backbone || '?'})`;
    opt.value = 'custom';
    document.getElementById('modelVariant').value = 'custom';
    document.getElementById('modelStatus').innerText = d.model_info || ('Custom [' + d.run_name + ']');
    switchPage('recog');
    alert(`已加载 run「${d.run_name}」到识别页\nbackbone: ${d.backbone || '?'}\n权重: ${d.path}`);
  } catch (e) {
    alert('加载失败：' + e.message);
  }
}

async function exportPlot(format) {
  const btnPng = document.getElementById('exportPngBtn');
  const btnSvg = document.getElementById('exportSvgBtn');
  const meta = document.getElementById('exportMeta');
  if (!trSelected.length) { alert('请先勾选至少一个 run'); return; }
  btnPng.disabled = true; btnSvg.disabled = true;
  meta.innerText = '正在调用 Matplotlib 渲染...';
  try {
    const r = await fetch('/api/training/export_plot', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ runs: trSelected, format: format })
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || ('HTTP ' + r.status));
    const wrap = document.getElementById('exportPreviewWrap');
    const img = document.getElementById('exportPreviewImg');
    if (format === 'png') {
      img.src = d.data_uri;
      img.style.display = 'block';
    } else {
      // SVG：浏览器可直接把 data URI 当图片渲染，矢量在页面内仍清晰
      img.src = d.data_uri;
      img.style.display = 'block';
    }
    wrap.style.display = 'block';
    const link = document.getElementById('exportDownloadLink');
    link.href = d.data_uri;
    link.download = d.filename || ('training_' + format + '.' + format);
    link.innerText = '下载 ' + (d.filename || ('training.' + format));
    meta.innerText = `已生成 ${d.format.toUpperCase()}（${(d.size_bytes / 1024).toFixed(1)} KB）· ${d.rel_path}`;
  } catch (e) {
    meta.innerText = '导出失败：' + e.message;
  } finally {
    btnPng.disabled = false; btnSvg.disabled = false;
  }
}

initSamples();
applyHashRoute();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# 视频流识别（Phase 3-A）
# ---------------------------------------------------------------------------
# 设计要点：
#
# 1. **GPU 线程安全**：uvicorn 单进程下，视频后台线程与单图页会同时碰同一个
#    RoadRecognizer。``_ensure_cq_loaded`` 会改写 ``rec.config``（frozen
#    dataclass，整体替换），两个线程交错时可能拿到对方刚设的阈值。这里用一把
#    模块级锁，按**帧**加锁——每帧几十毫秒就释放，单图页最多等一帧，不会卡死。
# 2. **浏览器可播**：OpenCV 的 ``mp4v`` 写出的是 MPEG-4 Part 2，Chrome/Edge
#    的 ``<video>`` **播不了（黑屏）**。优先用 imageio_ffmpeg 的二进制转
#    H.264 + yuv420p + faststart；两者都不可用时退回 mp4v，并在前端明确提示
#    只能下载后本地播放，绝不静默黑屏。

_GPU_LOCK = threading.Lock()

_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
_VIDEO_MAX_BYTES = 200 * 1024 * 1024
_JOB_ID_RE = re.compile(r"^[a-f0-9]{12}$")


def _ffmpeg_exe() -> str | None:
    """返回可用的 libx264 ffmpeg 路径，没有则 None。"""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        return exe if exe and Path(exe).is_file() else None
    except Exception:
        return None


def _video_jobs_root(viz_root: Path) -> tuple[Path, Path]:
    return (viz_root / "video_inputs", viz_root / "video_outputs")


def _encode_video(
    produce,
    fps: float,
    out_path: Path,
    ffmpeg_exe: str | None,
) -> tuple[bool, str, int]:
    """把逐帧画面写成浏览器可播的 MP4。

    ``produce(emit)`` 由调用方驱动推理循环，每产出一帧调用一次 ``emit(rgb)``。
    编码器**在第一帧到达时才确定输出尺寸**——否则调用方得先白跑一帧探尺寸。

    返回 ``(playable_in_browser, note, n_frames)``。
    """
    captured: dict = {"n": 0, "size": None}

    if ffmpeg_exe:
        proc_box: dict = {"p": None}

        def emit(rgb: np.ndarray) -> None:
            rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
            if proc_box["p"] is None:
                h, w = rgb.shape[:2]
                captured["size"] = (w, h)
                cmd = [
                    ffmpeg_exe, "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(out_path),
                ]
                proc_box["p"] = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            proc = proc_box["p"]
            assert proc.stdin is not None
            proc.stdin.write(rgb.tobytes())
            captured["n"] += 1

        try:
            produce(emit)
            proc = proc_box["p"]
            if proc is None:
                return False, "没有任何帧产出", 0
            if proc.stdin is not None:
                proc.stdin.close()
            err = (proc.stderr.read().decode("utf-8", errors="replace")
                   if proc.stderr else "")
            rc = proc.wait(timeout=300)
            ok_file = out_path.is_file() and out_path.stat().st_size > 0
            if rc != 0 or not ok_file:
                return False, f"ffmpeg 失败 rc={rc}: {err.strip()[:200]}", captured["n"]
            return True, "H.264 (libx264, yuv420p, faststart)", captured["n"]
        except Exception as exc:  # noqa: BLE001 - 失败必须有可读说明
            if proc_box["p"] is not None:
                proc_box["p"].kill()
            return False, f"ffmpeg 编码异常: {exc}", captured["n"]

    # 次选 avc1，最后 mp4v。两者都要预先知道尺寸，所以第一帧到了才建 writer。
    for fourcc_name in ("avc1", "mp4v"):
        holder: dict = {"w": None}

        def emit(rgb: np.ndarray, _h=holder, _f=fourcc_name) -> None:
            rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
            if _h["w"] is None:
                h, w = rgb.shape[:2]
                vw = cv2.VideoWriter(str(out_path),
                                     cv2.VideoWriter_fourcc(*_f), fps, (w, h))
                if not vw.isOpened():
                    _h["w"] = False
                    return
                _h["w"] = vw
                captured["size"] = (w, h)
            vw = _h["w"]
            if vw is False:
                return
            vw.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            captured["n"] += 1

        try:
            produce(emit)
        finally:
            if holder["w"] not in (None, False):
                holder["w"].release()
        if holder["w"] is False:
            captured["n"] = 0
            continue
        if out_path.is_file() and out_path.stat().st_size > 0:
            if fourcc_name == "avc1":
                return True, "H.264 (avc1)", captured["n"]
            return False, ("MPEG-4 Part 2 (mp4v) — 浏览器可能无法播放，"
                           "请下载后用本地播放器观看"), captured["n"]
        captured["n"] = 0
    return False, "没有可用的视频编码器", 0


def _run_video_job(
    *,
    job_id: str,
    src_path: Path,
    out_path: Path,
    recognizer: "RoadRecognizer",
    line_thresh: float,
    long_side: int,
    frame_stride: int,
    max_frames: int,
    temporal_ema: bool,
    ema_alpha: float,
    motion_align: bool,
    show_paint: bool,
    state: dict,
) -> None:
    """后台线程主体：逐帧推理、渲染、编码。任何异常都落到 status=failed。"""
    state["status"] = "running"
    cap = None
    try:
        if state.get("cancelled"):
            state["status"] = "cancelled"
            state["error"] = "用户取消"
            return
        cap = cv2.VideoCapture(str(src_path))
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频: {src_path.name}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps_src = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not (fps_src > 0.0) or not math.isfinite(fps_src) or fps_src > 240.0:
            fps_src = 25.0
        stride = max(1, int(frame_stride))
        budget = max(1, int(max_frames))
        estimate = min(budget, max(1, total // stride)) if total > 0 else budget
        state["total_frames"] = int(estimate)
        # 输出帧率按抽帧步长折算，保证播放速度与原始视频一致。
        fps_out = max(1.0, fps_src / float(stride))

        tracker = None
        if temporal_ema:
            from road_perception import TemporalRoadTracker
            tracker = TemporalRoadTracker(
                recognizer, ema_alpha=float(ema_alpha), motion_align=bool(motion_align)
            )

        infer_ms: list[float] = []
        counters = {"in": 0, "out": 0}

        # 本 job 的推理配置。frozen dataclass，整体替换。
        # 注意：不能只在开跑前设一次——单图页每次请求都会整体覆盖 rec.config，
        # 视频跑到一半被覆盖后就会用上别人的阈值/分辨率。所以每帧都在锁内
        # 重新写一遍（重建一个 frozen dataclass 的代价可以忽略）。
        video_cfg = RoadPerceptionConfig(
            backbone=recognizer.model.backbone_name,
            fpn_channels=recognizer.model.fpn_channels,
            infer_long_side=int(long_side),
            line_prob_threshold=float(line_thresh),
            use_half=recognizer.use_half,
        )

        def produce(emit) -> None:
            while counters["out"] < budget:
                if state.get("cancelled"):
                    break
                ok, bgr = cap.read()
                if not ok:
                    break
                take = (counters["in"] % stride) == 0
                counters["in"] += 1
                if not take:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                t0 = time.perf_counter()
                # 按帧加锁：视频线程与单图页共用同一个 recognizer 实例。
                with _GPU_LOCK:
                    recognizer.config = video_cfg
                    if tracker is not None:
                        out = tracker.process_frame(rgb)
                    else:
                        out = recognizer.recognize(rgb)
                infer_ms.append((time.perf_counter() - t0) * 1000.0)
                overlay = render_perception_overlay(
                    rgb, out, draw_road_fill=True,
                    draw_paint_fill=show_paint, show_labels=False)
                # 实时预览帧：让用户立刻看到推理在进行，而不是对着黑屏
                # 播放器等两分钟（2026-11-24 实报的"卡住"就是这个体验）。
                # 降到 480 长边 + q=72，实测编码约 2 ms，不影响吞吐。
                try:
                    oh, ow = overlay.shape[:2]
                    pscale = min(1.0, 480.0 / float(max(oh, ow)))
                    preview = overlay if pscale >= 0.999 else cv2.resize(
                        overlay, (max(16, int(round(ow * pscale))),
                                  max(16, int(round(oh * pscale)))),
                        interpolation=cv2.INTER_AREA)
                    ok_jpg, buf = cv2.imencode(
                        ".jpg", cv2.cvtColor(preview, cv2.COLOR_RGB2BGR),
                        [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                    if ok_jpg:
                        state["preview_jpeg"] = buf.tobytes()
                except cv2.error:
                    pass   # 预览失败绝不能影响主流程
                counters["out"] += 1
                state["current_frame"] = int(counters["out"])
                state["avg_infer_ms"] = round(float(np.mean(infer_ms)), 1)
                emit(overlay)

        playable, note, n_written = _encode_video(
            produce, fps_out, out_path, _ffmpeg_exe())

        state["browser_playable"] = bool(playable)
        state["encoder"] = note
        state["frames_written"] = int(n_written)
        state["model_arm"] = Path(str(getattr(recognizer, "checkpoint_path", "")
                                      or "no-checkpoint")).parent.name or "no-checkpoint"
        if state.get("cancelled"):
            state["status"] = "cancelled"
            state["error"] = "用户取消"
        elif n_written <= 0:
            state["status"] = "failed"
            state["error"] = f"没有产出任何帧（{note}）"
        else:
            state["status"] = "done"
            state["output_path"] = str(out_path)
    except Exception as exc:  # noqa: BLE001 - 后台线程不能让异常静默丢失
        state["status"] = "failed"
        state["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if cap is not None:
            cap.release()
        # 取消时清理未完成的输出，避免留下半截文件被当成成品。
        if state.get("status") == "cancelled" and out_path.is_file():
            try:
                out_path.unlink()
            except OSError:
                pass


def create_studio_app(
    cq_ckpt: Path | None = None,
    legacy_ckpt: Path = DEFAULT_LEGACY_CKPT,
    models_dir: Path | None = None,
    viz_dir: Path | None = None,
    v3c_ckpt: Path | None = None,
    v4_ckpt: Path | None = None,
    v4fast_ckpt: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="CQ-RoadNet Studio")
    run_root = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    viz_root = Path(viz_dir) if viz_dir is not None else DEFAULT_VIZ_DIR
    samples = _discover_builtin_samples()
    sample_map = {s["id"]: s for s in samples}
    flagship_ckpt = Path(cq_ckpt) if cq_ckpt is not None else default_flagship_ckpt()
    # 可注入（与 cq_ckpt 同构），这样测试不必依赖本机是否存在那 103 MB 权重。
    cn_v3c_ckpt = Path(v3c_ckpt) if v3c_ckpt is not None else DEFAULT_V3C_CKPT
    cn_v4_ckpt = Path(v4_ckpt) if v4_ckpt is not None else DEFAULT_V4_CKPT
    cn_v4fast_ckpt = (Path(v4fast_ckpt) if v4fast_ckpt is not None
                      else DEFAULT_V4_FAST_CKPT)

    state: dict[str, object] = {
        "flagship": None, "flagship_mtime": 0.0,
        "v3c": None, "v3c_mtime": 0.0,
        "v4": None, "v4_mtime": 0.0,
        "v4fast": None, "v4fast_mtime": 0.0,
        "joint": None, "joint_mtime": 0.0,
        "fast": None, "fast_mtime": 0.0,
        "custom": None, "custom_mtime": 0.0, "custom_path": None,
        "legacy": None,
    }

    def _ckpt_for(variant: str) -> tuple[str, Path]:
        """Resolve a dropdown value to (cache key, checkpoint path).

        `stage8`/`flagship` are both the compliant Stage 8 model; `v3c` is the
        CN-Road-V3c arm (best external line/night IoU of the round, but trained
        with RLMD in the pool, so internal-research only -- it never becomes the
        flagship); `v4` is the CN-Road-V4 arm, which added CeyMo symbol
        supervision: it recovered arrows/crosswalks substantially (0.0803 ->
        0.2062 and 0.4343 -> 0.4885) but still *missed* the frozen 0.25 / 0.50
        acceptance thresholds, so it is kept for side-by-side inspection only and
        is explicitly not accepted; `v4fast` is the Phase 3-B real-time student
        distilled from a frozen V4 teacher (resnet18/96): same full-marking
        capability in a real-time architecture, internal-research only for the
        same RLMD reason as V4; `joint` is the older RLMD-trained reference
        kept for side-by-side demos; `fast` is the older distilled runtime model
        (``cq_fast_s42``, four-output legacy head -- no symbol channel);
        `custom` is whatever run the training dashboard last loaded (see
        ``/api/model/load_custom``). Each non-flagship arm falls back to the
        flagship path when its file is absent, and shares the flagship cache
        slot in that case -- the resolved weights are identical, so a separate
        entry would just load the same file twice.
        """
        if variant == "custom":
            custom_path = state.get("custom_path")
            if custom_path:
                resolved = Path(str(custom_path))
                if resolved.is_file():
                    return "custom", resolved
            # custom 未加载或文件被删：显式回落，避免静默拿到别的模型名
            return "flagship", flagship_ckpt
        if variant == "v3c" and cn_v3c_ckpt.is_file():
            return "v3c", cn_v3c_ckpt
        if variant == "v4" and cn_v4_ckpt.is_file():
            return "v4", cn_v4_ckpt
        if variant == "v4fast" and cn_v4fast_ckpt.is_file():
            return "v4fast", cn_v4fast_ckpt
        if variant == "fast" and DEFAULT_FAST_CKPT.is_file():
            return "fast", DEFAULT_FAST_CKPT
        if variant == "joint" and DEFAULT_CQ_CKPT.is_file():
            return "joint", DEFAULT_CQ_CKPT
        return "flagship", flagship_ckpt

    def _ensure_cq_loaded(variant: str = "stage8") -> RoadRecognizer:
        key, target_p = _ckpt_for(variant)
        cur_mtime = target_p.stat().st_mtime if target_p.is_file() else -1.0
        if state[key] is None or cur_mtime != state[f"{key}_mtime"]:
            if target_p.is_file():
                # C4 桥接：既有权重没有 symbol_head 时也要能载入（见函数 docstring）。
                state[key] = _load_recognizer_tolerant(target_p)
            else:
                state[key] = RoadRecognizer(
                    config=RoadPerceptionConfig(backbone="resnet18", fpn_channels=64, use_half=False),
                    pretrained_backbone=False,
                )
            state[f"{key}_mtime"] = cur_mtime
        return state[key]  # type: ignore[return-value]

    _ensure_cq_loaded("stage8")
    if legacy_ckpt.is_file():
        state["legacy"] = Segmenter(model_path=legacy_ckpt)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return _HTML_PAGE

    @app.get("/api/samples")
    def get_samples():
        rec = _ensure_cq_loaded("stage8")
        cur_samples = _discover_builtin_samples()
        sample_map.clear()
        sample_map.update({s["id"]: s for s in cur_samples})
        # Report the actual weights directory, not just the architecture: the
        # Stage 8 / CQ-Joint / CQ-Fast arms are all MiT-B2, so the backbone name
        # alone cannot tell a viewer which model produced the picture.
        arm = flagship_ckpt.parent.name if flagship_ckpt.is_file() else "no-checkpoint"
        tag = (f"CQ-RoadNet [{arm}] ({rec.model.backbone_name}, "
               f"{rec.device.upper()})")
        return {"model_info": tag, "samples": [{"id": s["id"], "label": s["label"]} for s in cur_samples]}

    # ------------------------------------------------------------------
    # 训练总览与实时监控 API
    # ------------------------------------------------------------------

    def _scan_runs() -> list[dict]:
        """扫描 ``<models_dir>/*/``（仅一层，绝不递归），按 mtime 倒序。

        有 ``train_history.json`` 的目录解析出完整指标；没有历史的目录（实验
        容器或中断的 run）也列出，但标 ``has_history=False`` 由前端显示"无记录"，
        这样一条坏记录不会让其它 run 消失。
        """
        curves = _curves()
        found: list[tuple[float, Path]] = []
        if run_root.is_dir():
            for entry_path in run_root.iterdir():
                if not entry_path.is_dir():
                    continue
                hist_path = entry_path / "train_history.json"
                stamp = hist_path.stat().st_mtime if hist_path.is_file() else entry_path.stat().st_mtime
                found.append((stamp, entry_path))
        found.sort(key=lambda item: item[0], reverse=True)

        runs: list[dict] = []
        for mtime, run_dir in found:
            run_name = run_dir.name
            hist_path = run_dir / "train_history.json"
            best_pt = run_dir / "best.pt"
            has_history = hist_path.is_file()
            entry: dict = {
                "run_name": run_name,
                "status": "done",
                "backbone": None,
                "dual_head": False,
                "current_epoch": 0,
                "target_epochs": None,
                "best_line_iou": None,
                "best_road_iou": None,
                "best_symbol_iou": None,
                # 2026-11-21 台账扩容：归一化层早就算出了这些量，只是没透传。
                # 全部来自 train_history.json 的既有字段，不引入新测量口径，
                # 因此不与 Stage 6/7/8 的历史数字冲突。
                "n_epochs": None,
                "best_epoch": None,
                "best_epoch_metric": None,
                "best_selection_score": None,
                "best_subclass_iou": None,
                "best_line_precision": None,
                "mean_empty_line_rate": None,
                "last_epoch_sec": None,
                "total_elapsed_s": None,
                "metrics": None,
                "mode": None,
                "seed": None,
                "has_best_pt": best_pt.is_file(),
                "has_history": has_history,
                "updated_at": _iso_mtime(hist_path.stat().st_mtime if has_history else mtime),
            }
            if not has_history:
                # 无训练记录：状态字段保持三值契约里的 done，靠 has_history 区分，
                # 不伪造指标（best_* 一律 None）。
                runs.append(entry)
                continue
            parsed: dict | None = None
            try:
                parsed = curves.load_run(run_root, run_name)
            except (OSError, ValueError) as exc:
                # 坏文件不隐藏：标成 failed 并给出原因（不吞异常）。
                entry["status"] = "failed"
                entry["error"] = f"{type(exc).__name__}: {exc}"
            if parsed is not None:
                entry.update({
                    "status": parsed["status"],
                    "backbone": parsed["backbone"],
                    "dual_head": parsed["dual_head"],
                    "current_epoch": parsed["current_epoch"],
                    "target_epochs": parsed["target_epochs"],
                    "updated_at": parsed["updated_at"] or entry["updated_at"],
                })
                for metric_key, field in (
                    ("line_iou", "best_line_iou"),
                    ("road_iou", "best_road_iou"),
                    ("symbol_iou", "best_symbol_iou"),
                    ("subclass_macro_iou", "best_subclass_iou"),
                    ("line_precision", "best_line_precision"),
                ):
                    _, values = curves.extract_pairs(parsed, "val", metric_key)
                    entry[field] = max(values) if values else None
                entry["n_epochs"] = parsed["n_epochs"]
                entry["best_selection_score"] = parsed["best_selection_score"]
                entry["metrics"] = parsed["metrics"]
                best_ep, best_key = curves.best_epoch_of(parsed)
                entry["best_epoch"] = best_ep
                entry["best_epoch_metric"] = best_key
                # 每 epoch 耗时取最后一条有记录的 sec（前期含 CUDA 预热，不具代表性）。
                secs = [rec["sec"] for rec in parsed["records"]
                        if rec.get("sec") is not None]
                entry["last_epoch_sec"] = round(secs[-1], 1) if secs else None
                entry["total_elapsed_s"] = (
                    round(sum(secs), 1) if secs else None)
                _, empty_vals = curves.extract_pairs(
                    parsed, "val", "empty_line_rate")
                entry["mean_empty_line_rate"] = (
                    round(sum(empty_vals) / len(empty_vals), 4)
                    if empty_vals else None)
                entry["mode"] = parsed.get("mode")
                entry["seed"] = parsed.get("seed")
            runs.append(entry)
        return runs

    @app.get("/api/training/runs")
    def api_training_runs() -> list[dict]:
        return _scan_runs()

    @app.get("/api/training/history")
    def api_training_history(run: str = ""):
        try:
            run_name = _safe_run_name(run)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        curves = _curves()
        try:
            parsed = curves.load_run(run_root, run_name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "run_name": parsed["run_name"],
            "status": parsed["status"],
            "backbone": parsed["backbone"],
            "dual_head": parsed["dual_head"],
            "current_epoch": parsed["current_epoch"],
            "target_epochs": parsed["target_epochs"],
            "best_selection_score": parsed["best_selection_score"],
            "updated_at": parsed["updated_at"] or _iso_mtime(parsed["mtime"]),
            "source_key": parsed["source_key"],
            "metrics": parsed["metrics"],
            "has_symbol_iou": parsed["has_symbol_iou"],
            "epochs": parsed["records"],
        }

    @app.post("/api/training/export_plot")
    def api_training_export_plot(req: ExportPlotRequest):
        fmt = (req.format or "png").strip().lower()
        if fmt not in ("png", "svg"):
            raise HTTPException(status_code=400, detail="format 只支持 png 或 svg")
        if not req.runs:
            raise HTTPException(status_code=400, detail="runs 不能为空")
        curves = _curves()
        names: list[str] = []
        for raw in req.runs:
            try:
                names.append(_safe_run_name(raw))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        entries: list[tuple[str, dict]] = []
        for name in names:
            try:
                parsed = curves.load_run(run_root, name)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            entries.append((parsed["run_name"], parsed))

        joined = "_".join(names)
        if len(joined) <= 80:
            stem = joined
        else:
            # 确定性短名：PYTHONHASHSEED 随机化后内置 hash() 每次进程都不同，
            # 会让同名导出产生无法复现的文件名，所以用 sha1。
            digest = hashlib.sha1("|".join(names).encode("utf-8")).hexdigest()[:10]
            stem = f"{joined[:50]}_{digest}"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"training_{stem}_{stamp}.{fmt}"
        out_path = viz_root / filename
        try:
            fig = curves.build_comparison_figure(entries, single_run=len(entries) == 1)
            curves.save_figure(fig, out_path, fmt=fmt, dpi=210)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=500, detail=f"绘图失败: {exc}") from exc

        payload = out_path.read_bytes()
        mime = "image/png" if fmt == "png" else "image/svg+xml"
        data_uri = f"data:{mime};base64," + base64.b64encode(payload).decode("ascii")
        try:
            rel_path = out_path.relative_to(ROOT).as_posix()
        except ValueError:
            rel_path = str(out_path)
        return {
            "format": fmt,
            "filename": filename,
            "rel_path": rel_path,
            "abs_path": str(out_path),
            "size_bytes": len(payload),
            "runs": names,
            "data_uri": data_uri,
        }

    @app.post("/api/model/load_custom")
    def api_model_load_custom(req: LoadCustomRequest):
        try:
            run_name = _safe_run_name(req.run_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        ckpt = run_root / run_name / "best.pt"
        if not ckpt.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"run {run_name!r} 没有 best.pt: {ckpt}",
            )
        # 先在不改 state 的前提下加载成功，再写入 —— 坏权重不会把面板弄挂。
        try:
            recognizer = _load_recognizer_tolerant(ckpt)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            raise HTTPException(
                status_code=500,
                detail=f"加载 {ckpt.name} 失败: {type(exc).__name__}: {exc}",
            ) from exc
        state["custom"] = recognizer
        state["custom_path"] = str(ckpt)
        state["custom_mtime"] = ckpt.stat().st_mtime
        return {
            "run_name": run_name,
            "variant": "custom",
            "backbone": recognizer.model.backbone_name,
            "fpn_channels": recognizer.model.fpn_channels,
            "param_count": int(sum(p.numel() for p in recognizer.model.parameters())),
            "size_bytes": ckpt.stat().st_size,
            "path": str(ckpt),
            "device": recognizer.device,
            "model_info": f"CQ-RoadNet [{run_name}] ({recognizer.model.backbone_name}, {recognizer.device.upper()})",
        }

    @app.post("/api/recognize")
    async def api_recognize(
        file: UploadFile | None = File(default=None),
        sample_id: str = Form(default=""),
        model_variant: str = Form(default="flagship"),
        line_thresh: float = Form(default=0.54),
        long_side: int = Form(default=768),
        tta: str = Form(default="0"),
        show_paint: str = Form(default="1"),
        group_dashed: str = Form(default="1"),
        show_labels: str = Form(default="0"),
    ):
        rgb: np.ndarray | None = None
        if file is not None:
            raw = await file.read()
            bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        elif sample_id in sample_map:
            meta = sample_map[sample_id]
            if meta["kind"] == "npz":
                with np.load(meta["path"], allow_pickle=False) as z:
                    key = "frame" if "frame" in z.files else ("colour" if "colour" in z.files else "rgb")
                    rgb = np.asarray(z[key], dtype=np.uint8)
            else:
                bgr = cv2.imread(meta["path"], cv2.IMREAD_COLOR)
                if bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if rgb is None:
            raise HTTPException(status_code=400, detail="请上传有效道路图片或选择内置测试样本")

        # 限制超高分辨率预览图宽度以加快 Web Base64 传输
        if max(rgb.shape[:2]) > 1280:
            sc = 1280.0 / float(max(rgb.shape[:2]))
            rgb = cv2.resize(rgb, (int(round(rgb.shape[1] * sc)), int(round(rgb.shape[0] * sc))), interpolation=cv2.INTER_AREA)

        rec = _ensure_cq_loaded(model_variant)
        # 回报**实际服务这次推理**的权重目录。之前 modelStatus 只在页面初始化时
        # 写一次旗舰名，切到别的档位后仍然显示 Stage-8，等于把结果挂到错的臂上。
        served_key, served_ckpt = _ckpt_for(model_variant)
        served_arm = (served_ckpt.parent.name if served_ckpt.is_file()
                      else "no-checkpoint")
        model_info = (f"CQ-RoadNet [{served_arm}] "
                      f"({rec.model.backbone_name}, {rec.device.upper()})")
        eff_long_side = 512 if (model_variant == "fast" and int(long_side) == 768) else int(long_side)
        # 与视频后台线程共用同一个 recognizer：配置改写 + 推理必须整段互斥。
        # 视频线程也是按帧加锁，所以单图页最多等一帧（几十毫秒），不会卡死。
        with _GPU_LOCK:
            rec.config = RoadPerceptionConfig(
                backbone=rec.model.backbone_name,
                fpn_channels=rec.model.fpn_channels,
                infer_long_side=eff_long_side,
                line_prob_threshold=float(line_thresh),
                use_tta_flip=(tta == "1"),
                group_dashed_lanes=(group_dashed == "1"),
                use_half=rec.use_half,
            )
            out = rec.recognize(rgb)
        ov = render_perception_overlay(
            rgb,
            out,
            draw_road_fill=True,
            draw_paint_fill=(show_paint == "1"),
            show_labels=(show_labels == "1"),
        )
        qd = render_diagnostic_quad(rgb, out)

        leg_vis = rgb.copy()
        if state["legacy"] is not None:
            l_road, l_line = state["legacy"].predict(rgb)  # type: ignore[attr-defined]
            leg_vis[l_road] = (0.78 * leg_vis[l_road] + np.array([20, 120, 60]) * 0.22).astype(np.uint8)
            leg_vis[l_line] = (255, 55, 55)

        return {
            "overlay_b64": _encode_png_b64(ov),
            "quad_b64": _encode_png_b64(qd),
            "legacy_b64": _encode_png_b64(leg_vis),
            "perception": out.digest(),
            "model_info": model_info,
            "model_arm": served_arm,
            "model_variant": served_key,
        }

    # ------------------------------------------------------------------
    # 视频流识别 API（Phase 3-A）
    # ------------------------------------------------------------------
    video_in_root, video_out_root = _video_jobs_root(viz_root)
    video_jobs: dict[str, dict] = {}

    def _require_job(job_id: str) -> dict:
        """路径参数校验 + 作业查找。

        ``job_id`` 会拼进文件路径，因此必须**先**匹配 ``^[a-f0-9]{12}$``，
        绝不把原始字符串交给 ``Path``——否则 ``../`` 之类能逃出输出目录。
        """
        if not _JOB_ID_RE.match(job_id or ""):
            raise HTTPException(status_code=400, detail="非法 job_id")
        job = video_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"未知作业 {job_id}")
        return job

    @app.post("/api/video/start")
    async def api_video_start(
        file: UploadFile = File(...),
        model_variant: str = Form(default="v4"),
        line_thresh: float = Form(default=0.54),
        long_side: int = Form(default=768),
        frame_stride: int = Form(default=1),
        max_frames: int = Form(default=600),
        temporal_ema: str = Form(default="1"),
        ema_alpha: float = Form(default=0.55),
        motion_align: str = Form(default="1"),
        show_paint: str = Form(default="1"),
    ):
        name = file.filename or ""
        ext = Path(name).suffix.lower()
        if ext not in _VIDEO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的视频格式 {ext or '(无扩展名)'}；"
                       f"仅支持 {', '.join(sorted(_VIDEO_EXTENSIONS))}")
        if int(frame_stride) not in (1, 2, 3):
            raise HTTPException(status_code=400, detail="frame_stride 仅支持 1 / 2 / 3")
        if not (0.0 < float(ema_alpha) <= 1.0):
            raise HTTPException(status_code=400, detail="ema_alpha 必须在 (0, 1] 内")
        long_side = max(256, min(1536, int(long_side)))
        max_frames = max(1, min(3600, int(max_frames)))
        if model_variant not in ("stage8", "flagship", "v3c", "v4", "v4fast",
                                 "joint", "fast", "custom"):
            raise HTTPException(status_code=400, detail=f"未知模型档位 {model_variant}")

        job_id = secrets.token_hex(6)   # 12 位十六进制，正好匹配 _JOB_ID_RE
        video_in_root.mkdir(parents=True, exist_ok=True)
        video_out_root.mkdir(parents=True, exist_ok=True)
        src_path = video_in_root / f"{job_id}{ext}"
        out_path = video_out_root / f"{job_id}.mp4"

        # 分块落盘并当场计字节：200 MB 一次性读进内存没有必要，而且
        # 超限时必须尽早失败、顺手删掉半截文件。
        written = 0
        try:
            with src_path.open("wb") as fh:
                while True:
                    chunk = await file.read(1 << 20)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > _VIDEO_MAX_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=f"视频超过 {_VIDEO_MAX_BYTES // (1024 * 1024)} MB 上限")
                    fh.write(chunk)
        except HTTPException:
            src_path.unlink(missing_ok=True)
            raise
        except OSError as exc:
            src_path.unlink(missing_ok=True)
            raise HTTPException(status_code=500,
                                detail=f"保存上传视频失败: {exc}") from exc
        if written == 0:
            src_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="上传的视频为空")

        recognizer = _ensure_cq_loaded(model_variant)
        _, served_ckpt = _ckpt_for(model_variant)
        served_arm = (served_ckpt.parent.name if served_ckpt.is_file()
                      else "no-checkpoint")
        state_job: dict = {
            "status": "queued",
            "job_id": job_id,
            "source_name": name,
            "model_variant": model_variant,
            "model_arm": served_arm,
            "frames_written": 0,
            "current_frame": 0,
            "total_frames": 0,
            "avg_infer_ms": None,
            "browser_playable": None,
            "encoder": None,
            "error": None,
            "cancelled": False,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "preview_jpeg": None,
        }
        video_jobs[job_id] = state_job

        def _worker() -> None:
            try:
                _run_video_job(
                    job_id=job_id,
                    src_path=src_path,
                    out_path=out_path,
                    recognizer=recognizer,
                    line_thresh=float(line_thresh),
                    long_side=int(long_side),
                    frame_stride=int(frame_stride),
                    max_frames=int(max_frames),
                    temporal_ema=(temporal_ema == "1"),
                    ema_alpha=float(ema_alpha),
                    motion_align=(motion_align == "1"),
                    show_paint=(show_paint == "1"),
                    state=state_job,
                )
            finally:
                # 输入视频只是中间产物：无论成败都删掉，避免每次上传都在盘上
                # 留一个 200 MB 的副本。输出 mp4 保留给前端取。
                try:
                    src_path.unlink(missing_ok=True)
                except OSError:
                    pass

        threading.Thread(target=_worker, name=f"video-{job_id}",
                         daemon=True).start()
        return {"job_id": job_id, "status": "queued",
                "model_arm": served_arm, "model_variant": model_variant,
                "model_info": (
                    f"CQ-RoadNet [{served_arm}] "
                    f"({recognizer.model.backbone_name}, {recognizer.device.upper()})"
                )}

    @app.get("/api/video/status/{job_id}")
    def api_video_status(job_id: str):
        job = _require_job(job_id)
        payload = {k: v for k, v in job.items() if k != "cancelled"}
        # ``has_file`` 的语义是"成品可取"，**不是"文件存在"**。
        #
        # 这里曾经踩过一个很贵的坑：ffmpeg 在第一帧就创建输出文件，所以
        # 只看 ``is_file()`` 时，作业刚跑几帧 ``has_file`` 就变成 true。前端
        # 把这个字段当完成信号，于是停掉轮询、去播一个还在写入的半成品
        # MP4——播放器黑屏、进度永久停在当时的帧号，用户只能去任务管理器
        # 看进程还在不在（2026-11-24 实报）。
        #
        # 现在只有 status == "done" 时才认为成品可取；中途的帧走
        # ``/api/video/preview/{job_id}`` 给实时预览。
        complete = str(job.get("status") or "") == "done"
        payload["has_file"] = bool(
            complete and (video_out_root / f"{job_id}.mp4").is_file()
        )
        payload["preview_available"] = job.get("preview_jpeg") is not None
        payload.pop("preview_jpeg", None)   # 二进制不进 JSON，走独立端点
        return payload

    @app.get("/api/video/preview/{job_id}")
    def api_video_preview(job_id: str):
        """当前已处理帧的标注预览（JPEG）。

        作业运行时每帧刷新一次，用于让用户**立刻看到**推理在进行，而不是
        对着一个黑屏播放器等两分钟。作业结束后保留最后一帧。
        """
        job = _require_job(job_id)
        blob = job.get("preview_jpeg")
        if not blob:
            raise HTTPException(status_code=404, detail="该作业还没有可用的预览帧")
        return Response(content=bytes(blob), media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})

    @app.post("/api/video/cancel/{job_id}")
    def api_video_cancel(job_id: str):
        job = _require_job(job_id)
        # 只置标志位：真正停下的是推理循环里的检查点，接口本身不能阻塞——
        # 否则一帧推理没跑完时前端会一直转圈。
        if job["status"] in ("queued", "running"):
            job["cancelled"] = True
            job["status"] = "cancelling"
        return {"job_id": job_id, "status": job["status"]}

    @app.get("/api/video/file/{job_id}")
    def api_video_file(job_id: str, download: str = "0"):
        job = _require_job(job_id)
        # 与 has_file 同一口径：作业没到 done 之前，输出文件只是 ffmpeg 正在
        # 写的半成品，直接给出会得到一个播放器打不开的 MP4。
        if str(job.get("status") or "") != "done":
            raise HTTPException(
                status_code=409,
                detail=f"作业尚未完成（{job.get('status')}），成品文件暂不可下载")
        path = video_out_root / f"{job_id}.mp4"
        if not path.is_file() or path.stat().st_size <= 0:
            raise HTTPException(status_code=404, detail="视频尚未生成")
        # 默认 inline：<video src> 直接播放。只有点了下载才带 attachment，
        # 免得某些浏览器把 Content-Disposition 当成"不要内联播放"。
        headers = {"Cache-Control": "no-store"}
        if download == "1":
            headers["Content-Disposition"] = f'attachment; filename="{job_id}.mp4"'
        # FileResponse 自带 Range 支持，<video> 拖动进度条才能工作。
        return FileResponse(path, media_type="video/mp4", headers=headers)

    return app


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7866)
    ap.add_argument("--checkpoint", default=None,
                    help="旗舰权重路径（默认 stage8_realfull_s43/best.pt，缺失时回退 cq_joint/best.pt）")
    ap.add_argument("--open-browser", action="store_true", help="启动后自动在默认浏览器打开界面")
    args = ap.parse_args()

    app = create_studio_app(cq_ckpt=Path(args.checkpoint) if args.checkpoint else None)
    url = f"http://{args.host}:{args.port}"
    print(f"[studio] 虚实跨域道路标线识别工作台已启动: {url}", flush=True)
    if args.open_browser:
        import threading
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
