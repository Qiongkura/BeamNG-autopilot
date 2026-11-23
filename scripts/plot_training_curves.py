"""基于 Matplotlib 绘制 CQ-RoadNet 各阶段（Stage 4–8）训练动力学与同协议演进可视化图表。

三种用法（均离线，Agg 后端）：

1. 无参运行：生成 4 张仓库级总览图（Stage 8 动力学 / Stage 6 五种子 / 多域臂 / 封印留出集）。
2. ``--run <run_name>``：单个 run 的高清训练曲线（损失 + Road/Line IoU + 空帧率，
   有 ``symbol_iou`` 时自动追加符号子图，并标注最佳 epoch）。
3. ``--compare a,b,c``：多个 run 叠画在同一组多子图上（例如
   ``stage8_realfull_s43,cn_road_v1_s42``）。

用法示例::

  .venv\\Scripts\\python.exe scripts\\plot_training_curves.py
  .venv\\Scripts\\python.exe scripts\\plot_training_curves.py --run stage8_realfull_s43
  .venv\\Scripts\\python.exe scripts\\plot_training_curves.py ^
      --compare stage8_realfull_s43,cn_road_v1_s42 --out data\\training_viz\\cmp.png
  .venv\\Scripts\\python.exe scripts\\plot_training_curves.py --run cq_joint --format svg

解析器契约（见 docs/T16_CN_ROAD_V1_PREREG_20261121.md §1 C9/C10）：

* 真实结构是 ``{"epochs": <int>, "history": [{epoch, train_loss{...}, val{...}}]}``；
  未来可能追加 ``status`` / ``current_epoch`` / ``updated_at`` / ``dual_head``
  与 ``history[].val.symbol_iou``。缺失 ``status`` 一律按 ``done`` 读取。
* 同时兼容扁平 ``epochs: [...]`` 数组与 ``val_line_iou`` 这类扁平键写法。
* ``offroad_fp`` 在训练代码中不存在（C10），因此本脚本用
  ``empty_line_rate`` 作为防塌陷监控面板，绝不画 ``offroad_fp`` 假线。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = ROOT / "data" / "road_perception_models"
DEFAULT_OUT_DIR = ROOT / "data" / "training_viz"

#: rundir 名称里禁止出现的路径片段（防穿越）。
_FORBIDDEN_RUN_TOKENS = ("..", "/", "\\", ":")

#: 归一化时认得的 ``history[].train_loss`` 键。
_LOSS_KEYS = (
    "total", "road", "line_ce", "line_tversky", "line_cldice",
    "subclass", "tangent", "symbol", "symbol_ce", "symbol_tversky",
)
#: 归一化时认得的 ``history[].val`` 键（含未来可能追加的 symbol_iou）。
_VAL_KEYS = (
    "road_iou", "line_iou", "line_precision", "subclass_macro_iou",
    "empty_line_rate", "selection_score", "symbol_iou", "frames_with_gt_line",
)

#: 多 run 叠加时的配色（深色系，打印与屏幕都区分得开）。
_PALETTE = (
    "#1d4ed8", "#dc2626", "#059669", "#7c3aed",
    "#d97706", "#0891b2", "#be123c", "#4d7c0f",
)


def _configure_style() -> None:
    """配置科研图表样式与 Windows 中文字体回退。"""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 180,
        "savefig.dpi": 180,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


# ---------------------------------------------------------------------------
# 解析层（面板与 CLI 共用；兼容 history 数组与扁平 epochs 数组）
# ---------------------------------------------------------------------------


def _as_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _as_int(value: object, default: int) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return default
    return default


def validate_run_name(run_name: str) -> str:
    """校验 run 名称只含安全字符，供 CLI 与 Web API 共用。"""
    name = (run_name or "").strip()
    if not name:
        raise ValueError("run 名称不能为空")
    if any(tok in name for tok in _FORBIDDEN_RUN_TOKENS):
        raise ValueError(f"非法 run 名称（禁止 '..' 与路径分隔符）: {run_name!r}")
    if not all(ch.isalnum() or ch in "._-" for ch in name):
        raise ValueError(f"非法 run 名称（只允许字母数字与 . _ -）: {run_name!r}")
    return name


def history_path(models_dir: Path, run_name: str) -> Path:
    return Path(models_dir) / validate_run_name(run_name) / "train_history.json"


def available_runs(models_dir: Path) -> list[str]:
    """列出 ``<models_dir>/*/train_history.json`` 这一层里可用的 run（不递归）。"""
    models_dir = Path(models_dir)
    if not models_dir.is_dir():
        return []
    names = [
        p.parent.name
        for p in sorted(models_dir.glob("*/train_history.json"))
        if p.is_file()
    ]
    return names


def normalize_history(blob: dict) -> dict:
    """把 ``train_history.json`` 归一化为 ``records`` 列表 + 元信息。

    同时兼容三种写法：
    ``{"history": [...]}``（仓库现存唯一形态）、``{"epochs": [...]}``
    （扁平数组）、以及记录里用 ``val_line_iou`` / ``train_loss_total``
    这类扁平键的方案原文形态。
    """
    if not isinstance(blob, dict):
        raise ValueError("train_history.json 顶层必须是 JSON 对象")

    raw = blob.get("history")
    source_key = "history"
    if not isinstance(raw, list):
        raw = blob.get("epochs")
        source_key = "epochs"
    if not isinstance(raw, list):
        raw = []

    records: list[dict] = []
    for idx, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            continue
        epoch = _as_int(item.get("epoch"), idx)

        loss_raw = item.get("train_loss")
        loss_raw = loss_raw if isinstance(loss_raw, dict) else {}
        val_raw = item.get("val")
        val_raw = val_raw if isinstance(val_raw, dict) else {}

        train_loss: dict[str, float] = {}
        for key, val in loss_raw.items():
            parsed = _as_float(val)
            if parsed is not None:
                train_loss[str(key)] = parsed
        val: dict[str, float] = {}
        for key, value in val_raw.items():
            parsed = _as_float(value)
            if parsed is not None:
                val[str(key)] = parsed

        # 扁平键回退（方案原文的 val_line_iou / train_loss_total 形态）
        for key in _LOSS_KEYS:
            if key not in train_loss:
                parsed = _as_float(item.get(f"train_loss_{key}"))
                if parsed is not None:
                    train_loss[key] = parsed
        for key in _VAL_KEYS:
            if key not in val:
                parsed = _as_float(item.get(f"val_{key}"))
                if parsed is not None:
                    val[key] = parsed

        records.append({
            "epoch": epoch,
            "sec": _as_float(item.get("sec")),
            "lr_head": _as_float(item.get("lr_head")),
            "train_loss": train_loss,
            "val": val,
        })

    records.sort(key=lambda rec: rec["epoch"])
    max_epoch = max((rec["epoch"] for rec in records), default=0)
    target_raw = blob.get("epochs")
    if isinstance(target_raw, list):
        target_epochs: int | None = len(target_raw)
    elif isinstance(target_raw, bool):
        target_epochs = None
    elif isinstance(target_raw, int):
        target_epochs = int(target_raw)
    else:
        target_epochs = None

    raw_status = blob.get("status")
    status = str(raw_status).strip().lower() if raw_status else "done"
    if status not in ("running", "done", "failed"):
        # 未知状态不隐藏 run：按冻结契约的缺省语义读成 done。
        status = "done"

    best_selection = _as_float(blob.get("best_selection_score"))
    if best_selection is None:
        scores = [rec["val"]["selection_score"] for rec in records
                  if "selection_score" in rec["val"]]
        best_selection = max(scores) if scores else None

    metrics = sorted({
        key for rec in records for key in rec["val"]
    })

    return {
        "status": status,
        "backbone": blob.get("backbone") if isinstance(blob.get("backbone"), str) else None,
        "dual_head": bool(blob.get("dual_head", False)),
        # 台账扩容：mode/seed 是 train_history.json 的顶层既有字段，
        # 归一化时原本被丢弃，导致面板无法区分 real_only / joint_cq / sim_only。
        "mode": blob.get("mode") if isinstance(blob.get("mode"), str) else None,
        "seed": _as_int(blob.get("seed"), -1) if blob.get("seed") is not None else None,
        "target_epochs": target_epochs,
        "current_epoch": _as_int(blob.get("current_epoch"), max_epoch),
        "max_epoch": max_epoch,
        "n_epochs": len(records),
        "best_selection_score": best_selection,
        "updated_at": blob.get("updated_at") if isinstance(blob.get("updated_at"), str) else None,
        "source_key": source_key,
        "metrics": metrics,
        "has_symbol_iou": "symbol_iou" in metrics,
        "records": records,
    }


def load_run(models_dir: Path, run_name: str) -> dict:
    """读取并归一化单个 run；缺文件/坏 JSON 抛清晰异常（不崩栈）。"""
    name = validate_run_name(run_name)
    path = Path(models_dir) / name / "train_history.json"
    if not path.is_file():
        known = available_runs(models_dir)
        hint = "、".join(known) if known else "（该目录下没有任何 train_history.json）"
        raise FileNotFoundError(f"未找到 run {name!r} 的训练历史: {path}\n可用 run: {hint}")
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} 不是合法 JSON: {exc}") from exc
    parsed = normalize_history(blob)
    parsed["run_name"] = name
    parsed["path"] = str(path)
    parsed["mtime"] = path.stat().st_mtime
    return parsed


def extract_pairs(parsed: dict, section: str, key: str) -> tuple[list[int], list[float]]:
    """从归一化结果里取一个指标序列；缺失键直接跳过（不补零）。"""
    if section not in ("train_loss", "val"):
        raise ValueError(f"未知 section: {section!r}")
    xs: list[int] = []
    ys: list[float] = []
    for rec in parsed.get("records", []):
        bucket = rec.get(section, {})
        if key in bucket:
            xs.append(int(rec["epoch"]))
            ys.append(float(bucket[key]))
    return xs, ys


def best_epoch_of(parsed: dict) -> tuple[int | None, str | None]:
    """选模口径：优先 ``selection_score``，退化到 line_iou / road_iou。"""
    for key in ("selection_score", "line_iou", "road_iou"):
        xs, ys = extract_pairs(parsed, "val", key)
        if xs:
            return xs[int(np.argmax(ys))], key
    return None, None


# ---------------------------------------------------------------------------
# 单 run / 多 run 曲线（CLI 与 Web 导出共用）
# ---------------------------------------------------------------------------


def _run_colors(count: int) -> list[str]:
    return [_PALETTE[i % len(_PALETTE)] for i in range(count)]


def _panel_specs(entries: list[tuple[str, dict]]) -> list[tuple[str, str, str, tuple | None]]:
    """返回 (面板键, 标题, y 轴名, 固定 ylim)。无 symbol_iou 时不出该面板。"""
    def has_value(key: str) -> bool:
        return any(extract_pairs(parsed, "val", key)[0] for _, parsed in entries)

    specs: list[tuple[str, str, str, tuple | None]] = [
        ("loss", "训练总损失 Total Loss", "Loss", None),
        ("road_iou", "路面 IoU (val.road_iou)", "IoU", (0.0, 1.02)),
        ("line_iou", "标线 IoU (val.line_iou)", "IoU", (0.0, 1.02)),
        ("empty_line_rate", "防塌陷监控：空帧率 (val.empty_line_rate)", "Ratio", None),
    ]
    if has_value("symbol_iou"):
        specs.append(("symbol_iou", "符号 IoU (val.symbol_iou)", "IoU", (0.0, 1.02)))
    return specs


def _mark_extremum(
    ax: plt.Axes,
    xs: list[int],
    ys: list[float],
    color: str,
    *,
    maximize: bool,
) -> None:
    """在极值点画星标（损失取最小，IoU 取最大），并注出 epoch。"""
    if not xs:
        return
    idx = int(np.argmax(ys) if maximize else np.argmin(ys))
    ax.scatter([xs[idx]], [ys[idx]], marker="*", s=150, color=color,
               edgecolors="#111827", linewidths=0.7, zorder=6)
    ax.annotate(
        f"ep {xs[idx]}",
        (xs[idx], ys[idx]),
        textcoords="offset points",
        xytext=(6, 8),
        fontsize=7.5,
        color=color,
        fontweight="bold",
    )


def _draw_panel(
    ax: plt.Axes,
    panel_key: str,
    entries: list[tuple[str, dict]],
    colors: list[str],
    *,
    single_run: bool,
) -> list[tuple[int, str | None]]:
    """画一个面板；返回每个 run 的 ``(最佳 epoch, 依据指标)`` 供标题引用。"""
    maximize = panel_key != "loss"
    best_marks: list[tuple[int, str | None]] = []
    for idx, (name, parsed) in enumerate(entries):
        color = colors[idx]
        if panel_key == "loss":
            xs, ys = extract_pairs(parsed, "train_loss", "total")
            if xs:
                ax.plot(xs, ys, color=color, lw=2.2, marker="o", ms=2.4,
                        label=f"{name} total")
                _mark_extremum(ax, xs, ys, color, maximize=False)
            if single_run:
                # 单 run 时才展开分量，避免多 run 叠加时线条爆掉。
                for comp_key, comp_color in (
                    ("road", "#059669"),
                    ("line_ce", "#d97706"),
                    ("line_tversky", "#dc2626"),
                    ("line_cldice", "#7c3aed"),
                ):
                    cx, cy = extract_pairs(parsed, "train_loss", comp_key)
                    if cx:
                        ax.plot(cx, cy, color=comp_color, lw=1.0, alpha=0.8,
                                label=f"{name} {comp_key}")
        else:
            xs, ys = extract_pairs(parsed, "val", panel_key)
            if xs:
                ax.plot(xs, ys, color=color, lw=2.1, marker="o", ms=2.4, label=name)
                _mark_extremum(ax, xs, ys, color, maximize=maximize)

        best_ep, best_key = best_epoch_of(parsed)
        if best_ep is not None:
            best_marks.append((best_ep, best_key))
            ax.axvline(best_ep, color=color, ls=":", lw=0.9, alpha=0.5)

    if not ax.lines:
        ax.text(0.5, 0.5, "该组 run 无此指标数据", transform=ax.transAxes,
                ha="center", va="center", fontsize=10, color="#94a3b8")
    return best_marks


def build_comparison_figure(
    entries: list[tuple[str, dict]],
    *,
    title: str | None = None,
    single_run: bool = False,
) -> plt.Figure:
    """构建 (run 名, 归一化结果) 列表的多子图曲线图（调用方负责保存/关闭）。"""
    if not entries:
        raise ValueError("至少需要一个 run 才能绘图")
    _configure_style()
    specs = _panel_specs(entries)
    count = len(specs)
    ncols = 2
    nrows = (count + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.1 * ncols, 4.0 * nrows),
                             squeeze=False)
    axes_flat = list(axes.ravel())
    colors = _run_colors(len(entries))

    for pos, (panel_key, panel_title, ylabel, ylim) in enumerate(specs):
        ax = axes_flat[pos]
        best_marks = _draw_panel(ax, panel_key, entries, colors, single_run=single_run)
        # 最佳 epoch 写进标题而不是图内，避免和极值星标/图例打架。
        if single_run and len(entries) == 1 and best_marks:
            best_ep, best_key = best_marks[0]
            panel_title = f"{panel_title}   ·   选模最佳 ep {best_ep}（按 {best_key}）"
        ax.set_title(panel_title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, alpha=0.32, lw=0.6)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, ncol=(2 if len(handles) > 4 else 1),
                      loc="best", frameon=True, fontsize=7.8)

    for ax in axes_flat[count:]:
        ax.set_visible(False)

    if title is None:
        if single_run and len(entries) == 1:
            name, parsed = entries[0]
            bits = [name]
            if parsed.get("backbone"):
                bits.append(str(parsed["backbone"]))
            bits.append(f"status={parsed.get('status')}")
            if parsed.get("target_epochs"):
                bits.append(f"epochs={parsed['target_epochs']}")
            title = "训练曲线 — " + " | ".join(bits)
        else:
            title = "训练曲线对比 — " + " vs ".join(name for name, _ in entries)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.995)

    # 页脚写明解析口径，避免把内部验证与封印留出集混淆（预注册 C9/C10）。
    footer_bits = [
        "指标来自 train_history.json 内部验证集（history[].val）",
        "offroad_fp 不由训练代码计算，本图用 empty_line_rate 代替",
    ]
    fig.text(0.5, 0.005, "  |  ".join(footer_bits), ha="center", va="bottom",
             fontsize=7.6, color="#64748b")
    fig.tight_layout(rect=[0.0, 0.018, 1.0, 0.955])
    return fig


def save_figure(
    fig: plt.Figure,
    out_path: Path,
    *,
    fmt: str = "png",
    dpi: int = 220,
    close: bool = True,
) -> Path:
    """保存图表（PNG 位图 / SVG 矢量），默认保存后关闭 figure。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format=fmt, dpi=dpi, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    if close:
        plt.close(fig)
    return out_path


def plot_run(models_dir: Path, run_name: str, out_path: Path,
             fmt: str | None = None) -> Path:
    """单次训练的高清曲线（标注最佳 epoch）。"""
    parsed = load_run(models_dir, run_name)
    resolved_fmt = (fmt or out_path.suffix.lstrip(".") or "png").lower()
    fig = build_comparison_figure([(parsed["run_name"], parsed)], single_run=True)
    return save_figure(fig, out_path, fmt=resolved_fmt)


def plot_compare(models_dir: Path, run_names: list[str], out_path: Path,
                 fmt: str | None = None) -> Path:
    """多个 run 叠画在同一组多子图上。"""
    if not run_names:
        raise ValueError("--compare 至少需要一个 run 名称")
    entries = []
    for name in run_names:
        parsed = load_run(models_dir, name)
        entries.append((parsed["run_name"], parsed))
    resolved_fmt = (fmt or out_path.suffix.lstrip(".") or "png").lower()
    fig = build_comparison_figure(entries, single_run=len(entries) == 1)
    return save_figure(fig, out_path, fmt=resolved_fmt)


def _default_compare_stem(run_names: list[str]) -> str:
    joined = "+".join(run_names)
    if len(joined) > 70:
        digest = hashlib.sha1("|".join(run_names).encode("utf-8")).hexdigest()[:8]
        joined = f"{joined[:54]}_{digest}"
    return f"compare_{joined}"


# ---------------------------------------------------------------------------
# 原有 4 张总览图（行为保持不变）
# ---------------------------------------------------------------------------


def _load_history(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"未找到训练历史文件: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_series(
    hist_blob: dict,
    section: str,
    key: str,
) -> tuple[np.ndarray, np.ndarray]:
    epochs: list[int] = []
    vals: list[float] = []
    for rec in hist_blob.get("history", []):
        if key in rec.get(section, {}):
            epochs.append(int(rec["epoch"]))
            vals.append(float(rec[section][key]))
    return np.asarray(epochs, dtype=int), np.asarray(vals, dtype=float)


def _extract_top_series(hist_blob: dict, key: str) -> tuple[np.ndarray, np.ndarray]:
    epochs: list[int] = []
    vals: list[float] = []
    for rec in hist_blob.get("history", []):
        if key in rec:
            epochs.append(int(rec["epoch"]))
            vals.append(float(rec[key]))
    return np.asarray(epochs, dtype=int), np.asarray(vals, dtype=float)


def _stack_seed_series(
    models_dir: Path,
    rel_paths: list[str],
    section: str,
    key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    runs: list[np.ndarray] = []
    ref_epochs: np.ndarray | None = None
    for rel in rel_paths:
        blob = _load_history(models_dir / rel / "train_history.json")
        ep, val = _extract_series(blob, section, key)
        if ep.size == 0:
            raise ValueError(f"{rel} 缺少字段 {section}.{key}")
        if ref_epochs is None:
            ref_epochs = ep
        elif not np.array_equal(ref_epochs, ep):
            raise ValueError(f"{rel} epoch 序列与其他种子不一致")
        runs.append(val)
    arr = np.vstack(runs)
    assert ref_epochs is not None
    return ref_epochs, arr.mean(axis=0), arr.std(axis=0, ddof=0)


def _plot_best_star(
    ax: plt.Axes,
    hist_blob: dict,
    metric_key: str,
    color: str,
    label: str,
) -> None:
    best_rec = max(
        hist_blob["history"],
        key=lambda r: float(r["val"]["selection_score"]),
    )
    bx = int(best_rec["epoch"])
    by = float(best_rec["val"][metric_key])
    ax.scatter(
        [bx],
        [by],
        marker="*",
        s=110,
        color=color,
        edgecolors="#111827",
        linewidths=0.7,
        zorder=5,
        label=label,
    )


def plot_stage8_realfull(models_dir: Path, out_path: Path) -> Path:
    """图 1：Stage 8 合规全量真实域（s42/s43）30 Epoch 训练动力学 2×2 面板。"""
    s42 = _load_history(models_dir / "stage8_realfull_s42" / "train_history.json")
    s43 = _load_history(models_dir / "stage8_realfull_s43" / "train_history.json")

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    fig.suptitle(
        "Stage 8 合规全量真实域 (comma10k 2,400 + BDD100K 6,580) 训练过程诊断",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Total train loss + component losses for s43
    ax = axes[0, 0]
    ep_tot42, tot42 = _extract_series(s42, "train_loss", "total")
    ax.plot(ep_tot42, tot42, color="#94a3b8", ls="--", lw=1.4, label="s42 total loss")
    loss_specs = [
        ("total", "s43 total", "#1d4ed8", 2.2),
        ("road", "s43 road", "#059669", 1.5),
        ("line_ce", "s43 line_ce", "#d97706", 1.5),
        ("line_tversky", "s43 line_tversky", "#dc2626", 1.5),
        ("line_cldice", "s43 line_cldice", "#7c3aed", 1.5),
    ]
    for key, lbl, clr, lw in loss_specs:
        ep, val = _extract_series(s43, "train_loss", key)
        ax.plot(ep, val, color=clr, lw=lw, label=lbl)
    ax.set_title("训练损失分解（总损失及路面/标线分量）")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(ncol=2, loc="upper right", frameon=True)

    # Panel 2: Internal val line_iou & road_iou (both seeds + best stars)
    ax = axes[0, 1]
    for blob, seed_lbl, clr_l, clr_r, ls in [
        (s42, "s42", "#0284c7", "#16a34a", "--"),
        (s43, "s43", "#1d4ed8", "#15803d", "-"),
    ]:
        ep_l, v_l = _extract_series(blob, "val", "line_iou")
        ep_r, v_r = _extract_series(blob, "val", "road_iou")
        ax.plot(ep_l, v_l, color=clr_l, ls=ls, lw=1.9, label=f"{seed_lbl} line_iou")
        ax.plot(ep_r, v_r, color=clr_r, ls=ls, lw=1.7, alpha=0.85, label=f"{seed_lbl} road_iou")
    _plot_best_star(ax, s42, "line_iou", "#38bdf8", "s42 best (ep24)")
    _plot_best_star(ax, s43, "line_iou", "#facc15", "s43 best (ep26)")
    ax.set_title("内部验证集 IoU（星标为最优 selection_score 点）")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("IoU")
    ax.set_ylim(0.0, 1.02)
    ax.legend(ncol=2, loc="lower right", frameon=True)

    # Panel 3: Internal val empty_line_rate & line_precision
    ax = axes[1, 0]
    for blob, seed_lbl, clr_e, clr_p, ls in [
        (s42, "s42", "#f97316", "#6366f1", "--"),
        (s43, "s43", "#dc2626", "#4338ca", "-"),
    ]:
        ep_e, v_e = _extract_series(blob, "val", "empty_line_rate")
        ep_p, v_p = _extract_series(blob, "val", "line_precision")
        ax.plot(ep_e, v_e, color=clr_e, ls=ls, lw=1.8, label=f"{seed_lbl} empty_line_rate")
        ax.plot(ep_p, v_p, color=clr_p, ls=ls, lw=1.8, label=f"{seed_lbl} line_precision")
    ax.set_title("防塌陷监控：内部验证空帧率与精确率")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Ratio / Precision")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="center right", frameon=True)

    # Panel 4: lr_head on left axis & selection_score on right axis
    ax = axes[1, 1]
    ep_lr, lr_vals = _extract_top_series(s43, "lr_head")
    l1 = ax.plot(ep_lr, lr_vals * 1e4, color="#ea580c", lw=2.0, label="lr_head (×1e-4, 左轴)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Head LR (×1e-4)", color="#ea580c")
    ax.tick_params(axis="y", labelcolor="#ea580c")

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ep_sc42, sc42 = _extract_series(s42, "val", "selection_score")
    ep_sc43, sc43 = _extract_series(s43, "val", "selection_score")
    l2 = ax_r.plot(ep_sc42, sc42, color="#0ea5e9", ls="--", lw=1.8, label="s42 selection_score (右轴)")
    l3 = ax_r.plot(ep_sc43, sc43, color="#1d4ed8", lw=2.1, label="s43 selection_score (右轴)")
    ax_r.set_ylabel("Anti-Collapse Selection Score", color="#1d4ed8")
    ax_r.tick_params(axis="y", labelcolor="#1d4ed8")
    ax_r.grid(False)
    lines = l1 + l2 + l3
    ax.set_title("学习率调度 (Warmup + Cosine) 与选模综合分")
    ax.legend(lines, [ln.get_label() for ln in lines], loc="center right", frameon=True)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_stage6_pretrain_5seed(models_dir: Path, out_path: Path) -> Path:
    """图 2：Stage 6 预训练来源 5 种子对照（均值 ± 标准差）+ Stage 7 白化叠画。"""
    arms = [
        ("Scratch (5-seed)", "stage6_control_20261119/scratch_s", "#64748b"),
        ("ImageNet (5-seed)", "stage6_control_20261119/imagenet_s", "#2563eb"),
        ("Cityscapes (5-seed)", "stage6_control_20261119/cityscapes_s", "#059669"),
    ]
    s7_paths = [f"stage7_whiten_p050_20261120/imagenet_s{s}" for s in range(42, 47)]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    fig.suptitle(
        "Stage 6 预训练来源 5 种子对照 (Sim-Only Fold C, 均值 ± 1 SD) 与 Stage 7 白化对比",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )

    panels = [
        (axes[0], "train_loss", "total", "训练总损失 (Total Loss)", "Loss"),
        (axes[1], "val", "line_iou", "Sim 内部验证标线 IoU", "Line IoU"),
        (axes[2], "val", "selection_score", "综合选模分 (Selection Score)", "Selection Score"),
    ]
    for ax, section, key, title, ylabel in panels:
        for lbl, prefix, clr in arms:
            paths = [f"{prefix}{s}" for s in range(42, 47)]
            ep, mean_v, std_v = _stack_seed_series(models_dir, paths, section, key)
            ax.plot(ep, mean_v, color=clr, lw=2.1, label=lbl)
            ax.fill_between(ep, mean_v - std_v, mean_v + std_v, color=clr, alpha=0.16)
        ep7, m7, _ = _stack_seed_series(models_dir, s7_paths, section, key)
        ax.plot(ep7, m7, color="#dc2626", ls="--", lw=1.9, label="Stage7 白化 p=0.5 (mean)")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend(loc="best", frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_multidomain_arms(models_dir: Path, out_path: Path) -> Path:
    """图 3：跨域训练臂收敛曲线对比（各臂内部验证池不同，仅观察收敛动力学）。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.1))
    fig.suptitle(
        "多域/蒸馏训练臂收敛动力学对比（注：各臂内部验证池构成不同，仅作收敛过程比较）",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )

    single_arms = [
        ("CQ-Joint (SegFormer-B2, Stage 4)", "cq_joint", "#7c3aed"),
        ("CQ-RealOnly (SegFormer-B2, Stage 4)", "cq_real_only", "#d97706"),
    ]
    multi_arms = [
        ("CQ-Fast-KD (ResNet-18, 3-seed)", [f"cq_fast_s{s}" for s in (42, 43, 44)], "#0891b2"),
        ("Stage8-RealFull (SegFormer-B2, 2-seed)", [f"stage8_realfull_s{s}" for s in (42, 43)], "#1d4ed8"),
    ]

    for ax, section, key, title, ylabel in [
        (axes[0], "train_loss", "total", "训练总损失收敛曲线", "Total Loss"),
        (axes[1], "val", "line_iou", "各臂对应内部验证集标线 IoU 轨迹", "Internal Val Line IoU"),
    ]:
        for lbl, rel, clr in single_arms:
            blob = _load_history(models_dir / rel / "train_history.json")
            ep, val = _extract_series(blob, section, key)
            ax.plot(ep, val, color=clr, lw=2.0, label=lbl)
        for lbl, paths, clr in multi_arms:
            ep, m_v, s_v = _stack_seed_series(models_dir, paths, section, key)
            ax.plot(ep, m_v, color=clr, lw=2.2, label=lbl)
            ax.fill_between(ep, m_v - s_v, m_v + s_v, color=clr, alpha=0.16)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend(loc="best", frameon=True)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_eval_evolution_summary(out_path: Path) -> Path:
    """图 4：Stage 8 §7 同协议封印留出集对比（数据源自 T16_STAGE8_RESULT_20261120.md §7）。"""
    models = [
        "Stage6 SimOnly\n(ImageNet)",
        "Stage7 Whiten\n(p=0.5)",
        "CQ-Joint\n(Stage 4)",
        "CQ-RealOnly\n(Stage 4)",
        "Stage8 RealFull\n(2-seed 均值)",
    ]
    comma_line = [0.1976, 0.2604, 0.4178, 0.4223, 0.4914]
    comma_night = [0.2018, 0.2717, 0.4107, 0.4096, 0.5014]
    bdd_road = [0.6683, 0.6542, 0.9206, 0.9204, 0.9220]
    empty_pct = [16.29, 0.00, 0.00, 0.00, 2.25]

    x = np.arange(len(models))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))
    fig.suptitle(
        "同协议冻结评测演进对比（封印 comma 200 昼夜留出集 & 合规 BDD val 758 帧）",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )

    b1 = ax1.bar(x - w / 2, comma_line, width=w, color="#2563eb", label="comma 全部标线 IoU")
    b2 = ax1.bar(x + w / 2, comma_night, width=w, color="#0f172a", label="comma 夜间子集 IoU")
    ax1.axhline(0.960, color="#dc2626", ls="--", lw=1.5, label="comma 几何上限 (0.960)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.014,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.set_ylim(0.0, 1.24)
    ax1.set_ylabel("Line IoU")
    ax1.set_title("封印 comma 200 标线与夜间表现（0.960 为真上限）")
    ax1.legend(loc="upper left", ncol=2, frameon=True)

    b3 = ax2.bar(x - w / 2, [v * 100.0 for v in bdd_road], width=w, color="#059669", label="BDD 路面 IoU (%)")
    b4 = ax2.bar(x + w / 2, empty_pct, width=w, color="#f97316", label="comma 标线空帧率 (%)")
    for bar in b3:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.5,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
    for bar in b4:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.5,
            f"{h:.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    ax2.set_ylim(0.0, 114.0)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("BDD 路面分割精度与 comma 整帧空预测率")
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_charts(models_dir: Path, out_dir: Path) -> list[Path]:
    """生成全部 4 张训练与演进可视化图并返回输出路径列表。"""
    _configure_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_stage8_realfull(models_dir, out_dir / "viz_stage8_realfull.png"),
        plot_stage6_pretrain_5seed(models_dir, out_dir / "viz_stage6_pretrain_5seed.png"),
        plot_multidomain_arms(models_dir, out_dir / "viz_multidomain_arms.png"),
        plot_eval_evolution_summary(out_dir / "viz_eval_evolution_summary.png"),
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR,
                    help="训练记录根目录（默认 data/road_perception_models）")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                    help="输出目录（无参运行时的 4 图与单 run/对比图的默认落点）")
    ap.add_argument("--run", default=None,
                    help="单个 run 名称：读取 <models-dir>/<run>/train_history.json 出高清曲线")
    ap.add_argument("--compare", default=None,
                    help="逗号分隔的多个 run 名称，例如 stage8_realfull_s43,cn_road_v1_s42")
    ap.add_argument("--out", type=Path, default=None,
                    help="输出文件路径（仅 --run / --compare 时有效；默认落在 --out-dir）")
    ap.add_argument("--format", choices=("png", "svg"), default=None,
                    help="输出格式：png 或 svg（默认 png；若 --out 带 .svg/.png 后缀则按后缀）")
    args = ap.parse_args(argv)

    def _resolve_format() -> str:
        """``--format`` 显式优先；否则从 ``--out`` 后缀推；最后回落 png。"""
        if args.format:
            return args.format
        if args.out is not None:
            suffix = args.out.suffix.lstrip(".").lower()
            if suffix in ("png", "svg"):
                return suffix
        return "png"

    try:
        if args.run and args.compare:
            raise ValueError("--run 与 --compare 不能同时使用")

        fmt = _resolve_format()
        if args.run:
            out_path = args.out or (args.out_dir / f"run_{args.run}.{fmt}")
            written = plot_run(args.models_dir, args.run, out_path, fmt=fmt)
            sys.stdout.write(f"generated: {written}\n")
            return 0

        if args.compare:
            names = [part.strip() for part in args.compare.split(",") if part.strip()]
            if not names:
                raise ValueError("--compare 的 run 列表为空")
            out_path = args.out or (
                args.out_dir / f"{_default_compare_stem(names)}.{fmt}"
            )
            written = plot_compare(args.models_dir, names, out_path, fmt=fmt)
            sys.stdout.write(f"generated: {written}\n")
            return 0

        if args.out is not None:
            raise ValueError("--out 仅在 --run 或 --compare 时有效；无参运行请用 --out-dir")

        paths = generate_all_charts(args.models_dir, args.out_dir)
        for path in paths:
            sys.stdout.write(f"generated: {path}\n")
        return 0
    except (FileNotFoundError, ValueError) as exc:
        sys.stderr.write(f"[plot_training_curves] 错误: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
