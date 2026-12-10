r"""M5 路面/标线分割训练：轻量 UNet（beamng_autopilot.vision.segmentation）。

数据：scripts/m5_collect_seg.py 采集的 npz 帧（colour + label）。
划分：按帧序时间划分（前 80% 训练，后 20% 验证，与 M3 相同做法）。
      --split per-run 时改为"每个 run 各取时间尾部 20% 做验证"——
      避免多 run 拼接后全局尾部集中在最后几个 run（标线稀疏段），
      让验证集被某一类路段主导、line IoU 失真。
损失：交叉熵 + 中位频率类别加权（标线像素极少，不加权学不动）。
指标：mIoU + 各类 IoU + 像素准确率。自动保存最优模型与训练曲线。

--min-line-frac <x>：丢弃标线像素占比低于 x 的帧（x 常用 0.003）。
标线稀疏帧大多是无标线路段，混进训练只稀释 line 监督；held-out 评估
（run_navroute_town / run_bridge）显示密集 run 训练的模型泛化才有效。
--balance-runs：多 run 等量采样，每个 run 每 epoch 贡献相同帧数
（小 run 循环补齐），防止帧数多的 run 数值主导梯度——v9 教训：
标线稀疏 run 帧数多会淹没密集 run，模型被教成"标线很稀有"。

验证/评估指标口径：IoU 用全局累加 inter/union 计算（iou_from_accum），
未出现的类别不虚高为 1.0、不计入 mIoU。

--total-steps N（T16 §3.1 步预算）：主停止条件变成"实际 optimizer step 数"，
epoch 数由 ceil(N / ceil(n_train/batch)) 反推、CosineAnnealingLR 按步调度；
数据侧配 --sampler quota（全池按 run/视角配额轮换，见
beamng_autopilot.vision.sampling），train_hist.json 记 steps_done/total_steps/
stopped_by/sampler_report，checkpoint 记完整 sampler_state 供逐位恢复。
不给 --total-steps 时**完全保持旧的 epoch 协议**（逐位一致）。

--init CKPT（T16 §3.3）：只加载权重（优化器从头），并记录父 checkpoint 的内容
hash、来源档位（random/champion/production）、父训练历史与谱系完整性；父的
width 与本次 --width 不一致直接报错，不做静默部分加载。

用法:
    .venv\Scripts\python.exe scripts\m5_train_seg.py --runs logs\m5_seg\run_*
        --epochs 40 --out logs\m5_seg\seg_model
    中断后续训（每轮结束自动落盘 checkpoint_last.pt）:
    .venv\Scripts\python.exe scripts\m5_train_seg.py --runs logs\m5_seg\run_*
        --epochs 40 --out logs\m5_seg\seg_model --resume logs\m5_seg\seg_model\checkpoint_last.pt
    步预算 + 全池采样（新协议）:
    .venv\Scripts\python.exe scripts\m5_train_seg.py --runs logs\m5_seg\run_*
        --total-steps 72 --batch 4 --out logs\m5_seg\seg_model
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from beamng_autopilot import config
from beamng_autopilot.vision.segmentation import (
    SegUNet, N_CLASSES, CLASS_NAMES, iou_from_accum,
)
from beamng_autopilot.experiments.auto_truth import road_truth_quality
from beamng_autopilot.experiments.checkpoint import checkpoint_extras, file_sha16
from beamng_autopilot.experiments.credentials import folder_road_credential, read_dir_credentials
from beamng_autopilot.experiments.labels import audit_label
from beamng_autopilot.vision.dataset_split import (
    FrameRef, coverage_digest, cross_view_leak, frame_refs_from_meta,
    leak_check, select_weak_lines, split_audit, split_by_group,
)
from beamng_autopilot.vision.sampling import (
    QuotaSampler, frame_identity, plan_epochs,
)
from beamng_autopilot.vision.seg_losses import (
    WHITE_LINE_FRAME_MIN_FRAC, WHITE_MX_MIN, WHITE_RB_MAX,
)


#: 训练过程可视化的进程内状态（供异常处理器写"失败"任务记录）
_MON: dict = {}


def record_training_failure(exc: BaseException) -> None:
    """训练异常退出时补一条 ``failed`` 任务记录（图表保留失败前的记录）。

    方案要求"训练失败时保留此前图表，并显示错误摘要"；失败不写的话，看板
    只会停在最后一条 running 记录上，看起来像"还在跑"。
    """
    store = _MON.get("store")
    if store is None:
        return
    try:
        sampler = _MON.get("sampler")
        if sampler is not None:
            sampler.stop()
        from beamng_autopilot.experiments.metrics import task_record
        args = _MON.get("args")
        run_id = getattr(args, "metrics_run", "") or ""
        steps = _MON.get("step", 0)
        store.append(task_record(
            run_id, getattr(args, "task_name", "") or run_id, "failed",
            total_steps=_MON.get("total_steps"),
            current_step=steps, epoch=_MON.get("epoch"),
            started_at=(store.task() or {}).get("started_at"),
            error=f"{type(exc).__name__}: {exc}"[:400]))
        print(f"[train] 已记录失败状态 -> {store.path}", flush=True)
    except Exception:                        # noqa: BLE001
        pass                                 # 留痕失败不能掩盖原始异常


def _run_key(rd: Path) -> str:
    """A per-directory key that is unique across ring collections.

    ``<collection>/<view>`` dirs share the basename ``front_main``; keying
    ``per_run`` by the basename collapsed six collections into one entry
    (measured: --split by-map-scene then trained on 25 of 173 frames).  The
    key is the path relative to LOGS_DIR when possible, else the path
    itself, so every directory is its own split group.
    """
    p = Path(rd).resolve()
    try:
        base = Path(config.LOGS_DIR).resolve()
        rel = p.relative_to(base)
        return rel.as_posix()
    except Exception:                        # noqa: BLE001
        return p.as_posix()


def _channel_qualification(run_dir: Path, label: np.ndarray) -> dict:
    """Resolve per-frame channel statuses without upgrading UNKNOWN to PASS.

    A credential's explicit ``channels`` map is authoritative.  Legacy human
    pools have no channel map, so ROAD/LINE are derived from the existing label
    audit while SHOULDER/ROLE remain UNKNOWN.  The returned object travels with
    the frame tuple and is consumed by both loss and metric denominators.
    """
    cred = read_dir_credentials(run_dir)
    # No credential means a legacy/unversioned training directory.  Preserve
    # the historical loader semantics (and do not invent a channel status);
    # explicit credentials with missing channels still fall through to the
    # conservative UNKNOWN derivation below.
    if cred is None:
        return None
    blob = None
    if cred and cred.get("path"):
        try:
            blob = json.loads(Path(cred["path"]).read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            blob = None
    raw = (blob or {}).get("channels") if isinstance(blob, dict) else None
    if not isinstance(raw, dict) and isinstance(blob, dict):
        prov = blob.get("truth_provenance") or {}
        labels = prov.get("labels") if isinstance(prov, dict) else None
        raw = (labels or {}).get("channel_valid_area") \
            if isinstance(labels, dict) else None
    if isinstance(raw, dict):
        statuses = {}
        for name in ("LINE", "ROAD", "SHOULDER", "ROLE"):
            value = raw.get(name)
            statuses[name] = (str(value.get("status") or "unknown")
                              if isinstance(value, dict)
                              else str(value or "unknown"))
        return {"channels": statuses,
                "source": str((blob or {}).get("label_source") or "")}
    source = str((cred or {}).get("label_source") or "engine_annotation")
    try:
        q = audit_label(label, paint_source=source, credential=cred)
        statuses = {
            "LINE": "measured" if q.paint.valid else
                    ("unverified_labels" if q.paint.usable else "unknown"),
            "ROAD": "measured" if q.road.valid else
                    ("unverified_labels" if q.road.usable else "unknown"),
            "SHOULDER": "measured" if q.road_type_px else "unknown",
            "ROLE": "unknown",
        }
    except Exception:  # noqa: BLE001
        statuses = {name: "unknown" for name in
                    ("LINE", "ROAD", "SHOULDER", "ROLE")}
    return {"channels": statuses, "source": source}


def _frame_qualification(frame) -> dict | None:
    if isinstance(frame, (tuple, list)) and len(frame) >= 3 \
            and isinstance(frame[2], dict):
        return frame[2]
    if isinstance(frame, dict) and isinstance(frame.get("qualification"), dict):
        return frame["qualification"]
    return None


def _road_admission(credential, label, annotation) -> dict:
    """这一帧的路面标签能不能用于训练（整帧判定，不做半屏蔽）。

    ``credential`` 是 ``folder_road_credential(目录)`` 的结果。返回
    ``{"skip": str, "sky_checked": bool}``：``skip`` 是跳过这一帧的原因
    （空字符串 = 不跳过）。

    * 目录有凭证文件时，凭证里明确写着的 ROAD 状态不是 ``measured`` 就跳过。
      导出时已经判出路面像素不足或命中质量规则的目录，凭证里写的就是
      ``unknown``；凭证读不出来、读不出 ROAD 状态时同样跳过。
    * 目录没有凭证文件时只查三条路面质量规则（空路面 / 看天 / 棋盘格），
      不因为「缺凭证」而跳过。判定调用库里的 ``road_truth_quality``，与
      导出器和数据集审计用的是同一个函数。

    状态只看凭证文件明确写了什么：``_channel_qualification`` 对没有
    ``channels`` 的旧目录会按标签审计推出一个状态（训练损失按它屏蔽通道），
    那个推出来的状态在这里不采信。

    训练目录里没有带类名的调色板，所以看天这条规则在这里查不了：
    ``sky_checked`` 为假。调用方要把没查的帧数报告出来。
    """
    if credential["has_credential"] and str(credential["status"]) != "measured":
        return {"skip": f"credential ROAD={credential['status']}", "sky_checked": False}
    quality = road_truth_quality(label, annotation)
    bad = list(quality.get("bad") or [])
    if bad:
        return {"skip": "rule " + "+".join(bad), "sky_checked": bool(quality["sky_checked"])}
    return {"skip": "", "sky_checked": bool(quality["sky_checked"])}


def _qualification_mask(batch, ys: torch.Tensor):
    """Build per-sample class masks from LINE/ROAD/SHOULDER/ROLE status.

    The current network has ROAD(class 1) and LINE(class 2) outputs; SHOULDER
    and ROLE are still carried in the qualification contract and reported, but
    have no output channel in this 3-class model.  Any non-``measured`` status
    masks its represented class from both loss and metric denominators.
    """
    quals = [_frame_qualification(f) for f in batch]
    if not any(quals):
        return ys, None, {"frames": 0, "masked": 0, "statuses": {}}
    y_eval = ys.clone()
    cmask = torch.ones((ys.shape[0], N_CLASSES), dtype=torch.bool,
                       device=ys.device)
    statuses: dict[str, dict[str, int]] = {}
    masked_frames = 0
    class_map = {"ROAD": 1, "LINE": 2}
    for b, qual in enumerate(quals):
        channels = (qual or {}).get("channels") or {}
        frame_masked = False
        for channel, class_id in class_map.items():
            status = str(channels.get(channel) or "unknown")
            bucket = statuses.setdefault(channel, {})
            bucket[status] = bucket.get(status, 0) + 1
            if status == "measured":
                continue
            frame_masked = True
            cmask[b, class_id] = False
            y_eval[b][ys[b] == class_id] = 255
        # Preserve visibility of the non-output channels in the report.
        for channel in ("SHOULDER", "ROLE"):
            status = str(channels.get(channel) or "unknown")
            bucket = statuses.setdefault(channel, {})
            bucket[status] = bucket.get(status, 0) + 1
        masked_frames += int(frame_masked)
    return y_eval, cmask, {"frames": len(quals), "masked": masked_frames,
                            "statuses": statuses}


def line_supervision_flags(ys, paint_source: str) -> list:
    """逐样本判断：这一帧的 **line 通道**有没有可信真值。

    返回 False 的帧，其 line 类会被整通道屏蔽：既不做正样本也不做负样本。
    判据来自仓库统一的标签审计 ``audit_label``，不是命令行声明。用 **usable**
    而不是 valid：valid 是"能不能当门槛真值"，usable 是"能不能当监督"。
    实测（2026-09-25）：引擎标注的漆线类存在但不完整（覆盖 RGB 漆线候选 ~0.61）
    —— 不能判，但可以学；默认的 ``engine_annotation`` 仍然两者都不给（usable=False），
    研究臂要显式指定 ``engine_annotation_partial``。审计抛异常按"不可信"处理。
    """
    from beamng_autopilot.experiments.labels import audit_label
    arr = np.asarray(ys.detach().cpu().numpy(), dtype=np.uint8)
    out = []
    for b in range(arr.shape[0]):
        try:
            q = audit_label(arr[b], paint_source=paint_source).paint
        except Exception:                                 # noqa: BLE001
            out.append(False)
            continue
        if not q.usable:
            out.append(False)                    # 来源不可用：整通道屏蔽
            continue
        if q.valid:
            # 已核验来源（人工/独立验证）：零标线帧是**真的没有标线**，
            # 可以合法贡献负例（方案 §6.2 的"已确认的无线帧"）。
            out.append(True)
            continue
        # 弱/agent 来源：**只保留确认过的标线正例**。零标线帧是"没标注"，
        # 不是"确实没有标线"——把它当负例就是在教"看不见的地方没有漆线"
        # （方案 §6.2 明确禁止）。
        out.append(bool(int(q.pixels) > 0))
    return out


def load_frames(
    run_dirs: list[Path], min_line_frac: float = 0.0,
    line_only_dirs: set[str] | None = None,
    thin_line: int = 0, allow_bad_road: bool = False,
) -> tuple[list[tuple[np.ndarray, np.ndarray, dict]], dict]:
    """读取所有 npz 帧，按文件名排序（时间序）。

    ``min_line_frac > 0`` 时丢弃标线像素占比低于阈值的帧。返回
    (frames, per_run)：per_run[run_name] 记录该 run 的帧总数/保留数/
    标线像素占比/在拼接列表中的 [start, end) 下标，供 per-run 验证划分。

    路面真值不可用的帧整帧跳过（见 ``_road_admission``）；``allow_bad_road``
    为真时不跳过，保留给复现旧行为的对照。每个目录的 ``per_run`` 记录里
    ``road_skipped`` 是 {原因: 帧数}，``road_sky_unchecked`` 是保留的帧里看天
    规则查不了的帧数（训练目录没有带类名的调色板）。

    ``thin_line > 0`` 把标线目标侵蚀 N 个像素，教模型学**细**车道线：标注的
    line 类（与用户手绘 4-6 px 笔画）比"配对真正消费的那条细线"宽，而
    2026-09-11 的实验证明两者不是同一个目标（标注 line IoU 与配对率单调反
    相关）。``cv2.ximgproc`` 不可用，形态学侵蚀是最便宜的骨架化近似。全标注
    集里被侵蚀的边缘记作路面(1)；line-only 人工集里周围本就未知，记作忽略(255)。
    """
    import cv2

    frames: list[tuple[np.ndarray, np.ndarray]] = []
    per_run: dict[str, dict] = {}
    line_only_dirs = line_only_dirs or set()
    for rd in run_dirs:
        fs = sorted(glob.glob(str(rd / "frame_*.npz")))
        if not fs:
            raise SystemExit(f"没有找到数据: {rd}")
        # The KEY must be unique per directory, not per basename: ring
        # collections are passed as <collection>/<view>, so six collections
        # all named "front_main" collided and per_run kept only the last -
        # with --split by-map-scene that silently trained on 25 of the 173
        # frames (measured 2026-09-24).  The basename stays as a label.
        run_name = _run_key(rd)
        n_run = n_kept = 0
        n_pix = 0
        line_px = 0
        # 凭证文件对路面真值说了什么，每个目录看一次（目录里或它的父目录里）
        folder_credential = folder_road_credential(rd)
        rec = {"frames": len(fs), "kept": 0, "dir_name": rd.name,
               "line_px_frac": 0.0, "start": len(frames), "end": len(frames)}
        for f in fs:
            d = np.load(f)
            colour, label = d["colour"], d["label"]
            colour = np.asarray(colour, dtype=np.uint8)
            label = np.asarray(label, dtype=np.uint8)
            _lab_vals = np.unique(label)
            _bad = [int(v) for v in _lab_vals if int(v) not in (0, 1, 2, 255)]
            if _bad:
                raise SystemExit(
                    f"标签污染：{f} 里出现未定义类别 {_bad}（只允许 "
                    f"0/1/2/255）——按 T14 §4 立即失败，不静默当背景")
            if rd.name in line_only_dirs:
                # hand annotations mark ONLY line pixels; every other
                # pixel is unknown, not background/road
                label = np.where(label == 2, 2, 255).astype(np.uint8)
            if thin_line > 0:
                line = (label == 2).astype(np.uint8)
                if line.any():
                    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                    thin = cv2.erode(line, k, iterations=int(thin_line))
                    removed = (line > 0) & (thin == 0)
                    # Full-label scenes: the eroded border is road.  A
                    # line-only set has no information around the stroke, so
                    # there it stays unknown (already 255) rather than being
                    # taught as road.
                    if not (rd.name in line_only_dirs):
                        label = np.where(removed, 1, label).astype(np.uint8)
                    label = np.where(thin > 0, 2, label).astype(np.uint8)
            n_pix = colour.shape[0] * colour.shape[1]
            line_px += int((label == 2).sum())
            n_run += 1
            if min_line_frac > 0 and (label == 2).mean() < min_line_frac:
                continue
            channel_qualification = _channel_qualification(rd, label)
            # 路面真值不可用的帧整帧不进训练集（默认；--allow-bad-road 关闭）。
            # 两个条件，命中任一就跳过：
            #   * 目录有凭证，且凭证里 ROAD 不是 measured（导出时已判出路面
            #     像素不足或命中质量规则的目录）；
            #   * 三条路面质量规则（空路面 / 看天 / 棋盘格）命中。
            # 没有凭证文件的目录只受三条规则约束（见 _road_admission）。
            # 只做半屏蔽（路面类移出损失、背景照常训练）是不够的：画面里的土路
            # 和地形会以「背景」的身份进入损失，而路面像素被标错的帧（点阵、
            # 天空）在凭证里仍是 measured，连半屏蔽都不会触发。
            # 纯标线目录（line_only_dirs）不受影响：它们的路面像素本来就全是
            # 忽略值，路面类不参与训练。
            road_check = None
            if not allow_bad_road and rd.name not in line_only_dirs:
                road_check = _road_admission(
                    folder_credential, label,
                    d["annotation_raw"] if "annotation_raw" in d.files else None)
            if road_check is not None and road_check["skip"]:
                skipped = rec.setdefault("road_skipped", {})
                skipped[road_check["skip"]] = skipped.get(road_check["skip"], 0) + 1
                continue
            if road_check is not None and not road_check["sky_checked"]:
                rec["road_sky_unchecked"] = rec.get("road_sky_unchecked", 0) + 1
            channel_counts = rec.setdefault("channel_status_counts", {})
            for _ch, _st in ((channel_qualification or {}).get("channels") or {}).items():
                channel_counts.setdefault(_ch, {})[_st] = (
                    channel_counts.setdefault(_ch, {}).get(_st, 0) + 1)
            frames.append((colour, label, channel_qualification))
            # kept so the weak/faded-line band can be selected for real
            # (plan E7) instead of inferred from the run average
            rec.setdefault("fracs", []).append(float((label == 2).mean()))
            n_kept += 1
        rec["kept"] = n_kept
        rec["line_px_frac"] = line_px / max(1, n_run * n_pix)
        rec["end"] = len(frames)
        # Real identities (T10): the collector's meta carries map/episode,
        # wall clock and the exposure counter.  The run DIRECTORY name is
        # kept only as a fallback, and the fallback is reported below.
        # A ring collection keeps its meta at the collection root while the
        # frames live in <root>/<view>/, so it is read from there and
        # FILTERED to this view - passing all eight views' frames as this
        # run's identity would mis-state counts and exposures.
        meta, meta_level = None, None
        if (rd / "meta.json").exists():
            meta, meta_level = rd / "meta.json", "self"
        elif (rd.parent / "meta.json").exists():
            meta, meta_level = rd.parent / "meta.json", "parent"
        if meta is not None:
            try:
                blob = json.loads(meta.read_text(encoding="utf-8"))
                if meta_level == "parent":
                    blob = dict(blob, frames=[
                        f for f in (blob.get("frames") or [])
                        if str(f.get("view") or "").strip() == rd.name])
                rec["meta"] = blob
                rec["meta_level"] = meta_level
            except Exception as exc:         # noqa: BLE001
                rec["meta_error"] = f"{type(exc).__name__}: {exc}"
        per_run[run_name] = rec
    if not frames:
        # 说清楚为什么一帧都没剩下：标线占比过滤，还是路面准入跳过
        road_skipped = sum(sum((rec.get("road_skipped") or {}).values())
                           for rec in per_run.values())
        if road_skipped:
            raise SystemExit(
                f"过滤后没有数据：{road_skipped} 帧因路面真值不可用被整帧跳过"
                "（凭证 ROAD 不是 measured，或命中空路面/看天/棋盘格规则）。"
                "这些帧不能用于训练路面识别；复现旧行为的对照可加 --allow-bad-road")
        raise SystemExit(f"过滤后没有数据（min_line_frac={min_line_frac}）")
    return frames, per_run


def median_freq_weights(labels: list[np.ndarray],
                       line_weight: float = 2.0) -> torch.Tensor:
    """Median frequency balancing：权重与类别频率成反比。"""
    hist = np.zeros(N_CLASSES, dtype=np.float64)
    for frame in labels:
        lab = frame[1]
        known = np.asarray(lab).ravel()
        known = known[known < N_CLASSES]
        hist += np.bincount(known, minlength=N_CLASSES)
    hist /= max(1.0, hist.sum())
    med = float(np.median(hist[hist > 0]))
    w = np.array([med / max(h, 1e-6) for h in hist])
    w = np.clip(w, 0.1, 20.0)
    w[2] *= line_weight  # line 类再放大：细线目标需要更强的监督
    return torch.tensor(w, dtype=torch.float32)


def split_frames(
    frames: list[tuple[np.ndarray, np.ndarray]], per_run: dict,
    split: str, val_frac: float,
    train_only_runs: set[str] | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]],
           list[tuple[np.ndarray, np.ndarray]]]:
    """把帧列表划分成训练/验证。

    ``tail``：全部 run 拼接后取全局尾部（历史行为）。
    ``per-run``：每个 run 各取时间尾部 val_frac 做验证——避免拼接后
    全局尾部集中在最后几个 run（往往是标线稀疏段），让验证集被某一类
    路段主导、line IoU 失真。
    """
    train_only_runs = train_only_runs or set()
    if split == "per-run":
        train_frames: list = []
        val_frames: list = []
        for name, rec in per_run.items():
            k = rec["kept"]
            if name in train_only_runs:
                train_frames.extend(frames[rec["start"]:rec["end"]])
                continue
            seg = frames[rec["start"]:rec["end"]]
            if k <= 1:
                train_frames.extend(seg)
                continue
            n_val = max(1, int(k * val_frac))
            train_frames.extend(seg[:k - n_val])
            val_frames.extend(seg[k - n_val:])
        return train_frames, val_frames
    n_val = max(1, int(len(frames) * val_frac))
    return frames[:len(frames) - n_val], frames[len(frames) - n_val:]


def train_run_bounds(
    frames: list[tuple[np.ndarray, np.ndarray]], per_run: dict,
    split: str, val_frac: float,
    train_only_runs: set[str] | None = None,
) -> list[tuple[int, int]]:
    """split_frames 划分后，各 run 在训练帧列表中的 [start, end) 下标。

    与 split_frames 保持同一套逻辑（per-run 取每 run 头部、tail 取
    全局头部），供 --balance-runs 做逐 run 等量采样。
    """
    bounds: list[tuple[int, int]] = []
    train_only_runs = train_only_runs or set()
    if split in ("per-run", "by-map-scene"):
        off = 0
        for name, rec in per_run.items():
            k = rec["kept"]
            if name in train_only_runs:
                bounds.append((off, off + k))
                off += k
                continue
            if k <= 1:
                bounds.append((off, off + k))
                off += k
                continue
            n_val = max(1, int(k * val_frac))
            bounds.append((off, off + (k - n_val)))
            off += k - n_val
        return bounds
    end = len(frames) - max(1, int(len(frames) * val_frac))
    for rec in per_run.values():
        s, e = rec["start"], rec["end"]
        bounds.append((min(s, end), min(e, end)))
    return bounds


def cap_train_frames(train_frames: list, bounds: list[tuple[int, int]],
                     n_max: int, *, seed: int = 0):
    """把训练帧**按各 run 的帧数配额**截到 ``n_max`` 帧（等步数对照用）。

    为什么不能直接取前 n_max 帧：等步数对照的候选臂通常是"多了一组场景"，
    取前面那一段切掉的正好是新增的那一组，因子等于没生效。按 run 配额取，
    每个 run 都有代表；run 内用固定种子抽样（可复现）。
    返回 ``(frames, bounds, note)``；``n_max<=0`` 或本来就够少时原样返回。
    """
    if n_max <= 0:
        return train_frames, bounds, {"applied": False, "why": "n_max<=0"}
    spans = [(s, e, max(0, e - s)) for s, e in bounds]
    total = sum(k for _s, _e, k in spans)
    if total <= n_max:
        return train_frames, bounds, {"applied": False,
                                      "why": f"训练帧 {total} <= {n_max}"}
    # 按长度比例分配配额，余数给小数部分最大的（并列时按下标，确定性）
    quota = []
    for i, (_s, _e, k) in enumerate(spans):
        exact = n_max * k / total
        quota.append([i, int(exact), exact - int(exact)])
    left = n_max - sum(q[1] for q in quota)
    for i, _q, _frac in sorted(quota, key=lambda x: (-x[2], x[0]))[:left]:
        quota[i][1] += 1
    rng = np.random.default_rng(int(seed))
    out: list = []
    new_bounds: list[tuple[int, int]] = []
    per_run: dict = {}
    off = 0
    for (s, e, k), (i, want, _frac) in zip(spans, quota):
        idx = list(range(s, e))
        if want < k:
            pick = np.sort(rng.choice(k, size=want, replace=False))
            idx = [idx[int(j)] for j in pick]
        out.extend(train_frames[j] for j in idx)
        new_bounds.append((off, off + len(idx)))
        off += len(idx)
        per_run[i] = [k, len(idx)]
    note = {"applied": True, "n_max": int(n_max), "kept": off, "total": total,
            "per_run": per_run}
    return out, new_bounds, note


def weighted_run_indices(run_bounds: list[tuple[int, int]],
                         weights: dict, rng: np.random.Generator):
    """按 run 权重采样**每轮总帧数不变**的训练帧（标准 oversampling）。

    用途是"困难样本采样"这一类数据因子：某个场景组太弱就把它的配额加权上去，
    **有放回**重复它的帧；被降权的 run 少采（无放回）。总样本数不变 ⇒ 批数与
    优化步数与对照臂一致，避免把"训练更久"混进结论。

    为什么不能"每 run 只采不重复的帧"：那样在总帧数固定时，每个 run 最终都会
    被采满自己的全部帧，权重完全不起作用（实测踩到：3 个 10 帧的 run 权重
    2/1/0.5 得到配额 [10,10,10]）。
    """
    spans = [(s, e) for s, e in run_bounds if e > s]
    if not spans:
        return np.array([], dtype=np.int64), {"applied": False}
    total = sum(e - s for s, e in spans)
    w = [max(0.0, float(weights.get(str(i), weights.get(i, 1.0))))
         for i in range(len(spans))]
    if sum(w) <= 0:
        w = [1.0] * len(spans)
    # 配额按权重比例分配，余数给小数部分最大的（确定性），和恰为 total
    exact = [total * wi / sum(w) for wi in w]
    quota = [int(x) for x in exact]
    left = total - sum(quota)
    order = sorted(range(len(spans)), key=lambda i: (-(exact[i] - quota[i]), i))
    for i in order[:left]:
        quota[i] += 1
    out: list = []
    per_run: list = []
    for i, (s, e) in enumerate(spans):
        room = e - s
        want = quota[i]
        idx = np.arange(s, e)
        if want <= 0:
            per_run.append({"run": i, "frames": room, "quota": 0,
                            "repeats": 0})
            continue
        replace = want > room                     # 超额 -> 有放回（重复采样）
        pick = rng.choice(room, size=want, replace=replace)
        out.extend(int(idx[j]) for j in pick)
        per_run.append({"run": i, "frames": room, "quota": int(want),
                        "repeats": int(max(0, want - room))})
    note = {"applied": True, "total": total, "quota": quota,
            "weights": {str(i): w[i] for i in range(len(w))},
            "per_run": per_run}
    return np.array(out, dtype=np.int64), note


def balanced_indices(run_bounds: list[tuple[int, int]],
                     rng: np.random.Generator) -> np.ndarray:
    """多 run 等量采样：每个 run 每 epoch 贡献相同帧数（小 run 循环补齐）。

    多 run 混训时帧数多的 run 会数值压制其他 run（v9 教训：标线稀疏
    run 帧数多，淹没密集 run，模型被教成"标线很稀有"，line 召回掉档）。
    等量采样让每个路段域对梯度贡献相同，稀疏 run 不再靠帧数主导。
    """
    nonempty = [(s, e) for s, e in run_bounds if e > s]
    if not nonempty:
        return np.array([], dtype=np.int64)
    n_max = max(e - s for s, e in nonempty)
    idx = []
    for s, e in nonempty:
        n = e - s
        perm = rng.permutation(n)
        reps = int(np.ceil(n_max / n))
        idx.append((np.tile(perm, reps)[:n_max] + s).astype(np.int64))
    out = np.concatenate(idx)
    rng.shuffle(out)
    return out


# --- T16 步预算 / 采样 / init 谱系（冻结契约 §3.1-§3.3）---------------------
# 能做成纯逻辑的一律放模块层：测试可以脱离训练循环直接钉住这些语义，
# 看板/autoloop 也能复用同一口径而不是各自再写一套。

def validate_arg_combos(args) -> str:
    """校验参数组合并返回**实际生效**的采样器名（非法组合直接报错退出）。

    拒绝的组合都有"为什么不"的具体理由，不能静默取一个：

    * ``--max-train-frames`` + ``--total-steps``：截帧把池固定成子集，与
      "从全池按配额轮换"矛盾（等步数应由步预算保证，不再靠丢样本）；
    * ``--init`` + ``--resume``：前者是"只加载权重当初始化"，后者是"恢复同一
      训练任务"，语义互斥（契约 §3.3）。
    """
    max_frames = int(getattr(args, "max_train_frames", 0) or 0)
    budget = int(getattr(args, "total_steps", 0) or 0)
    if budget < 0:
        raise SystemExit("--total-steps 必须 >= 0（0 = 关闭步预算/历史 epoch 协议）")
    if max_frames and budget:
        raise SystemExit(
            "--max-train-frames 与 --total-steps 不能同时给出：截帧把训练池固定"
            "成子集，与全池配额轮换的语义矛盾。等步数请用 --total-steps 保证；"
            "要复现历史协议就不要给 --total-steps")
    if getattr(args, "init", None) and getattr(args, "resume", None):
        raise SystemExit(
            "--init（只加载权重的初始化，优化器从头）与 --resume（恢复同一训练"
            "任务）不能同时给出；请二选一")
    sampler = str(getattr(args, "sampler", "auto") or "auto")
    if sampler == "auto":
        sampler = "quota" if budget > 0 else "legacy"
    if sampler == "quota":
        if max_frames:
            raise SystemExit(
                "--sampler quota（全池轮换）与 --max-train-frames（固定截帧）"
                "语义矛盾，不能同时给出")
        if getattr(args, "balance_runs", False):
            raise SystemExit(
                "--sampler quota 自带按 run 配额轮换，不能再叠加 --balance-runs"
                "（两套采样规则叠加会互相覆盖，结果无法解释）")
        if str(getattr(args, "run_weights", "") or "").strip():
            raise SystemExit(
                "--sampler quota 自带按 run 配额轮换，不能再叠加 --run-weights"
                "（加权采样是另一套数据因子协议）")
    return sampler


def run_view_map(per_run: dict) -> dict:
    """每个 run 的视角（来自 meta 的帧级 ``view``）。

    环采集合按 ``<collection>/<view>`` 分目录，所以一个 run 目录就是一个视角；
    多视角混在一个目录或没有 meta 时记 ``None``——**不猜**（猜错会让
    ``exposures_by_view`` 变成假统计）。
    """
    out: dict = {}
    for name, rec in per_run.items():
        meta = rec.get("meta") if isinstance(rec, dict) else None
        views = set()
        if isinstance(meta, dict):
            for f in (meta.get("frames") or []):
                v = str((f or {}).get("view") or "").strip()
                if v:
                    views.add(v)
        out[name] = sorted(views)[0] if len(views) == 1 else None
    return out


def build_sampler_pool(all_frames: list, per_run: dict,
                       train_frames: list) -> list[dict]:
    """划分后的训练帧 -> 全池采样器池（T16 §3.2）。

    run 归属按**内容身份**反查 ``per_run`` 里各 run 的帧区间，而不是按训练帧的
    下标区间：``--split by-map-scene`` 会按组重排/抽取训练帧（下标区间早就不
    对应 per_run 的顺序，``--balance-runs`` 也踩过这个坑），内容反查在 tail /
    per-run / by-map-scene 三种划分下都成立，``--weak-line-oversample`` 追加的
    副本也自然继承来源。同一内容出现在多个 run 时取**先出现的**（确定性；重复
    内容本该算同一帧，不该各占一份配额）。

    ``has_line`` 看标签里的 line 类（2）像素，是"这一帧自己有没有线标注"，
    不是模型预测；``hash`` 与 manifest 的内容哈希同一命名空间。
    """
    owner: dict[str, str] = {}
    for name, rec in per_run.items():
        if not isinstance(rec, dict):
            continue
        start = max(0, int(rec.get("start", 0)))
        end = max(start, int(rec.get("end", start)))
        for i in range(start, min(end, len(all_frames))):
            owner.setdefault(frame_identity(all_frames[i]), str(name))
    view_of = run_view_map(per_run)
    pool: list[dict] = []
    for frame in train_frames:
        if isinstance(frame, dict):
            label = frame.get("label")
        elif isinstance(frame, (tuple, list)) and len(frame) > 1:
            label = frame[1]
        else:
            label = None
        has_line = (False if label is None
                    else bool(int(np.count_nonzero(
                        np.asarray(label) == 2)) > 0))
        sha = frame_identity(frame)              # 一帧只哈希一次（大图不便宜）
        run = owner.get(sha, "")
        pool.append({"frame": frame, "run": run,
                     "view": view_of.get(run),
                     "hash": sha,
                     "has_line": has_line})
    return pool


def random_init_block() -> dict:
    """未给 ``--init`` 时的显式记录（T16 §3.3）。

    随机初始化**本身就是完整谱系的根**，所以 ``provenance_complete=True``；
    把它显式写出来（而不是缺字段）才能让下游区分"确认是随机根"和"没有记录"。
    """
    return {"init_from": None, "init_sha16": None, "init_source": "random",
            "init_arch": None, "parent_history": None,
            "provenance_complete": True}


def _read_ckpt_dict(path) -> dict:
    """读一个 checkpoint 字典（只读文件；读不了返回 {}）。"""
    try:
        blob = torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception:                                    # noqa: BLE001
        return {}
    return blob if isinstance(blob, dict) else {}


def _opt_int(ta: dict, key: str):
    """取整数字段；**缺字段返回 None**（不编造 0——0 和"没记录"不是一回事）。"""
    v = ta.get(key)
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _role_from_run_id(run_id) -> str | None:
    """run_id 里的角色字样：``champion`` / ``production``（冻结文档给的判据）。

    两个字样同时出现时按冻结文档列出的顺序取 ``champion``（先声明的更具体）。
    """
    text = str(run_id or "").lower()
    for key in ("champion", "production"):
        if key in text:
            return key
    return None


def walk_init_chain(path, ckpt, *, depth_limit: int = 16):
    """沿 ``--init`` 的父链向上走，返回 ``(完整, run_id 链, 角色, 说明)``。

    "谱系完整"的判据（契约 §3.3，逐环检查，缺一不算）：

    * 每一环的 ``train_args`` 都必须**显式**记录 ``init_from``/``init_sha16``/
      ``init_source`` 三个字段——缺字段（旧 checkpoint）就是 False，不因为
      "看起来像从头训练的"就补齐；
    * 非根环节要能读到父文件、且父文件自身没记 ``provenance_complete=False``；
    * 链的根必须 ``init_from`` 为空**且** ``init_source == "random"``（随机初始化
      本身是完整谱系的根，但必须是显式记录的 random）。
    """
    chain_run_ids: list[str] = []
    role: str | None = None
    cur_ckpt = ckpt if isinstance(ckpt, dict) else {}
    seen = {str(Path(path).resolve()) if Path(path).exists()
            else str(Path(path))}
    for _depth in range(int(depth_limit)):
        ta = cur_ckpt.get("train_args")
        ta = ta if isinstance(ta, dict) else {}
        if not ("init_from" in ta and "init_sha16" in ta
                and "init_source" in ta):
            return (False, chain_run_ids, role,
                    "父链有一环的 train_args 缺 init_from/init_sha16/"
                    "init_source 记录（旧 checkpoint，不能当完整谱系）")
        rid = cur_ckpt.get("run_id") or ta.get("run_id") or ""
        if str(rid).strip():
            chain_run_ids.append(str(rid))
        if role is None:
            role = _role_from_run_id(rid)
        init_from = str(ta.get("init_from") or "").strip()
        if not init_from:
            if str(ta.get("init_source") or "") != "random":
                return (False, chain_run_ids, role,
                        f"根记录的 init_source={ta.get('init_source')!r} "
                        f"不是显式 random")
            return True, chain_run_ids, role, "根为显式 random"
        if not str(ta.get("init_sha16") or "").strip():
            return False, chain_run_ids, role, "非根环节缺 init_sha16"
        if ta.get("provenance_complete") is False:
            return (False, chain_run_ids, role,
                    "链上一环自己记录了 provenance_complete=False")
        parent_path = Path(init_from)
        key = (str(parent_path.resolve()) if parent_path.exists()
               else str(parent_path))
        if key in seen:
            return False, chain_run_ids, role, "init_from 成环"
        seen.add(key)
        nxt = _read_ckpt_dict(parent_path) if parent_path.exists() else {}
        if not nxt:
            return (False, chain_run_ids, role,
                    f"父链文件读不到: {init_from}")
        cur_ckpt = nxt
    return (False, chain_run_ids, role,
            f"父链长度超过 {depth_limit}（疑似成环或异常深）")


def classify_init_source(path, ckpt, *, depth_limit: int = 16):
    """``--init`` 父 checkpoint 的来源档位 + 谱系完整性。

    来源判定按冻结契约：父 run_id 有 champion/production 字样 → 该档；父链上
    某一环有 → 该档；父的 ``init_source`` 自己记了 champion/production → 继承；
    父没有 ``init_from``（随机根）→ ``random``。**缺记录时按 random 记并让
    ``provenance_complete=False`` 把不确定性显式带出去**——判定侧不得把 False
    当完整谱系，也不要求这个三值枚举里存在 "unknown"。
    """
    ta = ckpt.get("train_args") if isinstance(ckpt, dict) else None
    ta = ta if isinstance(ta, dict) else {}
    # 冻结契约的第一判据：**父自己的 run_id** 有 champion/production 字样。
    # 先单独判它，因为旧 checkpoint 可能没有完整的 init_* 记录（链走不动），
    # 但 run_id 仍在——"来源档位"与"谱系完整性"是两个独立的问题。
    parent_role = _role_from_run_id(ckpt.get("run_id") or ta.get("run_id"))
    complete, chain, role, why = walk_init_chain(path, ckpt,
                                                 depth_limit=depth_limit)
    source = parent_role or role
    if source is None:
        recorded = str(ta.get("init_source") or "")
        if recorded in ("champion", "production"):
            source = recorded
    if source is None:
        source = "random"
    return source, bool(complete), list(chain), str(why)


def init_provenance(path, ckpt, *, width: float) -> dict:
    """``--init CKPT`` 的谱系记录（写进 train_hist 顶层 init 块与 checkpoint）。

    架构不一致（父记录 width 与本次 ``--width`` 不同）**直接报错**：容量对照
    跑出来的 checkpoint 按默认宽度加载会 size mismatch，静默部分加载只会把
    "换了容量"混进"换了初始化"的结论里。父没记 width 时不阻断（由
    ``load_state_dict(strict=True)`` 兜底），但会在 stderr 说明。
    """
    p = Path(path)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise SystemExit(f"--init 的 checkpoint 缺少 state_dict: {p}")
    ta = ckpt.get("train_args")
    ta = ta if isinstance(ta, dict) else {}
    arch = ta.get("arch_args")
    arch = arch if isinstance(arch, dict) else {}
    parent_width = arch.get("width")
    if parent_width is None:
        print(f"[train] 注意：--init 的父 checkpoint 没有 arch_args.width，"
              f"架构一致性改由 load_state_dict(strict=True) 兜底", flush=True)
    elif abs(float(parent_width) - float(width)) > 1e-9:
        raise SystemExit(
            f"--init 架构不一致：父 checkpoint width={parent_width}，本次 "
            f"--width={width}。拒绝静默部分加载；容量对照请显式给匹配的 --width")
    source, complete, chain, why = classify_init_source(p, ckpt)
    run_id = ckpt.get("run_id") or ta.get("run_id")
    dataset_id = ckpt.get("dataset_id")
    print(f"[train] init 谱系：init_source={source} "
          f"provenance_complete={complete}（{why}）", flush=True)
    if chain:
        print(f"[train] init 父链 run_id: {chain[:6]}", flush=True)
    return {
        "init_from": str(p),
        "init_sha16": file_sha16(p),
        "init_source": source,
        "init_arch": (None if parent_width is None else float(parent_width)),
        "parent_history": {
            "run_id": (str(run_id) if str(run_id or "").strip() else None),
            "steps_done": _opt_int(ta, "steps_done"),
            "total_steps": _opt_int(ta, "total_steps"),
            "dataset_id": (str(dataset_id)
                           if str(dataset_id or "").strip() else None),
        },
        "provenance_complete": bool(complete),
    }


def _write_train_hist(out_dir, hist: dict) -> None:
    """把 train_hist.json 立刻落盘（quota 模式每轮调用，训练中途可查）。"""
    (Path(out_dir) / "train_hist.json").write_text(
        json.dumps(hist, ensure_ascii=False, indent=1), encoding="utf-8")


def _lowlight_remap(colour: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """把整帧归一到真低光的天空亮度区间（预注册 §1.1 第 1 条）。

    真低光与"白天压暗"的区别在**天空也暗**：S8 实测真夜间天空 p90=86，
    而原池白天暗路面天空 p90=203-214。单纯乘系数会同时压暗天空和路面，
    但保留了两者的比值；这里按天空锚点做仿射映射，让天空落到目标区间，
    路面随之落到真低光的相对位置。
    """
    h = colour.shape[0]
    top = colour[:max(h // 4, 1)].max(axis=2).astype(np.float32)
    sky = float(np.percentile(top, 90))
    if sky < 1.0:
        return colour
    target = float(rng.uniform(80.0, 120.0))
    gain = target / sky
    return np.clip(colour.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def _headlight_cone(colour: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """叠加前照灯径向增益（预注册 §1.1 第 2 条）。

    源点在画面底部中心，近场增益高、远场趋零——这是车灯在路面上的
    真实分布。只在低光帧上有意义（白天开灯不影响成像），所以由调用方
    决定是否调用。
    """
    h, w = colour.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = float(h) * 0.98, float(w) * 0.5
    r = np.sqrt(((yy - cy) / max(h, 1)) ** 2 + ((xx - cx) / max(w, 1)) ** 2)
    r = r / max(float(r.max()), 1e-6)
    near = float(rng.uniform(0.30, 0.60))
    gain = 1.0 + near * np.clip(1.0 - r * 2.2, 0.0, 1.0) ** 1.5
    out = colour.astype(np.float32) * gain[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _lowlight_noise(colour: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """低光噪声：暗区噪声更大（预注册 §1.1 第 3 条）。

    高 ISO 下噪声方差与信号成反比（暗区增益更高）。用与亮度成反比的
    σ 生成高斯噪声，比均匀噪声更接近真实传感器行为。
    """
    f = colour.astype(np.float32)
    lum = f.max(axis=2, keepdims=True) / 255.0
    sigma = float(rng.uniform(2.0, 6.0)) * (1.0 - lum) + 0.5
    noise = rng.normal(0.0, 1.0, f.shape).astype(np.float32) * sigma
    return np.clip(f + noise, 0, 255).astype(np.uint8)


def _augment_lowlight(colour: np.ndarray,
                      rng: np.random.Generator) -> np.ndarray:
    """真低光增强三项串联（预注册 §1.1）。

    只在 ``--aug-lowlight`` 打开时由 ``_augment`` 调用。三项各自独立
    掷骰，允许部分组合（例如只有噪声、没有光锥）。
    """
    if rng.random() < 0.85:
        colour = _lowlight_remap(colour, rng)
    if rng.random() < 0.70:
        colour = _headlight_cone(colour, rng)
    if rng.random() < 0.80:
        colour = _lowlight_noise(colour, rng)
    return colour


def _white_line_pixels(colour: np.ndarray, label: np.ndarray) -> np.ndarray:
    """白线像素的 bool 掩码（numpy 版，与 ``seg_losses.white_line_mask`` 同口径）。

    材质平衡 M2/M3 用。口径见 ``T16_MATERIAL_BALANCE_PREREG_20261116.md`` §2：
    ``label==2 & (R-B <= 10) & (max(R,G,B) >= 150)``。注解调色板不区分
    白/黄（west 左右线都是 ``SOLID_LINE``），所以只能从 RGB 推。
    """
    line = np.asarray(label) == 2
    if not line.any():
        return line
    px = np.asarray(colour).astype(np.int16)[line]
    rb = px[:, 0] - px[:, 2]
    mx = px.max(axis=1)
    out = np.zeros_like(line)
    out[line] = (rb <= WHITE_RB_MAX) & (mx >= WHITE_MX_MIN)
    return out


def _shadow_field(rng: np.random.Generator, h: int, w: int,
                  cells_h: int, cells_w: int) -> np.ndarray:
    """把一张粗随机网格平滑放大到画面尺寸（阴影斑块的明暗随机场）。"""
    import cv2
    grid = rng.random((max(2, cells_h), max(2, cells_w))).astype(np.float32)
    return cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)


def _augment_dappled_shadow(colour: np.ndarray,
                            rng: np.random.Generator) -> np.ndarray:
    """斑驳树影（T16 §8.65）：只改像素值，不改标签。

    树影是没照到的光，所以按光学的方式做——每个像素保留自己的颜色，
    乘以一个透射率 T（0 到 1）：阴影外 T = 1；树冠轮廓内，枝叶间漏下的
    光形成小块亮斑，亮斑之间变暗。原先的光照扰动（亮度/对比度、色温、
    色相、低光）都是整幅画面同一个变换，没有一种会在路面上造出
    一部分亮、一部分暗的细碎起伏；部署模型把这种起伏的路面判成了背景。

    数值按 2026-12-07 停车帧上量到的真实树影定下，校准时用与那块路面相同
    灰度（约 92）的画面，量三个量：亮度比（第 95 / 第 5 百分位）、变异系数
    （标准差 / 平均），以及定义问题时所用的细碎起伏（画面缩到 192×144 后，
    车道正前方那块区域里像素灰度相对 5×5 邻域平均的偏差的标准差）。

    真实树影：亮度比 2.13，变异系数 0.24，细碎起伏约 10。
    最暗处透射率 0.22、斑块 1.8 px（放大到 536×403 后约 5 px，与量到的
    斑块半宽纵向 3 px、横向 6 px 相符）、受光面积 0.6。合成阴影先按存储的
    方式缩小、再放大到 536×403（模型看到的大小）后实测：亮度比 1.90–2.00，
    变异系数 0.19–0.21；在灰度 92 的画面上缩小后，细碎起伏 11.2。
    三项都与真实树影相符，所以取这组数值。

    这个量随路面的亮度变化：训练帧的路面灰度中位数约 137，比停车处亮，
    同样的阴影在训练帧上量到的细碎起伏中位数约 18–20。这是乘法阴影的
    性质（阴影按比例减弱光），不是合成与真实有差别。

    这组数值的对照实验结果（T16 §8.66）：训练之后模型能把停车处树影下的路面
    认出来（最后一轮的检查点，两个随机种子的最低比例 0.75 和 0.92，不加阴影的
    四个对照是 0.37–0.42），代价有两个：没见过的数据上线 IoU 低于全部四个对照
    （折 W 留出组 0.337 和 0.361，对照 0.366–0.429）；路缘以外 1.5–3 m 的地面
    被认成路面的比例是 0.80 和 0.87（对照 0.07–0.53）。所以它没有部署，开关
    默认关闭。换一组数值是否能在认出树影的同时不带来这两个代价，没有试过。
    """
    import cv2
    h, w = colour.shape[:2]
    floor = 0.22            # 阴影最暗处到达的光
    patch_px = 1.8         # 一个亮斑或暗斑的大小（本函数在存储尺寸 192×144 上执行）
    light_share = 0.6      # 树冠轮廓内被阳光照到的面积
    # 树的位置：一到两个大的柔和轮廓，中心落在画面上部 30% 以下；轮廓的上缘
    # 可以伸得更高，由下面的 fade 压到零
    envelope = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(int(rng.integers(1, 3))):
        cy = rng.uniform(0.3 * h, 1.1 * h)
        cx = rng.uniform(-0.2 * w, 1.2 * w)
        ry = rng.uniform(0.3, 0.7) * h
        rx = rng.uniform(0.35, 0.9) * w
        d = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
        envelope = np.maximum(envelope, np.exp(-1.5 * d).astype(np.float32))
    # 枝叶：两种大小的亮斑，边缘清楚；斑块横向略长于纵向
    n_h = max(2, int(round(h / patch_px)))
    n_w = max(2, int(round(w / (1.6 * patch_px))))
    coarse = _shadow_field(rng, h, w, max(2, n_h // 3), max(2, n_w // 3))
    leaves = 0.7 * _shadow_field(rng, h, w, n_h, n_w) + 0.3 * coarse
    # 平移到受光面积为 light_share，再把中间值推向亮或暗
    leaves = leaves + (light_share - 0.5)
    leaves = np.clip((leaves - 0.5) * 6.0 + 0.5, 0.0, 1.0)
    # 画面上部：阴影在顶部为零，到高度 30% 处淡入到完整强度（天空里没有影子）。
    # 取平方而不是直线：直线在紧贴顶部的几行就有可观的强度（实测最上面 10%
    # 的画面亮度下降 22），平方后同一处只有约 11% 的强度
    fade = np.clip(yy / (0.3 * h), 0.0, 1.0).astype(np.float32) ** 2
    transmission = 1.0 - envelope * fade * (1.0 - floor) * (1.0 - leaves)
    out = colour.astype(np.float32) * transmission[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _augment(frame, rng: np.random.Generator,
            line_morph: bool = False, scale_jitter: float = 0.0,
            lowlight: bool = False, white_line_aug: float = 0.0,
            dappled_shadow: bool = False):
    """在线数据增强（colour/label 同步变换），提升路段泛化。

    关键：色相/饱和度扰动 + 模糊，逼模型学"标线结构"而不是记住
    特定路段的颜色纹理（旧模型过拟合训练路段：换路 recall 0%）。

    ``line_morph`` 开启标线形态扰动（dilate/erode/随机擦除）。实验
    （v7）证明它对标线 IoU 是负优化（0.33 -> 0.03，训练/留出集都是），
    默认关闭；仅作消融保留。
    """
    import cv2

    colour, label = frame[:2]
    if rng.random() < 0.5:                      # 水平翻转
        colour = np.fliplr(colour).copy()
        label = np.fliplr(label).copy()
    if rng.random() < 0.8:                      # 亮度/对比度扰动（光照鲁棒：
        a = float(0.6 + 0.8 * rng.random())     # 覆盖晨/午/昏/夜差异）
        b = float(-35.0 + 70.0 * rng.random())
        colour = np.clip(colour.astype(np.float32) * a + b,
                         0, 255).astype(np.uint8)
    if rng.random() < 0.5:                      # 色温扰动：R/B 通道独立增益
        rg = float(0.88 + 0.24 * rng.random())  # （模拟清晨偏红/黄昏偏橙）
        bg = float(0.88 + 0.24 * rng.random())
        c = colour.astype(np.float32)
        c[..., 0] *= rg
        c[..., 2] *= bg
        colour = np.clip(c, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:                      # 色相/饱和度扰动（换路面颜色）
        hsv = cv2.cvtColor(colour, cv2.COLOR_RGB2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + int(rng.integers(-20, 21))) % 180
        s_gain = float(0.6 + 1.0 * rng.random())
        hsv[..., 1] = np.clip(hsv[..., 1] * s_gain, 0, 255)
        v_gain = float(0.85 + 0.3 * rng.random())
        hsv[..., 2] = np.clip(hsv[..., 2] * v_gain, 0, 255)
        colour = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    if rng.random() < 0.35:                     # 模糊（模拟行驶运动模糊）
        k = int(rng.integers(3, 8)) | 1
        colour = cv2.GaussianBlur(colour, (k, k), 0)
    if scale_jitter > 0 and rng.random() < 0.5:
        # 多尺度抖动（2026-11-02 代码臂）：模拟相机高度/焦距与目标距离差异。
        # colour 线性缩放、label 最近邻（类号不变），再随机裁剪或边缘复制
        # 补齐回原尺寸（不引入 255 ignore 语义，label 值域保持 0/1/2）。
        s = 1.0 + float(rng.uniform(-scale_jitter, scale_jitter))
        oh, ow = colour.shape[:2]
        nh = max(16, int(round(oh * s)))
        nw = max(16, int(round(ow * s)))
        colour = cv2.resize(colour, (nw, nh), interpolation=cv2.INTER_LINEAR)
        label = cv2.resize(label, (nw, nh), interpolation=cv2.INTER_NEAREST)
        if nh >= oh:
            y0 = int(rng.integers(0, nh - oh + 1))
            colour, label = colour[y0:y0 + oh], label[y0:y0 + oh]
        else:
            py_t = (oh - nh) // 2
            pad = (py_t, oh - nh - py_t)
            colour = np.pad(colour, (pad, (0, 0), (0, 0)), mode="edge")
            label = np.pad(label, (pad,), mode="edge")
        if nw >= ow:
            x0 = int(rng.integers(0, nw - ow + 1))
            colour, label = colour[:, x0:x0 + ow], label[:, x0:x0 + ow]
        else:
            px_t = (ow - nw) // 2
            pad = (px_t, ow - nw - px_t)
            colour = np.pad(colour, ((0, 0), pad, (0, 0)), mode="edge")
            label = np.pad(label, ((0, 0), pad), mode="edge")
    if rng.random() < 0.7:                      # 随机裁剪后缩放回原尺寸
        h, w = colour.shape[:2]
        ch, cw = int(h * 0.85), int(w * 0.85)
        y0 = int(rng.integers(0, h - ch + 1))
        x0 = int(rng.integers(0, w - cw + 1))
        colour = cv2.resize(colour[y0:y0 + ch, x0:x0 + cw], (w, h),
                            interpolation=cv2.INTER_AREA)
        label = cv2.resize(label[y0:y0 + ch, x0:x0 + cw], (w, h),
                           interpolation=cv2.INTER_NEAREST)
    if dappled_shadow and rng.random() < 0.5:
        # 放在几何变换之后：阴影随画面一起翻转、裁剪、缩放，位置与原帧无关
        colour = _augment_dappled_shadow(colour, rng)
    if lowlight:
        # 放在几何增强之后：几何变换不改变亮度统计，先做完再按天空锚点
        # 重映射，避免裁剪改变天空区域导致增益算错。
        colour = _augment_lowlight(colour, rng)
    if white_line_aug > 0.0 and rng.random() < 0.5:
        # 材质平衡 M3（预注册 T16_MATERIAL_BALANCE_PREREG_20261116）：
        # 只对**白线像素**做亮度/对比抖动，逼模型不依赖白线的绝对亮度。
        # 与全局亮度扰动（上面那条 0.6–1.4 增益）的区别：那条对所有像素
        # 同增益，白线与路面的**对比度**不变；这里单独改白线，直接改变
        # 对比度，针对的正是"白线对比低 -> 模型学成低置信"的机制。
        # 只改像素值，**不改标签**。
        wm = _white_line_pixels(colour, label)
        if wm.any():
            lo = 1.0 - float(white_line_aug)
            hi = 1.0 + float(white_line_aug)
            gain = float(rng.uniform(lo, hi))
            offset = float(rng.uniform(-40.0, 40.0)) * float(white_line_aug)
            c = colour.astype(np.float32)
            c[wm] = np.clip(c[wm] * gain + offset, 0, 255)
            colour = c.astype(np.uint8)
    if line_morph and rng.random() < 0.45 and (label == 2).any():
        # 标线形态扰动：模拟远距离细线/断线/磨损，逼模型学标线结构
        # 而不是记住粗线。粗线->弥合（dilate），细线->收缩（erode），
        # 或随机擦除几段（虚线/磨损），三种都以真实物理为约束：
        # 擦除掉的标线底下是沥青路面（1），不是背景。
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        line = (label == 2).astype(np.uint8)
        r = rng.random()
        if r < 0.4:                             # 弥合断裂：标线变粗/连上
            line2 = cv2.dilate(line, k, iterations=1).astype(bool)
            label[line2] = 2
        elif r < 0.75:                          # 远处细线：标线收缩变细
            line2 = cv2.erode(line, k, iterations=1).astype(bool)
            label[line.astype(bool) & ~line2] = 1
        else:                                   # 随机擦除段：虚线/磨损
            erase = np.zeros_like(label, dtype=bool)
            for _ in range(int(rng.integers(1, 4))):
                ys = int(rng.integers(0, label.shape[0] - 6))
                xs = int(rng.integers(0, label.shape[1] - 6))
                hh = int(rng.integers(2, 12))
                ww = int(rng.integers(2, 12))
                erase[ys:ys + hh, xs:xs + ww] = True
            label[erase & line.astype(bool)] = 1
    qualification = frame[2] if isinstance(frame, (tuple, list)) \
        and len(frame) >= 3 else None
    return ((colour, label, qualification)
            if qualification is not None else (colour, label))


def orig_pool_frames(train_frames: list, train_bounds: list[tuple[int, int]],
                     per_run: dict, n_orig_runs: int) -> list:
    """从**混练**训练帧里切出原池那部分（Stage 4f 锚定用）。

    ``--runs`` 里原池目录在前、proving 池由驱动脚本追加在末尾，``per_run``
    与 ``train_bounds`` 都按同一顺序排列，所以前 ``n_orig_runs`` 段就是原池。
    直接拿 ``train_frames`` 锚定会把 proving 帧一起算进去——那等于把统计
    锚到混合域，Stage 4f 首臂实测 foldW 只回到 0.4662（要 ≥0.5530），
    正是这个缺陷。

    ``n_orig_runs <= 0`` 时返回全部（纯原池训练，没有 proving）。
    """
    if n_orig_runs <= 0 or n_orig_runs >= len(train_bounds):
        return list(train_frames)
    out: list = []
    for s, e in train_bounds[:int(n_orig_runs)]:
        out.extend(train_frames[max(0, s):max(0, e)])
    return out


def bn_anchor_orig(model, frames, to_tensor, device, *, max_frames: int = 400,
                   batch: int = 8) -> dict:
    """把 BN running stats 精确重估到**原池**帧上（Stage 4f，默认不调用）。

    为什么需要：训练批次是 proving 与原池混采，BN 在 train 模式用批内统计
    归一化、running stats 因此永远是两域的混合值；评测走 running stats，
    原域留出就被 proving 的外观推偏。Stage 4f 只读诊断实测：混练臂
    （ratio 0.5）相对基线的 BN 均值漂移 0.85 sd（最大 2.40 sd），在 foldW
    训练侧帧上重估后 foldW line IoU 0.3928 → 0.4991、foldC 0.5584 →
    0.6426，而 P 折仍 0.5189（门 +5 pp）。见
    ``docs/T16_P4_TRAINING_STAGE4F_PREREG_20261114.md``。

    ``momentum=None`` + ``reset_running_stats()`` 让 PyTorch 用累积平均，
    结果精确等于全量统计（不是动量近似）。只读前向，不改权重。
    """
    import torch as _torch

    mods = [m for m in model.modules()
            if isinstance(m, _torch.nn.BatchNorm2d)]
    if not mods:
        return {"applied": False, "why": "no BatchNorm2d"}
    saved = [(m.momentum, m.training) for m in mods]
    for m in mods:
        m.reset_running_stats()
        m.momentum = None
    model.train()
    n = 0
    limit = min(len(frames), int(max_frames))
    try:
        with _torch.no_grad():
            for i in range(0, limit, int(batch)):
                chunk = frames[i:min(i + int(batch), limit)]
                if not chunk:
                    break
                xs = _torch.stack([to_tensor(f, device)[0] for f in chunk])
                model(xs)
                n += len(chunk)
    finally:
        for m, (mom, was_training) in zip(mods, saved):
            m.momentum = mom
            m.train(was_training)
    return {"applied": True, "frames": int(n),
            "method": "reset_running_stats+momentum=None"}


def reanchor_checkpoint_pair(out_dir, model, frames, to_tensor, device, *,
                             max_frames: int = 400, batch: int = 8,
                             orig_runs_count: int = 0) -> dict:
    """把 ``checkpoint_last.pt`` 与 ``best.pt`` 的 BN 统计锚定到原池帧。

    2026-12-10 修正：旧实现先对内存中的**最后一轮**模型锚定一次，再把
    ``model.state_dict()`` 同时写进两个文件。若 ``best.pt`` 是早停选出的
    非最后一轮，它的权重会被最后一轮静默覆盖，``best.pt`` 名不副实
    （§8.81（六）记录的隐患）。现在两个文件各用**自己的 state_dict** 重新
    锚定：last 用内存模型，best 先 ``load_state_dict`` 再跑一次 BN 重估；
    非 BN 权重逐位保持。锚定只改 running stats，两个文件的其他字段（含
    ``train_args``）原样保留。

    返回 ``{"checkpoint_last": report}``；若 ``best.pt`` 存在再加 ``"best"``。
    """
    out: dict = {}
    last_path = Path(out_dir) / "checkpoint_last.pt"
    if last_path.is_file():
        doc = torch.load(last_path, map_location="cpu", weights_only=False)
        rep = bn_anchor_orig(model, frames, to_tensor, device,
                             max_frames=max_frames, batch=batch)
        rep["orig_runs_count"] = int(orig_runs_count)
        rep["candidate_frames"] = len(frames)
        doc["state_dict"] = model.state_dict()
        ta = dict(doc.get("train_args") or {})
        ta["bn_anchor_orig"] = dict(rep)
        doc["train_args"] = ta
        torch.save(doc, last_path)
        out["checkpoint_last"] = rep
    best_path = Path(out_dir) / "best.pt"
    if best_path.is_file():
        doc = torch.load(best_path, map_location="cpu", weights_only=False)
        # 关键：先把 best 自己的权重装回模型，再锚定。直接沿用内存中的
        # 最后一轮 state_dict 会把早停选出的 best 权重换掉。
        model.load_state_dict(doc["state_dict"])
        rep = bn_anchor_orig(model, frames, to_tensor, device,
                             max_frames=max_frames, batch=batch)
        rep["orig_runs_count"] = int(orig_runs_count)
        rep["candidate_frames"] = len(frames)
        doc["state_dict"] = model.state_dict()
        ta = dict(doc.get("train_args") or {})
        ta["bn_anchor_orig"] = dict(rep)
        doc["train_args"] = ta
        torch.save(doc, best_path)
        out["best"] = rep
    return out


def refuse_silent_overwrite(out_dir, *, resume: bool,
                            overwrite: bool) -> None:
    """拒绝把新训练写进已有臂产物的目录（防静默覆盖，纯函数，可单测）。

    2026-10-05 事故：启动器 bug（``--out`` 字符串替换没命中记录里的双反斜杠
    形式）让 β=0.8 的新臂直接写进了 base6x 的 seed42 目录，覆盖了
    ``checkpoint_last.pt``/``best.pt``/``epoch_*``/``train_hist.json``。该臂的
    判定文件里记的 sha 因此对不上——只能重跑同一条确定性命令恢复（指标逐项
    复现，文件 sha 不可复现）。这里把"静默覆盖"变成**硬失败**：
    目录里已有 ``checkpoint_last.pt``/``best.pt`` 时必须显式 ``--overwrite-out``
    （``--resume`` 续训不算覆盖，放行）。
    """
    from pathlib import Path as _P
    d = _P(out_dir)
    existing = [n for n in ("checkpoint_last.pt", "best.pt")
                if (d / n).is_file()]
    if existing and not overwrite and not resume:
        raise SystemExit(
            f"[train] 拒绝写入：{d} 已有 {existing}（旧臂产物）。"
            f"要覆盖请显式 --overwrite-out；续训请用 --resume。"
            f"这条保护来自 2026-10-05 的静默覆盖事故。")


def main() -> None:
    ap = argparse.ArgumentParser(description="分割训练")
    ap.add_argument("--runs", nargs="+", required=True,
                    help="数据目录（可多个，如 logs/m5_seg/run_*）")
    ap.add_argument("--line-only-runs", nargs="*", default=[],
                    help="只标了标线的人工标注目录；非 line 像素忽略(255)，不当作背景")
    ap.add_argument("--thin-line-labels", type=int, default=0, metavar="N",
                    help="把标线目标侵蚀 N 像素以教模型学「细」车道线"
                         "（0=关闭）。标注的 line 类比配对消费的细线宽，"
                         "见 2026-09-11 的 IoU 与配对率反相关结论；"
                         "cv2.ximgproc 不可用时这是最便宜的骨架化近似。")
    ap.add_argument("--train-only-runs", nargs="*", default=[],
                    help="只进训练、不切到验证集的人工标注目录")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--split-gap-s", type=float, default=0.5,
                    help="相邻帧判定的时间间隔（秒）；相差不超过它的两帧"
                         "不应被切到 train/val 两侧")
    ap.add_argument("--split",
                    choices=["tail", "per-run", "by-map-scene"],
                    default="tail",
                    help="验证划分：tail=全部 run 拼接后取全局尾部 "
                         "(默认，历史行为)；per-run=每个 run 各取尾部 "
                         "val_frac 做验证，避免稀疏 run 主导验证集")
    ap.add_argument("--weak-line-oversample", type=int, default=0,
                    help="把淡线/远场带（low..high 的 line 占比）的训练帧额外重复 "
                         "N 次（增补，不替换密集标线数据）；0=关闭")
    ap.add_argument("--weak-line-low", type=float, default=0.0005)
    ap.add_argument("--weak-line-high", type=float, default=0.01)
    ap.add_argument("--min-line-frac", type=float, default=0.0,
                    help="丢弃标线像素占比低于该值的帧（如 0.003），"
                         "防止无标线路段稀释 line 监督")
    ap.add_argument("--allow-bad-road", action="store_true",
                    help="路面真值不可用的帧（凭证 ROAD 不是 measured，或命中空路面/"
                         "看天/棋盘格规则）也进入训练集。默认整帧跳过；这个开关只"
                         "用于复现旧行为的对照")
    ap.add_argument("--balance-runs", action="store_true",
                    help="多 run 等量采样：每个 run 每 epoch 贡献相同帧数"
                         "（小 run 循环补齐），防止帧数多的 run 数值主导"
                         "梯度（v9 教训：稀疏 run 淹没密集 run）")
    ap.add_argument("--line-weight", type=float, default=2.0,
                    help="extra multiplier on the line class loss weight")
    ap.add_argument("--run-weights", default="",
                    help="按 run 的采样权重，如 \"0=2.0,1=0.5\"（下标按 "
                         "训练目录顺序）。总帧数/批数不变 ⇒ 步数与对照臂相同；"
                         "用于困难样本/场景配比这类数据因子")
    ap.add_argument("--max-train-frames", type=int, default=0,
                    help="把训练帧按各 run 配额截到 N 帧（等步数对照用；0=不截）。"
                         "验证集不受影响。历史协议：与 --total-steps 互斥")
    ap.add_argument("--total-steps", type=int, default=0, metavar="N",
                    help="优化步预算（T16 §3.1）：实际 optimizer.step() 达到 N "
                         "即停。给定时 epochs 由 ceil(N/ceil(n_train/batch)) 反推、"
                         "LR 按步调度；0=关闭，走旧 epoch 协议（逐位不变）")
    ap.add_argument("--sampler", choices=("auto", "legacy", "quota"),
                    default="auto",
                    help="训练采样：auto=有 --total-steps 用 quota 否则 legacy；"
                         "quota=全池按 run/视角配额轮换（T16 §3.2，可恢复）；"
                         "legacy=按 epoch 整体洗牌（历史行为）")
    ap.add_argument("--ignore-line-class", action="store_true",
                    help="缺可信标线真值的帧：把 line 类从 softmax 分母里去掉"
                         "（既无正样本也无负样本），只训练路面/背景通道；"
                         "判据来自标签审计，不是命令行声明")
    from beamng_autopilot.experiments.labels import PAINT_SOURCE_RANK
    ap.add_argument("--paint-source", default="engine_annotation",
                    choices=tuple(PAINT_SOURCE_RANK),
                    help="标记真值来源；审计判为 usable 才监督 line 通道。"
                         "取值直接来自 PAINT_SOURCE_RANK（单一事实来源）——"
                         "实测踩到：硬编码列表会漏掉新来源（agent_revision），"
                         "训练以 argparse 报错告终")
    ap.add_argument("--line-tversky-weight", type=float, default=1.0,
                    help="line-channel Tversky term weight (FN>FP, thin-line "
                         "recall); 0 disables and falls back to pure "
                         "weighted CE")
    ap.add_argument("--line-boundary-weight", type=float, default=0.0,
                    help="边界带 Dice 权重（预注册 T16_TRAINING_SIDE_LOWLIGHT，"
                         "固定 0.5，不扫参）。默认 0 = 关闭，逐位保持既有行为")
    ap.add_argument("--band-loss-weight", type=float, default=1.0,
                    help="行带损失加权乘子（Stage 5a W1，预注册 "
                         "T16_STAGE5A_PREREG_20261115）。默认 1.0 = 关闭，"
                         "逐位保持既有行为。作用于带内**全部像素**（空间先验）")
    ap.add_argument("--band-loss-lo", type=float, default=0.35,
                    help="加权行带下界（归一化画面高度，默认 0.35）")
    ap.add_argument("--band-loss-hi", type=float, default=0.60,
                    help="加权行带上界（归一化画面高度，默认 0.60）")
    ap.add_argument("--white-line-weight", type=float, default=1.0,
                    help="白线像素 CE 加权乘子（材质平衡 M1，预注册 "
                         "T16_MATERIAL_BALANCE_PREREG_20261116）。默认 1.0 = "
                         "关闭，逐位保持既有行为。只作用于白线像素"
                         "（R-B<=10 且 mx>=150），不改类权重/空间权重/区域损失。"
                         "与 --band-loss-weight 互斥")
    ap.add_argument("--white-line-oversample", type=int, default=0,
                    help="白线帧过采样倍数（材质平衡 M2）。默认 0 = 关闭。"
                         "按白线像素占比取前一半帧重复 N 次；与 "
                         "--weak-line-oversample 的区别是选帧依据为白线占比")
    ap.add_argument("--white-line-aug", type=float, default=0.0,
                    help="白线区域亮度/对比抖动幅度（材质平衡 M3）。默认 0 = "
                         "关闭。只改训练期像素值，不改标签")
    ap.add_argument("--line-cldice-weight", type=float, default=1.0,
                    help="line-channel soft-clDice term weight (keeps the "
                         "predicted line connected); 0 disables")
    ap.add_argument("--line-tversky-alpha", type=float, default=0.3,
                    help="Tversky FP weight; alpha=beta=0.5 即无偏 Dice")
    ap.add_argument("--line-tversky-beta", type=float, default=0.7,
                    help="Tversky FN weight (beta>alpha 提细线召回,但实测"
                         "会把配对中心拉偏,见 logs/_task_v13_cldice.json)")
    # 任务指标早停：本栈上 val_mIoU 与成对率反相关，按 mIoU 选检查点会挑错
    # epoch（docs/lateral_reference_diag_20260911.md §15）。
    ap.add_argument("--task-eval-every", type=int, default=0, metavar="N",
                    help="每 N 轮用配对任务（scripts/m5_seg_task_eval.py）评估"
                         "当前权重，保留 best_task.pt；0=关（默认）")
    ap.add_argument("--task-episodes", type=int, default=4,
                    help="任务评估取最新 N 个影子 episode（默认 4）")
    ap.add_argument("--task-episode-names", nargs="*", default=None,
                    help="固定任务评估的 episode 文件名：影子集随每次实车增长，"
                         "不固定就无法跨训练比较")
    ap.add_argument("--task-min-in-lane", type=float, default=0.20,
                    metavar="F",
                    help="best_task.pt 的准入门槛：成对率再高，若该轮的 in-lane "
                         "低于 F 也不选（可用率与横向正确性在 epoch 间互相交换，"
                         "只按成对率会选中「配对多但中心错」的权重，默认 0.20）")
    ap.add_argument("--aug-scale", type=float, default=0.0, metavar="S",
                    help="多尺度抖动幅度（0.15=±15%% 缩放；0 关闭，默认）。"
                         "colour 线性/label 最近邻，随机裁或边缘复制回原尺寸")
    ap.add_argument("--line-morph", action="store_true",
                    help="enable line morphology augmentation (default "
                         "off: v7 ablation showed it hurts line IoU)")
    ap.add_argument("--aug-lowlight", action="store_true",
                    help="真低光增强（预注册 T16_TRAINING_SIDE_LOWLIGHT）："
                         "天空锚点光照再映射 + 前照灯光锥 + 低光噪声。"
                         "默认关闭，逐位保持既有行为")
    ap.add_argument("--aug-dappled-shadow", action="store_true",
                    help="斑驳树影增强（T16 §8.65）：以 0.5 的概率在画面上"
                         "叠加枝叶间漏光形成的细碎阴影，只改像素值、不改标签。"
                         "默认关闭，逐位保持既有行为")
    ap.add_argument("--bn-anchor-orig", action="store_true",
                    help="训练收尾时用**原池训练帧**精确重估 BN running "
                         "stats 再落盘（Stage 4f，预注册 "
                         "T16_P4_TRAINING_STAGE4F_PREREG_20261114）。混练把 "
                         "BN 统计推离原域，评测走 running stats 时原域留出"
                         "因此回归；本开关把它复位。默认关闭=逐位保持既有"
                         "行为")
    ap.add_argument("--bn-anchor-frames", type=int, default=400,
                    help="--bn-anchor-orig 的重估帧数上限（默认 400）")
    ap.add_argument("--orig-runs-count", type=int, default=0, metavar="N",
                    help="--runs 里前 N 个目录属于**原池**（其余是 proving 等"
                         "追加池）。--bn-anchor-orig 只锚定原池帧；0=全部视作"
                         "原池")
    ap.add_argument("--proving-adapters", action="store_true",
                    help="Stage 4h：在编码器 e1/e2/e3 后并联零初始化低秩"
                         "旁路，且**只在 proving 帧上启用**（原池帧 scale=0）。"
                         "默认关闭=逐位保持既有行为")
    ap.add_argument("--adapter-rank", type=int, default=4,
                    help="旁路低秩维度（默认 4）")
    ap.add_argument("--encoder-lr-scale", type=float, default=1.0,
                    help="Stage 4h 方案 B：编码器（e1/e2/e3/mid）学习率"
                         "相对 --lr 的倍数（1.0=单组 Adam，历史行为逐位"
                         "不变；0.1=编码器慢十倍）")
    ap.add_argument("--no-amp", action="store_true",
                    help="disable mixed-precision (AMP) training")
    ap.add_argument("--out", default=str(config.LOGS_DIR / "m5_seg" / "seg_model"))
    ap.add_argument("--resume", default=None, metavar="CHECKPOINT",
                    help="从 checkpoint_last.pt 续训（跳过已完成的 epoch）")
    ap.add_argument("--init", default=None, metavar="CHECKPOINT",
                    help="只加载模型权重作为初始化；优化器/学习率/epoch 从头开始")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite-out", action="store_true",
                    help="允许写入已有 checkpoint_last.pt/best.pt 的目录"
                         "（默认拒绝，防静默覆盖旧臂产物）")
    # --- T14 实验台账（全部可选：不传时行为与以前完全一致）--------------
    ap.add_argument("--dataset-id", default="", metavar="ID",
                    help="数据版本 id（由 experiments.manifest 生成），写进 "
                         "checkpoint 与事件，保证权重能追溯到一个不可变版本")
    ap.add_argument("--dataset-manifest", default=None, metavar="JSON",
                    help="清单文件：只用于记录与校验，不改变读取的 run 列表")
    ap.add_argument("--run-id", default="", metavar="ID",
                    help="实验 run id（事件流的第一个字段）")
    ap.add_argument("--candidate-id", default="", metavar="ID",
                    help="候选 id（一个因子一个候选）")
    ap.add_argument("--events", default=None, metavar="JSONL",
                    help="往该事件文件追加 epoch_end 事件（T14 事件协议）")
    # --- 训练过程可视化（可选；不传 --metrics-run 时不写任何指标）--------
    ap.add_argument("--metrics-run", default=None, metavar="RUN_ID",
                    help="逐 step 指标写进 logs/experiments/<RUN_ID>/metrics.jsonl，"
                         "供 scripts/m5_train_monitor.py 实时查看")
    ap.add_argument("--task-name", default="", metavar="NAME",
                    help="看板状态栏显示的任务名（默认用 run id）")
    ap.add_argument("--monitor-interval", type=float, default=2.0, metavar="S",
                    help="硬件采样周期（秒），默认 2 s：GPU 功耗/利用率/显存、"
                         "CPU 利用率、系统内存")
    ap.add_argument("--stop-after", type=int, default=None, metavar="N",
                    help="跑到第 N 轮就落盘退出（用于验证『中断续训≈未中断』："
                         "调度器仍按 --epochs 建，所以学习率计划与未中断时一致；"
                         "改 --epochs 会改变 LR 计划，那不是中断，是换配方）")
    ap.add_argument("--save-every-epoch", action="store_true",
                    help="每个 epoch 另存 epoch_XX.pt。方案 §4 要求『保存所有被任务"
                         "评估的 epoch』，便于按下游指标重选；也是定位"
                         "『续训≠未中断』差异在哪一步的唯一办法")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                    help="训练设备。auto=有 CUDA 就用 CUDA；cpu 用于确定性"
                         "核对（见 --deterministic：CUDA 上 nll_loss2d 没有确定性"
                         "实现，逐位比较只能在 CPU 上做）")
    ap.add_argument("--deterministic", action="store_true",
                    help="强制确定性内核（cudnn.deterministic + "
                         "use_deterministic_algorithms + CUBLAS workspace）："
                         "T14 要求『中断续训≈未中断』可验证；默认关闭，因为"
                         "它会让训练变慢，且部分算子没有确定性实现会直接报错")
    ap.add_argument("--arch", choices=("plain", "strip"), default="plain",
                    help="SegUNet 架构变体：plain=原版；strip=条带先验"
                         "（非对称 1×k/k×1 卷积，细长结构感受野各向异性）")
    ap.add_argument("--width", type=float, default=1.0,
                    help="模型通道宽度倍数（容量对照用）：1.0 = 原版（与原"
                         "checkpoint 逐位一致），2.0 = 通道翻倍（参数约 4 倍）。"
                         "数据与步数不变时，它单独改变容量")
    ap.add_argument("--vram-frac", type=float, default=0.6,
                    help="max fraction of GPU VRAM training may use; keeps "
                         "headroom for the running game so its rendering "
                         "never starves (white windows)")
    args = ap.parse_args()
    from beamng_autopilot.experiments.reproducibility import source_snapshot
    source_before = source_snapshot(config.PROJECT_ROOT)
    if not source_before["complete"]:
        raise SystemExit("训练源码摘要不完整：" + "; ".join(source_before["errors"]))

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    # 生效采样器 + 互斥组合校验（--max-train-frames/--total-steps、
    # --init/--resume）。放在最前面：拒绝的组合不该先花几分钟加载数据再报错。
    sampler_name = validate_arg_combos(args)

    if args.deterministic:
        # 必须在 CUDA 初始化之前设：否则 cuBLAS 仍会用非确定性 GEMM
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # CUDA 上必须 warn_only：nll_loss2d（cross_entropy）没有确定性实现，
        # 严格模式会直接 RuntimeError（实测：基线臂训练失败，报
        # "nll_loss2d_forward_out_cuda_template does not have a deterministic
        # implementation"）。warn_only 让**其余算子**确定、损失核豁免并打警告；
        # CPU 上保持严格（逐位比较只能在 CPU 做，见上面的参数说明）。
        _warn_only = str(getattr(args, "device", "cuda")) == "cuda"
        try:
            torch.use_deterministic_algorithms(True, warn_only=_warn_only)
            print("[train] 确定性模式已开（cudnn.deterministic + "
                  "use_deterministic_algorithms"
                  + (" warn_only=CUDA 损失核豁免" if _warn_only else "")
                  + " + CUBLAS workspace）", flush=True)
        except Exception as exc:             # noqa: BLE001
            print(f"[train] 确定性模式打开失败：{exc}", flush=True)
            raise
    torch.manual_seed(args.seed)
    if args.deterministic:
        import random as _random
        _random.seed(args.seed)              # python/numpy 也固定，方便比对
        np.random.seed(args.seed)
    if args.device == "cpu":
        device = "cpu"
    elif args.device == "cuda":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] device={device}", flush=True)

    # --- T14 台账：事件流 + 候选身份（不传 --events 时全为空操作）---------
    events = None
    _event = None
    if args.events:
        from beamng_autopilot.experiments.events import Event, EventLog
        _log = EventLog(Path(args.events).parent)
        _log.path = Path(args.events)
        events = _log

        def _event(phase, status, **kw):            # noqa: ANN001
            return Event(run_id=args.run_id or Path(args.events).parent.name,
                         candidate_id=args.candidate_id or "adhoc",
                         dataset_id=args.dataset_id or "unversioned",
                         config_hash=f"{args.lr:g}/{args.batch}/"
                                     f"{args.line_tversky_weight:g}",
                         seed=int(args.seed), phase=phase, status=status,
                         **kw)

        # 断电重启后回到 training 阶段：上一次的事件里没有终态就补一条
        last = events.last()
        if last is None or last.phase != "training":
            events.append(_event("queued", "start",
                                 note=f"runs={len(args.runs)} "
                                      f"epochs={args.epochs}"))
            events.append(_event("auditing", "ok",
                                 note=f"dataset_id={args.dataset_id or '-'} "
                                      f"manifest={args.dataset_manifest or '-'}"))
            events.append(_event("training", "started",
                                 note=f"batch={args.batch} lr={args.lr:g}"))
    if device == "cuda":
        # Cap training VRAM so a concurrently running game keeps enough
        # memory to render.  Without this, batch 16 training filled the
        # whole 12 GB card and the game's window went white.
        torch.cuda.set_per_process_memory_fraction(
            max(0.1, min(1.0, args.vram_frac)))

    line_only_dirs = {Path(p).name for p in args.line_only_runs}
    train_only_runs = {Path(p).name for p in args.train_only_runs}
    frames, per_run = load_frames([Path(p) for p in args.runs],
                                  args.min_line_frac,
                                  line_only_dirs=line_only_dirs,
                                  thin_line=int(args.thin_line_labels or 0),
                                  allow_bad_road=bool(args.allow_bad_road))
    n = len(frames)
    train_frames, val_frames = split_frames(
        frames, per_run, args.split if args.split != "by-map-scene" else "tail",
        args.val_frac, train_only_runs=train_only_runs)
    if args.split == "by-map-scene":
        # Plan E7: split by map/scene group (the run name carries the
        # scene - and the map when the run recorded one), never by
        # shuffling frames, and AUDIT the result: a group on both sides or
        # a map with no validation frames is reported, not trusted.
        refs = []
        meta_notes: list[str] = []
        for _name, _rec in per_run.items():
            _fracs = _rec.get("fracs") or []
            _meta = _rec.get("meta")
            if _meta:
                # identity comes from the recording; the INDEX comes from
                # the kept sequence, because min_line_frac filtering drops
                # frames and the meta's own counter knows nothing about it
                _ident, _n = frame_refs_from_meta(_meta, run=_name)
                meta_notes.extend(_n)
                if _rec.get("meta_error"):
                    meta_notes.append(f"{_name}: meta unreadable "
                                      f"({_rec['meta_error']})")
                if len(_ident) < _rec["kept"]:
                    meta_notes.append(
                        f"{_name}: meta has {len(_ident)} frames but "
                        f"{_rec['kept']} were kept; the extra frames use the "
                        f"run name only")
                for _i in range(_rec["kept"]):
                    _base = _ident[_i] if _i < len(_ident) else FrameRef()
                    refs.append(FrameRef(
                        index=_rec["start"] + _i, run=_name,
                        map_name=_base.map_name, source_id=_base.source_id,
                        t=_base.t, t_wall=_base.t_wall,
                        t_is_index=_base.t_is_index, exposure=_base.exposure,
                        view=_base.view,
                        line_frac=(_fracs[_i] if _i < len(_fracs) else 0.0)))
            else:
                meta_notes.append(f"{_name}: no meta.json; the group is the "
                                  f"directory name and t is a frame index")
                refs.extend(FrameRef(index=_rec["start"] + _i, run=_name,
                                     t=float(_i), t_is_index=True,
                                     line_frac=(_fracs[_i]
                                                if _i < len(_fracs)
                                                else 0.0))
                            for _i in range(_rec["kept"]))
        if meta_notes:
            print(f"[train] 身份回退 {len(meta_notes)} 条 -> "
                  f"{meta_notes[:4]}", flush=True)
        plan = split_by_group(refs, val_frac=args.val_frac)
        train_frames = [frames[r.index] for r in plan.train]
        val_frames = [frames[r.index] for r in plan.val]
        _leak = leak_check(plan)
        _cov = coverage_digest(plan)
        print(f"[train] split by-map-scene: {len(plan.groups_train)} 训练组 / "
              f"{len(plan.groups_val)} 验证组, "
              f"帧重叠={len(_leak['leaked_frames'])}, "
              f"共享组={len(_leak['leaked_groups'])}",
              flush=True)
        if _cov["maps_without_val"]:
            print(f"[train] 注意：以下组没有验证帧 -> "
                  f"{_cov['maps_without_val']}", flush=True)
        # Cross-view: the same exposure seen by two mounts is ONE instant,
        # so those frames must stay on one side (T10).  No exposure
        # counters means the check could not run - reported as such, never
        # as "no leak".
        _xv = cross_view_leak(plan, refs)
        if not _xv["checked"]:
            print(f"[train] 跨视角检查未执行：{_xv['reason']}", flush=True)
        elif _xv["leaked_groups"]:
            print(f"[train] 严重：同一曝光的多视角被切到两侧 "
                  f"{_xv['leaked_groups'][:6]}", flush=True)
        else:
            print(f"[train] 跨视角同曝光分组 "
                  f"{_xv['n_cross_view_groups']} 组，无跨侧泄漏", flush=True)
        # Duplicated samples and temporal adjacency, reported SEPARATELY
        # (plan T10): a copied frame inflates one side while looking like
        # two samples, and two frames a fraction of a second apart are the
        # same moment of the drive.  Each section says whether it could be
        # checked at all.
        _audit = split_audit(plan, refs, gap_s=float(args.split_gap_s))
        _dup = _audit["duplicates"]
        _adj = _audit["temporal_adjacency"]
        if not _dup["checked"]:
            print(f"[train] 复制样本检查未执行：{_dup['reason']}", flush=True)
        elif _dup["n_crossing"]:
            print(f"[train] 严重：疑似同一批样本被切到两侧 "
                  f"{_dup['detail']}", flush=True)
        else:
            print(f"[train] 复制样本分组 {_dup['n_groups']} 组，"
                  f"无跨侧", flush=True)
        if not _adj["checked"]:
            print(f"[train] 时间邻近检查未执行：{_adj['reason']}", flush=True)
        elif _adj["n_crossing"]:
            print(f"[train] 注意：{_adj['n_crossing']} 对相差 ≤"
                  f"{_adj['gap_s']}s 的相邻帧被切到两侧 -> "
                  f"{_adj['detail'][:3]}", flush=True)
        else:
            print(f"[train] 时间邻近 {_adj['n_pairs']} 对（≤{_adj['gap_s']}s），"
                  f"无跨侧", flush=True)
        # Two different statements (plan T10): a FRAME on both sides is a
        # hard leak; a GROUP on both sides is what the temporal-tail
        # protocol does by construction and must be named as such instead
        # of being reported as "no leak" (or lumped in with the former).
        if _leak["leaked_frames"]:
            print(f"[train] 严重：同一帧出现在两侧 "
                  f"{_leak['leaked_frames'][:8]}", flush=True)
        if _leak["leaked_groups"]:
            print(f"[train] 协议提醒：{len(_leak['leaked_groups'])} 个组被"
                  f"时间尾切分（这是 temporal-tail 开发验证，不是 episode/组"
                  f"隔离；要组隔离请用 holdout_groups）-> "
                  f"{_leak['leaked_groups'][:6]}", flush=True)
    # 材质平衡的**设计有效性检查**（T16_MATERIAL_BALANCE_REDESIGN_PREREG_20261116
    # §4/§5 判据 5）：训练侧白线帧数必须 >= 60，否则该轮作废。
    # 上一轮 W 折的失败正是这个数实际为 0（italy 6 帧被 --split tail 划到验证侧），
    # 而当时没有任何日志能看出这一点——所以这里主动打印，不靠事后推断。
    #
    # 口径必须与预注册 §2 一致：**白线像素占该帧 line 像素 >= 0.30** 才算
    # "白线帧"。不能用 `.any()`（只要有一个白线像素就算）——两者在实测里差
    # 95 帧 vs 64 帧（2026-11-16），用错口径会让判据 5 变成空过。
    #
    # **必须在过采样之前数**（2026-11-25 修）：判据 5 问的是"训练集里有多少
    # 帧白线原料"，不是"采样后出现多少次"。原先这段在下面两个 `oversample`
    # 块的 `extend` 之后统计，`extend(_pick)` 会把同一帧复制 N 份、被分开计数，
    # 于是 `--white-line-oversample 20` 能把 3 个不同帧数成 60，判据 5 自证。
    # 历史 redesigned 两臂 `oversample` 都是 0，未受污染；但 M2 臂一旦启用就是
    # 空过。现在提前到 `weak_line_oversample` / `white_line_oversample` 之前。
    if args.white_line_weight != 1.0 or args.white_line_oversample > 0 \
            or args.white_line_aug > 0.0:
        def _is_white_frame(_f):
            _m = _white_line_pixels(_f[0], _f[1])
            _line = np.asarray(_f[1]) == 2
            if not _line.any():
                return False
            return float(_m.sum()) / float(_line.sum()) >= WHITE_LINE_FRAME_MIN_FRAC
        _tw = sum(1 for _f in train_frames if _is_white_frame(_f))
        _vw = sum(1 for _f in val_frames if _is_white_frame(_f))
        print(f"[train] 白线帧（占比>={WHITE_LINE_FRAME_MIN_FRAC}）: "
              f"训练侧 {_tw} / 验证侧 {_vw}"
              f"（材质平衡判据 5 要求训练侧 >= 60）", flush=True)
        if _tw < 60:
            print(f"[train] 警告：训练侧白线帧只有 {_tw} < 60，"
                  f"该轮按预注册 §6 作废", flush=True)
    # 弱线增补（--weak-line-oversample）追加的重复帧：按内容身份自然继承来源
    # （见 build_sampler_pool），这里不再单独记录位置
    if args.weak_line_oversample > 0 and train_frames:
        # 帧元组可能是 2 元（colour,label）或 3 元（+annotation_raw）——
        # 按索引取 label，不做定长解包（2026-11-02 实测 3 元帧在
        # --weak-line-oversample 下 ValueError: too many values to unpack）。
        _refs = [FrameRef(index=i, run="", t=float(i),
                          line_frac=float((frame[1] == 2).mean()))
                 for i, frame in enumerate(train_frames)]
        _weak = select_weak_lines(_refs, low=args.weak_line_low,
                                  high=args.weak_line_high)
        if _weak:
            _pick = [train_frames[r.index] for r in _weak]
            for _ in range(int(args.weak_line_oversample)):
                train_frames.extend(_pick)
            print(f"[train] weak-line oversample: {len(_pick)} 帧 x"
                  f"{int(args.weak_line_oversample)} 已加入训练集",
                  flush=True)
        else:
            print(f"[train] weak-line band {args.weak_line_low}.."
                  f"{args.weak_line_high}: 没有符合条件的帧", flush=True)
    if args.white_line_oversample > 0 and train_frames:
        # 材质平衡 M2（预注册 T16_MATERIAL_BALANCE_PREREG_20261116 §11.2）：
        # 按**绝对阈值**选帧，不是"取前一半"。实测白线占比是双峰的
        # （真正的白线场景 0.43–0.82，其余 ≤0.03），取前一半会把零星
        # 白线像素的帧也选进来。0.30 落在两峰之间的空档。
        # 与 --weak-line-oversample 的区别：后者按 line 像素**总占比**选
        # "弱线"，本开关按**白线**占比选"白线场景"，针对的是材质。
        _wfrac = []
        for _i, _frame in enumerate(train_frames):
            _lab = _frame[1]
            _col = _frame[0]
            _line = _lab == 2
            if not _line.any():
                continue
            _px = _col.astype(np.int16)[_line]
            _rb = _px[:, 0] - _px[:, 2]
            _mx = _px.max(axis=1)
            _w = int(((_rb <= WHITE_RB_MAX) & (_mx >= WHITE_MX_MIN)).sum())
            _f = _w / float(_line.sum())
            if _f >= WHITE_LINE_FRAME_MIN_FRAC:
                _wfrac.append((_f, _i))
        if _wfrac:
            _wfrac.sort(reverse=True)
            _pick = [train_frames[i] for _f, i in _wfrac]
            for _ in range(int(args.white_line_oversample)):
                train_frames.extend(_pick)
            print(f"[train] white-line oversample: {len(_pick)} 帧 x"
                  f"{int(args.white_line_oversample)} 已加入训练集"
                  f"（白线占比 >= {WHITE_LINE_FRAME_MIN_FRAC}；"
                  f"占比范围 {_wfrac[-1][0]:.3f}–{_wfrac[0][0]:.3f}）",
                  flush=True)
            if len(_pick) <= 8:
                print(f"[train] 警告：只有 {len(_pick)} 帧满足白线阈值，"
                      f"过采样倍数 {args.white_line_oversample} 会显著过拟合"
                      f"这些帧；结果解读需按预注册 §11.2 的限定", flush=True)
        else:
            print(f"[train] white-line oversample: 没有白线占比 >= "
                  f"{WHITE_LINE_FRAME_MIN_FRAC} 的帧", flush=True)
    train_bounds = train_run_bounds(
        frames, per_run, args.split, args.val_frac,
        train_only_runs=train_only_runs)
    if args.max_train_frames:
        before = len(train_frames)
        train_frames, train_bounds, cap_note = cap_train_frames(
            train_frames, train_bounds, int(args.max_train_frames),
            seed=args.seed)
        print(f"[train] --max-train-frames={args.max_train_frames}: "
              f"训练帧 {before} -> {len(train_frames)}（按 run 配额，"
              f"验证集不变）", flush=True)
    print(f"[train] 共 {n} 帧: 训练 {len(train_frames)} / 验证 {len(val_frames)}",
          flush=True)
    if args.balance_runs:
        n_max = max((e - s for s, e in train_bounds if e > s), default=0)
        print(f"[train] balance_runs: 每轮每 run 等量采样 "
              f"(各 {n_max} 帧/run, 共 "
              f"{len(train_bounds) * n_max} 帧/轮)", flush=True)
    print(f"[train] 类别: {CLASS_NAMES}", flush=True)
    for name, rec in sorted(per_run.items()):
        drop = rec["frames"] - rec["kept"]
        print(f"[train] run {name:<24} 帧{rec['frames']:>4} "
              f"保留{rec['kept']:>4} 丢弃{drop:>4} "
              f"line_px_frac={rec['line_px_frac']:.5f}", flush=True)
        # 路面准入的结果要看得见：跳过了多少帧、为什么、有多少帧的看天规则
        # 没查（训练目录没有带类名的调色板）。
        for reason, count in sorted((rec.get("road_skipped") or {}).items()):
            print(f"[train]   路面真值不可用，整帧跳过 {count} 帧：{reason}",
                  flush=True)
        if rec.get("road_sky_unchecked"):
            print(f"[train]   保留的帧里有 {rec['road_sky_unchecked']} 帧的看天规则"
                  "没有查（目录里没有带类名的调色板）", flush=True)

    weights = median_freq_weights(train_frames,
                                   line_weight=args.line_weight)
    print(f"[train] 类别权重: {weights.tolist()}", flush=True)

    # --- 步预算 / 续训前置（T16 §3.1）------------------------------------
    # scheduler 的 T_max 与 epoch 上界都依赖"预算"与恢复出来的 steps_done，
    # 所以必须在建 scheduler 之前定下来。旧 checkpoint 读起来仍然兼容：
    # 没有 total_steps 记录的 checkpoint 只能按 epoch 续训（见下面的拒绝）。
    resume_ckpt = None
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location=device,
                                 weights_only=False)
    budget = int(args.total_steps or 0)
    steps_done = 0
    steps_in_epoch = 0
    if resume_ckpt is not None:
        _ta_ck = resume_ckpt.get("train_args")
        _ta_ck = _ta_ck if isinstance(_ta_ck, dict) else {}
        _ck_total = int(_ta_ck.get("total_steps") or 0)
        steps_done = int(_ta_ck.get("steps_done") or 0)
        steps_in_epoch = int(_ta_ck.get("steps_in_epoch") or 0)
        if budget > 0 and _ck_total and _ck_total != budget:
            raise SystemExit(
                f"--resume 的 checkpoint 记录 total_steps={_ck_total}，与本次 "
                f"--total-steps={budget} 不一致：这是换配方，不是续训")
        if budget > 0 and not _ck_total:
            raise SystemExit(
                "--resume 的 checkpoint 没有 total_steps 记录（旧 epoch 协议）"
                "：它的 LR 计划按 epoch 调度，续到步预算会改变计划；"
                "请用同口径的 --epochs 续训")
        if budget <= 0 and _ck_total:
            budget = _ck_total
            print(f"[train] 采用 checkpoint 记录的 total_steps={budget} 续训"
                  f"（--resume 恢复同一训练任务）", flush=True)
        _ck_sampler = str(_ta_ck.get("sampler") or "")
        if _ck_sampler == "quota" and args.sampler != "legacy":
            sampler_name = "quota"                # 恢复同一采样协议
        elif _ck_sampler == "quota":
            print("[train] 警告：该 checkpoint 是 quota 采样训练的，"
                  "--sampler legacy 无法复现原采样序列（不声称逐位一致）",
                  flush=True)
    budget_mode = budget > 0
    plan = None
    if budget_mode:
        plan = plan_epochs(budget, len(train_frames), args.batch)
        epochs_eff = int(plan["epochs"])
        if int(args.epochs) != epochs_eff:
            print(f"[train] 步预算是主停止条件：--epochs={args.epochs} 与 "
                  f"ceil({budget}/{plan['steps_per_epoch']})={epochs_eff} "
                  f"不一致，按步预算取 epochs={epochs_eff}（LR 计划 T_max={budget}）",
                  flush=True)
        print(f"[train] 步预算 total_steps={budget}：steps_per_epoch="
              f"ceil({len(train_frames)}/{args.batch})="
              f"{plan['steps_per_epoch']} -> 循环上界 epochs={epochs_eff}",
              flush=True)
    else:
        epochs_eff = int(args.epochs)

    # --- init v1 谱系（T16 §3.3）：只加载权重（优化器从头）-----------------
    # 没给 --init 时也是显式记录：随机初始化本身就是完整谱系的根。
    init_block = random_init_block()
    model = SegUNet(width=float(args.width), arch=str(args.arch),
                    adapters=bool(args.proving_adapters),
                    adapter_rank=int(args.adapter_rank)).to(device)
    if args.init:
        # 先做架构/谱系核对再加载：不一致就不该有任何权重被读进来
        init_ckpt = torch.load(args.init, map_location=device,
                               weights_only=False)
        init_block = init_provenance(args.init, init_ckpt,
                                     width=float(args.width))
        if args.proving_adapters:
            # Stage 4h：init 是不带旁路的旧 checkpoint，只加载主干；旁路
            # 保持零初始化（这正是"初始状态等价于原模型"的前提）。
            _miss = model.load_state_dict(init_ckpt["state_dict"],
                                          strict=False)
            _bad = [k for k in _miss.unexpected_keys]
            _bad += [k for k in _miss.missing_keys
                     if not k.startswith("ad_e")]
            if _bad:
                raise SystemExit(
                    f"--init 与带旁路的结构不匹配（非旁路键差异）: {_bad[:5]}")
            print(f"[train] 旁路零初始化（init 无旁路键 "
                  f"{len(_miss.missing_keys)} 个，全部为 ad_e*）", flush=True)
        else:
            model.load_state_dict(init_ckpt["state_dict"])
        print(f"[train] 初始化模型权重: {args.init}（优化器从头开始；"
              f"init_source={init_block['init_source']}, "
              f"provenance_complete={init_block['provenance_complete']}）",
              flush=True)
    # Stage 4h 方案 B：编码器分层学习率。编码器（e1/e2/e3/mid）用
    # lr × encoder_lr_scale，解码器与 head 保持 args.lr。scale=1.0 时
    # 等价于单组 Adam(model.parameters())——历史行为逐位不变。
    _enc_scale = float(args.encoder_lr_scale)
    if _enc_scale != 1.0:
        _enc_names = ("e1.", "e2.", "e3.", "mid.")
        _enc_params, _rest_params = [], []
        for _name, _p in model.named_parameters():
            (_enc_params if _name.startswith(_enc_names)
             else _rest_params).append(_p)
        opt = torch.optim.Adam(
            [{"params": _enc_params, "lr": args.lr * _enc_scale},
             {"params": _rest_params, "lr": args.lr}], lr=args.lr)
        print(f"[train] 编码器分层 lr：编码器 {len(_enc_params)} 张量 "
              f"lr={args.lr * _enc_scale:g}，其余 {len(_rest_params)} 张量 "
              f"lr={args.lr:g}", flush=True)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    # 预算模式按**步**调度（T_max=N），legacy 仍按 epoch 调度（T_max=epochs）
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, budget if budget_mode else args.epochs)
    # 加权 CE 之外对 line 通道再加两个区域项：Tversky(FN>FP, 细线召回)
    # + soft-clDice(连通性, 治断线帧)。权重 0 即回退历史纯 CE 行为。
    from beamng_autopilot.vision.seg_losses import LineSegLoss
    crit = LineSegLoss(weight=weights.to(device), ignore_index=255,
                       w_tversky=args.line_tversky_weight,
                       w_cldice=args.line_cldice_weight,
                       tversky_alpha=args.line_tversky_alpha,
                       tversky_beta=args.line_tversky_beta,
                       w_boundary=args.line_boundary_weight,
                       band_weight=args.band_loss_weight,
                       band_range=(args.band_loss_lo, args.band_loss_hi),
                       white_weight=args.white_line_weight)
    if args.white_line_weight != 1.0:
        print(f"[train] 白线材质加权: weight={args.white_line_weight} "
              f"（材质平衡 M1；只作用于白线像素的 CE）", flush=True)
    if args.band_loss_weight != 1.0:
        print(f"[train] 行带损失加权: band=({args.band_loss_lo},"
              f"{args.band_loss_hi}) weight={args.band_loss_weight} "
              f"（Stage 5a W1；空间先验，带内全部像素）", flush=True)
    if (args.line_tversky_weight > 0 or args.line_cldice_weight > 0
            or args.line_boundary_weight > 0):
        print(f"[train] line region loss: tversky={args.line_tversky_weight} "
              f"cldice={args.line_cldice_weight} "
              f"boundary={args.line_boundary_weight}", flush=True)
    if args.ignore_line_class:
        print(f"[train] --ignore-line-class：paint_source={args.paint_source}；"
              f"审计判为不可信的帧其 line 类被整通道屏蔽（整批屏蔽时区域项"
              f"自动跳过，混批会报错要求拆批）", flush=True)
    use_amp = (device == "cuda") and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def to_tensor(frame, dev):
        colour, label = frame[:2]
        # All sources must share one batch shape: Tech captures are
        # 536x403 while the user's manual line frames are 400x300.
        # Resize RGB smoothly and labels with nearest-neighbour so class
        # ids (including ignore=255) remain intact.
        import cv2
        colour = np.asarray(colour, dtype=np.uint8)
        label = np.asarray(label, dtype=np.uint8)
        if colour.shape[:2] != (403, 536):
            colour = cv2.resize(colour, (536, 403),
                                interpolation=cv2.INTER_AREA)
        if label.shape[:2] != (403, 536):
            label = cv2.resize(label, (536, 403),
                               interpolation=cv2.INTER_NEAREST)
        x = torch.from_numpy(colour).permute(2, 0, 1).float() / 255.0
        y = torch.from_numpy(label).long()
        return x.to(dev), y.to(dev)

    # 训练过程可视化：逐 step 指标与硬件采样（mon["store"] 为 None 时全为空操作）
    mon: dict = {"store": None, "sampler": None, "step": 0,
                 "steps_per_epoch": 0}
    # 被整通道屏蔽的帧数（证据：这一轮到底有没有真的屏蔽掉 line 监督）
    _IGN = {"frames": 0}
    _QUAL = {"frames": 0, "masked_frames": 0, "statuses": {}}

    def monitor_step(batch_i: int, ep: int, *, loss_v: float, acc_v: float,
                     lr_v: float, step_s: float) -> None:
        """写一条 train 记录；梯度范数在 backward 之后单独算（见调用处）。"""
        store = mon["store"]
        if store is None:
            return
        mon["step"] += 1
        _MON["step"] = mon["step"]
        _MON["epoch"] = ep
        store.append({"kind": "train", "step": mon["step"], "epoch": ep,
                      "loss": float(loss_v), "acc": float(acc_v),
                      "grad_norm": mon.pop("pending_grad_norm", None),
                      "lr": float(lr_v), "step_s": float(step_s),
                      "run_id": args.metrics_run})

    run_weights: dict = {}
    for _part in str(args.run_weights or "").split(","):
        _part = _part.strip()
        if not _part or "=" not in _part:
            continue
        _k, _v = _part.split("=", 1)
        try:
            run_weights[_k.strip()] = float(_v)
        except ValueError:
            raise SystemExit(f"--run-weights 解析失败: {_part!r}")
    if run_weights:
        print(f"[train] run 采样权重: {run_weights}"
              + ("（balance_runs 先按等量采样，下游权重不再叠加）"
                 if args.balance_runs else "（总帧数不变）"), flush=True)

    # Stage 4h：原池帧掩码（按 train_bounds 前 N 段）。旁路只在 proving
    # 帧上启用，原池帧走 scale=0 的原权重路径——这就是"把 proving 的
    # 线宽尺度先验隔离在旁路里"的实现。
    _orig_mask = np.zeros(len(train_frames), dtype=bool)
    if args.proving_adapters:
        _n_orig = int(args.orig_runs_count or 0)
        if _n_orig <= 0 or _n_orig >= len(train_bounds):
            _orig_mask[:] = True
        else:
            for _s, _e in train_bounds[:_n_orig]:
                _orig_mask[max(0, _s):max(0, _e)] = True
        print(f"[train] --proving-adapters：原池帧 {int(_orig_mask.sum())} / "
              f"proving 帧 {int((~_orig_mask).sum())}（旁路仅在后者启用）",
              flush=True)

    def run_epoch(fr, train: bool, ep: int = 0, balance_runs: bool = False,
                  run_bounds: list[tuple[int, int]] | None = None, *,
                  sampler: QuotaSampler | None = None, step_base: int = 0,
                  skip_steps: int = 0, max_steps: int | None = None,
                  domain_mask: np.ndarray | None = None):
        """跑一轮训练或验证；返回 ``(loss, acc, ious, present, steps)``。

        ``steps`` = 这一轮**实际**执行的 ``optimizer.step()`` 次数（验证轮 0）
        ——步预算的停止条件依据它，而不是"跑了几轮"。

        采样顺序：给 ``sampler``（quota 模式）时逐批由采样器决定；否则保持历史
        行为（整轮 ``rng.permutation`` / balance_runs / run_weights）。``skip_steps``
        用于预算停在轮中间之后的续训：跳过该轮前 N 个 batch（quota 模式不需要，
        采样器的 cursor 已经指向正确位置）。
        """
        model.train(train)
        total_loss, correct, n_pix = 0.0, 0, 0
        inter = np.zeros(N_CLASSES)
        union = np.zeros(N_CLASSES)
        # 每轮独立随机种子：旧写法 seed 只看 len(fr) 恒定不变，导致
        # 每轮增强/洗牌序列完全一致，等于数据没有随机化。
        rng = np.random.default_rng(args.seed + ep * 1000003 + len(fr))
        use_sampler = bool(train and sampler is not None)
        order = None
        if use_sampler:
            order = None                        # 顺序逐批由采样器给出
        elif train and balance_runs and run_bounds:
            order = balanced_indices(run_bounds, rng)
        elif train and run_weights and run_bounds:
            order, _w_note = weighted_run_indices(run_bounds, run_weights, rng)
            if ep == 0:
                print(f"[train] 加权采样配额/run: {_w_note['quota']} "
                      f"(总 {_w_note['total']} 帧)", flush=True)
        elif train:
            order = rng.permutation(len(fr))
        else:
            order = np.arange(len(fr))
        if use_sampler:
            # 一轮 = 池的一次配额轮换：批数 = ceil(池/batch)（与
            # plan_epochs.steps_per_epoch 同一口径）
            n_batches = max(1, -(-len(fr) // max(1, args.batch)))
        else:
            n_batches = (0 if len(order) == 0
                         else -(-len(order) // max(1, args.batch)))
        steps = 0
        n_seen = 0
        skipped = 0
        for bi in range(n_batches):
            if use_sampler:
                idx = sampler.next_batch()
            else:
                if train and skipped < int(skip_steps or 0):
                    skipped += 1
                    continue
                idx = [int(j) for j in
                       order[bi * args.batch:(bi + 1) * args.batch]]
            if not idx:
                continue
            _t_step0 = time.perf_counter()
            batch = [fr[int(j)] for j in idx]
            n_seen += len(batch)
            if train:
                if budget_mode:
                    # 预算模式：每个优化步一条独立增广随机流（种子含全局步号，
                    # step_base+steps）。这样"停在轮中间再恢复"时，后续每一步
                    # 的增广与不中断逐位一致；legacy 模式沿用整轮一条流（历史
                    # 行为不动）。
                    _arng = np.random.default_rng(
                        [int(args.seed), 0x5EED, int(step_base) + steps])
                else:
                    _arng = rng
                batch = [_augment(f, _arng, line_morph=args.line_morph,
                                    scale_jitter=float(args.aug_scale),
                                    lowlight=bool(args.aug_lowlight),
                                    white_line_aug=float(args.white_line_aug),
                                    dappled_shadow=bool(args.aug_dappled_shadow))
                         for f in batch]
            xs = torch.stack([to_tensor(f, device)[0] for f in batch])
            ys = torch.stack([to_tensor(f, device)[1] for f in batch])
            if train:
                opt.zero_grad()
            # Stage 4h：批内按域拆开前向（原池 scale=0 / proving scale=1），
            # 再按样本顺序拼回 logits。批内单域时只有一次前向，与关闭旁路
            # 时的计算图完全相同。
            _dom_split = None
            if args.proving_adapters and domain_mask is not None:
                _flags = [bool(domain_mask[int(j)]) for j in idx]
                if any(_flags):
                    _dom_split = _flags
            # Validation must not build autograd graphs: it halves the
            # peak VRAM and keeps a concurrently running game rendering.
            with torch.set_grad_enabled(train), \
                    torch.autocast("cuda", enabled=use_amp):
                if _dom_split is None:
                    logits = model(xs)
                else:
                    _parts = []
                    _orig_i = [i for i, f in enumerate(_dom_split) if f]
                    _prov_i = [i for i, f in enumerate(_dom_split) if not f]
                    if _orig_i:
                        model.set_adapter_scale(0.0)
                        _parts.append((_orig_i, model(xs[_orig_i])))
                    if _prov_i:
                        model.set_adapter_scale(1.0)
                        _parts.append((_prov_i, model(xs[_prov_i])))
                    logits = torch.empty((xs.shape[0], N_CLASSES,
                                          xs.shape[2], xs.shape[3]),
                                         device=_parts[0][1].device,
                                         dtype=_parts[0][1].dtype)
                    for _ii, _lg in _parts:
                        logits[_ii] = _lg
                    model.set_adapter_scale(1.0)
                ys_eval, cmask, _qrep = _qualification_mask(batch, ys)
                if _qrep["frames"]:
                    _QUAL["frames"] += int(_qrep["frames"])
                    _QUAL["masked_frames"] += int(_qrep["masked"])
                    for _ch, _counts in _qrep["statuses"].items():
                        dst = _QUAL["statuses"].setdefault(_ch, {})
                        for _st, _n in _counts.items():
                            dst[_st] = dst.get(_st, 0) + int(_n)
                if args.ignore_line_class:
                    flags = line_supervision_flags(ys, args.paint_source)
                    if not all(flags):
                        if cmask is None:
                            cmask = torch.ones((ys.shape[0], N_CLASSES),
                                               dtype=torch.bool, device=device)
                        if ys_eval is ys:
                            ys_eval = ys.clone()
                        for _b, _ok in enumerate(flags):
                            if _ok:
                                continue
                            # 没有可信 line 真值：目标里的 line 像素去掉（否则
                            # 损失里出现"被屏蔽的类当目标"），并把该类移出分母
                            ys_eval[_b][ys[_b] == 2] = 255
                            cmask[_b, 2] = False
                        _IGN["frames"] += sum(1 for _ok in flags if not _ok)
                loss = crit(logits, ys_eval, class_mask=cmask, rgb=xs)
            if train:
                scaler.scale(loss).backward()
                # 梯度范数要在 unscale 之后算：AMP 下 .backward() 的梯度带了
                # scaler 缩放因子，直接统计会得到一个随缩放漂移的假数。
                if mon["store"] is not None:
                    if use_amp:
                        scaler.unscale_(opt)
                    _tot = 0.0
                    for _p in model.parameters():
                        if _p.grad is not None:
                            # float64 累计：fp32 下平方可能溢出成 inf，而
                            # 非有限值既不能进 JSON 也不是有效观测
                            _tot += float(
                                _p.grad.detach().double().pow(2).sum())
                    _gn = math.sqrt(_tot) if math.isfinite(_tot) else None
                    mon["pending_grad_norm"] = _gn
                scaler.step(opt)
                scaler.update()
                monitor_step(bi * args.batch, ep, loss_v=float(loss.item()),
                             acc_v=(float(((logits.argmax(dim=1) == ys_eval)
                                           & (ys_eval != 255)).sum())
                                    / max(1, int((ys_eval != 255).sum()))),
                             lr_v=float(sched.get_last_lr()[-1]),
                             step_s=time.perf_counter() - _t_step0)
                if budget_mode:
                    # 新协议按**步**调度：每个 optimizer.step() 之后走一步
                    # （legacy 仍是每轮结束在循环里 sched.step()）
                    sched.step()
            _loss_v = float(loss.item())
            if not math.isfinite(_loss_v):
                # 方案 §4 要求 NaN 立即失败：继续跑只会把非有限权重写进
                # checkpoint，而且"跑完 40 轮"看起来像成功。
                raise FloatingPointError(
                    f"非有限损失 loss={_loss_v}（epoch {ep}, step "
                    f"{mon['step'] + 1}, lr={sched.get_last_lr()[-1]:g}）"
                    f"：按 T14 §4 立即失败，已保留此前日志")
            total_loss += _loss_v * len(batch)
            pred = logits.argmax(dim=1)
            ys_eval = ys_eval if isinstance(ys_eval, torch.Tensor) else ys
            valid = ys_eval != 255
            correct += int(((pred == ys_eval) & valid).sum())
            n_pix += int(valid.sum())
            for c in range(N_CLASSES):
                p = (pred == c) & valid
                t = (ys_eval == c) & valid
                inter[c] += int((p & t).sum())
                union[c] += int((p | t).sum())
            if train:
                steps += 1
                if max_steps is not None and steps >= int(max_steps):
                    break                        # 步预算到点：本轮的剩余帧不再走
        ious = iou_from_accum(inter, union)
        present = union > 0
        # 旧路径的分母是 len(fr)（逐位不变）；被步预算截短的一轮按实际看过
        # 的帧数算，否则 loss 看起来像"突然掉了一半"
        denom = len(fr) if max_steps is None else max(1, n_seen)
        return (total_loss / max(1, denom),
                correct / max(1, n_pix), ious, present, int(steps))

    out_dir = Path(args.out)
    # **产物保护**（2026-10-05 实测事故）：一次启动器 bug（--out 字符串替换没命中
    # 记录里的双反斜杠形式）让新臂直接写进了旧臂目录，覆盖了 seed42 的
    # checkpoint_last.pt/best.pt/epoch_*/train_hist（该臂的判定文件 sha 因此对不上，
    # 只能重跑同一确定性命令恢复、指标逐项复现但文件 sha 不可复现）。
    # 这里把"静默覆盖既有臂产物"变成**硬失败**：目录里已有 checkpoint_last.pt
    # 或 best.pt 时必须显式 --overwrite-out（--resume 续训不受影响）。
    refuse_silent_overwrite(out_dir, resume=bool(args.resume),
                            overwrite=bool(getattr(args, "overwrite_out",
                                                   False)))
    out_dir.mkdir(parents=True, exist_ok=True)
    start_ep = 0
    best_miou = -1.0
    hist = {"epoch": [], "train_loss": [], "val_miou": [], "val_acc": []}
    if args.resume:
        ckpt = resume_ckpt                       # 前面已按预算语义读过一次
        model.load_state_dict(ckpt["state_dict"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt and ckpt.get("scaler") is not None and use_amp:
            scaler.load_state_dict(ckpt["scaler"])
        start_ep = int(ckpt.get("next_epoch", epochs_eff))
        best_miou = float(ckpt.get("best_miou", -1.0))
        hist = ckpt.get("hist", hist)
        # T14：随机状态与数据版本必须一起恢复，否则"续训"与"未中断"不等价
        from beamng_autopilot.experiments.checkpoint import (
            missing_extras, restore_rng)
        _missing = missing_extras(ckpt)
        if _missing:
            print(f"[train] 注意：该 checkpoint 缺恢复字段 {_missing}；"
                  f"续训将按当前进程状态继续（不声称与未中断逐位一致）",
                  flush=True)
        else:
            _ok = restore_rng(ckpt)
            print(f"[train] 随机状态与数据版本已恢复（dataset_id="
                  f"{ckpt.get('dataset_id')}, rng_ok={_ok}）", flush=True)
        print(f"[train] 从 {args.resume} 续训, 从 epoch {start_ep} 继续 "
              f"(共 {epochs_eff}；steps_done={steps_done}"
              + (f", 本轮已做 {steps_in_epoch} 步" if steps_in_epoch else "")
              + ")", flush=True)
    if budget_mode and steps_done >= budget:
        print(f"[train] checkpoint 的 steps_done={steps_done} 已达步预算 "
              f"{budget}：不再执行优化步（只做收尾/落盘）", flush=True)

    # --- 全池配额采样器（T16 §3.2）---------------------------------------
    # quota 模式：每个 batch 的下标由 QuotaSampler 给出（替代整轮洗牌），
    # 池 = 划分后（含弱线增补）的全部训练帧；checkpoint 里存完整状态供逐位恢复。
    sampler: QuotaSampler | None = None
    if sampler_name == "quota":
        _pool = build_sampler_pool(frames, per_run, train_frames)
        _st = (resume_ckpt or {}).get("sampler_state")
        if _st:
            try:
                sampler = QuotaSampler.from_state(_st, _pool, batch=args.batch)
            except ValueError as exc:
                # 池/批大小变了就不是同一次采样任务：明确报错，不静默重排
                raise SystemExit(f"采样器状态无法恢复（{exc}）；"
                                 f"数据或 batch 变过就不能声称逐位续训")
            print(f"[train] 采样器状态已恢复：round={sampler.round} "
                  f"cursor={sampler.cursor} digest={sampler.state_digest()}",
                  flush=True)
        else:
            sampler = QuotaSampler(_pool, batch=args.batch, seed=args.seed,
                                   run_key=args.dataset_id or "adhoc")
        _rep = sampler.report()
        print(f"[train] quota 采样：池 {_rep['pool_size']} 个槽位 / "
              f"{_rep['unique_available']} 个不同帧, {len(sampler.runs)} 个 run; "
              f"steps_per_epoch={sampler.steps_per_epoch}", flush=True)

    # 任务指标校验（opt-in）：本栈上 val_mIoU 与配对任务**反相关**
    # （`scripts/m5_seg_task_eval.py`、docs/lateral_reference_diag_20260911.md
    # §15），所以按 mIoU 选 best.pt 会挑到错误的 epoch。--task-eval-every N
    # 每 N 轮用同一个评估口径量一次成对率并保留 best_task.pt；episode 列表
    # 在训练前解析一次，训练中不漂移（影子集会随每次实车增长）。
    task_eps = None
    task_measure = None
    best_task = float(ckpt.get("best_task", -1.0)) if start_ep else -1.0
    if args.task_eval_every > 0:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from m5_seg_task_eval import _episodes as _task_eps
        from m5_seg_task_eval import measure as _task_measure
        task_measure = _task_measure
        task_eps = _task_eps(config.LOGS_DIR / "m5_e2e", "shadow_fsd_*.npz",
                             args.task_episode_names, args.task_episodes)
        hist.setdefault("task_paired", [])
        hist.setdefault("task_in_lane", [])
        print(f"[train] 任务评估每 {args.task_eval_every} 轮："
              f"{len(task_eps)} 个 episode"
              f"{'（固定）' if args.task_episode_names else '（最新 N）'}",
              flush=True)

    # --- 训练过程可视化：任务记录 + 硬件采样线程（未启用时全为空操作）-----
    if args.metrics_run:
        from beamng_autopilot.experiments.metrics import (
            MetricsStore, SystemSampler, task_record)
        _mstore = MetricsStore(config.LOGS_DIR / "experiments"
                               / args.metrics_run)
        mon["store"] = _mstore
        mon["steps_per_epoch"] = max(1, int(math.ceil(
            len(train_frames) / max(1, args.batch))))
        # 预算模式的总步数是 N（不是 每轮步数 x 轮数）；两种模式都要给看板一个
        # 可比的分母
        _total_steps = (int(budget) if budget_mode
                        else mon["steps_per_epoch"] * int(args.epochs))
        mon["total_steps"] = _total_steps
        _name = args.task_name or args.metrics_run
        _mstore.append(task_record(
            args.metrics_run, _name, "running", total_steps=_total_steps,
            current_step=(int(steps_done) if budget_mode
                          else mon["steps_per_epoch"] * int(start_ep)),
            epoch=start_ep, started_at=time.time(),
            extra={"batch": args.batch, "lr": args.lr, "seed": args.seed,
                   "epochs": epochs_eff, "resume_from": bool(args.resume),
                   "steps_per_epoch": mon["steps_per_epoch"],
                   "total_steps": _total_steps, "sampler": sampler_name,
                   "init_source": init_block["init_source"],
                   "n_train": len(train_frames), "n_val": len(val_frames)}))
        mon["sampler"] = SystemSampler(
            _mstore, interval_s=args.monitor_interval,
            run_id=args.metrics_run).start()
        _MON.update({"store": _mstore, "sampler": mon["sampler"],
                     "args": args, "step": 0,
                     "total_steps": _total_steps})
        print(f"[train] 指标 -> {_mstore.path}（逐 step；硬件每 "
              f"{args.monitor_interval:g}s 采样）", flush=True)

    if not bool(torch.isfinite(weights).all()):
        _bad_weights = FloatingPointError(
            f"非有限类别权重 weights={weights.tolist()}：按 T14 §4 立即失败")
        # MetricsStore is initialized above when --metrics-run is used, so the
        # failure is visible to the unattended dashboard rather than being a
        # bare process exit with no terminal task record.
        record_training_failure(_bad_weights)
        raise _bad_weights

    # 恢复的 checkpoint 已经跑满预算时，循环一次都不进——停止原因要按事实写，
    # 不能因为没进循环就落成默认的 epochs
    stopped_by = ("step_budget"
                  if (budget_mode and steps_done >= budget) else "epochs")

    def t16_train_args() -> dict:
        """步预算/采样/init 谱系字段（T16 §3.1-§3.3）。

        集中一处生成：checkpoint_last/best/epoch 快照与 train_hist 用同一口径，
        避免"checkpoint 说 5 步、曲线说 6 步"这类对不上账的记录。
        """
        if int(args.max_train_frames or 0) > 0:
            sampling = "legacy_cap"          # 历史协议：固定截帧凑等步数
        elif sampler is not None:
            sampling = "quota_full_pool"     # 新协议：全池配额轮换
        else:
            sampling = "legacy_epoch"
        return {
            "total_steps": int(budget),
            "source_sha256": source_before["sha256"],
            "source_commit": source_before["commit"],
            "steps_done": int(steps_done),
            "steps_in_epoch": int(steps_in_epoch),
            "stopped_by": str(stopped_by),
            "sampler": str(sampler_name),
            "sampling": sampling,
            "sampler_state_digest": (sampler.state_digest()
                                     if sampler is not None else None),
            **init_block,
        }

    # 一轮的批数（与 plan_epochs 同口径）：用来判断预算是不是停在轮中间
    spe_ref = (int(plan["steps_per_epoch"]) if plan else
               max(1, -(-len(train_frames) // max(1, args.batch))))
    for ep in range(start_ep, epochs_eff):
        t0 = time.time()
        # 从轮中间续训时跳过已经做过的批次（quota 模式由采样器 cursor 负责，
        # 这里的 skip 只对 legacy 顺序生效）
        _skip = int(steps_in_epoch) if ep == start_ep else 0
        tr_loss, tr_acc, _, _, ep_steps = run_epoch(
            train_frames, train=True, ep=ep,
            balance_runs=args.balance_runs, run_bounds=train_bounds,
            sampler=sampler, step_base=int(steps_done), skip_steps=_skip,
            max_steps=((int(budget) - int(steps_done))
                       if budget_mode else None),
            domain_mask=(_orig_mask if args.proving_adapters else None))
        steps_done += int(ep_steps)
        if budget_mode:
            # 预算到点后记下"这一轮做到第几步"：恰好做完一整轮就归零，
            # 停在轮中间就留给续训（不能从轮首重跑）
            steps_in_epoch = (0 if (ep_steps >= spe_ref or steps_done < budget)
                              else int(ep_steps))
        else:
            sched.step()          # legacy：按 epoch 调度（历史行为，不变）
        _budget_hit = bool(budget_mode and steps_done >= budget)
        stopped_by = "step_budget" if _budget_hit else "epochs"
        va_loss, va_acc, va_ious, va_present, _ = run_epoch(
            val_frames, train=False, ep=ep)
        m_iou = (float(va_ious[va_present].mean())
                 if va_present.any() else 0.0)
        # 目标指标单独入史：line 类 IoU 是本训练真正要抬的量,mIoU 被路面
        # 类主导,看不出 line 的起落。
        line_iou_ep = float(va_ious[2]) if va_present[2] else None
        if args.ignore_line_class and _IGN["frames"]:
            # 指标侧同样屏蔽：line 通道被整通道屏蔽时，这轮的"标线 IoU"是拿
            # 引擎参考算的（这批地图上引擎 line 类不可信，且左侧漆线常常没有
            # 标注）——按方案 §1"缺真值时标线指标必须停止或屏蔽"记为 None，
            # 不做成数字（否则"未测"会被读成"测到很差"）。
            line_iou_ep = None
        hist["epoch"].append(ep)
        hist["train_loss"].append(round(tr_loss, 4))
        hist["val_miou"].append(round(m_iou, 4))
        hist["val_acc"].append(round(va_acc, 4))
        if args.ignore_line_class:
            hist.setdefault("line_ignored_frames", []).append(
                int(_IGN["frames"]))
        hist["channel_qualification"] = {
            "frames": int(_QUAL["frames"]),
            "masked_frames": int(_QUAL["masked_frames"]),
            "statuses": {k: dict(v) for k, v in _QUAL["statuses"].items()},
        }
        hist.setdefault("val_line_iou", []).append(
            None if line_iou_ep is None else round(line_iou_ep, 4))
        if mon["store"] is not None:
            mon["store"].append({
                "kind": "epoch", "epoch": ep, "step": mon["step"],
                "steps_done": int(steps_done),
                "total_steps": (int(budget) if budget_mode else None),
                "stopped_by": str(stopped_by),
                "run_id": args.metrics_run,
                "train_loss": float(tr_loss), "train_acc": float(tr_acc),
                "val_loss": float(va_loss), "val_acc": float(va_acc),
                "val_miou": float(m_iou),
                "val_line_iou": (None if line_iou_ep is None
                                 else float(line_iou_ep)),
                "not_applicable": ({"val_line_iou": (
                    "line 通道被整通道屏蔽（缺可信漆线真值），标线指标未测"
                    if (args.ignore_line_class and _IGN["frames"])
                    else "验证集没有 line 类像素")}
                    if line_iou_ep is None else None)})
        print(f"[train] ep {ep:02d}  loss={tr_loss:.4f} "
              f"val_acc={va_acc:.3f} val_mIoU={m_iou:.4f} "
              f"val_lineIoU={'n/a' if line_iou_ep is None else round(line_iou_ep, 4)} "
              + (f"steps={steps_done}/{budget} " if budget_mode else "")
              + f"({time.time() - t0:.0f}s)", flush=True)
        if sampler is not None:
            # 每轮把采样报告写进 train_hist.json：训练中途也能看到 unique_seen
            # （不是等跑完才第一次出现），且它是**真实进过 batch** 的计数
            hist["steps_done"] = int(steps_done)
            hist["total_steps"] = int(budget)
            hist["stopped_by"] = str(stopped_by)
            hist["sampler"] = sampler_name
            hist["sampler_report"] = sampler.report()
            hist["sampler_state_digest"] = sampler.state_digest()
            hist["init"] = dict(init_block)
            _write_train_hist(out_dir, hist)
        if args.stop_after is not None and (ep + 1) >= int(args.stop_after):
            print(f"[train] --stop-after={args.stop_after}：在 epoch {ep} 后"
                  f"落盘并退出（模拟中断；--epochs 未变，LR 计划一致）",
                  flush=True)
            break
        if events is not None:
            # T14 事件协议：每个 epoch 一条 epoch_end，指标带单位与分子/分母；
            # 缺测写 missing 而不是 0（看板据此画断点而不是假 0）。
            from beamng_autopilot.experiments.events import metric as _metric
            events.append(_event(
                phase="training", status="epoch_end", epoch=ep,
                step=(ep + 1) * max(1, len(train_frames) // max(1, args.batch)),
                metrics={
                    "train_loss": _metric(tr_loss, "loss"),
                    "val_miou": _metric(m_iou, "miou"),
                    "val_acc": _metric(va_acc, "acc"),
                    "val_line_iou": _metric(
                        None if line_iou_ep is None else line_iou_ep, "iou",
                        missing="" if line_iou_ep is not None else
                        "line class absent from the validation slice"),
                    "lr": _metric(sched.get_last_lr()[-1], "1"),
                }))
        _is_best = bool(m_iou > best_miou)
        if _is_best:
            best_miou = m_iou
            # 只记"这一轮是最优"，真正的 best.pt 在下面用**与本轮 checkpoint_last
            # 相同的 payload** 落盘。实测缺陷（2026-09-25）：best.pt 过去只存
            # state_dict + 一小撮字段，缺 arch_args —— 容量对照（width=2）的
            # best.pt 因此**根本装不进评估链**（size mismatch），
            # 而它恰恰是评估口径复核要用的文件。
            _best_extra = {
                "val_miou": round(m_iou, 4),
                "val_ious": [round(float(v), 4) for v in va_ious],
                "val_acc": round(float(va_acc), 4),
                "weights": weights.tolist(),
            }
        if args.save_every_epoch:
            # 逐 epoch 快照：方案要求保存所有被评估过的 epoch（按下游指标重选），
            # 也是"续训到底哪一步开始不同"的定位手段
            torch.save({
                "state_dict": model.state_dict(),
                "next_epoch": ep + 1, "epoch": ep,
                "best_miou": best_miou, "hist": hist,
                "dataset_id": args.dataset_id or "unversioned",
                "sampler_state": (sampler.state() if sampler is not None
                                  else None),
                "train_args": {"epochs": args.epochs, "batch": args.batch,
                               "lr": args.lr, "seed": args.seed,
                               **t16_train_args()},
            }, out_dir / f"epoch_{ep:02d}.pt")
        ckpt = {
            "state_dict": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "scaler": scaler.state_dict() if use_amp else None,
            "next_epoch": ep + 1,
            "best_miou": best_miou,
            "best_task": best_task,
            "hist": hist,
            # 完整采样器状态（JSON 安全的纯 int/list/dict）：--resume 靠它把
            # next_batch() 序列恢复到与不中断逐位一致（digest 在 train_args 里）
            "sampler_state": (sampler.state() if sampler is not None else None),
            "train_args": {
                "line_weight": args.line_weight,
                "line_tversky_weight": args.line_tversky_weight,
                "line_cldice_weight": args.line_cldice_weight,
                "line_boundary_weight": args.line_boundary_weight,
                "band_loss_weight": args.band_loss_weight,
                "band_loss_range": [args.band_loss_lo, args.band_loss_hi],
                # 材质平衡三臂（M1/M2/M3）。必须落盘：否则各臂 checkpoint
                # 无法区分，事后无法证明某臂真的开了开关（2026-11-16 实测
                # 五个臂的 train_args 里都查不到这三个值）。
                "white_line_weight": args.white_line_weight,
                "white_line_oversample": args.white_line_oversample,
                "white_line_aug": args.white_line_aug,
                # 斑驳树影增强的开关必须落盘，否则事后分不清哪个检查点开过它
                "aug_dappled_shadow": bool(args.aug_dappled_shadow),
                "line_tversky_alpha": args.line_tversky_alpha,
                "line_tversky_beta": args.line_tversky_beta,
                "line_morph": args.line_morph,
                # 证据：这一轮是否真的屏蔽了 line 监督、依据哪个真值来源
                "ignore_line_class": bool(args.ignore_line_class),
                "paint_source": args.paint_source,
                "line_ignored_frames": int(_IGN["frames"]),
                "channel_qualification": {
                    "frames": int(_QUAL["frames"]),
                    "masked_frames": int(_QUAL["masked_frames"]),
                    "statuses": {k: dict(v)
                                  for k, v in _QUAL["statuses"].items()},
                },
                "amp": use_amp,
                "epochs": args.epochs,
                "batch": args.batch,
                "lr": args.lr,
                # Stage 4h 方案 B：编码器分层 lr 倍数（1.0=历史行为）
                "encoder_lr_scale": float(args.encoder_lr_scale),
                "val_frac": args.val_frac,
                "seed": args.seed,
                # Stage 4f：BN 锚定**请求**状态（实际应用结果见
                # train_hist.json 的 bn_anchor_orig 与 out_dir/bn_anchor.json；
                # 锚定发生在训练结束后，循环内落盘的 checkpoint 还没锚定，
                # 所以这里只记请求，不谎报已应用）
                "bn_anchor_orig_requested": bool(args.bn_anchor_orig),
                "runs": [str(p) for p in args.runs],
                "split": args.split,
                "min_line_frac": args.min_line_frac,
                "balance_runs": args.balance_runs,
                "n_train": len(train_frames),
                "n_val": len(val_frames),
                "max_train_frames": int(args.max_train_frames),
                "run_weights": dict(run_weights),
                # ---- 迭代深度学习的关键超参（复现/解释一轮训练必需）----
                "arch": type(model).__name__,
                "arch_args": {"width": float(getattr(model, "width", 1.0)),
                                  "arch": str(getattr(model, "arch", "plain")),
                                  # Stage 4h：旁路开关必须进 checkpoint，
                                  # 否则带旁路的权重装不进评估链
                                  "adapters": bool(getattr(model,
                                                           "use_adapters",
                                                           False)),
                                  "adapter_rank": int(getattr(
                                      model, "adapter_rank", 4))},
                "input_size": [536, 403],
                "n_params": int(sum(_p.numel() for _p in model.parameters())),
                "scheduler": {
                    "name": type(sched).__name__,
                    "T_max": int(getattr(sched, "T_max", 0) or 0),
                    "eta_min": float(getattr(sched, "eta_min", 0.0) or 0.0),
                    # 预算模式按步调度（T_max=N），legacy 按 epoch——复现口径
                    # 必须自描述，不能只看 epochs 猜
                    "step_per": ("step" if budget_mode else "epoch"),
                },
                "optimizer": {
                    "name": type(opt).__name__,
                    "betas": list(opt.param_groups[0].get("betas") or ()),
                    "weight_decay": float(
                        opt.param_groups[0].get("weight_decay") or 0.0),
                },
                "class_weights": [round(float(w), 5)
                                  for w in weights.tolist()],
                "class_names": list(CLASS_NAMES),
                "deterministic": bool(getattr(args, "deterministic", False)),
                "device_name": (torch.cuda.get_device_name(0)
                                if device == "cuda" and torch.cuda.is_available()
                                else "cpu"),
                "steps_per_epoch": max(1, -(-len(train_frames)
                                            // max(1, args.batch))),
                # T16 §3.1-§3.3：步预算/采样器/init 谱系（autoloop 与判定据此
                # 读"实际跑了多少步、从哪来、看没看过新数据"）
                **t16_train_args(),
            },
            # T14：恢复所需的随机状态/数据版本/git/环境，缺一项就不能声称
            # "中断续训 = 未中断"。旧 checkpoint 读起来仍然兼容。
            **checkpoint_extras(dataset_id=args.dataset_id or "unversioned",
                                candidate_id=args.candidate_id,
                                run_id=args.run_id),
        }
        torch.save(ckpt, out_dir / "checkpoint_last.pt")
        if _is_best:
            # 与 checkpoint_last 同一份 payload（含 arch_args），再补该轮最优
            # 的验证读数：两个文件都能被评估链独立加载
            torch.save({**ckpt, **_best_extra, "checkpoint_kind": "best"},
                       out_dir / "best.pt")
            print(f"[train] 保存最优 m_iou={m_iou:.4f} -> "
                  f"{out_dir / 'best.pt'}", flush=True)

        # 任务指标：按成对率（而非 mIoU）保留这一轮权重。评估吃刚落盘的
        # checkpoint_last.pt，因此与最终可复现的权重完全一致。
        t_paired = t_in_lane = None
        if task_eps and (ep + 1) % args.task_eval_every == 0:
            try:
                tv = task_measure(str(out_dir / "checkpoint_last.pt"), task_eps)
                t_paired = tv.get("paired_rate")
                t_in_lane = tv.get("in_lane_rate")
                print(f"[train]     task paired={t_paired:.1%} "
                      f"in_lane={t_in_lane:.1%} "
                      f"lat_p50={tv.get('lat_p50_m')}m", flush=True)
                # 每个已评估的 epoch 都留一份权重：可用率与横向正确性在 epoch
                # 之间互相交换，改选门槛后必须能离线重选，不必重训。
                torch.save({
                    "state_dict": model.state_dict(),
                    "n_classes": N_CLASSES,
                    "class_names": CLASS_NAMES,
                    "val_miou": round(m_iou, 4),
                    "task_paired_rate": t_paired,
                    "task_in_lane_rate": t_in_lane,
                    "task_lat_p50_m": tv.get("lat_p50_m"),
                    "task_episodes": [Path(e).name for e in task_eps],
                    "weights": weights.tolist(),
                    "train_args": ckpt["train_args"],
                }, out_dir / f"task_ep{ep:02d}.pt")
            except Exception as exc:
                print(f"[train] 任务评估失败: {exc}", flush=True)
        if task_eps:
            hist["task_paired"].append(t_paired)
            hist["task_in_lane"].append(t_in_lane)
        eligible = (t_paired is not None and t_in_lane is not None
                    and t_in_lane >= args.task_min_in_lane)
        if eligible and t_paired > best_task:
            best_task = float(t_paired)
            torch.save({
                "state_dict": model.state_dict(),
                "n_classes": N_CLASSES,
                "class_names": CLASS_NAMES,
                "val_miou": round(m_iou, 4),
                "task_paired_rate": t_paired,
                "task_in_lane_rate": t_in_lane,
                "task_episodes": [Path(e).name for e in task_eps],
                "weights": weights.tolist(),
                "train_args": ckpt["train_args"],
            }, out_dir / "best_task.pt")
            print(f"[train] 保存最优任务成对率={t_paired:.1%} -> "
                  f"{out_dir / 'best_task.pt'}", flush=True)
        if _budget_hit:
            # 步预算是主停止条件：本轮（可能只做了一半）的权重/优化器/采样器
            # 状态都已按上面同一份 payload 落盘，可以从这里退出
            print(f"[train] 步预算到达：steps_done={steps_done}/{budget}，"
                  f"在 epoch {ep} 落盘退出（stopped_by=step_budget）",
                  flush=True)
            break

    # 顶层口径（train_hist.json）：步数、停止原因、采样报告、init 谱系。
    # 不给 --total-steps 时也写——legacy 也必须有可读的"实际步数/停止原因"，
    # 只是值描述旧协议（total_steps=0、stopped_by=epochs、sampler_report=None，
    # 因为 legacy 不逐帧记账，用池大小冒充 unique_seen 是明令禁止的）。
    bn_anchor = {"applied": False, "why": "not requested"}
    if args.bn_anchor_orig:
        # 循环内落盘的两份 checkpoint 带的是**未锚定**统计。这里各用
        # 自己的 state_dict 重估：last 用内存中的最后一轮模型，best 先装回
        # 它自己的权重再锚定，避免把早停选出的 best 覆盖成最后一轮
        # （2026-12-10 修正；旧实现见 §8.81（六））。
        _anchor_frames = orig_pool_frames(
            train_frames, train_bounds, per_run,
            int(args.orig_runs_count or 0))
        _reps = reanchor_checkpoint_pair(
            out_dir, model, _anchor_frames, to_tensor, device,
            max_frames=int(args.bn_anchor_frames),
            batch=int(args.batch),
            orig_runs_count=int(args.orig_runs_count or 0))
        bn_anchor = dict(_reps.get("checkpoint_last")
                         or {"applied": False,
                             "why": "checkpoint_last.pt missing"})
        if "best" in _reps:
            bn_anchor["best"] = dict(_reps["best"])
        print(f"[train] --bn-anchor-orig：BN 统计已锚定到原池训练帧 "
              f"({bn_anchor.get('frames')} / {len(_anchor_frames)} 帧)",
              flush=True)
        for _name in ("checkpoint_last", "best"):
            if _name in _reps:
                print(f"[train]   {_name}.pt 已按自身权重重新锚定 "
                      f"({_reps[_name].get('frames')} 帧)", flush=True)
    (out_dir / "bn_anchor.json").write_text(
        json.dumps(bn_anchor, ensure_ascii=False, indent=1), encoding="utf-8")
    hist["bn_anchor_orig"] = dict(bn_anchor)
    hist["steps_done"] = int(steps_done)
    hist["total_steps"] = int(budget)
    hist["stopped_by"] = str(stopped_by)
    hist["sampler"] = str(sampler_name)
    if sampler is not None:
        hist["sampler_report"] = sampler.report()
        hist["sampler_state_digest"] = sampler.state_digest()
    else:
        hist.setdefault("sampler_report", None)
        hist.setdefault("sampler_state_digest", None)
    hist["init"] = dict(init_block)
    hist["source_before"] = source_before
    hist["source_after"] = source_snapshot(config.PROJECT_ROOT)
    hist["source_unchanged"] = (hist["source_after"]["complete"]
                                and hist["source_after"]["sha256"] == source_before["sha256"])
    (out_dir / "train_hist.json").write_text(
        json.dumps(hist, ensure_ascii=False, indent=1), encoding="utf-8")
    if not hist["source_unchanged"]:
        raise SystemExit("训练期间源码发生变化：保留产物，本轮不允许晋级")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 4))
        plt.plot(hist["epoch"], hist["train_loss"], label="train loss")
        plt.plot(hist["epoch"], hist["val_miou"], label="val mIoU")
        plt.xlabel("epoch")
        plt.legend()
        plt.tight_layout()
        plt.savefig(str(out_dir / "curve.png"), dpi=110)
        print(f"[train] 曲线 -> {out_dir / 'curve.png'}", flush=True)
    except Exception as exc:
        print(f"[train] 曲线保存失败: {exc}", flush=True)

    if not val_frames:
        # With train-only manual runs there is no validation split; the
        # normal best_miou=0.0 comparison would leave best.pt at epoch 0
        # while checkpoint_last.pt contains the learned final weights.
        final_ckpt = torch.load(out_dir / "checkpoint_last.pt",
                                map_location=device, weights_only=False)
        torch.save({
            "state_dict": final_ckpt["state_dict"],
            "n_classes": N_CLASSES,
            "class_names": CLASS_NAMES,
            "val_miou": None, "val_ious": [], "val_acc": None,
            "weights": weights.tolist(),
            "train_args": {"line_weight": args.line_weight,
                           "line_tversky_weight": args.line_tversky_weight,
                           "line_cldice_weight": args.line_cldice_weight,
                           "line_boundary_weight": args.line_boundary_weight,
                           "band_loss_weight": args.band_loss_weight,
                           "band_loss_range": [args.band_loss_lo,
                                               args.band_loss_hi],
                           "white_line_weight": args.white_line_weight,
                           "white_line_oversample": args.white_line_oversample,
                           "white_line_aug": args.white_line_aug,
                           "aug_dappled_shadow": bool(args.aug_dappled_shadow),
                           "line_tversky_alpha": args.line_tversky_alpha,
                           "line_tversky_beta": args.line_tversky_beta,
                           "line_morph": args.line_morph,
                           "amp": use_amp, "epochs": args.epochs,
                           "batch": args.batch, "lr": args.lr,
                           "val_frac": args.val_frac, "seed": args.seed,
                           "runs": [str(p) for p in args.runs],
                           "split": args.split,
                           "min_line_frac": args.min_line_frac,
                           "balance_runs": args.balance_runs,
                           "line_only_runs": list(args.line_only_runs),
                           "thin_line_labels": int(args.thin_line_labels or 0),
                           "train_only_runs": list(args.train_only_runs),
                           "n_train": len(train_frames), "n_val": 0,
                           **t16_train_args()},
        }, out_dir / "best.pt")
        print(f"[train] 无验证集，best.pt 使用最终 epoch 权重 -> "
              f"{out_dir / 'best.pt'}", flush=True)
    if mon["store"] is not None:
        mon["sampler"].stop()
        mon["store"].append(task_record(
            args.metrics_run, args.task_name or args.metrics_run, "completed",
            total_steps=mon.get("total_steps")
            or (mon["steps_per_epoch"] * int(args.epochs)),
            current_step=mon["step"], epoch=int(epochs_eff),
            started_at=(mon["store"].task() or {}).get("started_at"),
            extra={"best_val_miou": round(float(best_miou), 4),
                   "best_pt": str(out_dir / "best.pt"),
                   "steps_done": int(steps_done),
                   "stopped_by": str(stopped_by),
                   "sampler": str(sampler_name)}))
        print(f"[train] 指标收尾：{mon['step']} 个优化步已记录 -> "
              f"{mon['store'].path}", flush=True)
    print(f"[train] 完成: 最优验证 mIoU={best_miou:.4f} "
          f"steps_done={steps_done}"
          + (f"/{budget}" if budget_mode else "")
          + f" stopped_by={stopped_by} -> {out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:             # 含 KeyboardInterrupt
        record_training_failure(exc)
        raise
