"""像素层 + 性能层的评估矩阵：同一批冻结输入上对比多个 checkpoint。

T14 阶段 4 的评估层入口。方案要求"每个 checkpoint 都在同一批冻结输入上与
当前生产模型比较"，并**分开报**：line precision / recall / IoU、漏真线、
路外假线（预测标线像素落在 ``label==0``）与推理延迟 p50/p95。

为什么不是"看 IoU 就够了"：
* 只有 IoU 会把"画得多但错得多"和"画得少但准"混成一个数；
* 路外假线是计划里单列的一项（方向判据/线通道的假阳性会直接体现成它）；
* 延迟必须报 p50/p95，而不是平均——deadline 看的是尾部。

指标数学放在 :func:`line_pixel_metrics` 里，是不依赖模型的纯函数，测试直接
拿合成掩码验证；CLI 只负责遍历 checkpoint 与汇总。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beamng_autopilot.vision.segmentation import Segmenter  # noqa: E402
from beamng_autopilot.experiments.negative_scenes import (  # noqa: E402
    negative_line_counts, negative_line_summary,
)

#: 与 vision.segmentation 的训练契约一致
CLS_LINE = 2
IGNORE = 255


def _frame_rank(d) -> str:
    """目录的标签档位（从**标注凭证**派生，不看目录名）。读不到 -> "absent"。"""
    try:
        from beamng_autopilot.experiments.credentials import (
            read_dir_credentials)
        from beamng_autopilot.experiments.labels import PAINT_SOURCE_RANK
        cred = read_dir_credentials(d) or {}
        return PAINT_SOURCE_RANK.get(str(cred.get("label_source") or ""),
                                     "absent")
    except Exception:                                      # noqa: BLE001
        return "absent"


def _unpack(frame):
    """帧元组兼容 3 元（旧调用方）与 4 元（带档位）。"""
    if len(frame) == 4:
        return frame[0], frame[1], frame[2], frame[3]
    return frame[0], frame[1], frame[2], None


def line_pixel_metrics(pred_line: np.ndarray, label: np.ndarray, *,
                       label_rank: str | None = None) -> dict:
    """一帧的 line 像素统计。纯函数，无模型、无 I/O。

    ``offroad_false_line_px`` = 预测为标线但真值类别为背景(0) 的像素数，
    即"画到路面外/非铺装上的线"；``missed_true_line_px`` = 真值标线但没预测到的像素
    （假负例）。两者是方案在像素层点名要分开报的量。
    """
    pred = np.asarray(pred_line).astype(bool)
    lab = np.asarray(label)
    if pred.shape != lab.shape:
        raise ValueError(f"mask/label shape mismatch: {pred.shape} vs "
                         f"{lab.shape}")
    known = lab != IGNORE
    gt = lab == CLS_LINE
    pr = pred & known
    tp = int((gt & pr).sum())
    fp = int((pr & ~gt).sum())
    fn = int((gt & ~pr & known).sum())
    return {
        "tp_px": tp, "fp_px": fp, "fn_px": fn,
        "missed_true_line_px": fn,
        "offroad_false_line_px": int((pr & (lab == 0)).sum()),
        # 预测要分"有效区里"和"未知区里"两份（方案 G04）：未知区的预测既不算成功
        # 也不算假线，但**必须单独上报**；任务指标的分母一律只用有效区那份。
        "pred_line_known_px": int(pr.sum()),
        "pred_line_unknown_px": int((pred & ~known).sum()),
        "pred_line_px": int(pred.sum()),          # 兼容旧字段：全部预测（含未知区）
        "gt_line_px": int(gt.sum()),
        "known_px": int(known.sum()),
        # 负例资格带档位（方案 v2 §3.5/T10）：非 verified 的"标签全零"不是负例
        **negative_line_counts(pred, lab, label_rank=label_rank),
    }


def road_pixel_metrics(pred_road: np.ndarray, label: np.ndarray) -> dict:
    """一帧的**路面类**像素统计（纯函数）。

    为什么要有它：line 通道被整通道屏蔽的实验（缺可信漆线真值）里，标线指标
    没有任何真值，唯一可测的通道是路面。没有这个数，那种实验就只剩"未测"，
    无法回答"扩充场景数据后路面是否变好"。
    """
    pred = np.asarray(pred_road).astype(bool)
    lab = np.asarray(label)
    if pred.shape != lab.shape:
        raise ValueError(f"mask/label shape mismatch: {pred.shape} vs "
                         f"{lab.shape}")
    known = lab != IGNORE
    gt = lab == 1                       # 1 = road（见 curve_schema）
    pr = pred & known
    tp = int((gt & pr).sum())
    fp = int((pr & ~gt).sum())
    fn = int((gt & ~pr & known).sum())
    return {"r_tp_px": tp, "r_fp_px": fp, "r_fn_px": fn,
            "r_pred_known_px": int(pr.sum()),
            "r_pred_unknown_px": int((pred & ~known).sum()),
            "pred_road_px": int(pred.sum()), "gt_road_px": int(gt.sum()),
            # 名字必须与 line 通道的 known_px 区分：accumulate 是按 key 相加的，
            # 同名会把两个通道的"已知像素"叠加（实测把 0.4025 算成 0.2012）
            "r_known_px": int(known.sum())}


def worst_frames(per_frame: list, *, k: int = 5) -> dict:
    """按 road_iou 排序给出最差/最好的若干帧（纯函数，供"点进具体帧"用）。

    分母为 0 的帧（该帧没有路面真值）单独计数，不参与排序——它们不是"差"，
    是"没得比"。
    """
    got = [f for f in (per_frame or []) if f.get("iou") is not None]
    none_n = len([f for f in (per_frame or []) if f.get("iou") is None])
    got.sort(key=lambda f: float(f["iou"]))
    return {"n": len(got), "n_no_denominator": none_n,
            "worst": [{"frame": str(f.get("frame")), "iou": float(f["iou"]),
                       "gt_px": int(f.get("gt_px") or 0)}
                      for f in got[:int(k)]],
            "best": [{"frame": str(f.get("frame")), "iou": float(f["iou"]),
                      "gt_px": int(f.get("gt_px") or 0)}
                     for f in got[-int(k):][::-1]]}


def accumulate(acc: dict, frame: dict) -> None:
    """把一帧的统计累加进总计（全局累加，不做逐帧平均）。"""
    for k, v in frame.items():
        acc[k] = acc.get(k, 0) + int(v)


def totals_to_metrics(acc: dict, *, n_frames: int, ms: list) -> dict:
    """总计 -> 指标。分母为 0 时返回 None，绝不返回 0 冒充"测过了"。"""
    tp, fp, fn = acc.get("tp_px", 0), acc.get("fp_px", 0), acc.get("fn_px", 0)
    pred, gt = acc.get("pred_line_px", 0), acc.get("gt_line_px", 0)
    # 任务指标的分母：**有效区内的**预测标线像素（方案 G04）。
    # 拿不到这个计数（老产物）时记 UNKNOWN，不拿"全部预测"顶替。
    pred_known = acc.get("pred_line_known_px")
    pred_unknown = acc.get("pred_line_unknown_px")
    rtp = acc.get("r_tp_px", 0)
    rfp = acc.get("r_fp_px", 0)
    rfn = acc.get("r_fn_px", 0)
    a = np.asarray(ms, dtype=float) if ms else np.asarray([], dtype=float)
    out = {
        "n_frames": int(n_frames),
        "negative_line": negative_line_summary(acc, n_frames=n_frames),
        "tp_px": tp, "fp_px": fp, "fn_px": fn,
        "missed_true_line_px": acc.get("missed_true_line_px", 0),
        "offroad_false_line_px": acc.get("offroad_false_line_px", 0),
        "pred_line_px": pred, "gt_line_px": gt,
        "known_px": acc.get("known_px", 0),
        "line_precision": (None if (tp + fp) == 0
                           else round(tp / (tp + fp), 4)),
        "line_recall": None if (tp + fn) == 0 else round(tp / (tp + fn), 4),
        "line_iou": (None if (tp + fp + fn) == 0
                     else round(tp / (tp + fp + fn), 4)),
        # 路面类（road-only 实验的唯一可测通道；分母为 0 时仍返回 None）
        "road_precision": (None if (rtp + rfp) == 0
                           else round(rtp / (rtp + rfp), 4)),
        "road_recall": (None if (rtp + rfn) == 0
                        else round(rtp / (rtp + rfn), 4)),
        "road_iou": (None if (rtp + rfp + rfn) == 0
                     else round(rtp / (rtp + rfp + rfn), 4)),
        "road_tp_px": rtp, "road_fp_px": rfp, "road_fn_px": rfn,
        "gt_road_px": acc.get("gt_road_px", 0),
        # 平凡基线参照：这一类指标在类别不平衡下会"白送"一个高分——
        # 把**全部**像素预测成路面就能拿到 路面像素/已知像素 的 IoU
        # （实测：开发集 0.4025，而"看起来稳定"的模型读数是 0.4239）。
        # 不给出这个参照，0.42 会被读成"模型学会了路面"。
        "road_iou_trivial_all_road": (None if not acc.get("r_known_px")
                                      else round(acc.get("gt_road_px", 0)
                                                 / acc["r_known_px"], 5)),
        "road_iou_trivial_all_background": (None if not acc.get("gt_road_px")
                                            else 0.0),
        "offroad_false_frac_of_pred": (None if not pred_known
                                       else round(acc.get(
                                           "offroad_false_line_px", 0)
                                           / pred_known, 4)),
        "pred_unknown_line_px": pred_unknown,
        "offroad_ratio_denominator": ("pred_line_known_px" if pred_known
                                      else "UNKNOWN"),
        "inference_ms_p50": (None if a.size == 0
                             else round(float(np.percentile(a, 50)), 2)),
        "inference_ms_p95": (None if a.size == 0
                             else round(float(np.percentile(a, 95)), 2)),
        "inference_ms_mean": (None if a.size == 0
                              else round(float(a.mean()), 2)),
    }
    if out["line_precision"] is None:
        # 分清两种情况（方案 G04）：完全没预测，vs 只在未知区预测。
        # 后者说明模型"画了但都画在看不清的地方"，与"什么都没画"是两回事。
        out["line_precision_missing"] = (
            "no predicted line pixels in the known area (predictions exist "
            f"only in the unknown region: {int(pred_unknown or 0)} px)"
            if pred_unknown else "no predicted line pixels at all")
    if out["line_recall"] is None:
        out["line_recall_missing"] = "no true line pixels in this set"
    return out


def frames_by_group(dirs: list) -> dict:
    """按 ``map/source_id`` 分组装载帧（同组多目录合并）。

    身份读目录的 meta（先本目录、再父目录），**不从目录名猜**；没有身份的目录
    退到 ``dir/<完整路径>``（`dir_group` 的规则），绝不按目录名合并。
    """
    from beamng_autopilot.experiments.manifest import dir_group
    out: dict = {}
    for d in dirs:
        out.setdefault(dir_group(d), []).extend(load_frames([d]))
    return out


def load_frames(dirs: list, *, with_rank: bool = True) -> list:
    """读 npz 帧：``[(repo 相对路径, colour, label[, rank])]``，按文件名排序。

    ``with_rank``（默认真）：每帧带上**目录的标签档位**（来自标注凭证），
    负例资格要用它（方案 v2 §3.5）；``with_rank=False`` 时退回 3 元组。
    """
    frames = []
    for d in dirs:
        for f in sorted(Path(d).glob("frame_*.npz")):
            z = np.load(f)
            try:
                rel = str(Path(f).resolve().relative_to(ROOT))
            except ValueError:
                rel = str(f)
            item = (rel, np.asarray(z["colour"], np.uint8),
                    np.asarray(z["label"], np.uint8))
            frames.append(item + (_frame_rank(d),) if with_rank else item)
    return frames


def _eval_frames(seg, frames: list, acc: dict, ms: list, *,
                 paired_rows: list | None = None) -> list:
    """把一批帧喂给同一个 ``Segmenter``，累加进 ``acc``/``ms``，返回逐帧明细。

    抽出来是为了**只加载一次模型**就能分别评估多个场景（方案 §10.2：
    坏场景不能被合并均值抵消——要为每个场景单独算一份，而不是把帧池起来）。
    """
    per_frame: list = []
    for _frame in frames:
        _name, colour, label, _rank = _unpack(_frame)
        road, line, _probs = seg.predict_with_probs(colour)
        ms.append(float((seg.last_timing_ms or {}).get("total") or 0.0))
        if paired_rows is not None:
            from beamng_autopilot.experiments.labels import frame_recall
            paired_rows.append(frame_recall(str((ROOT / _name).resolve()), colour,
                                            label, np.asarray(line) > 0))
        accumulate(acc, line_pixel_metrics(np.asarray(line) > 0, label,
                                          label_rank=_rank))
        rm = road_pixel_metrics(np.asarray(road) > 0, label)
        accumulate(acc, rm)
        denom = rm["r_tp_px"] + rm["r_fp_px"] + rm["r_fn_px"]
        per_frame.append({"frame": str(_name),
                          "iou": (None if denom == 0
                                  else rm["r_tp_px"] / denom),
                          "gt_px": rm["gt_road_px"]})
    return per_frame


def _finalize(acc: dict, *, n_frames: int, ms: list, per_frame: list,
              model_path) -> dict:
    from beamng_autopilot.experiments.checkpoint import file_sha16
    out = totals_to_metrics(acc, n_frames=n_frames, ms=ms)
    out["mask_compare"] = worst_frames(per_frame)
    out["model"] = str(model_path)
    out["sha256_16"] = file_sha16(model_path)
    return out


def evaluate_model(model_path: Path, frames: list, *, device: str = "cuda",
                   seg_kwargs: dict | None = None) -> dict:
    """在一个 checkpoint 上跑完整评估（学习掩码 + 后处理，走 Segmenter）。

    ``seg_kwargs``：候选/掩码后处理旋钮（``line_road_keep_frac`` /
    ``line_road_elongated_frac`` / ``line_road_ksize``），只用于单因子扫描
    （掩码侧精度门的杠杆）；默认 None = 生产常量。
    """
    seg = Segmenter(model_path=str(model_path), device=device,
                    **(seg_kwargs or {}))
    acc: dict = {}
    ms: list = []
    per_frame = _eval_frames(seg, frames, acc, ms)
    out = _finalize(acc, n_frames=len(frames), ms=ms,
                    per_frame=per_frame, model_path=model_path)
    out["device"] = str(seg.device)
    return out


def evaluate_model_per_group(model_path: Path, by_group: dict, *,
                             device: str = "cuda",
                             seg_kwargs: dict | None = None,
                             paired_rows: list | None = None) -> dict:
    """按**场景/组**分别评估，再给总体（方案 §10.2/A7）。

    ``by_group``：``{组键: [(路径, colour, label), ...]}``。返回值与
    :func:`evaluate_model` 同形状（所以调用方不用改），另加
    ``per_group``：每个场景自己那一份完整指标（含它自己的 ``mask_compare``）。
    **每个场景各自是一份独立测量**：坏场景不会被池化均值稀释掉。
    """
    seg = Segmenter(model_path=str(model_path), device=device,
                    **(seg_kwargs or {}))
    acc: dict = {}
    ms: list = []
    per_frame: list = []
    per_group: dict = {}
    for gname, frames in (by_group or {}).items():
        gacc: dict = {}
        gms: list = []
        gframes = _eval_frames(seg, frames, gacc, gms, paired_rows=paired_rows)
        per_group[str(gname)] = totals_to_metrics(gacc, n_frames=len(frames),
                                                  ms=gms)
        accumulate(acc, gacc)
        ms.extend(gms)
        per_frame.extend(gframes)
    out = _finalize(acc, n_frames=len(per_frame), ms=ms, per_frame=per_frame,
                    model_path=model_path)
    out["per_group"] = per_group
    out["device"] = str(seg.device)
    return out


def parse_model_arg(spec: str) -> tuple:
    """``name=path`` 或裸路径；名字缺省用文件名。"""
    if "=" in spec:
        name, path = spec.split("=", 1)
        return name.strip(), Path(path.strip())
    p = Path(spec)
    return p.stem, p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="多 checkpoint 的像素/性能评估矩阵")
    ap.add_argument("--model", action="append", required=True,
                    metavar="NAME=PATH",
                    help="可重复；每个 checkpoint 一行（带 sha256 前缀）")
    ap.add_argument("--runs", nargs="+", required=True,
                    help="主评估目录（冻结集；方案要求只用一次）")
    ap.add_argument("--dev-runs", nargs="*", default=[],
                    help="开发诊断集目录（可选，与主集分开报告）")
    ap.add_argument("--device", default=None, choices=("cuda", "cpu"))
    # 掩码/候选后处理旋钮（单因子扫描用；默认 None = 生产常量）。掩码侧是
    # 精度门唯一剩下的杠杆（候选集口径实测对像素指标零影响）。
    ap.add_argument("--line-road-keep-frac", type=float, default=None)
    ap.add_argument("--line-road-elongated-frac", type=float, default=None)
    ap.add_argument("--line-road-ksize", type=int, default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    device = args.device
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:                    # noqa: BLE001
            device = "cpu"

    seg_kwargs = {}
    if args.line_road_keep_frac is not None:
        seg_kwargs["line_road_keep_frac"] = float(args.line_road_keep_frac)
    if args.line_road_elongated_frac is not None:
        seg_kwargs["line_road_elongated_frac"] = float(
            args.line_road_elongated_frac)
    if args.line_road_ksize is not None:
        seg_kwargs["line_road_ksize"] = int(args.line_road_ksize)
    if seg_kwargs:
        print(f"[eval-matrix] seg 旋钮（单因子）: {seg_kwargs}", flush=True)
    frozen_groups = frames_by_group(args.runs)
    dev_groups = frames_by_group(args.dev_runs) if args.dev_runs else {}
    frozen = [f for g in frozen_groups.values() for f in g]
    dev = [f for g in dev_groups.values() for f in g]
    print(f"[eval-matrix] frozen {len(frozen)} frames / "
          f"{len(frozen_groups)} 场景, dev {len(dev)} frames / "
          f"{len(dev_groups)} 场景, device={device}", flush=True)
    out = {"frozen": {}, "dev": {}, "seg_kwargs": seg_kwargs,
           "frozen_runs": [str(r) for r in args.runs],
           "dev_runs": [str(r) for r in args.dev_runs],
           "frozen_groups": sorted(frozen_groups),
           "dev_groups": sorted(dev_groups)}
    for spec in args.model:
        name, path = parse_model_arg(spec)
        if not path.exists():
            print(f"[eval-matrix] MISSING {path}", flush=True)
            out["frozen"][name] = {"error": f"missing checkpoint: {path}"}
            continue
        try:
            # 分场景评估（总体形状不变，另有 per_group）：坏场景不能被池化均值
            # 抵消，所以 CLI 也按组算（方案 §10.2/A7）。
            out["frozen"][name] = evaluate_model_per_group(
                path, frozen_groups, device=device, seg_kwargs=seg_kwargs)
            if dev_groups:
                out["dev"][name] = evaluate_model_per_group(
                    path, dev_groups, device=device, seg_kwargs=seg_kwargs)
        except Exception as exc:             # noqa: BLE001
            out["frozen"][name] = {"error": f"{type(exc).__name__}: {exc}"}
        f = out["frozen"][name]
        d = out["dev"].get(name) or {}
        print(f"[eval-matrix] {name:26s} sha={f.get('sha256_16')} "
              f"P={f.get('line_precision')} R={f.get('line_recall')} "
              f"IoU={f.get('line_iou')} "
              f"offroadFP={f.get('offroad_false_line_px')} "
              f"p50={f.get('inference_ms_p50')}ms p95={f.get('inference_ms_p95')}"
              f"ms | dev IoU={d.get('line_iou')}", flush=True)
        # 逐场景一行：池化值漂亮但某个场景塌掉时，这一行能直接看见
        for g, m in sorted((f.get("per_group") or {}).items()):
            print(f"[eval-matrix]   {name} @ {g}: "
                  f"IoU={m.get('line_iou')} R={m.get('line_recall')} "
                  f"P={m.get('line_precision')} "
                  f"offroad={m.get('offroad_false_frac_of_pred')} "
                  f"negativeFP={m.get('negative_line', {}).get('false_positive_frame_rate')} "
                  f"negativeN={m.get('negative_line', {}).get('eligible_frames')} "
                  f"n={m.get('n_frames')}", flush=True)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(
            json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"[eval-matrix] -> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
