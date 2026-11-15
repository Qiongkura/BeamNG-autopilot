"""M5 分割模型离线评估：在采集的 npz 数据上评估，无需游戏。

用法:
    .venv\Scripts\python.exe scripts\m5_eval_seg.py ^
        --runs logs\m5_seg\run_* --model logs\m5_seg\seg_model\best.pt

输出: mIoU、各类 IoU、像素准确率；--save 保存可视化对比帧
（colour | 真值 | 预测）到 logs/m5_seg/eval/。IoU 用全局累加
inter/union 计算（iou_from_accum），未出现标线的帧不再虚高为满分，
held-out 的 line IoU 数字才可信。

除总体指标外，还按 run 分别给出 mIoU / line IoU / 近场 line IoU /
像素准确率 / 帧数 / 标线像素占比——评估 held-out 时能立刻看出模型
在哪类路段弱、哪个 run 是劣质（标线极稀疏）数据，避免被混合均值带偏。
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from beamng_autopilot import config
from beamng_autopilot.vision.segmentation import (
    Segmenter, N_CLASSES, CLASS_NAMES, iou_from_accum, prob_average,
)
from beamng_autopilot.vision.dataset_split import (
    FrameRef, select_hard_negatives,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="分割模型离线评估")
    ap.add_argument("--runs", nargs="+", required=True,
                    help="数据目录（可多个）")
    ap.add_argument("--model", required=True, help="模型路径 best.pt")
    ap.add_argument("--adapter-scale", type=float, default=None,
                    help="Stage 4h：编码器旁路强度（0=走原权重路径，"
                         "1=启用旁路）。缺省=模型自带默认；仅在带旁路的"
                         "checkpoint 上有意义")
    ap.add_argument("--device", default=None,
                    help="推理设备（cuda/cpu），默认自动；训练占用 GPU 时"
                         "建议 --device cpu 避免互抢")
    ap.add_argument("--temporal", action="store_true",
                    help="enable Segmenter temporal line-mask smoothing "
                         "(component hysteresis; ablation: slightly "
                         "negative on pixel line IoU)")
    ap.add_argument("--line-gate-road", choices=("stripped", "raw"),
                    default="stripped",
                    help="标线\"必须在路面上\"用哪份路面掩码：stripped=现行"
                         "（剥土后，夜间会把路面删到个位数百分比进而删光标线）"
                         "；raw=模型原始路面预测（预注册 "
                         "T16_NIGHT_SOIL_STRIP_PREREG 的实验臂）")
    ap.add_argument("--appearance-gate-rel", action="store_true",
                    help="低光外观门：额外接受「相对路面亮度够亮的暖白」"
                         "（预注册 T16_APPEARANCE_GATE_LOWLIGHT_PREREG）")
    ap.add_argument("--no-post-light-banding", dest="post_light_banding",
                    action="store_false",
                    help="关闭亮度分段后处理（**默认开启**，部署决策 "
                         "T16_LIGHT_BANDING_DEPLOY_DECISION）。用这个开关"
                         "做对照评测，复现旧行为")
    ap.add_argument("--post-light-banding", dest="post_light_banding",
                    action="store_true",
                    help="显式开启亮度分段后处理（默认已是开启，保留此"
                         "开关只为脚本兼容）")
    ap.set_defaults(post_light_banding=True)
    ap.add_argument("--lowlight-new-comp-rel", type=float, default=None,
                    help="低光新增组件的亮度对比下限（预注册 "
                         "T16_LOWLIGHT_NEWCOMP_REL_PREREG；默认不启用）")
    ap.add_argument("--ensemble-weights", default=None,
                    help="逗号分隔的集成权重（需与成员数一致；默认等权）")
    ap.add_argument("--model3", default=None,
                    help="third checkpoint for --ensemble-deploy (optional)")
    ap.add_argument("--model2", default=None,
                    help="second checkpoint for --tta ens (same-fold "
                         "different-seed model; probabilities are averaged "
                         "before argmax)")
    ap.add_argument("--ensemble-deploy", action="store_true",
                    help="部署路径：用 EnsembleSegmenter(model, model2) 做概率"
                         "平均（需要 --model2），与 --tta ens 同一数学")
    ap.add_argument("--tta", choices=("none", "hflip", "ens"), default="none",
                    help="test-time augmentation: hflip averages the "
                         "probabilities of the frame and its mirror; ens "
                         "averages this model with --model2 (2x inference; "
                         "same post-processing)")
    ap.add_argument("--save", action="store_true",
                    help="保存可视化对比帧")
    ap.add_argument("--hard-neg-out", type=str, default=None,
                    help="写出 hard-negative 清单（预测为标线而标签不是的像素占比 "
                         "最高的帧），供训练集增补")
    ap.add_argument("--hard-neg-n", type=int, default=50,
                    help="清单里保留的帧数（默认 50）")
    ap.add_argument("--save-n", type=int, default=12,
                    help="最多保存多少帧（默认 12，均匀采样）")
    ap.add_argument("--json", type=str, default=None,
                    help="保存结构化评估报告 JSON")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    files = []  # (run_name, 文件路径)，按 run 归档以输出分组统计
    for rd in args.runs:
        run_name = Path(rd).name
        for f in sorted(glob.glob(str(Path(rd) / "frame_*.npz"))):
            files.append((run_name, Path(f)))
    if not files:
        raise SystemExit(f"没有找到数据: {args.runs}")
    print(f"[eval] 数据 {len(files)} 帧")

    if args.ensemble_deploy:
        if not args.model2:
            raise SystemExit("--ensemble-deploy 需要 --model2")
        from beamng_autopilot.vision.segmentation import EnsembleSegmenter
        _paths = [args.model, args.model2]
        if getattr(args, "model3", None):
            _paths.append(args.model3)
        _w = None
        if getattr(args, "ensemble_weights", None):
            _w = [float(x) for x in str(args.ensemble_weights).split(",")
                  if x.strip()]
        seg = EnsembleSegmenter(model_paths=_paths, device=args.device,
                                weights=_w,
                                line_gate_road=args.line_gate_road,
                                appearance_gate_rel=args.appearance_gate_rel,
                                post_light_banding=args.post_light_banding,
                        lowlight_new_comp_rel=args.lowlight_new_comp_rel)
        print(f"[eval] 部署集成加载: {seg.model_path}")
    else:
        seg = Segmenter(model_path=args.model, device=args.device,
                        temporal_smooth=args.temporal,
                        line_gate_road=args.line_gate_road,
                        appearance_gate_rel=args.appearance_gate_rel,
                        post_light_banding=args.post_light_banding,
                        lowlight_new_comp_rel=args.lowlight_new_comp_rel)
        if args.adapter_scale is not None:
            if not getattr(seg.model, "use_adapters", False):
                raise SystemExit(
                    "--adapter-scale 给了但该 checkpoint 没有旁路"
                    f"（arch_args.adapters 缺失）：{args.model}")
            seg.model.set_adapter_scale(float(args.adapter_scale))
            print(f"[eval] 旁路强度 adapter_scale={args.adapter_scale}",
                  flush=True)
        print(f"[eval] 模型加载完成: {args.model} "
              f"(temporal_smooth={args.temporal}, "
              f"line_gate_road={args.line_gate_road}, "
              f"appearance_gate_rel={args.appearance_gate_rel}, "
              f"post_light_banding={args.post_light_banding}, "
              f"lowlight_new_comp_rel={args.lowlight_new_comp_rel})")
    seg2 = None
    if args.tta == "ens":
        if not args.model2:
            raise SystemExit("--tta ens 需要 --model2")
        seg2 = Segmenter(model_path=args.model2, device=args.device,
                         temporal_smooth=args.temporal,
                         line_gate_road=args.line_gate_road,
                         appearance_gate_rel=args.appearance_gate_rel,
                         post_light_banding=args.post_light_banding,
                        lowlight_new_comp_rel=args.lowlight_new_comp_rel)
        print(f"[eval] 集成第二模型: {args.model2}")

    save_dir = config.LOGS_DIR / "m5_seg" / "eval"
    if args.save:
        save_dir.mkdir(parents=True, exist_ok=True)
        step = max(1, len(files) // args.save_n)

    total_inter = np.zeros(N_CLASSES)
    total_union = np.zeros(N_CLASSES)
    n_correct = n_pix = 0
    n_frames = 0
    near_inter = 0
    near_union = 0
    # 按 run 聚合：总体指标之外，每组单独报 mIoU / line IoU / 近场 /
    # 像素准确率 / 标线像素占比。
    run_stat: dict[str, dict] = {}
    hard_neg_frames: list = []
    hard_neg_files: list = []
    for idx, (run_name, f) in enumerate(files):
        d = np.load(f)
        colour, label = d["colour"], d["label"]
        known = np.asarray(label) != 255
        if args.tta == "hflip":
            road, line = seg.predict_tta(colour)
        elif args.tta == "ens" and seg2 is not None:
            p1 = seg.probability_maps_small(colour)
            p2 = seg2.probability_maps_small(colour)
            road, line = seg.masks_from_model_probs(
                colour, prob_average(p1, p2))
        else:
            road, line = seg.predict(colour)
        pred = np.zeros(label.shape, dtype=np.uint8)
        pred[line] = 2
        pred[road] = 1
        correct = int(((pred == label) & known).sum())
        n_correct += correct
        n_pix += int(known.sum())
        # Plan E7 hard negatives: line-like pixels the LABEL says are not
        # paint - kerbs, wet reflections, wall edges, red-white posts.
        # This is the only place predictions and labels meet, so it is
        # where the per-frame hard-negative score can honestly come from.
        hard_neg_frames.append(FrameRef(index=len(hard_neg_frames),
                                        run=run_name, t=float(idx),
                                        hard_neg=int(((pred == 2)
                                                      & (label != 2)
                                                      & known).sum())
                                        / max(1, int(known.sum()))))
        hard_neg_files.append(str(f))
        for c in range(N_CLASSES):
            p = (pred == c) & known
            t = (label == c) & known
            total_inter[c] += int((p & t).sum())
            total_union[c] += int((p | t).sum())
        # 近场标线 IoU：只统计画面下半（贴近车头 10-15m 内的路面），
        # 远场细线/小目标对驾驶几乎无影响，分开报才能看出感知可不可用。
        y0 = label.shape[0] // 2
        p_n = (pred[y0:] == 2) & known[y0:]
        t_n = (label[y0:] == 2) & known[y0:]
        near_inter += int((p_n & t_n).sum())
        near_union += int((p_n | t_n).sum())
        st = run_stat.setdefault(run_name, {
            "n": 0, "inter": np.zeros(N_CLASSES),
            "union": np.zeros(N_CLASSES),
            "correct": 0, "pix": 0,
            "near_inter": 0, "near_union": 0, "line_px": 0,
        })
        st["n"] += 1
        for c in range(N_CLASSES):
            p = (pred == c) & known
            t = (label == c) & known
            st["inter"][c] += int((p & t).sum())
            st["union"][c] += int((p | t).sum())
        st["correct"] += int(((pred == label) & known).sum())
        st["pix"] += int(known.sum())
        st["near_inter"] += int((p_n & t_n).sum())
        st["near_union"] += int((p_n | t_n).sum())
        st["line_px"] += int((label == 2).sum())
        n_frames += 1
        if args.save and idx % step == 0:
            vis_true = colour.copy()
            vis_pred = colour.copy()
            vis_true[label == 1] = (128, 128, 128)
            vis_true[label == 2] = (0, 255, 0)
            vis_pred[pred == 1] = (128, 128, 128)
            vis_pred[pred == 2] = (0, 255, 0)
            panel = np.hstack([colour, vis_true, vis_pred])
            cv2.imwrite(str(save_dir / f"eval_{idx:05d}.png"),
                        cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    ious = iou_from_accum(total_inter, total_union)
    present_all = total_union > 0
    near_iou = (near_inter / near_union) if near_union else 0.0
    print()
    print("=" * 56)
    print("分割模型离线评估")
    print("=" * 56)
    for c in range(N_CLASSES):
        print(f"  {CLASS_NAMES[c]:<12} IoU = {ious[c]:.4f}")
    print(f"  {'line IoU(近场)':<12} = {near_iou:.4f} (下半画面)")
    print(f"  {'mIoU':<12}      = "
          f"{ious[present_all].mean() if present_all.any() else 0.0:.4f}")
    print(f"  像素准确率          = {n_correct / max(1, n_pix):.4f}")
    print(f"  帧数               = {n_frames}")
    print("-" * 56)
    print("按 run 分组（诊断数据构成/路段泛化）")
    print("-" * 56)
    for name in sorted(run_stat):
        st = run_stat[name]
        line_frac = st["line_px"] / max(1, st["pix"])
        ri = iou_from_accum(st["inter"], st["union"])
        rp = st["union"] > 0
        near = (st["near_inter"] / st["near_union"]
                if st["near_union"] else 0.0)
        print(f"  {name:<22} 帧{st['n']:>4} "
              f"line_px_frac={line_frac:.5f}  "
              f"lineIoU={ri[2]:.4f} "
              f"near={near:.4f} "
              f"mIoU={ri[rp].mean() if rp.any() else 0.0:.4f} "
              f"acc={st['correct'] / max(1, st['pix']):.4f}")
    if args.json:
        report_runs = {}
        for name, st in run_stat.items():
            ri = iou_from_accum(st["inter"], st["union"])
            rp = st["union"] > 0
            report_runs[name] = {
                "frames": int(st["n"]),
                "line_px_frac": st["line_px"] / max(1, st["pix"]),
                "iou": [float(x) for x in ri],
                "line_iou_near": (st["near_inter"] / st["near_union"]
                                   if st["near_union"] else 0.0),
                "miou": (float(ri[rp].mean()) if rp.any() else 0.0),
                "pixel_accuracy": st["correct"] / max(1, st["pix"]),
            }
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({
            "model": str(args.model),
            "model2": str(args.model2) if args.model2 else None,
            "model3": str(args.model3) if getattr(args, "model3", None) else None,
            "runs": [str(x) for x in args.runs],
            "tta": str(args.tta),
            "frames": int(n_frames),
            "ignore_value": 255,
            "iou": [float(x) for x in ious],
            "line_iou_near": float(near_iou),
            "miou": (float(ious[present_all].mean())
                     if present_all.any() else 0.0),
            "pixel_accuracy": n_correct / max(1, n_pix),
            "per_run": report_runs,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  JSON 报告 -> {args.json}")
    if args.hard_neg_out and hard_neg_frames:
        _top = select_hard_negatives(hard_neg_frames,
                                     want=int(args.hard_neg_n))
        manifest = {
            "why": ("frames with the strongest false-positive line evidence "
                    "(predicted line where the label says not paint) - the "
                    "hard negatives plan E7 asks to add to the training set"),
            "n_frames": len(hard_neg_frames),
            "n_selected": len(_top),
            "frames": [{"file": hard_neg_files[r.index], "run": r.run,
                        "score": round(r.hard_neg, 6)} for r in _top],
        }
        _p = Path(args.hard_neg_out)
        _p.parent.mkdir(parents=True, exist_ok=True)
        _p.write_text(json.dumps(manifest, indent=1, ensure_ascii=False),
                      encoding="utf-8")
        print(f"  hard negatives -> {_p} ({len(_top)} of "
              f"{len(hard_neg_frames)} frames)")
    if args.save:
        print(f"  可视化 -> {config.LOGS_DIR / 'm5_seg' / 'eval'}/eval_*.png")
    print("=" * 56)


if __name__ == "__main__":
    main()
