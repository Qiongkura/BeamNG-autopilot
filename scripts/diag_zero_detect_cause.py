# -*- coding: utf-8 -*-
"""只读定性：零检出帧的原始 ``line_prob`` 分布，以及阈值/后处理的影响。

背景
----
阶段 17 在夜间高架视频上挖出 11 帧 ``line_px == 0``，其中
``hard_12_f0345`` 近处白虚线**肉眼极清晰**却只有 ``px=2``。
``mine_hard_frames`` 只看阈值化**之后**的像素数，无法区分
三种完全不同的死因：

① 几何畸变：源帧被强拉伸，标线在推理分辨率下已不成形
② 阈值截断：原始 ``line_prob`` 有值但低于 ``line_prob_threshold``
③ 真盲区：原始 ``line_prob`` 本身就接近 0，编码器没学到

本脚本在**阈值化之前**取 ``_forward_probs`` 的 ``line_prob``，直接看
路面区域的分布，并做阈值扫描对照。

判据（跑之前定死）
------------------
* 死因 ③（真盲区）：路面区域 ``line_prob`` 的 p99 < 0.15。
* 死因 ②（阈值截断）：p99 >= 0.25，即足够多像素在"像标线但不够自信"
  的区间，把阈值降到 0.25 应能救回来。
* 死因 ①（几何）：源帧宽高比与推理长边的关系导致标线被压扁。用
  **保持宽高比**的 letterbox 推理对照全拉伸，比较 p99 变化。

三者不是互斥的，但必须**分开量化**再下结论。

只读：不改权重、不写训练池、不加载优化器。

用法::

    .venv\\Scripts\\python.exe scripts/diag_zero_detect_cause.py \\
        --video data/real_datasets/_user_videos/night_overpass_20261123.mp4 \\
        --frames 300 345 --out data/road_perception_eval/diag_zero_detect.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch

from road_perception import RoadPerceptionConfig, RoadRecognizer
from road_perception.contracts import ROAD_PAVED
from road_perception.recognizer import _compute_infer_hw

#: 死因判定的冻结阈值，跑之前定死。
BLIND_P99 = 0.15        # p99 低于此 -> 真盲区
TRUNC_P99 = 0.25        # p99 高于此 -> 阈值截断

#: 路面 ROI 面积占比下限。``road_roi_px`` 只占全图 0.06% 时说明选错了通道，
#: 统计的是路缘/防撞墙而不是沥青路面。第一版就是这样：``road_p`` 是 3 通道
#: （0=背景, 1=ROAD_PAVED, 2=ROAD_CURB_SIDEWALK），代码取 ``road_p[-1]``
#: 等于取了 2，把整条沥青路屏蔽掉，然后得出"整段素材模型都是瞎的"这个
#: 由 bug 造出来的结论。低于此占比直接判该次分析无效，不参与死因判定。
MIN_ROAD_ROI_SHARE = 0.02


def _letterbox(rgb: np.ndarray, long_side: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """保持宽高比缩放到 long_side，短边补灰。返回 (图, 缩放比, (pad_top, pad_left))。"""
    h, w = rgb.shape[:2]
    s = float(long_side) / float(max(h, w))
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((long_side, long_side, 3), 114, np.uint8)
    top = (long_side - nh) // 2
    left = (long_side - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, s, (top, left)


def _train_geom(rgb: np.ndarray, out_h: int, out_w: int
                ) -> tuple[np.ndarray, float, tuple[int, int]]:
    """复刻训练/验证的真实几何 ``resize_sample_fixed``（augmentations.py:785）。

    等比缩放（``min(out_h/h, out_w/w)``）+ **居中零填充（value=0）**。
    这和 ``_letterbox`` 是**两种不同几何**：后者补 114 灰、且把画布做成
    正方形 ``long_side×long_side``。训练见过的是零填充这种，所以只有
    本函数测出的读数才能回答"生产拉伸 vs 训练几何"的差异。

    三者的关系必须分清：

    * 生产推理 ``recognizer.py:589-594``：``cv2.resize`` 直接拉到
      ``(inf_w, inf_h)``，**改变宽高比**；
    * 训练/验证 ``resize_sample_fixed``：等比 + 零填充，**不改变宽高比**；
    * ``_letterbox``（本脚本早期版本）：等比 + 114 填充 + 正方形画布，
      只是为了验证"是不是拉伸害的"，不是训练真实分布。
    """
    h, w = rgb.shape[:2]
    sc = min(float(out_h) / float(h), float(out_w) / float(w))
    nh = max(1, int(round(h * sc)))
    nw = max(1, int(round(w * sc)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((out_h, out_w, 3), np.uint8)
    top = (out_h - nh) // 2
    left = (out_w - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, sc, (top, left)


def classify_cause(*, p99: float, roi_share: float) -> str:
    """把 (p99, ROI 面积占比) 映射到死因标签。**纯函数，便于变异验证。**

    ``roi_share`` 的闸门必须排在盲区判定**之前**：ROI 选错通道时
    （例如把 ``road_p[-1]`` 当路面，实际取到了路缘/防撞墙），路面区域内
    的 line_prob 自然接近 0，若不先拦下，就会把"量错了地方"报成
    "模型盲区"。第一版正是漏了这个闸门，才得出"整片素材模型都是瞎的"
    这个由 bug 造出来的结论（实测 ``road_roi_px`` 仅占全图 0.06%）。
    """
    if roi_share < MIN_ROAD_ROI_SHARE:
        return "invalid_roi"
    if p99 < BLIND_P99:
        return "3_blind"          # 原始概率就没有
    if p99 >= TRUNC_P99:
        return "2_threshold"      # 有值，被阈值/后处理切掉
    return "indeterminate"        # 0.15-0.25 之间，判据不下结论


def select_road_channel(road_p: np.ndarray) -> np.ndarray:
    """从 ``road`` 头概率图里取"沥青路面"那一通道。**纯函数，便于变异验证。**

    ``road`` 是 **3 通道**：``0=背景, 1=ROAD_PAVED（沥青路面）,
    2=ROAD_CURB_SIDEWALK（路缘/防撞墙）``。生产 ``road_mask`` 也是
    ``road_cls == ROAD_PAVED``（``recognizer.py:307``）。

    **绝不能取 ``[-1]``**——3 通道时那就是路缘。第一版这么写，结果把整条
    沥青路屏蔽掉，只在防撞墙上统计标线概率，于是得出"模型夜间整片盲区"
    这个由 bug 造出来的结论。``road_roi_px`` 当时只占全图 0.06%。
    """
    arr = np.asarray(road_p)
    if arr.ndim == 3:
        return arr[ROAD_PAVED] if arr.shape[0] > ROAD_PAVED else arr[0]
    return arr


def _road_roi_mask(road_prob: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """用模型自己预测的路面概率做 ROI。

    阶段 17 用固定下半幅（``0.55*H..H``）统计亮度——那个口径会被车内
    中控台/引擎盖的黑边污染，把白天帧也拉进低亮度分箱。用 ``road_prob``
    只统计"模型认为是路面"的像素，才是标线该出现的地方。
    """
    m = np.asarray(road_prob, dtype=np.float32)
    if m.ndim != 2:
        return np.zeros((0, 0), bool)
    mask = m >= float(thr)
    if mask.sum() < 200:      # 路面都认不出，退化为全图
        return np.ones_like(mask, dtype=bool)
    return mask


def _pcts(arr: np.ndarray) -> dict:
    a = np.asarray(arr, dtype=np.float32).ravel()
    if a.size == 0:
        return {"n": 0}
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 5),
        "p50": round(float(np.percentile(a, 50)), 5),
        "p95": round(float(np.percentile(a, 95)), 5),
        "p99": round(float(np.percentile(a, 99)), 5),
        "p999": round(float(np.percentile(a, 99.9)), 5),
        "max": round(float(a.max()), 5),
        "frac_ge_015": round(float((a >= 0.15).mean()), 5),
        "frac_ge_025": round(float((a >= 0.25).mean()), 5),
        "frac_ge_054": round(float((a >= 0.54).mean()), 5),
    }


def _analyse(rec: RoadRecognizer, rgb: np.ndarray, *, label: str,
             long_side: int, geom: str) -> dict:
    """``geom``: ``stretch``（生产）/ ``train``（训练真实几何）/ ``letterbox``。"""
    if geom == "train":
        ih, iw = _compute_infer_hw(rgb.shape[0], rgb.shape[1], long_side)
        canvas, scale, pad = _train_geom(rgb, ih, iw)
    elif geom == "letterbox":
        canvas, scale, pad = _letterbox(rgb, long_side)
    elif geom == "stretch":
        # 必须与生产路径同尺寸：``_compute_infer_hw`` 把短边对齐到 32 的倍数，
        # 1280x720 -> 768x448。手工写 ``long_side/max(h,w)`` 会得到 768x432，
        # 不是 32 的倍数，网络上下文与生产不一致，读数不可比。
        ih, iw = _compute_infer_hw(rgb.shape[0], rgb.shape[1], long_side)
        canvas = rgb if (ih == rgb.shape[0] and iw == rgb.shape[1]) else cv2.resize(
            rgb, (iw, ih), interpolation=cv2.INTER_AREA)
        scale, pad = float(long_side) / float(max(rgb.shape[:2])), (0, 0)
    else:
        raise ValueError(f"未知 geom: {geom}")

    with torch.no_grad():
        road_p, line_p, _s, _u, _lane, sym_p = rec._forward_probs(canvas)
    def _np(x):
        return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    road_p, line_p = _np(road_p), _np(line_p)
    sym_p = _np(sym_p) if sym_p is not None else None

    # ``line`` 始终是 **2 通道 (2,H,W)** 的 softmax 分布，``[1]`` 才是
    # "是标线"的前景概率；``[0]`` 是背景（接近 1.0）。第一版拿 [0] 当过
    # 概率，六帧全报 p99=1.0 / cause=2_threshold。
    line_fg = line_p[1] if (line_p.ndim == 3 and line_p.shape[0] == 2) else (
        line_p[0] if line_p.ndim == 3 else line_p)

    # ``road`` 是 **3 通道**：0=背景, 1=ROAD_PAVED（沥青路面）, 2=ROAD_CURB_SIDEWALK
    # （路缘/防撞墙）。必须取 1。生产 ``road_mask`` 也是 ``road_cls == ROAD_PAVED``
    # （recognizer.py:307）。取 [-1] 会落到路缘上，导出"模型失明"的假结论。
    road_fg = select_road_channel(road_p)

    # 生产在 recognizer.py:653-657 做符号头融合：``max(l_prob[1], sym_prob[1])``。
    # 只用纯 l_prob 会低估检出；两者都报，才能判断"没检出"是不是被融掉了。
    if sym_p is not None and sym_p.ndim == 3 and sym_p.shape[0] == 2:
        line_fused = np.maximum(line_fg, sym_p[1])
    else:
        line_fused = line_fg

    roi = _road_roi_mask(road_fg)
    roi_share = (float(roi.sum()) / float(line_fg.size)
                 if roi.shape == line_fg.shape else 1.0)
    vals = line_fg[roi] if roi.shape == line_fg.shape else line_fg
    vals_fused = line_fused[roi] if roi.shape == line_fg.shape else line_fused
    stats = _pcts(vals)
    stats_fused = _pcts(vals_fused)

    # 阈值扫描：每个阈值下"路面区域内超过阈值的像素数"
    sweep = {}
    for t in (0.10, 0.15, 0.25, 0.35, 0.45, 0.54):
        sweep[f"t{t:.2f}"] = int((vals_fused >= t).sum()) if vals_fused.size else 0

    p99 = stats_fused.get("p99", 0.0)
    cause = classify_cause(p99=p99, roi_share=roi_share)

    return {
        "label": label,
        "geom": str(geom),
        "infer_size": [int(canvas.shape[1]), int(canvas.shape[0])],
        "scale": round(float(scale), 4),
        "pad": list(pad),
        "road_roi_px": int(roi.sum()) if roi.shape == line_fg.shape else int(line_fg.size),
        "road_roi_share": round(roi_share, 4),
        "road_channel_used": int(ROAD_PAVED) if road_p.ndim == 3 else 0,
        "line_prob_raw": stats,
        "line_prob_fused": stats_fused,
        "line_prob": stats_fused,
        "sweep_px": sweep,
        "cause": cause,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--frames", type=int, nargs="+", required=True,
                    help="要分析的帧号（与 mine_hard_frames 输出一致）")
    ap.add_argument("--ckpt", default=str(
        ROOT / "data/road_perception_models/cn_road_v4_s43/best.pt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--long-side", type=int, default=768)
    ap.add_argument("--sanity-frames", type=int, nargs="*", default=None,
                    help="正向对照帧（挖矿里检出量正常的帧）。给了就先验证这套"
                         "读数能复现 mine_hard_frames 的检出量，失败则退出 3。")
    ap.add_argument("--sanity-min-px", type=int, default=5000,
                    help="对照帧 line_mask 像素下限，默认 5000")
    args = ap.parse_args()

    rec = RoadRecognizer(args.ckpt, config=RoadPerceptionConfig(
        infer_long_side=args.long_side))
    print(f"[diag] ckpt={Path(args.ckpt).parent.name} long_side={args.long_side}")

    want = set(int(f) for f in args.frames)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"打不开视频: {args.video}", file=sys.stderr)
        return 2
    grab = {}
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if i in want:
            grab[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if len(grab) == len(want):
                break
        i += 1
    cap.release()

    out_rows = []
    t0 = time.perf_counter()

    # 强制前置校验：先用**正常帧**证明这套读数能复现 mine_hard_frames 的检出量。
    # 如果连"正常帧"都算不出上万的标线像素，说明通道/尺寸/后处理哪一环错了，
    # 后面在难帧上得到的任何"盲区"结论都是伪证。第一版正是缺了这一步：
    # road_roi_px 只占全图 0.06% 也没被拦下，于是把通道选错导致的低概率
    # 当成了"模型失明"。
    if args.sanity_frames:
        print("[sanity] 正向对照：正常帧的检出量必须与挖矿同量级")
        sanity_ok = True
        for f in args.sanity_frames:
            if f not in grab:
                print(f"  frame {f} 缺失，跳过")
                continue
            rgb = grab[f]
            out = rec.recognize(rgb)
            px = int(np.asarray(out.line_mask).sum())
            lm = np.asarray(out.road_mask)
            share = float(lm.mean()) if lm.size else 0.0
            ok = px >= args.sanity_min_px and share >= MIN_ROAD_ROI_SHARE
            sanity_ok = sanity_ok and ok
            print(f"  frame {f}: line_px={px} (要求 >= {args.sanity_min_px}) "
                  f"road_share={share:.3f} (要求 >= {MIN_ROAD_ROI_SHARE}) "
                  f"-> {'OK' if ok else 'FAIL'}")
        if not sanity_ok:
            print("\n[sanity] 失败：正常帧都复现不出检出量，本次读数不可用于判定死因。\n"
                  "         先修脚本，不要在难帧上下结论。", file=sys.stderr)
            return 3

    for f in sorted(grab):
        rgb = grab[f]
        print(f"  frame {f}  src={rgb.shape[1]}x{rgb.shape[0]}")
        # 三种几何一起跑，才能分清"拉伸害的"和"训练见过的那条路径"
        # 各自贡献多少：
        #   stretch   = 生产推理（recognizer.py:589-594，改变宽高比）
        #   train     = 训练/验证真实几何 resize_sample_fixed（等比 + 零填充）
        #   letterbox = 等比 + 114 灰填充 + 正方形画布（早期版本，仅作参考）
        a = _analyse(rec, rgb, label=f"f{f}_stretch", long_side=args.long_side,
                     geom="stretch")
        b = _analyse(rec, rgb, label=f"f{f}_train", long_side=args.long_side,
                     geom="train")
        c = _analyse(rec, rgb, label=f"f{f}_letterbox", long_side=args.long_side,
                     geom="letterbox")
        a["cause_letterbox"] = c["cause"]
        a["letterbox_detail"] = c
        a["train_detail"] = b
        out_rows.append(a)
        for tag, x in (("stretch  ", a), ("train    ", b), ("letterbox", c)):
            print(f"    {tag} p99={x['line_prob'].get('p99')} "
                  f"max={x['line_prob'].get('max')} "
                  f"t0.54={x['sweep_px']['t0.54']} cause={x['cause']}")

    payload = {
        "schema": "diag-zero-detect-cause-v1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "video": str(args.video),
        "ckpt": str(Path(args.ckpt).parent.name),
        "frozen_thresholds": {"blind_p99": BLIND_P99, "trunc_p99": TRUNC_P99},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "rows": out_rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
