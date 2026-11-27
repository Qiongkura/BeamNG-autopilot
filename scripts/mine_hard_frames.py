"""视频难帧自动挖掘：把"模型看不见"的帧排到前面，供人工复核与补采样。

背景（Phase 4 Batch 2 第一步，2026-11-24）
-------------------------------------------
夜间高架实拍暴露的主要缺陷不是几何——是模型在桥洞低照度段**直接失明**。
原片 ``src 295-415`` 路面均值 ~29.9，V4 召回 0-3%，而帧里斑马线、停止线、
虚线**清晰可见**。这类帧在训练池里的权重趋近于零，因为它们是"少数派"。

人工翻 600 帧视频找这类帧不现实，所以要能自动排出来。

难帧判据（三条互补，不做加权求和）
----------------------------------
1. **低照度失明**：路面区域亮度低，但该区域的**边缘对比仍然存在**
   （平均 |Laplacian| 不低）。只看亮度会把纯黑画面（真的没标线）排进来，
   所以必须要求"有边缘结构却没检出"。
2. **检出塌陷**：``line_mask`` 像素数相对**邻近帧滑动中位数**骤降。
   相邻帧场景几乎相同，骤降只可能是模型状态问题，不是场景问题。
3. **零检出**：整帧一个标线像素都没有，但亮度/边缘都正常。

输出按 ``score`` 降序的 JSON，外加可选的可视化拼图（原图 + 叠加 + 判据）。
**不写训练池、不改任何模型产物**；全部落在 ``--out`` 指定目录下。

用法::

    .venv\\Scripts\\python.exe scripts/mine_hard_frames.py \\
        --video night.mp4 --ckpt data/road_perception_models/cn_road_v4_s43/best.pt \\
        --out data/road_perception_eval/hard_frames_night
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from road_perception import (
    RoadPerceptionConfig,
    RoadRecognizer,
    TemporalRoadTracker,
    render_perception_overlay,
)

#: 绝对低照度门限只作为**前置条件**（整段夜间片都低于它，所以它单独
#: 不足以判难帧）。真正的判据是"比本片自身的典型亮度明显更暗"。
DARK_MEAN_MAX = 46.0
#: 相对本片亮度中位数的暗度比值。0.85 = 比全片中位数暗 15% 以上。
#: 用相对量是因为夜间整片都暗，绝对阈值会把 100% 的帧判成难帧
#: （首版就这么错了：544/550 帧被判难帧，工具失去筛选意义）。
DARK_REL_RATIO = 0.85
#: 平均 |Laplacian| 高于此值才算"有边缘结构"。实测真实暗段 5.4-6.4，
#: 纯黑/无纹理区域 < 2.5。
EDGE_MIN = 3.0
#: 相对邻域滑动中位数的比值低于此值算"检出塌陷"
COLLAPSE_RATIO = 0.35
#: 判定"零检出"的像素阈值
ZERO_PX = 24


def _road_roi(gray: np.ndarray) -> tuple[slice, slice]:
    """取画面下半幅作为路面 ROI。

    不依赖模型输出：难帧挖掘要在"模型可能完全失败"的帧上也能工作，
    用模型自己的 road_mask 会循环论证（它没检出 → ROI 空 → 不算难帧）。
    """
    h = gray.shape[0]
    return slice(int(h * 0.55), h), slice(0, gray.shape[1])


def _edge_strength(gray: np.ndarray, roi: tuple[slice, slice]) -> float:
    sub = gray[roi]
    if sub.size == 0:
        return 0.0
    return float(np.abs(cv2.Laplacian(sub, cv2.CV_32F)).mean())


def _rolling_median(vals: list[int], i: int, win: int = 12) -> float:
    lo = max(0, i - win)
    hi = min(len(vals), i + win + 1)
    neigh = [v for j, v in enumerate(vals[lo:hi], start=lo) if j != i]
    if not neigh:
        return float(vals[i])
    return float(np.median(neigh))


def score_frames(records: list[dict], *, use_collapse: bool = True) -> list[dict]:
    """给每帧算难帧分数。输入需含 ``px`` / ``gray_mean`` / ``edge``。

    分数是三条判据的**并集**（不同失效模式不该互相稀释），不是加权和：
      * 低照度失明：比本片亮度中位数暗 15% 以上、且仍有边缘结构
      * 检出塌陷：ratio < COLLAPSE_RATIO
      * 零检出：px <= ZERO_PX 且不是"纯黑无结构"的帧
    同一帧命中多条取最大值，并在 ``reasons`` 里全列出来。

    **"低照度"是相对本片自身分布的**：夜间片整段都暗，用绝对阈值会把
    几乎每一帧都判成难帧（首版 544/550，等于没有筛选）。

    ``use_collapse=False`` 时跳过"检出塌陷"：该判据靠**时间邻域**滑动
    中位数，图片池没有时序，算出来的 ratio 只是拿随机文件名相邻比较，
    没有意义。调用方（``--images`` 分支）负责传 False。
    """
    px = [r["px"] for r in records]
    means = [r["gray_mean"] for r in records]
    ref_mean = float(np.median(means)) if means else 0.0
    dark_cut = ref_mean * DARK_REL_RATIO

    out = []
    for i, r in enumerate(records):
        reasons: list[str] = []
        score = 0.0

        dark = r["gray_mean"] < dark_cut
        has_edge = r["edge"] >= EDGE_MIN
        med = _rolling_median(px, i)
        ratio = (r["px"] / med) if med > 0 else 1.0

        if dark and has_edge:
            # 越暗（相对本片）、塌陷越重，分越高
            sev = float(np.clip((dark_cut - r["gray_mean"]) /
                                max(1e-6, dark_cut), 0, 1))
            col = float(np.clip(1.0 - ratio, 0, 1))
            score = max(score, 1.0 + 0.5 * sev + 0.5 * col)
            reasons.append(f"lowlight_blind(mean={r['gray_mean']:.1f},"
                           f"cut={dark_cut:.1f},edge={r['edge']:.2f},"
                           f"ratio={ratio:.2f})")

        if ratio < COLLAPSE_RATIO and med > 0 and use_collapse:
            score = max(score, 0.6 + float(np.clip(1.0 - ratio, 0, 1)))
            reasons.append(f"detect_collapse(px={r['px']},median={med:.0f},"
                           f"ratio={ratio:.2f})")

        if r["px"] <= ZERO_PX and not (dark and not has_edge):
            score = max(score, 0.4)
            reasons.append(f"zero_detect(px={r['px']})")

        out.append({**r, "score": round(score, 4), "reasons": reasons,
                    "rolling_median_px": round(med, 1),
                    "dark_cut": round(dark_cut, 2)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default=None,
                    help="单段视频；与 --images 二选一")
    ap.add_argument("--images", default=None,
                    help="图片目录（递归）。与 --video 二选一。图片池没有时序，"
                         "``detect_collapse`` 判据不适用，脚本会自行跳过并在"
                         "输出里标注 which criteria ran。")
    ap.add_argument("--ckpt", default=str(
        ROOT / "data/road_perception_models/cn_road_v4_s43/best.pt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--long-side", type=int, default=768)
    ap.add_argument("--line-thresh", type=float, default=0.54)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=0, help="0=全片")
    ap.add_argument("--top", type=int, default=20, help="导出前 N 张拼图")
    ap.add_argument("--no-ema", action="store_true",
                    help="关闭时序 EMA（默认开，与工作台一致）")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if bool(args.video) == bool(args.images):
        ap.error("必须且只能指定 --video 或 --images 之一")
    # 图片池没有时间邻域，"检出塌陷"判据会退化成拿随机文件名比较，
    # 必须显式关掉，而不是让它悄悄产出无意义的 ratio。
    use_collapse = bool(args.video)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rec = RoadRecognizer(
        checkpoint_path=Path(args.ckpt),
        config=RoadPerceptionConfig(infer_long_side=args.long_side,
                                    line_prob_threshold=args.line_thresh),
        device=args.device,
    )
    tracker = None
    # EMA 跨帧融合上一帧的概率图，前提是"下一帧就是时间上的下一帧"。
    # 图片池里相邻文件只是文件名相邻，把无关场景的概率混进来会让检出量
    # 既可能虚高也可能被压掉——这条判据在图片池上比 detect_collapse 更隐蔽，
    # 因为它不会报错，只会让每个 px 都不再是这一帧自己的结果。
    # 所以图片模式强制关 EMA，不靠用户记得加 --no-ema。
    if not args.no_ema and args.video:
        tracker = TemporalRoadTracker(recognizer=rec, ema_alpha=0.55,
                                      motion_align=True)
    elif not args.no_ema and args.images:
        print("[mine] --images 模式下 EMA 已自动关闭"
              "（图片池无时间邻接，跨帧融合无意义）")

    # 两种素材源统一成一个"取下一帧"的迭代器，主循环只有一份。
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print(f"打不开视频: {args.video}")
            return 2
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        def _frames():
            i = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                yield i, bgr
                i += 1
        source_desc = str(args.video)
    else:
        _paths = sorted(
            p for p in glob.glob(str(Path(args.images) / "**" / "*"),
                                 recursive=True)
            if Path(p).is_file()
            and Path(p).suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
        if not _paths:
            print(f"目录里没有图片: {args.images}")
            return 2
        total = len(_paths)

        def _frames():
            for i, p in enumerate(_paths):
                bgr = cv2.imread(p, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                yield i, bgr
        source_desc = str(args.images)

    records: list[dict] = []
    kept_rgb: dict[int, np.ndarray] = {}
    kept_out: dict[int, object] = {}

    idx = 0
    n_done = 0
    t0 = time.perf_counter()
    for cur, bgr in _frames():
        take = (idx % max(1, args.stride)) == 0
        idx += 1
        if not take:
            continue
        if args.max_frames and n_done >= args.max_frames:
            break

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out = (tracker.process_frame(rgb) if tracker is not None
               else rec.recognize(rgb))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        roi = _road_roi(gray)
        px = int(np.asarray(out.line_mask).sum())
        records.append(dict(
            frame=cur,
            px=px,
            gray_mean=round(float(gray[roi].mean()), 2),
            edge=round(_edge_strength(gray, roi), 3),
        ))
        kept_rgb[cur] = rgb
        kept_out[cur] = out
        n_done += 1
        if n_done % 100 == 0:
            print(f"  ..{n_done}/{total or '?'}", flush=True)
    if args.video:
        cap.release()

    scored = score_frames(records, use_collapse=use_collapse)
    ranked = sorted(scored, key=lambda r: (-r["score"], r["frame"]))
    n_hard = sum(1 for r in ranked if r["score"] > 0)

    print(f"\n共 {len(records)} 帧，{n_hard} 帧被判为难帧")
    print(f"{'rank':>4} {'frame':>6} {'score':>6} {'px':>7} {'mean':>6} {'edge':>5}  reasons")
    for rank, r in enumerate(ranked[:20], 1):
        print(f"{rank:>4} {r['frame']:>6} {r['score']:>6.2f} {r['px']:>7} "
              f"{r['gray_mean']:>6.1f} {r['edge']:>5.2f}  {'; '.join(r['reasons']) or '-'}")

    # 可视化前 N 张：原图 / 叠加 / 判据说明
    for rank, r in enumerate(ranked[: max(0, args.top)], 1):
        f = r["frame"]
        rgb = kept_rgb.get(f)
        out = kept_out.get(f)
        if rgb is None or out is None:
            continue
        ov = render_perception_overlay(rgb, out, show_labels=False)
        sep = np.full((6, rgb.shape[1], 3), 255, np.uint8)
        stack = np.vstack([rgb, sep, ov])
        tag = f"#{rank:02d} frame {f} score={r['score']:.2f} px={r['px']}"
        cv2.putText(stack, tag, (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(stack, tag, (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (220, 30, 30), 1, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / f"hard_{rank:02d}_f{f:04d}.png"),
                    cv2.cvtColor(stack, cv2.COLOR_RGB2BGR))

    payload = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": source_desc,
        "source_kind": "video" if args.video else "images",
        "video": str(args.video) if args.video else None,
        "images": str(args.images) if args.images else None,
        "criteria_used": (["lowlight_blind", "detect_collapse", "zero_detect"]
                          if use_collapse
                          else ["lowlight_blind", "zero_detect"]),
        "ckpt": str(args.ckpt),
        "long_side": args.long_side,
        "line_thresh": args.line_thresh,
        "stride": args.stride,
        "ema": bool(tracker is not None),
        "n_frames": len(records),
        "n_hard": n_hard,
        "thresholds": {"dark_rel_ratio": DARK_REL_RATIO, "edge_min": EDGE_MIN,
                       "collapse_ratio": COLLAPSE_RATIO, "zero_px": ZERO_PX},
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "frames": scored,
        "ranked": [r["frame"] for r in ranked],
    }
    jp = out_dir / "hard_frames.json"
    jp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n-> {jp}")
    print(f"-> {out_dir} ({min(args.top, n_hard)} 张拼图)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
