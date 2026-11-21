"""面向任意真实道路照片、图像文件夹与视频流的独立道路标线识别 CLI（零模拟器依赖）。

用法示例：
  # 识别单张手机/行车记录仪/街拍照片，输出叠加图、四联诊断图与结构化 JSON
  .venv\\Scripts\\python.exe scripts\\recognize_road.py --input path/to/road.jpg --out data/demo_out

  # 批量识别整个照片目录并开启水平翻转 TTA
  .venv\\Scripts\\python.exe scripts\\recognize_road.py --input path/to/photos_dir --tta --out data/demo_out
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from road_perception import (
    CalibratedCamera,
    RoadPerceptionConfig,
    RoadRecognizer,
    render_diagnostic_quad,
    render_perception_overlay,
)

DEFAULT_CKPT = ROOT / "data" / "road_perception_models" / "cq_joint" / "best.pt"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


def _process_video(
    video_path: Path,
    out_dir: Path,
    recognizer: RoadRecognizer,
    camera: CalibratedCamera | None,
    draw_paint_fill: bool,
    show_labels: bool,
    max_frames: int = 0,
) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频文件: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_mp4 = out_dir / f"{video_path.stem}_recognized.mp4"
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frame_stats: list[dict] = []
    idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            idx += 1
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = recognizer.recognize(rgb, camera=camera)
            ov = render_perception_overlay(
                rgb, res, draw_road_fill=True, draw_paint_fill=draw_paint_fill, show_labels=show_labels
            )
            writer.write(cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
            frame_stats.append({
                "frame": idx,
                "n_instances": len(res.instances),
                "n_lane_instances": len(res.lane_instances),
                "road_frac": round(float(res.road_mask.mean()), 4),
                "total_ms": round(float(res.timing_ms.get("total", 0.0)), 2),
            })
            if idx % 30 == 0:
                print(f"[video] frame={idx} time={res.timing_ms['total']:.1f}ms", flush=True)
            if max_frames > 0 and idx >= max_frames:
                break
    finally:
        cap.release()
        writer.release()

    med_ms = float(np.median([f["total_ms"] for f in frame_stats])) if frame_stats else 0.0
    rep = {
        "video": str(video_path),
        "output_mp4": str(out_mp4),
        "frames_processed": idx,
        "median_frame_ms": round(med_ms, 2),
        "effective_fps": round(1000.0 / med_ms, 1) if med_ms > 0 else 0.0,
        "frames": frame_stats,
    }
    (out_dir / f"{video_path.stem}_video_summary.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[done] 视频识别完成: {idx} 帧, 中位耗时 {med_ms:.1f}ms ({rep['effective_fps']} FPS) -> {out_mp4}",
        flush=True,
    )
    return 0


def _collect_images(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(
            p for p in target.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
    raise FileNotFoundError(f"输入路径不存在: {target}")


def _load_camera_json(path: str | None) -> CalibratedCamera | None:
    if not path:
        return None
    blob = json.loads(Path(path).read_text(encoding="utf-8"))
    return CalibratedCamera(**blob)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="单张图片路径或图片文件夹")
    ap.add_argument("--out", required=True, help="可视化图像与 JSON 结果输出目录")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CKPT), help="CQ-RoadNet 权重路径")
    ap.add_argument("--calib-json", default=None, help="可选相机内外参及畸变 JSON（提供时解锁自车米制坐标）")
    ap.add_argument("--long-side", type=int, default=768, help="推理最长边分辨率")
    ap.add_argument("--line-thresh", type=float, default=0.54, help="可见标线概率阈值")
    ap.add_argument("--tta", action="store_true", help="启用水平翻转 TTA 提升细弱标线召回")
    ap.add_argument("--show-labels", action="store_true", help="在叠加图上绘制稀疏防重叠实例文字标签")
    ap.add_argument("--no-paint-fill", action="store_true", help="仅绘制矢量折线，不叠加半透明像素底色")
    ap.add_argument("--max-video-frames", type=int, default=0, help="视频流最多处理帧数（0=全量）")
    ap.add_argument("--export-torchscript", default=None, help="可选导出 TorchScript 部署模型路径")
    args = ap.parse_args(argv)

    in_path = Path(args.input)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = RoadPerceptionConfig(
        infer_long_side=args.long_side,
        line_prob_threshold=args.line_thresh,
        use_tta_flip=args.tta,
    )
    recognizer = RoadRecognizer(checkpoint_path=args.checkpoint, config=cfg)
    camera = _load_camera_json(args.calib_json)

    if args.export_torchscript:
        ts_p = recognizer.export_torchscript(args.export_torchscript)
        print(f"[export] TorchScript 已导出 -> {ts_p}", flush=True)

    if in_path.is_file() and in_path.suffix.lower() in VIDEO_EXTS:
        return _process_video(
            in_path,
            out_dir,
            recognizer,
            camera,
            draw_paint_fill=not bool(args.no_paint_fill),
            show_labels=bool(args.show_labels),
            max_frames=int(args.max_video_frames),
        )

    images = _collect_images(in_path)
    if not images:
        print(f"[warn] 未在 {in_path} 找到支持的图片文件", file=sys.stderr)
        return 1

    records: list[dict] = []
    for idx, img_p in enumerate(images, start=1):
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = recognizer.recognize(rgb, camera=camera)

        overlay = render_perception_overlay(
            rgb,
            res,
            draw_road_fill=True,
            draw_paint_fill=not bool(args.no_paint_fill),
            show_labels=bool(args.show_labels),
        )
        quad = render_diagnostic_quad(rgb, res)

        stem = img_p.stem
        ov_path = out_dir / f"{stem}_overlay.png"
        qd_path = out_dir / f"{stem}_quad.png"
        cv2.imwrite(str(ov_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(qd_path), cv2.cvtColor(quad, cv2.COLOR_RGB2BGR))

        rec = {
            "file": str(img_p),
            "overlay": str(ov_path),
            "diagnostic_quad": str(qd_path),
            "perception": res.digest(),
        }
        records.append(rec)
        print(
            f"[{idx}/{len(images)}] {img_p.name}: instances={len(res.instances)} "
            f"(lane={len(res.lane_instances)}) road={100*res.digest()['road_frac']:.1f}% "
            f"time={res.timing_ms['total']:.1f}ms",
            flush=True,
        )

    report_path = out_dir / "recognition_summary.json"
    report_path.write_text(
        json.dumps({"count": len(records), "results": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[done] 已处理 {len(records)} 张图像，结果汇总 -> {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
