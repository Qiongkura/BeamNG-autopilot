# -*- coding: utf-8 -*-
"""V4 实拍复测：3 张用户照片 × 3 个臂（Stage-8 / V3c / V4）。

预注册 §11.5 的视觉复测清单要求逐场景按**指定目标**判定，而不是"看着更好"：

===========  ==============================  ====================
scene        must-detect (named)             must-not
===========  ==============================  ====================
图 1 夜街     路口横向黄方格线；双侧黄虚线     把横向黄线报成纵向线
图 2 高架桥下  大白直行箭头；斑马线；停止线     把桥墩/眩光报成标线
图 3 乡道夜间  斑马线；左转箭头               把黄实线判成白色
===========  ==============================  ====================

本脚本只做只读取证：把三臂的实例摘要和叠加图落盘，并统计每个场景里
**符号类实例数量**（arrow / crosswalk / stop 等）与**横向线实例数量**。
判定由人看叠加图完成——这里不做"看起来通过了"的自动结论。

用法::

    .venv\\Scripts\\python.exe scripts\\eval_v4_real_photos.py
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from road_perception import (  # noqa: E402
    RoadPerceptionConfig,
    RoadRecognizer,
    render_perception_overlay,
)

# 各臂。stage8 是合规旗舰，v3c 是外测最好的锁定臂，v4 是未过验收的试验臂，
# v4_fast 是 Phase 3-B 由 V4 蒸馏出的实时学生臂（同为内部研究口径：训练池含 RLMD）。
ARMS = {
    "Stage-8": ROOT / "data" / "road_perception_models" / "stage8_realfull_s43" / "best.pt",
    "V3c": ROOT / "data" / "road_perception_models" / "cn_road_v3c_s43" / "best.pt",
    "V4": ROOT / "data" / "road_perception_models" / "cn_road_v4_s43" / "best.pt",
    "V4-fast": ROOT / "data" / "road_perception_models" / "cn_road_v4_fast_s43" / "best.pt",
}

# 实拍照片（会话图像缓存）。文件名写死是刻意的：
# 换图必须改这里，避免"复测的到底是哪张"变成口头约定。
#
# **S0 不是实拍原图。** 它在 A1 那轮被当作"第 4 张"引入，事后核对发现是
# 我们自己的 ``render_diagnostic_quad`` 四联合成截图（2560x1450，上面已经
# 烧进了 Stage-8 的标注），把它当作原始照片喂回去是循环论证。保留此项只为
# 让 A1 轮的产物可复现，**不计入实拍验收**——真正的实拍样本是 S1/S2/S3 三张。
SCENES = {
    "S0_night_interchange": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-420c4011fa15750e74b7fe5cf33da080.png",
    "S1_night_big_arrow": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-9be80f0e5e96851651a1567f20106861.png",
    "S2_under_overpass": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-83765a81c4afc1856188dc51e41dd763.png",
    "S3_night_rural_green": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-e11a0e682ac46b80c763567b399af4b1.png",
}


def _load_recognizer(ckpt: Path) -> RoadRecognizer:
    """与工作台同一个载入入口，不另写一份会漂移的实现。"""
    return RoadRecognizer(checkpoint_path=ckpt)


def _instance_kind(inst: dict) -> str:
    """把实例摘要归到我们关心的几类。

    判据来源是 ``contracts`` 的子类名；这里不新造分类，只做字符串归类，
    归类规则写死并打印出来，避免"符号没检出"和"归类没对上"混在一起。
    """
    blob = " ".join(str(v) for v in inst.values()).lower()
    if "crosswalk" in blob or "stop" in blob:
        return "crosswalk_or_stop"
    if "arrow" in blob or "symbol" in blob or "diamond" in blob:
        return "arrow_or_symbol"
    for key in ("solid_white", "dashed_white", "solid_yellow", "dashed_yellow"):
        if key in blob:
            return key
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "data" / "road_perception_eval" / "v4_real_photos"))
    ap.add_argument("--long-side", type=int, default=768)
    ap.add_argument("--line-thresh", type=float, default=0.54)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    missing = [name for name, p in SCENES.items() if not Path(p).is_file()]
    if missing:
        print(f"[eval] 缺照片: {missing}", flush=True)
        return 2

    report: dict = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "long_side": args.long_side,
        "line_thresh": args.line_thresh,
        "scenes": {},
    }

    for arm_name, ckpt in ARMS.items():
        if not ckpt.is_file():
            print(f"[eval] {arm_name}: 缺 checkpoint {ckpt}", flush=True)
            continue
        print(f"[eval] loading {arm_name}: {ckpt}", flush=True)
        rec = _load_recognizer(ckpt)

        for scene_name, photo in SCENES.items():
            bgr = cv2.imread(photo)
            if bgr is None:
                print(f"[eval]   {scene_name}: 读不出图，跳过", flush=True)
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            # config 是 frozen dataclass，不能就地改字段；按工作台的方式
            # 用当前模型的结构重新构造一份（否则会 FrozenInstanceError）。
            rec.config = RoadPerceptionConfig(
                backbone=rec.model.backbone_name,
                fpn_channels=rec.model.fpn_channels,
                infer_long_side=args.long_side,
                line_prob_threshold=args.line_thresh,
                use_half=rec.use_half,
            )
            t0 = time.time()
            out = rec.recognize(rgb)
            dig = out.digest()
            ms = (time.time() - t0) * 1000.0

            kinds: dict[str, int] = {}
            for inst in dig["instances"]:
                k = _instance_kind(inst)
                kinds[k] = kinds.get(k, 0) + 1

            from road_perception import render_perception_overlay
            ov = render_perception_overlay(rgb, out, draw_road_fill=True,
                                           draw_paint_fill=True, show_labels=True)
            tag = f"{scene_name}__{arm_name}.png"
            cv2.imwrite(str(out_dir / tag), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))

            report["scenes"].setdefault(scene_name, {})[arm_name] = {
                "photo": photo,
                "instances_total": dig["n_instances"],
                "kinds": kinds,
                "line_frac": dig["line_frac"],
                "road_frac": dig["road_frac"],
                "overlay": tag,
                "wall_ms": round(ms, 1),
            }
            print(f"[eval]   {scene_name:22s} {arm_name:8s} "
                  f"inst={dig['n_instances']:3d} kinds={kinds} line_frac={dig['line_frac']}",
                  flush=True)

    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval] wrote {out_dir / 'report.json'}", flush=True)
    print("[eval] 注意：本脚本只出证据，判定需人看 overlay 图。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
