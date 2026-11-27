# -*- coding: utf-8 -*-
"""逐位等价对账：把 ``RoadPerceptionOutput`` 的全部字段快照成可比对的格式。

用途
----
阶段 19 做后处理提速，红线是"输出逐位不变"。这需要两件事：

1. **优化前**先把旧实现的输出存成基线（``--save``）；
2. **优化后**再跑一遍，与基线逐字段比对（``--compare``）。

任何字段不等即判失败。**浮点也不给容差**——这几项优化都声称纯算子替换，
连 1e-7 的差都不该有。

字段覆盖（对应预注册 §1.3）
--------------------------
掩码类：road / curb / line / lane_line / subclass / unknown —— 存原数组，
        压缩后每帧仅 0.04 MB，不等时能直接定位到像素。
概率类：road_prob / line_prob / uncertainty_map / lane_prob / symbol_prob
        —— 存 SHA-256 摘要。全分辨率 float32 每帧 44 MB 且实测几乎不可
        压缩（230 万个不同值），200 帧会撑到 17 GB；摘要足以回答"是否
        逐位相同"，并能精确指出是哪个字段变了。
几何类：road_contour_uv 逐点数组 + 两个位姿标量。
实例类：``MarkingInstance`` 全部字段（contracts.py:202-222），含
        pixels_uv / ego_xy / ego_valid / ego_sigma_m 四个数组。

用法::

    # 1) 优化前，存基线
    .venv\\Scripts\\python.exe scripts/verify_bit_exact_postproc.py \\
        --save data/road_perception_eval/stage19_baseline

    # 2) 优化后，比对
    .venv\\Scripts\\python.exe scripts/verify_bit_exact_postproc.py \\
        --compare data/road_perception_eval/stage19_baseline
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from road_perception import RoadPerceptionConfig, RoadRecognizer

#: 必须逐位相同的数组字段。名称取自 ``RoadPerceptionOutput`` 的实际定义
#: （contracts.py:249-262），**不含** ``timing_ms``——它是耗时，优化后必然变。
ARRAY_FIELDS = (
    "road_mask", "curb_mask", "line_mask", "lane_line_mask",
    "subclass_map", "road_prob", "line_prob",
    "uncertainty_map", "unknown_mask",
    "lane_prob", "symbol_prob",
)

#: 存摘要而非原数组的字段（理由见模块 docstring）。
DIGEST_FIELDS = (
    "road_prob", "line_prob", "uncertainty_map", "lane_prob", "symbol_prob",
)

#: 实例上的数组字段。
INSTANCE_ARRAYS = ("pixels_uv", "ego_xy", "ego_valid", "ego_sigma_m")


def _digest(a: np.ndarray) -> dict:
    """数组的指纹：``{"dtype", "shape", "sha256"}``。

    dtype 与 shape 一起进哈希（否则"同字节不同形状"会撞成相同摘要），
    同时**单独记一份**——这样不等时能直接报出是形状变了还是值变了，
    而不是只给一句"sha256 不同"。三者都要一致才算相同。
    """
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return {"dtype": str(a.dtype), "shape": list(a.shape), "sha256": h.hexdigest()}


def _snapshot(out) -> dict:
    """把一个 ``RoadPerceptionOutput`` 展平成可比对的 dict。

    大浮点图直接换成摘要字符串，因此 save 与 compare 走的是**同一个**
    ``_snapshot``——两条路径的字段集合不可能出现分歧。
    """
    snap: dict = {}
    for name in ARRAY_FIELDS:
        arr = getattr(out, name, None)
        if arr is None:
            snap[name] = None
        elif name in DIGEST_FIELDS:
            snap[name] = _digest(np.asarray(arr))
        else:
            snap[name] = {"array": np.asarray(arr)}

    contours = getattr(out, "road_contour_uv", None) or []
    snap["road_contour_uv"] = {"arrays": [np.asarray(c) for c in contours]}

    # 位姿标量由掩码/轮廓算出，等价优化下必须不变。
    snap["vanishing_point_uv"] = (
        None if getattr(out, "vanishing_point_uv", None) is None
        else [float(x) for x in out.vanishing_point_uv])
    snap["estimated_pitch_delta_rad"] = float(
        getattr(out, "estimated_pitch_delta_rad", 0.0))
    snap["estimated_yaw_delta_rad"] = float(
        getattr(out, "estimated_yaw_delta_rad", 0.0))

    # 字段清单照抄 ``MarkingInstance``。注意 ``subclass`` 是字符串名
    # （"solid_yellow"），整数版本叫 ``subclass_id``——两个都记，因为子类别
    # 分组规则一旦变了，它们会同时报警而单看一个容易漏。
    insts = getattr(out, "instances", None) or []
    items = []
    for inst in insts:
        item = {
            "instance_id": int(inst.instance_id),
            "subclass_id": int(inst.subclass_id),
            "subclass": str(inst.subclass),
            "color": str(inst.color),
            "style": str(inst.style),
            "is_lane_boundary": bool(inst.is_lane_boundary),
            "is_closed_contour": bool(inst.is_closed_contour),
            "confidence": float(inst.confidence),
            "arc_length_px": float(inst.arc_length_px),
            "pixel_count": int(inst.pixel_count),
            "mean_tangent_rad": float(inst.mean_tangent_rad),
        }
        for key in INSTANCE_ARRAYS:
            v = getattr(inst, key, None)
            item[key] = None if v is None else np.asarray(v)
        items.append(item)
    snap["instances"] = {"items": items}
    return snap


def _save_frame(path: Path, snap: dict) -> None:
    """无损落盘：掩码数组进 ``npz``（压缩），其余进同目录的 JSON。

    用 ``np.savez_compressed`` 而非 base64+JSON：后者会让体积涨 33%，
    而且文本化浮点还有精度风险。
    """
    arrays: dict[str, np.ndarray] = {}
    meta: dict = {}

    for name in ARRAY_FIELDS:
        v = snap[name]
        if v is None:
            meta[name] = None
        elif "sha256" in v:
            meta[name] = dict(v)
        else:
            arrays[f"arr/{name}"] = v["array"]
            meta[name] = {"npz": f"arr/{name}"}

    for i, c in enumerate(snap["road_contour_uv"]["arrays"]):
        arrays[f"contour/{i}"] = c
    meta["road_contour_uv"] = {"n": len(snap["road_contour_uv"]["arrays"])}

    meta["vanishing_point_uv"] = snap["vanishing_point_uv"]
    meta["estimated_pitch_delta_rad"] = snap["estimated_pitch_delta_rad"]
    meta["estimated_yaw_delta_rad"] = snap["estimated_yaw_delta_rad"]

    inst_meta = []
    for i, item in enumerate(snap["instances"]["items"]):
        m: dict = {}
        for k, v in item.items():
            if isinstance(v, np.ndarray):
                arrays[f"inst/{i}/{k}"] = v
                m[k] = {"npz": f"inst/{i}/{k}"}
            else:
                m[k] = v
        inst_meta.append(m)
    meta["instances"] = {"items": inst_meta}

    with open(path, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    path.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def _load_frame(path: Path) -> dict:
    """``_save_frame`` 的逆操作，还原成与 ``_snapshot`` 同构的 dict。"""
    meta = json.loads(path.with_suffix(".json").read_text("utf-8"))
    snap: dict = {}
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)

        def deref(v):
            return z[v["npz"]] if isinstance(v, dict) and "npz" in v else v

        for name in ARRAY_FIELDS:
            v = meta[name]
            if v is None:
                snap[name] = None
            elif "sha256" in v:
                snap[name] = dict(v)
            else:
                snap[name] = {"array": z[v["npz"]]}
        snap["road_contour_uv"] = {
            "arrays": [z[f"contour/{i}"] for i in range(meta["road_contour_uv"]["n"])]}
        snap["vanishing_point_uv"] = meta["vanishing_point_uv"]
        snap["estimated_pitch_delta_rad"] = meta["estimated_pitch_delta_rad"]
        snap["estimated_yaw_delta_rad"] = meta["estimated_yaw_delta_rad"]
        snap["instances"] = {
            "items": [{k: deref(v) for k, v in m.items()}
                      for m in meta["instances"]["items"]]}
    return snap


def _compare(a, b, path: str = "") -> list[str]:
    """递归比对，返回差异描述列表（空 = 逐位相同）。"""
    diffs: list[str] = []
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
            return [f"{path}: 一侧是数组一侧不是"]
        if a.dtype != b.dtype:
            return [f"{path}: dtype {a.dtype} vs {b.dtype}"]
        if a.shape != b.shape:
            return [f"{path}: shape {a.shape} vs {b.shape}"]
        if not np.array_equal(a, b):
            n = int(np.count_nonzero(a != b))
            return [f"{path}: 有 {n}/{a.size} 个元素不同"]
        return diffs
    if type(a) is not type(b):
        return [f"{path}: 类型不同 {type(a).__name__} vs {type(b).__name__}"]
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                diffs.append(f"{path}.{k}: 新实现多出该字段")
            elif k not in b:
                diffs.append(f"{path}.{k}: 新实现缺少该字段")
            else:
                diffs.extend(_compare(a[k], b[k], f"{path}.{k}"))
        return diffs
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}: 长度 {len(a)} vs {len(b)}"]
        for i, (x, y) in enumerate(zip(a, b)):
            diffs.extend(_compare(x, y, f"{path}[{i}]"))
        return diffs
    if a != b:
        diffs.append(f"{path}: {a!r} != {b!r}")
    return diffs


def _collect_inputs(args) -> list[Path]:
    paths: list[Path] = []
    for d in args.images:
        dp = Path(d)
        if dp.is_file():
            paths.append(dp)
            continue
        paths.extend(
            p for p in sorted(dp.glob("**/*"))
            if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"))
    if args.max_images > 0:
        paths = paths[:args.max_images]
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", nargs="+", default=[
        str(ROOT / "data/real_datasets/stage8_realfull/comma10k_holdout/images/val")],
        help="图像文件或目录（目录递归）")
    ap.add_argument("--ckpt", default=str(
        ROOT / "data/road_perception_models/cn_road_v4_fast_s43/best.pt"))
    ap.add_argument("--max-images", type=int, default=0, help="0=全部")
    ap.add_argument("--save", default=None, help="存基线到该目录")
    ap.add_argument("--compare", default=None, help="与该基线目录比对")
    args = ap.parse_args()

    if bool(args.save) == bool(args.compare):
        ap.error("--save 与 --compare 必须二选一")

    paths = _collect_inputs(args)
    if not paths:
        print("没有输入图像", file=sys.stderr)
        return 2

    rec = RoadRecognizer(args.ckpt, config=RoadPerceptionConfig(
        infer_long_side=768))
    print(f"[verify] {len(paths)} 帧, ckpt={Path(args.ckpt).parent.name}, "
          f"mode={'save' if args.save else 'compare'}")

    base_dir = Path(args.save or args.compare)
    base_dir.mkdir(parents=True, exist_ok=True)

    n_ok = n_fail = n_missing = 0
    all_diffs: dict[str, list[str]] = {}
    t0 = time.perf_counter()

    for i, p in enumerate(paths):
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        snap = _snapshot(rec.recognize(rgb))

        target = base_dir / f"{p.stem}.npz"
        if args.save:
            _save_frame(target, snap)
            n_ok += 1
        else:
            if not target.is_file():
                n_missing += 1
                continue
            diffs = _compare(_load_frame(target), snap)
            if diffs:
                n_fail += 1
                all_diffs[p.stem] = diffs[:20]   # 每帧最多记 20 条，避免刷屏
            else:
                n_ok += 1
        if (i + 1) % 25 == 0:
            print(f"  ..{i + 1}/{len(paths)}", flush=True)

    elapsed = time.perf_counter() - t0

    if args.save:
        print(f"\n基线已存: {n_ok} 帧 -> {base_dir}")
        print(f"耗时 {elapsed:.1f}s")
        return 0

    print(f"\n{'=' * 60}")
    print(f"逐位对账结果: 相同 {n_ok} / 不同 {n_fail} / 缺基线 {n_missing}")
    if n_fail:
        print("\n首个不一致的文件与字段:")
        for k in list(all_diffs)[:3]:
            print(f"  {k}:")
            for d in all_diffs[k][:8]:
                print(f"    - {d}")
        print(f"\nRESULT: FAIL ({n_fail} 帧输出有变化)")
        return 1
    if n_missing:
        print(f"\nRESULT: INCOMPLETE ({n_missing} 帧缺基线)")
        return 3
    print("\nRESULT: PASS - 全部字段逐位相同")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
