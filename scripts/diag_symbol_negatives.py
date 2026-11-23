"""只读测量：comma10k 上符号头误激活落在哪类像素上，以及负样本覆盖率。

2026-11-22 裁决 #3（问题 1）：V3c 给 ``symbol_head`` 补 comma 的确定性负样本，
但掩码范围要由数据决定，而不是拍脑袋。这个脚本产出两个数：

1. **覆盖率**：``road==0 | line==1`` 占每帧多少像素。这是"局部负样本"
   能提供的监督量。太小就说明局部负样本不足以压住饱和。
2. **误激活落点**：符号头判为前景的像素，按真值类别拆成四桶：

   * ``road==0`` —— 树/建筑/天空/灯杆/移动车辆/自车车头。物理上 100% 不可能
     是地面符号，**最安全的负样本**。
   * ``line==1`` —— 纵向车道标线。也不可能是斑马线/箭头，**安全的负样本**。
   * ``road==1 & line==0`` —— 纯沥青。**这一桶不能无条件当负样本**：
     comma10k 没有斑马线/箭头标注（裁决 #4），所以符号头在这里的激活
     有可能正是在检出一处真实的斑马线，只是数据集没标。把它当负样本
     等于教模型"斑马线不是斑马线"。
   * ``IGNORE`` —— 标注未覆盖的像素。

   **决策规则**：如果误激活的绝大部分落在前两桶，局部负样本（方案 A）
   就能压住饱和；如果落在第三桶，局部负样本不但救不了，还会引入
   "教模型不要检斑马线"的错误监督，此时应改用整帧负例（方案 B）或
   干脆不动符号头。

RLMD 作为**域内对照**一并测量：它的 crosswalk 是真标注，所以符号头在
``road==1 & line==0`` 上的激活在 RLMD 上可能是**正确的**。两域并排才能
判断 comma 上的同类激活到底是"误激活"还是"未标注的正确检出"。

严格只读：不写训练池、不改配置、不读最终集。

用法::

    .venv\\Scripts\\python.exe scripts/diag_symbol_negatives.py \\
        --ckpt CN-Road-V2=data/road_perception_models/cn_road_v2_s43/best.pt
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
sys.path.insert(0, str(ROOT / "scripts"))

import cv2
import numpy as np

import eval_cross_domain as E
from road_perception import RoadPerceptionConfig, RoadRecognizer
from road_perception.contracts import IGNORE_INDEX, ROAD_PAVED
from road_perception.recognizer import _compute_infer_hw

#: 桶名 → (掩码构造, 是否可安全用作负样本)
BUCKETS = ("bg_road0", "marking", "bare_pavement", "ignore_unknown")


def _buckets(gt_road: np.ndarray, gt_line: np.ndarray,
             shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """在推理分辨率上把真值拆成四桶（最近邻缩放，避免插值造出新类别）。"""
    def rs(a):
        return cv2.resize(a.astype(np.uint8), (shape[1], shape[0]),
                          interpolation=cv2.INTER_NEAREST)

    road_s = rs(gt_road)
    line_s = rs(gt_line)
    valid = (line_s != IGNORE_INDEX) & (road_s != IGNORE_INDEX)
    return {
        "bg_road0": valid & (road_s == 0) & (line_s == 0),
        "marking": valid & (line_s == 1),
        "bare_pavement": valid & (road_s == ROAD_PAVED) & (line_s == 0),
        "ignore_unknown": ~valid,
    }


def _stats(vals: list[float]) -> dict:
    if not vals:
        return {}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(a.mean()), 4),
        "p50": round(float(np.percentile(a, 50)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "max": round(float(a.max()), 4),
    }


def _measure(rec: RoadRecognizer, pairs: list[tuple[Path, Path]], domain: str) -> dict:
    """逐帧统计覆盖率与误激活落点。"""
    thr = float(rec.config.line_prob_threshold)
    cover, fracs = [], []
    # 每个桶累计的"激活像素数"和"该桶总像素数"
    act = {b: 0 for b in BUCKETS}
    tot = {b: 0 for b in BUCKETS}
    per_frame_share: list[dict] = []

    for img_p, lab_p in pairs:
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if "comma" in domain:
            m = cv2.imread(str(lab_p), cv2.IMREAD_COLOR)
            if m is None:
                continue
            gt_road, gt_line, _ = E.decode_comma10k_mask_rgb(
                rgb, cv2.cvtColor(m, cv2.COLOR_BGR2RGB))
        else:
            m = cv2.imread(str(lab_p), cv2.IMREAD_COLOR)
            if m is None:
                continue
            # RLMD：标注是 3 类 road 图 + 细粒度 sub 图（沿用 eval_rlmd_suite 口径）
            gt_road = cv2.cvtColor(m, cv2.COLOR_BGR2RGB)[:, :, 0]
            # RLMD 的 line 从 sub 图推：sub 0=非标线，>=1 是标线子类
            gt_line = np.where(gt_road == IGNORE_INDEX, IGNORE_INDEX,
                               np.where(gt_road == 0, 0, 0)).astype(np.uint8)

        cfg = rec.config
        h, w = rgb.shape[:2]
        ih, iw = _compute_infer_hw(h, w, cfg.infer_long_side)
        small = rgb if (ih == h and iw == w) else cv2.resize(
            rgb, (iw, ih), interpolation=cv2.INTER_AREA)
        _r, _l, _s, _u, _lane, sym = rec._forward_probs(small)
        if sym is None:
            return {"status": "UNKNOWN_NO_SYMBOL_HEAD", "domain": domain}

        b = _buckets(gt_road, gt_line, (small.shape[0], small.shape[1]))
        act_mask = sym[1] >= thr
        n_px = float(act_mask.size)
        fracs.append(float(np.count_nonzero(act_mask)) / max(1.0, n_px))
        cover.append(float(np.count_nonzero(b["bg_road0"] | b["marking"]))
                     / max(1.0, n_px))

        frame_tot_act = int(np.count_nonzero(act_mask))
        share = {}
        for name in BUCKETS:
            tot[name] += int(np.count_nonzero(b[name]))
            a_n = int(np.count_nonzero(act_mask & b[name]))
            act[name] += a_n
            share[name] = round(a_n / max(1, frame_tot_act), 4)
        per_frame_share.append(share)

    if not fracs:
        return {"status": "UNKNOWN_NO_FRAMES", "domain": domain}

    tot_act = sum(act.values())
    return {
        "domain": domain,
        "n_frames": len(fracs),
        "symbol_frac": _stats(fracs),
        "neg_coverage_road0_or_line1": _stats(cover),
        "activated_px_by_bucket": {
            b: {"px": act[b], "share": round(act[b] / max(1, tot_act), 4),
                "bucket_size": tot[b],
                "bucket_coverage": round(tot[b] / max(1, sum(tot.values())), 4),
                # 该桶内有多大比例被符号头判为前景（激活密度）
                "activation_density": round(act[b] / max(1, tot[b]), 4)}
            for b in BUCKETS
        },
        "safe_negative_vs_unsafe": {
            "safe_road0_plus_line1": round((act["bg_road0"] + act["marking"])
                                           / max(1, tot_act), 4),
            "unsafe_bare_pavement": round(act["bare_pavement"] / max(1, tot_act), 4),
            "ignore": round(act["ignore_unknown"] / max(1, tot_act), 4),
        },
    }


def _comma_pairs(root: Path) -> list[tuple[Path, Path]]:
    img, lab = root / "images" / "val", root / "labels" / "val"
    stems = sorted({p.stem for p in img.glob("*.png")} & {p.stem for p in lab.glob("*.png")})
    return [(img / f"{s}.png", lab / f"{s}.png") for s in stems]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--comma-root", default=str(
        ROOT / "data" / "real_datasets" / "stage8_realfull" / "comma10k_holdout"))
    ap.add_argument("--rlmd-root", default=str(ROOT / "data" / "real_datasets" / "rlmd"))
    ap.add_argument("--eval-long-side", type=int, default=768)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    if not args.ckpt:
        ap.error("至少给一个 --ckpt NAME=PATH")

    arms = []
    for spec in args.ckpt:
        name, _, path = spec.partition("=")
        arms.append((name.strip(), Path(path)))

    cfg = RoadPerceptionConfig(infer_long_side=args.eval_long_side, use_half=True)
    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "eval_long_side": args.eval_long_side,
        "note": "只读测量；comma 的 bare_pavement 桶不可无条件当负样本（裁决 #4）",
        "arms": {},
    }
    for name, ckpt in arms:
        if not ckpt.is_file():
            print(f"[neg] 跳过 {ckpt}", flush=True)
            continue
        rec = RoadRecognizer(checkpoint_path=ckpt, config=cfg)
        if not rec._has_symbol_head:
            print(f"[neg] {name}: 无符号头，跳过", flush=True)
            continue
        t0 = time.perf_counter()
        comma = _measure(rec, _comma_pairs(Path(args.comma_root)), "comma10k_OOD")
        print(f"[neg] === {name} ===  ({time.perf_counter()-t0:.0f}s)", flush=True)
        for dom in (comma,):
            if dom.get("status"):
                print(f"   {dom['domain']}: {dom['status']}", flush=True)
                continue
            s = dom["safe_negative_vs_unsafe"]
            print(f"   {dom['domain']} n={dom['n_frames']}", flush=True)
            print(f"     负样本覆盖率(road0|line1): mean={dom['neg_coverage_road0_or_line1']['mean']}"
                  f" p50={dom['neg_coverage_road0_or_line1']['p50']}", flush=True)
            print(f"     误激活落点: 安全(road0+line1)={s['safe_road0_plus_line1']}"
                  f"  纯沥青={s['unsafe_bare_pavement']}  ignore={s['ignore']}", flush=True)
            for b, v in dom["activated_px_by_bucket"].items():
                print(f"       {b:16s} share={v['share']:.4f} bucket={v['bucket_coverage']:.4f}"
                      f" density={v['activation_density']:.4f}", flush=True)
        report["arms"][name] = {"ckpt": str(ckpt), "comma": comma}

    if args.json:
        out = Path(args.json)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[neg] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
