"""CN-Road-V1 / V2 / Stage 8 三方外部封存评测（预注册 §2 门禁）。

这是**外部**评测，不是训练内部 val：三个 checkpoint 都在同一批封存帧上
跑同一条推理路径，指标计算直接调用 ``eval_cross_domain.py`` 里已被
Stage 8 用过的四个套件函数，不复制任何指标逻辑。

评测集与训练集的关系（必须在这写清楚，否则"外部"两个字没有意义）：

* comma10k：``stage8_realfull/comma10k_holdout``（n=200）。Stage 8 建这份
  holdout 时已从训练镜像里剔除，V1/V2 的缓存都不含它。
* BDD100K：``stage8_realfull/bdd100k_seg`` 的 ``images/val`` + ``labels/val``
  （n=758）。V2 缓存只收了 ``train``（6576 张），``val`` 从未进过训练池。
  注意 V1 缓存的 ``bdd100k_seg/val`` 有 80 张、来自**另一个更小的根**，
  与这里的 758 张不是同一批文件——所以这个对比对 V1 并不算"见过"。
* RLMD：``real_datasets/rlmd`` 的 ``val``。这是内部验证集，**不是**封存集；
  三方都用它，因此它只用于"同一把尺子下的相对比较"，不作为门禁。
  RLMD 没有权利人许可文书，只做内部研究口径。

§2 门禁（相对 Stage 8）：
  线 IoU ≥ 0.47、夜间 ≥ 0.47、空线率 ≤ 0.05、
  BDD road ≥ 0.90、offroad_fp ≤ 2.0e-4。

用法::

    .venv\\Scripts\\python.exe scripts/eval_cn_road_v1v2.py \\
        --ckpt CN-Road-V1=data/road_perception_models/cn_road_v1_s43/best.pt \\
        --ckpt CN-Road-V2=data/road_perception_models/cn_road_v2_s43/best.pt \\
        --ckpt Stage-8=data/road_perception_models/stage8_realfull_s43/best.pt \\
        --json data/road_perception_eval/cn_road_v1v2_vs_stage8.json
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

import eval_cross_domain as E  # noqa: E402

# §2 门禁。数值是"相对 Stage 8"的绝对门槛，不是相对差。
GATES = {
    "line_iou_min": 0.47,
    "night_line_iou_min": 0.47,
    "empty_line_rate_max": 0.05,
    "bdd_road_iou_min": 0.90,
    "offroad_fp_max": 2.0e-4,
}


def _gate_row(res: dict) -> dict:
    """把一次套件结果摊平成门禁需要的几个数，并给出逐项判定。

    ``UNKNOWN`` 是独立取值，不等于 PASS：缺帧、缺目录、或分母为 0 时
    该门必须报 UNKNOWN，绝不能因为"没有测到"就当作通过。
    """
    comma = res.get("real_comma10k_val", {})
    bdd = res.get("real_bdd100k_val", {})
    rlmd = res.get("real_rlmd_val", {})

    n_comma = comma.get("n_frames", 0) or 0
    n_night = comma.get("n_night_frames", 0) or 0
    n_bdd = bdd.get("n_frames", 0) or 0

    def judge(value, limit, *, lower_bound: bool, n: int):
        if n <= 0 or value is None:
            return "UNKNOWN"
        ok = value >= limit if lower_bound else value <= limit
        return "PASS" if ok else "FAIL"

    line_iou = (comma.get("line") or {}).get("iou")
    night_iou = (comma.get("night_line") or {}).get("iou")
    bdd_road = bdd.get("iou")
    offroad = comma.get("offroad_line_fp_rate")
    empty_rate = comma.get("empty_line_rate")
    n_gt_line = comma.get("n_gt_line_frames", 0) or 0

    return {
        "comma_line_iou": line_iou,
        "comma_line_iou_gate": judge(line_iou, GATES["line_iou_min"],
                                     lower_bound=True, n=n_comma),
        "comma_night_line_iou": night_iou,
        "comma_night_line_iou_gate": judge(night_iou, GATES["night_line_iou_min"],
                                           lower_bound=True, n=n_night),
        "empty_line_rate": empty_rate,
        "empty_line_rate_gate": judge(empty_rate, GATES["empty_line_rate_max"],
                                      lower_bound=False, n=n_gt_line),
        "n_gt_line_frames": n_gt_line,
        "bdd_road_iou": bdd_road,
        "bdd_road_iou_gate": judge(bdd_road, GATES["bdd_road_iou_min"],
                                   lower_bound=True, n=n_bdd),
        "offroad_line_fp_rate": offroad,
        "offroad_fp_gate": judge(offroad, GATES["offroad_fp_max"],
                                 lower_bound=False, n=n_comma),
        # empty_line_rate 的口径：真值有标线的 comma 帧里，预测全空的帧占比。
        "n_comma_frames": n_comma,
        "n_comma_night_frames": n_night,
        "n_bdd_frames": n_bdd,
        "rlmd_val_iou": rlmd.get("iou"),
        "rlmd_val_n_frames": rlmd.get("n_frames"),
        "rlmd_scope": "internal val, not a sealed holdout",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", action="append", default=[], metavar="NAME=PATH",
                    help="可重复。例：CN-Road-V2=data/road_perception_models/cn_road_v2_s43/best.pt")
    ap.add_argument("--real-root", default=str(ROOT / "data" / "real_datasets"))
    ap.add_argument("--holdout-root",
                    default=str(ROOT / "data" / "real_datasets" / "stage8_realfull"),
                    help="comma10k_holdout 与 bdd100k_seg(val) 所在的 Stage 8 镜像")
    ap.add_argument("--eval-long-side", type=int, default=768,
                    help="与 Stage 8 评测一致的分辨率")
    ap.add_argument("--symbol-saturation-frac", type=float, default=None,
                    help="覆盖 C5-Rev 熔断线（默认取 contracts 里的值）。"
                         "用于对比不同阈值对域内符号召回的影响")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    if not args.ckpt:
        ap.error("至少给一个 --ckpt NAME=PATH")

    arms: list[tuple[str, Path]] = []
    for spec in args.ckpt:
        if "=" not in spec:
            ap.error(f"--ckpt 格式应为 NAME=PATH，收到 {spec!r}")
        name, _, path = spec.partition("=")
        p = Path(path)
        if not p.is_absolute():
            p = ROOT / p
        if not p.is_file():
            ap.error(f"{name}: checkpoint 不存在 {p}")
        arms.append((name.strip(), p))

    real_root = Path(args.real_root)
    holdout_root = Path(args.holdout_root)
    comma_holdout = holdout_root / "comma10k_holdout"
    bdd_val = holdout_root / "bdd100k_seg"
    rlmd_root = real_root / "rlmd"

    for label, p in (("comma10k_holdout", comma_holdout), ("bdd100k_seg", bdd_val),
                     ("rlmd", rlmd_root)):
        if not p.is_dir():
            ap.error(f"评测集缺失 {label}: {p}")

    report: dict = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gates": GATES,
        "eval_long_side": args.eval_long_side,
        "datasets": {
            "comma10k": str(comma_holdout),
            "bdd100k_seg_val": str(bdd_val / "images" / "val"),
            "rlmd_val": str(rlmd_root / "images" / "val"),
        },
        "arms": {},
    }

    for name, ckpt in arms:
        t0 = time.time()
        print(f"[eval] {name}: {ckpt}", flush=True)
        runner = E._CQRunner(
            ckpt, use_tta=False, infer_long_side=args.eval_long_side,
            symbol_saturation_frac=args.symbol_saturation_frac,
        )
        res = {
            # comma 套件读 <root>/images/val，holdout 目录正好是这个布局。
            "real_comma10k_val": E.eval_comma10k_suite(runner, comma_holdout),
            "real_bdd100k_val": E.eval_bdd100k_suite(runner, bdd_val),
            "real_rlmd_val": E.eval_rlmd_suite(runner, rlmd_root, arbitrary_view=False),
        }
        row = _gate_row(res)
        row["eval_sec"] = round(time.time() - t0, 1)
        row["ckpt"] = str(ckpt)
        row["suite_raw"] = res
        report["arms"][name] = row
        print(
            f"[eval]   line={row['comma_line_iou']} ({row['comma_line_iou_gate']}) "
            f"night={row['comma_night_line_iou']} ({row['comma_night_line_iou_gate']}) "
            f"empty_line={row['empty_line_rate']} ({row['empty_line_rate_gate']}, "
            f"{row['n_gt_line_frames']} 帧) "
            f"bdd_road={row['bdd_road_iou']} ({row['bdd_road_iou_gate']}) "
            f"offroad_fp={row['offroad_line_fp_rate']} ({row['offroad_fp_gate']}) "
            f"rlmd={row['rlmd_val_iou']} [{row['eval_sec']}s]",
            flush=True,
        )

    if args.json:
        out = Path(args.json)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[eval] wrote {out}", flush=True)

    print("[eval] 门禁汇总（PASS/FAIL/UNKNOWN）: line night empty_line bdd_road offroad_fp")
    for name, row in report["arms"].items():
        flags = [row["comma_line_iou_gate"], row["comma_night_line_iou_gate"],
                 row["empty_line_rate_gate"], row["bdd_road_iou_gate"],
                 row["offroad_fp_gate"]]
        print(f"  {name:16s} {' '.join(f'{f:7s}' for f in flags)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
