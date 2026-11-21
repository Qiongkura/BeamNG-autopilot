"""三向终极闭环验证：1) 3-Seed 师生蒸馏统计显著性 2) 静默单帧时延硬门 3) BeamNG 1,685帧实车配对与拓扑回放。

直接回答三项工程与学术核心问题：
1. **统计显著性（Direction C）**：评测 ``CQ-Fast-KD (s42, s43, s44)`` 三个独立随机种子在六大冻结基准上的 ``mean ± std``；
2. **实时性硬门（Direction B, AGENTS.md 纪律 11）**：在无并发静默环境下对 ``536x403`` 车载帧与 ``960x540`` 真实帧独立重复测量 3 轮，取最小轮次的 ``p50 / p95 ms``；
3. **BeamNG FSD 控制链可用率（Direction B & paper.md Open Problem #2）**：
   将试车场 5 组条件（``dawn_clear / dawn_fog / dawn_rain / noon_clear / noon_rain``，共 1,685 帧带真实位姿与相机标定的 Tech 实采帧）送入完整的生产级 ``detect_lines -> pair_lane_markings -> lane_frame_usable -> LaneTopologyHead`` 链路（下游配对与安全宽度门 100% 冻结不改），量化对比 ``Legacy SegUNet``、``CQ-Joint`` 与 ``CQ-Fast-KD`` 的可用感知车道率、双侧实测率与车道宽度几何精度。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beamng_autopilot.config import EGO_ORIGIN_GROUND_GAP_M
from beamng_autopilot.lane import lane_frame_usable, pair_lane_markings
from beamng_autopilot.vision.heads.semantic import SemanticHead
from beamng_autopilot.vision.heads.topology import LaneTopologyHead
from beamng_autopilot.vision.hydra import FrameContext
from beamng_autopilot.vision.lanes import painted_line_lane_center
from beamng_autopilot.vision.segmentation import Segmenter
from road_perception import CQRoadSemanticHead, RoadRecognizer
from scripts.eval_cross_domain import (
    _CQRunner,
    eval_bdd100k_suite,
    eval_beamng_foldc_suite,
    eval_comma10k_suite,
    eval_proving_conditions_suite,
    eval_rlmd_suite,
)


def measure_clean_latency_3repeats(
    label: str, fn, sample_rgb: np.ndarray, n_iters: int = 45
) -> dict:
    """严格按 AGENTS.md 纪律 11：静默单任务环境重复 3 轮，报告每轮 p50/p95 并取最小 p95 作模型固有延迟。"""
    for _ in range(5):
        fn(sample_rgb)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    rounds: list[dict] = []
    for r in range(3):
        dts: list[float] = []
        for _ in range(n_iters):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn(sample_rgb)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dts.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(dts, dtype=np.float64)
        rounds.append({
            "repeat": r + 1,
            "mean_ms": round(float(arr.mean()), 2),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
        })
    best_round = min(rounds, key=lambda d: d["p95_ms"])
    print(
        f"[latency] {label} ({sample_rgb.shape[1]}x{sample_rgb.shape[0]}): "
        f"clean p50={best_round['p50_ms']:.2f}ms, p95={best_round['p95_ms']:.2f}ms "
        f"({round(1000.0 / max(0.1, best_round['p50_ms']), 1)} FPS)",
        flush=True,
    )
    return {
        "resolution": f"{sample_rgb.shape[1]}x{sample_rgb.shape[0]}",
        "best_clean": best_round,
        "timing_repeats": rounds,
    }


def eval_closed_loop_pairing_replay(head, cond_dir: Path) -> dict:
    """在 1,685 帧带真实位姿/相机的 Tech 条件序列上回放完整 FSD 放置与车道保持链路：
    1) raw_spawn: 未对齐初始生成位姿（ego 位于黄线左侧 0.43m 车道外）直接配对；
    2) plc_unlock: fsd_drive._place_ego 调用 painted_line_lane_center 解算感知入道目标（解除放置死锁）；
    3) post_plc_usable: 在感知解算出的入道位姿上运行 pair_lane_markings + lane_frame_usable + LaneTopologyHead。
    """
    topo_head = LaneTopologyHead()
    frame_dirs = sorted(cond_dir.glob("gridmap_*.frames"))
    per_cond: dict[str, dict] = {}
    tot_frames = tot_nonempty = tot_raw_usable = tot_plc_unlock = tot_placed_usable = tot_two_sided = 0
    all_widths: list[float] = []

    for fd in frame_dirs:
        cname = fd.name[: -len(".frames")]
        npzs = sorted(fd.glob("frame_*.npz"))
        if not npzs:
            continue
        head.reset()
        c_nonempty = c_raw_usable = c_plc_unlock = c_placed_usable = c_two_sided = 0
        c_widths: list[float] = []
        c_crossable_left = 0

        for seq_i, fp in enumerate(npzs, start=1):
            with np.load(fp, allow_pickle=True) as z:
                rgb = np.asarray(z["frame"], dtype=np.uint8)
                pos = np.asarray(z["pos"], dtype=float)
                heading = float(z["heading"])
                cam = z["cam"].item() if z["cam"].shape == (1,) or z["cam"].ndim == 0 else z["cam"][0]
                ts = float(z["t"])
            gz = float(pos[2]) - float(EGO_ORIGIN_GROUND_GAP_M)
            ctx = FrameContext(
                frame_rgb=rgb,
                cam=cam,
                pos=pos,
                heading=heading,
                ground_z=gz,
                role="front_main",
                timestamp=ts,
                seq=seq_i,
            )
            sem_out = head.run(ctx)
            marks = sem_out.meta.get("markings") or []
            if len(marks) > 0:
                c_nonempty += 1

            lf_raw = pair_lane_markings(marks, pos, heading)
            if lf_raw is not None and lf_raw.paired and lane_frame_usable(lf_raw):
                c_raw_usable += 1

            plc = painted_line_lane_center(
                sem_out, cam, pos, heading, ground_z=gz, marks=marks, rgb=rgb
            )
            if plc is not None:
                c_plc_unlock += 1
                ego_placed = np.array([float(plc[0]), float(plc[1]), float(pos[2])], dtype=float)
            else:
                ego_placed = pos

            lf = pair_lane_markings(marks, ego_placed, heading)
            if lf is not None and lf.paired:
                c_widths.append(float(lf.width))
                all_widths.append(float(lf.width))
                if lf.two_sided_measured:
                    c_two_sided += 1
                if lane_frame_usable(lf):
                    c_placed_usable += 1
                t_out = topo_head.run(ctx, sensor_lane=lf)
                if bool(t_out.meta.get("change_left")):
                    c_crossable_left += 1

        n = len(npzs)
        tot_frames += n
        tot_nonempty += c_nonempty
        tot_raw_usable += c_raw_usable
        tot_plc_unlock += c_plc_unlock
        tot_placed_usable += c_placed_usable
        tot_two_sided += c_two_sided
        per_cond[cname] = {
            "n_frames": n,
            "markings_present_rate": round(c_nonempty / n, 4),
            "raw_spawn_usable_rate": round(c_raw_usable / n, 4),
            "plc_placement_unlock_rate": round(c_plc_unlock / n, 4),
            "post_placement_usable_lane_rate": round(c_placed_usable / n, 4),
            "two_sided_measured_rate": round(c_two_sided / n, 4),
            "mean_width_m": round(float(np.mean(c_widths)), 3) if c_widths else None,
            "std_width_m": round(float(np.std(c_widths)), 3) if c_widths else None,
            "left_dashed_crossable_frames": c_crossable_left,
        }

    return {
        "total_frames": tot_frames,
        "overall_markings_present_rate": round(tot_nonempty / max(1, tot_frames), 4),
        "overall_raw_spawn_usable_rate": round(tot_raw_usable / max(1, tot_frames), 4),
        "overall_plc_placement_unlock_rate": round(tot_plc_unlock / max(1, tot_frames), 4),
        "overall_usable_lane_rate": round(tot_placed_usable / max(1, tot_frames), 4),
        "overall_two_sided_rate": round(tot_two_sided / max(1, tot_frames), 4),
        "overall_width_mean_m": round(float(np.mean(all_widths)), 3) if all_widths else None,
        "overall_width_std_m": round(float(np.std(all_widths)), 3) if all_widths else None,
        "by_condition": per_cond,
    }


def _mean_std_summary(seed_dicts: list[dict]) -> dict:
    keys = [
        ("rlmd_iou", lambda d: d["real_rlmd_val"]["iou"]),
        ("arb_view_iou", lambda d: d["real_arbitrary_view"]["iou"]),
        ("comma_night_line_iou", lambda d: d["real_comma10k_val"]["night_line"]["iou"]),
        ("comma_offroad_fp", lambda d: d["real_comma10k_val"]["offroad_line_fp_rate"]),
        ("bdd_road_iou", lambda d: d["real_bdd100k_val"]["iou"]),
        ("sim_foldC_line_iou", lambda d: d["sim_foldC_holdout"]["all_50_dirs_line"]["iou"]),
        ("sim_white_collapse_rate", lambda d: d["sim_foldC_holdout"]["white_collapse_rate"]),
    ]
    out = {}
    for name, getter in keys:
        vals = np.asarray([float(getter(d)) for d in seed_dicts], dtype=np.float64)
        out[name] = {
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std(ddof=1 if len(vals) > 1 else 0)), 4),
            "per_seed": [round(float(v), 4) for v in vals],
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-root", default=str(ROOT / "data" / "road_perception_models"))
    ap.add_argument("--real-root", default=str(ROOT / "data" / "real_datasets"))
    ap.add_argument("--folds-json", default=r"I:\projects\tmp_stage3p\out_final71_groups.json")
    ap.add_argument("--legacy-ckpt", default=str(ROOT / "logs" / "m5_seg" / "seg_model_v28_sslC" / "best.pt"))
    ap.add_argument("--cond-dir", default=str(ROOT / "logs" / "m5_seg" / "proving_conditions_recheck_final_20261112"))
    ap.add_argument("--skip-3seed-pixel", action="store_true", help="复用已有 3-seed 像素统计，仅重跑静默时延与闭环配对回放")
    ap.add_argument("--out", default=str(ROOT / "data" / "road_perception_eval" / "multiseed_and_pairing_report.json"))
    args = ap.parse_args()

    mroot = Path(args.models_root)
    real_root = Path(args.real_root)
    folds_json = Path(args.folds_json)
    cond_dir = Path(args.cond_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prev = json.loads(out_path.read_text(encoding="utf-8")) if (args.skip_3seed_pixel and out_path.is_file()) else {}
    report: dict = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "fast_kd_seeds": prev.get("fast_kd_seeds", {}),
        "fast_kd_3seed_aggregate": prev.get("fast_kd_3seed_aggregate", {}),
        "latency": {},
        "beamng_pairing": {},
    }

    # 1. 评测 3 个独立种子的 CQ-Fast-KD 学生模型 (s42, s43, s44)
    seed_results: list[dict] = []
    for seed in (42, 43, 44):
        if args.skip_3seed_pixel and f"s{seed}" in report["fast_kd_seeds"]:
            continue
        ck = mroot / f"cq_fast_s{seed}" / "best.pt"
        if not ck.is_file():
            continue
        print(f"[eval-3seed] 评测 CQ-Fast-KD (seed={seed}) ...", flush=True)
        runner = _CQRunner(ck, use_tta=False, infer_long_side=512)
        res = {
            "seed": seed,
            "real_rlmd_val": eval_rlmd_suite(runner, real_root / "rlmd", arbitrary_view=False),
            "real_arbitrary_view": eval_rlmd_suite(runner, real_root / "rlmd", arbitrary_view=True),
            "real_comma10k_val": eval_comma10k_suite(runner, real_root / "comma10k"),
            "real_bdd100k_val": eval_bdd100k_suite(runner, real_root / "bdd100k_seg"),
            "sim_foldC_holdout": eval_beamng_foldc_suite(runner, folds_json),
            "sim_proving_conditions": eval_proving_conditions_suite(runner, cond_dir),
        }
        report["fast_kd_seeds"][f"s{seed}"] = res
        seed_results.append(res)
        print(
            f"[eval-3seed]   s{seed}: RLMD={res['real_rlmd_val']['iou']:.4f} "
            f"| NightLine={res['real_comma10k_val']['night_line']['iou']:.4f} "
            f"| BDD_Road={res['real_bdd100k_val']['iou']:.4f} "
            f"| SimC_Line={res['sim_foldC_holdout']['all_50_dirs_line']['iou']:.4f}",
            flush=True,
        )
    if seed_results:
        report["fast_kd_3seed_aggregate"] = _mean_std_summary(seed_results)

    # 2. 静默 3 轮重复时延对比（AGENTS.md 纪律 11）
    sim_sample = np.full((403, 536, 3), 110, dtype=np.uint8)
    real_sample = np.full((540, 960, 3), 110, dtype=np.uint8)
    leg_p = Path(args.legacy_ckpt)
    if leg_p.is_file():
        leg_seg = Segmenter(model_path=leg_p)
        report["latency"]["Legacy_SegUNet_536x403"] = measure_clean_latency_3repeats(
            "Legacy_SegUNet", leg_seg.predict, sim_sample
        )
    joint_ck = mroot / "cq_joint" / "best.pt"
    if joint_ck.is_file():
        rec_j = RoadRecognizer(checkpoint_path=joint_ck)
        report["latency"]["CQ_Joint_SegFormerB2_536x403"] = measure_clean_latency_3repeats(
            "CQ_Joint_SegFormerB2_Sim", rec_j.recognize, sim_sample
        )
        report["latency"]["CQ_Joint_SegFormerB2_960x540"] = measure_clean_latency_3repeats(
            "CQ_Joint_SegFormerB2_Real", rec_j.recognize, real_sample
        )
    fast_ck = mroot / "cq_fast_s42" / "best.pt"
    if fast_ck.is_file():
        rec_f = RoadRecognizer(checkpoint_path=fast_ck)
        report["latency"]["CQ_Fast_KD_ResNet18_536x403"] = measure_clean_latency_3repeats(
            "CQ_Fast_KD_Sim", rec_f.recognize, sim_sample
        )
        report["latency"]["CQ_Fast_KD_ResNet18_960x540"] = measure_clean_latency_3repeats(
            "CQ_Fast_KD_Real", rec_f.recognize, real_sample
        )

    # 3. 1,685 帧 BeamNG.tech 实车条件序列完整配对与拓扑回放对照
    if cond_dir.is_dir():
        if leg_p.is_file():
            print("[pairing] 回放 Legacy SemanticHead (SegUNet v28_sslC) ...", flush=True)
            leg_head = SemanticHead(segmenter=Segmenter(model_path=leg_p), enable_evidence=False)
            r_leg = eval_closed_loop_pairing_replay(leg_head, cond_dir)
            report["beamng_pairing"]["Legacy_SegUNet"] = r_leg
            print(
                f"[pairing]   Legacy: plc_unlock={r_leg['overall_plc_placement_unlock_rate']:.4f} "
                f"| post_plc_usable={r_leg['overall_usable_lane_rate']:.4f}",
                flush=True,
            )
        if joint_ck.is_file():
            print("[pairing] 回放 CQRoadSemanticHead (CQ-Joint SegFormer-B2) ...", flush=True)
            j_head = CQRoadSemanticHead(checkpoint_path=joint_ck)
            r_j = eval_closed_loop_pairing_replay(j_head, cond_dir)
            report["beamng_pairing"]["CQ_Joint_SegFormerB2"] = r_j
            print(
                f"[pairing]   CQ-Joint: plc_unlock={r_j['overall_plc_placement_unlock_rate']:.4f} "
                f"| post_plc_usable={r_j['overall_usable_lane_rate']:.4f}",
                flush=True,
            )
        if fast_ck.is_file():
            print("[pairing] 回放 CQRoadSemanticHead (CQ-Fast-KD Real-Time) ...", flush=True)
            f_head = CQRoadSemanticHead(checkpoint_path=fast_ck)
            r_f = eval_closed_loop_pairing_replay(f_head, cond_dir)
            report["beamng_pairing"]["CQ_Fast_KD_ResNet18"] = r_f
            print(
                f"[pairing]   CQ-Fast-KD: plc_unlock={r_f['overall_plc_placement_unlock_rate']:.4f} "
                f"| post_plc_usable={r_f['overall_usable_lane_rate']:.4f}",
                flush=True,
            )

    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] 三向实验验证报告已保存 -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
