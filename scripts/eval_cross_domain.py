"""预注册跨域全量评测矩阵与学术对比图生成器（BeamNG + 真实任意道路照片）。

在同一套冻结留出集上对比：
1. ``Legacy-SegUNet (v28_sslC)``（生产后处理 & raw argmax 双口径）
2. ``CQ-SimOnly``（仅 BeamNG C 折训练）
3. ``CQ-RealOnly``（仅 RLMD + BDD100K 训练）
4. ``CQ-Joint``（通道资格屏蔽虚实联合训练）及 ``CQ-Joint+TTA``

五大评测基准：
* Suite 1: ``Real-RLMD-Val`` (n=100 1080p 真实道路标线集) -> 标线 IoU/P/R + 6 子类 IoU
* Suite 2: ``Real-ArbitraryView`` (n=100 任意倾角 ±18° + 竖屏 9:16 压力测试) -> 视角鲁棒性
* Suite 3: ``Real-BDD100K-Val`` (n=80 真实街景) -> 铺装路面 IoU + 路缘人行道 IoU
* Suite 4: ``Sim-FoldC-Holdout`` (50 目录 / 150 帧，严格同时报告全 50 目录与剔除无路面的有路面子集，并统计 West 白线塌陷率)
* Suite 5: ``Sim-Conditions`` (试车场黎明/雨/雾 5 组实采条件帧) -> 标线非空检出率与有效实例恢复率
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beamng_autopilot.vision.segmentation import Segmenter
from road_perception import (
    IGNORE_INDEX,
    N_SUBCLASSES,
    RoadPerceptionConfig,
    RoadRecognizer,
    SUBCLASS_NAMES,
    render_perception_overlay,
)
from road_perception.datasets import (
    SUB_SOLID_WHITE,
    decode_bdd100k_train_id,
    decode_comma10k_mask_rgb,
    decode_rlmd_mask_rgb,
    derive_beamng_subclass,
    is_beamng_no_road_dir,
)


class _LegacyRunner:
    def __init__(self, ckpt_path: Path, raw_mode: bool = False):
        self.seg = Segmenter(model_path=ckpt_path)
        self.raw_mode = bool(raw_mode)

    def predict_masks(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.raw_mode:
            logits = self.seg._infer_logits(rgb)
            road, line = self.seg._argmax_masks(logits, rgb)
        else:
            road, line = self.seg.predict(rgb)
        curb = np.zeros_like(road, dtype=bool)
        sub = np.where(line, 1, 0).astype(np.uint8)
        return road, curb, line, sub


class _CQRunner:
    def __init__(self, ckpt_path: Path, use_tta: bool = False, infer_long_side: int = 768,
                 symbol_saturation_frac: float | None = None):
        cfg_kw: dict = {}
        if symbol_saturation_frac is not None:
            # 复测用：把熔断线从默认值覆盖掉，其余配置一字不动。
            cfg_kw["symbol_saturation_frac"] = float(symbol_saturation_frac)
        cfg = RoadPerceptionConfig(
            infer_long_side=infer_long_side,
            use_tta_flip=use_tta,
            use_half=True,
            **cfg_kw,
        )
        self.rec = RoadRecognizer(checkpoint_path=ckpt_path, config=cfg)

    def predict_masks(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        out = self.rec.recognize(rgb)
        return out.road_mask, out.curb_mask, out.line_mask, out.subclass_map


def _prf_iou(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    return {
        "iou": round(float(iou), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
    }


def eval_rlmd_suite(runner, rlmd_root: Path, *, arbitrary_view: bool = False) -> dict:
    img_dir = rlmd_root / "images" / "val"
    lab_dir = rlmd_root / "labels" / "val"
    stems = sorted({p.stem for p in img_dir.glob("*.*")} & {p.stem for p in lab_dir.glob("*.png")})
    imgs_map = {p.stem: p for p in img_dir.glob("*.*")}

    tp = fp = fn = 0
    sub_inter = np.zeros(N_SUBCLASSES, dtype=np.int64)
    sub_union = np.zeros(N_SUBCLASSES, dtype=np.int64)
    rng = np.random.default_rng(20261118)

    for idx, stem in enumerate(stems):
        rgb = cv2.cvtColor(cv2.imread(str(imgs_map[stem])), cv2.COLOR_BGR2RGB)
        lab_rgb = cv2.cvtColor(cv2.imread(str(lab_dir / f"{stem}.png")), cv2.COLOR_BGR2RGB)
        # 统一在 540x960 评估以兼顾 1080p 细线保真与公平吞吐
        rgb = cv2.resize(rgb, (960, 540), interpolation=cv2.INTER_AREA)
        lab_rgb = cv2.resize(lab_rgb, (960, 540), interpolation=cv2.INTER_NEAREST)
        gt_line, gt_sub = decode_rlmd_mask_rgb(lab_rgb)
        valid = np.ones(gt_line.shape, dtype=bool)

        if arbitrary_view:
            # 交替施加 ±18° 大滚转斜拍与 9:16 手机竖屏裁剪，严格检验非车载视角泛化
            h, w = rgb.shape[:2]
            if idx % 2 == 0:
                ang = float(rng.choice([-18.0, -14.0, 14.0, 18.0]))
                mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.05)
                rgb = cv2.warpAffine(rgb, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
                gt_line = cv2.warpAffine(gt_line, mat, (w, h), flags=cv2.INTER_NEAREST, borderValue=IGNORE_INDEX)
                gt_sub = cv2.warpAffine(gt_sub, mat, (w, h), flags=cv2.INTER_NEAREST, borderValue=IGNORE_INDEX)
                valid = gt_line != IGNORE_INDEX
            else:
                pw = int(round(h * 9.0 / 16.0))
                x0 = (w - pw) // 2
                rgb = rgb[:, x0:x0 + pw]
                gt_line = gt_line[:, x0:x0 + pw]
                gt_sub = gt_sub[:, x0:x0 + pw]
                valid = np.ones(gt_line.shape, dtype=bool)

        _r, _c, p_line, p_sub = runner.predict_masks(rgb)
        gl = (gt_line == 1) & valid
        pl = p_line & valid
        tp += int(np.logical_and(pl, gl).sum())
        fp += int(np.logical_and(pl, ~gl).sum())
        fn += int(np.logical_and(~pl, gl).sum())

        for cid in range(1, N_SUBCLASSES):
            gs = (gt_sub == cid) & valid
            ps = (p_sub == cid) & valid
            sub_inter[cid] += int(np.logical_and(ps, gs).sum())
            sub_union[cid] += int(np.logical_or(ps, gs).sum())

    res = _prf_iou(tp, fp, fn)
    per_sub = {}
    for cid in range(1, N_SUBCLASSES):
        if sub_union[cid] > 0:
            per_sub[SUBCLASS_NAMES[cid]] = round(float(sub_inter[cid] / sub_union[cid]), 4)
    res["subclass_iou"] = per_sub
    res["subclass_macro_iou"] = round(float(np.mean(list(per_sub.values()))), 4) if per_sub else 0.0
    res["n_frames"] = len(stems)
    return res


def eval_bdd100k_suite(runner, bdd_root: Path) -> dict:
    img_dir = bdd_root / "images" / "val"
    lab_dir = bdd_root / "labels" / "val"
    imgs = {p.stem: p for p in sorted(img_dir.glob("*.jpg"))}
    labs = {p.stem[: -len("_train_id")]: p for p in sorted(lab_dir.glob("*_train_id.png"))}
    stems = sorted(set(imgs) & set(labs))

    r_tp = r_fp = r_fn = 0
    c_inter = c_union = 0
    # 尺寸不符的配对隔离而不是崩掉：BDD100K 里有极少数竖图配横标注
    # （2026-11-21 在 stage8_realfull/val 上量到 2/760）。以前这里直接
    # 广播失败、整个套件抛异常，等于一条坏样本让全部评测无法落盘。
    # 跳过并记录，让"测了多少帧"可核对。
    quarantined: list[str] = []
    for stem in stems:
        rgb = cv2.cvtColor(cv2.imread(str(imgs[stem])), cv2.COLOR_BGR2RGB)
        tid = cv2.imread(str(labs[stem]), cv2.IMREAD_UNCHANGED)
        if tid.ndim == 3:
            tid = tid[:, :, 0]
        if tid.shape != rgb.shape[:2]:
            quarantined.append(stem)
            continue
        gt = decode_bdd100k_train_id(tid)
        valid = gt != IGNORE_INDEX

        p_road, p_curb, _pl, _ps = runner.predict_masks(rgb)
        gr = (gt == 1) & valid
        pr = p_road & valid
        r_tp += int(np.logical_and(pr, gr).sum())
        r_fp += int(np.logical_and(pr, ~gr).sum())
        r_fn += int(np.logical_and(~pr, gr).sum())

        gc = (gt == 2) & valid
        pc = p_curb & valid
        c_inter += int(np.logical_and(pc, gc).sum())
        c_union += int(np.logical_or(pc, gc).sum())

    res = _prf_iou(r_tp, r_fp, r_fn)
    res["curb_iou"] = round(float(c_inter / c_union), 4) if c_union > 0 else 0.0
    res["n_frames"] = len(stems) - len(quarantined)
    res["n_pairs_found"] = len(stems)
    res["n_quarantined_shape_mismatch"] = len(quarantined)
    res["quarantined_stems"] = quarantined[:50]
    return res


def eval_comma10k_suite(runner, comma_root: Path) -> dict:
    """评测真实全景道路+夜间眩光+路外虚警基准（Comma10K Val, 含约 50% 夜间街景）。"""
    img_dir = comma_root / "images" / "val"
    lab_dir = comma_root / "labels" / "val"
    if not img_dir.is_dir() or not lab_dir.is_dir():
        return {"status": "UNKNOWN_MISSING_DIR"}

    stems = sorted({p.stem for p in img_dir.glob("*.png")} & {p.stem for p in lab_dir.glob("*.png")})
    r_tp = r_fp = r_fn = 0
    l_tp = l_fp = l_fn = 0
    nl_tp = nl_fp = nl_fn = 0
    nr_tp = nr_fp = nr_fn = 0
    offroad_bg_px = 0
    offroad_fp_px = 0
    n_night = 0
    # 空线率（预注册 §2 门禁）：只看**真值确实有标线**的帧——真值本身空白的帧
    # 预测为空是正确行为，算进去会把门禁稀释成"有多少帧没标线"。
    n_gt_line_frames = 0
    n_empty_line_frames = 0

    for stem in stems:
        rgb = cv2.cvtColor(cv2.imread(str(img_dir / f"{stem}.png")), cv2.COLOR_BGR2RGB)
        mrgb = cv2.cvtColor(cv2.imread(str(lab_dir / f"{stem}.png")), cv2.COLOR_BGR2RGB)
        gt_road, gt_line, _gt_sub = decode_comma10k_mask_rgb(rgb, mrgb)

        is_night = any(f"--{h:02d}-" in stem for h in (18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6))
        if is_night:
            n_night += 1

        p_road, _pc, p_line, _ps = runner.predict_masks(rgb)
        v_r = gt_road != IGNORE_INDEX
        gr = (gt_road == 1) & v_r
        pr = p_road & v_r
        rtp, rfp, rfn = (
            int(np.logical_and(pr, gr).sum()),
            int(np.logical_and(pr, ~gr).sum()),
            int(np.logical_and(~pr, gr).sum()),
        )
        r_tp += rtp
        r_fp += rfp
        r_fn += rfn

        v_l = gt_line != IGNORE_INDEX
        gl = (gt_line == 1) & v_l
        pl = p_line & v_l
        ltp, lfp, lfn = (
            int(np.logical_and(pl, gl).sum()),
            int(np.logical_and(pl, ~gl).sum()),
            int(np.logical_and(~pl, gl).sum()),
        )
        l_tp += ltp
        l_fp += lfp
        l_fn += lfn

        # 空线率：真值有标线的帧里，预测一个标线像素都没有的占比。
        if int(gl.sum()) > 0:
            n_gt_line_frames += 1
            if int(pl.sum()) == 0:
                n_empty_line_frames += 1

        # 统计路外背景（树木/建筑/灯杆/车头遮挡 gt_road==0）上的标线假阳性率
        offroad_bg = (gt_road == 0) & v_r & v_l
        offroad_bg_px += int(offroad_bg.sum())
        offroad_fp_px += int(np.logical_and(p_line, offroad_bg).sum())

        if is_night:
            nr_tp += rtp
            nr_fp += rfp
            nr_fn += rfn
            nl_tp += ltp
            nl_fp += lfp
            nl_fn += lfn

    return {
        "n_frames": len(stems),
        "n_night_frames": n_night,
        "road": _prf_iou(r_tp, r_fp, r_fn),
        "line": _prf_iou(l_tp, l_fp, l_fn),
        "night_road": _prf_iou(nr_tp, nr_fp, nr_fn),
        "night_line": _prf_iou(nl_tp, nl_fp, nl_fn),
        "offroad_line_fp_rate": round(float(offroad_fp_px / max(1, offroad_bg_px)), 6),
        "n_gt_line_frames": n_gt_line_frames,
        "n_empty_line_frames": n_empty_line_frames,
        "empty_line_rate": (
            round(float(n_empty_line_frames / n_gt_line_frames), 6)
            if n_gt_line_frames > 0 else None
        ),
    }


def eval_beamng_foldc_suite(runner, folds_json: Path) -> dict:
    blob = json.loads(folds_json.read_text(encoding="utf-8"))
    hold_groups = blob["folds"]["C"]["hold"]
    hold_dirs: list[Path] = []
    for g in hold_groups:
        for rel in blob["groups"][g]:
            p = ROOT / rel
            if p.is_dir():
                hold_dirs.append(p)

    all_tp = all_fp = all_fn = 0
    paved_tp = paved_fp = paved_fn = 0
    road_tp = road_fp = road_fn = 0
    white_dirs_total = 0
    white_dirs_collapsed = 0
    white_tp = white_fp = white_fn = 0
    n_frames_all = 0
    n_frames_paved = 0

    for d in hold_dirs:
        no_road = is_beamng_no_road_dir(d)
        frames = sorted(glob.glob(str(d / "frame_*.npz")))
        dir_white_gt = 0
        dir_white_hit = 0
        for fp in frames:
            with np.load(fp, allow_pickle=False) as z:
                rgb = np.asarray(z["colour"] if "colour" in z.files else z["rgb"], dtype=np.uint8)
                lab = np.asarray(z["label"], dtype=np.uint8)
            valid = lab != IGNORE_INDEX
            gl = (lab == 2) & valid
            p_road, _pc, p_line, _ps = runner.predict_masks(rgb)
            pl = p_line & valid

            tpi = int(np.logical_and(pl, gl).sum())
            fpi = int(np.logical_and(pl, ~gl).sum())
            fni = int(np.logical_and(~pl, gl).sum())
            all_tp += tpi
            all_fp += fpi
            all_fn += fni
            n_frames_all += 1

            if not no_road:
                paved_tp += tpi
                paved_fp += fpi
                paved_fn += fni
                n_frames_paved += 1
                gr = ((lab == 1) | (lab == 2)) & valid
                pr = p_road & valid
                road_tp += int(np.logical_and(pr, gr).sum())
                road_fp += int(np.logical_and(pr, ~gr).sum())
                road_fn += int(np.logical_and(~pr, gr).sum())

            sub_gt = derive_beamng_subclass(rgb, lab)
            gw = (sub_gt == SUB_SOLID_WHITE) & valid
            w_cnt = int(gw.sum())
            if w_cnt > 0:
                dir_white_gt += w_cnt
                dir_white_hit += int(np.logical_and(pl, gw).sum())
                white_tp += int(np.logical_and(pl, gw).sum())
                white_fp += int(np.logical_and(pl, ~gl).sum())
                white_fn += int(np.logical_and(~pl, gw).sum())

        if dir_white_gt >= 60:
            white_dirs_total += 1
            if (dir_white_hit / float(dir_white_gt)) < 0.05:
                white_dirs_collapsed += 1

    return {
        "all_50_dirs_line": {**_prf_iou(all_tp, all_fp, all_fn), "n_frames": n_frames_all},
        "paved_only_dirs_line": {**_prf_iou(paved_tp, paved_fp, paved_fn), "n_frames": n_frames_paved},
        "paved_only_dirs_road": _prf_iou(road_tp, road_fp, road_fn),
        "white_line_recall": round(float(white_tp / max(1, white_tp + white_fn)), 4),
        "white_dirs_total": white_dirs_total,
        "white_dirs_collapsed": white_dirs_collapsed,
        "white_collapse_rate": round(float(white_dirs_collapsed / max(1, white_dirs_total)), 4),
    }


def eval_proving_conditions_suite(runner, cond_dir: Path) -> dict:
    if not cond_dir.is_dir():
        return {"status": "UNKNOWN_MISSING_DIR"}
    frame_dirs = sorted(cond_dir.glob("gridmap_*.frames"))
    out: dict[str, dict] = {}
    for fd in frame_dirs:
        name = fd.name[: -len(".frames")]
        npzs = sorted(fd.glob("frame_*.npz"))
        if not npzs:
            continue
        non_empty = 0
        line_px_list: list[int] = []
        for fp in npzs:
            with np.load(fp, allow_pickle=False) as z:
                key = "frame" if "frame" in z.files else ("colour" if "colour" in z.files else "rgb")
                rgb = np.asarray(z[key], dtype=np.uint8)
            _pr, _pc, p_line, _ps = runner.predict_masks(rgb)
            px = int(p_line.sum())
            line_px_list.append(px)
            if px >= 40:
                non_empty += 1
        out[name] = {
            "n_frames": len(npzs),
            "active_frames": non_empty,
            "active_rate": round(float(non_empty / len(npzs)), 4),
            "median_line_px": round(float(np.median(line_px_list)), 1),
        }
    return out


def save_comparison_gallery(
    legacy: _LegacyRunner,
    joint_ckpt: Path,
    rlmd_root: Path,
    comma_root: Path,
    folds_json: Path,
    cond_dir: Path,
    out_dir: Path,
) -> list[str]:
    """生成可直接插入论文与简历的『原图 | Legacy SegUNet | CQ-Joint (Ours)』高清对比图集。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = RoadRecognizer(checkpoint_path=joint_ckpt)
    saved: list[str] = []

    samples: list[tuple[str, np.ndarray]] = []
    comma_val = comma_root / "images" / "val"
    if comma_val.is_dir():
        night_imgs = sorted(
            p for p in comma_val.glob("*.png")
            if any(f"--{h:02d}-" in p.name for h in (20, 21, 22, 23, 0, 1, 2, 3, 4))
        )
        if night_imgs:
            im_n = cv2.cvtColor(cv2.imread(str(night_imgs[0])), cv2.COLOR_BGR2RGB)
            samples.append(("real_night_street", cv2.resize(im_n, (960, 720), interpolation=cv2.INTER_AREA)))
            if len(night_imgs) >= 2:
                im_p = cv2.cvtColor(cv2.imread(str(night_imgs[len(night_imgs) // 2])), cv2.COLOR_BGR2RGB)
                hp, wp = im_p.shape[:2]
                pw = int(round(hp * 9.0 / 16.0))
                x0 = max(0, (wp - pw) // 2)
                crop_p = im_p[:, x0:x0 + pw]
                samples.append(("real_night_portrait_9x16", cv2.resize(crop_p, (540, 960), interpolation=cv2.INTER_AREA)))

    rlmd_imgs = sorted((rlmd_root / "images" / "val").glob("*.*"))
    if len(rlmd_imgs) >= 3:
        for tag, p in (("real_urban", rlmd_imgs[0]), ("real_marking_2", rlmd_imgs[len(rlmd_imgs) // 2])):
            im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            samples.append((tag, cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)))
        # 构造一张 16° 倾斜任意视角真实照片样例
        raw_tilt = cv2.resize(cv2.cvtColor(cv2.imread(str(rlmd_imgs[-1])), cv2.COLOR_BGR2RGB), (960, 540))
        mat = cv2.getRotationMatrix2D((480.0, 270.0), 16.0, 1.06)
        samples.append(("real_tilted_16deg", cv2.warpAffine(raw_tilt, mat, (960, 540))))

    blob = json.loads(folds_json.read_text(encoding="utf-8"))
    west_dir = ROOT / blob["groups"]["west"][0]
    west_npz = sorted(west_dir.glob("frame_*.npz"))
    if west_npz:
        with np.load(west_npz[0], allow_pickle=False) as z:
            im = np.asarray(z["colour"] if "colour" in z.files else z["rgb"], dtype=np.uint8)
        samples.append(("beamng_west_holdout", cv2.resize(im, (768, 576), interpolation=cv2.INTER_CUBIC)))

    dawn_npz = sorted((cond_dir / "gridmap_dawn_clear.frames").glob("frame_*.npz"))
    if dawn_npz:
        with np.load(dawn_npz[0], allow_pickle=False) as z:
            key = "frame" if "frame" in z.files else "colour"
            im = np.asarray(z[key], dtype=np.uint8)
        samples.append(("beamng_dawn_lowlight", cv2.resize(im, (768, 576), interpolation=cv2.INTER_CUBIC)))

    for name, rgb in samples:
        h, w = rgb.shape[:2]
        l_road, _lc, l_line, _ls = legacy.predict_masks(rgb)
        leg_vis = rgb.copy()
        leg_vis[l_road] = (0.80 * leg_vis[l_road] + np.array([10, 90, 40]) * 0.20).astype(np.uint8)
        leg_vis[l_line] = (255, 50, 50)

        cq_out = rec.recognize(rgb)
        cq_vis = render_perception_overlay(rgb, cq_out, draw_road_fill=True)

        cols = []
        for panel_img, title in (
            (rgb, f"Input ({name})"),
            (leg_vis, f"Legacy SegUNet (line_px={int(l_line.sum())})"),
            (cq_vis, f"CQ-RoadNet Joint (inst={len(cq_out.instances)}, {cq_out.timing_ms['total']:.1f}ms)"),
        ):
            b = panel_img.copy()
            cv2.rectangle(b, (0, 0), (w, 28), (15, 18, 24), -1)
            cv2.putText(b, title, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 245, 250), 1, cv2.LINE_AA)
            cols.append(b)
        strip = np.hstack(cols)
        out_p = out_dir / f"compare_{name}.png"
        cv2.imwrite(str(out_p), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
        saved.append(str(out_p))
    return saved


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-root", default=str(ROOT / "data" / "road_perception_models"))
    ap.add_argument("--real-root", default=str(ROOT / "data" / "real_datasets"))
    ap.add_argument("--folds-json", default=r"I:\projects\tmp_stage3p\out_final71_groups.json")
    ap.add_argument("--legacy-ckpt", default=str(ROOT / "logs" / "m5_seg" / "seg_model_v28_sslC" / "best.pt"))
    ap.add_argument(
        "--cond-dir",
        default=str(ROOT / "logs" / "m5_seg" / "proving_conditions_recheck_final_20261112"),
    )
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "road_perception_eval"))
    ap.add_argument(
        "--extra-arm", action="append", default=[], metavar="NAME=SUBDIR",
        help="追加一个评测臂：NAME 是报告里的臂名，SUBDIR 是 --models-root 下的"
             "权重目录（读 <SUBDIR>/best.pt）。可重复。典型用法："
             "--extra-arm CN_Road_V4=cn_road_v4_s43 "
             "--extra-arm CN_Road_V4_Fast=cn_road_v4_fast_s43。"
             "既有历史臂（CQ_SimOnly / CQ_RealOnly / CQ_Joint / CQ_Joint_TTA）"
             "的定义与顺序一字不动，追加臂一律排在它们之后，避免打乱历史对照表。")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mroot = Path(args.models_root)
    real_root = Path(args.real_root)
    folds_json = Path(args.folds_json)
    cond_dir = Path(args.cond_dir)

    arms: list[tuple[str, object]] = []
    leg_p = Path(args.legacy_ckpt)
    if leg_p.is_file():
        arms.append(("Legacy_SegUNet_Post", _LegacyRunner(leg_p, raw_mode=False)))
        arms.append(("Legacy_SegUNet_Raw", _LegacyRunner(leg_p, raw_mode=True)))
    for name, sub in (
        ("CQ_SimOnly", "cq_sim_only"),
        ("CQ_RealOnly", "cq_real_only"),
        ("CQ_Joint", "cq_joint"),
    ):
        ck = mroot / sub / "best.pt"
        if ck.is_file():
            arms.append((name, _CQRunner(ck, use_tta=False)))
    joint_ck = mroot / "cq_joint" / "best.pt"
    if joint_ck.is_file():
        arms.append(("CQ_Joint_TTA", _CQRunner(joint_ck, use_tta=True)))

    # 追加臂排在历史臂之后：交叉对比表的前几行保持与既有报告逐行对齐。
    for spec in args.extra_arm:
        if "=" not in spec:
            ap.error(f"--extra-arm 需要 NAME=SUBDIR 形式，收到 {spec!r}")
        arm_name, _, sub = spec.partition("=")
        arm_name, sub = arm_name.strip(), sub.strip()
        if not arm_name or not sub:
            ap.error(f"--extra-arm 名称与目录都不能为空，收到 {spec!r}")
        if arm_name in {a for a, _ in arms}:
            ap.error(f"--extra-arm 臂名 {arm_name!r} 与既有臂重复")
        ck = mroot / sub / "best.pt"
        if not ck.is_file():
            # 显式报错而不是静默跳过：一个拼错的目录名会让报告里
            # "没有这一臂"看起来像是评测通过。
            ap.error(f"--extra-arm {arm_name}: 找不到权重 {ck}")
        arms.append((arm_name, _CQRunner(ck, use_tta=False)))

    report: dict[str, dict] = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "arms": {}}
    for arm_name, runner in arms:
        t0 = time.time()
        print(f"[eval] 评测模型臂: {arm_name} ...", flush=True)
        arm_res = {
            "real_rlmd_val": eval_rlmd_suite(runner, real_root / "rlmd", arbitrary_view=False),
            "real_arbitrary_view": eval_rlmd_suite(runner, real_root / "rlmd", arbitrary_view=True),
            "real_comma10k_val": eval_comma10k_suite(runner, real_root / "comma10k"),
            "real_bdd100k_val": eval_bdd100k_suite(runner, real_root / "bdd100k_seg"),
            "sim_foldC_holdout": eval_beamng_foldc_suite(runner, folds_json),
            "sim_proving_conditions": eval_proving_conditions_suite(runner, cond_dir),
            "eval_sec": round(time.time() - t0, 2),
        }
        report["arms"][arm_name] = arm_res
        cm_line = arm_res["real_comma10k_val"].get("night_line", {}).get("iou", 0.0)
        cm_fp = arm_res["real_comma10k_val"].get("offroad_line_fp_rate", 0.0)
        print(
            f"[eval]   {arm_name}: RLMD={arm_res['real_rlmd_val']['iou']:.4f} "
            f"| ArbView={arm_res['real_arbitrary_view']['iou']:.4f} "
            f"| NightLine={cm_line:.4f} (OffRoadFP={100*cm_fp:.3f}%) "
            f"| BDD_Road={arm_res['real_bdd100k_val']['iou']:.4f} "
            f"| SimC_Line={arm_res['sim_foldC_holdout']['all_50_dirs_line']['iou']:.4f} "
            f"({arm_res['eval_sec']}s)",
            flush=True,
        )

    if leg_p.is_file() and joint_ck.is_file():
        gallery = save_comparison_gallery(
            _LegacyRunner(leg_p, raw_mode=False),
            joint_ck,
            real_root / "rlmd",
            real_root / "comma10k",
            folds_json,
            cond_dir,
            out_dir / "gallery",
        )
        report["gallery_files"] = gallery

    json_path = out_dir / "cross_domain_eval_matrix.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] 跨域评测矩阵已保存 -> {json_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
