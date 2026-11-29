# -*- coding: utf-8 -*-
"""把 proving v2 池转成训练可消费的数据集（``colour`` + ``label``）。

**只转 train 分区**：manifest 的 ``split`` 必须是 ``"train"``，缺 split 或
``"holdout"`` 一律拒绝——预注册纪束"不消费最终集"在这里落成硬门，而不是
靠调用者记得别把 P 传进来。

标签映射（与 ``m5_train_seg.load_frames`` 契约一致）：

===========  ================================  =====
输出 label    来源                               含义
===========  ================================  =====
2            pool ``line == 2``                  标线
1            pool ``road == 1`` 且非线            路面
0            其余                                 背景
===========  ================================  =====

逐帧校验：pool 帧 sha256 必须与 manifest 记录一致；rgb 与 line/road
形状必须一致；输出 label 只允许出现 0/1/2。

用法::

    python scripts/m5_proving_trainset.py --out logs/m5_seg/trainset_t16v2/proving_v2
    python scripts/m5_proving_trainset.py --out /tmp/x --limit 5   # 冒烟
    python scripts/m5_proving_trainset.py --purpose eval         --out logs/m5_seg/trainset_t16v2/holdout_p    # P 折评测集

``--purpose eval`` 是 P 站（holdout）**评测**专用的转换：它只接受
holdout 分区、产出目录带 ``purpose=eval`` 标记。训练驱动的前置门要求
输入 manifest ``split=train``，所以评测集不可能被当训练集用。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import m5_proving_capture as C  # noqa: E402
import m5_proving_export as X  # noqa: E402

POOL_DIR = X.POOL_DIR
SCHEMA = "proving_trainset_v1"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_cells(site: str) -> tuple[str, ...]:
    """该站预注册应采的格（P 只采 4 个留出格）。"""
    return tuple(C.P_CELLS) if site == "P" else tuple(C.CELLS_V2)


def collect_frames(sites=None, *, purpose="train") -> tuple[list, list, list]:
    """收集指定分区的 (site, cell, path, manifest_entry)。

    ``purpose="train"`` 只收 train 分区；``purpose="eval"`` 只收 holdout
    分区（P 折评测）。返回 ``(items, skipped, problems)``；``problems``
    非空时调用方必须失败——包括分区不符、缺 split、manifest 与磁盘不一致。
    """
    want_split = "train" if purpose == "train" else "holdout"
    items: list = []
    skipped: list = []
    problems: list = []
    wanted = tuple(sites) if sites else tuple(
        s for s in C.SITES if C.SITES[s]["split"] == want_split)
    for site in wanted:
        if C.SITES[site]["split"] != want_split:
            problems.append(f"{site}: 不是 {want_split} 分区，拒绝转换")
            continue
        for cell in expected_cells(site):
            manifest = POOL_DIR / site / cell / "manifest.json"
            if not manifest.is_file():
                problems.append(f"{site}/{cell}: 缺 manifest")
                continue
            try:
                doc = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                problems.append(f"{site}/{cell}: manifest 不可读 {exc}")
                continue
            split = doc.get("split")
            if split != want_split:
                problems.append(
                    f"{site}/{cell}: split={split!r}（要求 {want_split}；"
                    f"缺 split 说明还没重导出）")
                continue
            for entry in doc.get("frames") or []:
                name = entry.get("file")
                path = manifest.parent / str(name)
                if not path.is_file():
                    problems.append(f"{site}/{cell}: 缺帧文件 {name}")
                    continue
                if _sha256_file(path) != entry.get("sha256"):
                    problems.append(f"{site}/{cell}: {name} sha256 不符")
                    continue
                items.append((site, cell, path, entry))
    if not items and not problems:
        skipped.append("池里没有 train 帧")
    return items, skipped, problems


def output_path(out: Path, purpose: str, site: str, cell: str,
                index: int) -> Path:
    """输出路径：train 平铺（一个域 = 一个 run 目录），eval 按格分目录。

    eval 必须能按格取子集（预注册 §5.3 的 P 折只取 noon_clear +
    dusk_clear + night_clear，不含 noon_rain），平铺就做不到。
    """
    if purpose == "eval":
        return out / site / cell / f"frame_{index:05d}.npz"
    return out / f"frame_{index:05d}.npz"


def convert(item, dst: Path) -> dict:
    """单帧转换 + 校验。返回写入后的元信息。"""
    site, cell, path, entry = item
    z = np.load(path, allow_pickle=True)
    rgb = np.asarray(z["rgb"], np.uint8)
    line = np.asarray(z["line"], np.uint8)
    road = np.asarray(z["road"], np.uint8)
    if rgb.shape[:2] != line.shape[:2] or rgb.shape[:2] != road.shape[:2]:
        raise ValueError(f"{path}: rgb{ rgb.shape[:2] } 与 "
                         f"line{line.shape[:2]}/road{road.shape[:2]} 不一致")
    label = np.where(line == 2, 2, np.where(road == 1, 1, 0)).astype(np.uint8)
    dst.parent.mkdir(parents=True, exist_ok=True)
    bad = sorted({int(v) for v in np.unique(label)} - {0, 1, 2})
    if bad:
        raise ValueError(f"{path}: 非法标签 {bad}")
    np.savez_compressed(dst, colour=rgb, label=label,
                        site=site, cell=cell,
                        source=path.name,
                        source_sha256=entry.get("sha256", ""))
    return {"file": dst.name, "rel": str(dst), "site": site, "cell": cell,
            "source": path.name, "source_sha256": entry.get("sha256"),
            "out_sha256": _sha256_file(dst),
            "line_px": int((label == 2).sum()),
            "road_px": int((label == 1).sum())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="输出目录（frame_*.npz）")
    ap.add_argument("--sites", nargs="*", default=None,
                    help="只转这些站点（默认全部 train 站点）")
    ap.add_argument("--limit", type=int, default=0, help="只转前 N 帧（冒烟）")
    ap.add_argument("--force", action="store_true", help="允许写非空目录")
    ap.add_argument("--purpose", choices=("train", "eval"), default="train",
                    help="train=只收 train 分区；eval=只收 holdout（P 折）")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and any(out.rglob("frame_*.npz")) and not args.force:
        raise SystemExit(f"{out} 已有帧；重转请加 --force")
    items, skipped, problems = collect_frames(args.sites, purpose=args.purpose)
    if problems:
        print("[FAIL] 转换前置检查未通过：")
        for p in problems[:20]:
            print("  " + p)
        return 1
    if not items:
        print("[FAIL] 没有可转的帧")
        return 1
    if args.limit > 0:
        items = items[:args.limit]
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    per_cell_idx: dict = {}
    global_idx = 0
    for item in items:
        site, cell = item[0], item[1]
        if args.purpose == "eval":
            i = per_cell_idx.get((site, cell), 0)
            per_cell_idx[(site, cell)] = i + 1
            dst = output_path(out, "eval", site, cell, i)
        else:
            # 平铺布局必须用**全局**下标：按格重置会让多个格写同名文件，
            # 后写的覆盖先写的（2026-11-10 实测：S1 五格 57 帧只剩 18 个
            # 文件，manifest 却记了 57 条）。
            dst = output_path(out, "train", site, cell, global_idx)
            global_idx += 1
        rows.append(convert(item, dst))
    # 唯一性看**相对路径**：eval 每个格都从 frame_00000 起编号，文件名
    # 跨格重名是正常的；train 平铺布局才是同目录不能重名。
    names = [r["rel"] for r in rows]
    if len(set(names)) != len(names):
        dupes = len(names) - len(set(names))
        print(f"[FAIL] 输出文件名重复 {dupes} 条，拒绝写 manifest（会互相覆盖）")
        return 1
    by_cell: dict = {}
    for r in rows:
        key = f"{r['site']}/{r['cell']}"
        rec = by_cell.setdefault(key, {"frames": 0, "line_px": 0})
        rec["frames"] += 1
        rec["line_px"] += r["line_px"]
    manifest = {
        "schema": SCHEMA,
        "out": str(out),
        "domain": "proving_v2",
        "purpose": args.purpose,
        "split": "train" if args.purpose == "train" else "holdout",
        "frames": len(rows),
        "label_map": {"2": "line (pool line==2)",
                      "1": "road (pool road==1, not line)",
                      "0": "background"},
        "sites": sorted({r["site"] for r in rows}),
        "by_cell": by_cell,
        "items": rows,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"out": str(out), "frames": len(rows),
                      "by_cell": by_cell}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
