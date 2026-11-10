# -*- coding: utf-8 -*-
"""v2 训练池产出汇总（只读）。

按**预注册矩阵**核对实际产出：每个训练站 5 格（``CELLS_V2``），
P 站 4 格（``P_CELLS``）。缺格、缺 manifest、schema 不符都会显式列出，
不把"没找到"当成"0 帧"糊过去。

用法::

    python scripts/m5_proving_pool_report.py
    python scripts/m5_proving_pool_report.py --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import m5_proving_capture as C  # noqa: E402

POOL_DIR = ROOT / "logs" / "m5_seg" / "proving_pool"
SCHEMA = "proving_pool_v2"

#: v2 预注册总量目标（第一阶段，§1.4）。
TARGET_V2 = 710
#: v1 预注册总量目标（12 格矩阵，物理不可达，仅作对照）。
TARGET_V1 = 1080


def expected_cells(site: str) -> tuple[str, ...]:
    """该站预注册应采的格（P 只采 4 个留出格）。"""
    return tuple(C.P_CELLS) if site == "P" else tuple(C.CELLS_V2)


def collect() -> dict:
    """读全部池 manifest；返回 {site: {cell: {kept, source_frames, ...}}}。"""
    out: dict = {}
    for site in C.SITES:
        rows = {}
        for cell in expected_cells(site):
            path = POOL_DIR / site / cell / "manifest.json"
            if not path.is_file():
                rows[cell] = {"status": "missing_manifest"}
                continue
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                rows[cell] = {"status": f"unreadable:{type(exc).__name__}"}
                continue
            if doc.get("schema") != SCHEMA:
                rows[cell] = {"status": f"schema:{doc.get('schema')!r}"}
                continue
            rows[cell] = {
                "status": "ok",
                "kept": int(doc.get("kept") or 0),
                "source_frames": int(doc.get("source_frames") or 0),
                "split": doc.get("split"),
                "training_qualified": bool(doc.get("training_qualified")),
            }
        out[site] = rows
    return out


def render(data: dict) -> str:
    lines = []
    total_kept = total_src = 0
    by_split: dict = {}
    by_cell: dict = {}
    problems = []
    for site, rows in data.items():
        split = C.SITES[site]["split"]
        kept_s = src_s = 0
        for cell, rec in rows.items():
            if rec["status"] != "ok":
                problems.append(f"{site}/{cell}: {rec['status']}")
                continue
            kept_s += rec["kept"]
            src_s += rec["source_frames"]
            d = by_cell.setdefault(cell, [0, 0])
            d[0] += rec["kept"]
            d[1] += rec["source_frames"]
            if rec["split"] not in (None, split):
                problems.append(
                    f"{site}/{cell}: split={rec['split']!r} 与站点"
                    f" {split!r} 不一致")
        d = by_split.setdefault(split, [0, 0])
        d[0] += kept_s
        d[1] += src_s
        total_kept += kept_s
        total_src += src_s
        pct = 100.0 * kept_s / src_s if src_s else 0.0
        lines.append(f"  {site:3s} {split:8s} {kept_s:4d}/{src_s:4d}"
                     f" = {pct:5.1f}%")
    lines.append("")
    lines.append("  按格:")
    for cell in sorted(by_cell):
        k, s = by_cell[cell]
        pct = 100.0 * k / s if s else 0.0
        lines.append(f"    {cell:12s} {k:4d}/{s:4d} = {pct:5.1f}%")
    lines.append("")
    lines.append("  按分区:")
    for split in sorted(by_split):
        k, s = by_split[split]
        pct = 100.0 * k / s if s else 0.0
        lines.append(f"    {split:8s} {k:4d}/{s:4d} = {pct:5.1f}%")
    lines.append("")
    lines.append(f"  合计 {total_kept}/{total_src}")
    lines.append(f"  v2 目标 {TARGET_V2}："
                 f"{'达成' if total_kept >= TARGET_V2 else '未达成'}"
                 f"（差 {max(0, TARGET_V2 - total_kept)} 帧）")
    lines.append(f"  v1 目标 {TARGET_V1}（12 格矩阵，物理不可达）："
                 f"完成 {100.0 * total_kept / TARGET_V1:.1f}%")
    if problems:
        lines.append("")
        lines.append("  问题:")
        for p in problems:
            lines.append(f"    {p}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    args = ap.parse_args()
    data = collect()
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(render(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
