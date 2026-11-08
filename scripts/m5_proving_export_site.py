# -*- coding: utf-8 -*-
"""批量导出一个站点的全部格（每格用自己 attempt 的 built.json）。

用法::

    python scripts/m5_proving_export_site.py --site S3
    python scripts/m5_proving_export_site.py --site S3 --target-frames 30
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
import m5_proving_export as X  # noqa: E402
import m5_proving_capture as C  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    # 站点列表从采集侧单一来源取（v2 扩量加了 S4-S9；硬编码列表会漏站）
    ap.add_argument("--site", required=True, choices=tuple(C.SITES))
    ap.add_argument("--cell", default=None,
                    help="只导一格；缺省导该站点全部有 capture.json 的格")
    ap.add_argument("--target-frames", type=int, default=30)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    site_dir = X.CAP_DIR / args.site
    if args.cell:
        cells = [args.cell]
    else:
        cells = sorted(c.name for c in site_dir.iterdir()
                       if c.is_dir() and (c / "capture.json").is_file())

    total_kept = total_src = 0
    rows = []
    for cell in cells:
        src = site_dir / cell
        try:
            frames_dir, _rec = X.resolve_attempt_frames(src)
        except SystemExit as exc:
            print(f"[skip] {args.site}/{cell}: {exc}")
            continue
        built = frames_dir.parent / "probe.built.json"
        if not built.is_file():
            built = src / "probe.built.json"
        if not built.is_file():
            print(f"[skip] {args.site}/{cell}: 无 probe.built.json")
            continue
        try:
            rc = X.export_cell(args.site, cell, str(built),
                               target_frames=args.target_frames,
                               force=args.force)
        except SystemExit as exc:
            print(f"[fail] {args.site}/{cell}: {exc}")
            continue
        if rc != 0:
            print(f"[fail] {args.site}/{cell}: export_cell rc={rc}")
            continue
        mpath = X.POOL_DIR / args.site / cell / "manifest.json"
        if mpath.is_file():
            doc = json.loads(mpath.read_text(encoding="utf-8"))
            k = len(doc.get("frames", []))
            s = int(doc.get("source_frames", 0))
            total_kept += k
            total_src += s
            rows.append((cell, k, s))
    print()
    print(f"=== {args.site} 汇总 ===")
    for cell, k, s in rows:
        pct = 100.0 * k / max(1, s)
        print(f"  {cell:16s} {k:3d}/{s:3d} = {pct:5.1f}%")
    if total_src:
        print(f"  {'TOTAL':16s} {total_kept:3d}/{total_src:3d} = "
              f"{100.0 * total_kept / total_src:5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
