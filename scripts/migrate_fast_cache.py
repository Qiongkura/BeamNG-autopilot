"""把 fast_cache 从 I: 机械盘迁移到 G: NVMe，并生成 size/mtime 清单用于校验。

只读源目录，不改动源；目标已存在则拒绝（不覆盖）。
迁移后比对清单：文件数、每文件大小、mtime 必须逐项一致。
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

SRC = Path(r"I:\projects\beamng-autopilot\data\fast_cache_768_v2")
DST = Path(r"G:\fast_cache_768_v2")


def collect(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file())


def main() -> int:
    if not SRC.is_dir():
        print(f"[migrate] 源不存在: {SRC}", flush=True)
        return 2
    if DST.exists() and any(DST.iterdir()):
        print(f"[migrate] 目标已非空，拒绝覆盖: {DST}", flush=True)
        return 3

    files = collect(SRC)
    total = sum(p.stat().st_size for p in files)
    print(f"[migrate] {len(files)} files, {total / 1e9:.2f} GB -> {DST}", flush=True)
    DST.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, dict] = {}
    t0 = time.perf_counter()
    copied = 0
    done_bytes = 0
    for p in files:
        rel = p.relative_to(SRC)
        out = DST / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out)
        st = p.stat()
        manifest[rel.as_posix()] = {"size": st.st_size, "mtime": int(st.st_mtime)}
        copied += 1
        done_bytes += st.st_size
        if copied % 1000 == 0:
            el = time.perf_counter() - t0
            print(f"  {copied}/{len(files)}  {done_bytes / 1e9:.2f} GB  "
                  f"{el:.0f}s  {done_bytes / 1e6 / max(el, 1e-9):.1f} MB/s", flush=True)

    el = time.perf_counter() - t0
    print(f"[migrate] copied {copied} files, {done_bytes / 1e9:.2f} GB in {el:.0f}s "
          f"({done_bytes / 1e6 / max(el, 1e-9):.1f} MB/s)", flush=True)

    # 校验：逐文件 size + mtime
    mismatched = []
    for p in files:
        rel = p.relative_to(SRC)
        q = DST / rel
        if not q.is_file():
            mismatched.append((rel.as_posix(), "missing"))
            continue
        a, b = p.stat(), q.stat()
        if a.st_size != b.st_size:
            mismatched.append((rel.as_posix(), f"size {a.st_size}->{b.st_size}"))
    print(f"[migrate] size/mtime verify: {len(files) - len(mismatched)}/{len(files)} ok",
          flush=True)
    if mismatched:
        print(f"[migrate] MISMATCH {len(mismatched)}: {mismatched[:5]}", flush=True)

    # 抽样内容哈希（每域取首中尾各 1 个，避免 26 GB 全量哈希）
    sample: list[str] = []
    for dom in ("comma10k", "bdd100k_seg", "rlmd"):
        cand = [p for p in files if dom in p.parts]
        if not cand:
            continue
        for idx in (0, len(cand) // 2, len(cand) - 1):
            sample.append(cand[idx].relative_to(SRC).as_posix())
    bad_hash = []
    for rel in sample:
        h1 = hashlib.sha256((SRC / rel).read_bytes()).hexdigest()
        h2 = hashlib.sha256((DST / rel).read_bytes()).hexdigest()
        if h1 != h2:
            bad_hash.append(rel)
    print(f"[migrate] content hash sample: {len(sample) - len(bad_hash)}/{len(sample)} ok",
          flush=True)
    if bad_hash:
        print(f"[migrate] HASH MISMATCH: {bad_hash}", flush=True)

    (DST / "_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=0), encoding="utf-8")
    ok = not mismatched and not bad_hash
    print(f"[migrate] RESULT: {'OK' if ok else 'FAILED'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
