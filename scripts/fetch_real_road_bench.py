"""并发获取并构建真实道路跨域训练与评测基准集（RLMD + BDD100K + Comma10K 夜/昼联合集 + SegFormer-B2 街景预训练骨干）。

核心升级（V2，针对真实手机夜拍/非机动车道/复杂树木路灯反光）：
1. 新增 ``commaai/comma10k``（MIT 许可）：按时间戳 1:1 分层拉取真实夜间/黄昏与白天场景，
   提供同图完整标注的 ``(road, lane_markings, undrivable, movable, ego_mount)``；
2. 扩容 RLMD（750 对）与 BDD100K（450 对，提供非路面建筑/树木/灯杆强负样本）；
3. 预下载缓存 ``nvidia/segformer-b2-finetuned-cityscapes-1024-1024`` 至本地目录，运行时秒级离线加载。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import re
import struct
import sys
import time
import urllib.request
import zlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RLMD_ZIP_URL = (
    "https://huggingface.co/datasets/veetinator/Road_Line_Marking_Dataset"
    "/resolve/main/RLMD_1080p-20250613T030116Z-1-001.zip"
)
BDD_API_URL = (
    "https://huggingface.co/api/datasets/dronefreak/BDD100K-Semantic-Segmentation"
)
BDD_RESOLVE_PREFIX = (
    "https://huggingface.co/datasets/dronefreak/BDD100K-Semantic-Segmentation"
    "/resolve/main/"
)
COMMA_LIST_URL = "https://raw.githubusercontent.com/commaai/comma10k/master/files_trainable"
COMMA_RAW_PREFIX = "https://raw.githubusercontent.com/commaai/comma10k/master/"
SEGFORMER_B2_REPO = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"


def _http_get(
    url: str,
    *,
    byte_range: tuple[int, int] | None = None,
    retries: int = 4,
    timeout: float = 30.0,
) -> bytes:
    headers = {"User-Agent": "Mozilla/5.0 (RoadPerceptionBench/2.0)"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    last_exc: BaseException | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except BaseException as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"下载失败 {url} (range={byte_range}): {last_exc}")


def _parse_remote_zip_cd(url: str) -> dict[str, tuple[int, int, int, int]]:
    req = urllib.request.Request(
        url, headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0"}
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        cr = resp.headers.get("Content-Range", "")
        total_size = int(cr.split("/")[-1])

    tail_size = min(total_size, 1024 * 1024)
    tail = _http_get(url, byte_range=(total_size - tail_size, total_size - 1))
    eocd_idx = tail.rfind(b"PK\x05\x06")
    if eocd_idx < 0:
        raise RuntimeError("未找到远程 ZIP EOCD 签名")
    cd_size = struct.unpack_from("<I", tail, eocd_idx + 12)[0]
    cd_offset = struct.unpack_from("<I", tail, eocd_idx + 16)[0]
    cd_buf = _http_get(url, byte_range=(cd_offset, cd_offset + cd_size - 1))

    entries: dict[str, tuple[int, int, int, int]] = {}
    pos = 0
    while pos + 46 <= len(cd_buf) and cd_buf[pos:pos + 4] == b"PK\x01\x02":
        comp_method = struct.unpack_from("<H", cd_buf, pos + 10)[0]
        comp_size, uncomp_size = struct.unpack_from("<II", cd_buf, pos + 20)
        name_len, extra_len, comment_len = struct.unpack_from(
            "<HHH", cd_buf, pos + 28
        )
        lh_offset = struct.unpack_from("<I", cd_buf, pos + 42)[0]
        fname = cd_buf[pos + 46:pos + 46 + name_len].decode("utf-8", "replace")
        if not fname.endswith("/"):
            entries[fname] = (comp_method, comp_size, uncomp_size, lh_offset)
        pos += 46 + name_len + extra_len + comment_len
    return entries


def _extract_remote_zip_entry(
    url: str, entry: tuple[int, int, int, int]
) -> bytes:
    comp_method, comp_size, _uncomp_size, lh_offset = entry
    raw = _http_get(
        url, byte_range=(lh_offset, lh_offset + 30 + 256 + comp_size)
    )
    if raw[:4] != b"PK\x03\x04":
        raise RuntimeError("ZIP Local File Header 签名错误")
    name_len, extra_len = struct.unpack_from("<HH", raw, 26)
    start = 30 + name_len + extra_len
    payload = raw[start:start + comp_size]
    if comp_method == 0:
        return payload
    if comp_method == 8:
        return zlib.decompress(payload, -15)
    raise RuntimeError(f"不支持的 ZIP 压缩方式: {comp_method}")


def _sha16_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def fetch_rlmd(
    out_dir: Path, n_train: int, n_val: int, seed: int, workers: int, fetch_all: bool = False
) -> dict:
    print(f"[rlmd] 解析远程中央目录: {RLMD_ZIP_URL}", flush=True)
    entries = _parse_remote_zip_cd(RLMD_ZIP_URL)
    out_dir.mkdir(parents=True, exist_ok=True)
    if "RLMD_1080p/rlmd.csv" in entries:
        csv_bytes = _extract_remote_zip_entry(
            RLMD_ZIP_URL, entries["RLMD_1080p/rlmd.csv"]
        )
        (out_dir / "rlmd.csv").write_bytes(csv_bytes)

    summary: dict[str, list[dict]] = {"train": [], "val": []}
    for split, limit in (("train", n_train), ("val", n_val)):
        img_prefix = f"RLMD_1080p/images/{split}/"
        lab_prefix = f"RLMD_1080p/labels/{split}/"
        imgs_by_stem = {Path(k).stem: k for k in entries if k.startswith(img_prefix)}
        labs_by_stem = {Path(k).stem: k for k in entries if k.startswith(lab_prefix)}
        common = sorted(set(imgs_by_stem) & set(labs_by_stem))
        rng = random.Random(seed + (1 if split == "train" else 2))
        if not fetch_all and 0 < limit < len(common):
            named = [s for s in common if not s.isdigit()]
            numeric = [s for s in common if s.isdigit()]
            rng.shuffle(named)
            rng.shuffle(numeric)
            take_named = min(len(named), max(1, limit // 4))
            chosen = sorted(named[:take_named] + numeric[: max(0, limit - take_named)])
        else:
            chosen = common

        img_dir = out_dir / "images" / split
        lab_dir = out_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)

        def _dl_one(stem: str) -> dict:
            ik, lk = imgs_by_stem[stem], labs_by_stem[stem]
            ip = img_dir / Path(ik).name
            lp = lab_dir / Path(lk).name
            if not ip.is_file() or ip.stat().st_size == 0:
                ip.write_bytes(_extract_remote_zip_entry(RLMD_ZIP_URL, entries[ik]))
            if not lp.is_file() or lp.stat().st_size == 0:
                lp.write_bytes(_extract_remote_zip_entry(RLMD_ZIP_URL, entries[lk]))
            return {
                "stem": stem,
                "image": ip.relative_to(out_dir).as_posix(),
                "label": lp.relative_to(out_dir).as_posix(),
            }

        print(f"[rlmd] 拉取 {split}: {len(chosen)}/{len(common)} 对...", flush=True)
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_dl_one, s): s for s in chosen}
            for fut in as_completed(futs):
                summary[split].append(fut.result())
                done += 1
                if done % 60 == 0 or done == len(chosen):
                    print(f"[rlmd]   {split}: {done}/{len(chosen)}", flush=True)
        summary[split].sort(key=lambda r: r["stem"])
    return summary


def fetch_bdd100k(
    out_dir: Path, n_train: int, n_val: int, seed: int, workers: int, fetch_all: bool = False
) -> dict:
    print(f"[bdd100k] 获取仓库文件清单: {BDD_API_URL}", flush=True)
    info = json.loads(_http_get(BDD_API_URL).decode("utf-8"))
    sibs = [s["rfilename"] for s in info.get("siblings", [])]
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "id2label.json").is_file():
        (out_dir / "id2label.json").write_bytes(_http_get(BDD_RESOLVE_PREFIX + "id2label.json"))

    summary: dict[str, list[dict]] = {"train": [], "val": []}
    for split, limit in (("train", n_train), ("val", n_val)):
        img_pref = f"data/images_10k/10k/{split}/"
        lab_pref = f"data/seg_maps/labels/{split}/"
        imgs = {Path(p).stem: p for p in sibs if p.startswith(img_pref) and p.endswith(".jpg")}
        labs = {
            Path(p).stem[:-len("_train_id")]: p
            for p in sibs
            if p.startswith(lab_pref) and p.endswith("_train_id.png")
        }
        common = sorted(set(imgs) & set(labs))
        rng = random.Random(seed + (10 if split == "train" else 20))
        if not fetch_all and 0 < limit < len(common):
            pool = list(common)
            rng.shuffle(pool)
            chosen = sorted(pool[:limit])
        else:
            chosen = common

        img_dir = out_dir / "images" / split
        lab_dir = out_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)

        def _dl_pair(stem: str) -> dict:
            ip = img_dir / f"{stem}.jpg"
            lp = lab_dir / f"{stem}_train_id.png"
            if not ip.is_file() or ip.stat().st_size == 0:
                ip.write_bytes(_http_get(BDD_RESOLVE_PREFIX + imgs[stem]))
            if not lp.is_file() or lp.stat().st_size == 0:
                lp.write_bytes(_http_get(BDD_RESOLVE_PREFIX + labs[stem]))
            return {
                "stem": stem,
                "image": ip.relative_to(out_dir).as_posix(),
                "label": lp.relative_to(out_dir).as_posix(),
            }

        print(f"[bdd100k] 拉取 {split}: {len(chosen)}/{len(common)} 对...", flush=True)
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_dl_pair, s): s for s in chosen}
            for fut in as_completed(futs):
                summary[split].append(fut.result())
                done += 1
                if done % 60 == 0 or done == len(chosen):
                    print(f"[bdd100k]   {split}: {done}/{len(chosen)}", flush=True)
        summary[split].sort(key=lambda r: r["stem"])
    return summary


_HOUR_RE = re.compile(r"--(\d{2})-\d{2}-\d{2}_")


def _is_night_comma_entry(mask_rel: str) -> bool:
    m = _HOUR_RE.search(mask_rel)
    if not m:
        return False
    hr = int(m.group(1))
    return hr >= 19 or hr <= 6


def fetch_comma10k(
    out_dir: Path, n_train: int, n_val: int, seed: int, workers: int
) -> dict:
    """按 50% 夜间/黄昏 + 50% 白天分层拉取 comma10k 真实路面+标线+自车遮挡全标注集。"""
    print(f"[comma10k] 获取可训练清单: {COMMA_LIST_URL}", flush=True)
    lines = _http_get(COMMA_LIST_URL).decode("utf-8").splitlines()
    # 仅取前向主相机 masks/ 与 masks2/（排除车内驾驶员相机 masksd/）
    valid_masks = [
        ln.strip()
        for ln in lines
        if ln.strip().startswith(("masks/", "masks2/")) and ln.strip().endswith(".png")
    ]
    night_pool = [m for m in valid_masks if _is_night_comma_entry(m)]
    day_pool = [m for m in valid_masks if not _is_night_comma_entry(m)]

    rng = random.Random(seed + 77)
    rng.shuffle(night_pool)
    rng.shuffle(day_pool)

    n_total = n_train + n_val
    n_night = min(len(night_pool), n_total // 2)
    n_day = min(len(day_pool), n_total - n_night)
    combined = night_pool[:n_night] + day_pool[:n_day]
    rng.shuffle(combined)

    splits = {
        "train": sorted(combined[:n_train]),
        "val": sorted(combined[n_train:n_train + n_val]),
    }
    summary: dict[str, list[dict]] = {"train": [], "val": []}

    for split, mask_list in splits.items():
        img_dir = out_dir / "images" / split
        lab_dir = out_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)

        def _dl_comma(m_rel: str) -> dict | None:
            i_rel = "imgs/" + m_rel[len("masks/"):] if m_rel.startswith("masks/") else "imgs2/" + m_rel[len("masks2/"):]
            stem = Path(m_rel).stem
            ip = img_dir / f"{stem}.png"
            lp = lab_dir / f"{stem}.png"
            try:
                if not ip.is_file() or ip.stat().st_size == 0:
                    ip.write_bytes(_http_get(COMMA_RAW_PREFIX + i_rel))
                if not lp.is_file() or lp.stat().st_size == 0:
                    lp.write_bytes(_http_get(COMMA_RAW_PREFIX + m_rel))
                return {
                    "stem": stem,
                    "is_night": _is_night_comma_entry(m_rel),
                    "image": ip.relative_to(out_dir).as_posix(),
                    "label": lp.relative_to(out_dir).as_posix(),
                }
            except RuntimeError:
                return None

        print(f"[comma10k] 拉取 {split}: {len(mask_list)} 对 (含 ~50% 夜间场景)...", flush=True)
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_dl_comma, m) for m in mask_list]
            for fut in as_completed(futs):
                rec = fut.result()
                if rec is not None:
                    summary[split].append(rec)
                done += 1
                if done % 50 == 0 or done == len(mask_list):
                    print(f"[comma10k]   {split}: {done}/{len(mask_list)}", flush=True)
        summary[split].sort(key=lambda r: r["stem"])
    return summary


def cache_segformer_b2(save_dir: Path) -> str:
    """将 SegFormer-B2 (Cityscapes-1024 街景预训练) 完整保存到本地，支持零联网秒级构造。"""
    if (save_dir / "config.json").is_file() and (
        (save_dir / "model.safetensors").is_file() or (save_dir / "pytorch_model.bin").is_file()
    ):
        print(f"[backbone] SegFormer-B2 已缓存于 {save_dir}", flush=True)
        return str(save_dir)
    from transformers import SegformerModel
    print(f"[backbone] 下载并缓存 {SEGFORMER_B2_REPO} -> {save_dir} ...", flush=True)
    save_dir.mkdir(parents=True, exist_ok=True)
    m = SegformerModel.from_pretrained(SEGFORMER_B2_REPO)
    m.save_pretrained(str(save_dir))
    print(f"[backbone] SegFormer-B2 缓存就绪 (params={sum(p.numel() for p in m.parameters()):,})", flush=True)
    return str(save_dir)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(ROOT / "data" / "real_datasets"))
    ap.add_argument("--rlmd-train", type=int, default=650)
    ap.add_argument("--rlmd-val", type=int, default=100)
    ap.add_argument("--bdd-train", type=int, default=420)
    ap.add_argument("--bdd-val", type=int, default=80)
    ap.add_argument("--comma-train", type=int, default=260)
    ap.add_argument("--comma-val", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--all", action="store_true", help="拉取 RLMD 全量")
    args = ap.parse_args()

    out_root = Path(args.root)
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    sf_dir = cache_segformer_b2(out_root / "pretrained_segformer_b2")
    comma_meta = fetch_comma10k(
        out_root / "comma10k", args.comma_train, args.comma_val, args.seed, args.workers
    )
    rlmd_meta = fetch_rlmd(
        out_root / "rlmd", args.rlmd_train, args.rlmd_val, args.seed, args.workers, fetch_all=args.all
    )
    bdd_meta = fetch_bdd100k(
        out_root / "bdd100k_seg", args.bdd_train, args.bdd_val, args.seed, args.workers, fetch_all=args.all
    )

    manifest = {
        "version": 2,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 2),
        "segformer_b2_local": sf_dir,
        "datasets": {
            "comma10k": {
                "license": "MIT",
                "train_count": len(comma_meta["train"]),
                "val_count": len(comma_meta["val"]),
            },
            "rlmd": {
                "license": "MIT",
                "train_count": len(rlmd_meta["train"]),
                "val_count": len(rlmd_meta["val"]),
            },
            "bdd100k_seg": {
                "license": "BDD100K Research License",
                "train_count": len(bdd_meta["train"]),
                "val_count": len(bdd_meta["val"]),
            },
        },
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] V2 数据集与骨干准备完成 ({manifest['elapsed_s']}s) -> {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
