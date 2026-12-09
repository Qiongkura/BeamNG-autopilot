"""数据集准入审计：来源身份、逐通道覆盖、内容哈希与泄漏检查。

T14 阶段 A 的准入门入口（方案 §1/§2）。它只读数据、写报告，不改数据：

* 逐通道覆盖：road / paint / pavement 各自的**有效帧与像素**，以及 UNKNOWN
  原因计数——"有 Tech annotation 但无可靠标线真值"单独计数，不并进"干净"；
* 内容哈希：同一张图在不同采集里出现（字节复制）单独列组，因为复制样本会
  让"样本数"虚高；
* 泄漏：整个采集组不得跨训练/开发/最终集（方案点名现有 by-map-scene 会在
  组内取时间尾部，不能叫组隔离）；
* 已被其它集合消费过的（T13 用过的）**不得充当最终集**；
* 路面真值：凭证里 ROAD 不是 ``measured`` 的帧、命中路面质量规则（空路面 /
  棋盘格；看天规则需要带类名的调色板，训练目录里没有，查不了的帧数单独
  报告）的帧，都是**不能当路面真值**的帧（``bad_road_frames``）。

退出码：以下任一情况为非零，否则为 0——

* 一个帧都没读到（空集合不是通过）；
* 请求的组（``--dev-group`` / ``--final-group``）不在数据里（多半是名字写错）；
* 组或同一张图跨了集合（泄漏）；
* 已被其它集合消费过的帧被放进了最终集；
* 存在不能当路面真值的帧。

实测（2026-12-08）：这个脚本曾在原训练池上查出 48 帧路面像素不足，但仍
报告 218 帧全部可训练、以退出码 0 结束；目录名写错、一帧都没读到时也是
退出码 0。只看退出码会把一次什么都没检查的运行当成通过。

用法::

    pwsh> .venv\\Scripts\\python.exe scripts\\m5_seg_dataset_audit.py `
            --runs logs\\m5_seg\\diverse_town_20260924\\front_main ... `
            --dev-group italy/ring_20260923_135342 `
            --final-group italy/ring_20260924_101500 `
            --out logs\\experiments\\dataset_audit.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beamng_autopilot.experiments.auto_truth import road_truth_quality  # noqa: E402
from beamng_autopilot.experiments.credentials import folder_road_credential  # noqa: E402
from beamng_autopilot.experiments.manifest import (  # noqa: E402
    DatasetManifest, content_digest_index,
)


def road_truth_admission(records) -> dict:
    """逐帧判定路面标签能不能当路面真值（与训练脚本加载处同一套判据）。

    返回 ``{"n_frames", "bad_frames", "sky_unchecked", "by_reason",
    "bad": [{"path", "reason"}]}``。两个条件，命中任一即为坏路面帧：

    * 所在目录有凭证文件，且凭证里明确写着的 ROAD 状态不是 ``measured``
      （凭证读不出来也算，见 ``folder_road_credential``）。没有凭证文件的
      目录不因为「缺凭证」算坏帧，只受下一条规则约束；
    * 命中空路面或棋盘格规则（库函数 ``road_truth_quality``）。

    训练目录里没有带类名的调色板，看天规则查不了：这样的帧计入
    ``sky_unchecked``，不当作通过，也不当作命中。
    """
    out = {"n_frames": 0, "bad_frames": 0, "sky_unchecked": 0,
           "by_reason": {}, "bad": []}
    cred_cache: dict[Path, dict] = {}
    for rec in records:
        path = Path(rec.path)
        folder = path.parent
        if folder not in cred_cache:
            cred_cache[folder] = folder_road_credential(folder)
        admission = cred_cache[folder]
        reason = ""
        quality = None
        if admission["has_credential"] and admission["status"] != "measured":
            reason = f"credential ROAD={admission['status']}"
        else:
            try:
                z = np.load(path)
                quality = road_truth_quality(
                    z["label"] if "label" in z.files else None,
                    z["annotation_raw"] if "annotation_raw" in z.files else None)
            except (OSError, ValueError, KeyError) as exc:
                reason = f"frame unreadable ({type(exc).__name__})"
            if quality is not None:
                bad = list(quality.get("bad") or [])
                if bad:
                    reason = "rule " + "+".join(bad)
                elif not quality.get("sky_checked"):
                    out["sky_unchecked"] += 1
        out["n_frames"] += 1
        if reason:
            out["bad_frames"] += 1
            out["by_reason"][reason] = out["by_reason"].get(reason, 0) + 1
            out["bad"].append({"path": rec.path, "reason": reason})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="数据集准入审计（只读）")
    ap.add_argument("--runs", nargs="+", required=True,
                    help="帧目录（<collection>/<view> 或单视角目录）")
    ap.add_argument("--dev-group", action="append", default=[],
                    help="整组划入开发集；可重复")
    ap.add_argument("--final-group", action="append", default=[],
                    help="整组划入最终集（只用一次）；可重复")
    ap.add_argument("--paint-source", action="append", default=[],
                    metavar="RUN=SOURCE",
                    help="按目录名指定漆线真值来源（human_revision / "
                         "engine_verified / pseudo）；缺省 engine_annotation")
    ap.add_argument("--digest-scan", action="store_true",
                    help="额外做全目录内容哈希扫描（更慢，但能发现跨集合复制）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    paint_sources = {}
    for spec in args.paint_source:
        if "=" in spec:
            k, v = spec.split("=", 1)
            paint_sources[k.strip()] = v.strip()
    mf = DatasetManifest.build([Path(r) for r in args.runs], root=ROOT,
                               paint_sources=paint_sources,
                               dev_groups=args.dev_group,
                               final_groups=args.final_group)
    report = {"dataset_id": mf.dataset_id, "groups": mf.groups,
              "audit": mf.audit(), "coverage": mf.coverage(),
              "notes": mf.notes,
              "consumed_sets_in_final": mf.faces_known_to_contain()}
    # 路面真值准入：只对没被清单拒绝的帧判定（被拒绝的帧本来就不进任何集合）
    report["road_truth"] = road_truth_admission(
        [r for r in mf.records if not r.reject_reason])
    if args.digest_scan:
        report["content_digests"] = content_digest_index(
            [Path(r) for r in args.runs])

    print(f"[dataset-audit] dataset_id {mf.dataset_id[:16]}  "
          f"records {len(mf.records)}  rejected {len(mf.rejected())}")
    print(f"[dataset-audit] groups: " +
          ", ".join(f"{g}={s}" for g, s in sorted(mf.groups.items())))
    cov = report["coverage"]
    for split, c in sorted(cov.items()):
        print(f"[dataset-audit] {split:6s} frames={c['n_frames']:4d} "
              f"road_ok={c['road_valid_frames']:4d} "
              f"paint_ok={c['paint_valid_frames']:4d} "
              f"trainable={c['trainable_frames']:4d} "
              f"masked_line_px={c['line_masked_px']}")
        for reason, n in list(c.get("unknown_reasons", {}).items())[:2]:
            print(f"            UNKNOWN x{n}: {reason}")
    a = report["audit"]
    print(f"[dataset-audit] group_overlap={a['group_overlap']['n']} "
          f"content_overlap={a['content_overlap']['n']} "
          f"exposure_overlap={a['exposure_overlap']['n']} "
          f"(checked={a['exposure_overlap']['checked']})")
    if report["consumed_sets_in_final"]:
        print(f"[dataset-audit] REFUSED: {len(report['consumed_sets_in_final'])} "
              f"frames of already-consumed sets were assigned to the final set")
    rt = report["road_truth"]
    print(f"[dataset-audit] road truth: frames={rt['n_frames']} "
          f"bad_road_frames={rt['bad_frames']} "
          f"sky_rule_unchecked={rt['sky_unchecked']}")
    for reason, n in sorted(rt["by_reason"].items(), key=lambda kv: -kv[1])[:6]:
        print(f"            bad road x{n}: {reason}")
    for row in rt["bad"][:4]:
        print(f"            e.g. {row['path']}: {row['reason']}")
    for n in report["notes"]:
        print(f"[dataset-audit] note: {n}")
    if args.digest_scan:
        cd = report["content_digests"]
        print(f"[dataset-audit] content digests: {cd['n_frames']} frames, "
              f"{cd['n_unique_images']} unique, "
              f"{cd['n_duplicate_groups']} duplicate groups")
    # 退出码：以下任一情况不通过
    requested = [g for g in args.dev_group + args.final_group]
    missing_groups = [g for g in requested
                      if any(f"requested group {g!r} is not in the data" in n
                             for n in report["notes"])]
    failures = []
    if not mf.records:
        failures.append("no frame was read (an empty collection is not a pass)")
    elif not rt["n_frames"]:
        # 有记录、但全被清单拒绝（内容冲突、没有地图身份等）：没有一帧能查
        # 路面真值，这同样不是通过
        failures.append("no frame could be checked for road truth "
                        f"({len(mf.records)} of {len(mf.records)} "
                        "were rejected by the manifest)")
    if missing_groups:
        failures.append(f"requested group(s) not in the data: {missing_groups}")
    if a["group_overlap"]["n"]:
        failures.append(f"{a['group_overlap']['n']} group(s) appear in more than one set")
    if a["content_overlap"]["n"]:
        failures.append(f"{a['content_overlap']['n']} image(s) appear in more than one set")
    if report["consumed_sets_in_final"]:
        failures.append("frames of already-consumed sets were assigned to the final set")
    if rt["bad_frames"]:
        failures.append(f"{rt['bad_frames']} frame(s) cannot be used as road truth")
    report["verdict"] = {"ok": not failures, "failures": failures}
    for f in failures:
        print(f"[dataset-audit] FAILED: {f}")
    print("[dataset-audit] verdict: "
          + ("PASS" if not failures else "REFUSED"))
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=1, ensure_ascii=False),
                     encoding="utf-8")
        print(f"[dataset-audit] -> {p}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
