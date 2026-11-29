# -*- coding: utf-8 -*-
"""Stage 4c 资格化标记：按冻结规则（训练 kept ≥710，v2 第一阶段
预算）给新池代 manifest 写 training_qualified 与判定记录。

只读统计 + manifest 单字段写入；不改池帧、不改门、不改协议。
预注册：T16_POOL_REEXPORT_STAGE4C_PREREG_20261114.md §3。
"""
import json
import pathlib

ROOT = pathlib.Path(r"I:\projects\beamng-autopilot")
POOL = ROOT / "logs" / "m5_seg" / "proving_pool"
BUDGET_TRAIN = 710
TRAIN_SITES = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9")


def main() -> None:
    train_kept = 0
    holdout_kept = 0
    manifests = []
    for site in TRAIN_SITES + ("P",):
        sd = POOL / site
        if not sd.is_dir():
            continue
        for cd in sorted(sd.iterdir()):
            mf = cd / "manifest.json"
            if not mf.is_file():
                continue
            m = json.loads(mf.read_text(encoding="utf-8"))
            if (m.get("gates") or {}).get("gate_protocol") != "stage4b":
                continue
            kept = int(m.get("kept") or 0)
            manifests.append((mf, m, site, kept))
            if site == "P":
                holdout_kept += kept
            else:
                train_kept += kept
    qualified = train_kept >= BUDGET_TRAIN
    print(f"train_kept={train_kept} holdout_kept={holdout_kept} "
          f"budget={BUDGET_TRAIN} qualified={qualified}")
    decision = {
        "rule": "stage4c: train split kept >= 710 (v2 first-stage budget)",
        "train_kept": train_kept,
        "holdout_kept": holdout_kept,
        "budget": BUDGET_TRAIN,
        "qualified": qualified,
        "protocol": "stage4b",
    }
    for mf, m, site, kept in manifests:
        m["training_qualified"] = bool(qualified)
        m["qualification"] = decision
        mf.write_text(json.dumps(m, ensure_ascii=False, indent=1),
                      encoding="utf-8")
    print(f"updated {len(manifests)} manifests")


if __name__ == "__main__":
    main()
