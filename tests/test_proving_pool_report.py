# -*- coding: utf-8 -*-
"""训练池产出汇总：矩阵核对、缺格显式化、分区一致性。"""
import importlib.util
import json
from pathlib import Path


def _mod():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "mpp_report", str(root / "scripts" / "m5_proving_pool_report.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(root, site, cell, **fields):
    d = root / site / cell
    d.mkdir(parents=True, exist_ok=True)
    doc = {"schema": "proving_pool_v2", "site": site, "cell": cell}
    doc.update(fields)
    (d / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")


def test_expected_cells_follow_prereg():
    m = _mod()
    assert m.expected_cells("P") == tuple(m.C.P_CELLS)
    for site in m.C.SITES:
        if site != "P":
            assert m.expected_cells(site) == tuple(m.C.CELLS_V2)


def test_collect_and_render_exposes_missing_and_split(tmp_path, monkeypatch):
    m = _mod()
    monkeypatch.setattr(m, "POOL_DIR", tmp_path)
    _write(tmp_path, "S1", "noon_clear", kept=3, source_frames=4, split="train")
    data = m.collect()
    assert data["S1"]["noon_clear"]["status"] == "ok"
    assert data["S1"]["noon_clear"]["kept"] == 3
    # 未写 manifest 的格必须显式标 missing，不能当成 0 帧
    assert data["S1"]["noon_rain"]["status"] == "missing_manifest"
    text = m.render(data)
    assert "missing_manifest" in text
    assert "未达成" in text  # 只有 3 帧，远低于 710


def test_render_flags_split_mismatch(tmp_path, monkeypatch):
    """manifest 里的 split 与站点分区不符要报出来（防误用留出集）。"""
    m = _mod()
    monkeypatch.setattr(m, "POOL_DIR", tmp_path)
    _write(tmp_path, "P", "noon_clear", kept=1, source_frames=1,
           split="train")
    text = m.render(m.collect())
    assert "P/noon_clear: split='train'" in text
