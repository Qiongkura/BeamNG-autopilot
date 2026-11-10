# -*- coding: utf-8 -*-
"""proving 池 → 训练集转换：分区硬门、标签映射、哈希核对。"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def _mod():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "mpp_trainset", str(root / "scripts" / "m5_proving_trainset.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_cell(root: Path, site: str, cell: str, *, split="train", n=2,
               line_value=2, road_value=1):
    d = root / site / cell
    d.mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(n):
        rgb = np.zeros((8, 6, 3), np.uint8)
        line = np.zeros((8, 6), np.uint8)
        road = np.zeros((8, 6), np.uint8)
        line[2, 2] = line_value
        road[:, :4] = road_value
        name = f"{site}_{cell}_{i:04d}.npz"
        np.savez_compressed(d / name, rgb=rgb, line=line, road=road)
        frames.append({"file": name, "sha256": _sha(d / name)})
    (d / "manifest.json").write_text(json.dumps({
        "schema": "proving_pool_v2", "site": site, "cell": cell,
        "split": split, "frames": frames}), encoding="utf-8")
    return d


def _sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture()
def pool(tmp_path, monkeypatch):
    m = _mod()
    monkeypatch.setattr(m, "POOL_DIR", tmp_path)
    monkeypatch.setattr(m, "expected_cells", lambda site: ("noon_clear",))
    return m, tmp_path


def test_convert_label_mapping(pool, tmp_path):
    m, root = pool
    d = _make_cell(root, "S1", "noon_clear")
    items, _skipped, problems = m.collect_frames(["S1"])
    assert problems == []
    assert len(items) == 2
    out = m.convert(items[0], tmp_path / "out.npz")
    z = np.load(tmp_path / "out.npz", allow_pickle=True)
    label = z["label"]
    assert set(np.unique(label).tolist()) <= {0, 1, 2}
    assert label[2, 2] == 2          # line wins over road
    assert label[0, 0] == 1          # road
    assert label[0, 5] == 0          # neither
    assert z["site"] == "S1" and z["cell"] == "noon_clear"
    assert out["line_px"] == 1


def test_holdout_site_is_refused(pool):
    m, root = pool
    _make_cell(root, "P", "noon_clear")
    _items, _skipped, problems = m.collect_frames(["P"])
    assert any("不是 train 分区" in p for p in problems)


def test_missing_split_is_refused(pool):
    """缺 split 说明还没重导出——不能猜，直接拒绝。"""
    m, root = pool
    _make_cell(root, "S1", "noon_clear", split=None)
    _items, _skipped, problems = m.collect_frames(["S1"])
    assert any("split=None" in p for p in problems)


def test_hash_mismatch_is_refused(pool):
    m, root = pool
    d = _make_cell(root, "S1", "noon_clear")
    doc = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    doc["frames"][0]["sha256"] = "0" * 64
    (d / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")
    _items, _skipped, problems = m.collect_frames(["S1"])
    assert any("sha256 不符" in p for p in problems)


def test_cli_refuses_nonempty_out(pool, tmp_path, monkeypatch):
    m, root = pool
    _make_cell(root, "S1", "noon_clear")
    out = tmp_path / "out"
    out.mkdir()
    (out / "frame_00000.npz").write_bytes(b"x")
    monkeypatch.setattr("sys.argv", ["x", "--out", str(out)])
    with pytest.raises(SystemExit):
        m.main()


def test_eval_purpose_takes_holdout_only(pool):
    """P 折评测集：只收 holdout，train 站点不得混入。"""
    m, root = pool
    _make_cell(root, "P", "noon_clear", split="holdout")
    _make_cell(root, "S1", "noon_clear", split="train")
    items, _skipped, problems = m.collect_frames(["P"], purpose="eval")
    assert problems == []
    assert {it[0] for it in items} == {"P"}
    _items, _skipped, problems = m.collect_frames(["S1"], purpose="eval")
    assert any("不是 holdout 分区" in p for p in problems)


def test_output_layout_train_flat_eval_per_cell(tmp_path):
    """train 一域一个 run 目录（1:1 权重靠这个）；eval 按格分目录可取子集。"""
    m = _mod()
    flat = m.output_path(tmp_path, "train", "S1", "noon_clear", 3)
    assert flat == tmp_path / "frame_00003.npz"
    nested = m.output_path(tmp_path, "eval", "P", "night_clear", 3)
    assert nested == tmp_path / "P" / "night_clear" / "frame_00003.npz"


def test_flat_layout_does_not_collide_across_cells(pool, tmp_path, monkeypatch):
    """回归：平铺布局按格重置下标会让两个格写同名文件（57→18 帧）。

    用 CLI 路径跑两个格，必须得到 2+2=4 个不同文件名。
    """
    m, root = pool
    monkeypatch.setattr(m, "expected_cells", lambda site: ("noon_clear", "noon_rain"))
    _make_cell(root, "S1", "noon_clear", n=2)
    _make_cell(root, "S1", "noon_rain", n=2)
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["x", "--out", str(out), "--sites", "S1"])
    assert m.main() == 0
    files = sorted(p.name for p in out.glob("frame_*.npz"))
    assert len(files) == 4, files
    doc = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert len({it["file"] for it in doc["items"]}) == 4


def test_eval_layout_writes_nested_and_allows_same_basename(pool, tmp_path, monkeypatch):
    """eval 每格从 0 编号、文件名跨格重名是正常的，唯一性看相对路径。"""
    m, root = pool
    monkeypatch.setattr(m, "expected_cells", lambda site: ("noon_rain", "night_clear"))
    _make_cell(root, "P", "noon_rain", n=2, split="holdout")
    _make_cell(root, "P", "night_clear", n=1, split="holdout")
    out = tmp_path / "evalout"
    monkeypatch.setattr("sys.argv", ["x", "--out", str(out), "--sites", "P",
                                     "--purpose", "eval"])
    assert m.main() == 0
    assert (out / "P" / "noon_rain" / "frame_00000.npz").is_file()
    assert (out / "P" / "night_clear" / "frame_00000.npz").is_file()
    doc = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert doc["purpose"] == "eval" and doc["split"] == "holdout"
    assert len({it["rel"] for it in doc["items"]}) == 3
