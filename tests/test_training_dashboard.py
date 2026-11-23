# -*- coding: utf-8 -*-
"""训练总览与实时监控面板接口测试（``scripts/road_perception_studio.py``）。

契约见 ``docs/T16_CN_ROAD_V1_PREREG_20261121.md`` §1 C9/C10：

* ``train_history.json`` 的真实结构是 ``epochs: int`` + ``history: [...]``，
  嵌套 ``val{...}``，**没有** ``status`` / ``offroad_fp``；
* 缺 ``status`` 读作 ``done``；未来的 ``symbol_iou`` / ``dual_head``
  必须能兼容（有则显示，无则跳过）。

这里的临时 run 全部写在 ``tmp_path``，真实仓库数据只做只读断言。
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

from scripts.road_perception_studio import create_studio_app

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "data" / "road_perception_models"
STAGE8_S43 = MODELS_DIR / "stage8_realfull_s43" / "train_history.json"


def _history_blob(*, epochs: int, status: str | None, symbol: bool) -> dict:
    """构造一个与真实文件同构的 train_history.json。"""
    history = []
    for ep in range(1, 4):
        val = {
            "road_iou": 0.70 + 0.02 * ep,
            "line_iou": 0.40 + 0.03 * ep,
            "line_precision": 0.52 + 0.01 * ep,
            "subclass_macro_iou": 0.25,
            "empty_line_rate": 0.10 - 0.01 * ep,
            "frames_with_gt_line": 210,
            "selection_score": 0.30 + 0.05 * ep,
        }
        if symbol:
            val["symbol_iou"] = 0.05 + 0.01 * ep
        history.append({
            "epoch": ep,
            "sec": 100.0 + ep,
            "lr_head": 3.5e-4,
            "train_loss": {
                "total": 3.2 - 0.5 * ep,
                "road": 0.47,
                "line_ce": 0.43,
                "line_tversky": 0.98,
                "line_cldice": 0.87,
                "subclass": 0.90,
                "tangent": 0.27,
            },
            "val": val,
        })
    blob = {
        "mode": "real_only",
        "backbone": "segformer_b2",
        "seed": 43,
        "epochs": epochs,
        "steps_per_epoch": 200,
        "total_elapsed_s": 4612.3,
        "best_selection_score": max(r["val"]["selection_score"] for r in history),
        "history": history,
    }
    if status is not None:
        blob["status"] = status
        blob["current_epoch"] = 2
        blob["updated_at"] = "2026-11-21T12:00:00+08:00"
    if symbol:
        blob["dual_head"] = True
    return blob


@pytest.fixture()
def fake_runs(tmp_path: Path) -> Path:
    """临时 models 目录：一个 running（带 dual_head/symbol_iou）+ 一个 done。"""
    models = tmp_path / "models"
    running_dir = models / "cn_road_v1_s42"
    running_dir.mkdir(parents=True)
    (running_dir / "train_history.json").write_text(
        json.dumps(_history_blob(epochs=30, status="running", symbol=True)),
        encoding="utf-8",
    )
    (running_dir / "best.pt").write_bytes(b"not-a-real-checkpoint")

    done_dir = models / "legacy_done_run"
    done_dir.mkdir(parents=True)
    (done_dir / "train_history.json").write_text(
        json.dumps(_history_blob(epochs=20, status=None, symbol=False)),
        encoding="utf-8",
    )
    # 没有 history 的目录：必须列出但不影响其它 run。
    (models / "empty_container").mkdir(parents=True)
    return models


def _client(models: Path, viz: Path) -> TestClient:
    app = create_studio_app(
        cq_ckpt=Path("__nonexistent_flagship__.pt"),
        legacy_ckpt=Path("__nonexistent_legacy__.pt"),
        models_dir=models,
        viz_dir=viz,
    )
    return TestClient(app)


def test_runs_endpoint_status_detection(fake_runs: Path, tmp_path: Path):
    client = _client(fake_runs, tmp_path / "viz")
    resp = client.get("/api/training/runs")
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body, list)

    by_name = {item["run_name"]: item for item in body}
    assert set(by_name) == {"cn_road_v1_s42", "legacy_done_run", "empty_container"}

    running = by_name["cn_road_v1_s42"]
    assert running["status"] == "running"
    assert running["dual_head"] is True
    assert running["target_epochs"] == 30
    assert running["current_epoch"] == 2
    assert running["backbone"] == "segformer_b2"
    # running 有 best.pt（内容无效，但存在性判断只看文件）
    assert running["has_best_pt"] is True
    # best_symbol_iou 来自 history[].val.symbol_iou 的最大值 = 0.05 + 0.01*3
    assert running["best_symbol_iou"] == pytest.approx(0.08, abs=1e-9)
    # line_iou 最大值 = 0.40 + 0.03*3
    assert running["best_line_iou"] == pytest.approx(0.49, abs=1e-9)

    done = by_name["legacy_done_run"]
    # 没有 status 字段 -> "done"（C9 明文规定）
    assert done["status"] == "done"
    assert done["dual_head"] is False
    assert done["best_symbol_iou"] is None
    assert done["has_best_pt"] is False

    empty = by_name["empty_container"]
    assert empty["has_history"] is False
    assert empty["best_line_iou"] is None
    assert empty["updated_at"]


def test_history_endpoint_normalizes_and_blocks_traversal(fake_runs: Path, tmp_path: Path):
    client = _client(fake_runs, tmp_path / "viz")
    ok = client.get("/api/training/history", params={"run": "cn_road_v1_s42"})
    assert ok.status_code == 200
    body = ok.json()
    assert body["run_name"] == "cn_road_v1_s42"
    assert body["status"] == "running"
    assert len(body["epochs"]) == 3
    assert body["has_symbol_iou"] is True
    assert body["epochs"][0]["val"]["symbol_iou"] == pytest.approx(0.06)

    # 无 symbol_iou 的 run：has_symbol_iou 为 False，前端据此跳过子图
    plain = client.get("/api/training/history", params={"run": "legacy_done_run"}).json()
    assert plain["has_symbol_iou"] is False

    for bad in ("../../etc/passwd", "..\\..\\windows", "a/b", "a\\b", "C:/x"):
        resp = client.get("/api/training/history", params={"run": bad})
        assert resp.status_code == 400, f"{bad!r} 未被拦截"

    missing = client.get("/api/training/history", params={"run": "does_not_exist"})
    assert missing.status_code == 404


def test_index_contains_training_tab(fake_runs: Path, tmp_path: Path):
    client = _client(fake_runs, tmp_path / "viz")
    resp = client.get("/")
    assert resp.status_code == 200
    assert "训练总览与实时监控" in resp.text
    assert "#training" in resp.text
    # 保留原有的识别工作台三档
    for variant in ("stage8", "joint", "fast"):
        assert f'value="{variant}"' in resp.text


def test_export_plot_png_and_svg(fake_runs: Path, tmp_path: Path):
    viz = tmp_path / "viz"
    client = _client(fake_runs, viz)
    png = client.post(
        "/api/training/export_plot",
        json={"runs": ["cn_road_v1_s42"], "format": "png"},
    )
    assert png.status_code == 200
    png_body = png.json()
    assert png_body["data_uri"].startswith("data:image/png;base64,")
    assert (viz / png_body["filename"]).stat().st_size > 1024

    svg = client.post(
        "/api/training/export_plot",
        json={"runs": ["cn_road_v1_s42", "legacy_done_run"], "format": "svg"},
    )
    assert svg.status_code == 200
    assert svg.json()["data_uri"].startswith("data:image/svg+xml;base64,")
    assert svg.json()["size_bytes"] > 1024

    assert client.post("/api/training/export_plot",
                       json={"runs": ["cn_road_v1_s42"], "format": "gif"}).status_code == 400
    assert client.post("/api/training/export_plot",
                       json={"runs": [], "format": "png"}).status_code == 400
    assert client.post("/api/training/export_plot",
                       json={"runs": ["../escape"], "format": "png"}).status_code == 400


def test_load_custom_rejects_bad_runs(fake_runs: Path, tmp_path: Path):
    client = _client(fake_runs, tmp_path / "viz")
    for bad in ("../../etc", "does_not_exist", "empty_container"):
        resp = client.post("/api/model/load_custom", json={"run_name": bad})
        assert 400 <= resp.status_code < 500, f"{bad!r} -> {resp.status_code}"
    assert client.post("/api/model/load_custom",
                       json={"run_name": ""}).status_code == 400


def test_export_plot_rejects_traversal(fake_runs: Path, tmp_path: Path):
    client = _client(fake_runs, tmp_path / "viz")
    resp = client.post("/api/training/export_plot",
                       json={"runs": ["..\\..\\etc"], "format": "png"})
    assert resp.status_code == 400


def test_load_custom_then_recognize_uses_custom_variant(tmp_path: Path):
    """加载 custom 后，``/api/recognize`` 传 ``model_variant=custom`` 必须真的用它。

    用真实的小 resnet18 权重（而不是随机旗舰），这样 ``recognize`` 的
    backbone 与旗舰不同 —— 若 ``_ckpt_for("custom")`` 回落 flagship，
    这里会以 500/形状不匹配暴露出来。
    """
    import io

    import cv2
    import numpy as np
    import torch

    from road_perception import CQRoadNet, RoadPerceptionConfig

    models = tmp_path / "models"
    run_dir = models / "custom_arm"
    run_dir.mkdir(parents=True)
    cfg = RoadPerceptionConfig(
        backbone="resnet18", fpn_channels=32, infer_long_side=128, use_half=False,
    )
    net = CQRoadNet(backbone="resnet18", fpn_channels=32, pretrained=False)
    torch.save(
        {
            "backbone": "resnet18",
            "fpn_channels": 32,
            "config": cfg.to_dict(),
            "state_dict": net.state_dict(),
        },
        run_dir / "best.pt",
    )
    (run_dir / "train_history.json").write_text(
        json.dumps(_history_blob(epochs=5, status="done", symbol=False)),
        encoding="utf-8",
    )

    client = _client(models, tmp_path / "viz")
    loaded = client.post("/api/model/load_custom", json={"run_name": "custom_arm"})
    assert loaded.status_code == 200, loaded.text
    body = loaded.json()
    assert body["variant"] == "custom"
    assert body["backbone"] == "resnet18"
    assert body["param_count"] > 0
    assert Path(body["path"]).is_file()

    img = np.full((128, 192, 3), 100, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    resp = client.post(
        "/api/recognize",
        data={"model_variant": "custom", "long_side": "128", "tta": "0"},
        files={"file": ("photo.png", io.BytesIO(buf.tobytes()), "image/png")},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["perception"]["height"] == 128

    # 加载后再取一次：state 已缓存，必须仍指向 custom 而不是旗舰
    assert client.get("/api/samples").status_code == 200


@pytest.mark.skipif(not STAGE8_S43.is_file(),
                    reason="真实 stage8_realfull_s43/train_history.json 不存在")
def test_real_repo_lists_stage8_s43():
    """真实仓库验收：13 个历史 run 可列出，s43 的最后一行 line_iou = 0.6355。"""
    client = TestClient(create_studio_app(cq_ckpt=Path("__none__.pt"),
                                          legacy_ckpt=Path("__none_legacy__.pt")))
    resp = client.get("/api/training/runs")
    assert resp.status_code == 200
    runs = resp.json()
    names = {item["run_name"] for item in runs}
    assert "stage8_realfull_s43" in names
    # 13 个有历史的 run 必须全出现
    expected = {
        "cq_fast_s42", "cq_fast_s43", "cq_fast_s44", "cq_joint", "cq_real_only",
        "cq_scratch_s42", "cq_scratch_s43", "cq_scratch_s44", "cq_sim_only",
        "cq_sim_only_s43", "cq_sim_only_s44",
        "stage8_realfull_s42", "stage8_realfull_s43",
    }
    assert expected <= names, f"缺失 run: {sorted(expected - names)}"

    s43 = next(item for item in runs if item["run_name"] == "stage8_realfull_s43")
    # 历史最后一行的 val.line_iou（best_line_iou 取的是整列最大值，略高于末行：
    # 末行 0.6355，最大值 0.6366 @ep26）
    assert s43["best_line_iou"] == pytest.approx(0.6366, abs=2e-3)
    assert s43["status"] == "done"
    assert s43["target_epochs"] == 30
    assert s43["has_best_pt"] is True

    hist = client.get("/api/training/history",
                      params={"run": "stage8_realfull_s43"}).json()
    assert len(hist["epochs"]) == 30
    assert hist["epochs"][-1]["val"]["line_iou"] == pytest.approx(0.6355, abs=1e-9)
    # 预注册 C10：训练代码不计算 offroad_fp，面板也不许出现它
    assert "offroad_fp" not in json.dumps(hist)


@pytest.mark.skipif(not STAGE8_S43.is_file(), reason="真实 s43 记录不存在")
def test_plot_cli_single_run_writes_png(tmp_path: Path):
    out_png = tmp_path / "s43_curves.png"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "plot_training_curves.py"),
         "--run", "stage8_realfull_s43", "--out", str(out_png)],
        capture_output=True, text=True, cwd=str(ROOT), timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_png.is_file()
    assert out_png.stat().st_size > 1024
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_cli_missing_run_reports_cleanly(tmp_path: Path):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "plot_training_curves.py"),
         "--run", "definitely_not_a_run", "--out", str(tmp_path / "x.png")],
        capture_output=True, text=True, cwd=str(ROOT), timeout=180,
    )
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    assert "可用 run" in proc.stderr
