# -*- coding: utf-8 -*-
"""单图识别 CLI ``recognize_road.py`` 与交互式工作台 ``road_perception_studio.py`` 接口测试。"""
from __future__ import annotations

import io
import json
from pathlib import Path
import cv2
from fastapi.testclient import TestClient
import numpy as np
import torch

from road_perception import CQRoadNet, RoadPerceptionConfig
import scripts.recognize_road as cli_mod
from scripts.road_perception_studio import create_studio_app


def _make_dummy_ckpt(path: Path) -> Path:
    cfg = RoadPerceptionConfig(backbone="resnet18", fpn_channels=32, infer_long_side=128, use_half=False)
    net = CQRoadNet(backbone="resnet18", fpn_channels=32, pretrained=False)
    torch.save(
        {
            "backbone": "resnet18",
            "fpn_channels": 32,
            "config": cfg.to_dict(),
            "state_dict": net.state_dict(),
        },
        path,
    )
    return path


def test_recognize_road_cli_end_to_end(tmp_path: Path):
    ckpt = _make_dummy_ckpt(tmp_path / "dummy.pt")
    img_dir = tmp_path / "in_photos"
    img_dir.mkdir()
    canvas = np.full((160, 220, 3), 75, dtype=np.uint8)
    cv2.line(canvas, (30, 150), (95, 60), (240, 240, 240), 4)
    cv2.imwrite(str(img_dir / "street.jpg"), canvas)

    out_dir = tmp_path / "out"
    rc = cli_mod.main([
        "--input", str(img_dir),
        "--out", str(out_dir),
        "--checkpoint", str(ckpt),
        "--long-side", "128",
    ])
    assert rc == 0
    assert (out_dir / "street_overlay.png").is_file()
    assert (out_dir / "street_quad.png").is_file()
    summary = json.loads((out_dir / "recognition_summary.json").read_text(encoding="utf-8"))
    assert summary["count"] == 1


def test_studio_fastapi_upload_and_index(tmp_path: Path):
    ckpt = _make_dummy_ckpt(tmp_path / "studio_dummy.pt")
    app = create_studio_app(cq_ckpt=ckpt, legacy_ckpt=tmp_path / "nonexistent_legacy.pt")
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "CQ-RoadNet" in r_home.text

    r_samples = client.get("/api/samples")
    assert r_samples.status_code == 200
    assert "resnet18" in r_samples.json()["model_info"]

    img = np.full((128, 192, 3), 100, dtype=np.uint8)
    _ok, png_bytes = cv2.imencode(".png", img)
    resp = client.post(
        "/api/recognize",
        data={"line_thresh": "0.45", "long_side": "128", "tta": "0"},
        files={"file": ("photo.png", io.BytesIO(png_bytes.tobytes()), "image/png")},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["overlay_b64"].startswith("data:image/png;base64,")
    assert payload["quad_b64"].startswith("data:image/png;base64,")
    assert payload["perception"]["height"] == 128


def test_recognize_road_video_stream_end_to_end(tmp_path: Path):
    ckpt = _make_dummy_ckpt(tmp_path / "vid_dummy.pt")
    vid_p = tmp_path / "drive_clip.mp4"
    writer = cv2.VideoWriter(str(vid_p), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (160, 120))
    for i in range(4):
        frm = np.full((120, 160, 3), 80 + i * 5, dtype=np.uint8)
        writer.write(frm)
    writer.release()

    out_dir = tmp_path / "vid_out"
    rc = cli_mod.main([
        "--input", str(vid_p),
        "--out", str(out_dir),
        "--checkpoint", str(ckpt),
        "--long-side", "128",
        "--no-paint-fill",
    ])
    assert rc == 0
    assert (out_dir / "drive_clip_recognized.mp4").is_file()
    rep = json.loads((out_dir / "drive_clip_video_summary.json").read_text(encoding="utf-8"))
    assert rep["frames_processed"] == 4
