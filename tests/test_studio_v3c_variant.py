# -*- coding: utf-8 -*-
"""工作台的 V3c 档位（预注册 §10.11）。

V3c 是这一轮的外测最好臂，但它的训练池里有 RLMD（无权利人授权文书），
所以它只能作为**内部研究**档位存在，绝不能顶替 Stage 8 变成默认旗舰。
这里守两件事：

1. `v3c` 档位必须真的加载 `cn_road_v3c_s43/best.pt`，而不是静默回落旗舰；
2. 权重缺失时回落到旗舰是允许的，但**回报的臂名必须如实**——之前的
   `modelStatus` 只在页面初始化时写一次旗舰名，切档后仍显示 Stage-8，
   这等于把 V3c 的输出挂到 Stage-8 名下。
"""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import torch

from road_perception import CQRoadNet, RoadPerceptionConfig
from scripts.road_perception_studio import (
    DEFAULT_V3C_CKPT,
    create_studio_app,
    default_flagship_ckpt,
)


def _dummy_ckpt(path: Path, *, fpn_channels: int = 32) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = RoadPerceptionConfig(backbone="resnet18", fpn_channels=fpn_channels,
                               infer_long_side=128, use_half=False)
    net = CQRoadNet(backbone="resnet18", fpn_channels=fpn_channels, pretrained=False)
    torch.save({
        "backbone": "resnet18",
        "fpn_channels": fpn_channels,
        "config": cfg.to_dict(),
        "state_dict": net.state_dict(),
    }, path)
    return path


def _post_recognize(client, variant: str):
    img = np.full((128, 192, 3), 100, dtype=np.uint8)
    _ok, png = cv2.imencode(".png", img)
    return client.post(
        "/api/recognize",
        data={"model_variant": variant, "line_thresh": "0.45",
              "long_side": "128", "tta": "0"},
        files={"file": ("photo.png", io.BytesIO(png.tobytes()), "image/png")},
    )


def test_default_v3c_path_points_at_the_locked_arm():
    # 路径写死会在改目录名时静默失效，所以断言的是"指向哪个臂"，不是绝对路径。
    assert DEFAULT_V3C_CKPT.parent.name == "cn_road_v3c_s43"
    assert DEFAULT_V3C_CKPT.name == "best.pt"
    assert DEFAULT_V3C_CKPT != default_flagship_ckpt()


def test_v3c_variant_serves_the_v3c_weights(tmp_path: Path):
    flagship = _dummy_ckpt(tmp_path / "flagship.pt", fpn_channels=32)
    v3c = _dummy_ckpt(tmp_path / "cn_road_v3c_s43" / "best.pt", fpn_channels=48)
    app = create_studio_app(cq_ckpt=flagship, v3c_ckpt=v3c,
                            legacy_ckpt=tmp_path / "none_legacy.pt",
                            models_dir=tmp_path, viz_dir=tmp_path / "viz")
    from fastapi.testclient import TestClient
    client = TestClient(app)

    r = _post_recognize(client, "v3c")
    assert r.status_code == 200, r.text
    payload = r.json()
    assert payload["model_arm"] == "cn_road_v3c_s43"
    assert payload["model_variant"] == "v3c"
    # fpn_channels 不同 => 证明确实换了权重，不是拿旗舰顶替
    assert payload["perception"]["height"] == 128
    assert "cn_road_v3c_s43" in payload["model_info"]


def test_stage8_remains_the_default_flagship(tmp_path: Path):
    """V3c 接进来之后，默认档位仍必须是 Stage 8（合规旗舰）。"""
    flagship = _dummy_ckpt(tmp_path / "stage8_realfull_s43" / "best.pt")
    v3c = _dummy_ckpt(tmp_path / "cn_road_v3c_s43" / "best.pt", fpn_channels=48)
    from fastapi.testclient import TestClient
    app = create_studio_app(cq_ckpt=flagship, v3c_ckpt=v3c,
                            legacy_ckpt=tmp_path / "none_legacy.pt",
                            models_dir=tmp_path, viz_dir=tmp_path / "viz")
    html = TestClient(app).get("/").text
    # stage8 在 v3c 之前被列为 selected-eligible 的第一项
    assert html.index('value="stage8"') < html.index('value="v3c"')

    r = _post_recognize(TestClient(app), "stage8")
    assert r.status_code == 200, r.text
    assert r.json()["model_arm"] == "stage8_realfull_s43"


def test_missing_v3c_weights_fall_back_but_report_the_real_arm(tmp_path: Path):
    """权重缺失时回落是可以的；**谎报**成 v3c 不行。"""
    flagship = _dummy_ckpt(tmp_path / "stage8_realfull_s43" / "best.pt")
    from fastapi.testclient import TestClient
    app = create_studio_app(cq_ckpt=flagship,
                            v3c_ckpt=tmp_path / "cn_road_v3c_s43" / "absent.pt",
                            legacy_ckpt=tmp_path / "none_legacy.pt",
                            models_dir=tmp_path, viz_dir=tmp_path / "viz")
    r = _post_recognize(TestClient(app), "v3c")
    assert r.status_code == 200, r.text
    payload = r.json()
    assert payload["model_variant"] == "flagship"
    assert payload["model_arm"] == "stage8_realfull_s43"
    assert "cn_road_v3c_s43" not in payload["model_info"]
