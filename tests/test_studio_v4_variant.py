# -*- coding: utf-8 -*-
"""工作台的 V4 档位（预注册 §11.5 / §11.7）。

V4 引入了 CeyMo 符号监督，RLMD 的 ``arrow_or_symbol`` 0.0803 -> 0.2062、
``crosswalk_or_stop`` 0.4343 -> 0.4885，**但两项都没达到 §11.5 冻结的
0.25 / 0.50**，因此 V4 未通过验收、不晋级。把它挂进下拉框的目的是能
逐张对比"符号监督进来之后改善了多少"，不是宣布它可用。

这里守三件事：

1. `v4` 档位必须真的加载 `cn_road_v4_s43/best.pt`；
2. V3c 仍是外测标线最好的臂，`stage8` 仍是默认合规旗舰——V4 不得插到它们前面；
3. 下拉标签必须写明"未过验收"，否则一个 6/8 的臂会被读成新旗舰。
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
    DEFAULT_V4_CKPT,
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


def test_default_v4_path_points_at_the_v4_arm():
    assert DEFAULT_V4_CKPT.parent.name == "cn_road_v4_s43"
    assert DEFAULT_V4_CKPT.name == "best.pt"
    assert DEFAULT_V4_CKPT != default_flagship_ckpt()
    assert DEFAULT_V4_CKPT != DEFAULT_V3C_CKPT


def test_v4_variant_serves_the_v4_weights(tmp_path: Path):
    flagship = _dummy_ckpt(tmp_path / "flagship.pt", fpn_channels=32)
    v4 = _dummy_ckpt(tmp_path / "cn_road_v4_s43" / "best.pt", fpn_channels=64)
    from fastapi.testclient import TestClient
    app = create_studio_app(cq_ckpt=flagship, v4_ckpt=v4,
                            legacy_ckpt=tmp_path / "none_legacy.pt",
                            models_dir=tmp_path, viz_dir=tmp_path / "viz")
    r = _post_recognize(TestClient(app), "v4")
    assert r.status_code == 200, r.text
    payload = r.json()
    assert payload["model_arm"] == "cn_road_v4_s43", payload
    assert payload["model_variant"] == "v4"
    assert "cn_road_v4_s43" in payload["model_info"]


def test_v4_does_not_displace_stage8_or_v3c_ordering(tmp_path: Path):
    """V4 未过验收，不得排在合规旗舰或外测最好的 V3c 之前。"""
    flagship = _dummy_ckpt(tmp_path / "stage8_realfull_s43" / "best.pt")
    v3c = _dummy_ckpt(tmp_path / "cn_road_v3c_s43" / "best.pt", fpn_channels=48)
    v4 = _dummy_ckpt(tmp_path / "cn_road_v4_s43" / "best.pt", fpn_channels=64)
    from fastapi.testclient import TestClient
    app = create_studio_app(cq_ckpt=flagship, v3c_ckpt=v3c, v4_ckpt=v4,
                            legacy_ckpt=tmp_path / "none_legacy.pt",
                            models_dir=tmp_path, viz_dir=tmp_path / "viz")
    html = TestClient(app).get("/").text
    assert html.index('value="stage8"') < html.index('value="v3c"')
    assert html.index('value="v3c"') < html.index('value="v4"')
    # 6/8 的臂必须在标签上自曝未过验收
    opt = html[html.index('value="v4"'):]
    label = opt[: opt.index("</option>")]
    assert "未过验收" in label, label


def test_missing_v4_weights_fall_back_but_report_the_real_arm(tmp_path: Path):
    flagship = _dummy_ckpt(tmp_path / "stage8_realfull_s43" / "best.pt")
    from fastapi.testclient import TestClient
    app = create_studio_app(cq_ckpt=flagship,
                            v4_ckpt=tmp_path / "cn_road_v4_s43" / "absent.pt",
                            legacy_ckpt=tmp_path / "none_legacy.pt",
                            models_dir=tmp_path, viz_dir=tmp_path / "viz")
    r = _post_recognize(TestClient(app), "v4")
    assert r.status_code == 200, r.text
    payload = r.json()
    assert payload["model_variant"] == "flagship"
    assert payload["model_arm"] == "stage8_realfull_s43"
    assert "cn_road_v4_s43" not in payload["model_info"]
