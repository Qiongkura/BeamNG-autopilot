# -*- coding: utf-8 -*-
"""工作台视频流识别（Phase 3-A 模块 2）。

守五件事：

1. **端到端真的产出可读 MP4**：上传 → 排队 → 进度 → 取文件，最后用
   ``cv2.VideoCapture`` 读回来，帧数对得上且不是全黑空帧。只断言"接口返回
   200"是不够的——编码器退回 ``mp4v`` 或写到一半关闭都会让接口照样 200，
   而文件其实是坏的。
2. **job_id 不能拿来做路径**：``job_id`` 会被拼进文件路径，必须先过
   ``^[a-f0-9]{12}$``。路径穿越请求必须被拒，绝不能读到输出目录以外的文件。
3. **扩展名白名单**：非视频文件不能进推理循环。
4. **取消不能把面板弄挂**：取消后状态必须收敛到终态，未完成的半截文件必须
   被清掉（否则前端会把半截 mp4 当成品播放）。
5. **既有页面零回归**：单图页、训练页、Stage-8 默认档、V3c/V4 档位全部照旧。
"""
from __future__ import annotations

import io
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from road_perception import CQRoadNet, RoadPerceptionConfig
from scripts.road_perception_studio import (
    DEFAULT_STAGE8_CKPT,
    DEFAULT_V3C_CKPT,
    DEFAULT_V4_CKPT,
    create_studio_app,
    default_flagship_ckpt,
)

# 视频作业是后台线程 + 子进程编码，等待上限要留够（慢机器上 CPU 推理很贵）。
_JOB_TIMEOUT_S = 240.0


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


def _make_clip(path: Path, n_frames: int = 6, *, fps: float = 25.0,
               size: tuple[int, int] = (192, 128)) -> Path:
    """合成一段带运动的 MP4：每帧底色不同 + 一条随帧右移的亮线。

    有运动才可能在编码/解码环节被抓出"只写入了重复帧"或"时长错"的问题。
    """
    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert vw.isOpened(), "本机 OpenCV 无法写 mp4v，测试环境不成立"
    for i in range(n_frames):
        frame = np.full((h, w, 3), 80 + (i * 5) % 60, dtype=np.uint8)
        x = 20 + (i * 7) % (w - 40)
        frame[h // 2:, x:x + 8] = 225
        vw.write(frame)
    vw.release()
    assert path.is_file() and path.stat().st_size > 0
    return path


def _make_app(tmp_path: Path, *, v3c: bool = False, v4: bool = False):
    flagship = _dummy_ckpt(tmp_path / "stage8_realfull_s43" / "best.pt")
    kwargs: dict = {}
    if v3c:
        kwargs["v3c_ckpt"] = _dummy_ckpt(
            tmp_path / "cn_road_v3c_s43" / "best.pt", fpn_channels=48)
    if v4:
        kwargs["v4_ckpt"] = _dummy_ckpt(
            tmp_path / "cn_road_v4_s43" / "best.pt", fpn_channels=64)
    return create_studio_app(
        cq_ckpt=flagship,
        legacy_ckpt=tmp_path / "none_legacy.pt",
        models_dir=tmp_path,
        viz_dir=tmp_path / "viz",
        **kwargs,
    )


def _post_start(client, clip: Path, **overrides):
    data = {
        "model_variant": "stage8",
        "line_thresh": "0.54",
        "long_side": "128",       # 小分辨率：CPU 上跑得动
        "frame_stride": "1",
        "max_frames": "12",
        "temporal_ema": "0",
        "ema_alpha": "0.55",
        "show_paint": "1",
    }
    data.update({k: str(v) for k, v in overrides.items()})
    with clip.open("rb") as fh:
        return client.post("/api/video/start", data=data,
                           files={"file": (clip.name, fh, "video/mp4")})


def _poll_until_terminal(client, job_id: str) -> dict:
    deadline = time.time() + _JOB_TIMEOUT_S
    status: dict = {}
    while time.time() < deadline:
        resp = client.get(f"/api/video/status/{job_id}")
        assert resp.status_code == 200, resp.text
        status = resp.json()
        if status["status"] in ("done", "failed", "cancelled"):
            return status
        time.sleep(0.25)
    pytest.fail(f"视频作业 {job_id} 在 {_JOB_TIMEOUT_S}s 内没有到终态: {status}")


def test_video_job_end_to_end_produces_playable_mp4(tmp_path: Path):
    """6 帧进 → 6 帧出，且读回来的帧不是空帧。"""
    from fastapi.testclient import TestClient

    client = TestClient(_make_app(tmp_path))
    clip = _make_clip(tmp_path / "clip6.mp4", 6)

    resp = _post_start(client, clip, max_frames=12)
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["status"] == "queued"
    job_id = payload["job_id"]
    assert len(job_id) == 12 and all(c in "0123456789abcdef" for c in job_id), job_id

    status = _poll_until_terminal(client, job_id)
    assert status["status"] == "done", status
    assert status["frames_written"] == 6, status
    assert status["has_file"] is True, status
    assert status["encoder"], "必须报告实际用的编码器"
    assert status["model_arm"] == "stage8_realfull_s43", status

    got = client.get(f"/api/video/file/{job_id}")
    assert got.status_code == 200, got.text
    assert got.headers["content-type"].startswith("video/mp4"), got.headers
    assert len(got.content) > 0

    out_path = tmp_path / "viz" / "video_outputs" / f"{job_id}.mp4"
    assert out_path.is_file(), "输出 mp4 必须落在 video_outputs 下"
    cap = cv2.VideoCapture(str(out_path))
    assert cap.isOpened()
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    assert len(frames) == 6, f"期望 6 帧，实际 {len(frames)}"
    for frame in frames:
        assert frame is not None and frame.size > 0
        assert int(frame.max()) > 0, "解出来是全黑帧，说明编码/颜色转换写坏了"

    # 上传的视频副本只是中间产物，跑完必须清掉（不然每次都在盘上留一份）
    leftovers = list((tmp_path / "viz" / "video_inputs").glob("*"))
    assert leftovers == [], leftovers


def test_video_status_rejects_path_traversal(tmp_path: Path):
    """``job_id`` 会拼进文件路径，任何非 12 位小写十六进制都必须拒绝。"""
    from fastapi.testclient import TestClient

    client = TestClient(_make_app(tmp_path))
    bad_ids = [
        "..%2F..%2Fwin.ini",      # 百分号编码的穿越
        "../../win.ini",
        "ABCDEF012345",           # 大写不在白名单（大小写不敏感 FS 上会撞名）
        "0123456789a",            # 11 位
        "0123456789abc",          # 13 位
        "0123456789az",           # 非十六进制
        "..0123456789",           # 前缀穿越
    ]
    for bad in bad_ids:
        for route in ("status",):
            resp = client.get(f"/api/video/{route}/{bad}")
            assert resp.status_code in (400, 404), (bad, resp.status_code, resp.text)
            # 关键：拒绝发生在读盘之前，响应里不能出现任何文件内容
            assert "win.ini" not in resp.text
        resp = client.post(f"/api/video/cancel/{bad}")
        assert resp.status_code in (400, 404), (bad, resp.status_code, resp.text)
        resp = client.get(f"/api/video/file/{bad}")
        assert resp.status_code in (400, 404), (bad, resp.status_code, resp.text)


def test_video_start_rejects_illegal_extension(tmp_path: Path):
    from fastapi.testclient import TestClient

    client = TestClient(_make_app(tmp_path))
    fake = tmp_path / "not_a_video.txt"
    fake.write_bytes(b"definitely not a video")

    resp = _post_start(client, fake)
    assert resp.status_code == 400, resp.text
    assert "不支持的视频格式" in resp.json()["detail"]

    # 非法帧率步长 / alpha 也要在开跑前拒掉，不进推理循环
    clip = _make_clip(tmp_path / "ok.mp4", 3)
    assert _post_start(client, clip, frame_stride=5).status_code == 400
    assert _post_start(client, clip, ema_alpha=0.0).status_code == 400


def test_video_cancel_converges_and_drops_partial_file(tmp_path: Path):
    """取消后必须收敛到 ``cancelled``，且不留半截 mp4。"""
    from fastapi.testclient import TestClient

    client = TestClient(_make_app(tmp_path))
    # 帧数给足，确保取消请求到达时作业还在跑
    clip = _make_clip(tmp_path / "long.mp4", 120)

    resp = _post_start(client, clip, max_frames=120)
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["job_id"]

    # 等它真的开始跑，再取消——排队的作业取消是另一条分支
    deadline = time.time() + 60.0
    while time.time() < deadline:
        st = client.get(f"/api/video/status/{job_id}").json()
        if st["status"] == "running" and st["current_frame"] > 0:
            break
        time.sleep(0.05)

    cancel = client.post(f"/api/video/cancel/{job_id}")
    assert cancel.status_code == 200, cancel.text
    assert cancel.json()["job_id"] == job_id

    status = _poll_until_terminal(client, job_id)
    assert status["status"] == "cancelled", status
    assert status["has_file"] is False, "取消的作业不能留下半成品 mp4"
    assert not (tmp_path / "viz" / "video_outputs" / f"{job_id}.mp4").exists()

    # 面板没有被卡住：紧接着还能正常启一个新作业并跑完
    clip2 = _make_clip(tmp_path / "after.mp4", 3)
    resp2 = _post_start(client, clip2, max_frames=3)
    assert resp2.status_code == 200, resp2.text
    done = _poll_until_terminal(client, resp2.json()["job_id"])
    assert done["status"] == "done", done


def test_existing_pages_and_model_arms_unaffected(tmp_path: Path):
    """加视频页不得动到单图页 / 训练页 / 各模型档位。"""
    from fastapi.testclient import TestClient

    # 默认路径常量必须原样保留（视频页只是多一个下拉，不换默认旗舰）
    assert DEFAULT_STAGE8_CKPT.parent.name == "stage8_realfull_s43"
    assert default_flagship_ckpt() == DEFAULT_STAGE8_CKPT or not DEFAULT_STAGE8_CKPT.is_file()
    assert DEFAULT_V3C_CKPT.parent.name == "cn_road_v3c_s43"
    assert DEFAULT_V4_CKPT.parent.name == "cn_road_v4_s43"

    app = _make_app(tmp_path, v3c=True, v4=True)
    client = TestClient(app)

    html = client.get("/").text
    assert 'id="pageRecog"' in html and 'id="pageVideo"' in html and 'id="pageTraining"' in html
    assert "视频流识别（MP4）" in html
    assert "#video" in html, "hash 路由必须支持 #video"
    # 单图页的既有控件一个都不能少
    for ctrl in ('id="modelVariant"', 'id="lineThresh"', 'id="longSide"',
                 'id="ttaChk"', 'id="runBtn"', 'id="instBody"'):
        assert ctrl in html, ctrl
    # 单图页的档位顺序仍然是 stage8 < v3c < v4，视频页另有自己的下拉
    single = html[html.index('id="modelVariant"'):html.index('id="videoModelVariant"')]
    assert single.index('value="stage8"') < single.index('value="v3c"')
    assert single.index('value="v3c"') < single.index('value="v4"')

    assert client.get("/api/samples").status_code == 200
    assert client.get("/api/training/runs").status_code == 200
    # 既有契约：缺 run 参数就是 400（不是新加视频页带来的行为）
    assert client.get("/api/training/history").status_code == 400
    assert client.get("/api/training/history",
                      params={"run": "does_not_exist"}).status_code == 404

    img = np.full((128, 192, 3), 100, dtype=np.uint8)
    ok, png = cv2.imencode(".png", img)
    assert ok
    for variant, expected_arm in (("stage8", "stage8_realfull_s43"),
                                  ("v3c", "cn_road_v3c_s43"),
                                  ("v4", "cn_road_v4_s43")):
        resp = client.post(
            "/api/recognize",
            data={"model_variant": variant, "line_thresh": "0.45",
                  "long_side": "128", "tta": "0"},
            files={"file": ("photo.png", io.BytesIO(png.tobytes()), "image/png")},
        )
        assert resp.status_code == 200, (variant, resp.text)
        payload = resp.json()
        assert payload["model_arm"] == expected_arm, (variant, payload["model_arm"])
        assert payload["overlay_b64"] and payload["quad_b64"]
