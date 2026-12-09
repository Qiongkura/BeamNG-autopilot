"""脚本端的路面真值准入：训练脚本加载处、数据集审计、导出器的调色板。

背景见 ``tests/test_auto_truth_road_quality.py``。库里的三条规则和批次判定
在那边测；这里钉住三个脚本怎么用它：

1. **训练脚本**（``m5_train_seg.load_frames``）：目录有凭证且 ROAD 不是
   ``measured`` 的帧、命中规则的帧，整帧不进训练集（不是只屏蔽路面类）；
   没有凭证文件的目录只受三条规则约束，不因为「缺凭证」被跳过；
   ``--allow-bad-road``（``allow_bad_road=True``）时不跳过，保留给复现旧行为
   的对照；纯标线目录不受影响；保留的帧里看天规则查不了的帧数被记下来；
2. **数据集审计**（``m5_seg_dataset_audit``）：坏路面帧被计入
   ``bad_road_frames``；一帧都没读到、请求的组不存在、坏路面帧，任一存在时
   退出码非零；没有凭证文件的目录与训练脚本一样只受规则约束；
3. **导出器**（``m5_auto_truth_export``）：采集调色板里的类名进了重建的调色板，
   所以导出时看天规则能查——一帧朝天看的帧导出后，凭证里 ROAD 不是
   ``measured``。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beamng_autopilot.experiments.auto_truth import make_synthetic_batch  # noqa: E402

H, W = 144, 192
ASPHALT = (128, 128, 128)
SKY = (128, 196, 255)
NATURE = (128, 255, 128)
CAPTURE_PALETTE = {"version": "beamng_get_annotations_v1",
                   "source": "beamng_get_annotations",
                   "classes": {"ASPHALT": list(ASPHALT), "SKY": list(SKY),
                               "NATURE": list(NATURE)},
                   "road": [list(ASPHALT)], "line": [[255, 196, 128]]}


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _images(kind: str) -> tuple[np.ndarray, np.ndarray]:
    label = np.zeros((H, W), np.uint8)
    ann = np.zeros((H, W, 3), np.uint8)
    if kind == "good":
        label[72:] = 1
        ann[:48] = SKY
        ann[48:72] = NATURE
        ann[72:] = ASPHALT
    elif kind == "checker":
        checker = (np.indices((H, W)).sum(axis=0) % 3 == 0)
        label[48:][checker[48:]] = 1
        ann[:] = NATURE
        ann[:48] = SKY
        ann[48:][checker[48:]] = ASPHALT
    elif kind == "sky":
        # 只命中看天：65% 是天空色，画面底部 12% 是路面
        label[128:] = 1
        ann[:] = NATURE
        ann[:94] = SKY
        ann[128:] = ASPHALT
    elif kind == "empty":
        # 600 个路面像素（过了 200 个的门槛），占画面 2.2%
        label[136:, 58:133] = 1
        ann[:] = NATURE
        ann[:70] = SKY
        ann[136:, 58:133] = ASPHALT
    else:
        raise ValueError(kind)
    return label, ann


def _folder(root: Path, name: str, kinds, *, road_status: str = "measured",
            credential: bool = True) -> Path:
    """一个训练目录：front_main/frame_*.npz + 凭证 annotation.json。"""
    view = root / name / "front_main"
    view.mkdir(parents=True)
    for i, kind in enumerate(kinds):
        label, ann = _images(kind)
        # 每帧的图像不同：清单把「图像相同、标签不同」的帧判为内容冲突并拒绝
        colour = np.full((H, W, 3), 40 * (i + 1), np.uint8)
        np.savez_compressed(view / f"frame_{i:05d}.npz",
                            colour=colour, label=label, annotation_raw=ann)
    if credential:
        (root / name / "annotation.json").write_text(json.dumps({
            "label_source": "engine_verified", "truth_contract": "v1",
            "channels": {"LINE": {"status": "measured"},
                         "ROAD": {"status": road_status},
                         "SHOULDER": {"status": "unknown"},
                         "ROLE": {"status": "measured"}}}), encoding="utf-8")
    return view


# ── 1. 训练脚本 ─────────────────────────────────────────────────────────────
def test_the_trainer_skips_a_frame_whose_credential_says_the_road_is_unknown(tmp_path):
    tr = _load("m5_train_seg_road_a", "scripts/m5_train_seg.py")
    view = _folder(tmp_path, "a", ["good", "good"], road_status="unknown")
    # 一个目录的帧全被跳过：加载结果为空，训练脚本停下并说出真实原因
    # （不是只提 min_line_frac）
    with pytest.raises(SystemExit, match="路面真值不可用"):
        tr.load_frames([view])
    # 和一个合格的目录一起加载时：坏目录的帧整帧不进训练集，原因被记下来
    good = _folder(tmp_path, "b", ["good"])
    frames, per_run = tr.load_frames([view, good])
    assert len(frames) == 1 and frames[0][2]["channels"]["ROAD"] == "measured"
    assert per_run[view.as_posix()]["road_skipped"] == {"credential ROAD=unknown": 2}
    assert "road_skipped" not in per_run[good.as_posix()]


def test_the_trainer_skips_a_checkerboard_frame_whose_credential_says_measured(tmp_path):
    """凭证说 measured、但标签成点阵：只有规则能抓住它。"""
    tr = _load("m5_train_seg_road_b", "scripts/m5_train_seg.py")
    view = _folder(tmp_path, "a", ["good", "checker", "good"])
    frames, per_run = tr.load_frames([view])
    assert len(frames) == 2
    rec = per_run[view.as_posix()]
    assert rec["kept"] == 2 and rec["road_skipped"] == {"rule checker": 1}
    # 保留下来的两帧在拼接列表里的下标是连续的 0、1
    assert rec["start"] == 0 and rec["end"] == 2 and len(rec["fracs"]) == 2


def test_the_trainer_cannot_check_the_sky_rule_and_reports_it(tmp_path):
    """训练目录没有带类名的调色板：看天规则查不了，帧数要报出来。"""
    tr = _load("m5_train_seg_road_c", "scripts/m5_train_seg.py")
    view = _folder(tmp_path, "a", ["good", "good"])
    frames, per_run = tr.load_frames([view])
    assert len(frames) == 2
    rec = per_run[view.as_posix()]
    assert rec["road_sky_unchecked"] == 2 and "road_skipped" not in rec


def test_a_sky_frame_is_kept_by_the_trainer_when_nothing_else_is_wrong(tmp_path):
    """这是当前的限制，如实钉住：只朝天看的帧在训练脚本里查不出来。

    原训练池里两个朝天看的目录同时命中空路面规则，所以没有被漏掉；
    以后导出的目录由导出器在凭证里写明 ROAD 不是 measured，训练脚本按凭证
    跳过。没有类名的调色板时，训练脚本自己查不出只命中看天的帧。
    """
    tr = _load("m5_train_seg_road_d", "scripts/m5_train_seg.py")
    view = _folder(tmp_path, "a", ["sky"])
    frames, per_run = tr.load_frames([view])
    assert len(frames) == 1 and per_run[view.as_posix()]["road_sky_unchecked"] == 1


def test_allow_bad_road_keeps_every_frame(tmp_path):
    tr = _load("m5_train_seg_road_e", "scripts/m5_train_seg.py")
    unknown = _folder(tmp_path, "unknown", ["good"], road_status="unknown")
    checker = _folder(tmp_path, "checker", ["checker"])
    nocred = _folder(tmp_path, "nocred", ["good"], credential=False)
    # 对照：同一组目录在默认路径下丢两帧（凭证 unknown 一帧、点阵一帧）
    frames, _ = tr.load_frames([unknown, checker, nocred])
    assert len(frames) == 1
    frames, per_run = tr.load_frames([unknown, checker, nocred],
                                     allow_bad_road=True)
    assert len(frames) == 3
    assert all("road_skipped" not in rec for rec in per_run.values())


def test_a_folder_without_a_credential_keeps_good_frames(tmp_path):
    """没有凭证文件的目录不因为「缺凭证」被跳过（2026-12-08 的裁决）。

    没有凭证时无从读出「ROAD 不是 measured」这一声明，训练脚本能执行的
    检查就是三条规则：好帧照常进训练集。
    """
    tr = _load("m5_train_seg_road_f", "scripts/m5_train_seg.py")
    view = _folder(tmp_path, "a", ["good", "good"], credential=False)
    frames, per_run = tr.load_frames([view])
    assert len(frames) == 2
    assert per_run[view.as_posix()]["kept"] == 2
    assert "road_skipped" not in per_run[view.as_posix()]


def test_a_folder_without_a_credential_still_loses_frames_that_hit_a_rule(tmp_path):
    """没有凭证的目录照样受三条规则约束：点阵帧和空路面帧都进不了训练集。"""
    tr = _load("m5_train_seg_road_i", "scripts/m5_train_seg.py")
    view = _folder(tmp_path, "a", ["good", "checker", "empty"], credential=False)
    frames, per_run = tr.load_frames([view])
    assert len(frames) == 1
    rec = per_run[view.as_posix()]
    assert rec["road_skipped"] == {"rule checker": 1, "rule empty": 1}
    assert rec["kept"] == 1 and rec["road_sky_unchecked"] == 1


def test_a_credential_that_cannot_be_read_keeps_the_frames_out(tmp_path):
    """凭证文件在、但读不出 ROAD 的状态：按「有凭证且不是 measured」跳过。

    训练脚本给损失用的通道状态在这种情况下会按标签审计回退成 measured
    （``_channel_qualification`` 对旧目录的既有行为）；路面准入不采信那个
    推出来的状态，只看凭证文件明确写了什么。
    """
    tr = _load("m5_train_seg_road_j", "scripts/m5_train_seg.py")
    view = _folder(tmp_path, "a", ["good"], credential=False)
    (view.parent / "annotation.json").write_text("{not json", encoding="utf-8")
    assert tr._channel_qualification(view, _images("good")[0])["channels"]["ROAD"] \
        == "measured"                                   # 损失用的状态：回退
    with pytest.raises(SystemExit, match="路面真值不可用"):
        tr.load_frames([view])


def test_a_credential_without_channels_keeps_the_frames_out(tmp_path):
    """凭证文件在、写着来源、但没有 ``channels``：准入同样不当成 measured。"""
    tr = _load("m5_train_seg_road_k", "scripts/m5_train_seg.py")
    view = _folder(tmp_path, "a", ["good"], credential=False)
    (view.parent / "annotation.json").write_text(json.dumps(
        {"label_source": "engine_verified"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="路面真值不可用"):
        tr.load_frames([view])


def test_a_credential_file_that_is_not_an_object_counts_as_a_credential(tmp_path):
    """凭证文件的内容是 JSON 但不是对象：文件在就算有凭证（读不出状态，跳过）。"""
    tr = _load("m5_train_seg_road_l", "scripts/m5_train_seg.py")
    view = _folder(tmp_path, "a", ["good"], credential=False)
    (view.parent / "annotation.json").write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(SystemExit, match="路面真值不可用"):
        tr.load_frames([view])


def test_a_line_only_folder_is_not_subject_to_the_road_admission(tmp_path):
    """纯标线目录：路面像素全是忽略值，本来就不参与路面训练。"""
    tr = _load("m5_train_seg_road_g", "scripts/m5_train_seg.py")
    view = _folder(tmp_path, "a", ["empty"], road_status="unknown")
    frames, per_run = tr.load_frames([view], line_only_dirs={"front_main"})
    assert len(frames) == 1
    assert int((frames[0][1] == 255).sum()) == H * W      # 非 line 像素全是忽略值
    assert "road_skipped" not in per_run[view.as_posix()]


def test_road_admission_reasons():
    tr = _load("m5_train_seg_road_h", "scripts/m5_train_seg.py")
    measured = {"has_credential": True, "status": "measured"}
    unknown = {"has_credential": True, "status": "unknown"}
    nocred = {"has_credential": False, "status": "unknown"}
    good, _ = _images("good")
    assert tr._road_admission(measured, good, None) == {"skip": "", "sky_checked": False}
    for kind in ("empty", "checker"):
        label, ann = _images(kind)
        got = tr._road_admission(measured, label, ann)
        assert got["skip"] == f"rule {kind}", got
        # 没有凭证的目录：同样被规则拦住
        assert tr._road_admission(nocred, label, ann)["skip"] == f"rule {kind}"
    assert tr._road_admission(nocred, good, None) == {"skip": "", "sky_checked": False}
    assert tr._road_admission(unknown, good, None)["skip"] == "credential ROAD=unknown"
    assert tr._road_admission({"has_credential": True, "status": "unverified_labels"},
                              good, None)["skip"] == "credential ROAD=unverified_labels"


# ── 2. 数据集审计 ───────────────────────────────────────────────────────────
def _records(folder: Path):
    """审计函数要的记录（只用 ``path``）。"""
    return [type("R", (), {"path": str(f)})()
            for f in sorted(folder.glob("frame_*.npz"))]


def test_the_audit_counts_bad_road_frames_by_reason(tmp_path):
    au = _load("m5_seg_dataset_audit_road", "scripts/m5_seg_dataset_audit.py")
    unknown = _folder(tmp_path, "unknown", ["good", "good"], road_status="unknown")
    checker = _folder(tmp_path, "checker", ["good", "checker"])
    got = au.road_truth_admission(_records(unknown) + _records(checker))
    assert got["n_frames"] == 4 and got["bad_frames"] == 3
    assert got["by_reason"] == {"credential ROAD=unknown": 2, "rule checker": 1}
    assert got["sky_unchecked"] == 1                  # checker 目录里那帧好的


def test_the_audit_refuses_bad_road_frames_with_a_nonzero_exit(tmp_path):
    au = _load("m5_seg_dataset_audit_exit_a", "scripts/m5_seg_dataset_audit.py")
    view = _folder(tmp_path, "a", ["good", "checker"])
    (view.parent / "meta.json").write_text(json.dumps({
        "map_name": "italy", "map_name_source": "test",
        "source_id": "a", "frames": []}), encoding="utf-8")
    out = tmp_path / "audit.json"
    assert au.main(["--runs", str(view), "--out", str(out)]) == 1
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["road_truth"]["bad_frames"] == 1
    assert report["verdict"]["ok"] is False
    assert any("cannot be used as road truth" in f for f in report["verdict"]["failures"])


def test_the_audit_passes_a_clean_set_with_exit_zero(tmp_path):
    au = _load("m5_seg_dataset_audit_exit_b", "scripts/m5_seg_dataset_audit.py")
    view = _folder(tmp_path, "a", ["good", "good"])
    (view.parent / "meta.json").write_text(json.dumps({
        "map_name": "italy", "map_name_source": "test",
        "source_id": "a", "frames": []}), encoding="utf-8")
    assert au.main(["--runs", str(view)]) == 0


def test_the_audit_judges_a_folder_without_a_credential_by_the_rules_only(tmp_path):
    """与训练脚本同一裁决：没有凭证文件的目录，好帧不算坏帧，命中规则的帧才算。"""
    au = _load("m5_seg_dataset_audit_nocred", "scripts/m5_seg_dataset_audit.py")
    nocred = _folder(tmp_path, "nocred", ["good", "checker"], credential=False)
    got = au.road_truth_admission(_records(nocred))
    assert got["n_frames"] == 2 and got["bad_frames"] == 1
    assert got["by_reason"] == {"rule checker": 1}
    assert got["sky_unchecked"] == 1


def test_the_audit_refuses_an_empty_collection(tmp_path):
    au = _load("m5_seg_dataset_audit_exit_c", "scripts/m5_seg_dataset_audit.py")
    empty = tmp_path / "empty"
    empty.mkdir()
    assert au.main(["--runs", str(empty)]) == 1


def test_the_audit_refuses_a_requested_group_that_is_not_in_the_data(tmp_path):
    au = _load("m5_seg_dataset_audit_exit_d", "scripts/m5_seg_dataset_audit.py")
    view = _folder(tmp_path, "a", ["good", "good"])
    (view.parent / "meta.json").write_text(json.dumps({
        "map_name": "italy", "map_name_source": "test",
        "source_id": "a", "frames": []}), encoding="utf-8")
    assert au.main(["--runs", str(view), "--dev-group", "no-such-group"]) == 1


def test_the_audit_does_not_pass_when_every_frame_was_rejected(tmp_path):
    """有记录、但全被清单拒绝：没有一帧查过路面真值，不是通过。"""
    au = _load("m5_seg_dataset_audit_exit_e", "scripts/m5_seg_dataset_audit.py")
    view = tmp_path / "a" / "front_main"
    view.mkdir(parents=True)
    # 两帧图像相同、标签不同：清单判为内容冲突，两帧都被拒绝
    for i, kind in enumerate(("good", "checker")):
        label, ann = _images(kind)
        np.savez_compressed(view / f"frame_{i:05d}.npz",
                            colour=np.zeros((H, W, 3), np.uint8), label=label,
                            annotation_raw=ann)
    (view.parent / "annotation.json").write_text(json.dumps({
        "label_source": "engine_verified", "truth_contract": "v1",
        "channels": {"ROAD": {"status": "measured"}}}), encoding="utf-8")
    assert au.main(["--runs", str(view)]) == 1


# ── 3. 导出器 ───────────────────────────────────────────────────────────────
def _export_frames(kind: str):
    """导出器要的帧。``synthetic`` 用合成批次自己的标签和标注；其余种类把
    标签**和标注图**一起换成 ``_images(kind)``（图像和深度仍是合成批次的）。"""
    from beamng_autopilot.experiments.auto_truth import make_synthetic_batch
    batch = make_synthetic_batch(with_line=True, n_frames=2)
    frames = []
    for i, fr in enumerate(batch["frames"]):
        label = np.asarray(fr["label"])
        ann = np.asarray(fr["annotation"])
        if kind != "synthetic":
            label, ann = (np.asarray(a, dtype=np.uint8) for a in _images(kind))
        frames.append({"path": Path(f"frame_{i:05d}.npz"),
                       "rgb": np.asarray(fr["rgb"]),
                       "annotation": ann,
                       "label": label,
                       "depth": np.asarray(fr["depth"], dtype=np.float32),
                       "camera": fr["camera"]})
    truth = [dict(p) for p in batch["frames"][0]["truth_points"]]
    return frames, truth


def test_the_exporter_palette_carries_the_capture_class_names():
    ex = _load("m5_auto_truth_export_road_a", "scripts/m5_auto_truth_export.py")
    frames, _ = _export_frames("synthetic")
    merged = ex.palette_with_class_names(frames, CAPTURE_PALETTE)
    assert merged["classes"]["SKY"] == list(SKY)
    assert merged["classes"]["ASPHALT"] == list(ASPHALT)
    # 帧里实际出现、采集调色板里没有的颜色仍按 observed_<色> 登记
    assert any(k.startswith("observed_") for k in merged["classes"])
    from beamng_autopilot.experiments.auto_truth import palette_sha, sky_color
    assert merged["sha"] == palette_sha(merged)          # 摘要与内容一致
    assert sky_color(merged) == SKY


def test_the_exporter_palette_without_a_capture_palette_has_no_class_names():
    ex = _load("m5_auto_truth_export_road_b", "scripts/m5_auto_truth_export.py")
    frames, _ = _export_frames("synthetic")
    plain = ex.palette_with_class_names(frames, None)
    assert plain["classes"] == ex.palette_from_frames(frames)["classes"]
    assert "SKY" not in plain["classes"]
    assert ex.palette_with_class_names(frames, {"classes": "not a mapping"})[
        "classes"] == plain["classes"]


def test_export_of_a_sky_frame_leaves_the_road_channel_not_measured(tmp_path):
    """导出路径上的看天规则：凭证里 ROAD 必须不是 measured，原因写明天空。"""
    ex = _load("m5_auto_truth_export_road_c", "scripts/m5_auto_truth_export.py")
    frames, truth = _export_frames("sky")
    rec = {"generated": {"lines": [{"role": "left", "truth_points": []}],
                         "line_generated": True},
           "camera_alignment": {"per_frame": [{"after_px": 1.0}, {"after_px": 1.0}]},
           "annotation_palette": CAPTURE_PALETTE}
    res = ex.export_scene(rec, truth, frames, out_root=tmp_path,
                          scene="known_line_a0s0", anchor=0, map_name="italy",
                          generator={"version": "test", "script_sha16": "abc123"})
    cred = json.loads((Path(res["dir"]).parent / "annotation.json")
                      .read_text(encoding="utf-8"))
    road = cred["channels"]["ROAD"]
    assert road["status"] == "unknown"
    assert "sky" in road["why"] and "could not be checked" not in road["why"]


def test_export_without_a_capture_palette_says_the_sky_rule_was_not_checked(tmp_path):
    """采集记录里没有调色板：看天查不了，凭证里要写明（不当作通过）。"""
    ex = _load("m5_auto_truth_export_road_d", "scripts/m5_auto_truth_export.py")
    frames, truth = _export_frames("empty")
    rec = {"generated": {"lines": [{"role": "left", "truth_points": []}],
                         "line_generated": True},
           "camera_alignment": {"per_frame": [{"after_px": 1.0}, {"after_px": 1.0}]}}
    res = ex.export_scene(rec, truth, frames, out_root=tmp_path,
                          scene="known_line_a0s0", anchor=0, map_name="italy",
                          generator={"version": "test", "script_sha16": "abc123"})
    cred = json.loads((Path(res["dir"]).parent / "annotation.json")
                      .read_text(encoding="utf-8"))
    why = cred["channels"]["ROAD"]["why"]
    assert cred["channels"]["ROAD"]["status"] == "unknown"
    assert "empty road" in why and "the sky rule could not be checked" in why


def test_export_of_good_frames_still_writes_a_measured_road(tmp_path):
    ex = _load("m5_auto_truth_export_road_e", "scripts/m5_auto_truth_export.py")
    frames, truth = _export_frames("synthetic")
    # 合成调色板的天空类名是小写的 sky；这里用合成批次自己的调色板形态
    pal = make_synthetic_batch(with_line=True)["palette"]
    rec = {"generated": {"lines": [{"role": "left", "truth_points": []}],
                         "line_generated": True},
           "camera_alignment": {"per_frame": [{"after_px": 1.0}, {"after_px": 1.0}]},
           "annotation_palette": pal}
    res = ex.export_scene(rec, truth, frames, out_root=tmp_path,
                          scene="known_line_a0s0", anchor=0, map_name="italy",
                          generator={"version": "test", "script_sha16": "abc123"})
    cred = json.loads((Path(res["dir"]).parent / "annotation.json")
                      .read_text(encoding="utf-8"))
    assert cred["channels"]["ROAD"]["status"] == "measured"
    assert res["verified"] is True and res["label_source"] == "engine_verified"


if __name__ == "__main__":
    raise SystemExit("run with pytest")
