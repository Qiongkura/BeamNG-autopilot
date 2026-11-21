from pathlib import Path
import sys

import pytest
import torch

from road_perception.model import CQRoadNet
from scripts import train_road_perception as train


def make_model(seed=42):
    train._seed_everything(seed)
    return CQRoadNet(backbone="segformer_b2", fpn_channels=32, pretrained=False,
                     segformer_config=train._stage6_config())


def test_stage6_paired_initialization_and_strict_load(tmp_path, monkeypatch):
    a = make_model()
    state = a.encoder.mit.state_dict()
    source = {"segformer." + k: v.clone() for k, v in state.items()}
    source["classifier.weight"] = torch.ones(1)
    path = tmp_path / "weights.bin"
    torch.save(source, path)
    monkeypatch.setitem(train._STAGE6_SOURCES, "imagenet", ("test", "rev", train._sha256_file(path), "classifier."))
    b = make_model()
    before = train._tensor_hash({k: v for k, v in b.state_dict().items() if not k.startswith("encoder.mit.")})
    report = train._stage6_load(b, "imagenet", path)
    assert report["missing"] == report["unexpected"] == []
    assert report["excluded_head"] == ["classifier.weight"]
    assert b.encoder.mit.config.to_dict() == a.encoder.mit.config.to_dict()
    assert before == train._tensor_hash({k: v for k, v in a.state_dict().items() if not k.startswith("encoder.mit.")})
    assert before == train._tensor_hash({k: v for k, v in b.state_dict().items() if not k.startswith("encoder.mit.")})
    assert train._tensor_hash(state) == train._tensor_hash(b.encoder.mit.state_dict())
    train._seed_everything(42)
    x = torch.rand(8)
    train._seed_everything(42)
    assert torch.equal(x, torch.rand(8))
    source.pop(next(iter(source)))
    torch.save(source, path)
    with pytest.raises(ValueError, match="SHA-256"):
        train._stage6_load(b, "imagenet", path)
    monkeypatch.setitem(train._STAGE6_SOURCES, "imagenet", ("test", "rev", train._sha256_file(path), "classifier."))
    with pytest.raises(ValueError, match="incompatible"):
        train._stage6_load(b, "imagenet", path)
    source = {"segformer." + k: v.clone() for k, v in state.items()}
    key = next(iter(source))
    source[key] = torch.zeros(1)
    source["unknown.weight"] = torch.ones(1)
    torch.save(source, path)
    monkeypatch.setitem(train._STAGE6_SOURCES, "imagenet", ("test", "rev", train._sha256_file(path), "classifier."))
    with pytest.raises(ValueError, match="shape_mismatch"):
        train._stage6_load(b, "imagenet", path)
    assert train._stage6_load(b, "scratch", None)["source"] == "scratch"
    with pytest.raises(FileNotFoundError):
        train._stage6_load(b, "cityscapes", tmp_path / "missing")


def test_stage6_rejects_existing_output(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train", "--mode", "sim_only", "--epochs", "20",
        "--steps-per-epoch", "50", "--stage6-source", "scratch", "--out", str(tmp_path)])
    with pytest.raises(FileExistsError):
        train.main()
