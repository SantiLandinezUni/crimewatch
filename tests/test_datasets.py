"""Tests for crimewatch.datasets, using tiny fake frames and features (no real UCF-Crime data)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from crimewatch import config
from crimewatch.datasets import (
    ClipDataset,
    FeatureSequenceDataset,
    FrameDataset,
    load_split,
    make_class_weights,
    make_weighted_sampler,
    pad_collate,
)

# video_id, rel_path, class_name, label, split, number of fake frames
VIDEOS = [
    ("Abuse001_x264", "Abuse/Abuse001_x264.mp4", "Abuse", 1, "train", 20),
    ("Normal_Videos001_x264", "Training_Normal_Videos_Anomaly/Normal_Videos001_x264.mp4", "Normal", 0, "train", 5),
    ("Arson001_x264", "Arson/Arson001_x264.mp4", "Arson", 1, "val", 3),
    ("Abuse002_x264", "Abuse/Abuse002_x264.mp4", "Abuse", 1, "test", 4),
]


@pytest.fixture
def fake(tmp_path: Path):
    """Return (split DataFrame, frames dir, features dir) for 4 fake videos with 20, 5, 3 and 4 frames."""
    rng = np.random.default_rng(42)
    frames_dir, features_dir = tmp_path / "frames", tmp_path / "features"
    features_dir.mkdir()
    rows = []
    for video_id, rel_path, class_name, label, split, n in VIDEOS:
        (frames_dir / video_id).mkdir(parents=True)
        for i in range(1, n + 1):
            pixels = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(frames_dir / video_id / f"{i:06d}.jpg")
        np.save(features_dir / f"{video_id}.npy", rng.random((n, 512)).astype(np.float16))
        rows.append((video_id, rel_path, class_name, label, split))
    df = pd.DataFrame(rows, columns=["video_id", "rel_path", "class_name", "label", "split"])
    return df, frames_dir, features_dir


def test_frame_dataset_train_returns_one_augmented_frame(fake):
    df, frames_dir, _ = fake
    ds = FrameDataset(df, task="binary", train=True, frames_dir=frames_dir)
    x, y = ds[0]
    assert len(ds) == 4
    assert x.shape == (3, 224, 224)
    assert y.dtype == torch.float32 and y.item() == 1.0
    assert ds[1][1].item() == 0.0  # the Normal video


def test_frame_dataset_eval_returns_16_frames_and_is_deterministic(fake):
    df, frames_dir, _ = fake
    ds = FrameDataset(df, task="binary", train=False, frames_dir=frames_dir)
    x, _ = ds[0]
    assert x.shape == (16, 3, 224, 224)
    assert torch.equal(x, ds[0][0])  # no randomness at eval
    assert ds[2][0].shape == (16, 3, 224, 224)  # a 3-frame video is stretched, not an error


def test_frame_dataset_multiclass_labels(fake):
    df, frames_dir, _ = fake
    ds = FrameDataset(df, task="multiclass", train=False, frames_dir=frames_dir)
    assert ds[0][1].dtype == torch.long
    assert ds[0][1].item() == config.CLASS_NAMES.index("Abuse")
    assert ds[1][1].item() == 0  # Normal


def test_invalid_task_and_missing_frames_raise(fake, tmp_path):
    df, frames_dir, _ = fake
    with pytest.raises(ValueError):
        FrameDataset(df, task="regression", frames_dir=frames_dir)
    with pytest.raises(FileNotFoundError):
        FrameDataset(df, frames_dir=tmp_path / "does_not_exist")[0]


def test_max_videos_keeps_a_subset(fake):
    df, frames_dir, _ = fake
    assert len(FrameDataset(df, frames_dir=frames_dir, max_videos=2)) == 2


def test_clip_dataset_shapes_and_padding(fake):
    df, frames_dir, _ = fake
    train = ClipDataset(df, train=True, frames_dir=frames_dir, size=32)
    assert train[0][0].shape == (3, 16, 32, 32)
    ev = ClipDataset(df, train=False, frames_dir=frames_dir, size=32)
    assert ev[0][0].shape == (2, 3, 16, 32, 32)  # 20 frames -> 2 clips, the last one padded
    assert ev[2][0].shape == (1, 3, 16, 32, 32)  # 3 frames -> 1 clip padded with the last frame


def test_feature_sequence_dataset_and_pad_collate(fake):
    df, _, features_dir = fake
    ds = FeatureSequenceDataset(df, features_dir=features_dir)
    x, y = ds[0]
    assert x.shape == (20, 512) and x.dtype == torch.float32 and y.item() == 1.0
    assert FeatureSequenceDataset(df, features_dir=features_dir, max_len=8)[0][0].shape == (8, 512)

    padded, labels, lengths = pad_collate([ds[0], ds[1]])
    assert padded.shape == (2, 20, 512)
    assert labels.tolist() == [1.0, 0.0]
    assert lengths.tolist() == [20, 5]
    assert torch.all(padded[1, 5:] == 0)  # the short video is zero-padded


def test_feature_sequence_dataset_works_in_a_dataloader(fake):
    df, _, features_dir = fake
    loader = DataLoader(FeatureSequenceDataset(df, features_dir=features_dir), batch_size=4,
                        collate_fn=pad_collate)
    padded, labels, lengths = next(iter(loader))
    assert padded.shape[0] == 4 and labels.shape == (4,) and lengths.max().item() == 20


def test_class_weights(fake):
    df, _, _ = fake
    assert make_class_weights(df, "binary").item() == pytest.approx(1 / 3)  # 1 normal vs 3 crime videos
    w = make_class_weights(df, "multiclass")
    assert w.shape == (14,)
    assert w[config.CLASS_NAMES.index("Abuse")].item() == pytest.approx(4 / (3 * 2))
    assert w[config.CLASS_NAMES.index("Normal")].item() == pytest.approx(4 / 3)
    assert w[config.CLASS_NAMES.index("Shooting")].item() == 0.0  # absent class


def test_weighted_sampler_draws_valid_indices(fake):
    df, _, _ = fake
    indices = list(make_weighted_sampler(df, "binary"))
    assert len(indices) == len(df)
    assert all(0 <= i < len(df) for i in indices)


def test_splits_do_not_share_videos(fake, tmp_path, monkeypatch):
    df, frames_dir, _ = fake
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    for name in ["train", "val", "test"]:
        df[df["split"] == name].to_csv(splits_dir / f"{name}.csv", index=False)
    monkeypatch.setattr(config, "SPLITS_DIR", splits_dir)

    ids = {name: set(FrameDataset(name, frames_dir=frames_dir).video_ids) for name in ["train", "val", "test"]}
    assert ids["train"].isdisjoint(ids["val"])
    assert ids["train"].isdisjoint(ids["test"])
    assert ids["val"].isdisjoint(ids["test"])
    assert set(load_split("train")["split"]) == {"train"}  # no test or val rows inside train


def test_load_split_missing_file_is_explained(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SPLITS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="crimewatch.splits"):
        load_split("train")