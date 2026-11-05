"""Tests for crimewatch.features with a randomly initialised ResNet-18 (no weight download)."""

import numpy as np
import torch

from crimewatch import features


def test_resnet18_outputs_512_numbers_per_frame():
    model = features.load_resnet18(pretrained=False)
    out = model(torch.zeros(2, 3, 224, 224))
    assert out.shape == (2, 512)


def test_extract_video_features_shape_and_dtype(frames_dir):
    model = features.load_resnet18(pretrained=False)
    feats = features.extract_video_features(model, frames_dir / "Abuse001_x264", torch.device("cpu"), batch_size=2)
    assert feats.shape == (5, 512)  # one row per frame, batches of 2 joined back together
    assert feats.dtype == np.float16


def test_cli_saves_one_file_per_video_and_resumes(frames_dir, tmp_path):
    out = tmp_path / "features"
    args = ["--frames-dir", str(frames_dir), "--output", str(out), "--random-weights"]
    assert features.main(args) == 0
    saved = {p.stem: np.load(p) for p in (out / "resnet18").glob("*.npy")}
    assert {k: v.shape for k, v in saved.items()} == {"Abuse001_x264": (5, 512), "Arson002_x264": (3, 512)}

    path = out / "resnet18" / "Abuse001_x264.npy"
    mtime = path.stat().st_mtime_ns
    features.main(args)  # second run must skip both videos
    assert path.stat().st_mtime_ns == mtime


def test_cli_max_videos_and_unfinished_folders_are_skipped(frames_dir, tmp_path):
    (frames_dir / "Half_x264.tmp").mkdir()  # an unfinished extraction
    out = tmp_path / "features"
    features.main(["--frames-dir", str(frames_dir), "--output", str(out), "--random-weights", "--max-videos", "1"])
    assert [p.name for p in (out / "resnet18").glob("*.npy")] == ["Abuse001_x264.npy"]
