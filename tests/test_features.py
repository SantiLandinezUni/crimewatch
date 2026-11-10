"""Tests for crimewatch.features: ResNet-18 with random weights (no download) and I3D loading on fake files."""

import numpy as np
import pytest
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


# ---------------------------------------------------------------- I3D features (fake files, real shapes)

@pytest.fixture
def i3d_dir(tmp_path):
    """A raw I3D folder like the download: one train video (10, 32, 2048) and one test video (3, 10, 2048).

    Crop c is filled with the value c, so the mean over the 10 crops is (0 + ... + 9) / 10 = 4.5 everywhere.
    """
    root = tmp_path / "i3d"
    crops = np.arange(10, dtype=np.float32)
    (root / "train").mkdir(parents=True)
    (root / "test").mkdir()
    np.save(root / "train" / "Abuse001_x264_i3d.npy", np.broadcast_to(crops[:, None, None], (10, 32, 2048)).copy())
    np.save(root / "test" / "Abuse028_x264_i3d.npy", np.broadcast_to(crops[None, :, None], (3, 10, 2048)).copy())
    return root


@pytest.fixture
def annotations_dir(tmp_path):
    """Official split files listing the two fake videos plus one that has no features."""
    ann = tmp_path / "annotations"
    ann.mkdir()
    (ann / "Anomaly_Train.txt").write_text("Abuse/Abuse001_x264.mp4\nArson/Arson002_x264.mp4\n")
    (ann / "Anomaly_Test.txt").write_text("Abuse/Abuse028_x264.mp4\n")
    return ann


def test_load_i3d_averages_crops_on_the_right_axis_of_each_split(i3d_dir):
    train = features.load_i3d("Abuse001_x264", i3d_dir)
    test = features.load_i3d("Abuse028_x264", i3d_dir)
    assert train.shape == (32, 2048) and test.shape == (3, 2048)
    assert train.dtype == np.float32
    assert np.allclose(train, 4.5) and np.allclose(test, 4.5)


def test_load_i3d_resamples_to_n_segments(i3d_dir):
    assert features.load_i3d("Abuse028_x264", i3d_dir, n_segments=32).shape == (32, 2048)  # 3 rows repeated
    assert features.load_i3d("Abuse001_x264", i3d_dir, n_segments=32).shape == (32, 2048)  # already 32


def test_resample_segments_averages_equal_parts():
    x = np.arange(64, dtype=np.float32)[:, None]  # rows 0, 1, ..., 63
    out = features.resample_segments(x, 32)
    assert out[:, 0].tolist() == [i + 0.5 for i in range(0, 64, 2)]  # mean of each pair of rows
    assert features.resample_segments(x[:3], 6)[:, 0].tolist() == [0, 0, 1, 1, 2, 2]  # short video: repeat


def test_load_i3d_missing_video_and_bad_shape(i3d_dir):
    with pytest.raises(FileNotFoundError):
        features.load_i3d("Nope001_x264", i3d_dir)
    np.save(i3d_dir / "train" / "Bad001_x264_i3d.npy", np.zeros((5, 32, 2048), dtype=np.float32))  # 5 crops
    with pytest.raises(ValueError, match="10 crops"):
        features.load_i3d("Bad001_x264", i3d_dir)


def test_export_i3d_mean_matches_raw_and_resumes(i3d_dir, tmp_path):
    mean_dir = tmp_path / "i3d_mean"
    assert features.export_i3d_mean(i3d_dir, mean_dir) == 2
    saved = np.load(mean_dir / "test" / "Abuse028_x264_i3d.npy")
    assert saved.shape == (3, 2048) and saved.dtype == np.float16
    for video_id in ["Abuse001_x264", "Abuse028_x264"]:
        assert np.allclose(features.load_i3d(video_id, mean_dir), features.load_i3d(video_id, i3d_dir), atol=1e-2)
    assert features.export_i3d_mean(i3d_dir, mean_dir) == 0  # second run: everything already there


def test_check_i3d_reports_missing_wrong_split_and_bad_shape(i3d_dir, annotations_dir):
    report = features.check_i3d(i3d_dir, annotations_dir)
    assert report["n_expected"] == 3 and report["n_found"] == 2
    assert report["missing"] == ["Arson002_x264"]
    assert report["wrong_split"] == [] and report["bad_shape"] == {}

    (i3d_dir / "test" / "Abuse028_x264_i3d.npy").rename(i3d_dir / "train" / "Abuse028_x264_i3d.npy")
    report = features.check_i3d(i3d_dir, annotations_dir)
    assert report["wrong_split"] == ["Abuse028_x264"]
    assert list(report["bad_shape"]) == ["Abuse028_x264"]  # (3, 10, 2048) read with the train crop axis


def test_cli_check_i3d_exit_code(i3d_dir, annotations_dir, tmp_path):
    args = ["--i3d-dir", str(i3d_dir), "--i3d-mean-dir", str(tmp_path / "i3d_mean"),
            "--annotations-dir", str(annotations_dir)]
    assert features.main([*args, "--check-i3d", "raw"]) == 1  # Arson002_x264 is missing
    np.save(i3d_dir / "train" / "Arson002_x264_i3d.npy", np.ones((10, 32, 2048), dtype=np.float32))
    assert features.main([*args, "--check-i3d", "raw"]) == 0
    assert features.main([*args, "--export-i3d-mean", "--check-i3d"]) == 0  # export, then check the mean copy
