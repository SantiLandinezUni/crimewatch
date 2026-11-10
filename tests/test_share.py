"""Tests for crimewatch.share and scripts/package_for_team.sh on fake frames and features."""

import os
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

from crimewatch import config, share


@pytest.fixture
def data_dir(frames_dir, tmp_path):
    """A data folder with frames/, features/resnet18/ and metadata.csv for 2 videos of 2 classes."""
    feats = tmp_path / "features" / "resnet18"
    feats.mkdir(parents=True)
    rows = []
    for video_id, cls, n in [("Abuse001_x264", "Abuse", 5), ("Arson002_x264", "Arson", 3)]:
        np.save(feats / f"{video_id}.npy", np.zeros((n, 512), dtype=np.float16))
        rows.append({"video_id": video_id, "rel_path": f"{cls}/{video_id}.mp4", "class_name": cls,
                     "n_extracted_frames": n})
    pd.DataFrame(rows).to_csv(tmp_path / "metadata.csv", index=False)
    return tmp_path


@pytest.mark.parametrize("n_total, n_pick, expected", [
    (100, 4, [0, 33, 66, 99]),
    (3, 16, [0, 1, 2]),
    (16, 16, list(range(16))),
])
def test_evenly_spaced_indices(n_total, n_pick, expected):
    assert share.evenly_spaced_indices(n_total, n_pick) == expected


def test_evenly_spaced_indices_16_of_a_long_video():
    idx = share.evenly_spaced_indices(1000, 16)
    assert len(idx) == 16 and idx[0] == 0 and idx[-1] == 999
    assert np.ptp(np.diff(idx)) <= 1  # gaps differ by at most one frame


def test_make_dev_subset_has_the_data_layout(data_dir):
    subset = share.make_dev_subset(per_class=1, data_dir=data_dir)
    out = data_dir / "dev_subset"
    assert sorted(subset["class_name"]) == ["Abuse", "Arson"]
    assert len(list((out / "frames" / "Abuse001_x264").glob("*.jpg"))) == 5
    assert (out / "features" / "resnet18" / "Arson002_x264.npy").exists()
    assert len(pd.read_csv(out / "metadata.csv")) == 2


def test_make_dev_subset_is_reproducible(data_dir):
    first = share.make_dev_subset(per_class=1, data_dir=data_dir, out_dir=data_dir / "a")
    second = share.make_dev_subset(per_class=1, data_dir=data_dir, out_dir=data_dir / "b")
    assert first["video_id"].tolist() == second["video_id"].tolist()


def test_sample_frames(frames_dir, tmp_path):
    total = share.sample_frames(frames_dir, tmp_path / "sample", n_per_video=2)
    assert total == 4
    assert sorted(p.name for p in (tmp_path / "sample" / "Abuse001_x264").iterdir()) == ["000001.jpg", "000005.jpg"]


@pytest.mark.skipif(shutil.which("zip") is None or shutil.which("bash") is None, reason="needs bash and zip")
def test_package_for_team_script(data_dir, tmp_path):
    env = {**os.environ, "CRIMEWATCH_DATA_DIR": str(data_dir), "PYTHON": sys.executable}
    script = config.PROJECT_ROOT / "scripts" / "package_for_team.sh"
    subprocess.run(["bash", str(script), str(tmp_path / "pkg")], env=env, check=True, capture_output=True)
    with zipfile.ZipFile(tmp_path / "pkg" / "features_resnet18.zip") as zf:
        assert sorted(zf.namelist()) == ["resnet18/", "resnet18/Abuse001_x264.npy", "resnet18/Arson002_x264.npy"]
    with zipfile.ZipFile(tmp_path / "pkg" / "frames_16_per_video.zip") as zf:
        assert len([n for n in zf.namelist() if n.endswith(".jpg")]) == 8  # 5 + 3 frames, fewer than 16 each
    assert (tmp_path / "pkg" / "metadata.csv").exists()
    assert not (tmp_path / "pkg" / "features_i3d_mean.zip").exists()  # no I3D yet: step skipped


@pytest.mark.skipif(shutil.which("zip") is None or shutil.which("bash") is None, reason="needs bash and zip")
def test_package_for_team_zips_only_the_averaged_i3d_features(data_dir, tmp_path):
    for folder, shape in [("i3d", (10, 32, 2048)), ("i3d_mean", (32, 2048))]:  # raw and crop-averaged
        (data_dir / "features" / folder / "train").mkdir(parents=True)
        np.save(data_dir / "features" / folder / "train" / "Abuse001_x264_i3d.npy", np.zeros(shape, dtype=np.float16))
    env = {**os.environ, "CRIMEWATCH_DATA_DIR": str(data_dir), "PYTHON": sys.executable}
    script = config.PROJECT_ROOT / "scripts" / "package_for_team.sh"
    subprocess.run(["bash", str(script), str(tmp_path / "pkg")], env=env, check=True, capture_output=True)
    with zipfile.ZipFile(tmp_path / "pkg" / "features_i3d_mean.zip") as zf:
        assert sorted(zf.namelist()) == ["i3d_mean/", "i3d_mean/train/", "i3d_mean/train/Abuse001_x264_i3d.npy"]
    for name in ["features_resnet18.zip", "frames_16_per_video.zip"]:  # the raw i3d/ is in no zip
        with zipfile.ZipFile(tmp_path / "pkg" / name) as zf:
            assert not any("i3d" in n for n in zf.namelist())
