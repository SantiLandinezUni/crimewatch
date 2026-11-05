"""Tests for crimewatch.frames on tiny synthetic videos (3 s, 10 fps, 64x48)."""

import json
import shutil

import pandas as pd
import pytest
from PIL import Image

from crimewatch import frames

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                  reason="ffmpeg/ffprobe not installed")


def test_rel_path_drops_the_zip_folder():
    path = "/data/raw/Anomaly-Videos-Part-1/Abuse/Abuse001_x264.mp4"
    assert frames.rel_path_of(path) == "Abuse/Abuse001_x264.mp4"


@pytest.mark.parametrize("rel_path, expected", [
    ("Abuse/Abuse001_x264.mp4", "Abuse"),
    ("RoadAccidents/RoadAccidents001_x264.mp4", "RoadAccidents"),
    ("Training_Normal_Videos_Anomaly/Normal_Videos001_x264.mp4", "Normal"),
    ("Testing_Normal_Videos_Anomaly/Normal_Videos_003_x264.mp4", "Normal"),
])
def test_class_name_of(rel_path, expected):
    assert frames.class_name_of(rel_path) == expected


def test_check_against_annotations_finds_unknown_paths():
    missing = frames.check_against_annotations(["Abuse/Abuse001_x264.mp4", "Abuse/NotAVideo.mp4"])
    assert missing == ["Abuse/NotAVideo.mp4"]


@needs_ffmpeg
def test_read_video_metadata(raw_dir):
    meta = frames.read_video_metadata(frames.find_videos(raw_dir)[0])
    assert meta["orig_fps"] == pytest.approx(10)
    assert meta["n_frames"] == 30
    assert meta["duration_s"] == pytest.approx(3.0, abs=0.1)
    assert (meta["width"], meta["height"]) == (64, 48)


@needs_ffmpeg
def test_extract_frames_count_and_size(raw_dir, tmp_path):
    video = frames.find_videos(raw_dir)[0]
    n = frames.extract_frames(video, tmp_path / "frames", fps=2, size=224)
    jpgs = sorted((tmp_path / "frames" / video.stem).glob("*.jpg"))
    assert n == len(jpgs) == 6  # 3 seconds x 2 fps
    with Image.open(jpgs[0]) as img:
        assert img.size == (224, 224)
    assert not (tmp_path / "frames" / f"{video.stem}.tmp").exists()


@needs_ffmpeg
def test_extract_frames_is_resumable(raw_dir, tmp_path):
    video = frames.find_videos(raw_dir)[0]
    frames.extract_frames(video, tmp_path / "frames")
    first_jpg = next((tmp_path / "frames" / video.stem).glob("*.jpg"))
    mtime = first_jpg.stat().st_mtime_ns
    frames.extract_frames(video, tmp_path / "frames")  # second call must skip the video
    assert first_jpg.stat().st_mtime_ns == mtime


@needs_ffmpeg
def test_cli_writes_shard_csvs_and_merges(raw_dir, tmp_path):
    out, shards = tmp_path / "frames", tmp_path / "shards"
    for shard in range(2):
        code = frames.main(["--input", str(raw_dir), "--output", str(out), "--shards-dir", str(shards),
                            "--shard", str(shard), "--num-shards", "2"])
        assert code == 0
    assert len(list(shards.glob("metadata_shard*_of002.csv"))) == 2

    merged_path = tmp_path / "metadata.csv"
    frames.main(["--merge", "--shards-dir", str(shards), "--metadata-path", str(merged_path)])
    df = pd.read_csv(merged_path)
    assert list(df.columns) == frames.METADATA_COLUMNS
    assert sorted(df["class_name"]) == ["Abuse", "Normal"]
    assert set(df["rel_path"]) == {"Abuse/Abuse001_x264.mp4", "Training_Normal_Videos_Anomaly/Normal_Videos001_x264.mp4"}
    assert (df["n_extracted_frames"] == 6).all()
    assert json.loads((out / "Abuse001_x264" / "meta.json").read_text())["rel_path"] == "Abuse/Abuse001_x264.mp4"


@needs_ffmpeg
def test_delete_raw_keeps_rows_on_rerun(raw_dir, tmp_path):
    out, shards = tmp_path / "frames", tmp_path / "shards"
    args = ["--input", str(raw_dir), "--output", str(out), "--shards-dir", str(shards)]
    frames.main(args + ["--delete-raw"])
    assert frames.find_videos(raw_dir) == []  # videos deleted after extraction
    frames.main(args)  # re-run with an empty input folder
    df = pd.read_csv(frames.shard_csv_path(0, 1, shards))
    assert len(df) == 2  # rows from the first run are kept
