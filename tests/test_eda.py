"""Tests for crimewatch.eda on tiny fake annotation files (and one check on the real ones, if present)."""

import pytest

from crimewatch import config, eda


@pytest.fixture
def ann_dir(tmp_path):
    """A fake annotations folder with 3 train videos, 3 test videos and their temporal annotations."""
    (tmp_path / "Anomaly_Train.txt").write_text(
        "Abuse/Abuse001_x264.mp4\nArson/Arson001_x264.mp4\nTraining_Normal_Videos_Anomaly/Normal_Videos001_x264.mp4\n")
    (tmp_path / "Anomaly_Test.txt").write_text(
        "Abuse/Abuse028_x264.mp4\nArson/Arson011_x264.mp4\nTesting_Normal_Videos_Anomaly/Normal_Videos_003_x264.mp4\n")
    (tmp_path / eda.TEMPORAL_FILE).write_text(
        "Abuse028_x264.mp4  Abuse  165  240  -1  -1  \n"
        "Arson011_x264.mp4  Arson  150  420  680  1267  \n"
        "Normal_Videos_003_x264.mp4  Normal  -1  -1  -1  -1  \n")
    return tmp_path


def test_load_official_split(ann_dir):
    df = eda.load_official_split("train", ann_dir)
    assert list(df.columns) == ["video_id", "rel_path", "class_name", "label", "split"]
    assert df["video_id"].tolist() == ["Abuse001_x264", "Arson001_x264", "Normal_Videos001_x264"]
    assert df["class_name"].tolist() == ["Abuse", "Arson", "Normal"]
    assert df["label"].tolist() == [1, 1, 0]


def test_class_count_table(ann_dir):
    table = eda.class_count_table(eda.load_official_videos(ann_dir))
    assert table.index.tolist() == ["Normal", "Abuse", "Arson"]  # config.CLASS_NAMES order
    assert table.loc["Abuse", "train_n"] == 1 and table.loc["Abuse", "test_pct"] == pytest.approx(33.3)


def test_temporal_annotations_one_row_per_event(ann_dir):
    events = eda.load_temporal_annotations(ann_dir)
    assert len(events) == 3  # Abuse: 1 event, Arson: 2 events, Normal: none
    first = events.iloc[0]
    assert (first["video_id"], first["start_sec"], first["duration_sec"]) == ("Abuse028_x264", 5.5, 2.5)
    per_video = eda.events_per_video(events, eda.load_official_videos(ann_dir))
    assert per_video.to_dict() == {"Abuse028_x264": 1, "Arson011_x264": 2}


@pytest.mark.skipif(not (config.ANNOTATIONS_DIR / "Anomaly_Train.txt").exists(), reason="no official files")
def test_real_files_have_the_published_sizes():
    videos = eda.load_official_videos()
    assert (videos["split"] == "train").sum() == 1610 and (videos["split"] == "test").sum() == 290
    assert set(videos["class_name"]) == set(config.CLASS_NAMES)


# ---------------------------------------------------------------- new helpers

import numpy as np
import pandas as pd
from PIL import Image


def test_paper_comparison_flags_differences(ann_dir):
    table = eda.paper_count_comparison(eda.load_official_videos(ann_dir))
    assert table.loc["Abuse", "paper_train"] == 48 and table.loc["Abuse", "paper_test"] == 2
    assert table.loc["Abuse", "ours_train"] == 1 and not table.loc["Abuse", "match"]  # fake data differs


@pytest.mark.skipif(not (config.ANNOTATIONS_DIR / "Anomaly_Train.txt").exists(), reason="no official files")
def test_real_counts_match_the_paper():
    assert eda.paper_count_comparison(eda.load_official_videos())["match"].all()


@pytest.fixture
def video_table(tmp_path):
    """Two test crime videos with metadata: 40 s (5 segments) and 10 s (2 segments)."""
    splits = tmp_path / "splits"
    splits.mkdir()
    cols = "video_id,rel_path,class_name,label,split\n"
    (splits / "train.csv").write_text(cols + "Abuse001_x264,Abuse/Abuse001_x264.mp4,Abuse,1,train\n")
    (splits / "val.csv").write_text(cols)
    (splits / "test.csv").write_text(cols + "Abuse028_x264,Abuse/Abuse028_x264.mp4,Abuse,1,test\n"
                                     "Arson011_x264,Arson/Arson011_x264.mp4,Arson,1,test\n")
    meta = tmp_path / "metadata.csv"
    meta.write_text("video_id,rel_path,class_name,orig_fps,n_frames,duration_s,width,height,n_extracted_frames\n"
                    "Abuse001_x264,x,Abuse,30,300,10,320,240,20\n"
                    "Abuse028_x264,x,Abuse,30,1200,40,320,240,80\n"
                    "Arson011_x264,x,Arson,30,300,10,320,240,17\n")
    return eda.load_video_table(meta, splits)


def test_load_video_table_counts_segments(video_table):
    assert len(video_table) == 3
    assert video_table.set_index("video_id")["n_segments"].to_dict() == {
        "Abuse001_x264": 2, "Abuse028_x264": 5, "Arson011_x264": 2}  # 20/16 -> 2, 80/16 -> 5, 17/16 -> 2


def test_crime_coverage(video_table):
    events = pd.DataFrame({"video_id": ["Abuse028_x264", "Arson011_x264", "Arson011_x264"],
                           "start_sec": [5.5, 0.0, 9.0], "end_sec": [8.0, 2.0, 12.0]})
    cov = eda.crime_coverage(events, video_table)
    abuse, arson = cov.loc["Abuse028_x264"], cov.loc["Arson011_x264"]
    assert abuse["crime_sec"] == pytest.approx(2.5) and abuse["coverage"] == pytest.approx(2.5 / 40)
    assert abuse["crime_segments"] == 1 and abuse["segment_coverage"] == pytest.approx(1 / 5)
    assert arson["crime_sec"] == pytest.approx(3.0)  # second event clipped at the 10 s video end
    assert arson["crime_segments"] == 2


def test_frame_quality_on_simple_images():
    grey = np.full((32, 32, 3), 100, dtype=np.uint8)
    q = eda.frame_quality(grey)
    assert q["brightness"] == pytest.approx(100) and q["contrast"] == 0 and q["sharpness"] == 0
    assert q["colourfulness"] == 0
    colour = grey.copy()
    colour[..., 0] = 200
    assert eda.frame_quality(colour)["colourfulness"] > 10


def test_video_quality_table_and_mean_features(tmp_path):
    rng = np.random.default_rng(42)
    for i in range(3):
        (tmp_path / "frames" / "v1").mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 256, (24, 24, 3), dtype=np.uint8)).save(tmp_path / "frames" / "v1" / f"{i}.jpg")
    table = eda.video_quality_table(tmp_path / "frames", ["v1", "missing"])
    assert table.index.tolist() == ["v1"] and table.loc["v1", "n_sampled_frames"] == 3
    (tmp_path / "feat").mkdir()
    np.save(tmp_path / "feat" / "v1.npy", np.array([[1, 2], [3, 4]], dtype=np.float16))
    assert eda.mean_features(tmp_path / "feat", ["v1"]).tolist() == [[2.0, 3.0]]
