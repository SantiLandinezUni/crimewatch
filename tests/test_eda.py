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
