"""Small loaders and tables for the exploratory data analysis (notebooks/01_eda.ipynb).

Everything here reads only the official UCF-Crime annotation files in data/annotations/, so it runs
on a laptop without any video. Video properties (duration, resolution, fps) need metadata.csv,
which is built on the cluster by crimewatch.frames.

The official test split is only *described* here (how many videos, how long the crimes are). It is
never used to choose a model, a threshold or a hyperparameter.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd

from crimewatch import config
from crimewatch.frames import class_name_of

# "Note: Ours videos have 30 frames per second." (data/annotations/ReadMe-Anomaly-Detection.txt).
# The temporal annotations count frames at this original rate, not at our extracted 2 fps.
VIDEO_FPS: int = 30

SPLIT_FILES: dict[str, str] = {"train": "Anomaly_Train.txt", "test": "Anomaly_Test.txt"}
TEMPORAL_FILE: str = "Temporal_Anomaly_Annotation_for_Testing_Videos.txt"


def video_id_of(name: str) -> str:
    """'Abuse/Abuse001_x264.mp4' or 'Abuse001_x264.mp4' -> 'Abuse001_x264' (the id used for frame folders)."""
    return Path(name.strip()).stem


def load_official_split(split: Literal["train", "test"],
                        annotations_dir: str | Path = config.ANNOTATIONS_DIR) -> pd.DataFrame:
    """Read one official split file into a table with one row per video.

    Args:
        split: "train" (Anomaly_Train.txt) or "test" (Anomaly_Test.txt).
        annotations_dir: folder holding the official files.

    Returns:
        DataFrame with columns video_id, rel_path, class_name, label (1 = crime, 0 = normal), split.
    """
    lines = (Path(annotations_dir) / SPLIT_FILES[split]).read_text().splitlines()
    rel_paths = [line.strip() for line in lines if line.strip()]
    df = pd.DataFrame({"video_id": [video_id_of(p) for p in rel_paths], "rel_path": rel_paths})
    df["class_name"] = df["rel_path"].map(class_name_of)
    df["label"] = (df["class_name"] != "Normal").astype(int)
    df["split"] = split
    return df


def load_official_videos(annotations_dir: str | Path = config.ANNOTATIONS_DIR) -> pd.DataFrame:
    """Both official splits stacked (train first, then test), same columns as load_official_split."""
    return pd.concat([load_official_split(s, annotations_dir) for s in ("train", "test")], ignore_index=True)


def class_count_table(videos: pd.DataFrame) -> pd.DataFrame:
    """Videos per class and split, as counts and as % of the split, in config.CLASS_NAMES order.

    Args:
        videos: output of load_official_videos (needs class_name and split columns).

    Returns:
        DataFrame indexed by class name with columns <split>_n and <split>_pct for each split.
    """
    counts = pd.crosstab(videos["class_name"], videos["split"])
    counts = counts[[s for s in ("train", "val", "test") if s in counts.columns]]  # train first
    counts = counts.reindex([c for c in config.CLASS_NAMES if c in counts.index]).fillna(0).astype(int)
    table = pd.DataFrame(index=counts.index)
    for split in counts.columns:
        table[f"{split}_n"] = counts[split]
        table[f"{split}_pct"] = (100 * counts[split] / counts[split].sum()).round(1)
    return table


def load_temporal_annotations(annotations_dir: str | Path = config.ANNOTATIONS_DIR,
                              fps: int = VIDEO_FPS) -> pd.DataFrame:
    """Read the frame-level annotations of the test videos: one row per crime EVENT.

    Each line of the file is: video name, class, start1, end1, start2, end2, where -1 means "no event".
    A crime video can contain one or two events; normal videos have none and give no rows.

    Args:
        annotations_dir: folder holding Temporal_Anomaly_Annotation_for_Testing_Videos.txt.
        fps: frame rate of the original videos (30, from the dataset ReadMe), to convert frames to seconds.

    Returns:
        DataFrame with columns video_id, class_name, event_idx (1 or 2), start_frame, end_frame,
        start_sec, end_sec, duration_sec.
    """
    rows = []
    for line in (Path(annotations_dir) / TEMPORAL_FILE).read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        name, class_name, *frames = parts
        frames = [int(f) for f in frames]
        for event_idx, (start, end) in enumerate(zip(frames[0::2], frames[1::2]), start=1):
            if start >= 0 and end >= 0:
                rows.append({"video_id": video_id_of(name), "class_name": class_name,
                             "event_idx": event_idx, "start_frame": start, "end_frame": end})
    events = pd.DataFrame(rows, columns=["video_id", "class_name", "event_idx", "start_frame", "end_frame"])
    events["start_sec"] = events["start_frame"] / fps
    events["end_sec"] = events["end_frame"] / fps
    events["duration_sec"] = events["end_sec"] - events["start_sec"]
    return events


def events_per_video(events: pd.DataFrame, videos: pd.DataFrame) -> pd.Series:
    """Number of annotated events per test crime video (0 would mean a crime video without annotation).

    Args:
        events: output of load_temporal_annotations.
        videos: official videos; only test crime videos (split == "test", label == 1) are counted.

    Returns:
        Series indexed by video_id with the number of events.
    """
    crime_test = videos[(videos["split"] == "test") & (videos["label"] == 1)]["video_id"]
    return events.groupby("video_id").size().reindex(crime_test, fill_value=0)
