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

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from crimewatch import config
from crimewatch.frames import class_name_of

# "Note: Ours [sic] videos have 30 frames per second." (data/annotations/ReadMe-Anomaly-Detection.txt).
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


# ---------------------------------------------------------------- comparison with the paper

# Table 2 of Sultani, Chen & Shah (2018), "Number of videos of each anomaly in our dataset. Numbers in
# brackets represent the number of videos in the training set." Read from arXiv 1801.04264v3 (HTML),
# https://arxiv.org/abs/1801.04264. {class: (total videos, training videos)}; test = total - training.
PAPER_TABLE2: dict[str, tuple[int, int]] = {
    "Abuse": (50, 48), "Arrest": (50, 45), "Arson": (50, 41), "Assault": (50, 47),
    "Burglary": (100, 87), "Explosion": (50, 29), "Fighting": (50, 45), "RoadAccidents": (150, 127),
    "Robbery": (150, 145), "Shooting": (50, 27), "Shoplifting": (50, 29), "Stealing": (100, 95),
    "Vandalism": (50, 45), "Normal": (950, 800),
}


def paper_count_comparison(videos: pd.DataFrame) -> pd.DataFrame:
    """Compare our videos per class and official split with Table 2 of the paper.

    Args:
        videos: output of load_official_videos (official train / test, before our val split).

    Returns:
        DataFrame indexed by class (config.CLASS_NAMES order) with paper_train, paper_test, ours_train,
        ours_test and match (True when both splits agree).
    """
    counts = pd.crosstab(videos["class_name"], videos["split"])
    rows = []
    for name in config.CLASS_NAMES:
        total, train = PAPER_TABLE2[name]
        ours_train = int(counts.loc[name, "train"]) if name in counts.index else 0
        ours_test = int(counts.loc[name, "test"]) if name in counts.index else 0
        rows.append({"class_name": name, "paper_train": train, "paper_test": total - train,
                     "ours_train": ours_train, "ours_test": ours_test})
    table = pd.DataFrame(rows).set_index("class_name")
    table["match"] = (table["paper_train"] == table["ours_train"]) & (table["paper_test"] == table["ours_test"])
    return table


# ---------------------------------------------------------------- video properties

def load_split_csvs(splits_dir: str | Path = config.SPLITS_DIR) -> pd.DataFrame:
    """Our three splits (train / val / test CSVs written by crimewatch.splits) stacked in one table."""
    return pd.concat([pd.read_csv(Path(splits_dir) / f"{s}.csv") for s in ("train", "val", "test")],
                     ignore_index=True)


def load_video_table(metadata_path: str | Path = config.METADATA_PATH,
                     splits_dir: str | Path = config.SPLITS_DIR) -> pd.DataFrame:
    """One row per video: our split (train / val / test) joined with metadata.csv.

    Adds n_segments: number of 8 s segments (SEGMENT_LEN frames at 2 fps) the video gives. The last
    segment is padded by repeating the last frame, so a video always has at least one segment.

    Args:
        metadata_path: metadata.csv from crimewatch.frames (one row per video).
        splits_dir: folder with train.csv, val.csv, test.csv.

    Returns:
        DataFrame with the split columns plus orig_fps, n_frames, duration_s, width, height,
        n_extracted_frames and n_segments.

    Raises:
        ValueError: if a video of the splits has no metadata row.
    """
    meta = pd.read_csv(metadata_path).drop(columns=["rel_path", "class_name"], errors="ignore")
    table = load_split_csvs(splits_dir).merge(meta, on="video_id", how="left", validate="one_to_one")
    missing = table["duration_s"].isna().sum()
    if missing:
        raise ValueError(f"{missing} videos of the splits have no row in {metadata_path}")
    table["n_segments"] = -(-table["n_extracted_frames"] // config.SEGMENT_LEN)  # ceiling division
    return table


# ---------------------------------------------------------------- crime coverage

def crime_coverage(events: pd.DataFrame, video_table: pd.DataFrame,
                   segment_sec: float = config.SEGMENT_LEN / config.FPS) -> pd.DataFrame:
    """How much of each annotated crime video is actually crime, in seconds and in 8 s segments.

    Args:
        events: output of load_temporal_annotations (one row per event).
        video_table: output of load_video_table (needs video_id, class_name, duration_s, n_segments).
        segment_sec: segment length in seconds (16 frames at 2 fps = 8 s).

    Returns:
        DataFrame indexed by video_id with class_name, duration_s, crime_sec, coverage (crime_sec /
        duration_s, at most 1), n_segments, crime_segments (segments overlapping any event) and
        segment_coverage (crime_segments / n_segments).
    """
    info = video_table.set_index("video_id")
    rows = []
    for video_id, ev in events.groupby("video_id"):
        duration = float(info.at[video_id, "duration_s"])
        n_seg = int(info.at[video_id, "n_segments"])
        # Some annotations end 1 or 2 frames after the video's last frame: clip them to the video.
        starts, ends = ev["start_sec"].clip(0, duration), ev["end_sec"].clip(0, duration)
        crime_sec = float((ends - starts).sum())
        seg_start = [k * segment_sec for k in range(n_seg)]
        crime_segments = sum(any(s < e and s + segment_sec > b for b, e in zip(starts, ends)) for s in seg_start)
        rows.append({"video_id": video_id, "class_name": info.at[video_id, "class_name"],
                     "duration_s": duration, "crime_sec": crime_sec, "coverage": min(1.0, crime_sec / duration),
                     "n_segments": n_seg, "crime_segments": crime_segments,
                     "segment_coverage": crime_segments / n_seg})
    return pd.DataFrame(rows).set_index("video_id")


# ---------------------------------------------------------------- image quality and lighting

def frame_quality(image: np.ndarray) -> dict[str, float]:
    """Simple quality and lighting numbers for one RGB uint8 frame (no person is analysed).

    - brightness: mean grey level, 0 (black) to 255 (white). Low values = night or dark scenes.
    - contrast: standard deviation of the grey levels. Low values = flat, foggy or washed-out images.
    - sharpness: variance of the Laplacian (an edge detector). Low values = blurry or heavily compressed.
    - colourfulness: mean absolute difference between colour channels. Close to 0 = black and white
      (typical of night-vision / infrared CCTV).
    """
    rgb = image.astype(np.float32)
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    channel_diff = (np.abs(rgb[..., 0] - rgb[..., 1]) + np.abs(rgb[..., 1] - rgb[..., 2])) / 2
    return {"brightness": float(grey.mean()), "contrast": float(grey.std()),
            "sharpness": float(cv2.Laplacian(grey, cv2.CV_64F).var()),
            "colourfulness": float(channel_diff.mean())}


def video_quality_table(frames_dir: str | Path, video_ids: list[str]) -> pd.DataFrame:
    """Median of frame_quality over the sampled frames of each video (e.g. frames_16_per_video).

    Args:
        frames_dir: folder with one sub-folder of JPEG frames per video_id.
        video_ids: videos to measure; videos without frames are skipped.

    Returns:
        DataFrame indexed by video_id with brightness, contrast, sharpness, colourfulness and n_sampled_frames.
    """
    rows = []
    for video_id in video_ids:
        paths = sorted((Path(frames_dir) / video_id).glob("*.jpg"))
        if not paths:
            continue
        values = []
        for path in paths:
            with Image.open(path) as img:
                values.append(frame_quality(np.asarray(img.convert("RGB"))))
        row = pd.DataFrame(values).median().to_dict()
        rows.append({"video_id": video_id, **row, "n_sampled_frames": len(paths)})
    return pd.DataFrame(rows).set_index("video_id")


# ---------------------------------------------------------------- features

def mean_features(features_dir: str | Path, video_ids: list[str]) -> np.ndarray:
    """Average the per-frame ResNet-18 features of each video into one vector.

    Args:
        features_dir: folder with one <video_id>.npy of shape (n_frames, 512) per video.
        video_ids: videos to load, in the order of the returned rows.

    Returns:
        float32 array of shape (len(video_ids), feature_dim).
    """
    return np.stack([np.load(Path(features_dir) / f"{v}.npy").astype(np.float32).mean(axis=0) for v in video_ids])
