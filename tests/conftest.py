"""Shared test fixtures: tiny synthetic videos and frame folders, so no test needs real UCF-Crime data."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image


def write_video(path: Path, seconds: int = 3, fps: int = 10, width: int = 64, height: int = 48) -> Path:
    """Write a small .mp4 with a white square moving over a black background."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for i in range(seconds * fps):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        x = (i * 2) % (width - 10)
        frame[10:20, x:x + 10] = 255
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    """A raw folder laid out like the UCF-Crime zips, with one crime and one normal 3-second video.

    Both rel_paths are real entries of Anomaly_Train.txt, so the annotation check finds them.
    """
    raw = tmp_path / "raw"
    write_video(raw / "Anomaly-Videos-Part-1" / "Abuse" / "Abuse001_x264.mp4")
    write_video(raw / "Training_Normal_Videos_Anomaly" / "Normal_Videos001_x264.mp4")
    return raw


@pytest.fixture
def frames_dir(tmp_path: Path) -> Path:
    """A frames folder with two videos of fake 224x224 JPEGs (5 and 3 frames), as crimewatch.frames makes."""
    root = tmp_path / "frames"
    rng = np.random.default_rng(42)
    for video_id, n in [("Abuse001_x264", 5), ("Arson002_x264", 3)]:
        (root / video_id).mkdir(parents=True)
        for i in range(1, n + 1):
            pixels = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(root / video_id / f"{i:06d}.jpg")
    return root
