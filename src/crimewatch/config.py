"""Project paths, the random seed and the preprocessing constants shared by every module.

Every path in the project comes from here, so nobody hard-codes "../data" in a notebook.
Importing this module only builds Path objects: it never creates or deletes folders.
"""

import os
from pathlib import Path

# src/crimewatch/config.py -> parents[0] = crimewatch/, parents[1] = src/, parents[2] = project root.
# This works because the package is installed in editable mode (pip install -e .).
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# Big, regenerable data (videos, frames, features). On the IE cluster, scripts/cluster_env.sh sets
# CRIMEWATCH_DATA_DIR=/home/slandinez/crimewatch_data (see README, "Running on the IE cluster").
DATA_DIR: Path = Path(os.environ.get("CRIMEWATCH_DATA_DIR", PROJECT_ROOT / "data")).expanduser().resolve()
RAW_DIR: Path = DATA_DIR / "raw"            # original .mp4 videos (gitignored)
FRAMES_DIR: Path = DATA_DIR / "frames"      # JPEGs at FPS frames per second, IMG_SIZE x IMG_SIZE (gitignored)
FEATURES_DIR: Path = DATA_DIR / "features"  # cached ResNet-18 / I3D features (gitignored)
I3D_DIR: Path = FEATURES_DIR / "i3d"            # downloaded 10-crop I3D features, ~10 GB (cluster only)
I3D_MEAN_DIR: Path = FEATURES_DIR / "i3d_mean"  # same features averaged over the crops, float16 (shared)
METADATA_PATH: Path = DATA_DIR / "metadata.csv"  # one row per video, built by crimewatch.frames --merge

# Small files committed to git. They always stay in the repo, even when CRIMEWATCH_DATA_DIR is set,
# so every teammate and every cluster job uses exactly the same split.
ANNOTATIONS_DIR: Path = PROJECT_ROOT / "data" / "annotations"  # official Anomaly_Train.txt / Anomaly_Test.txt
SPLITS_DIR: Path = PROJECT_ROOT / "data" / "splits"            # train.csv, val.csv, test.csv

# Outputs
RESULTS_DIR: Path = PROJECT_ROOT / "results"           # one subfolder per model (metrics.json, predictions.csv, ...)
FIGURES_DIR: Path = RESULTS_DIR / "figures"            # every figure in the report
CHECKPOINTS_DIR: Path = RESULTS_DIR / "checkpoints"    # model weights (*.pt / *.pth are gitignored)

# Reproducibility and preprocessing (see "Data rules" in CLAUDE.md)
SEED: int = 42
FPS: int = 2            # frames extracted per second of video
IMG_SIZE: int = 224     # frames resized to 224 x 224, the input size of ImageNet-pretrained CNNs
SEGMENT_LEN: int = 16   # frames per segment: 16 frames at 2 fps = 8 seconds of video

# Index 0 is Normal; the 13 UCF-Crime anomaly classes follow in alphabetical order.
# The names match the dataset's folder names (e.g. "RoadAccidents").
CLASS_NAMES: list[str] = [
    "Normal",
    "Abuse",
    "Arrest",
    "Arson",
    "Assault",
    "Burglary",
    "Explosion",
    "Fighting",
    "RoadAccidents",
    "Robbery",
    "Shooting",
    "Shoplifting",
    "Stealing",
    "Vandalism",
]
