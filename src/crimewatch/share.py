"""Small copies of the processed data for teammates: a dev subset and 16 sample frames per video.

Usage:
    python -m crimewatch.share dev-subset --per-class 3
    python -m crimewatch.share sample-frames --output <folder> --n 16

The dev subset has the same layout as the data folder (frames/, features/resnet18/, metadata.csv),
so a teammate only sets CRIMEWATCH_DATA_DIR=<dev subset folder> and their code runs unchanged.

The frames are NOT face-blurred: they are for development only. Anything shown in a notebook,
figure, the app or slides goes through crimewatch.privacy.blur_faces first.
"""

import argparse
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from crimewatch import config
from crimewatch.features import FEATURE_NAME

log = logging.getLogger(__name__)


def make_dev_subset(per_class: int = 3, seed: int = config.SEED, data_dir: str | Path = config.DATA_DIR,
                    out_dir: str | Path | None = None) -> pd.DataFrame:
    """Copy the frames, features and metadata of a few random videos per class into a dev subset folder.

    Only videos with both frames and features are used. Classes with fewer videos than per_class
    give all their videos.

    Args:
        per_class: videos to copy for each class.
        seed: random seed, so everyone who runs it gets the same videos.
        data_dir: data folder with frames/, features/resnet18/ and metadata.csv.
        out_dir: destination; default <data_dir>/dev_subset.

    Returns:
        The metadata rows of the copied videos (also saved as <out_dir>/metadata.csv).
    """
    data_dir = Path(data_dir)
    out_dir = Path(out_dir) if out_dir else data_dir / "dev_subset"
    frames_dir, features_dir = data_dir / "frames", data_dir / "features" / FEATURE_NAME

    meta = pd.read_csv(data_dir / "metadata.csv")
    ready = meta[meta["video_id"].map(lambda v: (frames_dir / v).is_dir() and (features_dir / f"{v}.npy").exists())]
    picked = []
    for _, group in ready.groupby("class_name"):
        picked.append(group.sample(n=min(per_class, len(group)), random_state=seed))
    subset = pd.concat(picked).sort_values("rel_path").reset_index(drop=True)

    (out_dir / "features" / FEATURE_NAME).mkdir(parents=True, exist_ok=True)
    for video_id in subset["video_id"]:
        shutil.copytree(frames_dir / video_id, out_dir / "frames" / video_id, dirs_exist_ok=True)
        shutil.copy2(features_dir / f"{video_id}.npy", out_dir / "features" / FEATURE_NAME / f"{video_id}.npy")
    subset.to_csv(out_dir / "metadata.csv", index=False)
    log.info("Dev subset: %d videos from %d classes in %s", len(subset), subset["class_name"].nunique(), out_dir)
    return subset


def evenly_spaced_indices(n_total: int, n_pick: int = 16) -> list[int]:
    """Return n_pick frame indices spread evenly over a video, always including the first and last frame.

    Example: 100 frames, 4 picks -> [0, 33, 66, 99]. A video with n_pick frames or fewer gives all of them.
    """
    if n_total <= n_pick:
        return list(range(n_total))
    return np.linspace(0, n_total - 1, n_pick).round().astype(int).tolist()


def sample_frames(frames_dir: str | Path = config.FRAMES_DIR, out_dir: str | Path = config.DATA_DIR / "frames_sample",
                  n_per_video: int = 16) -> int:
    """Copy n_per_video evenly spaced frames of every video into <out_dir>/<video_id>/.

    Args:
        frames_dir: root folder of all frames.
        out_dir: destination folder.
        n_per_video: frames to keep per video.

    Returns:
        The total number of frames copied.
    """
    total = 0
    for video_dir in sorted(d for d in Path(frames_dir).iterdir() if d.is_dir() and not d.name.endswith(".tmp")):
        jpgs = sorted(video_dir.glob("*.jpg"))
        dest = Path(out_dir) / video_dir.name
        dest.mkdir(parents=True, exist_ok=True)
        for idx in evenly_spaced_indices(len(jpgs), n_per_video):
            shutil.copy2(jpgs[idx], dest / jpgs[idx].name)  # keep the name: it gives the frame's time
            total += 1
    log.info("Copied %d frames to %s", total, out_dir)
    return total


def main(argv: list[str] | None = None) -> int:
    """Command line with two subcommands: dev-subset and sample-frames."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Make small copies of the processed data for the team.")
    sub = parser.add_subparsers(dest="command", required=True)

    dev = sub.add_parser("dev-subset", help="copy a few videos per class (frames + features + metadata)")
    dev.add_argument("--per-class", type=int, default=3)
    dev.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    dev.add_argument("--output", type=Path, default=None, help="default: <data dir>/dev_subset")

    sample = sub.add_parser("sample-frames", help="copy N evenly spaced frames per video")
    sample.add_argument("--frames-dir", type=Path, default=config.FRAMES_DIR)
    sample.add_argument("--output", type=Path, required=True)
    sample.add_argument("--n", type=int, default=16)

    args = parser.parse_args(argv)
    if args.command == "dev-subset":
        make_dev_subset(args.per_class, config.SEED, args.data_dir, args.output)
    else:
        sample_frames(args.frames_dir, args.output, args.n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
