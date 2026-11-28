"""Build the train/val/test split CSVs from the official UCF-Crime split files, with no leakage.

    python -m crimewatch.splits          # writes data/splits/{train,val,test}.csv

How the three splits are made:
    test   = Anomaly_Test.txt, unchanged. Used ONLY for the final evaluation.
    val    = 15 % of the videos in Anomaly_Train.txt, stratified by class (all 14 classes), seed 42.
    train  = the remaining 85 % of Anomaly_Train.txt.

The split is done on whole videos, never on frames or segments: segments of one video share the
camera, scene and lighting, so putting some in train and others in val would let a model score well
by recognising the scene, and validation would overestimate how it does on unseen cameras.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from crimewatch import config
from crimewatch.eda import load_official_split

SPLIT_NAMES: tuple[str, str, str] = ("train", "val", "test")
SPLIT_COLUMNS: list[str] = ["video_id", "rel_path", "class_name", "label", "split"]
VAL_FRAC: float = 0.15


def make_splits(annotations_dir: str | Path = config.ANNOTATIONS_DIR,
                val_frac: float = VAL_FRAC,
                seed: int = config.SEED) -> dict[str, pd.DataFrame]:
    """Split the official train videos into train and val; keep the official test split as it is.

    Stratifying by class_name (14 classes, not just crime/normal) gives every class about the same
    share in val as in train. Without it, a small class such as Shooting (27 train videos) could end
    up with 1 or 8 val videos by chance, and the val class mix, which the decision threshold is tuned
    on, would drift from the training one.

    Args:
        annotations_dir: folder holding Anomaly_Train.txt and Anomaly_Test.txt.
        val_frac: fraction of the official train videos moved to val.
        seed: random seed of the split.

    Returns:
        {"train": df, "val": df, "test": df}, each with columns SPLIT_COLUMNS, sorted by video_id.
    """
    official_train = load_official_split("train", annotations_dir)
    test = load_official_split("test", annotations_dir)

    train, val = train_test_split(official_train, test_size=val_frac,
                                  stratify=official_train["class_name"], random_state=seed)
    train = train.assign(split="train")
    val = val.assign(split="val")

    splits = {name: df[SPLIT_COLUMNS].sort_values("video_id").reset_index(drop=True)
              for name, df in zip(SPLIT_NAMES, (train, val, test))}
    check_no_leakage(splits, annotations_dir)
    return splits


def check_no_leakage(splits: dict[str, pd.DataFrame],
                     annotations_dir: str | Path = config.ANNOTATIONS_DIR) -> None:
    """Raise ValueError if a video is in two splits, or if the splits do not match the official files.

    Checks: no duplicate video_id inside a split, no video_id shared by two splits, train + val equal
    the official train list exactly, and test equals the official test list exactly.
    """
    ids = {name: df["video_id"] for name, df in splits.items()}
    for name, s in ids.items():
        if s.duplicated().any():
            raise ValueError(f"{name} has duplicate video_ids: {s[s.duplicated()].tolist()[:5]}")

    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        shared = set(ids[a]) & set(ids[b])
        if shared:
            raise ValueError(f"{len(shared)} videos are in both {a} and {b}, e.g. {sorted(shared)[:5]}")

    official_train = set(load_official_split("train", annotations_dir)["video_id"])
    official_test = set(load_official_split("test", annotations_dir)["video_id"])
    if set(ids["train"]) | set(ids["val"]) != official_train:
        raise ValueError("train + val do not match the videos of Anomaly_Train.txt")
    if set(ids["test"]) != official_test:
        raise ValueError("test does not match the videos of Anomaly_Test.txt")


def write_splits(splits: dict[str, pd.DataFrame], splits_dir: str | Path = config.SPLITS_DIR) -> list[Path]:
    """Write each split to <splits_dir>/<name>.csv and return the paths."""
    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, df in splits.items():
        path = splits_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        paths.append(path)
    return paths


def split_summary(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Videos per class (rows, config.CLASS_NAMES order) and split (columns), with a Total row."""
    counts = pd.concat(splits.values()).pivot_table(index="class_name", columns="split", values="video_id",
                                                    aggfunc="count", fill_value=0)
    counts = counts.reindex(index=config.CLASS_NAMES, columns=list(SPLIT_NAMES), fill_value=0)
    counts.loc["Total"] = counts.sum()
    return counts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options. --help prints them and exits before anything is written."""
    p = argparse.ArgumentParser(
        prog="python -m crimewatch.splits",
        description="Build data/splits/{train,val,test}.csv from the official UCF-Crime split files: "
                    "val = 15%% of official train, stratified by class, split by video, seed 42; "
                    "test = Anomaly_Test.txt unchanged.")
    p.add_argument("--annotations-dir", type=Path, default=config.ANNOTATIONS_DIR,
                   help="folder with Anomaly_Train.txt and Anomaly_Test.txt (default: %(default)s)")
    p.add_argument("--out-dir", type=Path, default=config.SPLITS_DIR,
                   help="where the three CSVs are written (default: %(default)s)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Build the splits, write them and print the counts per class and split."""
    args = parse_args(argv)
    splits = make_splits(args.annotations_dir)
    for path in write_splits(splits, args.out_dir):
        print("Wrote", path)
    print(split_summary(splits).to_string())


if __name__ == "__main__":
    main()
