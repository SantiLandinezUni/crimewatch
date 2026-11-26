"""Tests for crimewatch.splits on tiny fake annotation files (runs in well under a second, no videos)."""

import pandas as pd
import pytest

from crimewatch import splits as sp

# 20 videos per class in the fake official train list, so a 15 % stratified val gets 3 of each.
N_PER_CLASS = 20
TRAIN_CLASSES = ["Abuse", "Shooting", "Normal"]


def rel_path(class_name: str, i: int, split: str) -> str:
    folder = f"{split.capitalize()}ing_Normal_Videos_Anomaly" if class_name == "Normal" else class_name
    stem = f"Normal_Videos{i:03d}" if class_name == "Normal" else f"{class_name}{i:03d}"
    return f"{folder}/{stem}_x264.mp4"


@pytest.fixture
def ann_dir(tmp_path):
    """Fake Anomaly_Train.txt (20 Abuse, 20 Shooting, 20 Normal) and Anomaly_Test.txt (2 per class)."""
    train = [rel_path(c, i, "train") for c in TRAIN_CLASSES for i in range(1, N_PER_CLASS + 1)]
    test = [rel_path(c, i, "test") for c in TRAIN_CLASSES for i in range(100, 102)]
    (tmp_path / "Anomaly_Train.txt").write_text("\n".join(train) + "\n")
    (tmp_path / "Anomaly_Test.txt").write_text("\n".join(test) + "\n")
    return tmp_path


def test_splits_are_disjoint_and_cover_official_lists(ann_dir):
    s = sp.make_splits(ann_dir)
    ids = {name: set(df["video_id"]) for name, df in s.items()}
    assert ids["train"].isdisjoint(ids["val"])
    assert ids["train"].isdisjoint(ids["test"])
    assert ids["val"].isdisjoint(ids["test"])
    assert len(ids["train"]) + len(ids["val"]) == len(TRAIN_CLASSES) * N_PER_CLASS


def test_columns_and_split_values(ann_dir):
    s = sp.make_splits(ann_dir)
    for name, df in s.items():
        assert list(df.columns) == sp.SPLIT_COLUMNS
        assert set(df["split"]) == {name}
        assert (df["label"] == (df["class_name"] != "Normal").astype(int)).all()


def test_val_is_stratified_by_class(ann_dir):
    val = sp.make_splits(ann_dir)["val"]
    # 15 % of 20 = 3 videos of every class, not just a 15 % share of crime vs normal.
    assert val["class_name"].value_counts().to_dict() == {c: 3 for c in TRAIN_CLASSES}


def test_test_split_is_the_official_test_file(ann_dir):
    test = sp.make_splits(ann_dir)["test"]
    official = (ann_dir / "Anomaly_Test.txt").read_text().split()
    assert sorted(test["rel_path"]) == sorted(official)


def test_same_seed_gives_same_files(ann_dir, tmp_path):
    a = sp.write_splits(sp.make_splits(ann_dir), tmp_path / "a")
    b = sp.write_splits(sp.make_splits(ann_dir), tmp_path / "b")
    assert [p.read_bytes() for p in a] == [p.read_bytes() for p in b]


def test_different_seed_changes_val(ann_dir):
    v42 = set(sp.make_splits(ann_dir, seed=42)["val"]["video_id"])
    v0 = set(sp.make_splits(ann_dir, seed=0)["val"]["video_id"])
    assert v42 != v0


def test_check_no_leakage_catches_shared_video(ann_dir):
    s = sp.make_splits(ann_dir)
    leaked = dict(s, val=pd.concat([s["val"], s["test"].iloc[:1]]))
    with pytest.raises(ValueError, match="both val and test"):
        sp.check_no_leakage(leaked, ann_dir)


def test_check_no_leakage_catches_missing_video(ann_dir):
    s = sp.make_splits(ann_dir)
    dropped = dict(s, train=s["train"].iloc[1:])
    with pytest.raises(ValueError, match="Anomaly_Train"):
        sp.check_no_leakage(dropped, ann_dir)


def test_written_csvs_load_with_datasets_reader(ann_dir, tmp_path, monkeypatch):
    from crimewatch import config
    from crimewatch.datasets import load_split

    sp.write_splits(sp.make_splits(ann_dir), tmp_path)
    monkeypatch.setattr(config, "SPLITS_DIR", tmp_path)
    for name in sp.SPLIT_NAMES:
        assert set(load_split(name)["split"]) == {name}


def test_help_prints_usage_and_writes_nothing(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        sp.main(["--help", "--out-dir", str(tmp_path)])
    assert exit_info.value.code == 0
    assert "usage: python -m crimewatch.splits" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_main_writes_to_out_dir(ann_dir, tmp_path):
    sp.main(["--annotations-dir", str(ann_dir), "--out-dir", str(tmp_path / "out")])
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["test.csv", "train.csv", "val.csv"]
