"""Tests for crimewatch.train_mil on tiny fake I3D and ResNet-18 features (CPU, a few seconds)."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from crimewatch import metrics
from crimewatch import train_mil as T

CPU = torch.device("cpu")


# ---------------------------------------------------------------- timings

def test_segment_edges_cover_the_video_in_order():
    e = T.segment_edges(64, 32)
    assert e.shape == (32, 2)
    assert e[0, 0] == 0 and e[-1, 1] == 64
    assert (e[1:, 0] == e[:-1, 1]).all()                      # contiguous, no gaps


def test_segment_edges_short_video_never_has_empty_segment():
    e = T.segment_edges(5, 32)                                 # fewer rows than segments
    assert (e[:, 1] > e[:, 0]).all()
    assert e.max() <= 5


# ---------------------------------------------------------------- fake data

def make_fake(tmp_path, features, n_per_class=24):
    """Fake features: a crime video has a strong signal on feature 0 in a short stretch of time.

    i3d: official-train videos (our train + val) are stored as (32, 2048) in train/, test videos as
    (T, 2048) snippets in test/. resnet18: (n_frames, 512) per video.

    24 videos per class, not fewer: with ~8 bags per class the 512/2048-d network (dropout 0.6) drives
    the training loss to 0 by fitting each bag's noise and stays at chance on validation.
    """
    rng = np.random.default_rng(0)
    root = tmp_path / features
    dim = T.FEATURE_DIMS[features]
    rows, events = [], []
    for split in ("train", "val", "test"):
        for label, cls, prefix in [(1, "Abuse", "Abuse"), (0, "Normal", "Normal_Videos_")]:
            for i in range(n_per_class):
                vid = f"{prefix}{split}{i:03d}_x264"
                if features == "i3d":
                    n_rows = 32 if split != "test" else 96            # test: 96 snippets of 16/30 s
                    folder = root / ("test" if split == "test" else "train")
                    path = folder / f"{vid}_i3d.npy"
                    row_sec = T.I3D_SNIPPET_SEC
                else:
                    n_rows = 128                                       # 64 s at 2 fps
                    folder, path, row_sec = root, root / f"{vid}.npy", 1 / 2
                folder.mkdir(parents=True, exist_ok=True)
                x = rng.normal(0, 0.1, (n_rows, dim)).astype(np.float32)
                if label:
                    a, b = n_rows // 2, n_rows // 2 + n_rows // 8      # the "crime": 1/8 of the video
                    x[a:b, 0] += 3.0
                    if split == "test":
                        events.append({"video_id": vid, "start_sec": a * row_sec, "end_sec": b * row_sec - 1e-6})
                np.save(path, x.astype(np.float16))
                rows.append({"video_id": vid, "rel_path": f"{cls}/{vid}.mp4", "class_name": cls,
                             "label": label, "split": split})
    df = pd.DataFrame(rows)
    splits = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    return root, splits, pd.DataFrame(events)


# ---------------------------------------------------------------- bags

def test_load_bag_i3d_test_has_timings_and_train_does_not(tmp_path):
    root, splits, _ = make_fake(tmp_path, "i3d", n_per_class=1)
    bag, sec = T.load_bag(splits["test"]["video_id"][0], "i3d", root)
    assert bag.shape == (32, 2048)
    assert sec[0, 0] == 0 and sec[-1, 1] == pytest.approx(96 * 16 / 30)   # whole video, in seconds
    bag, sec = T.load_bag(splits["val"]["video_id"][0], "i3d", root)
    assert bag.shape == (32, 2048) and sec is None


def test_load_bag_resnet18(tmp_path):
    root, splits, _ = make_fake(tmp_path, "resnet18", n_per_class=1)
    bag, sec = T.load_bag(splits["train"]["video_id"][0], "resnet18", root)
    assert bag.shape == (32, 512)
    assert sec[-1, 1] == pytest.approx(64.0)                    # 128 frames at 2 fps


def test_load_bag_explains_missing_resnet_features(tmp_path):
    with pytest.raises(FileNotFoundError, match="team Drive"):
        T.load_bag("Abuse001_x264", "resnet18", tmp_path)


# ---------------------------------------------------------------- training

def test_fit_keeps_best_epoch_and_stops_early(tmp_path):
    root, splits, _ = make_fake(tmp_path, "resnet18")
    bags = {s: T.load_bags(df, "resnet18", root)[0] for s, df in splits.items()}
    y = {s: df["label"].to_numpy() for s, df in splits.items()}
    cfg = T.TrainConfig(features="resnet18", batch_size=8, lr=0.05, epochs=60, patience=3)
    model, history = T.fit(cfg, bags["train"], y["train"], bags["val"], y["val"], CPU)
    assert len(history) < 60                                    # early stopping kicked in
    best = history["val_auc"].max()
    from sklearn.metrics import roc_auc_score
    val_scores = T.score_bags(model, torch.from_numpy(bags["val"]), CPU).max(axis=1)
    assert roc_auc_score(y["val"], val_scores) == pytest.approx(best)   # the returned model IS the best epoch


@pytest.mark.parametrize("features", ["i3d", "resnet18"])
def test_run_end_to_end(tmp_path, features):
    root, splits, events = make_fake(tmp_path, features)
    cfg = T.TrainConfig(features=features, batch_size=8, lr=0.05, epochs=40, patience=15)
    r = T.run(cfg, features_dir=root, splits=splits, events=events, results_dir=tmp_path / "results",
              checkpoints_dir=tmp_path / "ckpt", device=CPU)
    assert r["roc_auc"] > 0.9 and r["val_auc"] > 0.9        # wiring test: learns the fake signal
    assert r["frame_auc"] > 0.9                                 # finds the crime stretch inside the video

    folder = tmp_path / "results" / f"mil_{features}"
    for name in ("metrics.json", "config.json", "predictions.csv", "segment_scores.csv", "history.csv"):
        assert (folder / name).exists()
    assert (tmp_path / "ckpt" / f"mil_{features}.pt").exists()
    preds = pd.read_csv(folder / "predictions.csv")
    val = preds[preds["split"] == "val"]
    assert r["threshold"] == metrics.choose_threshold(val["label"], val["score"], "max_f1")   # from val only
    segs = pd.read_csv(folder / "segment_scores.csv")
    has_val_timings = segs["video_id"].isin(splits["val"]["video_id"]).any()
    assert has_val_timings == (features == "resnet18")         # I3D val files carry no timings
    assert json.loads((folder / "config.json").read_text())["optimizer"] == "Adagrad"


def test_quick_run_gets_its_own_name():
    assert T.TrainConfig(max_videos=40).model_name == "mil_i3d_max40"
    assert T.TrainConfig(features="resnet18").model_name == "mil_resnet18"
    with pytest.raises(ValueError):
        T.TrainConfig(features="c3d")
