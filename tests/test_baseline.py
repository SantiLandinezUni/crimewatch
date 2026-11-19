"""Tests for crimewatch.models.baseline on tiny fake ResNet-18 features (CPU, a few seconds)."""

import json

import numpy as np
import pandas as pd
import pytest

from crimewatch import metrics
from crimewatch.models import baseline as B

D = 8  # feature size of the fake features (the real ones have 512)


# ---------------------------------------------------------------- segment_features

def test_segment_features_averages_16_frames():
    frames = np.arange(32, dtype=float).repeat(D).reshape(32, D)   # frame i has value i everywhere
    segs = B.segment_features(frames)
    assert segs.shape == (2, D)
    assert segs[0, 0] == pytest.approx(np.mean(range(16)))
    assert segs[1, 0] == pytest.approx(np.mean(range(16, 32)))


def test_segment_features_pads_with_last_frame():
    frames = np.arange(18, dtype=float).repeat(D).reshape(18, D)   # 16 + 2 frames
    segs = B.segment_features(frames)
    assert segs.shape == (2, D)
    assert segs[1, 0] == pytest.approx((16 + 17 * 15) / 16)       # frame 17 repeated 14 more times


def test_segment_features_rejects_empty():
    with pytest.raises(ValueError):
        B.segment_features(np.zeros((0, D)))


# ---------------------------------------------------------------- weights

def test_every_video_counts_once_and_classes_balance():
    segments = [np.zeros((10, D)), np.zeros((2, D)), np.zeros((4, D))]   # two normal videos, one crime
    labels = np.array([0, 0, 1])
    X, y, w = B.segment_training_set(segments, labels)
    assert X.shape == (16, D) and y.tolist() == [0] * 12 + [1] * 4
    assert w[:10].sum() == pytest.approx(w[10:12].sum())                # long and short video weigh the same
    assert w[y == 0].sum() == pytest.approx(w[y == 1].sum())            # crime and normal weigh the same
    assert w.mean() == pytest.approx(1)                                 # keeps C on its usual scale


def test_training_set_needs_both_classes():
    with pytest.raises(ValueError, match="both"):
        B.segment_training_set([np.zeros((3, D))], np.array([1]))


# ---------------------------------------------------------------- fake dataset

def make_fake(tmp_path, n_per_class=6):
    """Fake features: crime videos have +1 on feature 0 everywhere and +3 in segment 1 (the "crime", 8-16 s).

    Clear-cut on purpose, so a correctly wired pipeline must reach video AUC 1 and frame AUC 1.
    """
    rng = np.random.default_rng(0)
    feats = tmp_path / "features"
    feats.mkdir()
    splits, rows = {}, []
    for split in ("train", "val", "test"):
        for label, cls, prefix in [(1, "Abuse", "Abuse"), (0, "Normal", "Normal_Videos_")]:
            for i in range(n_per_class):
                vid = f"{prefix}{split}{i:03d}_x264"
                n_frames = 16 * rng.integers(2, 5)
                x = rng.normal(0, 0.05, (n_frames, D))
                if label:
                    x[:, 0] += 1.0
                    x[16:32, 0] += 2.0                    # the "crime" is segment 1 (8 s to 16 s)
                np.save(feats / f"{vid}.npy", x.astype(np.float16))
                rows.append({"video_id": vid, "rel_path": f"{cls}/{vid}.mp4", "class_name": cls,
                             "label": label, "split": split})
    df = pd.DataFrame(rows)
    splits = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    crime_test = splits["test"].query("label == 1")["video_id"]
    events = pd.DataFrame({"video_id": crime_test, "start_sec": 8.0, "end_sec": 15.9})
    return feats, splits, events


def test_tune_picks_from_validation_and_separates_classes(tmp_path):
    feats, splits, _ = make_fake(tmp_path)
    segs = {s: B.load_video_segments(df["video_id"].tolist(), feats) for s, df in splits.items()}
    y = {s: df["label"].to_numpy() for s, df in splits.items()}
    model, table = B.tune(segs["train"], y["train"], segs["val"], y["val"], c_grid=(0.01, 1.0))
    assert len(table) == 2 * 3
    assert table["val_auc"].max() == 1.0
    assert (model.C, model.aggregation) == tuple(table.loc[table["val_auc"].idxmax(), ["C", "aggregation"]])


def test_load_video_segments_explains_missing_features(tmp_path):
    with pytest.raises(FileNotFoundError, match="team Drive"):
        B.load_video_segments(["Abuse001_x264"], tmp_path)


def test_run_end_to_end(tmp_path):
    feats, splits, events = make_fake(tmp_path)
    # One C only: this test checks the wiring. (With C=0.01 every score is squeezed near 0.5 and noise
    # can reorder segments inside crime videos; choosing C is covered by the tuning test above.)
    r = B.run(features_dir=feats, splits=splits, events=events, results_dir=tmp_path / "results",
              checkpoints_dir=tmp_path / "ckpt", c_grid=(1.0,))
    assert r["roc_auc"] == 1.0 and r["val_auc"] == 1.0
    assert r["frame_auc"] == 1.0                          # the crime segment scores highest
    assert r["threshold_rule"] == "max_f1 on validation"

    folder = tmp_path / "results" / "baseline_logreg"
    for name in ("metrics.json", "config.json", "predictions.csv", "segment_scores.csv", "tuning.csv"):
        assert (folder / name).exists()
    preds = pd.read_csv(folder / "predictions.csv")
    assert set(preds["split"]) == {"val", "test"}          # train is never scored or saved
    assert json.loads((folder / "metrics.json").read_text())["threshold"] == r["threshold"]

    # The threshold comes from validation scores only.
    val = preds[preds["split"] == "val"]
    assert r["threshold"] == metrics.choose_threshold(val["label"], val["score"], "max_f1")

    # The checkpoint reloads into the same predictions.
    model = B.LogRegBaseline()
    model.load(tmp_path / "ckpt" / "baseline_logreg.joblib")
    x = B.load_video_segments([preds.iloc[0]["video_id"]], feats)[0]
    assert model.predict_video(x) == pytest.approx(preds.iloc[0]["score"])


def test_quick_run_gets_its_own_name(tmp_path):
    feats, splits, events = make_fake(tmp_path)
    B.run(max_videos=4, features_dir=feats, splits=splits, events=events, results_dir=tmp_path / "results",
          checkpoints_dir=tmp_path / "ckpt", c_grid=(1.0,))
    assert (tmp_path / "results" / "baseline_logreg_max4" / "metrics.json").exists()
    assert not (tmp_path / "results" / "baseline_logreg").exists()


def test_predict_segments_accepts_app_shape(tmp_path):
    """The app passes (n_segments, 16, n_features); it must equal scoring the averaged segments."""
    feats, splits, _ = make_fake(tmp_path)
    segs = B.load_video_segments(splits["train"]["video_id"].tolist(), feats)
    model = B.LogRegBaseline(C=1.0).fit(segs, splits["train"]["label"].to_numpy())
    frames = np.load(feats / f"{splits['train']['video_id'][0]}.npy").astype(np.float32)
    per_frame = frames.reshape(-1, 16, D)
    assert np.allclose(model.predict_segments(per_frame), model.predict_segments(B.segment_features(frames)))
    assert B.LogRegBaseline.input_kind == "features"
