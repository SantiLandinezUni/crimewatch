"""Tests for crimewatch.train_temporal with tiny fake feature files (CPU, seconds)."""

import sys
import types

import numpy as np
import pandas as pd
import pytest
import torch

import crimewatch
from crimewatch import train_temporal as tt

CPU = torch.device("cpu")
D = 8


def install_fake_metrics(monkeypatch, module):
    """Replace crimewatch.metrics (Fede's module, not merged yet) by a stand-in for one test."""
    monkeypatch.setitem(sys.modules, "crimewatch.metrics", module)
    monkeypatch.setattr(crimewatch, "metrics", module, raising=False)


@pytest.fixture
def fake_data(tmp_path):
    """12 fake videos split 6/3/3, features (T, D) where crime videos contain a bright stretch."""
    rng = np.random.default_rng(0)
    feats_dir = tmp_path / "features"
    feats_dir.mkdir()
    rows = []
    for i in range(12):
        label = i % 2
        vid = f"{'Abuse' if label else 'Normal_Videos'}{i:03d}_x264"
        x = rng.normal(scale=0.1, size=(int(rng.integers(10, 50)), D))
        if label:
            x[2:8] += 2.0
        np.save(feats_dir / f"{vid}.npy", x.astype(np.float16))
        split = "train" if i < 6 else "val" if i < 9 else "test"
        rows.append({"video_id": vid, "rel_path": vid, "class_name": "Abuse" if label else "Normal",
                     "label": label, "split": split})
    df = pd.DataFrame(rows)
    return feats_dir, {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}


def test_fit_predict_and_tables(fake_data):
    feats_dir, splits = fake_data
    cfg = tt.TrainConfig(hidden=8, epochs=3, batch_size=4, patience=2)
    loaders = tt.make_loaders(cfg, feats_dir, splits=splits)
    model, history, best = tt.fit(cfg, loaders, CPU, feature_dim=D)
    assert list(history.columns) == ["epoch", "train_loss", "val_loss", "val_auc"]
    assert 1 <= len(history) <= 3

    probs, segs, _ = tt.predict(model, loaders["test"], CPU)
    assert probs.shape == (3,) and len(segs) == 3
    preds = tt.predictions_table(loaders["test"], "test", probs, threshold=0.5)
    assert list(preds.columns) == ["video_id", "split", "label", "class_name", "score", "pred"]
    seg_df = tt.segment_table(loaders["test"], segs)
    assert list(seg_df.columns) == ["video_id", "segment_idx", "start_sec", "end_sec", "score"]
    assert (seg_df["end_sec"] - seg_df["start_sec"] == 8.0).all()


def test_final_evaluation_picks_threshold_on_val_and_saves(fake_data, monkeypatch):
    """With a stand-in for Fede's metrics module: threshold comes from VAL, metrics from TEST."""
    feats_dir, splits = fake_data
    cfg = tt.TrainConfig(hidden=8, epochs=1, batch_size=4)
    loaders = tt.make_loaders(cfg, feats_dir, splits=splits)
    model, _, _ = tt.fit(cfg, loaders, CPU, feature_dim=D)

    seen = {}

    def choose_threshold(y, scores, rule):
        seen["threshold_n"] = len(y)
        return 0.5

    def evaluate_binary(y, scores, threshold):
        seen["eval_n"] = len(y)
        return {"roc_auc": 1.0}

    def save_results(name, predictions, metrics, config, segment_scores=None):
        seen.update(name=name, preds=predictions, segs=segment_scores)

    fake = types.SimpleNamespace(choose_threshold=choose_threshold, evaluate_binary=evaluate_binary,
                                 bootstrap_auc_ci=lambda y, s, n, seed: (0.9, 1.0), save_results=save_results)
    install_fake_metrics(monkeypatch, fake)

    tt.final_evaluation(model, cfg, loaders, CPU)
    assert seen["threshold_n"] == 3 and seen["eval_n"] == 3
    assert seen["name"] == "cnn_lstm"
    assert set(seen["preds"]["split"]) == {"val", "test"}
    assert not seen["segs"].empty


def test_final_evaluation_explains_missing_metrics(fake_data, monkeypatch):
    feats_dir, splits = fake_data
    cfg = tt.TrainConfig(hidden=8, epochs=1, batch_size=4)
    loaders = tt.make_loaders(cfg, feats_dir, splits=splits)
    install_fake_metrics(monkeypatch, types.SimpleNamespace())
    with pytest.raises(RuntimeError, match="Fede"):
        tt.final_evaluation(tt.CNNLSTM(feature_dim=D, hidden=8), cfg, loaders, CPU)
