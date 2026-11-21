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


def test_final_evaluation_picks_threshold_on_val_and_saves(fake_data, tmp_path, monkeypatch):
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
    # frame_auc is tested on its own below; point metadata at a missing file so this test never reads real data.
    monkeypatch.setattr(tt.config, "METADATA_PATH", tmp_path / "no_metadata.csv")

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


def fede_frame_level_auc(segment_scores, events, fps=2):
    """Same logic as Fede's crimewatch.metrics.frame_level_auc (copied so this test runs without it)."""
    from sklearn.metrics import roc_auc_score
    n = np.rint((segment_scores["end_sec"] - segment_scores["start_sec"]) * fps).astype(int).to_numpy()
    frames = pd.DataFrame({
        "video_id": np.repeat(segment_scores["video_id"].to_numpy(), n),
        "score": np.repeat(segment_scores["score"].to_numpy(dtype=float), n),
        "t": np.repeat(segment_scores["start_sec"].to_numpy(dtype=float), n)
             + np.concatenate([np.arange(k) for k in n]) / fps})
    frames["label"] = 0
    for e in events.itertuples(index=False):
        frames.loc[(frames["video_id"] == e.video_id) & frames["t"].between(e.start_sec, e.end_sec), "label"] = 1
    return float(roc_auc_score(frames["label"], frames["score"]))


def test_add_frame_auc_uses_test_videos_real_fps_and_video_length(tmp_path, monkeypatch):
    """A model that scores exactly the annotated seconds high gets frame AUC 1.0, and it lands in metrics.json."""
    install_fake_metrics(monkeypatch, types.SimpleNamespace(frame_level_auc=fede_frame_level_auc))
    folder = tmp_path / "results" / "cnn_lstm"
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text('{"roc_auc": 0.9}')
    pd.DataFrame({"video_id": ["Abuse028_x264", "Normal_Videos001_x264", "Abuse999_x264"],
                  "split": ["test", "test", "val"]}).to_csv(folder / "predictions.csv", index=False)
    # Abuse028: event frames 165-240 at 15 fps = 11-16 s -> segment 1 (8-16 s). Video is 20 s long (40 frames).
    pd.DataFrame({"video_id": ["Abuse028_x264"] * 3 + ["Normal_Videos001_x264", "Abuse999_x264"],
                  "segment_idx": [0, 1, 2, 0, 0], "start_sec": [0.0, 8.0, 16.0, 0.0, 0.0],
                  "end_sec": [8.0, 16.0, 24.0, 8.0, 8.0], "score": [0.1, 0.9, 0.1, 0.2, 0.5]}
                 ).to_csv(folder / "segment_scores.csv", index=False)
    pd.DataFrame({"video_id": ["Abuse028_x264", "Normal_Videos001_x264"], "orig_fps": [15.0, 30.0],
                  "n_extracted_frames": [40, 16]}).to_csv(tmp_path / "metadata.csv", index=False)
    ann = tmp_path / "annotations"
    ann.mkdir()
    (ann / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt").write_text(
        "Abuse028_x264.mp4  Abuse  165  240  -1  -1\nNormal_Videos001_x264.mp4  Normal  -1  -1  -1  -1\n")

    events = tt.annotated_events(pd.read_csv(tmp_path / "metadata.csv"), ann)
    assert events.loc[0, "start_sec"] == pytest.approx(11.0)          # 165 / 15 fps, not 165 / 30

    auc = tt.add_frame_auc("cnn_lstm", tmp_path / "results", tmp_path / "metadata.csv", ann)
    saved = __import__("json").loads((folder / "metrics.json").read_text())
    assert saved["roc_auc"] == 0.9 and saved["frame_auc"] == pytest.approx(auc)
    # The model is high only on 8-16 s, the event is 11-16 s, so the AUC is high but below 1.
    assert 0.8 < auc < 1.0


def test_clip_to_video_length_cuts_padding():
    segs = pd.DataFrame({"video_id": ["A"] * 3, "segment_idx": [0, 1, 2], "start_sec": [0.0, 8.0, 16.0],
                         "end_sec": [8.0, 16.0, 24.0], "score": [0.1, 0.2, 0.3]})
    meta = pd.DataFrame({"video_id": ["A"], "n_extracted_frames": [20]})   # 10 s at 2 fps
    out = tt.clip_to_video_length(segs, meta)
    assert out["end_sec"].tolist() == [8.0, 10.0]                         # segment 2 is pure padding
