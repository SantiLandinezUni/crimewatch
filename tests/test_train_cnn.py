"""Tests for crimewatch.train_cnn on a tiny fake dataset (CPU, random weights, nothing downloaded)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from crimewatch import config, metrics
from crimewatch import train_cnn as tc
from crimewatch.models.cnn import CNNScorer, FrameCNN

# (video_id, class_name, label, n_frames). Test crime ids are real annotated test videos, so the
# frame-level AUC code path runs with the real annotation file.
FAKE_SPLITS = {
    "train": [("Abuse001_x264", "Abuse", 1, 6), ("Arson001_x264", "Arson", 1, 5),
              ("Normal_Videos001_x264", "Normal", 0, 7), ("Normal_Videos002_x264", "Normal", 0, 4)],
    "val": [("Abuse008_x264", "Abuse", 1, 18), ("Normal_Videos010_x264", "Normal", 0, 5),
            ("Normal_Videos011_x264", "Normal", 0, 3)],
    "test": [("Abuse028_x264", "Abuse", 1, 20), ("Normal_Videos_003_x264", "Normal", 0, 17)],
}


@pytest.fixture
def fake_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Fake split CSVs + 32x32 JPEG frames, with every output folder of config pointed into tmp_path."""
    rng = np.random.default_rng(0)
    splits_dir, frames_dir = tmp_path / "splits", tmp_path / "frames"
    splits_dir.mkdir()
    for split, videos in FAKE_SPLITS.items():
        rows = []
        for video_id, class_name, label, n in videos:
            rows.append({"video_id": video_id, "rel_path": f"{class_name}/{video_id}.mp4",
                         "class_name": class_name, "label": label, "split": split})
            (frames_dir / video_id).mkdir(parents=True)
            for i in range(1, n + 1):
                pixels = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(frames_dir / video_id / f"{i:06d}.jpg")
        pd.DataFrame(rows).to_csv(splits_dir / f"{split}.csv", index=False)

    monkeypatch.setattr(config, "SPLITS_DIR", splits_dir)
    monkeypatch.setattr(config, "FRAMES_DIR", frames_dir)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "results" / "figures")
    monkeypatch.setattr(config, "CHECKPOINTS_DIR", tmp_path / "results" / "checkpoints")
    return tmp_path


QUICK = ["--epochs", "2", "--head-epochs", "1", "--batch-size", "4", "--frames-per-video", "1",
         "--device", "cpu", "--no-pretrained"]


# ---------------------------------------------------------------- small helpers

def test_to_segments_pads_by_repeating_the_last_frame():
    probs = np.arange(20, dtype=float)
    seg = tc.to_segments(probs)
    assert seg.shape == (2, 16)
    assert np.array_equal(seg[0], np.arange(16))
    assert np.all(seg[1, 4:] == 19)                      # 4 real frames, then 12 copies of the last one


def test_to_segments_short_video_gives_one_segment():
    assert tc.to_segments(np.array([0.2, 0.4])).shape == (1, 16)


def test_segment_rows_times_and_scores():
    seg = tc.to_segments(np.r_[np.zeros(16), np.ones(4)])
    rows = tc.segment_rows("v", seg, n_frames=20)
    assert list(rows.columns) == metrics.SEGMENT_COLUMNS
    assert rows["start_sec"].tolist() == [0.0, 8.0]
    assert rows["end_sec"].tolist() == [8.0, 10.0]        # last segment ends at the last real frame
    assert rows["score"].tolist() == [0.0, 1.0]


def test_choose_aggregation_picks_the_best_validation_auc():
    # Crime videos have one very suspicious frame among quiet ones: max separates them, mean does not.
    segments = {"c1": np.r_[0.95, np.full(15, 0.1)][None], "c2": np.r_[0.9, np.full(15, 0.1)][None],
                "n1": np.full((1, 16), 0.2), "n2": np.full((1, 16), 0.25)}
    val = pd.DataFrame({"video_id": ["c1", "c2", "n1", "n2"], "label": [1, 1, 0, 0]})
    method, aucs = tc.choose_aggregation(segments, val)
    assert method in ("max", "top3_mean") and aucs[method] == 1.0
    assert aucs["mean"] < 1.0


def test_prediction_rows_match_the_threshold_rule_of_save_results():
    df = pd.DataFrame({"video_id": ["a", "b"], "split": "val", "label": [1, 0], "class_name": ["Abuse", "Normal"]})
    rows = tc.prediction_rows(df, np.array([0.7, 0.3]), threshold=0.5)
    assert list(rows.columns) == metrics.PREDICTION_COLUMNS
    assert rows["pred"].tolist() == [1, 0]


def test_optimizer_stages_use_two_learning_rates():
    model = FrameCNN("resnet18", pretrained=False)
    model.freeze_backbone()
    stage1 = tc.make_optimizer(model, 1, lr_head=1e-3, lr_backbone=1e-4, weight_decay=1e-4)
    assert [g["lr"] for g in stage1.param_groups] == [1e-3]
    model.unfreeze_last_block()
    stage2 = tc.make_optimizer(model, 2, lr_head=1e-3, lr_backbone=1e-4, weight_decay=1e-4)
    assert [g["lr"] for g in stage2.param_groups] == [1e-3, 1e-4]
    layer4 = {id(p) for p in model.net.layer4.parameters()}
    assert {id(p) for p in stage2.param_groups[1]["params"]} == layer4   # only the last block


def test_model_name_and_dev_runs():
    assert tc.model_name_of(tc.parse_args([])) == "cnn_resnet18_binary"
    assert tc.model_name_of(tc.parse_args(["--freeze-only", "--no-augment"])) == "cnn_resnet18_binary_frozen_noaug"
    assert tc.model_name_of(tc.parse_args(["--max-videos", "5"])) == "cnn_resnet18_binary_dev"


def test_skip_missing_drops_videos_without_frames(fake_project):
    (fake_project / "frames" / "Arson001_x264").rename(fake_project / "elsewhere")
    splits = tc.load_splits(config.FRAMES_DIR, max_videos=None, skip_missing=True)
    assert "Arson001_x264" not in set(splits["train"]["video_id"])
    assert len(splits["val"]) == 3


# ---------------------------------------------------------------- end to end

def test_main_writes_results_in_the_shared_format(fake_project):
    folder = tc.main(QUICK)
    assert folder == config.RESULTS_DIR / "cnn_resnet18_binary"
    for f in ["metrics.json", "config.json", "predictions.csv", "segment_scores.csv", "history.csv"]:
        assert (folder / f).exists(), f

    preds = pd.read_csv(folder / "predictions.csv")
    assert list(preds.columns) == metrics.PREDICTION_COLUMNS
    assert sorted(preds["split"].unique()) == ["test", "val"]          # train videos are never scored
    assert preds["score"].between(0, 1).all()

    m = json.loads((folder / "metrics.json").read_text())
    assert m["aggregation"] in ("mean", "max", "top3_mean")
    assert 0 <= m["roc_auc"] <= 1 and m["n"] == 2
    assert len(m["test_auc_ci95"]) == 2

    segs = pd.read_csv(folder / "segment_scores.csv")
    assert set(segs["video_id"]) == {v for v, *_ in FAKE_SPLITS["test"]}    # test only
    assert len(segs[segs["video_id"] == "Abuse028_x264"]) == 2               # 20 frames -> 2 segments

    history = pd.read_csv(folder / "history.csv")
    assert history["stage"].tolist() == [1, 2]

    scorer = CNNScorer(FrameCNN("resnet18", pretrained=False), torch.device("cpu"))
    scorer.load(config.CHECKPOINTS_DIR / "cnn_resnet18_binary.pt")
    assert scorer.method == m["aggregation"]
    assert (config.FIGURES_DIR / "cnn_resnet18_binary_learning_curves.png").exists()


def test_no_test_flag_never_scores_the_test_split(fake_project, monkeypatch):
    scored = []
    original = tc.score_split
    monkeypatch.setattr(tc, "score_split", lambda model, df, *a, **k: scored.append(set(df["split"])) or
                        original(model, df, *a, **k))
    folder = tc.main(QUICK + ["--no-test", "--freeze-only"])
    assert scored == [{"val"}]
    assert (folder / "val_summary.json").exists()
    assert not (folder / "metrics.json").exists() and not (folder / "predictions.csv").exists()
    assert pd.read_csv(folder / "history.csv")["stage"].tolist() == [1, 1]   # never unfrozen


def test_dev_runs_go_to_a_separate_folder(fake_project):
    folder = tc.main(QUICK + ["--skip-missing"])
    assert folder == config.RESULTS_DIR / "_dev" / "cnn_resnet18_binary_dev"
    assert metrics.build_comparison_table(config.RESULTS_DIR).empty      # not in the comparison table


# ---------------------------------------------------------------- 14-class task

def test_to_segments_keeps_class_probabilities():
    probs = np.random.default_rng(0).dirichlet(np.ones(14), size=20)          # (20 frames, 14 classes)
    seg = tc.to_segments(probs)
    assert seg.shape == (2, 16, 14)
    assert np.allclose(seg[1, 4:], probs[-1])                                 # padded with the last frame


def test_crime_probability_of_a_multiclass_frame_is_one_minus_normal():
    seg = np.zeros((1, 16, 14))
    seg[..., 0], seg[..., 3] = 0.25, 0.75                                     # P(Normal) = 0.25
    assert np.allclose(tc.crime_probs(seg), 0.75)
    rows = tc.segment_rows("v", seg, n_frames=16)
    assert rows["score"].tolist() == [0.75]


def test_video_class_probs_average_over_frames():
    seg = np.zeros((1, 16, 14))
    seg[0, :8, 1], seg[0, 8:, 2] = 1.0, 1.0                                   # half Abuse, half Arrest
    probs = tc.video_class_probs({"v": seg}, ["v"])
    assert probs.shape == (1, 14) and np.isclose(probs[0, 1], 0.5) and np.isclose(probs[0, 2], 0.5)


def test_multiclass_criterion_uses_weights_or_sampler_not_both():
    df = pd.DataFrame({"class_name": ["Normal"] * 6 + ["Abuse"] * 2, "label": [0] * 6 + [1] * 2})
    cpu = torch.device("cpu")
    weighted = tc.make_criterion("multiclass", df, "weights", cpu)
    assert isinstance(weighted, torch.nn.CrossEntropyLoss) and weighted.weight[1] > weighted.weight[0]
    assert tc.make_criterion("multiclass", df, "sampler", cpu).weight is None
    assert isinstance(tc.make_criterion("binary", df, "weights", cpu), torch.nn.BCEWithLogitsLoss)


def test_sampler_loader_draws_rare_classes_as_often_as_normal(fake_project):
    df = pd.read_csv(config.SPLITS_DIR / "train.csv")          # 2 Normal, 1 Abuse, 1 Arson
    loader = tc.make_train_loader(df, config.FRAMES_DIR, "multiclass", frames_per_video=300, augment=False,
                                  batch_size=4, num_workers=0, use_sampler=True)
    assert len(loader.sampler) == 300 * len(df)
    drawn = df["class_name"].iloc[list(loader.sampler)].value_counts(normalize=True)
    assert all(abs(share - 1 / 3) < 0.05 for share in drawn)  # 3 classes, about a third each


def test_multiclass_main_compares_balances_on_validation_and_saves_everything(fake_project):
    folder = tc.main(QUICK + ["--task", "multiclass"])
    assert folder == config.RESULTS_DIR / "cnn_resnet18_multiclass"
    for f in ["metrics.json", "config.json", "predictions.csv", "segment_scores.csv", "history.csv",
              "history_weights.csv", "history_sampler.csv", "class_predictions.csv"]:
        assert (folder / f).exists(), f

    m = json.loads((folder / "metrics.json").read_text())
    assert m["balance"] in ("weights", "sampler")
    assert set(m["val_macro_f1_by_balance"]) == {"weights", "sampler"}
    assert m["balance"] == max(m["val_macro_f1_by_balance"], key=m["val_macro_f1_by_balance"].get)
    assert 0 <= m["macro_f1"] <= 1 and set(m["per_class"]) == set(config.CLASS_NAMES)
    assert m["aggregation"] == "mean" and 0 <= m["roc_auc"] <= 1     # binary metrics from 1 - P(Normal)

    preds = pd.read_csv(folder / "predictions.csv")
    assert list(preds.columns) == metrics.PREDICTION_COLUMNS
    classes = pd.read_csv(folder / "class_predictions.csv")
    assert set(classes["pred_class"]) <= set(config.CLASS_NAMES)
    assert sorted(classes["split"].unique()) == ["test", "val"]
    assert pd.read_csv(folder / "history.csv").columns.tolist()[:5] == \
        ["epoch", "stage", "train_loss", "val_loss", "val_macro_f1"]

    scorer = CNNScorer(FrameCNN("resnet18", n_outputs=14, pretrained=False), torch.device("cpu"))
    scorer.load(config.CHECKPOINTS_DIR / "cnn_resnet18_multiclass.pt")
    assert (config.FIGURES_DIR / "cnn_resnet18_multiclass_confusion_matrix.png").exists()


def test_multiclass_no_test_never_scores_the_test_split(fake_project, monkeypatch):
    scored = []
    original = tc.score_split
    monkeypatch.setattr(tc, "score_split", lambda model, df, *a, **k: scored.append(set(df["split"])) or
                        original(model, df, *a, **k))
    folder = tc.main(QUICK + ["--task", "multiclass", "--balance", "sampler", "--no-test"])
    assert scored == [{"val"}]
    summary = json.loads((folder / "val_summary.json").read_text())
    assert summary["balance"] == "sampler" and "val_macro_f1" in summary
    assert not (folder / "metrics.json").exists()
