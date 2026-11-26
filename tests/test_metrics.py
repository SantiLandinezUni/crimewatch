"""Tests for crimewatch.metrics on tiny hand-checkable examples (CPU, well under a second each)."""

import json

import numpy as np
import pandas as pd
import pytest

from crimewatch import metrics as M

# Hand-worked example: 2 normal, 2 crime.
#   threshold 0.10 -> all crime:         TP2 FP2 -> P .50 R 1.0 F1 .667
#   threshold 0.35 -> [0, 1, 1, 1]:      TP2 FP1 -> P .67 R 1.0 F1 .800  <- max F1
#   threshold 0.40 -> [0, 1, 0, 1]:      TP1 FP1 -> P .50 R 0.5 F1 .500
#   threshold 0.80 -> [0, 0, 0, 1]:      TP1 FP0 -> P 1.0 R 0.5 F1 .667
# AUC: crime/normal pairs (0.35>0.10 yes, 0.35>0.40 no, 0.80>both yes) -> 3 of 4 = 0.75.
Y = [0, 0, 1, 1]
S = [0.10, 0.40, 0.35, 0.80]


# ---------------------------------------------------------------- choose_threshold

def test_max_f1_threshold():
    assert M.choose_threshold(Y, S, "max_f1") == pytest.approx(0.35)


def test_min_recall_threshold_is_highest_that_keeps_recall():
    assert M.choose_threshold(Y, S, "min_recall=0.9") == pytest.approx(0.35)   # needs both crimes
    assert M.choose_threshold(Y, S, "min_recall=0.5") == pytest.approx(0.80)   # one crime is enough


def test_choose_threshold_rejects_bad_rule_and_single_class():
    with pytest.raises(ValueError, match="unknown rule"):
        M.choose_threshold(Y, S, "best")
    with pytest.raises(ValueError, match="both"):
        M.choose_threshold([1, 1], [0.2, 0.9], "max_f1")


# ---------------------------------------------------------------- evaluate_binary

def test_evaluate_binary_hand_example():
    m = M.evaluate_binary(Y, S, threshold=0.35)
    assert m["roc_auc"] == pytest.approx(0.75)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 1, 0)
    assert m["recall"] == pytest.approx(1.0)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(0.8)
    assert m["false_alarm_rate"] == pytest.approx(0.5)
    assert m["n"] == 4 and m["n_pos"] == 2


def test_auc_perfect_and_reversed():
    assert M.evaluate_binary([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.5)["roc_auc"] == 1.0
    assert M.evaluate_binary([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1], 0.5)["roc_auc"] == 0.0


def test_evaluate_binary_one_class_gives_no_auc():
    m = M.evaluate_binary([1, 1], [0.2, 0.9], 0.5)
    assert m["roc_auc"] is None and m["pr_auc"] is None
    assert m["recall"] == 0.5


# ---------------------------------------------------------------- bootstrap

def noisy_scores(n: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n // 2), np.zeros(n // 2)].astype(int)
    return y, y + rng.normal(0, 1, n)          # overlapping classes, AUC around 0.76


def test_bootstrap_ci_contains_point_auc_and_is_reproducible():
    y, s = noisy_scores()
    low, high = M.bootstrap_auc_ci(y, s, n=200, seed=42)
    auc = M.evaluate_binary(y, s, 0.5)["roc_auc"]
    assert low < auc < high
    assert (low, high) == M.bootstrap_auc_ci(y, s, n=200, seed=42)


def test_bootstrap_ci_shrinks_with_more_videos():
    small = np.subtract(*M.bootstrap_auc_ci(*noisy_scores(40), n=300)[::-1])
    large = np.subtract(*M.bootstrap_auc_ci(*noisy_scores(1000), n=300)[::-1])
    assert large < small


def test_bootstrap_ci_perfect_model():
    assert M.bootstrap_auc_ci([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], n=50) == (1.0, 1.0)


# ---------------------------------------------------------------- frame_level_auc

def segments(video_id: str, scores: list[float]) -> pd.DataFrame:
    """Consecutive 8-second segments of one video."""
    return pd.DataFrame({"video_id": video_id, "segment_idx": range(len(scores)),
                         "start_sec": [8.0 * i for i in range(len(scores))],
                         "end_sec": [8.0 * (i + 1) for i in range(len(scores))], "score": scores})


def test_frame_level_auc_perfect_localisation():
    # The crime happens from 8 s to 15.9 s: exactly the frames of segment 1, the only high score.
    segs = pd.concat([segments("Abuse028_x264", [0.1, 0.9, 0.2]), segments("Normal_Videos_003_x264", [0.3, 0.3])])
    events = pd.DataFrame({"video_id": ["Abuse028_x264"], "start_sec": [8.0], "end_sec": [15.9]})
    assert M.frame_level_auc(segs, events) == 1.0


def test_frame_level_auc_wrong_moment_scores_low():
    # Same video, but the model's peak is on segment 0 while the crime is in segment 1.
    segs = pd.concat([segments("Abuse028_x264", [0.9, 0.1, 0.2]), segments("Normal_Videos_003_x264", [0.3, 0.3])])
    events = pd.DataFrame({"video_id": ["Abuse028_x264"], "start_sec": [8.0], "end_sec": [15.9]})
    assert M.frame_level_auc(segs, events) == 0.0


def test_frame_level_auc_rejects_unannotated_crime_video():
    segs = segments("Arson005_x264", [0.5, 0.6])           # e.g. a validation video
    events = pd.DataFrame({"video_id": ["Abuse028_x264"], "start_sec": [8.0], "end_sec": [15.9]})
    with pytest.raises(ValueError, match="test segments only"):
        M.frame_level_auc(segs, events)


# ---------------------------------------------------------------- evaluate_multiclass

def test_evaluate_multiclass():
    names = ["Normal", "Abuse", "Arson"]
    m = M.evaluate_multiclass([0, 0, 1, 2], [0, 0, 1, 1], class_names=names)
    assert m["accuracy"] == 0.75
    assert m["per_class"]["Arson"]["recall"] == 0.0
    assert m["per_class"]["Abuse"]["precision"] == 0.5
    assert m["per_class"]["Normal"]["support"] == 2
    assert m["macro_f1"] == pytest.approx((1.0 + 2 / 3 + 0.0) / 3)


# ---------------------------------------------------------------- save_results / comparison table

def fake_predictions(threshold: float = 0.5) -> pd.DataFrame:
    df = pd.DataFrame({"video_id": ["Abuse001_x264", "Normal_Videos001_x264", "Abuse028_x264"],
                       "split": ["val", "val", "test"], "label": [1, 0, 1],
                       "class_name": ["Abuse", "Normal", "Abuse"], "score": [0.9, 0.2, 0.6]})
    df["pred"] = (df["score"] >= threshold).astype(int)
    return df


def test_save_results_writes_all_files(tmp_path):
    metrics = {"roc_auc": np.float64(0.8), "tp": np.int64(3), "threshold": 0.5,
               "test_auc_ci95": (0.7, 0.9), "frame_auc": float("nan")}
    folder = M.save_results("toy", fake_predictions(), metrics, {"lr": 1e-3, "seed": 42},
                            segment_scores=segments("Abuse028_x264", [0.1, 0.6]), results_dir=tmp_path)
    assert folder == tmp_path / "toy"
    saved = json.loads((folder / "metrics.json").read_text())
    assert saved["roc_auc"] == 0.8 and saved["tp"] == 3 and saved["threshold"] == 0.5
    assert saved["test_auc_ci95"] == [0.7, 0.9] and saved["frame_auc"] is None
    assert json.loads((folder / "config.json").read_text())["lr"] == 1e-3
    assert list(pd.read_csv(folder / "predictions.csv").columns) == M.PREDICTION_COLUMNS
    assert list(pd.read_csv(folder / "segment_scores.csv").columns) == M.SEGMENT_COLUMNS


def test_save_results_without_segments(tmp_path):
    folder = M.save_results("toy", fake_predictions(), {"threshold": 0.5}, {}, results_dir=tmp_path)
    assert not (folder / "segment_scores.csv").exists()


def test_save_results_rejects_missing_column_and_wrong_pred(tmp_path):
    with pytest.raises(ValueError, match="missing the columns"):
        M.save_results("toy", fake_predictions().drop(columns="class_name"), {}, {}, results_dir=tmp_path)
    with pytest.raises(ValueError, match="score >= metrics"):
        M.save_results("toy", fake_predictions(threshold=0.5), {"threshold": 0.7}, {}, results_dir=tmp_path)


def test_build_comparison_table(tmp_path):
    M.save_results("model_a", fake_predictions(), {"roc_auc": 0.8, "val_auc": 0.82, "threshold": 0.5,
                                                   "test_auc_ci95": [0.7, 0.9]}, {}, results_dir=tmp_path)
    M.save_results("model_b", fake_predictions(), {"roc_auc": 0.7, "threshold": 0.5}, {}, results_dir=tmp_path)
    table = M.build_comparison_table(tmp_path)
    assert list(table.columns) == M.COMPARISON_COLUMNS
    assert table["model_name"].tolist() == ["model_a", "model_b"]
    a = table.iloc[0]
    assert (a["roc_auc"], a["auc_ci_low"], a["auc_ci_high"], a["val_auc"]) == (0.8, 0.7, 0.9, 0.82)
    assert pd.isna(table.iloc[1]["auc_ci_low"])
    assert (tmp_path / "comparison_table.csv").exists()


def test_float32_scores_round_trip_through_csv(tmp_path):
    """A float32 score equal to the threshold must still read back as >= threshold from predictions.csv."""
    scores = np.array([0.22517770528793335, 0.9, 0.1], dtype=np.float32)
    threshold = float(scores[0])                         # e.g. chosen by choose_threshold on these scores
    df = pd.DataFrame({"video_id": ["a", "b", "c"], "split": "val", "label": [1, 1, 0],
                       "class_name": ["Abuse", "Abuse", "Normal"], "score": scores,
                       "pred": (scores >= threshold).astype(int)})
    folder = M.save_results("f32", df, {"threshold": threshold}, {}, results_dir=tmp_path)
    back = pd.read_csv(folder / "predictions.csv")
    assert ((back["score"] >= threshold).astype(int) == back["pred"]).all()


def test_help_prints_usage_and_writes_nothing(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        M.main(["--help", "--results-dir", str(tmp_path)])
    assert exit_info.value.code == 0
    assert "usage: python -m crimewatch.metrics" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_main_rebuilds_table_in_results_dir(tmp_path):
    M.save_results("toy", fake_predictions(), {"roc_auc": 0.8, "threshold": 0.5}, {}, results_dir=tmp_path)
    M.main(["--results-dir", str(tmp_path)])
    assert pd.read_csv(tmp_path / "comparison_table.csv")["model_name"].tolist() == ["toy"]


def test_top_segment_hits():
    segs = pd.concat([segments("Abuse028_x264", [0.1, 0.9, 0.2, 0.1]),      # top = 8-16 s, crime 8-15.9 s -> hit
                      segments("Arson011_x264", [0.9, 0.1, 0.2, 0.3]),      # top = 0-8 s, crimes later -> miss
                      segments("Normal_Videos_003_x264", [0.5, 0.5])])      # no event -> not in the table
    events = pd.DataFrame({"video_id": ["Abuse028_x264", "Arson011_x264", "Arson011_x264"],
                           "start_sec": [8.0, 9.0, 25.0], "end_sec": [15.9, 12.0, 30.0]})
    h = M.top_segment_hits(segs, events)
    assert h.index.tolist() == ["Abuse028_x264", "Arson011_x264"]
    assert h["hit"].tolist() == [1.0, 0.0]
    assert h["chance"].tolist() == [0.25, 0.5]                    # Arson: segments 1 and 3 meet an event
    assert h["margin"].tolist() == pytest.approx([0.7, 0.6])


def test_top_segment_hits_splits_exact_ties():
    # Saturated scores: segments 0 and 1 tie at 1.0, only segment 1 overlaps the crime -> expected hit 0.5,
    # not "whichever tied segment comes first" (which would be segment 0, a miss).
    segs = segments("Abuse028_x264", [1.0, 1.0, 0.2])
    events = pd.DataFrame({"video_id": ["Abuse028_x264"], "start_sec": [8.0], "end_sec": [15.9]})
    h = M.top_segment_hits(segs, events)
    assert h.loc["Abuse028_x264", "hit"] == 0.5
    assert h.loc["Abuse028_x264", "margin"] == 0.0
