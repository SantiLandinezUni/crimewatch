"""Tests for crimewatch.errors on tiny fake results (no real data needed, runs in seconds on CPU)."""

import json

import numpy as np
import pandas as pd
import pytest

from crimewatch import errors


@pytest.fixture
def preds() -> pd.DataFrame:
    """Four crime and four normal test videos: 3 caught, 1 missed, 1 false alarm, 3 normal correct."""
    return pd.DataFrame({
        "video_id": [f"v{i}" for i in range(8)], "split": "test",
        "label": [1, 1, 1, 1, 0, 0, 0, 0],
        "class_name": ["Abuse", "Abuse", "Arson", "Arson", "Normal", "Normal", "Normal", "Normal"],
        "score": [0.9, 0.8, 0.7, 0.2, 0.6, 0.3, 0.1, 0.2],
        "pred": [1, 1, 1, 0, 1, 0, 0, 0],
        "black_white": [False, True, False, True, True, False, True, False],
    })


def test_load_model_results_and_info(tmp_path, preds):
    for name in ["model_b", "model_a"]:
        (tmp_path / name).mkdir()
        preds.assign(split=["val", "test"] * 4).to_csv(tmp_path / name / "predictions.csv", index=False)
        (tmp_path / name / "metrics.json").write_text(json.dumps({"threshold": 0.5, "aggregation": "max", "val_auc": 0.8}))
    (tmp_path / "val_only_run").mkdir()  # a run without predictions.csv is skipped
    results = errors.load_model_results(tmp_path)
    assert list(results) == ["model_a", "model_b"]
    assert (results["model_a"]["split"] == "test").all() and len(results["model_a"]) == 4
    info = errors.load_model_info("model_a", tmp_path)
    assert info == {"val_auc": 0.8, "frame_auc": None, "threshold": 0.5, "threshold_rule": None,
                    "aggregation": "max"}


def test_outcomes_and_counts(preds):
    out = errors.add_outcome(preds)
    assert out["outcome"].tolist() == ["crime caught"] * 3 + ["crime missed", "false alarm"] + ["normal correct"] * 3
    table = errors.outcome_counts({"m": preds})
    assert table.loc["m", "crime caught"] == 3 and table.loc["m", "false alarm"] == 1
    assert table.loc["m", "recall"] == 0.75 and table.loc["m", "false_alarm_rate"] == 0.25


def test_recall_by_class(preds):
    table = errors.recall_by_class(preds)
    assert "Normal" not in table.index
    assert table.loc["Arson", "recall"] == 0.5 and table.loc["Abuse", "recall"] == 1.0
    assert table.index[0] == "Arson"  # lowest recall first


def test_false_alarm_rate_and_auc_by_group(preds):
    fa = errors.false_alarm_rate_by_group(preds, "black_white")
    assert fa.loc[True, "n_normal"] == 2 and fa.loc[True, "false_alarm_rate"] == 0.5
    assert fa.loc[False, "false_alarm_rate"] == 0.0
    auc = errors.auc_by_group(preds, "black_white")
    assert auc.loc[False, "n_crime"] == 2 and auc.loc[False, "n_normal"] == 2
    assert 0 <= auc.loc[False, "auc"] <= 1
    one_class = errors.auc_by_group(preds.assign(g=["a"] * 4 + ["b"] * 4), "g")
    assert np.isnan(one_class.loc["a", "auc"])


def test_top_segment_in_crime():
    seg = pd.DataFrame({"video_id": ["c1"] * 3 + ["c2"] * 3 + ["n1"] * 2,
                        "segment_idx": [0, 1, 2, 0, 1, 2, 0, 1],
                        "start_sec": [0, 8, 16, 0, 8, 16, 0, 8], "end_sec": [8, 16, 24, 8, 16, 24, 8, 16],
                        "score": [0.1, 0.9, 0.2, 0.8, 0.1, 0.3, 0.9, 0.1]})
    events = pd.DataFrame({"video_id": ["c1", "c2"], "start_sec": [10.0, 17.0], "end_sec": [12.0, 20.0]})
    out = errors.top_segment_in_crime(seg, events)
    assert set(out.index) == {"c1", "c2"}  # the normal video has no event, so it is left out
    assert out.loc["c1", "in_crime"] and not out.loc["c2", "in_crime"]
    assert out.loc["c2", "top_start_sec"] == 0


def test_frame_false_alarm_rate():
    seg = pd.DataFrame({"video_id": ["n1", "n1", "n2", "c1"], "start_sec": [0, 8, 0, 0],
                        "end_sec": [8, 16, 4, 8], "score": [0.9, 0.1, 0.6, 0.99]})
    # n1: 16 frames flagged out of 32; n2: 8 of 8; the crime video c1 is ignored -> 24 / 40
    assert errors.frame_false_alarm_rate(seg, ["n1", "n2"]) == pytest.approx(24 / 40)
    assert errors.frame_false_alarm_rate(seg, ["n1"], threshold=0.95) == 0.0
    with pytest.raises(ValueError):
        errors.frame_false_alarm_rate(seg, ["missing"])
    assert errors.SULTANI_2018["frame_auc_with_constraints"] == 0.7541
