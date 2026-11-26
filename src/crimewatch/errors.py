"""Error analysis helpers: read every model's saved results and describe where it goes wrong.

Nothing here trains a model or chooses anything. Each model's decision (`pred`) was already fixed with
a threshold chosen on validation (crimewatch.metrics); we only describe its errors on the test split.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from crimewatch import config

OUTCOMES = ["crime caught", "crime missed", "false alarm", "normal correct"]

# Published results of Sultani, Chen & Shah (2018), "Real-world Anomaly Detection in Surveillance Videos",
# CVPR, arXiv:1801.04264. Table 3: frame-level AUC on the test videos; Table 4: false alarm rate on the
# normal test videos "at 50% threshold". Their method is MIL with a ranking loss on C3D features.
SULTANI_2018 = {
    "frame_auc_with_constraints": 0.7541,     # Table 3, "Proposed w constraints" (their final method)
    "frame_auc_without_constraints": 0.7444,  # Table 3, "Proposed w/o constraints"
    "false_alarm_rate_at_0.5": 0.019,         # Table 4, "Proposed"
}


def load_model_results(results_dir: str | Path = config.RESULTS_DIR, split: str = "test") -> dict[str, pd.DataFrame]:
    """Load predictions.csv of every model in results/ that has rows for `split`.

    Args:
        results_dir: folder with one subfolder per model.
        split: which split to keep ("test" for the error analysis).

    Returns:
        {model_name: predictions of that split}, sorted by model name. Models without
        predictions.csv (for example runs that only saved a validation summary) are skipped.
    """
    out = {}
    for path in sorted(Path(results_dir).glob("*/predictions.csv")):
        df = pd.read_csv(path)
        df = df[df["split"] == split].reset_index(drop=True)
        if len(df):
            out[path.parent.name] = df
    return out


def load_model_info(model_name: str, results_dir: str | Path = config.RESULTS_DIR) -> dict:
    """Validation AUC, threshold, threshold rule and video-score rule (aggregation) of one model.

    Args:
        model_name: the model's folder name in results/.
        results_dir: folder with one subfolder per model.

    Returns:
        Dict with val_auc, frame_auc (test), threshold, threshold_rule and aggregation, read from its
        metrics.json (None when the model did not save it). The threshold and the aggregation were
        chosen on validation.
    """
    metrics = json.loads((Path(results_dir) / model_name / "metrics.json").read_text())
    return {key: metrics.get(key) for key in ["val_auc", "frame_auc", "threshold", "threshold_rule", "aggregation"]}


def add_outcome(predictions: pd.DataFrame) -> pd.DataFrame:
    """Add an `outcome` column: crime caught, crime missed, false alarm or normal correct.

    Args:
        predictions: rows with columns label (1 = crime) and pred (the model's decision).

    Returns:
        A copy of `predictions` with the extra column.
    """
    out = predictions.copy()
    label, pred = out["label"].astype(int), out["pred"].astype(int)
    out["outcome"] = np.select([(label == 1) & (pred == 1), (label == 1) & (pred == 0), (label == 0) & (pred == 1)],
                               OUTCOMES[:3], default=OUTCOMES[3])
    return out


def outcome_counts(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """How many videos of each outcome every model has (one row per model).

    Args:
        results: {model_name: predictions}, e.g. from load_model_results.

    Returns:
        DataFrame indexed by model with one column per outcome plus recall (share of crimes caught)
        and false_alarm_rate (share of normal videos flagged).
    """
    rows = {}
    for name, df in results.items():
        counts = add_outcome(df)["outcome"].value_counts().reindex(OUTCOMES, fill_value=0)
        rows[name] = counts
    table = pd.DataFrame(rows).T[OUTCOMES]
    crimes = table["crime caught"] + table["crime missed"]
    normals = table["false alarm"] + table["normal correct"]
    table["recall"] = (table["crime caught"] / crimes).round(3)
    table["false_alarm_rate"] = (table["false alarm"] / normals).round(3)
    return table


def recall_by_class(predictions: pd.DataFrame) -> pd.DataFrame:
    """Share of each crime class's videos that the model catches.

    Args:
        predictions: rows with columns class_name, label and pred.

    Returns:
        DataFrame indexed by crime class (no Normal) with n_videos, caught and recall, lowest recall first.
    """
    crimes = predictions[predictions["label"] == 1]
    table = crimes.groupby("class_name").agg(n_videos=("pred", "size"), caught=("pred", "sum"))
    table["recall"] = (table["caught"] / table["n_videos"]).round(3)
    return table.sort_values(["recall", "n_videos"])


def false_alarm_rate_by_group(predictions: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """False-alarm rate of the normal videos in each group (for example length bins or black-and-white).

    Args:
        predictions: rows with columns label, pred and `group_col`.
        group_col: column to group the normal videos by.

    Returns:
        DataFrame indexed by group with n_normal, false_alarms and false_alarm_rate.
    """
    normals = predictions[predictions["label"] == 0]
    table = normals.groupby(group_col, observed=True).agg(n_normal=("pred", "size"), false_alarms=("pred", "sum"))
    table["false_alarm_rate"] = (table["false_alarms"] / table["n_normal"]).round(3)
    return table


def auc_by_group(predictions: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Video-level ROC-AUC inside each group (does the model still separate crime from normal there?).

    Args:
        predictions: rows with columns label, score and `group_col`.
        group_col: column to group by (e.g. black_white).

    Returns:
        DataFrame indexed by group with n_crime, n_normal and auc (NaN if a group has only one class).
    """
    rows = {}
    for group, df in predictions.groupby(group_col, observed=True):
        both = df["label"].nunique() == 2
        rows[group] = {"n_crime": int((df["label"] == 1).sum()), "n_normal": int((df["label"] == 0).sum()),
                       "auc": round(float(roc_auc_score(df["label"], df["score"])), 3) if both else np.nan}
    return pd.DataFrame(rows).T.astype({"n_crime": int, "n_normal": int})


def top_segment_in_crime(segment_scores: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """For each annotated crime video: does its highest-scoring segment overlap the crime?

    This is what an operator sees first ("look here"), so it measures whether the model points to the
    right moment, not only to the right video.

    Args:
        segment_scores: rows of segment_scores.csv (video_id, segment_idx, start_sec, end_sec, score).
        events: crime events with video_id, start_sec, end_sec (crimewatch.eda.load_temporal_annotations).

    Returns:
        DataFrame indexed by video_id (annotated videos only) with top_start_sec, top_end_sec, top_score
        and in_crime (True when the top segment overlaps at least one event of that video).
    """
    seg = segment_scores[segment_scores["video_id"].isin(events["video_id"])]
    top = seg.loc[seg.groupby("video_id")["score"].idxmax()].set_index("video_id")
    rows = {}
    for video_id, row in top.iterrows():
        ev = events[events["video_id"] == video_id]
        overlap = ((ev["start_sec"] < row["end_sec"]) & (ev["end_sec"] > row["start_sec"])).any()
        rows[video_id] = {"top_start_sec": row["start_sec"], "top_end_sec": row["end_sec"],
                          "top_score": row["score"], "in_crime": bool(overlap)}
    return pd.DataFrame(rows).T.astype({"in_crime": bool})


def frame_false_alarm_rate(segment_scores: pd.DataFrame, normal_ids: list[str], threshold: float = 0.5,
                           fps: int = config.FPS) -> float:
    """Share of the frames of normal videos whose score is at or above `threshold`.

    This follows Table 4 of Sultani et al. (2018), "false alarm rate ... at 50% threshold" on the normal
    test videos. The paper does not define it further; counting frames (each frame gets its segment's
    score, as in crimewatch.metrics.frame_level_auc) is our reading of it.

    Args:
        segment_scores: rows of segment_scores.csv (video_id, start_sec, end_sec, score).
        normal_ids: the normal videos to use (e.g. the normal test videos).
        threshold: score from which a frame counts as an alarm.
        fps: frames per second the segments were cut at.

    Returns:
        The share of frames of the normal videos flagged as anomalous.
    """
    seg = segment_scores[segment_scores["video_id"].isin(normal_ids)]
    if seg.empty:
        raise ValueError("no segments of the given normal videos")
    n_frames = np.rint((seg["end_sec"] - seg["start_sec"]) * fps).astype(int)
    flagged = (seg["score"].astype(float) >= threshold).astype(int)
    return float((n_frames * flagged).sum() / n_frames.sum())
