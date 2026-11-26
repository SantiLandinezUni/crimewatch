"""Shared evaluation metrics and save_results(model_name, ...), which writes every model's outputs to results/<model_name>/.

Every model follows the same protocol (CLAUDE.md, "Data rules"):
    1. threshold = choose_threshold(y_val, val_scores, rule)          # validation ONLY
    2. metrics   = evaluate_binary(y_test, test_scores, threshold)     # the one test evaluation
       metrics["test_auc_ci95"] = bootstrap_auc_ci(y_test, test_scores)
       metrics["val_auc"], metrics["threshold"], metrics["threshold_rule"] = ...
    3. save_results(model_name, predictions, metrics, hyperparams, segment_scores=...)

The top-level numbers in metrics.json are TEST numbers unless the key says otherwise (val_auc).

    python -m crimewatch.metrics     # rebuild results/comparison_table.csv from every metrics.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, classification_report, confusion_matrix, f1_score,
                             roc_auc_score)

from crimewatch import config

PREDICTION_COLUMNS: list[str] = ["video_id", "split", "label", "class_name", "score", "pred"]
SEGMENT_COLUMNS: list[str] = ["video_id", "segment_idx", "start_sec", "end_sec", "score"]
COMPARISON_COLUMNS: list[str] = ["model_name", "val_auc", "roc_auc", "auc_ci_low", "auc_ci_high", "pr_auc",
                                 "f1", "recall", "precision", "false_alarm_rate", "frame_auc", "macro_f1",
                                 "threshold", "threshold_rule"]


# ---------------------------------------------------------------- helpers

def _as_arrays(y: Any, scores: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return (y as int 0/1, scores as float) and check they have the same length."""
    y = np.asarray(y).astype(int).ravel()
    scores = np.asarray(scores, dtype=float).ravel()
    if len(y) != len(scores):
        raise ValueError(f"y has {len(y)} items but scores has {len(scores)}")
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("y must contain only 0 (normal) and 1 (crime)")
    return y, scores


def _both_classes(y: np.ndarray) -> bool:
    return len(np.unique(y)) == 2


# ---------------------------------------------------------------- threshold (validation only)

def choose_threshold(y: Any, scores: Any, rule: str = "max_f1") -> float:
    """Choose the decision threshold on VALIDATION scores. Never call this with test data.

    A video is predicted crime when score >= threshold. Every distinct score is a candidate threshold.

    Rules:
        "max_f1":          the threshold with the highest F1 (ties: the lowest such threshold).
        "min_recall=<r>":  the HIGHEST threshold that still catches a share r of the crime videos,
                           e.g. "min_recall=0.9". Higher threshold = fewer false alarms, so this is
                           "miss at most 1 crime in 10, and alert the operator as little as possible".

    Args:
        y: true labels, 1 = crime, 0 = normal.
        scores: crime probabilities.
        rule: "max_f1" or "min_recall=<r>" with 0 < r <= 1.

    Returns:
        The threshold, as a float.
    """
    y, scores = _as_arrays(y, scores)
    if not _both_classes(y):
        raise ValueError("choose_threshold needs both crime and normal videos")

    thresholds = np.unique(scores)                       # ascending
    preds = scores[None, :] >= thresholds[:, None]       # one row of predictions per candidate threshold
    tp = (preds & (y == 1)).sum(axis=1)
    fp = (preds & (y == 0)).sum(axis=1)
    recall = tp / (y == 1).sum()

    if rule == "max_f1":
        precision = np.divide(tp, tp + fp, out=np.zeros(len(tp)), where=(tp + fp) > 0)
        f1 = np.divide(2 * precision * recall, precision + recall,
                       out=np.zeros(len(tp)), where=(precision + recall) > 0)
        return float(thresholds[np.argmax(f1)])

    match = re.fullmatch(r"min_recall=([0-9]*\.?[0-9]+)", rule)
    if match:
        target = float(match.group(1))
        if not 0 < target <= 1:
            raise ValueError(f"min_recall must be in (0, 1], got {target}")
        # Recall can only go down as the threshold goes up, so the lowest score always qualifies.
        return float(thresholds[recall >= target].max())

    raise ValueError(f"unknown rule {rule!r}: use 'max_f1' or 'min_recall=<r>'")


# ---------------------------------------------------------------- binary evaluation

def evaluate_binary(y: Any, scores: Any, threshold: float) -> dict[str, Any]:
    """Threshold-free and thresholded metrics of a binary crime detector on one split.

    roc_auc: probability that a random crime video scores higher than a random normal one
             (0.5 = chance, 1 = perfect ranking). Does not depend on the threshold.
    pr_auc:  average precision. A random model scores the crime share of the split (n_pos / n), not 0.5.
    f1, precision, recall, specificity, false_alarm_rate, accuracy: at score >= threshold.

    Args:
        y: true labels, 1 = crime, 0 = normal.
        scores: crime probabilities.
        threshold: chosen on validation with choose_threshold.

    Returns:
        Dict of plain Python numbers. The AUCs are None when y has only one class.
    """
    y, scores = _as_arrays(y, scores)
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())

    def ratio(a: int, b: int) -> float:
        return a / b if b else 0.0

    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    return {
        "roc_auc": float(roc_auc_score(y, scores)) if _both_classes(y) else None,
        "pr_auc": float(average_precision_score(y, scores)) if _both_classes(y) else None,
        "f1": ratio(2 * precision * recall, precision + recall) if precision + recall else 0.0,
        "precision": precision,
        "recall": recall,
        "specificity": ratio(tn, tn + fp),
        "false_alarm_rate": ratio(fp, fp + tn),
        "accuracy": ratio(tp + tn, len(y)),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "n": int(len(y)), "n_pos": int(y.sum()),
        "threshold": float(threshold),
    }


def bootstrap_auc_ci(y: Any, scores: Any, n: int = 1000, seed: int = config.SEED,
                     level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for ROC-AUC, resampling videos within each class.

    Each of the n rounds draws, with replacement, as many crime videos as there are crime videos and
    as many normal videos as there are normal videos, then recomputes the AUC. The interval is the
    middle `level` share of those n AUCs. Resampling within each class keeps the crime/normal mix
    fixed, as it is in the real test set, so the interval only reflects WHICH videos were drawn.

    Read it as: "with another test set of the same size and mix, the AUC would plausibly be in here".
    If two models' intervals overlap a lot, the test set cannot tell them apart.

    Args:
        y: true labels, 1 = crime, 0 = normal.
        scores: crime probabilities.
        n: number of bootstrap rounds.
        seed: random seed (same seed -> same interval).
        level: confidence level, 0.95 for a 95 % interval.

    Returns:
        (low, high).
    """
    y, scores = _as_arrays(y, scores)
    if not _both_classes(y):
        raise ValueError("bootstrap_auc_ci needs both crime and normal videos")
    rng = np.random.default_rng(seed)
    pos, neg = scores[y == 1], scores[y == 0]
    labels = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    aucs = np.empty(n)
    for i in range(n):
        resample = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        aucs[i] = roc_auc_score(labels, resample)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(aucs, [tail, 100 - tail])
    return float(low), float(high)


# ---------------------------------------------------------------- frame-level (localisation)

def frame_level_auc(segment_scores: pd.DataFrame, events: pd.DataFrame, fps: int = config.FPS) -> float:
    """ROC-AUC over frames: does the model score the moments of the crime above everything else?

    Each segment is expanded back into its frames (at `fps`, 16 per segment). A frame at time t gets
    the score of its segment and label 1 if t falls inside an annotated crime event of its video
    (start_sec <= t <= end_sec), else 0. Frames of normal videos are all 0. The AUC is computed over
    all frames of all videos together, as in Sultani et al. (2018), but at 2 fps instead of 30.

    Only the TEST videos have temporal annotations, so pass test segments only.

    Args:
        segment_scores: rows of segment_scores.csv (video_id, start_sec, end_sec, score).
        events: crime events with columns video_id, start_sec, end_sec
            (crimewatch.eda.load_temporal_annotations).
        fps: frames per second the segments were cut at.

    Returns:
        The frame-level ROC-AUC.

    Raises:
        ValueError: if a crime video has no annotated event (e.g. a validation video was passed).
    """
    annotated = set(events["video_id"])
    unannotated_crime = sorted({v for v in segment_scores["video_id"]
                                if v not in annotated and not v.startswith("Normal_Videos")})
    if unannotated_crime:
        raise ValueError(f"{len(unannotated_crime)} crime videos have no temporal annotation, e.g. "
                         f"{unannotated_crime[:3]}. Only test videos are annotated: pass test segments only.")

    n_frames = np.rint((segment_scores["end_sec"] - segment_scores["start_sec"]) * fps).astype(int).to_numpy()
    frames = pd.DataFrame({
        "video_id": np.repeat(segment_scores["video_id"].to_numpy(), n_frames),
        "score": np.repeat(segment_scores["score"].to_numpy(dtype=float), n_frames),
        "t": np.repeat(segment_scores["start_sec"].to_numpy(dtype=float), n_frames)
             + np.concatenate([np.arange(k) for k in n_frames]) / fps,
    })
    frames["label"] = 0
    for event in events.itertuples(index=False):
        inside = (frames["video_id"] == event.video_id) & frames["t"].between(event.start_sec, event.end_sec)
        frames.loc[inside, "label"] = 1

    if frames["label"].nunique() < 2:
        raise ValueError("frame_level_auc needs frames inside and outside crime events")
    return float(roc_auc_score(frames["label"], frames["score"]))


def top_segment_hits(segment_scores: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """For each annotated crime video: does its highest-scoring segment overlap the crime?

    This is the operator's question: if they open only the top clip of a flagged video, do they see
    the crime? `chance` is the hit rate of picking one of the video's segments at random (the share
    of its segments that overlap the crime), the number to compare `hit` with. Segment lengths
    differ between models (8 s vs duration / 32), so compare each model with its own chance rate.

    Ties: a model whose scores saturate at 1.0 can give several segments exactly the top score. Then
    `hit` is the share of those tied segments that overlap the crime (the expected result of breaking
    the tie at random), not whichever segment happens to come first. `margin` = top score minus the
    second-highest; a tiny margin means "the top segment" is decided by rounding, not by the model.

    Args:
        segment_scores: rows of segment_scores.csv (video_id, start_sec, end_sec, score).
        events: crime events with video_id, start_sec, end_sec (crimewatch.eda.load_temporal_annotations).

    Returns:
        DataFrame indexed by video_id with columns hit (float in [0, 1]; 0 or 1 without ties), chance
        (float) and margin (float, inf for a one-segment video), one row per annotated video with scores.
    """
    segs = segment_scores[segment_scores["video_id"].isin(events["video_id"])].reset_index(drop=True)
    pairs = segs.reset_index().merge(events[["video_id", "start_sec", "end_sec"]], on="video_id", suffixes=("", "_ev"))
    pairs["overlap"] = (pairs["start_sec"] < pairs["end_sec_ev"]) & (pairs["end_sec"] > pairs["start_sec_ev"])
    segs["overlap"] = pairs.groupby("index")["overlap"].any()          # a segment may meet either of 2 events
    by_video = segs.groupby("video_id")
    at_top = segs[segs["score"] == by_video["score"].transform("max")]

    def margin(scores: pd.Series) -> float:
        top_two = np.sort(scores.to_numpy())[-2:]
        return float(top_two[-1] - top_two[0]) if len(top_two) == 2 else math.inf

    return pd.DataFrame({"hit": at_top.groupby("video_id")["overlap"].mean(),
                         "chance": by_video["overlap"].mean(),
                         "margin": by_video["score"].agg(margin)})


# ---------------------------------------------------------------- 14-class evaluation

def evaluate_multiclass(y_true: Any, y_pred: Any, class_names: list[str] = config.CLASS_NAMES) -> dict[str, Any]:
    """Accuracy, macro-F1 and per-class precision / recall / F1 / support for the 14-class task.

    Macro-F1 averages the F1 of every class with equal weight, so a model cannot score well by
    getting Normal (half the videos) right and ignoring the small crime classes. Always report the
    per-class support next to it: with 2 test videos in a class, one mistake moves its recall by 50 points.

    Args:
        y_true, y_pred: class indices 0..len(class_names)-1 (index in config.CLASS_NAMES).
        class_names: names of the classes, in index order.

    Returns:
        {"accuracy", "macro_f1", "per_class": {name: {"precision", "recall", "f1", "support"}}}.
    """
    labels = list(range(len(class_names)))
    report = classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                   output_dict=True, zero_division=0)
    return {
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class": {name: {"precision": float(report[name]["precision"]),
                             "recall": float(report[name]["recall"]),
                             "f1": float(report[name]["f1-score"]),
                             "support": int(report[name]["support"])} for name in class_names},
    }


# ---------------------------------------------------------------- saving

def _to_jsonable(obj: Any) -> Any:
    """Turn numpy numbers, arrays, tuples and Paths into plain JSON types; NaN becomes null."""
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if math.isnan(obj) else float(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _check_columns(df: pd.DataFrame, required: list[str], what: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{what} is missing the columns {missing} (expected {required})")


def save_results(model_name: str, predictions: pd.DataFrame, metrics: Mapping[str, Any],
                 hyperparams: Mapping[str, Any], segment_scores: pd.DataFrame | None = None,
                 results_dir: str | Path | None = None) -> Path:
    """Write a model's outputs to results/<model_name>/ in the format every other module reads.

    Files: metrics.json, config.json (hyperparameters), predictions.csv and, if given, segment_scores.csv.

    Args:
        model_name: folder name, e.g. "baseline_logreg" or "cnn_lstm".
        predictions: one row per video, columns PREDICTION_COLUMNS (val and test rows, with split).
        metrics: test metrics plus val_auc, threshold, threshold_rule, test_auc_ci95, ...
            "threshold" is read by the app as the operating point.
        hyperparams: everything needed to rerun the model (architecture, loss, optimiser, lr, epochs, seed).
        segment_scores: one row per segment, columns SEGMENT_COLUMNS.
        results_dir: parent folder (default config.RESULTS_DIR).

    Returns:
        The folder the files were written to.

    Raises:
        ValueError: on missing columns, unknown split names, or `pred` that disagrees with the threshold.
    """
    _check_columns(predictions, PREDICTION_COLUMNS, "predictions")
    # float32 scores (PyTorch) are written to CSV with ~7 digits, while the threshold keeps all of them,
    # so a video scoring exactly the threshold would read back as below it. float64 round-trips exactly.
    predictions = predictions.assign(score=predictions["score"].astype(np.float64))
    if segment_scores is not None:
        _check_columns(segment_scores, SEGMENT_COLUMNS, "segment_scores")
        segment_scores = segment_scores.assign(score=segment_scores["score"].astype(np.float64))
    unknown = set(predictions["split"]) - {"train", "val", "test"}
    if unknown:
        raise ValueError(f"predictions has unknown split values {sorted(unknown)}")
    if "threshold" in metrics and metrics["threshold"] is not None:
        expected = (predictions["score"].to_numpy(dtype=float) >= float(metrics["threshold"])).astype(int)
        if not np.array_equal(expected, predictions["pred"].to_numpy(dtype=int)):
            raise ValueError("predictions['pred'] is not (score >= metrics['threshold']) for every row")

    folder = Path(results_dir or config.RESULTS_DIR) / model_name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps(_to_jsonable(metrics), indent=2) + "\n")
    (folder / "config.json").write_text(json.dumps(_to_jsonable(hyperparams), indent=2) + "\n")
    predictions[PREDICTION_COLUMNS].to_csv(folder / "predictions.csv", index=False)
    if segment_scores is not None:
        segment_scores[SEGMENT_COLUMNS].to_csv(folder / "segment_scores.csv", index=False)
    return folder


def build_comparison_table(results_dir: str | Path | None = None, out_path: str | Path | None = None) -> pd.DataFrame:
    """Collect every results/<model>/metrics.json into one table (one row per model) and save it as CSV.

    Missing metrics (e.g. no frame_auc for a model without segment scores) stay empty: never filled by hand.

    Args:
        results_dir: folder with one subfolder per model (default config.RESULTS_DIR).
        out_path: CSV to write (default <results_dir>/comparison_table.csv).

    Returns:
        The table, columns COMPARISON_COLUMNS, sorted by model_name.
    """
    results_dir = Path(results_dir or config.RESULTS_DIR)
    rows = []
    for path in sorted(results_dir.glob("*/metrics.json")):
        m = json.loads(path.read_text())
        ci = m.get("test_auc_ci95") or [None, None]
        row = {col: m.get(col) for col in COMPARISON_COLUMNS}
        row.update(model_name=path.parent.name, auc_ci_low=ci[0], auc_ci_high=ci[1])
        rows.append(row)
    table = pd.DataFrame(rows, columns=COMPARISON_COLUMNS)
    table.to_csv(out_path or results_dir / "comparison_table.csv", index=False)
    return table


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options. --help prints them and exits before anything is written."""
    p = argparse.ArgumentParser(
        prog="python -m crimewatch.metrics",
        description="Rebuild results/comparison_table.csv from every results/<model>/metrics.json and print it.")
    p.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR,
                   help="folder with one subfolder per model (default: %(default)s)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Rebuild the comparison table and print it."""
    args = parse_args(argv)
    print(build_comparison_table(args.results_dir).to_string(index=False))


if __name__ == "__main__":
    main()
