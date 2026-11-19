"""Baseline model: a simple classifier on cached features, the reference point for the deep-learning models.

Logistic regression on FROZEN ImageNet ResNet-18 features (the same backbone as the frame CNN in
models/cnn.py, but never fine-tuned). The gap between this model and the CNN is what fine-tuning buys.

    python -m crimewatch.models.baseline                    # full run, writes results/baseline_logreg/
    python -m crimewatch.models.baseline --max-videos 40    # quick laptop check on a few videos

Pipeline for one video:
    data/features/resnet18/<video_id>.npy   (n_frames, 512), one vector per frame at 2 fps
    -> segments of 16 frames (8 s), averaged       (n_segments, 512)
    -> StandardScaler + LogisticRegression          one crime probability per segment
    -> aggregate (mean / max / top3_mean)           one crime probability for the video

Training labels are weak: every segment of a crime video is labelled 1, although most of a crime
video shows nothing criminal. The frame CNN has the same problem; aggregation is how both cope.

Pretrained weights: torchvision ResNet18_Weights.IMAGENET1K_V1 (He et al., 2016), applied by
crimewatch.features when the features were cached.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from crimewatch import config, metrics
from crimewatch.models.base import VideoScorer
from crimewatch.models.cnn import AGGREGATIONS, aggregate_frame_scores
from crimewatch.utils import set_seed

MODEL_NAME: str = "baseline_logreg"
FEATURES_DIR: Path = config.FEATURES_DIR / "resnet18"
C_GRID: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0)
THRESHOLD_RULE: str = "max_f1"


# ---------------------------------------------------------------- features -> segments

def segment_features(frame_features: np.ndarray, segment_len: int = config.SEGMENT_LEN) -> np.ndarray:
    """Average every `segment_len` consecutive frame vectors into one segment vector.

    A short last segment is padded by repeating the last frame (CLAUDE.md preprocessing rule).

    Args:
        frame_features: (n_frames, n_features) features of one video.
        segment_len: frames per segment (16 frames = 8 s at 2 fps).

    Returns:
        (n_segments, n_features) float32 array, n_segments = ceil(n_frames / segment_len).
    """
    frames = np.asarray(frame_features, dtype=np.float32)
    if frames.ndim != 2 or len(frames) == 0:
        raise ValueError(f"expected (n_frames, n_features) with n_frames > 0, got shape {frames.shape}")
    n_segments = math.ceil(len(frames) / segment_len)
    pad = n_segments * segment_len - len(frames)
    if pad:
        frames = np.concatenate([frames, np.repeat(frames[-1:], pad, axis=0)])
    return frames.reshape(n_segments, segment_len, -1).mean(axis=1)


def load_video_segments(video_ids: list[str], features_dir: str | Path = FEATURES_DIR) -> list[np.ndarray]:
    """Load the cached features of each video and cut them into segment vectors.

    Raises:
        FileNotFoundError: if any feature file is missing (copy data/features/resnet18/ from the team Drive).
    """
    features_dir = Path(features_dir)
    missing = [v for v in video_ids if not (features_dir / f"{v}.npy").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(video_ids)} feature files missing in {features_dir}, "
                                f"e.g. {missing[:3]}. Copy the ResNet-18 features from the team Drive.")
    return [segment_features(np.load(features_dir / f"{v}.npy")) for v in video_ids]


def segment_training_set(segments: list[np.ndarray], labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack the segments of all videos into one training table, with weights that make every video count once.

    Each segment inherits its video's label. Its weight is 1 / (segments in its video), so a 20-minute
    video counts as much as a 30-second one; then each class is rescaled to the same total weight,
    because normal videos are longer and would otherwise dominate (73.8 % of training segments).

    Finally the weights are rescaled to average 1. Only their ratios matter for "every video counts
    once", but their SUM sets how strongly the data pulls against the L2 penalty in LogisticRegression,
    so averaging 1 keeps C on its usual scale (as if every segment had weight 1).

    Returns:
        X (n_segments, n_features), y (n_segments,), sample_weight (n_segments,) with mean 1.
    """
    labels = np.asarray(labels, dtype=int)
    X = np.vstack(segments)
    y = np.repeat(labels, [len(s) for s in segments])
    w = np.concatenate([np.full(len(s), 1.0 / len(s)) for s in segments])
    for c in (0, 1):
        n_videos_c = (labels == c).sum()
        if n_videos_c == 0:
            raise ValueError("the training set needs both crime and normal videos")
        w[y == c] *= len(labels) / (2 * n_videos_c)
    return X, y, w / w.mean()


# ---------------------------------------------------------------- the model

class LogRegBaseline(VideoScorer):
    """StandardScaler + logistic regression on segment features; video score = aggregated segment scores.

    Args:
        C: inverse regularisation strength of the logistic regression (smaller = simpler model).
        aggregation: "mean", "max" or "top3_mean", how segment scores become the video score.
        seed: random seed of the solver.
    """

    input_kind: str = "features"  # the app passes ResNet-18 features (crimewatch.app.pipeline.score_video)

    def __init__(self, C: float = 0.01, aggregation: str = "mean", seed: int = config.SEED) -> None:
        if aggregation not in AGGREGATIONS:
            raise ValueError(f"aggregation must be one of {AGGREGATIONS}, got {aggregation!r}")
        self.C = C
        self.aggregation = aggregation
        self.pipeline: Pipeline = make_pipeline(
            StandardScaler(), LogisticRegression(C=C, max_iter=2000, random_state=seed))

    def fit(self, segments: list[np.ndarray], labels: np.ndarray) -> "LogRegBaseline":
        """Fit on the segments of the training videos (one array per video) and their video labels."""
        X, y, w = segment_training_set(segments, labels)
        self.pipeline.fit(X, y, logisticregression__sample_weight=w)
        return self

    def predict_segments(self, x: Any) -> np.ndarray:
        """Crime probability of each segment of one video.

        Args:
            x: segment vectors (n_segments, n_features), or per-frame features (n_segments, 16, n_features)
                as the app passes them (input_kind "features"); frames are then averaged per segment.
        """
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 3:
            x = x.mean(axis=1)
        return self.pipeline.predict_proba(x)[:, 1]

    def predict_video(self, x: Any) -> float:
        """Video score = segment scores combined with self.aggregation (chosen on validation)."""
        return aggregate_frame_scores(self.predict_segments(x), self.aggregation)

    def save(self, path: str | Path) -> None:
        joblib.dump({"pipeline": self.pipeline, "C": self.C, "aggregation": self.aggregation}, path)

    def load(self, path: str | Path) -> None:
        state = joblib.load(path)
        self.pipeline, self.C, self.aggregation = state["pipeline"], state["C"], state["aggregation"]


# ---------------------------------------------------------------- tuning (validation only)

def tune(train_segments: list[np.ndarray], y_train: np.ndarray, val_segments: list[np.ndarray],
         y_val: np.ndarray, c_grid: tuple[float, ...] = C_GRID) -> tuple[LogRegBaseline, pd.DataFrame]:
    """Try every C x aggregation, fit on train, score video-level AUC on VALIDATION, keep the best.

    The model is fitted on train only (not refitted on train + val), so validation stays unseen
    for the threshold choice that follows. Ties go to the smaller C, the simpler model.

    Returns:
        (best fitted model, table with one row per C x aggregation and its val_auc).
    """
    rows, fitted = [], {}
    for C in c_grid:
        model = LogRegBaseline(C=C).fit(train_segments, y_train)
        fitted[C] = model
        seg_scores = [model.predict_segments(s) for s in val_segments]
        for agg in AGGREGATIONS:
            video_scores = [aggregate_frame_scores(s, agg) for s in seg_scores]
            rows.append({"C": C, "aggregation": agg, "val_auc": roc_auc_score(y_val, video_scores)})
    table = pd.DataFrame(rows)
    best = table.loc[table["val_auc"].idxmax()]
    model = fitted[best["C"]]
    model.aggregation = best["aggregation"]
    return model, table


# ---------------------------------------------------------------- outputs

def predictions_table(df: pd.DataFrame, split: str, scores: np.ndarray, threshold: float) -> pd.DataFrame:
    """predictions.csv rows: video_id, split, label, class_name, score, pred."""
    return pd.DataFrame({"video_id": df["video_id"].to_numpy(), "split": split, "label": df["label"].to_numpy(),
                         "class_name": df["class_name"].to_numpy(), "score": scores,
                         "pred": (scores >= threshold).astype(int)})


def segment_table(video_ids: list[str], segment_scores: list[np.ndarray]) -> pd.DataFrame:
    """segment_scores.csv rows: video_id, segment_idx, start_sec, end_sec, score (one segment = 8 s)."""
    seg_sec = config.SEGMENT_LEN / config.FPS
    rows = [{"video_id": v, "segment_idx": i, "start_sec": i * seg_sec, "end_sec": (i + 1) * seg_sec, "score": float(s)}
            for v, scores in zip(video_ids, segment_scores) for i, s in enumerate(scores)]
    return pd.DataFrame(rows, columns=metrics.SEGMENT_COLUMNS)


def subsample(df: pd.DataFrame, max_videos: int | None, seed: int = config.SEED) -> pd.DataFrame:
    """At most max_videos videos, half crime and half normal, for quick runs (None = all)."""
    if max_videos is None:
        return df.reset_index(drop=True)
    shuffled = df.sample(frac=1, random_state=seed)
    return shuffled.groupby("label").head(max(1, max_videos // 2)).reset_index(drop=True)


# ---------------------------------------------------------------- full run

def run(max_videos: int | None = None, model_name: str | None = None,
        features_dir: str | Path = FEATURES_DIR, splits: dict[str, pd.DataFrame] | None = None,
        events: pd.DataFrame | None = None, results_dir: str | Path | None = None,
        checkpoints_dir: str | Path | None = None, c_grid: tuple[float, ...] = C_GRID) -> dict:
    """Tune on validation, choose the threshold on validation, evaluate ONCE on test, save everything.

    Args:
        max_videos: videos per split for a quick run (None = all). Quick runs get their own model_name.
        model_name: results/<model_name>/ (default baseline_logreg, or baseline_logreg_max<N> for quick runs).
        features_dir: folder with <video_id>.npy ResNet-18 features.
        splits: {"train", "val", "test"} DataFrames (default: data/splits/*.csv).
        events: temporal annotations for frame-level AUC (default: crimewatch.eda.load_temporal_annotations()).
        results_dir, checkpoints_dir: output folders (default from crimewatch.config).
        c_grid: values of C to try.

    Returns:
        The metrics dictionary that was saved to metrics.json.
    """
    set_seed(config.SEED)
    if splits is None:
        from crimewatch.datasets import load_split
        splits = {s: load_split(s) for s in ("train", "val", "test")}
    if events is None:
        from crimewatch.eda import load_temporal_annotations
        events = load_temporal_annotations()
    model_name = model_name or (MODEL_NAME if max_videos is None else f"{MODEL_NAME}_max{max_videos}")

    data = {s: subsample(df, max_videos) for s, df in splits.items()}
    segs = {s: load_video_segments(df["video_id"].tolist(), features_dir) for s, df in data.items()}
    y = {s: df["label"].to_numpy(dtype=int) for s, df in data.items()}

    # 1. Model choice on validation.
    model, tuning = tune(segs["train"], y["train"], segs["val"], y["val"], c_grid)
    seg_scores = {s: [model.predict_segments(x) for x in segs[s]] for s in ("val", "test")}
    video_scores = {s: np.array([aggregate_frame_scores(x, model.aggregation) for x in seg_scores[s]])
                    for s in seg_scores}

    # 2. Threshold on validation.
    threshold = metrics.choose_threshold(y["val"], video_scores["val"], rule=THRESHOLD_RULE)

    # 3. The one test evaluation.
    results = metrics.evaluate_binary(y["test"], video_scores["test"], threshold)
    results["test_auc_ci95"] = list(metrics.bootstrap_auc_ci(y["test"], video_scores["test"], n=1000, seed=config.SEED))
    results["val_auc"] = float(roc_auc_score(y["val"], video_scores["val"]))
    results["threshold_rule"] = f"{THRESHOLD_RULE} on validation"
    test_segments = segment_table(data["test"]["video_id"].tolist(), seg_scores["test"])
    results["frame_auc"] = metrics.frame_level_auc(test_segments, events)

    predictions = pd.concat([predictions_table(data[s], s, video_scores[s], threshold) for s in ("val", "test")],
                            ignore_index=True)
    segments = pd.concat([segment_table(data["val"]["video_id"].tolist(), seg_scores["val"]), test_segments],
                         ignore_index=True)
    hyperparams = {
        "model": "StandardScaler + LogisticRegression (lbfgs, L2, max_iter 2000)",
        "features": "frozen ResNet-18 ImageNet (IMAGENET1K_V1), 512-d, mean over 16-frame segments",
        "C": model.C, "aggregation": model.aggregation, "c_grid": list(c_grid), "aggregations": list(AGGREGATIONS),
        "sample_weight": "1 / segments per video, then classes rescaled to equal total weight",
        "selection": "best video-level AUC on validation", "seed": config.SEED,
        "max_videos": max_videos, "n_videos": {s: len(df) for s, df in data.items()},
    }
    folder = metrics.save_results(model_name, predictions, results, hyperparams, segment_scores=segments,
                                  results_dir=results_dir)
    tuning.to_csv(folder / "tuning.csv", index=False)
    ckpt_dir = Path(checkpoints_dir or config.CHECKPOINTS_DIR)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save(ckpt_dir / f"{model_name}.joblib")
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train and evaluate the logistic-regression baseline on ResNet-18 features.")
    p.add_argument("--max-videos", type=int, default=None, help="videos per split, for a quick run")
    p.add_argument("--model-name", default=None, help="results/<model-name>/ (default baseline_logreg)")
    p.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    r = run(max_videos=args.max_videos, model_name=args.model_name, features_dir=args.features_dir)
    lo, hi = r["test_auc_ci95"]
    print(f"val AUC {r['val_auc']:.3f} | test AUC {r['roc_auc']:.3f} [{lo:.3f}, {hi:.3f}] | "
          f"PR-AUC {r['pr_auc']:.3f} | recall {r['recall']:.3f} | frame AUC {r['frame_auc']:.3f}")


if __name__ == "__main__":
    main()
