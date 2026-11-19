"""Train the CNN-LSTM (crimewatch.models.temporal.CNNLSTM) on cached ResNet-18 features, binary task.

Pipeline:
    1. Train on data/splits/train.csv, early-stop on VALIDATION video-level ROC-AUC.
    2. (--search) small hyperparameter grid, every run judged on validation only.
    3. Pick the decision threshold on validation (max F1), then evaluate the best model ONCE on test.
    4. Save through crimewatch.metrics.save_results("cnn_lstm", ...) + history.csv + a checkpoint.

The test split is never used for training, early stopping, the grid search or the threshold.

Usage:
    python -m crimewatch.train_temporal --max-videos 40 --epochs 3       # quick laptop check
    python -m crimewatch.train_temporal                                  # full run (Mac, ~minutes per epoch)
    python -m crimewatch.train_temporal --search                         # + grid on hidden, k, encoder
    python -m crimewatch.train_temporal --eval-only                      # re-run step 3-4 from the checkpoint
    python -m crimewatch.train_temporal --frame-auc                      # add frame_auc to metrics.json only

Hyperparameters (defaults) and why:
    AdamW, lr 1e-3, weight decay 1e-4: standard for a small recurrent head trained from scratch;
        weight decay is a mild regulariser because we only have ~1,300 training videos.
    batch 16 videos, up to 30 epochs, patience 5: a long video is many frames, so 16 fits in a laptop's memory.
    gradient clipping 1.0: LSTMs can have exploding gradients on long inputs; clipping keeps updates stable.
    pos_weight = n_normal / n_crime in BCEWithLogitsLoss: compensates the class imbalance.
"""

import argparse
import itertools
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from crimewatch import config
from crimewatch.datasets import FeatureSequenceDataset, make_class_weights, pad_collate
from crimewatch.models.temporal import CNNLSTM, CNNLSTMScorer
from crimewatch.utils import get_device, set_seed

log = logging.getLogger(__name__)

SEARCH_GRID: dict[str, list] = {"hidden": [128, 256], "k": [1, 3], "encoder": ["lstm", "transformer"]}


@dataclass
class TrainConfig:
    """Every hyperparameter of one run; saved as config.json next to the results."""
    model_name: str = "cnn_lstm"
    encoder: str = "lstm"
    hidden: int = 256
    k: int = 3
    dropout: float = 0.3
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 16
    epochs: int = 30
    patience: int = 5
    grad_clip: float = 1.0
    max_len: int | None = None
    max_videos: int | None = None
    seed: int = config.SEED


# ---------------------------------------------------------------- data

def make_loaders(cfg: TrainConfig, features_dir: Path, num_workers: int = 0,
                 splits: dict[str, pd.DataFrame] | None = None) -> dict[str, DataLoader]:
    """Build the train (shuffled) / val / test loaders. `splits` replaces the split CSVs (used by the tests)."""
    loaders = {}
    for name in ("train", "val", "test"):
        source = splits[name] if splits is not None else name
        ds = FeatureSequenceDataset(source, task="binary", features_dir=features_dir,
                                    max_len=cfg.max_len, max_videos=cfg.max_videos)
        loaders[name] = DataLoader(ds, batch_size=cfg.batch_size, shuffle=(name == "train"),
                                   collate_fn=pad_collate, num_workers=num_workers)
    return loaders


# ---------------------------------------------------------------- one epoch / evaluation

def train_one_epoch(model: CNNLSTM, loader: DataLoader, optimizer: torch.optim.Optimizer,
                    loss_fn: nn.Module, device: torch.device, grad_clip: float = 1.0) -> float:
    """One pass over the training videos. Returns the mean loss per video."""
    model.train()
    total, n = 0.0, 0
    for x, y, lengths in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x, lengths)[0], y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / max(n, 1)


@torch.no_grad()
def predict(model: CNNLSTM, loader: DataLoader, device: torch.device,
            loss_fn: nn.Module | None = None) -> tuple[np.ndarray, list[np.ndarray], float]:
    """Score every video of a (non-shuffled) loader.

    Returns:
        video_probs: (n_videos,) sigmoid of the video logits, in loader order.
        segment_probs: one array of segment probabilities per video.
        loss: mean loss per video (NaN if loss_fn is None).
    """
    model.eval()
    video_probs, segment_probs, total, n = [], [], 0.0, 0
    for x, y, lengths in loader:
        x, y = x.to(device), y.to(device)
        video_logits, seg_logits, mask = model(x, lengths)
        if loss_fn is not None:
            total += loss_fn(video_logits, y).item() * len(y)
            n += len(y)
        video_probs.append(torch.sigmoid(video_logits).cpu().numpy())
        seg = torch.sigmoid(seg_logits).cpu().numpy()
        segment_probs += [seg[i][mask[i].cpu().numpy()] for i in range(len(seg))]
    return np.concatenate(video_probs), segment_probs, (total / n if n else float("nan"))


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """ROC-AUC, or NaN when only one class is present (possible in tiny --max-videos runs)."""
    return float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) == 2 else float("nan")


# ---------------------------------------------------------------- training with early stopping

def fit(cfg: TrainConfig, loaders: dict[str, DataLoader], device: torch.device,
        feature_dim: int = 512) -> tuple[CNNLSTM, pd.DataFrame, float]:
    """Train one configuration, early-stopping on validation AUC.

    Returns:
        The model with the weights of its best validation epoch, the per-epoch history
        (epoch, train_loss, val_loss, val_auc) and the best validation AUC.
    """
    set_seed(cfg.seed)
    model = CNNLSTM(feature_dim=feature_dim, hidden=cfg.hidden, dropout=cfg.dropout,
                    encoder=cfg.encoder, k=cfg.k).to(device)
    pos_weight = make_class_weights(loaders["train"].dataset.df, "binary").to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    y_val = loaders["val"].dataset.labels

    history, best_auc, best_state, bad_epochs = [], -np.inf, None, 0
    for epoch in range(1, cfg.epochs + 1):
        train_loss = train_one_epoch(model, loaders["train"], optimizer, loss_fn, device, cfg.grad_clip)
        val_probs, _, val_loss = predict(model, loaders["val"], device, loss_fn)
        val_auc = safe_auc(y_val, val_probs)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_auc": val_auc})
        log.info("epoch %2d  train_loss %.4f  val_loss %.4f  val_auc %.4f", epoch, train_loss, val_loss, val_auc)
        score = val_auc if not np.isnan(val_auc) else -val_loss       # tiny runs without both classes
        if score > best_auc:
            best_auc, bad_epochs = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                log.info("early stopping: no validation improvement for %d epochs", cfg.patience)
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history), float(best_auc)


def grid_search(base: TrainConfig, loaders: dict[str, DataLoader], device: torch.device,
                grid: dict[str, list] = SEARCH_GRID) -> tuple[TrainConfig, CNNLSTM, pd.DataFrame, pd.DataFrame]:
    """Train every combination of `grid` and keep the one with the best VALIDATION AUC.

    Returns:
        best config, best model, its history, and a table with one row per combination.
    """
    rows, best = [], None
    for values in itertools.product(*grid.values()):
        cfg = TrainConfig(**{**asdict(base), **dict(zip(grid.keys(), values))})
        log.info("search: %s", dict(zip(grid.keys(), values)))
        model, history, val_auc = fit(cfg, loaders, device)
        rows.append({**dict(zip(grid.keys(), values)), "best_val_auc": val_auc, "epochs_run": len(history)})
        if best is None or val_auc > best[3]:
            best = (cfg, model, history, val_auc)
    return best[0], best[1], best[2], pd.DataFrame(rows)


# ---------------------------------------------------------------- outputs

def predictions_table(loader: DataLoader, split: str, video_probs: np.ndarray, threshold: float) -> pd.DataFrame:
    """predictions.csv rows: video_id, split, label, class_name, score, pred."""
    df = loader.dataset.df
    return pd.DataFrame({"video_id": df["video_id"], "split": split, "label": df["label"].astype(int),
                         "class_name": df["class_name"], "score": video_probs,
                         "pred": (video_probs >= threshold).astype(int)})


def segment_table(loader: DataLoader, segment_probs: list[np.ndarray]) -> pd.DataFrame:
    """segment_scores.csv rows: video_id, segment_idx, start_sec, end_sec, score (16 frames = 8 s)."""
    seg_sec = config.SEGMENT_LEN / config.FPS
    rows = [{"video_id": vid, "segment_idx": i, "start_sec": i * seg_sec, "end_sec": (i + 1) * seg_sec,
             "score": float(s)}
            for vid, probs in zip(loader.dataset.video_ids, segment_probs) for i, s in enumerate(probs)]
    return pd.DataFrame(rows, columns=["video_id", "segment_idx", "start_sec", "end_sec", "score"])


def final_evaluation(model: CNNLSTM, cfg: TrainConfig, loaders: dict[str, DataLoader], device: torch.device,
                     extra_config: dict | None = None) -> dict:
    """Choose the threshold on validation, evaluate ONCE on test and save with metrics.save_results.

    Uses Fede's crimewatch.metrics (choose_threshold, evaluate_binary, bootstrap_auc_ci, save_results)
    with the signatures agreed in the team plan.

    Returns:
        The metrics dictionary that was saved.
    """
    from crimewatch import metrics   # Fede's module: imported here so training works before it is merged
    needed = ("choose_threshold", "evaluate_binary", "bootstrap_auc_ci", "save_results")
    missing = [f for f in needed if not hasattr(metrics, f)]
    if missing:
        raise RuntimeError(f"crimewatch.metrics is missing {missing} (Fede's PR not merged yet). "
                           "The checkpoint is saved; run again with --eval-only once it is merged.")

    val_probs, val_segs, _ = predict(model, loaders["val"], device)
    y_val = loaders["val"].dataset.labels
    threshold = float(metrics.choose_threshold(y_val, val_probs, rule="max_f1"))

    test_probs, test_segs, _ = predict(model, loaders["test"], device)   # the ONE test evaluation
    y_test = loaders["test"].dataset.labels
    results = dict(metrics.evaluate_binary(y_test, test_probs, threshold))
    results["test_auc_ci95"] = list(metrics.bootstrap_auc_ci(y_test, test_probs, n=1000, seed=config.SEED))
    results["val_auc"] = safe_auc(y_val, val_probs)
    results["threshold"] = threshold
    results["threshold_rule"] = "max_f1 on validation"

    predictions = pd.concat([predictions_table(loaders["val"], "val", val_probs, threshold),
                             predictions_table(loaders["test"], "test", test_probs, threshold)], ignore_index=True)
    segments = pd.concat([segment_table(loaders["val"], val_segs),
                          segment_table(loaders["test"], test_segs)], ignore_index=True)
    metrics.save_results(cfg.model_name, predictions, results, {**asdict(cfg), **(extra_config or {})},
                         segment_scores=segments)
    if config.METADATA_PATH.exists():
        results["frame_auc"] = add_frame_auc(cfg.model_name)
    else:
        log.warning("%s not found: frame_auc skipped. Add it later with --frame-auc.", config.METADATA_PATH)
    return results


# ---------------------------------------------------------------- frame-level AUC (from saved results)

def annotated_events(metadata: pd.DataFrame, annotations_dir: Path = config.ANNOTATIONS_DIR) -> pd.DataFrame:
    """The annotated crime events of the test videos, in seconds, using each video's REAL frame rate.

    The annotation file gives frame numbers of the original video. eda.load_temporal_annotations
    converts them with 30 fps for every video; here we divide by orig_fps from metadata.csv instead,
    because not every UCF-Crime video is exactly 30 fps. Videos missing from metadata keep 30 fps.
    """
    from crimewatch.eda import VIDEO_FPS, load_temporal_annotations   # Carla's/Fede's EDA helpers

    events = load_temporal_annotations(annotations_dir)
    fps = events["video_id"].map(metadata.set_index("video_id")["orig_fps"]).fillna(VIDEO_FPS)
    events["start_sec"] = events["start_frame"] / fps
    events["end_sec"] = events["end_frame"] / fps
    return events


def clip_to_video_length(segments: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """Cut each video's last segment at the real end of the video.

    The last segment is padded with copies of the last frame, so without this the padded frames would
    count as extra "normal" frames in the frame-level AUC.
    """
    length = segments["video_id"].map(metadata.set_index("video_id")["n_extracted_frames"]) / config.FPS
    segments = segments.copy()
    segments["end_sec"] = np.minimum(segments["end_sec"], length.fillna(segments["end_sec"]))
    return segments[segments["end_sec"] > segments["start_sec"]]


def add_frame_auc(model_name: str = "cnn_lstm", results_dir: Path = config.RESULTS_DIR,
                  metadata_path: Path = config.METADATA_PATH,
                  annotations_dir: Path = config.ANNOTATIONS_DIR) -> float:
    """Compute the frame-level ROC-AUC on TEST videos from the saved segment_scores.csv and add it
    to metrics.json as "frame_auc". No retraining: it only reads the saved results.

    Uses Fede's crimewatch.metrics.frame_level_auc (the UCF-Crime benchmark metric, Sultani et al. 2018).

    Returns:
        The frame-level AUC.
    """
    from crimewatch import metrics

    folder = Path(results_dir) / model_name
    preds = pd.read_csv(folder / "predictions.csv")
    test_ids = set(preds.loc[preds["split"] == "test", "video_id"])
    segments = pd.read_csv(folder / "segment_scores.csv")
    segments = segments[segments["video_id"].isin(test_ids)]       # only test videos are annotated
    metadata = pd.read_csv(metadata_path)

    frame_auc = metrics.frame_level_auc(clip_to_video_length(segments, metadata),
                                        annotated_events(metadata, annotations_dir), fps=config.FPS)
    metrics_path = folder / "metrics.json"
    saved = json.loads(metrics_path.read_text())
    saved["frame_auc"] = frame_auc
    metrics_path.write_text(json.dumps(saved, indent=2) + "\n")
    log.info("frame_auc = %.4f added to %s", frame_auc, metrics_path)
    return frame_auc


# ---------------------------------------------------------------- CLI

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options; every TrainConfig field can be set."""
    d = TrainConfig()
    p = argparse.ArgumentParser(description="Train the CNN-LSTM on cached ResNet-18 features (binary).")
    p.add_argument("--model", choices=["cnn_lstm"], default="cnn_lstm")
    p.add_argument("--model-name", default=None, help="results/<model-name>/ (default cnn_lstm, "
                                                      "cnn_transformer with --encoder transformer)")
    p.add_argument("--encoder", choices=["lstm", "transformer"], default=d.encoder)
    p.add_argument("--hidden", type=int, default=d.hidden)
    p.add_argument("--k", type=int, default=d.k, help="top-k segments averaged into the video score")
    p.add_argument("--dropout", type=float, default=d.dropout)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--weight-decay", type=float, default=d.weight_decay)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--patience", type=int, default=d.patience)
    p.add_argument("--max-len", type=int, default=None, help="subsample videos longer than this many frames")
    p.add_argument("--max-videos", type=int, default=None, help="videos per split, for quick runs")
    p.add_argument("--features-dir", type=Path, default=config.FEATURES_DIR / "resnet18")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--search", action="store_true", help=f"grid search on validation: {SEARCH_GRID}")
    p.add_argument("--eval-only", action="store_true", help="skip training, load the checkpoint, evaluate")
    p.add_argument("--frame-auc", action="store_true",
                   help="only add frame_auc to results/<model-name>/metrics.json from the saved segment scores")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Train (or load), then evaluate once on test and save everything."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    name = args.model_name or ("cnn_lstm" if args.encoder == "lstm" else "cnn_transformer")
    if args.frame_auc:
        add_frame_auc(name)
        return 0
    cfg =TrainConfig(model_name=name, encoder=args.encoder, hidden=args.hidden, k=args.k, dropout=args.dropout,
                      lr=args.lr, weight_decay=args.weight_decay, batch_size=args.batch_size, epochs=args.epochs,
                      patience=args.patience, max_len=args.max_len, max_videos=args.max_videos)
    set_seed(cfg.seed)
    device = get_device()
    log.info("Device: %s", device)
    loaders = make_loaders(cfg, args.features_dir, args.num_workers)
    out_dir = config.RESULTS_DIR / cfg.model_name
    ckpt_path = config.CHECKPOINTS_DIR / f"{cfg.model_name}.pt"

    history, search = None, None
    if args.eval_only:
        scorer = CNNLSTMScorer(device=device)
        scorer.load(ckpt_path)
        model = scorer.model
        cfg = TrainConfig(**{**asdict(cfg), **{k: v for k, v in model.settings().items() if k in asdict(cfg)}})
    elif args.search:
        cfg, model, history, search = grid_search(cfg, loaders, device)
        cfg.model_name = name
    else:
        model, history, _ = fit(cfg, loaders, device)

    if history is not None:
        CNNLSTMScorer(model, device).save(ckpt_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        history.to_csv(out_dir / "history.csv", index=False)
        if search is not None:
            search.to_csv(out_dir / "search.csv", index=False)
        log.info("checkpoint: %s  history: %s", ckpt_path, out_dir / "history.csv")

    try:
        results = final_evaluation(model, cfg, loaders, device)
    except RuntimeError as err:
        log.error("%s", err)
        return 1
    log.info("test metrics: %s", json.dumps(results, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
