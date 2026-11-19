"""Train the frame-level CNN (crimewatch.models.cnn), then evaluate it once on test.

    python -m crimewatch.train_cnn --task binary --arch resnet18 --epochs 15
    python -m crimewatch.train_cnn --task multiclass --arch efficientnet_b0 --epochs 15
    python -m crimewatch.train_cnn --max-videos 40 --epochs 2 --skip-missing     # quick laptop run

What one run does:
    1. Stage 1 (--head-epochs): backbone frozen, only the new head learns (AdamW, lr --lr-head).
    2. Stage 2 (the remaining epochs): the last backbone block is unfrozen too. AdamW with two
       learning rates (head --lr-head, last block --lr-backbone) and a cosine decay to 0.
       Each epoch: train on random frames (--frames-per-video per video, augmented), then score
       16 evenly spaced frames of every validation video. Early stopping on a validation metric.
    3. The best epoch's weights are reloaded and EVERY frame of the val and test videos is scored.
       Everything that is chosen is chosen on validation. Then ONE test evaluation, saved with
       metrics.save_results.

Binary task (crime vs normal):
    Loss BCEWithLogitsLoss with pos_weight = n_normal / n_crime of the TRAIN split.
    Early stopping on validation video AUC. On validation: how frame scores become a video score
    (mean / max / top-3 mean) and the decision threshold.

Multiclass task (14 classes, config.CLASS_NAMES):
    Loss CrossEntropyLoss. Class imbalance (Normal is about half the videos, Shooting has 22 train
    videos) is handled in one of two ways, --balance:
        weights: every class weighs the same in the loss (datasets.make_class_weights, "balanced" rule).
        sampler: every class is drawn equally often (datasets.make_weighted_sampler), plain loss.
        compare (default): train both, keep the one with the better validation macro-F1, test only that one.
    Early stopping on validation macro-F1. Video class = argmax of the class probabilities averaged
    over all frames. The crime score 1 - P(Normal) also gives the binary metrics (AUC, F1, recall),
    with the threshold chosen on validation, so the model fits the shared predictions.csv format.
    Extra outputs: class_predictions.csv and a confusion-matrix figure.

Outputs (model name e.g. "cnn_resnet18_binary", "cnn_efficientnet_b0_multiclass"):
    results/<model_name>/  metrics.json, config.json, predictions.csv (val + test),
                           segment_scores.csv (test), history.csv
    results/checkpoints/<model_name>.pt                 (weights for the app, gitignored)
    results/figures/<model_name>_learning_curves.png

Quick runs (--max-videos or --skip-missing) go to results/_dev/<model_name>_dev/ instead, so they never
overwrite the real results or enter the comparison table. Do not commit results/_dev/.
Ablations that must not touch test (frozen vs fine-tuned, augmentation on/off) use --no-test.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from crimewatch import config, metrics, viz
from crimewatch.datasets import (FrameDataset, _open_rgb, build_frame_transform, list_frames, load_split,
                                 make_class_weights, make_weighted_sampler, task_labels)
from crimewatch.eda import load_temporal_annotations
from crimewatch.models.cnn import AGGREGATIONS, ARCHS, CNNScorer, FrameCNN, aggregate_frame_scores
from crimewatch.utils import get_device, set_seed

N_CLASSES = len(config.CLASS_NAMES)
BALANCES: tuple[str, str] = ("weights", "sampler")


def n_outputs_of(task: str) -> int:
    """1 logit for the binary task, one per class for the multiclass task."""
    return 1 if task == "binary" else N_CLASSES


def val_metric_of(task: str) -> str:
    """The validation metric used for early stopping: video AUC (binary) or macro-F1 (multiclass)."""
    return "auc" if task == "binary" else "macro_f1"


# ---------------------------------------------------------------- data

def available_videos(df: pd.DataFrame, frames_dir: Path) -> pd.DataFrame:
    """Keep only the videos that have a frame folder (for the dev subset, which has a few videos per class)."""
    keep = [any((frames_dir / v).glob("*.jpg")) for v in df["video_id"]]
    return df[keep].reset_index(drop=True)


def load_splits(frames_dir: Path, max_videos: int | None, skip_missing: bool) -> dict[str, pd.DataFrame]:
    """Read train / val / test from data/splits/, optionally restricted to the videos that exist on disk.

    max_videos keeps that many videos per split (random but reproducible, seed 42), for quick runs.
    """
    splits = {}
    for name in ("train", "val", "test"):
        df = load_split(name)
        if skip_missing:
            n_before = len(df)
            df = available_videos(df, frames_dir)
            print(f"{name}: {len(df)} of {n_before} videos have frames in {frames_dir}")
        if max_videos is not None:
            df = df.sample(frac=1.0, random_state=config.SEED).head(max_videos).reset_index(drop=True)
        splits[name] = df
    return splits


def make_train_loader(train_df: pd.DataFrame, frames_dir: Path, task: str, frames_per_video: int,
                      augment: bool, batch_size: int, num_workers: int, use_sampler: bool = False) -> DataLoader:
    """One epoch = `frames_per_video` random frames per training video.

    FrameDataset(train=True) draws a NEW random frame each time an item is read, so reading every
    video k times gives k different frames per video per epoch.
        Default: the dataset repeated k times, shuffled.
        use_sampler (multiclass, --balance sampler): k * n_videos draws where every CLASS is equally
            likely, so rare classes are seen as often as Normal (their videos are repeated).
    """
    ds = FrameDataset(train_df, task=task, train=True, frames_dir=frames_dir)
    if not augment:  # ablation: same random frames, but only resize + normalise
        ds.transform = build_frame_transform(train=False)
    if use_sampler:
        sampler = make_weighted_sampler(train_df, task)
        sampler.num_samples = frames_per_video * len(ds)   # k draws per video on average
        return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers)
    return DataLoader(ConcatDataset([ds] * frames_per_video), batch_size=batch_size, shuffle=True,
                      num_workers=num_workers)


class FramePaths(Dataset):
    """Every frame of one video, as normalised tensors (eval transform), for scoring all its frames."""

    def __init__(self, paths: list[Path]) -> None:
        self.paths = paths
        self.transform = build_frame_transform(train=False)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.transform(_open_rgb(self.paths[idx]))


# ---------------------------------------------------------------- loss and optimiser

def make_criterion(task: str, train_df: pd.DataFrame, balance: str, device: torch.device) -> nn.Module:
    """The loss, with the class-imbalance correction computed on the TRAIN split only.

    binary: BCEWithLogitsLoss(pos_weight = n_normal / n_crime).
    multiclass + "weights": CrossEntropyLoss(weight = balanced class weights).
    multiclass + "sampler": plain CrossEntropyLoss (the sampler already balances the classes;
        doing both would over-correct towards the rare classes).
    """
    weights = make_class_weights(train_df, task).to(device)
    if task == "binary":
        return nn.BCEWithLogitsLoss(pos_weight=weights[0])
    return nn.CrossEntropyLoss(weight=weights if balance == "weights" else None)


def make_optimizer(model: FrameCNN, stage: int, lr_head: float, lr_backbone: float,
                   weight_decay: float) -> torch.optim.Optimizer:
    """AdamW for stage 1 (head only) or stage 2 (head + last backbone block, lower lr for the backbone).

    AdamW = Adam with weight decay applied directly to the weights (Loshchilov & Hutter, ICLR 2019),
    which regularises better than adding an L2 term to the loss when using Adam.
    """
    groups = [{"params": model.head_parameters(), "lr": lr_head}]
    if stage == 2:
        backbone = [p for p in model.backbone_parameters() if p.requires_grad]
        groups.append({"params": backbone, "lr": lr_backbone})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def frame_logits(model: FrameCNN, x: torch.Tensor) -> torch.Tensor:
    """Logits of a batch of frames (B, 3, H, W): shape (B,) for binary, (B, 14) for multiclass."""
    out = model(x)
    return out[:, 0] if model.n_outputs == 1 else out


def frame_probs(model: FrameCNN, x: torch.Tensor) -> torch.Tensor:
    """Probabilities of a batch of frames: crime probability (B,) or class probabilities (B, 14)."""
    logits = frame_logits(model, x)
    return torch.sigmoid(logits) if model.n_outputs == 1 else torch.softmax(logits, dim=1)


# ---------------------------------------------------------------- one epoch

def train_one_epoch(model: FrameCNN, loader: DataLoader, criterion: nn.Module,
                    optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    """Train for one pass over `loader` and return the mean training loss per frame."""
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss = criterion(frame_logits(model, x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / max(n, 1)


def macro_f1(y_true: list[int], y_pred: list[int]) -> float:
    """Macro-F1 over the classes present in y_true (each class counts the same, whatever its size)."""
    return float(f1_score(y_true, y_pred, labels=sorted(set(y_true)), average="macro", zero_division=0))


@torch.no_grad()
def validate(model: FrameCNN, loader: DataLoader, criterion: nn.Module,
             device: torch.device) -> tuple[float, float | None]:
    """Score 16 evenly spaced frames of every validation video.

    Video score = mean of the 16 frame probabilities (crime probability, or the 14 class probabilities).

    Returns:
        (val loss per frame, val metric). Binary: video AUC, or None if the videos are all of one
        class (only possible in tiny quick runs). Multiclass: macro-F1 of the video classes.
    """
    model.eval()
    multiclass = model.n_outputs > 1
    total, n, video_probs, labels = 0.0, 0, [], []
    for x, y in loader:                                   # x: (B, 16, 3, H, W), y: (B,)
        b, k = x.shape[:2]
        logits = frame_logits(model, x.flatten(0, 1).to(device))
        y = y.to(device)
        frame_y = y.repeat_interleave(k)                  # every frame gets its video's label
        total += criterion(logits, frame_y).item() * b * k
        n += b * k
        probs = torch.softmax(logits, dim=1) if multiclass else torch.sigmoid(logits)
        video_probs.append(probs.view(b, k, -1).mean(dim=1).cpu())
        labels += y.cpu().tolist()
    video_probs = torch.cat(video_probs).numpy()
    if multiclass:
        return total / max(n, 1), macro_f1([int(v) for v in labels], video_probs.argmax(axis=1).tolist())
    auc = float(roc_auc_score(labels, video_probs[:, 0])) if len(set(labels)) == 2 else None
    return total / max(n, 1), auc


# ---------------------------------------------------------------- full-video scoring (after training)

@torch.no_grad()
def score_frames(model: FrameCNN, paths: list[Path], device: torch.device, batch_size: int,
                 num_workers: int = 0) -> np.ndarray:
    """Probabilities of every frame in `paths`: shape (n_frames,) binary, (n_frames, 14) multiclass.

    Frames are streamed in batches, so a long video never has to fit in memory at once.
    """
    model.eval()
    loader = DataLoader(FramePaths(paths), batch_size=batch_size, num_workers=num_workers)
    return torch.cat([frame_probs(model, x.to(device)).cpu() for x in loader]).numpy()


def to_segments(frame_probs: np.ndarray, seg_len: int = config.SEGMENT_LEN) -> np.ndarray:
    """Cut frame probabilities into segments: (n_frames, ...) -> (n_segments, seg_len, ...).

    The last segment is padded by repeating the last frame (the project's rule for short videos),
    which gives the same result as repeating the last frame before scoring.
    """
    n_segments = int(np.ceil(len(frame_probs) / seg_len))
    pad = n_segments * seg_len - len(frame_probs)
    padded = np.concatenate([frame_probs, np.repeat(frame_probs[-1:], pad, axis=0)])
    return padded.reshape(n_segments, seg_len, *frame_probs.shape[1:])


def crime_probs(segments: np.ndarray) -> np.ndarray:
    """Crime probability of every frame, shape (n_segments, 16).

    Binary segments already hold it; for multiclass it is 1 - P(Normal) (Normal is class 0),
    the same rule CNNScorer uses, so the app can run the 14-class model too.
    """
    return segments if segments.ndim == 2 else 1.0 - segments[..., 0]


def segment_rows(video_id: str, segments: np.ndarray, n_frames: int, fps: int = config.FPS) -> pd.DataFrame:
    """Rows of segment_scores.csv for one video: segment score = mean crime probability of its 16 frames.

    Segment i covers [16 i / fps, 16 (i + 1) / fps) seconds; the last one ends at the last real frame.
    """
    crime = crime_probs(segments)
    seg_len = crime.shape[1]
    idx = np.arange(len(crime))
    return pd.DataFrame({"video_id": video_id, "segment_idx": idx, "start_sec": idx * seg_len / fps,
                         "end_sec": np.minimum((idx + 1) * seg_len, n_frames) / fps,
                         "score": crime.mean(axis=1)})


def score_split(model: FrameCNN, df: pd.DataFrame, frames_dir: Path, device: torch.device, batch_size: int,
                num_workers: int = 0) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Score every frame of every video of a split.

    Returns:
        ({video_id: frame probabilities padded into segments, (n_segments, 16) or (n_segments, 16, 14)},
         segment_scores rows of all videos).
    """
    segments, rows = {}, []
    for i, video_id in enumerate(df["video_id"], start=1):
        paths = list_frames(frames_dir, video_id)
        segments[video_id] = to_segments(score_frames(model, paths, device, batch_size, num_workers))
        rows.append(segment_rows(video_id, segments[video_id], len(paths)))
        if i % 50 == 0 or i == len(df):
            print(f"  scored {i}/{len(df)} videos")
    return segments, pd.concat(rows, ignore_index=True)


def video_scores(segments: dict[str, np.ndarray], video_ids: list[str], method: str) -> np.ndarray:
    """One crime score per video: its (padded) frame crime probabilities aggregated with `method`,
    exactly as CNNScorer.predict_video does."""
    return np.array([aggregate_frame_scores(crime_probs(segments[v]), method) for v in video_ids])


def video_class_probs(segments: dict[str, np.ndarray], video_ids: list[str]) -> np.ndarray:
    """Multiclass: class probabilities of each video = mean over all its (padded) frames, shape (n_videos, 14)."""
    return np.stack([segments[v].reshape(-1, N_CLASSES).mean(axis=0) for v in video_ids])


def choose_aggregation(segments: dict[str, np.ndarray], val_df: pd.DataFrame) -> tuple[str, dict[str, float]]:
    """Pick mean / max / top3_mean by VALIDATION AUC (ties: the first in AGGREGATIONS, i.e. mean)."""
    y = val_df["label"].to_numpy()
    aucs = {m: float(roc_auc_score(y, video_scores(segments, val_df["video_id"].tolist(), m)))
            for m in AGGREGATIONS}
    return max(AGGREGATIONS, key=lambda m: aucs[m]), aucs


def prediction_rows(df: pd.DataFrame, scores: np.ndarray, threshold: float) -> pd.DataFrame:
    """Rows of predictions.csv: video_id, split, label, class_name, score, pred (= score >= threshold)."""
    out = df[["video_id", "split", "label", "class_name"]].copy()
    out["score"] = scores
    out["pred"] = (scores >= threshold).astype(int)
    return out


def class_prediction_rows(df: pd.DataFrame, class_probs: np.ndarray) -> pd.DataFrame:
    """Rows of class_predictions.csv: true and predicted class of each video, and the model's confidence."""
    pred_idx = class_probs.argmax(axis=1)
    out = df[["video_id", "split", "class_name"]].copy()
    out["pred_class"] = [config.CLASS_NAMES[i] for i in pred_idx]
    out["confidence"] = class_probs.max(axis=1)
    out["correct"] = (out["class_name"] == out["pred_class"]).astype(int)
    return out


# ---------------------------------------------------------------- training

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options. The defaults are the hyperparameters of the main runs."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    p.add_argument("--arch", choices=ARCHS, default="resnet18")
    p.add_argument("--balance", choices=[*BALANCES, "compare"], default="compare",
                   help="multiclass only: class weights in the loss, a balanced sampler, or train both "
                        "and keep the better one on validation")
    p.add_argument("--epochs", type=int, default=15, help="total epochs (stage 1 + stage 2)")
    p.add_argument("--head-epochs", type=int, default=3, help="stage 1 epochs with the backbone frozen")
    p.add_argument("--freeze-only", action="store_true", help="ablation: never unfreeze the backbone")
    p.add_argument("--no-augment", action="store_true", help="ablation: no training augmentation")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--frames-per-video", type=int, default=4, help="random training frames per video per epoch")
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--lr-backbone", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--patience", type=int, default=4, help="early stopping: epochs without a better val metric")
    p.add_argument("--threshold-rule", default="max_f1", help='"max_f1" or "min_recall=0.9"')
    p.add_argument("--max-videos", type=int, default=None, help="videos per split, for quick runs")
    p.add_argument("--skip-missing", action="store_true",
                   help="drop videos without frames (needed with the dev subset)")
    p.add_argument("--no-test", action="store_true", help="stop after validation (ablations: never touch test)")
    p.add_argument("--model-name", default=None, help="default: cnn_<arch>_<task> (+ ablation suffixes)")
    p.add_argument("--device", default="auto", help="auto (cuda -> mps -> cpu), cuda, mps or cpu")
    p.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (8 on the cluster)")
    p.add_argument("--no-pretrained", action="store_true", help=argparse.SUPPRESS)  # tests only: no download
    return p.parse_args(argv)


def is_dev_run(args: argparse.Namespace) -> bool:
    """A quick run on part of the data: its numbers are not real results."""
    return args.max_videos is not None or args.skip_missing


def model_name_of(args: argparse.Namespace) -> str:
    """cnn_<arch>_<task>, plus _frozen / _noaug for ablations and _dev for quick runs."""
    name = args.model_name or (f"cnn_{args.arch}_{args.task}"
                               + "_frozen" * args.freeze_only + "_noaug" * args.no_augment)
    return name + "_dev" if is_dev_run(args) else name


def train(args: argparse.Namespace, splits: dict[str, pd.DataFrame], frames_dir: Path, device: torch.device,
          balance: str = "weights") -> tuple[FrameCNN, pd.DataFrame, int, float]:
    """Two-stage training with early stopping on the validation metric (val_metric_of(args.task)).

    Args:
        balance: multiclass only, "weights" or "sampler" (see make_criterion and make_train_loader).

    Returns:
        (model with the best epoch's weights, history with one row per epoch, best epoch, best val metric).
    """
    set_seed(config.SEED)            # each candidate starts from the same seed
    model = FrameCNN(args.arch, n_outputs=n_outputs_of(args.task), dropout=args.dropout,
                     pretrained=not args.no_pretrained).to(device)
    criterion = make_criterion(args.task, splits["train"], balance, device)
    train_loader = make_train_loader(splits["train"], frames_dir, args.task, args.frames_per_video,
                                     not args.no_augment, args.batch_size, args.num_workers,
                                     use_sampler=args.task == "multiclass" and balance == "sampler")
    val_loader = DataLoader(FrameDataset(splits["val"], task=args.task, train=False, frames_dir=frames_dir),
                            batch_size=max(1, args.batch_size // 16), num_workers=args.num_workers)
    metric = val_metric_of(args.task)

    model.freeze_backbone()
    optimizer = make_optimizer(model, 1, args.lr_head, args.lr_backbone, args.weight_decay)
    scheduler = None
    best_score, best_epoch, best_state, history = -np.inf, 0, None, []

    for epoch in range(1, args.epochs + 1):
        if epoch == args.head_epochs + 1 and not args.freeze_only:   # start of stage 2
            model.unfreeze_last_block()
            optimizer = make_optimizer(model, 2, args.lr_head, args.lr_backbone, args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs - args.head_epochs)
        stage = 1 if scheduler is None else 2

        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_score = validate(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step()
        history.append({"epoch": epoch, "stage": stage, "train_loss": train_loss, "val_loss": val_loss,
                        f"val_{metric}": val_score, "seconds": round(time.time() - t0, 1)})
        score_txt = "n/a" if val_score is None else f"{val_score:.4f}"
        print(f"epoch {epoch:2d} (stage {stage})  train_loss {train_loss:.4f}  val_loss {val_loss:.4f}  "
              f"val_{metric} {score_txt}  {history[-1]['seconds']}s")

        score = val_score if val_score is not None else -val_loss   # tiny one-class val: fall back to loss
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        elif epoch - best_epoch >= args.patience:
            print(f"early stopping: no better val {metric} since epoch {best_epoch}")
            break

    model.load_state_dict(best_state)
    return model, pd.DataFrame(history), best_epoch, float(best_score)


def train_with_balance(args: argparse.Namespace, splits: dict[str, pd.DataFrame], frames_dir: Path,
                       device: torch.device, folder: Path) -> tuple[FrameCNN, pd.DataFrame, int, str, dict]:
    """Train once (binary, or one --balance), or train both balancing strategies and keep the better one.

    With --balance compare (multiclass), both candidates are compared on VALIDATION macro-F1 only, and
    each history is saved as history_<balance>.csv. The test split is never used to choose.

    Returns:
        (model, history, best epoch, balance used, {balance: best val macro-F1} of the candidates).
    """
    if args.task == "binary":
        model, history, best_epoch, _ = train(args, splits, frames_dir, device)
        return model, history, best_epoch, "pos_weight", {}
    candidates = list(BALANCES) if args.balance == "compare" else [args.balance]
    runs, scores = {}, {}
    for balance in candidates:
        print(f"--- training with balance = {balance}")
        model, history, best_epoch, score = train(args, splits, frames_dir, device, balance)
        runs[balance], scores[balance] = (model, history, best_epoch), score
        if len(candidates) > 1:
            history.to_csv(folder / f"history_{balance}.csv", index=False)
    chosen = max(candidates, key=lambda b: scores[b])          # ties: the first, "weights"
    if len(candidates) > 1:
        print(f"balance chosen on validation: {chosen} (val macro-F1 {scores})")
    model, history, best_epoch = runs[chosen]
    return model, history, best_epoch, chosen, scores


def write_json(path: Path, obj: dict[str, Any]) -> None:
    """Write a small JSON file (Paths and numpy numbers become strings / numbers)."""
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


def main(argv: list[str] | None = None) -> Path:
    """Train, make every choice on validation, evaluate once on test, save everything.

    Returns:
        The results folder of this run.
    """
    args = parse_args(argv)
    set_seed(config.SEED)
    device = get_device() if args.device == "auto" else torch.device(args.device)
    frames_dir = config.FRAMES_DIR
    multiclass = args.task == "multiclass"
    name = model_name_of(args)
    results_dir = config.RESULTS_DIR / "_dev" if is_dev_run(args) else config.RESULTS_DIR
    figures_dir = config.FIGURES_DIR / "_dev" if is_dev_run(args) else config.FIGURES_DIR
    folder = results_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    print(f"model {name} on {device}; results -> {folder}")

    splits = load_splits(frames_dir, args.max_videos, args.skip_missing)
    model, history, best_epoch, balance, balance_scores = train_with_balance(args, splits, frames_dir, device,
                                                                             folder)
    history.to_csv(folder / "history.csv", index=False)
    metric_col = f"val_{val_metric_of(args.task)}"
    if history[metric_col].notna().any():
        viz.plot_learning_curves(history[["epoch", "train_loss", "val_loss", metric_col]],
                                 title=f"{name}: learning curves", name=f"{name}_learning_curves",
                                 out_dir=figures_dir)

    # Validation only: aggregation, decision threshold (and for multiclass, the val macro-F1).
    print("scoring every frame of the validation videos")
    val_df = splits["val"]
    val_ids = val_df["video_id"].tolist()
    val_segments, _ = score_split(model, val_df, frames_dir, device, 4 * args.batch_size, args.num_workers)
    if multiclass:   # the class probabilities are averaged over frames, so the crime score is too
        method, val_aucs = "mean", {}
    else:
        method, val_aucs = choose_aggregation(val_segments, val_df)
    val_scores = video_scores(val_segments, val_ids, method)
    threshold = metrics.choose_threshold(val_df["label"], val_scores, args.threshold_rule)
    val_summary: dict[str, Any] = {"val_auc": float(roc_auc_score(val_df["label"], val_scores)),
                                   "aggregation": method, "threshold": threshold,
                                   "threshold_rule": args.threshold_rule, "best_epoch": best_epoch}
    if val_aucs:
        val_summary["val_auc_by_aggregation"] = val_aucs
    if multiclass:
        val_class_probs = video_class_probs(val_segments, val_ids)
        val_summary["val_macro_f1"] = macro_f1(task_labels(val_df, "multiclass").tolist(),
                                               val_class_probs.argmax(axis=1).tolist())
        val_summary.update(balance=balance, val_macro_f1_by_balance=balance_scores)
    print("validation:", json.dumps(val_summary, default=str))

    hyperparams = {**vars(args), "model_name": name, "best_epoch": best_epoch, "aggregation": method,
                   "balance": balance, "optimizer": "AdamW",
                   "loss": "BCEWithLogitsLoss(pos_weight)" if not multiclass else
                           ("CrossEntropyLoss(class weights)" if balance == "weights" else
                            "CrossEntropyLoss + WeightedRandomSampler"),
                   "scheduler": "constant lr in stage 1, cosine over stage 2", "seed": config.SEED,
                   "device": str(device), "weights": f"torchvision {args.arch} IMAGENET1K_V1"}
    if not multiclass:
        hyperparams["pos_weight"] = float(make_class_weights(splits["train"], "binary")[0])
    CNNScorer(model, device, method).save(config.CHECKPOINTS_DIR / f"{name}.pt")

    if args.no_test:
        write_json(folder / "val_summary.json", val_summary)
        write_json(folder / "config.json", hyperparams)
        print("--no-test: stopped after validation, test untouched. Results in", folder)
        return folder

    # The ONE test evaluation.
    print("scoring every frame of the test videos")
    test_df = splits["test"]
    test_ids = test_df["video_id"].tolist()
    test_segments, test_segment_rows = score_split(model, test_df, frames_dir, device,
                                                   4 * args.batch_size, args.num_workers)
    test_scores = video_scores(test_segments, test_ids, method)
    results: dict[str, Any] = metrics.evaluate_binary(test_df["label"], test_scores, threshold)
    try:
        results["test_auc_ci95"] = metrics.bootstrap_auc_ci(test_df["label"], test_scores)
    except ValueError:      # only in tiny quick runs where test has one class
        results["test_auc_ci95"] = None
    try:
        results["frame_auc"] = metrics.frame_level_auc(test_segment_rows, load_temporal_annotations())
    except ValueError as err:
        print("frame-level AUC not computed:", err)
        results["frame_auc"] = None
    results.update({k: v for k, v in val_summary.items() if k != "threshold"}, dev_run=is_dev_run(args))

    if multiclass:
        test_class_probs = video_class_probs(test_segments, test_ids)
        y_true = task_labels(test_df, "multiclass")
        y_pred = test_class_probs.argmax(axis=1)
        multi = metrics.evaluate_multiclass(y_true, y_pred)
        results.update(macro_f1=multi["macro_f1"], class_accuracy=multi["accuracy"], per_class=multi["per_class"])
        pd.concat([class_prediction_rows(val_df, val_class_probs), class_prediction_rows(test_df, test_class_probs)],
                  ignore_index=True).to_csv(folder / "class_predictions.csv", index=False)
        viz.plot_confusion_matrix(y_true, y_pred, config.CLASS_NAMES, title=f"{name}: test confusion matrix",
                                  name=f"{name}_confusion_matrix", out_dir=figures_dir)

    predictions = pd.concat([prediction_rows(val_df, val_scores, threshold),
                             prediction_rows(test_df, test_scores, threshold)], ignore_index=True)
    metrics.save_results(name, predictions, results, hyperparams, segment_scores=test_segment_rows,
                         results_dir=results_dir)
    keys = ["roc_auc", "f1", "recall", "frame_auc", "test_auc_ci95"] + ["macro_f1", "class_accuracy"] * multiclass
    print(json.dumps({k: results[k] for k in keys}, indent=2, default=str))
    print("Results in", folder)
    return folder


if __name__ == "__main__":
    main()
