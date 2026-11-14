"""Train the frame-level CNN (crimewatch.models.cnn) for binary crime detection, then evaluate it once on test.

    python -m crimewatch.train_cnn --task binary --arch resnet18 --epochs 15
    python -m crimewatch.train_cnn --max-videos 40 --epochs 2 --skip-missing     # quick laptop run

What one run does:
    1. Stage 1 (--head-epochs): backbone frozen, only the new head learns (AdamW, lr --lr-head).
    2. Stage 2 (the remaining epochs): the last backbone block is unfrozen too. AdamW with two
       learning rates (head --lr-head, last block --lr-backbone) and a cosine decay to 0.
       Loss: BCEWithLogitsLoss with pos_weight = n_normal / n_crime of the TRAIN split.
       Each epoch: train on random frames (--frames-per-video per video, augmented), then score
       16 evenly spaced frames of every validation video. Early stopping on validation video AUC.
    3. The best epoch's weights are reloaded and EVERY frame of the val and test videos is scored.
       On validation only: choose how frame scores become a video score (mean / max / top-3 mean)
       and the decision threshold. Then ONE test evaluation, saved with metrics.save_results.

Outputs (model name e.g. "cnn_resnet18_binary"):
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
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from crimewatch import config, metrics, viz
from crimewatch.datasets import FrameDataset, _open_rgb, build_frame_transform, list_frames, load_split
from crimewatch.eda import load_temporal_annotations
from crimewatch.models.cnn import AGGREGATIONS, ARCHS, CNNScorer, FrameCNN, aggregate_frame_scores
from crimewatch.utils import get_device, set_seed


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


def make_train_loader(train_df: pd.DataFrame, frames_dir: Path, frames_per_video: int, augment: bool,
                      batch_size: int, num_workers: int) -> DataLoader:
    """One epoch = `frames_per_video` random frames of every training video, shuffled.

    FrameDataset(train=True) draws a NEW random frame each time an item is read, so repeating the
    dataset k times gives k different frames per video per epoch.
    """
    ds = FrameDataset(train_df, task="binary", train=True, frames_dir=frames_dir)
    if not augment:  # ablation: same random frames, but only resize + normalise
        ds.transform = build_frame_transform(train=False)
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


# ---------------------------------------------------------------- optimiser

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
    """Logits of a batch of frames (B, 3, H, W) -> (B,)."""
    return model(x)[:, 0]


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


@torch.no_grad()
def validate(model: FrameCNN, loader: DataLoader, criterion: nn.Module,
             device: torch.device) -> tuple[float, float | None]:
    """Score 16 evenly spaced frames of every validation video.

    Returns:
        (val loss per frame, val video AUC with the mean of the 16 frame probabilities). The AUC is
        None if the validation videos are all of one class (only possible in tiny quick runs).
    """
    model.eval()
    total, n, video_scores, labels = 0.0, 0, [], []
    for x, y in loader:                                   # x: (B, 16, 3, H, W), y: (B,)
        b, k = x.shape[:2]
        logits = frame_logits(model, x.flatten(0, 1).to(device)).view(b, k)
        y = y.to(device)
        total += criterion(logits, y[:, None].expand(b, k)).item() * b * k
        n += b * k
        video_scores += torch.sigmoid(logits).mean(dim=1).cpu().tolist()
        labels += y.cpu().tolist()
    auc = float(roc_auc_score(labels, video_scores)) if len(set(labels)) == 2 else None
    return total / max(n, 1), auc


# ---------------------------------------------------------------- full-video scoring (after training)

@torch.no_grad()
def score_frames(model: FrameCNN, paths: list[Path], device: torch.device, batch_size: int,
                 num_workers: int = 0) -> np.ndarray:
    """Crime probability of every frame in `paths`, shape (n_frames,).

    Frames are streamed in batches, so a long video never has to fit in memory at once.
    """
    model.eval()
    loader = DataLoader(FramePaths(paths), batch_size=batch_size, num_workers=num_workers)
    return torch.cat([torch.sigmoid(frame_logits(model, x.to(device))).cpu() for x in loader]).numpy()


def to_segments(frame_probs: np.ndarray, seg_len: int = config.SEGMENT_LEN) -> np.ndarray:
    """Cut frame probabilities into segments of seg_len, shape (n_segments, seg_len).

    The last segment is padded by repeating the last frame (the project's rule for short videos),
    which gives the same result as repeating the last frame before scoring.
    """
    n_segments = int(np.ceil(len(frame_probs) / seg_len))
    pad = n_segments * seg_len - len(frame_probs)
    return np.r_[frame_probs, np.repeat(frame_probs[-1:], pad)].reshape(n_segments, seg_len)


def segment_rows(video_id: str, segments: np.ndarray, n_frames: int, fps: int = config.FPS) -> pd.DataFrame:
    """Rows of segment_scores.csv for one video: segment score = mean of its 16 frame probabilities.

    Segment i covers [16 i / fps, 16 (i + 1) / fps) seconds; the last one ends at the last real frame.
    """
    seg_len = segments.shape[1]
    idx = np.arange(len(segments))
    return pd.DataFrame({"video_id": video_id, "segment_idx": idx, "start_sec": idx * seg_len / fps,
                         "end_sec": np.minimum((idx + 1) * seg_len, n_frames) / fps,
                         "score": segments.mean(axis=1)})


def score_split(model: FrameCNN, df: pd.DataFrame, frames_dir: Path, device: torch.device, batch_size: int,
                num_workers: int = 0) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Score every frame of every video of a split.

    Returns:
        ({video_id: frame probabilities padded into segments, shape (n_segments, 16)},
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
    """One score per video: its (padded) frame probabilities aggregated with `method`, as CNNScorer does."""
    return np.array([aggregate_frame_scores(segments[v], method) for v in video_ids])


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


# ---------------------------------------------------------------- training

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options. The defaults are the hyperparameters of the main run."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["binary"], default="binary",
                   help="binary only for now; the 14-class task is a separate extension")
    p.add_argument("--arch", choices=ARCHS, default="resnet18")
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
    p.add_argument("--patience", type=int, default=4, help="early stopping: epochs without a better val AUC")
    p.add_argument("--threshold-rule", default="max_f1", help='"max_f1" or "min_recall=0.9"')
    p.add_argument("--max-videos", type=int, default=None, help="videos per split, for quick runs")
    p.add_argument("--skip-missing", action="store_true",
                   help="drop videos without frames (needed with the dev subset)")
    p.add_argument("--no-test", action="store_true", help="stop after validation (ablations: never touch test)")
    p.add_argument("--model-name", default=None, help="default: cnn_<arch>_binary (+ ablation suffixes)")
    p.add_argument("--device", default="auto", help="auto (cuda -> mps -> cpu), cuda, mps or cpu")
    p.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (8 on the cluster)")
    p.add_argument("--no-pretrained", action="store_true", help=argparse.SUPPRESS)  # tests only: no download
    return p.parse_args(argv)


def is_dev_run(args: argparse.Namespace) -> bool:
    """A quick run on part of the data: its numbers are not real results."""
    return args.max_videos is not None or args.skip_missing


def model_name_of(args: argparse.Namespace) -> str:
    """cnn_<arch>_binary, plus _frozen / _noaug for ablations and _dev for quick runs."""
    name = args.model_name or (f"cnn_{args.arch}_{args.task}"
                               + "_frozen" * args.freeze_only + "_noaug" * args.no_augment)
    return name + "_dev" if is_dev_run(args) else name


def train(args: argparse.Namespace, splits: dict[str, pd.DataFrame], frames_dir: Path,
          device: torch.device) -> tuple[FrameCNN, pd.DataFrame, int, float]:
    """Two-stage training with early stopping on validation AUC.

    Returns:
        (model with the best epoch's weights, history with one row per epoch, best epoch, pos_weight).
    """
    model = FrameCNN(args.arch, n_outputs=1, dropout=args.dropout, pretrained=not args.no_pretrained).to(device)
    labels = splits["train"]["label"]
    pos_weight = float((labels == 0).sum() / max((labels == 1).sum(), 1))   # train split only
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    train_loader = make_train_loader(splits["train"], frames_dir, args.frames_per_video,
                                     not args.no_augment, args.batch_size, args.num_workers)
    val_loader = DataLoader(FrameDataset(splits["val"], task="binary", train=False, frames_dir=frames_dir),
                            batch_size=max(1, args.batch_size // 16), num_workers=args.num_workers)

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
        val_loss, val_auc = validate(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step()
        history.append({"epoch": epoch, "stage": stage, "train_loss": train_loss, "val_loss": val_loss,
                        "val_auc": val_auc, "seconds": round(time.time() - t0, 1)})
        auc_txt = "n/a" if val_auc is None else f"{val_auc:.4f}"
        print(f"epoch {epoch:2d} (stage {stage})  train_loss {train_loss:.4f}  val_loss {val_loss:.4f}  "
              f"val_auc {auc_txt}  {history[-1]['seconds']}s")

        score = val_auc if val_auc is not None else -val_loss   # tiny one-class val: fall back to loss
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        elif epoch - best_epoch >= args.patience:
            print(f"early stopping: no better val AUC since epoch {best_epoch}")
            break

    model.load_state_dict(best_state)
    return model, pd.DataFrame(history), best_epoch, pos_weight


def write_json(path: Path, obj: dict[str, Any]) -> None:
    """Write a small JSON file (Paths and numpy numbers become strings / numbers)."""
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


def main(argv: list[str] | None = None) -> Path:
    """Train, choose aggregation and threshold on validation, evaluate once on test, save everything.

    Returns:
        The results folder of this run.
    """
    args = parse_args(argv)
    set_seed(config.SEED)
    device = get_device() if args.device == "auto" else torch.device(args.device)
    frames_dir = config.FRAMES_DIR
    name = model_name_of(args)
    results_dir = config.RESULTS_DIR / "_dev" if is_dev_run(args) else config.RESULTS_DIR
    figures_dir = config.FIGURES_DIR / "_dev" if is_dev_run(args) else config.FIGURES_DIR
    folder = results_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    print(f"model {name} on {device}; results -> {folder}")

    splits = load_splits(frames_dir, args.max_videos, args.skip_missing)
    model, history, best_epoch, pos_weight = train(args, splits, frames_dir, device)
    history.to_csv(folder / "history.csv", index=False)
    if history["val_auc"].notna().any():
        viz.plot_learning_curves(history[["epoch", "train_loss", "val_loss", "val_auc"]],
                                 title=f"{name}: learning curves", name=f"{name}_learning_curves",
                                 out_dir=figures_dir)

    # Validation only: how frame scores become a video score, and the decision threshold.
    print("scoring every frame of the validation videos")
    val_df = splits["val"]
    val_segments, _ = score_split(model, val_df, frames_dir, device, 4 * args.batch_size, args.num_workers)
    method, val_aucs = choose_aggregation(val_segments, val_df)
    val_scores = video_scores(val_segments, val_df["video_id"].tolist(), method)
    threshold = metrics.choose_threshold(val_df["label"], val_scores, args.threshold_rule)
    print(f"aggregation {method} (val AUC by method {val_aucs}); threshold {threshold:.4f} ({args.threshold_rule})")

    hyperparams = {**vars(args), "model_name": name, "best_epoch": best_epoch, "aggregation": method,
                   "pos_weight": pos_weight, "loss": "BCEWithLogitsLoss(pos_weight)", "optimizer": "AdamW",
                   "scheduler": "constant lr in stage 1, cosine over stage 2", "seed": config.SEED,
                   "device": str(device), "weights": f"torchvision {args.arch} IMAGENET1K_V1"}
    CNNScorer(model, device, method).save(config.CHECKPOINTS_DIR / f"{name}.pt")

    if args.no_test:
        write_json(folder / "val_summary.json", {"val_auc": val_aucs[method], "val_auc_by_aggregation": val_aucs,
                                                 "aggregation": method, "threshold": threshold,
                                                 "threshold_rule": args.threshold_rule, "best_epoch": best_epoch})
        write_json(folder / "config.json", hyperparams)
        print("--no-test: stopped after validation, test untouched. Results in", folder)
        return folder

    # The ONE test evaluation.
    print("scoring every frame of the test videos")
    test_df = splits["test"]
    test_segments, test_segment_rows = score_split(model, test_df, frames_dir, device,
                                                   4 * args.batch_size, args.num_workers)
    test_scores = video_scores(test_segments, test_df["video_id"].tolist(), method)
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
    results.update(val_auc=val_aucs[method], val_auc_by_aggregation=val_aucs, aggregation=method,
                   threshold_rule=args.threshold_rule, best_epoch=best_epoch, dev_run=is_dev_run(args))

    predictions = pd.concat([prediction_rows(val_df, val_scores, threshold),
                             prediction_rows(test_df, test_scores, threshold)], ignore_index=True)
    metrics.save_results(name, predictions, results, hyperparams, segment_scores=test_segment_rows,
                         results_dir=results_dir)
    print(json.dumps({k: results[k] for k in ("roc_auc", "pr_auc", "f1", "recall", "precision",
                                              "frame_auc", "test_auc_ci95")}, indent=2, default=str))
    print("Results in", folder)
    return folder


if __name__ == "__main__":
    main()
