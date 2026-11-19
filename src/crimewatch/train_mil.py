"""Training script for the MIL model.

    python -m crimewatch.train_mil                          # I3D features -> results/mil_i3d/
    python -m crimewatch.train_mil --features resnet18      # ResNet-18 features -> results/mil_resnet18/
    python -m crimewatch.train_mil --max-videos 40 --epochs 5   # quick laptop check

Steps:
    1. Every video becomes a bag of 32 segments (crimewatch.features.resample_segments).
    2. Each step draws `batch_size` crime bags and `batch_size` normal bags at random, and minimises the
       MIL ranking loss (crimewatch.models.mil) with Adagrad, as in Sultani et al. (2018).
    3. After every epoch: video AUC on VALIDATION (video score = max over segments). Training stops
       when it has not improved for `patience` epochs, and the best epoch's weights are kept.
    4. Threshold: max_f1 on validation. Then the ONE test evaluation, frame-level AUC included.
    5. save_results(...) + history.csv + results/checkpoints/<model_name>.pt.

Features (both cached, no GPU needed; a full run takes minutes on a laptop CPU):
    i3d       data/features/i3d_mean/{train,test}/<video_id>_i3d.npy, 2048-d (crimewatch.features.load_i3d).
              Public features of Tian et al. (2021), RTFM; see data/README.md "I3D features".
    resnet18  data/features/resnet18/<video_id>.npy, 512-d per frame at 2 fps (crimewatch.features).

Segment timings, for segment_scores.csv and frame-level AUC:
    i3d test    row i of the file = 16 frames at the original 30 fps, so segment k of 32 covers the
                snippets edges[k]..edges[k+1] -> seconds x 16 / 30.
    i3d val     the official train files are already 32 averaged parts with no snippet count, so their
                timings are unknown: val segments are scored but not written to segment_scores.csv.
    resnet18    row i = frame i at 2 fps, so segment k covers frames edges[k]..edges[k+1] -> seconds / 2.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from crimewatch import config, metrics
from crimewatch.features import I3D_DIM, load_i3d, resample_segments
from crimewatch.models.mil import DROPOUT, LAMBDA_SMOOTH, LAMBDA_SPARSE, RESNET18_DIM, MILNet, MILScorer, mil_ranking_loss
from crimewatch.utils import get_device, set_seed

N_SEGMENTS: int = 32
I3D_SNIPPET_SEC: float = 16 / 30   # one I3D snippet = 16 frames at the original 30 fps (dataset ReadMe)
FEATURE_DIRS: dict[str, Path] = {"i3d": config.I3D_MEAN_DIR, "resnet18": config.FEATURES_DIR / "resnet18"}
FEATURE_DIMS: dict[str, int] = {"i3d": I3D_DIM, "resnet18": RESNET18_DIM}


@dataclass
class TrainConfig:
    """Every hyperparameter of a run; saved as config.json.

    Defaults follow Sultani et al. (2018) where they apply (32 segments, 30 + 30 bags per batch,
    Adagrad at learning rate 0.001, dropout 0.6, lambda 8e-5). Epochs and patience are ours: the paper
    trains for a fixed number of iterations, we stop on validation AUC instead.
    """

    features: str = "i3d"
    model_name: str = ""
    n_segments: int = N_SEGMENTS
    batch_size: int = 30          # crime bags per step (+ the same number of normal bags)
    lr: float = 0.001
    epochs: int = 100
    patience: int = 15
    dropout: float = DROPOUT
    lambda_smooth: float = LAMBDA_SMOOTH
    lambda_sparse: float = LAMBDA_SPARSE
    max_videos: int | None = None
    seed: int = config.SEED

    def __post_init__(self) -> None:
        if self.features not in FEATURE_DIRS:
            raise ValueError(f"features must be one of {list(FEATURE_DIRS)}, got {self.features!r}")
        if not self.model_name:
            self.model_name = f"mil_{self.features}" + (f"_max{self.max_videos}" if self.max_videos else "")


# ---------------------------------------------------------------- bags

def segment_edges(n_rows: int, n_segments: int = N_SEGMENTS) -> np.ndarray:
    """Row index where each of the n_segments parts starts and ends, as resample_segments cuts them.

    A part with no rows of its own (videos shorter than n_segments rows) reuses one row, so it is
    given that row's length instead of zero.

    Returns:
        (n_segments, 2) int array of [start, end) rows.
    """
    edges = np.linspace(0, n_rows, n_segments + 1).astype(int)
    starts, ends = edges[:-1], edges[1:]
    return np.stack([starts, np.maximum(ends, np.minimum(starts + 1, n_rows))], axis=1)


def load_bag(video_id: str, features: str, features_dir: str | Path,
             n_segments: int = N_SEGMENTS) -> tuple[np.ndarray, np.ndarray | None]:
    """Load one video as a bag of n_segments segment vectors, with their timings when they are known.

    Returns:
        (bag of shape (n_segments, dim), seconds of shape (n_segments, 2) as [start, end) or None).
    """
    if features == "i3d":
        rows = load_i3d(video_id, features_dir)                     # (32, 2048) official train, (T, 2048) test
        if (Path(features_dir) / "test" / f"{video_id}_i3d.npy").exists():
            return resample_segments(rows, n_segments), segment_edges(len(rows), n_segments) * I3D_SNIPPET_SEC
        return resample_segments(rows, n_segments), None            # already 32 parts, no snippet count
    path = Path(features_dir) / f"{video_id}.npy"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Copy the ResNet-18 features from the team Drive.")
    rows = np.load(path).astype(np.float32)                         # (n_frames, 512) at 2 fps
    return resample_segments(rows, n_segments), segment_edges(len(rows), n_segments) / config.FPS


def load_bags(df: pd.DataFrame, features: str, features_dir: str | Path,
              n_segments: int = N_SEGMENTS) -> tuple[np.ndarray, list[np.ndarray | None]]:
    """Bags of every video of a split: (n_videos, n_segments, dim) and the list of their timings."""
    pairs = [load_bag(v, features, features_dir, n_segments) for v in df["video_id"]]
    return np.stack([bag for bag, _ in pairs]), [sec for _, sec in pairs]


def subsample(df: pd.DataFrame, max_videos: int | None, seed: int = config.SEED) -> pd.DataFrame:
    """At most max_videos videos, half crime and half normal, for quick runs (None = all)."""
    if max_videos is None:
        return df.reset_index(drop=True)
    shuffled = df.sample(frac=1, random_state=seed)
    return shuffled.groupby("label").head(max(1, max_videos // 2)).reset_index(drop=True)


# ---------------------------------------------------------------- training

@torch.no_grad()
def score_bags(model: MILNet, bags: torch.Tensor, device: torch.device, chunk: int = 256) -> np.ndarray:
    """Segment scores of many bags, (n_videos, n_segments), in eval mode (dropout off)."""
    model.eval()
    return torch.cat([model(b.to(device)).cpu() for b in bags.split(chunk)]).numpy()


def train_epoch(model: MILNet, opt: torch.optim.Optimizer, crime: torch.Tensor, normal: torch.Tensor,
                cfg: TrainConfig, device: torch.device, gen: torch.Generator) -> float:
    """One epoch = as many steps as it takes to draw every crime bag once on average. Returns the mean loss.

    Each step pairs `batch_size` random crime bags with `batch_size` random normal bags, so every batch
    is balanced whatever the class sizes are.
    """
    model.train()
    n_steps = max(1, len(crime) // cfg.batch_size)
    losses = []
    for _ in range(n_steps):
        c = crime[torch.randint(len(crime), (cfg.batch_size,), generator=gen)].to(device)
        n = normal[torch.randint(len(normal), (cfg.batch_size,), generator=gen)].to(device)
        loss = mil_ranking_loss(model(c), model(n), cfg.lambda_smooth, cfg.lambda_sparse)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def fit(cfg: TrainConfig, train_bags: np.ndarray, y_train: np.ndarray, val_bags: np.ndarray, y_val: np.ndarray,
        device: torch.device) -> tuple[MILNet, pd.DataFrame]:
    """Train with early stopping on validation video AUC; return the best epoch's model and the history."""
    set_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    model = MILNet(input_dim=train_bags.shape[-1], dropout=cfg.dropout).to(device)
    opt = torch.optim.Adagrad(model.parameters(), lr=cfg.lr)
    train_t = torch.from_numpy(train_bags)
    crime, normal = train_t[torch.from_numpy(y_train == 1)], train_t[torch.from_numpy(y_train == 0)]
    val_t = torch.from_numpy(val_bags)

    best_auc, best_state, since_best, rows = -1.0, None, 0, []
    for epoch in range(1, cfg.epochs + 1):
        loss = train_epoch(model, opt, crime, normal, cfg, device, gen)
        val_auc = float(roc_auc_score(y_val, score_bags(model, val_t, device).max(axis=1)))
        rows.append({"epoch": epoch, "train_loss": loss, "val_auc": val_auc})
        if val_auc > best_auc:
            best_auc, since_best = val_auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            since_best += 1
            if since_best >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(rows)


# ---------------------------------------------------------------- outputs

def predictions_table(df: pd.DataFrame, split: str, scores: np.ndarray, threshold: float) -> pd.DataFrame:
    """predictions.csv rows: video_id, split, label, class_name, score, pred."""
    return pd.DataFrame({"video_id": df["video_id"].to_numpy(), "split": split, "label": df["label"].to_numpy(),
                         "class_name": df["class_name"].to_numpy(), "score": scores,
                         "pred": (scores >= threshold).astype(int)})


def segment_table(df: pd.DataFrame, seg_scores: np.ndarray, seconds: list[np.ndarray | None]) -> pd.DataFrame:
    """segment_scores.csv rows for the videos whose timings are known."""
    rows = [{"video_id": v, "segment_idx": k, "start_sec": float(sec[k, 0]), "end_sec": float(sec[k, 1]),
             "score": float(s[k])}
            for v, s, sec in zip(df["video_id"], seg_scores, seconds) if sec is not None for k in range(len(s))]
    return pd.DataFrame(rows, columns=metrics.SEGMENT_COLUMNS)


# ---------------------------------------------------------------- full run

def run(cfg: TrainConfig, features_dir: str | Path | None = None, splits: dict[str, pd.DataFrame] | None = None,
        events: pd.DataFrame | None = None, results_dir: str | Path | None = None,
        checkpoints_dir: str | Path | None = None, device: torch.device | None = None) -> dict:
    """Train on train, choose epoch and threshold on validation, evaluate ONCE on test, save everything.

    Args:
        cfg: hyperparameters.
        features_dir: default FEATURE_DIRS[cfg.features].
        splits: {"train", "val", "test"} DataFrames (default: data/splits/*.csv).
        events: temporal annotations (default: crimewatch.eda.load_temporal_annotations()).
        results_dir, checkpoints_dir: output folders (default from crimewatch.config).
        device: default crimewatch.utils.get_device().

    Returns:
        The metrics dictionary saved to metrics.json.
    """
    set_seed(cfg.seed)
    device = device or get_device()
    features_dir = Path(features_dir or FEATURE_DIRS[cfg.features])
    if splits is None:
        from crimewatch.datasets import load_split
        splits = {s: load_split(s) for s in ("train", "val", "test")}
    if events is None:
        from crimewatch.eda import load_temporal_annotations
        events = load_temporal_annotations()

    data = {s: subsample(df, cfg.max_videos, cfg.seed) for s, df in splits.items()}
    bags, seconds = {}, {}
    for s, df in data.items():
        bags[s], seconds[s] = load_bags(df, cfg.features, features_dir, cfg.n_segments)
    y = {s: df["label"].to_numpy(dtype=int) for s, df in data.items()}

    # 1. Training, with the epoch chosen on validation.
    model, history = fit(cfg, bags["train"], y["train"], bags["val"], y["val"], device)
    seg = {s: score_bags(model, torch.from_numpy(bags[s]), device) for s in ("val", "test")}
    video = {s: seg[s].max(axis=1) for s in seg}

    # 2. Threshold on validation.
    threshold = metrics.choose_threshold(y["val"], video["val"], rule="max_f1")

    # 3. The one test evaluation.
    results = metrics.evaluate_binary(y["test"], video["test"], threshold)
    results["test_auc_ci95"] = list(metrics.bootstrap_auc_ci(y["test"], video["test"], n=1000, seed=cfg.seed))
    results["val_auc"] = float(roc_auc_score(y["val"], video["val"]))
    results["threshold_rule"] = "max_f1 on validation"
    results["best_epoch"] = int(history.loc[history["val_auc"].idxmax(), "epoch"])
    test_segments = segment_table(data["test"], seg["test"], seconds["test"])
    results["frame_auc"] = metrics.frame_level_auc(test_segments, events)

    predictions = pd.concat([predictions_table(data[s], s, video[s], threshold) for s in ("val", "test")],
                            ignore_index=True)
    segments = pd.concat([segment_table(data["val"], seg["val"], seconds["val"]), test_segments], ignore_index=True)
    hyperparams = {**asdict(cfg), "optimizer": "Adagrad", "loss": "MIL ranking (hinge) + smoothness + sparsity",
                   "architecture": f"{bags['train'].shape[-1]}-512-32-1, ReLU, dropout {cfg.dropout}, sigmoid",
                   "video_score": "max over segments", "selection": "epoch with best validation video AUC",
                   "n_videos": {s: len(df) for s, df in data.items()}}
    folder = metrics.save_results(cfg.model_name, predictions, results, hyperparams, segment_scores=segments,
                                  results_dir=results_dir)
    history.to_csv(folder / "history.csv", index=False)
    MILScorer(model, device=device).save(Path(checkpoints_dir or config.CHECKPOINTS_DIR) / f"{cfg.model_name}.pt")
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    d = TrainConfig()
    p = argparse.ArgumentParser(description="Train the weak-label MIL model (Sultani et al., 2018) on cached features.")
    p.add_argument("--features", choices=list(FEATURE_DIRS), default=d.features)
    p.add_argument("--model-name", default="", help="results/<model-name>/ (default mil_<features>)")
    p.add_argument("--features-dir", type=Path, default=None)
    p.add_argument("--batch-size", type=int, default=d.batch_size, help="crime bags per step (+ as many normal)")
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--patience", type=int, default=d.patience)
    p.add_argument("--max-videos", type=int, default=None, help="videos per split, for a quick run")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    cfg = TrainConfig(features=a.features, model_name=a.model_name, batch_size=a.batch_size, lr=a.lr,
                      epochs=a.epochs, patience=a.patience, max_videos=a.max_videos)
    r = run(cfg, features_dir=a.features_dir)
    lo, hi = r["test_auc_ci95"]
    print(f"{cfg.model_name}: best epoch {r['best_epoch']} | val AUC {r['val_auc']:.3f} | test AUC {r['roc_auc']:.3f} "
          f"[{lo:.3f}, {hi:.3f}] | PR-AUC {r['pr_auc']:.3f} | recall {r['recall']:.3f} | frame AUC {r['frame_auc']:.3f}")


if __name__ == "__main__":
    main()
