"""PyTorch datasets for CrimeWatch: frames, 16-frame clips and cached ResNet-18 feature sequences.

All datasets read the video list from data/splits/{train,val,test}.csv
(columns: video_id, rel_path, class_name, label, split). One dataset item = one video, so frames or
segments of the same video can never end up in two different splits.

Which dataset is for whom:
    FrameDataset            Massimo's frame-level CNN (ResNet-18 / EfficientNet-B0).
    ClipDataset             Sofia's 3D CNN (R(2+1)D-18), input (C, 16, H, W).
    FeatureSequenceDataset  Sofia's CNN-LSTM and Fede's baseline, input (T, 512) cached features.

Folder layout it expects (all paths come from crimewatch.config):
    data/frames/<video_id>/000001.jpg, 000002.jpg, ...      (2 fps, 224x224, from crimewatch.frames)
    data/features/resnet18/<video_id>.npy                   (float16, (n_frames, 512), crimewatch.features)

Labels: task="binary" gives a float 0./1. (crime = 1, for BCEWithLogitsLoss);
task="multiclass" gives an int in 0..13 = index in config.CLASS_NAMES (for CrossEntropyLoss).
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms as T
from torchvision.transforms import functional as TF

from crimewatch import config

# ImageNet statistics: the pretrained backbones expect inputs normalised with them.
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
TASKS: tuple[str, str] = ("binary", "multiclass")
SPLIT_COLUMNS: list[str] = ["video_id", "rel_path", "class_name", "label", "split"]


# ---------------------------------------------------------------- small helpers

def load_split(split: str) -> pd.DataFrame:
    """Read data/splits/<split>.csv.

    Args:
        split: "train", "val" or "test".

    Returns:
        DataFrame with columns video_id, rel_path, class_name, label, split.

    Raises:
        FileNotFoundError: if the CSV does not exist yet (Fede's crimewatch.splits creates it).
        ValueError: if a required column is missing.
    """
    path = config.SPLITS_DIR / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. The split CSVs are created by Fede's crimewatch.splits.")
    df = pd.read_csv(path)
    missing = [c for c in SPLIT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing the columns {missing}")
    return df


def task_labels(df: pd.DataFrame, task: str) -> np.ndarray:
    """Return the integer target of every row: 0/1 for "binary", the class index (0..13) for "multiclass"."""
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")
    if task == "binary":
        return df["label"].to_numpy(dtype=int)
    unknown = sorted(set(df["class_name"]) - set(config.CLASS_NAMES))
    if unknown:
        raise ValueError(f"class names not in config.CLASS_NAMES: {unknown}")
    return df["class_name"].map(config.CLASS_NAMES.index).to_numpy(dtype=int)


def evenly_spaced_indices(n_items: int, k: int) -> np.ndarray:
    """Return k indices spread evenly over range(n_items), always including the first and the last.

    If n_items < k, some indices repeat (a short video is stretched, never an error).
    """
    if n_items < 1:
        raise ValueError("n_items must be at least 1")
    return np.linspace(0, n_items - 1, k).round().astype(int)


def list_frames(frames_dir: Path, video_id: str) -> list[Path]:
    """Return the sorted JPEG paths of one video (000001.jpg, 000002.jpg, ...)."""
    paths = sorted((Path(frames_dir) / video_id).glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"no frames for {video_id} in {frames_dir} (run python -m crimewatch.frames)")
    return paths


def _open_rgb(path: Path) -> Image.Image:
    """Open an image file as an RGB PIL image."""
    return Image.open(path).convert("RGB")


def _label_tensor(target: int, task: str) -> torch.Tensor:
    """Float scalar for binary (BCEWithLogitsLoss), long scalar for multiclass (CrossEntropyLoss)."""
    if task == "binary":
        return torch.tensor(float(target), dtype=torch.float32)
    return torch.tensor(int(target), dtype=torch.long)


def build_frame_transform(train: bool, img_size: int = config.IMG_SIZE) -> T.Compose:
    """Return the transform for single frames.

    Train augmentations, each chosen for CCTV footage:
        RandomResizedCrop(scale 0.8-1.0): cameras differ in zoom and framing; a mild crop copies that
            without cutting the action out of the picture (a stronger crop could remove the crime).
        RandomHorizontalFlip: a fight or a theft looks the same mirrored, so this is a free x2 of data.
        ColorJitter (brightness, contrast, saturation; NO hue): day / night, cloudy weather and each
            camera's auto-exposure change the lighting a lot. Hue is left alone because object colours
            carry no label information we want to destroy.
        NO vertical flip: cameras hang from the ceiling, so "up" is always up (floor below, ceiling above).
    Eval: only resize + ImageNet normalisation, so evaluation is deterministic.

    Args:
        train: True for the augmenting transform.
        img_size: output side in pixels (the frames are already 224 x 224).
    """
    normalise = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if train:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
            *normalise,
        ])
    return T.Compose([T.Resize((img_size, img_size)), *normalise])


# ---------------------------------------------------------------- datasets

class _VideoDataset(Dataset):
    """Shared part: the list of videos of one split and their labels. One item = one video."""

    def __init__(self, split: str | pd.DataFrame, task: str, max_videos: int | None) -> None:
        """Load the video list.

        Args:
            split: "train", "val" or "test" (read from data/splits/), or a DataFrame with the split
                columns (handy for tests and quick experiments).
            task: "binary" (crime vs normal) or "multiclass" (14 classes).
            max_videos: keep only this many videos (random but reproducible, seed 42) for quick laptop runs.
        """
        df = load_split(split) if isinstance(split, str) else split.copy()
        if max_videos is not None:
            df = df.sample(frac=1.0, random_state=config.SEED).head(max_videos)
        self.df = df.reset_index(drop=True)
        self.task = task
        self.labels = task_labels(self.df, task)          # also validates the task
        self.video_ids: list[str] = self.df["video_id"].tolist()

    def __len__(self) -> int:
        return len(self.df)


class FrameDataset(_VideoDataset):
    """Single frames of a video, labelled with the VIDEO label (for the frame-level CNN).

    Train (train=True): item i is ONE random frame of video i, re-drawn every epoch, with augmentation.
        x has shape (3, 224, 224).
    Eval (train=False): item i is 16 evenly spaced frames of video i, no augmentation.
        x has shape (16, 3, 224, 224); score the 16 frames, then aggregate (mean / max / top-3 mean).

    Returns (x, label). The video order is self.video_ids; use shuffle=False at eval to keep it.

    Noisy labels: every frame of a crime video gets label 1, even frames where nothing happens yet.
    Aggregating the 16 frame scores per video at eval reduces the effect of those noisy frames.
    """

    def __init__(self, split: str | pd.DataFrame, task: str = "binary", train: bool = False,
                 frames_dir: str | Path = config.FRAMES_DIR, n_eval_frames: int = 16,
                 img_size: int = config.IMG_SIZE, max_videos: int | None = None) -> None:
        """See the class docstring. frames_dir and img_size normally keep their defaults."""
        super().__init__(split, task, max_videos)
        self.train = train
        self.frames_dir = Path(frames_dir)
        self.n_eval_frames = n_eval_frames
        self.transform = build_frame_transform(train, img_size)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        paths = list_frames(self.frames_dir, self.video_ids[idx])
        if self.train:
            x = self.transform(_open_rgb(paths[np.random.randint(len(paths))]))
        else:
            chosen = evenly_spaced_indices(len(paths), self.n_eval_frames)
            x = torch.stack([self.transform(_open_rgb(paths[i])) for i in chosen])
        return x, _label_tensor(self.labels[idx], self.task)


class ClipDataset(_VideoDataset):
    """Clips of 16 consecutive frames (8 s at 2 fps), for Sofia's 3D CNN.

    A video is cut into non-overlapping clips of clip_len frames; the last clip is padded by repeating
    the last frame. Frames are resized to size x size (112 for R(2+1)D-18) and ImageNet-normalised.

    Train: ONE random clip per video, re-drawn every epoch, with a random horizontal flip and a random
        brightness factor (0.7-1.3), the SAME for all frames of the clip so motion stays consistent.
        x has shape (C, T, H, W) = (3, 16, size, size).
    Eval: ALL clips of the video, no augmentation. x has shape (n_clips, 3, 16, size, size), and
        n_clips differs between videos, so use batch_size=1 at eval and aggregate the clip scores
        (max or top-k mean) into the video score.

    Returns (x, label).
    """

    def __init__(self, split: str | pd.DataFrame, task: str = "binary", train: bool = False,
                 frames_dir: str | Path = config.FRAMES_DIR, clip_len: int = config.SEGMENT_LEN,
                 size: int = 112, max_videos: int | None = None) -> None:
        """See the class docstring."""
        super().__init__(split, task, max_videos)
        self.train = train
        self.frames_dir = Path(frames_dir)
        self.clip_len = clip_len
        self.size = size
        self.mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

    def _load_clip(self, paths: list[Path], clip_idx: int, flip: bool, brightness: float) -> torch.Tensor:
        """Load clip number clip_idx as a tensor (C, T, H, W)."""
        start = clip_idx * self.clip_len
        wanted = [min(i, len(paths) - 1) for i in range(start, start + self.clip_len)]  # pad: repeat last frame
        frames = torch.stack([TF.to_tensor(_open_rgb(paths[i])) for i in wanted])        # (T, 3, H, W) in [0, 1]
        frames = F.interpolate(frames, size=(self.size, self.size), mode="bilinear",
                               align_corners=False, antialias=True)
        frames = (frames * brightness).clamp(0.0, 1.0)
        if flip:
            frames = frames.flip(-1)
        frames = (frames - self.mean) / self.std
        return frames.permute(1, 0, 2, 3)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        paths = list_frames(self.frames_dir, self.video_ids[idx])
        n_clips = max(1, math.ceil(len(paths) / self.clip_len))
        if self.train:
            x = self._load_clip(paths, np.random.randint(n_clips),
                                flip=bool(np.random.rand() < 0.5), brightness=float(np.random.uniform(0.7, 1.3)))
        else:
            x = torch.stack([self._load_clip(paths, c, flip=False, brightness=1.0) for c in range(n_clips)])
        return x, _label_tensor(self.labels[idx], self.task)


class FeatureSequenceDataset(_VideoDataset):
    """Cached ResNet-18 features of a video, for the CNN-LSTM and the baseline.

    Loads data/features/resnet18/<video_id>.npy (float16, (n_frames, 512)) and returns
    (features, label) with features as a float32 tensor of shape (T, 512). One row = one frame at 2 fps,
    so 16 consecutive rows = one 8-second segment.

    Videos have different lengths, so build the DataLoader with collate_fn=pad_collate (see below).
    max_len: if a video has more than max_len frames, keep max_len evenly spaced ones (uniform subsampling).
    """

    def __init__(self, split: str | pd.DataFrame, task: str = "binary",
                 features_dir: str | Path = config.FEATURES_DIR / "resnet18",
                 max_len: int | None = None, max_videos: int | None = None) -> None:
        """See the class docstring."""
        super().__init__(split, task, max_videos)
        self.features_dir = Path(features_dir)
        self.max_len = max_len

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        path = self.features_dir / f"{self.video_ids[idx]}.npy"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found (run python -m crimewatch.features or get the team Drive zip)")
        feats = np.load(path).astype(np.float32)
        if self.max_len is not None and len(feats) > self.max_len:
            feats = feats[evenly_spaced_indices(len(feats), self.max_len)]
        return torch.from_numpy(feats), _label_tensor(self.labels[idx], self.task)


def pad_collate(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate function for FeatureSequenceDataset: pad the sequences of a batch to the same length.

    Use it as DataLoader(dataset, batch_size=16, collate_fn=pad_collate).

    Args:
        batch: list of (features (T_i, 512), label) pairs.

    Returns:
        padded: (B, T_max, 512), zero-padded at the end.
        labels: (B,) float (binary) or long (multiclass).
        lengths: (B,) long, the real T_i of each video (build the padding mask from it).
    """
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    return pad_sequence(list(seqs), batch_first=True), torch.stack(list(labels)), lengths


# ---------------------------------------------------------------- class imbalance

def make_class_weights(split_df: pd.DataFrame, task: str) -> torch.Tensor:
    """Return the loss weights that compensate class imbalance (compute them on the TRAIN split only).

    binary: tensor of shape (1,) = n_normal / n_crime, to use as pos_weight in BCEWithLogitsLoss.
    multiclass: tensor of shape (14,) = n_videos / (n_classes_present * n_videos_of_class), the
        "balanced" rule, to use as weight in CrossEntropyLoss. A class with no video gets weight 0.
    """
    targets = task_labels(split_df, task)
    if task == "binary":
        n_pos = int((targets == 1).sum())
        if n_pos == 0:
            raise ValueError("no crime video in this split")
        return torch.tensor([(len(targets) - n_pos) / n_pos], dtype=torch.float32)
    counts = np.bincount(targets, minlength=len(config.CLASS_NAMES))
    present = counts > 0
    weights = np.zeros(len(counts))
    weights[present] = len(targets) / (present.sum() * counts[present])
    return torch.tensor(weights, dtype=torch.float32)


def make_weighted_sampler(split_df: pd.DataFrame, task: str) -> WeightedRandomSampler:
    """Return a sampler that draws every class equally often, as an alternative to loss weights.

    Each video gets weight 1 / (number of videos of its class) and videos are drawn with replacement,
    so rare classes are repeated. Use DataLoader(dataset, sampler=sampler) and do NOT set shuffle=True.
    It uses a fixed seed (42), so runs are reproducible. Train split only.
    """
    targets = task_labels(split_df, task)
    counts = np.bincount(targets)
    weights = torch.as_tensor(1.0 / counts[targets], dtype=torch.double)
    generator = torch.Generator().manual_seed(config.SEED)
    return WeightedRandomSampler(weights, num_samples=len(targets), replacement=True, generator=generator)
