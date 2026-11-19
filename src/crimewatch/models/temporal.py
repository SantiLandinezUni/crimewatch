"""Temporal models: they look at how a video changes over time, not at single frames.

Two models, both wrapped as VideoScorer subclasses so evaluation and the app treat them like any other model:

1. CNNLSTM (cheap, trains on a laptop). Input: the cached ResNet-18 features of a video, (T, 512),
   one row per frame at 2 fps. The sequence is cut into segments of 16 frames (8 s). A bidirectional
   LSTM reads the 16 frames of each segment and outputs one logit per segment ("how suspicious is this
   segment?"). The video logit is the mean of the k = 3 highest segment logits (top-k pooling), and the
   loss is BCEWithLogitsLoss on the VIDEO label. We only know whether a video contains a crime, not
   when, so the model has to find the most suspicious segments by itself: a light form of weak
   supervision (the same idea as MIL, Sultani et al. 2018, without the ranking loss).
   A small 2-layer Transformer encoder can replace the LSTM (encoder="transformer") for comparison.

2. Video3DCNN (heavier, GPU). Input: clips of 16 consecutive frames, (C, 16, 112, 112). An R(2+1)D-18
   network pretrained on Kinetics-400 splits every 3D convolution into a 2D spatial one and a 1D temporal
   one, so it learns motion directly from pixels. A new head (dropout + linear) gives one logit per clip;
   the video score is the max or the top-k mean over clips. extract_3dcnn_features() runs the frozen
   backbone once and saves one 512-d vector per clip, so a small head can then be trained on a laptop.

Why motion should help over single frames: many crimes (fighting, assault, robbery, shoplifting) look
like normal scenes in one still frame; what differs is the movement (sudden, fast, people converging).

Pretrained weights (cite them in the report):
    R(2+1)D-18: torchvision R2Plus1D_18_Weights.KINETICS400_V1
    (https://pytorch.org/vision/stable/models/generated/torchvision.models.video.r2plus1d_18.html), from
    Tran, D., Wang, H., Torresani, L., Ray, J., LeCun, Y., & Paluri, M. (2018). A Closer Look at
    Spatiotemporal Convolutions for Action Recognition. CVPR. Trained on Kinetics-400:
    Kay, W. et al. (2017). The Kinetics Human Action Video Dataset. arXiv:1705.06950.

Feature extraction CLI (Santi runs it on the cluster GPU):
    python -m crimewatch.models.temporal --download-weights           # once, on a node with internet
    python -m crimewatch.models.temporal --max-videos 2               # quick test
    python -m crimewatch.models.temporal --shard $SLURM_ARRAY_TASK_ID --num-shards 4
"""

import argparse
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

from crimewatch import config
from crimewatch.datasets import ClipDataset, list_frames
from crimewatch.models.base import VideoScorer
from crimewatch.utils import get_device, set_seed, shard_items

log = logging.getLogger(__name__)

FEATURE_DIM: int = 512        # ResNet-18 frame features and R(2+1)D-18 clip features are both 512-d
CLIP_SIZE: int = 112          # R(2+1)D-18 was trained on 112 x 112 clips
R2PLUS1D_FEATURE_NAME: str = "r2plus1d"
ENCODERS: tuple[str, str] = ("lstm", "transformer")


# ---------------------------------------------------------------- shared helpers

def make_segments(x: torch.Tensor, lengths: torch.Tensor,
                  seg_len: int = config.SEGMENT_LEN) -> tuple[torch.Tensor, torch.Tensor]:
    """Cut a padded batch of frame-feature sequences into segments of seg_len frames.

    Each video's last segment is padded by repeating its last REAL frame (the project rule), so every
    segment contains only real frames. Segments that lie completely in the zero padding of shorter
    videos are marked False in the mask and ignored later.

    Args:
        x: (B, T_max, D) features, zero-padded at the end (as returned by datasets.pad_collate).
        lengths: (B,) the real number of frames of each video.
        seg_len: frames per segment (16 = 8 s at 2 fps).

    Returns:
        segments: (B, S, seg_len, D) with S = ceil(T_max / seg_len).
        mask: (B, S) bool, True for segments that belong to the video.
    """
    b, t_max, _ = x.shape
    n_seg = max(1, math.ceil(t_max / seg_len))
    lengths = lengths.to(x.device).clamp(min=1)
    # For every position 0..S*seg_len-1, take frame min(pos, length - 1): this pads with the last real frame.
    pos = torch.arange(n_seg * seg_len, device=x.device).unsqueeze(0)              # (1, S*L)
    idx = torch.minimum(pos, (lengths - 1).unsqueeze(1))                          # (B, S*L)
    gathered = torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[2]))   # (B, S*L, D)
    segments = gathered.view(b, n_seg, seg_len, x.shape[2])
    n_real = torch.div(lengths + seg_len - 1, seg_len, rounding_mode="floor")      # ceil(length / L)
    mask = torch.arange(n_seg, device=x.device).unsqueeze(0) < n_real.unsqueeze(1)
    return segments, mask


def topk_mean(scores: torch.Tensor, mask: torch.Tensor, k: int = 3) -> torch.Tensor:
    """Mean of the k highest scores of each row, ignoring masked-out entries.

    A video with fewer than k real segments uses all of them.

    Args:
        scores: (B, S) segment logits or probabilities.
        mask: (B, S) bool, True for real segments. Every row needs at least one True.
        k: how many top segments to average.

    Returns:
        (B,) one value per video.
    """
    k = min(k, scores.shape[1])
    filled = scores.masked_fill(~mask, float("-inf"))
    top = filled.topk(k, dim=1).values                                            # (B, k), -inf where missing
    valid = torch.isfinite(top)
    return torch.where(valid, top, torch.zeros_like(top)).sum(1) / valid.sum(1).clamp(min=1)


def _as_tensor(x: Any) -> torch.Tensor:
    """Turn a NumPy array or tensor into a float32 CPU tensor."""
    return torch.as_tensor(x, dtype=torch.float32).cpu()


# ---------------------------------------------------------------- 1. CNN-LSTM on cached ResNet-18 features

class CNNLSTM(nn.Module):
    """Segment encoder (BiLSTM or Transformer) over 16-frame segments + top-k pooling into a video logit.

    The "CNN" part is the frozen ResNet-18 that already produced the features (crimewatch.features);
    this module is the temporal part that is trained.
    """

    def __init__(self, feature_dim: int = FEATURE_DIM, hidden: int = 256, dropout: float = 0.3,
                 encoder: str = "lstm", k: int = 3, seg_len: int = config.SEGMENT_LEN) -> None:
        """Build the network.

        Args:
            feature_dim: size of each frame feature (512 for ResNet-18).
            hidden: LSTM hidden size per direction (the Transformer uses it as its model width).
            dropout: dropout before the output layer (and inside the Transformer layers).
            encoder: "lstm" (1-layer bidirectional LSTM) or "transformer" (2-layer encoder, 4 heads).
            k: number of top segments averaged into the video logit.
            seg_len: frames per segment.
        """
        super().__init__()
        if encoder not in ENCODERS:
            raise ValueError(f"encoder must be one of {ENCODERS}, got {encoder!r}")
        self.feature_dim, self.hidden, self.dropout_p = feature_dim, hidden, dropout
        self.encoder, self.k, self.seg_len = encoder, k, seg_len
        if encoder == "lstm":
            # One layer, so nn.LSTM's own dropout argument (between layers) would do nothing;
            # we apply dropout on the LSTM output instead.
            self.lstm = nn.LSTM(feature_dim, hidden, num_layers=1, batch_first=True, bidirectional=True)
            out_dim = 2 * hidden                                                   # forward + backward
        else:
            self.proj = nn.Linear(feature_dim, hidden)
            self.pos = nn.Parameter(torch.zeros(1, seg_len, hidden))               # learned frame positions
            layer = nn.TransformerEncoderLayer(hidden, nhead=4, dim_feedforward=2 * hidden,
                                               dropout=dropout, batch_first=True)
            self.transformer = nn.TransformerEncoder(layer, num_layers=2)
            out_dim = hidden
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(out_dim, 1)

    def encode_segments(self, segments: torch.Tensor) -> torch.Tensor:
        """Map (N, seg_len, D) segments to (N,) logits."""
        if self.encoder == "lstm":
            _, (h, _) = self.lstm(segments)                                        # h: (2, N, hidden)
            summary = torch.cat([h[0], h[1]], dim=1)                               # last state of each direction
        else:
            z = self.transformer(self.proj(segments) + self.pos[:, :segments.shape[1]])
            summary = z.mean(dim=1)
        return self.out(self.drop(summary)).squeeze(-1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score a padded batch of videos.

        Args:
            x: (B, T_max, D) frame features (zero-padded, from datasets.pad_collate).
            lengths: (B,) real lengths. None means every video has length T_max.

        Returns:
            video_logits: (B,) top-k mean of the segment logits (train with BCEWithLogitsLoss on it).
            segment_logits: (B, S) one logit per segment (masked-out entries are meaningless).
            mask: (B, S) bool, True for real segments.
        """
        if lengths is None:
            lengths = torch.full((x.shape[0],), x.shape[1], dtype=torch.long)
        segments, mask = make_segments(x, lengths, self.seg_len)
        b, s = mask.shape
        seg_logits = self.encode_segments(segments.reshape(b * s, self.seg_len, -1)).view(b, s)
        return topk_mean(seg_logits, mask, self.k), seg_logits, mask

    def settings(self) -> dict:
        """The constructor arguments, saved next to the weights so the model can be rebuilt."""
        return {"feature_dim": self.feature_dim, "hidden": self.hidden, "dropout": self.dropout_p,
                "encoder": self.encoder, "k": self.k, "seg_len": self.seg_len}


class CNNLSTMScorer(VideoScorer):
    """VideoScorer wrapper for CNNLSTM: input x = the features of ONE video, shape (T, 512)."""

    def __init__(self, model: CNNLSTM | None = None, device: torch.device | None = None) -> None:
        """Args: model (a new CNNLSTM() if None), device (get_device() if None)."""
        self.device = device or get_device()
        self.model = (model or CNNLSTM()).to(self.device)

    @torch.no_grad()
    def _logits(self, x: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (video logit, segment logits of the real segments) for one video."""
        feats = _as_tensor(x).unsqueeze(0).to(self.device)                        # (1, T, D)
        self.model.eval()
        video_logit, seg_logits, mask = self.model(feats, torch.tensor([feats.shape[1]]))
        return video_logit[0].cpu(), seg_logits[0][mask[0]].cpu()

    def predict_segments(self, x: Any) -> np.ndarray:
        """Crime probability of each 16-frame segment, shape (n_segments,)."""
        return torch.sigmoid(self._logits(x)[1]).numpy()

    def predict_video(self, x: Any) -> float:
        """Video probability = sigmoid of the top-k mean of segment logits (the quantity the model was trained on)."""
        return float(torch.sigmoid(self._logits(x)[0]))

    def save(self, path: str | Path) -> None:
        """Save weights + settings (a few MB, fine for results/checkpoints/)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"settings": self.model.settings(), "state_dict": self.model.state_dict()}, path)

    def load(self, path: str | Path) -> None:
        """Rebuild the network from the saved settings and load its weights."""
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model = CNNLSTM(**ckpt["settings"]).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])


# ---------------------------------------------------------------- 2. 3D CNN: R(2+1)D-18

def load_r2plus1d(pretrained: bool = True) -> nn.Module:
    """Return R(2+1)D-18 with its classifier replaced by nn.Identity: (N, 3, T, H, W) -> (N, 512).

    Args:
        pretrained: load the Kinetics-400 weights. False gives random weights (tests, no download).
    """
    net = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None)
    net.fc = nn.Identity()
    return net


class Video3DCNN(nn.Module):
    """R(2+1)D-18 backbone + new head (dropout + linear) giving one logit per 16-frame clip."""

    def __init__(self, n_outputs: int = 1, dropout: float = 0.5, freeze: str = "all_but_last",
                 pretrained: bool = True) -> None:
        """Build the network.

        Args:
            n_outputs: 1 for binary (BCEWithLogitsLoss).
            dropout: dropout before the new linear layer.
            freeze: "none" (train everything), "all_but_last" (train only layer4 + head, the usual
                transfer-learning choice for a small dataset) or "all" (train only the head).
            pretrained: start from the Kinetics-400 weights.
        """
        super().__init__()
        if freeze not in ("none", "all_but_last", "all"):
            raise ValueError(f"freeze must be 'none', 'all_but_last' or 'all', got {freeze!r}")
        self.n_outputs, self.dropout_p, self.freeze = n_outputs, dropout, freeze
        self.backbone = load_r2plus1d(pretrained)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(FEATURE_DIM, n_outputs))
        if freeze != "none":
            for p in self.backbone.parameters():
                p.requires_grad = False
            if freeze == "all_but_last":
                for p in self.backbone.layer4.parameters():
                    p.requires_grad = True

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        """Map (N, 3, 16, H, W) clips to (N,) logits (or (N, n_outputs) if n_outputs > 1)."""
        logits = self.head(self.backbone(clips))
        return logits.squeeze(-1) if self.n_outputs == 1 else logits


class Video3DCNNScorer(VideoScorer):
    """VideoScorer wrapper for Video3DCNN: input x = ALL clips of ONE video, (n_clips, 3, 16, H, W),
    as returned by datasets.ClipDataset(train=False)."""

    def __init__(self, model: Video3DCNN | None = None, device: torch.device | None = None,
                 method: str = "max", k: int = 3, batch_size: int = 8) -> None:
        """Args: model, device, method ("max" or "topk" video aggregation), k, clips per forward pass."""
        if method not in ("max", "topk"):
            raise ValueError(f"method must be 'max' or 'topk', got {method!r}")
        self.device = device or get_device()
        self.model = (model or Video3DCNN()).to(self.device)
        self.method, self.k, self.batch_size = method, k, batch_size

    @torch.no_grad()
    def predict_segments(self, x: Any) -> np.ndarray:
        """Crime probability of each clip, shape (n_clips,)."""
        clips = _as_tensor(x)
        self.model.eval()
        logits = [self.model(clips[i:i + self.batch_size].to(self.device)).cpu()
                  for i in range(0, len(clips), self.batch_size)]
        return torch.sigmoid(torch.cat(logits)).numpy()

    def predict_video(self, x: Any) -> float:
        """Max (default) or top-k mean of the clip probabilities."""
        probs = self.predict_segments(x)
        if self.method == "max":
            return float(probs.max())
        return float(np.sort(probs)[-self.k:].mean())

    def save(self, path: str | Path) -> None:
        """Save weights + settings. Note: the full backbone is ~120 MB, so this checkpoint is NOT committed."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"settings": {"n_outputs": self.model.n_outputs, "dropout": self.model.dropout_p,
                                 "freeze": self.model.freeze},
                    "method": self.method, "k": self.k, "state_dict": self.model.state_dict()}, path)

    def load(self, path: str | Path) -> None:
        """Rebuild the network (random init, then overwritten) and load the saved weights."""
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model = Video3DCNN(**ckpt["settings"], pretrained=False).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.method, self.k = ckpt["method"], ckpt["k"]


# ---------------------------------------------------------------- frozen R(2+1)D clip features (cluster job)

def _video_table(video_ids: list[str]) -> pd.DataFrame:
    """A minimal split table so ClipDataset can be reused for feature extraction (labels are unused)."""
    return pd.DataFrame({"video_id": video_ids, "rel_path": video_ids, "class_name": "Normal",
                         "label": 0, "split": "extract"})


@torch.no_grad()
def video_clip_features(backbone: nn.Module, clips: ClipDataset, idx: int, device: torch.device,
                        batch_size: int = 16) -> np.ndarray:
    """Return the (n_clips, 512) backbone features of video number idx of a ClipDataset.

    Clips are loaded batch by batch (not all at once) so hour-long videos do not fill the memory.
    It uses ClipDataset._load_clip, so the preprocessing (padding, resize, normalisation) is exactly
    the one used for training.
    """
    paths = list_frames(clips.frames_dir, clips.video_ids[idx])
    n_clips = max(1, math.ceil(len(paths) / clips.clip_len))
    out = []
    for start in range(0, n_clips, batch_size):
        batch = torch.stack([clips._load_clip(paths, c, flip=False, brightness=1.0)
                             for c in range(start, min(start + batch_size, n_clips))])
        out.append(backbone(batch.to(device)).float().cpu())
    return torch.cat(out).numpy()


def extract_3dcnn_features(frames_dir: str | Path, out_dir: str | Path, video_ids: list[str] | None = None,
                           shard: int | None = None, num_shards: int | None = None,
                           pretrained: bool = True, batch_size: int = 16,
                           device: torch.device | None = None) -> list[str]:
    """Run the frozen R(2+1)D-18 on every 16-frame clip and save <out_dir>/<video_id>.npy, (n_clips, 512) float16.

    Resumable: videos whose .npy already exists are skipped. Files are written atomically.

    Args:
        frames_dir: folder with one sub-folder of JPEGs per video (crimewatch.frames output).
        out_dir: where to write the .npy files (normally <features dir>/r2plus1d).
        video_ids: videos to process; None = every frame folder in frames_dir.
        shard, num_shards: process only this shard of the videos (SLURM array jobs), same hashing
            as crimewatch.features, so a video always lands in the same shard.
        pretrained: use the Kinetics-400 weights (False only in tests).
        batch_size: clips per forward pass.
        device: where to run (get_device() if None).

    Returns:
        The video_ids processed in this call (skipped ones are not included).
    """
    from crimewatch.features import find_frame_dirs, save_features   # Santi's helpers, imported lazily

    set_seed(config.SEED)
    frames_dir, out_dir = Path(frames_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if video_ids is None:
        video_ids = [d.name for d in find_frame_dirs(frames_dir)]
    video_ids = shard_items(video_ids, shard or 0, num_shards or 1)
    todo = [v for v in video_ids if not (out_dir / f"{v}.npy").exists()]
    log.info("R(2+1)D features: %d videos, %d already done", len(video_ids), len(video_ids) - len(todo))
    if not todo:
        return []

    device = device or get_device()
    backbone = load_r2plus1d(pretrained).to(device).eval()
    clips = ClipDataset(_video_table(todo), frames_dir=frames_dir, size=CLIP_SIZE)
    for i, video_id in enumerate(todo):
        start = time.perf_counter()
        feats = video_clip_features(backbone, clips, i, device, batch_size)
        save_features(feats.astype(np.float16), out_dir / f"{video_id}.npy")
        log.info("%-28s %s  %.1fs", video_id, feats.shape, time.perf_counter() - start)
    return todo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options of the R(2+1)D feature extraction."""
    p = argparse.ArgumentParser(description="Extract frozen R(2+1)D-18 clip features (one 512-d vector per 16 frames).")
    p.add_argument("--frames", type=Path, default=config.FRAMES_DIR, help="folder of frame folders")
    p.add_argument("--output", type=Path, default=config.FEATURES_DIR / R2PLUS1D_FEATURE_NAME)
    p.add_argument("--max-videos", type=int, default=None, help="only the first N videos (quick test)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16, help="clips per forward pass")
    p.add_argument("--download-weights", action="store_true", help="only cache the Kinetics weights and exit")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: python -m crimewatch.models.temporal [options]."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.download_weights:
        R2Plus1D_18_Weights.KINETICS400_V1.get_state_dict(progress=True)
        return 0
    from crimewatch.features import find_frame_dirs
    video_ids = [d.name for d in find_frame_dirs(args.frames)]
    video_ids = shard_items(video_ids, args.shard, args.num_shards)[:args.max_videos]
    extract_3dcnn_features(args.frames, args.output, video_ids, batch_size=args.batch_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
