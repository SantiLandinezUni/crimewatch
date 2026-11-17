"""Frame-level CNN: an ImageNet-pretrained ResNet-18 or EfficientNet-B0 with a new classification head.

The network looks at ONE frame at a time. A video is scored by scoring its frames and aggregating
the frame probabilities (mean, max or top-3 mean).

Pretrained weights (torchvision, trained on ImageNet-1k, "IMAGENET1K_V1"):
    ResNet-18: He, Zhang, Ren & Sun, "Deep Residual Learning for Image Recognition", CVPR 2016.
    EfficientNet-B0: Tan & Le, "EfficientNet: Rethinking Model Scaling for CNNs", ICML 2019.
    https://pytorch.org/vision/stable/models.html

Transfer-learning schedule (used by train_cnn.py):
    1. freeze_backbone(): only the new head is trained, so the pretrained features are not destroyed
       by the large gradients of a randomly initialised head.
    2. unfreeze_last_block(): the last block of the backbone is also trained, with a lower learning
       rate, to adapt high-level features to CCTV footage.
"""

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, ResNet18_Weights, efficientnet_b0, resnet18

from crimewatch import config
from crimewatch.models.base import VideoScorer
from crimewatch.utils import get_device

ARCHS: tuple[str, str] = ("resnet18", "efficientnet_b0")
AGGREGATIONS: tuple[str, str, str] = ("mean", "max", "top3_mean")


class FrameCNN(nn.Module):
    """A pretrained backbone with a new head: Dropout -> Linear.

    The output is a raw score (logit) per frame: shape (B, 1) for the binary task (use
    BCEWithLogitsLoss) or (B, 14) for the 14-class task (use CrossEntropyLoss).
    """

    def __init__(self, arch: str = "resnet18", n_outputs: int = 1, dropout: float = 0.3,
                 pretrained: bool = True) -> None:
        """Build the network.

        Args:
            arch: "resnet18" or "efficientnet_b0".
            n_outputs: 1 for binary (crime vs normal), len(config.CLASS_NAMES) = 14 for multiclass.
            dropout: dropout probability before the final linear layer (regularises the small head).
            pretrained: load the ImageNet weights (False in tests, so nothing is downloaded).
        """
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(f"arch must be one of {ARCHS}, got {arch!r}")
        self.arch = arch
        self.n_outputs = n_outputs
        self.dropout = dropout
        if arch == "resnet18":
            self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            self.net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.net.fc.in_features, n_outputs))
        else:
            self.net = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
            in_features = self.net.classifier[1].in_features
            self.net.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, n_outputs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the logits of a batch of frames (B, 3, H, W) -> (B, n_outputs)."""
        return self.net(x)

    def head(self) -> nn.Module:
        """Return the new classification head."""
        return self.net.fc if self.arch == "resnet18" else self.net.classifier

    def last_blocks(self) -> list[nn.Module]:
        """Return the last block(s) of the backbone: layer4 for ResNet-18, the last 2 stages for EfficientNet-B0."""
        if self.arch == "resnet18":
            return [self.net.layer4]
        return [self.net.features[-2], self.net.features[-1]]

    def freeze_backbone(self) -> None:
        """Stage 1: train the head only. Call model.train() again afterwards."""
        for p in self.net.parameters():
            p.requires_grad = False
        for p in self.head().parameters():
            p.requires_grad = True

    def unfreeze_last_block(self) -> None:
        """Stage 2: also train the last block(s) of the backbone. Call model.train() again afterwards."""
        for block in self.last_blocks():
            for p in block.parameters():
                p.requires_grad = True

    def head_parameters(self) -> list[nn.Parameter]:
        """Parameters of the head (higher learning rate in the optimiser)."""
        return list(self.head().parameters())

    def backbone_parameters(self) -> list[nn.Parameter]:
        """Parameters of the backbone (lower learning rate). Filter with p.requires_grad in the optimiser."""
        head_ids = {id(p) for p in self.head().parameters()}
        return [p for p in self.net.parameters() if id(p) not in head_ids]

    def train(self, mode: bool = True) -> "FrameCNN":
        """Switch to train mode, but keep BatchNorm layers whose weights are frozen in eval mode.

        Otherwise the frozen layers would still update their running mean and variance on our
        CCTV batches, which quietly changes the pretrained features.
        """
        super().train(mode)
        if mode:
            for m in self.net.modules():
                if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
                    m.eval()
        return self


def aggregate_frame_scores(scores: np.ndarray, method: str = "mean") -> float:
    """Combine the crime probabilities of the frames of one video into one video score.

    Why aggregate: every frame of a crime video has label 1 during training, even frames where
    nothing happens yet, so single frames are noisy. Averaging (or taking the top ones) lets the
    frames that clearly show the crime decide the video score.

    Args:
        scores: 1-D array of frame probabilities.
        method: "mean", "max" or "top3_mean" (mean of the 3 highest scores). It is chosen on validation.
    """
    scores = np.asarray(scores, dtype=float).ravel()
    if method == "mean":
        return float(scores.mean())
    if method == "max":
        return float(scores.max())
    if method == "top3_mean":
        return float(np.sort(scores)[-3:].mean())
    raise ValueError(f"method must be one of {AGGREGATIONS}, got {method!r}")


class CNNScorer(VideoScorer):
    """Wraps a FrameCNN as a VideoScorer, so evaluation and the app can use it like any other model.

    Input for one video: frames of shape (n_segments, 16, 3, H, W), already normalised
    (the eval transform of crimewatch.datasets). Segment score = mean probability of its 16 frames.
    Video score = the frame probabilities aggregated with `method` (mean, max or top3_mean).

    input_kind = "frames" tells the app (crimewatch.app.pipeline.score_video) to pass normalised
    frames, not ResNet-18 features.
    """

    input_kind: str = "frames"

    def __init__(self, model: FrameCNN, device: torch.device | None = None, method: str = "mean",
                 batch_size: int = 64) -> None:
        """Wrap `model`.

        Args:
            model: a FrameCNN (binary or 14-class).
            device: where to run it; default crimewatch.utils.get_device() (cuda -> mps -> cpu).
            method: how frame probabilities become the video score.
            batch_size: frames per forward pass (keeps memory low on a laptop).
        """
        if method not in AGGREGATIONS:
            raise ValueError(f"method must be one of {AGGREGATIONS}, got {method!r}")
        self.device = device or get_device()
        self.model = model.to(self.device)
        self.method = method
        self.batch_size = batch_size

    @torch.no_grad()
    def _frame_probs(self, x: Any) -> np.ndarray:
        """Return the crime probability of every frame, shape (n_segments, n_frames)."""
        x = torch.as_tensor(x, dtype=torch.float32)
        n_segments, n_frames = x.shape[:2]
        self.model.eval()
        chunks = [self.model(c.to(self.device)).cpu() for c in x.flatten(0, 1).split(self.batch_size)]
        logits = torch.cat(chunks)
        if self.model.n_outputs == 1:
            probs = torch.sigmoid(logits[:, 0])
        else:  # 14 classes: crime probability = 1 - P(Normal), and Normal is index 0
            probs = 1.0 - torch.softmax(logits, dim=1)[:, 0]
        return probs.numpy().reshape(n_segments, n_frames)

    def predict_segments(self, x: Any) -> np.ndarray:
        """Return one crime probability per 16-frame segment (mean of its frame probabilities)."""
        return self._frame_probs(x).mean(axis=1)

    def predict_video(self, x: Any) -> float:
        """Return the video's crime probability: all frame probabilities aggregated with self.method."""
        return aggregate_frame_scores(self._frame_probs(x), self.method)

    def save(self, path: str | Path) -> None:
        """Save the weights and the settings needed to rebuild the network (keep files under 50 MB)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"arch": self.model.arch, "n_outputs": self.model.n_outputs, "dropout": self.model.dropout,
                    "method": self.method, "state_dict": self.model.state_dict()}, path)

    def load(self, path: str | Path) -> None:
        """Load weights saved by save() into this object. The architecture must match."""
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        if ckpt["arch"] != self.model.arch or ckpt["n_outputs"] != self.model.n_outputs:
            raise ValueError(f"checkpoint is {ckpt['arch']} with {ckpt['n_outputs']} outputs, "
                             f"this model is {self.model.arch} with {self.model.n_outputs}")
        self.model.load_state_dict(ckpt["state_dict"])
        self.method = ckpt.get("method", self.method)
