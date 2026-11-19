"""Weak-label multiple-instance learning (MIL) model in the style of Sultani et al. (2018).

The problem it solves: we know whether a VIDEO contains a crime, but not WHEN. MIL treats each video
as a "bag" of segments (32 by default) with one rule:
    a crime video contains at least one crime segment; a normal video contains none.
So the model is trained to make the highest-scoring segment of a crime video beat the highest-scoring
segment of a normal video. It never needs a label per segment, unlike the baseline, which labels
every segment of a crime video as crime (most of them show nothing criminal).

Architecture, loss and default hyperparameters follow:
    Sultani, W., Chen, C. & Shah, M. (2018). Real-world Anomaly Detection in Surveillance Videos. CVPR.
Their network took 4096-d C3D features; ours takes 2048-d I3D features (crimewatch.features.load_i3d)
or 512-d ResNet-18 features, so only the input size differs.

Training (balanced batches of crime and normal bags, early stopping on validation) is in crimewatch.train_mil.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from crimewatch.models.base import VideoScorer
from crimewatch.utils import get_device

I3D_DIM: int = 2048
RESNET18_DIM: int = 512
DROPOUT: float = 0.6        # Sultani et al. (2018)
LAMBDA_SMOOTH: float = 8e-5  # Sultani et al. (2018), lambda_1
LAMBDA_SPARSE: float = 8e-5  # Sultani et al. (2018), lambda_2


class MILNet(nn.Module):
    """Score every segment of a bag: input_dim -> 512 -> 32 -> 1, with ReLU, dropout and a sigmoid.

    The same small network is applied to each segment independently, so a bag can have any number
    of segments (32 in training, as many as the video has at inference).

    Args:
        input_dim: features per segment (2048 for I3D, 512 for ResNet-18).
        dropout: dropout probability after each hidden layer.
    """

    def __init__(self, input_dim: int = I3D_DIM, dropout: float = DROPOUT) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.dropout = dropout
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 32), nn.Dropout(dropout),
            nn.Linear(32, 1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, n_segments, input_dim) -> (batch, n_segments) scores between 0 and 1."""
        return self.net(x).squeeze(-1)


def mil_ranking_loss(crime_scores: torch.Tensor, normal_scores: torch.Tensor,
                     lambda_smooth: float = LAMBDA_SMOOTH, lambda_sparse: float = LAMBDA_SPARSE) -> torch.Tensor:
    """MIL ranking loss of Sultani et al. (2018), averaged over pairs of (crime bag, normal bag).

    For one crime bag a and one normal bag n, with segment scores s:
        ranking     max(0, 1 - max_i s_a(i) + max_i s_n(i))
                    the most suspicious crime segment must beat the most suspicious normal one by 1.
        smoothness  lambda_smooth * sum_i (s_a(i) - s_a(i+1))^2
                    neighbouring segments score alike: a crime does not flicker on and off.
        sparsity    lambda_sparse * sum_i s_a(i)
                    crimes are short, so most segments of a crime video should still score low.
    Smoothness and sparsity only apply to crime bags: a normal bag is already pushed down by the ranking term.

    Args:
        crime_scores: (batch, n_segments) scores of crime bags.
        normal_scores: (batch, n_segments) scores of normal bags, paired row by row with crime_scores.
        lambda_smooth, lambda_sparse: weights of the two constraints.

    Returns:
        Scalar loss.
    """
    if crime_scores.shape[0] != normal_scores.shape[0]:
        raise ValueError(f"need as many crime bags as normal bags, got {crime_scores.shape[0]} and {normal_scores.shape[0]}")
    ranking = torch.relu(1.0 - crime_scores.max(dim=1).values + normal_scores.max(dim=1).values)
    smoothness = ((crime_scores[:, 1:] - crime_scores[:, :-1]) ** 2).sum(dim=1)
    sparsity = crime_scores.sum(dim=1)
    return (ranking + lambda_smooth * smoothness + lambda_sparse * sparsity).mean()


class MILScorer(VideoScorer):
    """Wrap a MILNet in the shared VideoScorer interface. Video score = max over segments (the MIL rule).

    Args:
        model: a MILNet.
        device: where to run it; default crimewatch.utils.get_device() (cuda -> mps -> cpu).
    """

    def __init__(self, model: MILNet, device: torch.device | None = None) -> None:
        self.device = device or get_device()
        self.model = model.to(self.device)

    @property
    def input_kind(self) -> str:
        """What the app must pass: ResNet-18 "features" it can compute, or "i3d", which it cannot."""
        return "features" if self.model.input_dim == RESNET18_DIM else "i3d"

    @torch.no_grad()
    def predict_segments(self, x: Any) -> np.ndarray:
        """Crime score of each segment of one video.

        Args:
            x: (n_segments, input_dim), or per-frame features (n_segments, 16, input_dim) as the app
                passes them; frames are then averaged per segment.

        Returns:
            (n_segments,) float array in [0, 1].
        """
        x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        if x.ndim == 3:
            x = x.mean(dim=1)
        if x.ndim != 2 or x.shape[1] != self.model.input_dim:
            raise ValueError(f"expected (n_segments, {self.model.input_dim}), got {tuple(x.shape)}")
        self.model.eval()
        return self.model(x.unsqueeze(0).to(self.device))[0].cpu().numpy()

    def save(self, path: str | Path) -> None:
        """Save the weights and what is needed to rebuild the network."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"input_dim": self.model.input_dim, "dropout": self.model.dropout,
                    "state_dict": self.model.state_dict()}, path)

    def load(self, path: str | Path) -> None:
        """Load weights saved by save(). The input size must match this model's."""
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        if ckpt["input_dim"] != self.model.input_dim:
            raise ValueError(f"checkpoint takes {ckpt['input_dim']}-d input, this model takes {self.model.input_dim}")
        self.model.load_state_dict(ckpt["state_dict"])
