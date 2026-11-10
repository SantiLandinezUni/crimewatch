"""DummyScorer: a stand-in model with random but smooth scores, so the app works before any model is trained.

DEMO - not a real model. Its scores mean NOTHING. They only exist so the dashboard can be built and
shown end to end today; the trained models replace it later through the same VideoScorer interface.

How the scores are made, for one clip:
    1. A random generator is seeded from a checksum of the clip's own features, so the same clip
       always gets the same curve (reproducible demo and screenshots on the same machine).
    2. An AR(1) series z[t] = 0.85 * z[t-1] + noise moves up and down but always comes back towards
       its mean (a plain random walk could drift and stay at 0 or 1 for a whole long clip).
    3. A moving average over 3 segments smooths it, and a sigmoid squashes it into (0, 1).
"""

import zlib
from pathlib import Path

import numpy as np

from crimewatch.models.base import VideoScorer

DEMO_LABEL: str = "DEMO - not a real model"


class DummyScorer(VideoScorer):
    """Random but smooth segment scores in the VideoScorer interface (DEMO - not a real model).

    Attributes:
        input_kind: "features": predict_segments receives the ResNet-18 features of one clip with shape
            (n_segments, 16, 512), the same input the feature-based models will get.
        name: label shown in the app, always with the DEMO warning.
    """

    input_kind: str = "features"
    name: str = f"{DEMO_LABEL} (DummyScorer)"  # warning first: long names are cut off in the selector

    def __init__(self, memory: float = 0.85, noise: float = 0.9, offset: float = -1.2, window: int = 3) -> None:
        """Set the shape of the random curve.

        Args:
            memory: how much of the previous value is kept (0 = white noise, close to 1 = slow waves).
            noise: standard deviation of the random step added at each segment.
            offset: mean before the sigmoid; negative, so most segments stay below 0.5.
            window: number of segments in the moving average (odd).
        """
        self.memory, self.noise, self.offset, self.window = memory, noise, offset, window

    def predict_segments(self, x: np.ndarray) -> np.ndarray:
        """Return one random but smooth "score" per segment, between 0 and 1 (NOT a crime probability).

        Args:
            x: features of one clip, shape (n_segments, ...). Only its length and bytes are used.

        Returns:
            float array of shape (n_segments,).
        """
        x = np.ascontiguousarray(x)
        rng = np.random.default_rng(zlib.crc32(x.tobytes()))  # same clip -> same seed -> same curve
        z = np.empty(len(x))
        z[0] = rng.normal(0, self.noise)
        for t in range(1, len(x)):
            z[t] = self.memory * z[t - 1] + rng.normal(0, self.noise)
        half = self.window // 2
        padded = np.pad(z, half, mode="edge")  # repeat the end values so the average keeps the length
        smooth = np.convolve(padded, np.ones(self.window) / self.window, mode="valid")
        return 1 / (1 + np.exp(-(smooth + self.offset)))

    def save(self, path: str | Path) -> None:
        """Nothing to save: the DummyScorer has no weights."""

    def load(self, path: str | Path) -> None:
        """Nothing to load: the DummyScorer has no weights."""
