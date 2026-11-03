"""The common interface every CrimeWatch model implements, so evaluation and the app treat all models the same way."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


class VideoScorer(ABC):
    """Base class for every model: it scores the segments of ONE video with a crime probability.

    A video is cut into segments of 16 frames (8 seconds at 2 fps). A model gives each segment a
    probability of crime, and the video's score is the highest segment score by default: one crime
    anywhere in the video is enough to flag it.

    It is a plain Python class, not a torch nn.Module, so the scikit-learn baseline can subclass it too.
    A PyTorch model keeps its network as an attribute (e.g. self.net) and wraps it in these methods.

    A subclass must implement predict_segments, save and load. Example:

        class MeanFeatureBaseline(VideoScorer):
            def __init__(self, clf):
                self.clf = clf                                  # e.g. a fitted LogisticRegression
            def predict_segments(self, x):
                return self.clf.predict_proba(x)[:, 1]          # x: (n_segments, n_features)
            def save(self, path):
                joblib.dump(self.clf, path)
            def load(self, path):
                self.clf = joblib.load(path)
    """

    @abstractmethod
    def predict_segments(self, x: Any) -> np.ndarray:
        """Return the crime probability of each segment of one video.

        Args:
            x: the input for one video. Its format is defined by the subclass, for example
                frames of shape (n_segments, 16, 3, 224, 224) or features of shape (n_segments, 512).

        Returns:
            A float array of shape (n_segments,) with values between 0 and 1.
        """

    def predict_video(self, x: Any) -> float:
        """Return the crime probability of the whole video: the maximum over its segments.

        Override it only if the method defines the video score differently (e.g. a model that
        classifies the whole video directly).

        Args:
            x: the input for one video, in the same format as predict_segments.

        Returns:
            A probability between 0 and 1.
        """
        return float(np.max(self.predict_segments(x)))

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Save the trained model (weights or fitted estimator) to path, e.g. in results/checkpoints/."""

    @abstractmethod
    def load(self, path: str | Path) -> None:
        """Load the trained model from path into this object, replacing its current weights."""
