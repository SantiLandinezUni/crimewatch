"""Tests for crimewatch.models.base.VideoScorer, using a tiny dummy model."""

import numpy as np
import pytest

from crimewatch.models.base import VideoScorer


class ConstantScorer(VideoScorer):
    """Dummy model that returns the input itself as the segment scores."""

    def predict_segments(self, x):
        return np.asarray(x, dtype=float)

    def save(self, path):
        np.save(path, np.array([1.0]))

    def load(self, path):
        np.load(path)


def test_base_class_cannot_be_instantiated():
    with pytest.raises(TypeError):
        VideoScorer()


def test_subclass_missing_methods_cannot_be_instantiated():
    class Incomplete(VideoScorer):
        def predict_segments(self, x):
            return np.zeros(1)

    with pytest.raises(TypeError):
        Incomplete()  # save and load are missing


def test_predict_video_is_max_of_segments():
    model = ConstantScorer()
    score = model.predict_video([0.1, 0.9, 0.3])
    assert isinstance(score, float)
    assert score == pytest.approx(0.9)


def test_save_and_load_roundtrip(tmp_path):
    model = ConstantScorer()
    path = tmp_path / "model.npy"
    model.save(path)
    model.load(path)
    assert path.exists()
