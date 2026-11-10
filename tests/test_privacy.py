"""Tests for crimewatch.privacy on synthetic noise images (no real faces, no real data)."""

import numpy as np
import pytest

from crimewatch import privacy

BOX = np.array([[40, 30, 50, 60]])  # x, y, w, h


@pytest.fixture
def image() -> np.ndarray:
    """A 600x800 RGB noise image: large enough to skip strict mode's low-resolution rule."""
    return np.random.default_rng(42).integers(0, 256, size=(600, 800, 3), dtype=np.uint8)


@pytest.fixture
def fake_detector(monkeypatch):
    """Pretend the detector found one face at BOX, so tests do not depend on the ONNX model."""
    monkeypatch.setattr(privacy, "detect_faces", lambda img: BOX)


def _changed(a: np.ndarray, b: np.ndarray) -> float:
    """Share of pixels that differ between two images."""
    return float(np.any(a != b, axis=-1).mean()) if a.ndim == 3 else float((a != b).mean())


@pytest.mark.parametrize("method", ["pixelate", "gaussian"])
def test_blur_regions_changes_only_the_enlarged_box(image, method):
    out = privacy.blur_regions(image, BOX, method=method, margin=0.25)
    assert out.shape == image.shape and out.dtype == image.dtype
    x0, y0, x1, y1 = privacy._expand_box(BOX[0], 0.25, *image.shape[:2])
    assert (x0, y0, x1, y1) == (27, 15, 103, 105)  # ceil(25 % of 50) = 13 and 25 % of 60 = 15 added on each side
    assert _changed(out[y0:y1, x0:x1], image[y0:y1, x0:x1]) > 0.9
    outside = np.ones(image.shape[:2], dtype=bool)
    outside[y0:y1, x0:x1] = False
    assert np.array_equal(out[outside], image[outside])


def test_box_at_the_edge_is_clipped(image):
    out = privacy.blur_regions(image, [[780, 590, 50, 50]])
    assert out.shape == image.shape
    assert _changed(out[580:, 760:], image[580:, 760:]) > 0.5


def test_input_is_not_modified(image, fake_detector):
    before = image.copy()
    privacy.blur_faces(image, strict=False)
    assert np.array_equal(image, before)


def test_blur_faces_uses_detected_boxes(image, fake_detector):
    out = privacy.blur_faces(image, strict=True)  # a face was "found", so only the box is blurred
    assert _changed(out[40:80, 50:80], image[40:80, 50:80]) > 0.9
    assert np.array_equal(out[300:, 400:], image[300:, 400:])


def test_strict_blurs_whole_frame_when_no_face(image, monkeypatch):
    monkeypatch.setattr(privacy, "detect_faces", lambda img: np.zeros((0, 4), dtype=int))
    assert _changed(privacy.blur_faces(image, strict=True), image) > 0.9
    assert np.array_equal(privacy.blur_faces(image, strict=False), image)


def test_strict_blurs_whole_low_resolution_frame(fake_detector):
    small = np.random.default_rng(0).integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    out = privacy.blur_faces(small)  # strict is the default
    assert out.shape == small.shape
    assert _changed(out, small) > 0.9


def test_greyscale_image_is_supported(fake_detector):
    gray = np.random.default_rng(1).integers(0, 256, size=(600, 800), dtype=np.uint8)
    out = privacy.blur_faces(gray, method="gaussian", strict=False)
    assert out.shape == gray.shape and _changed(out[40:80, 50:80], gray[40:80, 50:80]) > 0.9


def test_blur_video_frames_keeps_count_and_shape(fake_detector):
    frames = [np.full((224, 224, 3), i * 20, dtype=np.uint8) for i in range(5)]
    out = privacy.blur_video_frames(frames, method="pixelate")
    assert len(out) == 5 and all(o.shape == f.shape for o, f in zip(out, frames))


def test_bad_inputs_raise(image):
    with pytest.raises(ValueError):
        privacy.blur_faces(image.astype(np.float32))
    with pytest.raises(ValueError):
        privacy.blur_regions(image, BOX, method="mosaic")


def test_real_detector_runs_on_an_image_without_faces():
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    boxes = privacy.detect_faces(blank)
    assert boxes.shape == (0, 4)
