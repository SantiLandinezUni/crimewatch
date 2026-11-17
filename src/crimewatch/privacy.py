"""Face blurring: every frame shown in a notebook, figure, the app or slides goes through blur_faces first.

Privacy scope of this module (a privacy-preserving measure, aligned with GDPR data protection principles):
    Faces are *detected* only to find the pixels that must be hidden. Nothing here recognises,
    identifies, compares, embeds, tracks or stores a face or a person. Detected boxes are used
    once to blur the frame and are then thrown away.

How it works:
    1. A face detector returns boxes (x, y, w, h). The main detector is YuNet (OpenCV Model Zoo,
       MIT licence; Wu, Peng & Yu, Machine Intelligence Research 2023), a ~230 KB ONNX model
       bundled in src/crimewatch/assets/. If that file is missing or cannot be loaded, we fall
       back to OpenCV's bundled Haar cascade (Viola & Jones, CVPR 2001).
    2. Each box is enlarged by ``margin`` (hair, ears and chin can also identify someone) and
       pixelated or Gaussian-blurred.
    3. ``strict=True`` (the default): CCTV faces are often a few pixels wide, so detectors miss
       them. If the frame is low resolution, or no face is found, the WHOLE frame is pixelated.
       We prefer hiding too much over showing one identifiable face.

Images are NumPy arrays of shape (H, W, 3) in RGB order (as PIL / matplotlib / our frame
loaders use) or (H, W) greyscale, dtype uint8. The input is never modified in place.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Literal

import cv2
import numpy as np

Method = Literal["pixelate", "gaussian"]

# YuNet weights from the OpenCV Model Zoo (MIT licence), see src/crimewatch/assets/README.md.
YUNET_PATH: Path = Path(__file__).resolve().parent / "assets" / "face_detection_yunet_2023mar.onnx"
# Haar cascade shipped inside the opencv-python package (BSD licence).
HAAR_PATH: Path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"

# Low thresholds on purpose: a missed face (privacy leak) is worse than blurring a bit of wall.
YUNET_SCORE_THRESHOLD: float = 0.5
HAAR_MIN_NEIGHBORS: int = 3

FACE_BLOCKS: int = 6     # a pixelated face becomes ~6x6 blocks: too coarse to recognise
FRAME_BLOCKS: int = 32   # strict mode: the short side of the frame becomes ~32 blocks (scene still readable)
MIN_SIDE: int = 480      # strict mode: frames whose short side is below this are fully pixelated


@lru_cache(maxsize=1)
def _load_detector() -> tuple[str, object]:
    """Load the face detector once and reuse it (cached).

    Returns:
        ("yunet", cv2.FaceDetectorYN) if the bundled ONNX file loads, else ("haar", cv2.CascadeClassifier).
    """
    if YUNET_PATH.exists():
        try:
            # Input size is a placeholder; detect_faces sets the real size for every image.
            yunet = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), YUNET_SCORE_THRESHOLD)
            return "yunet", yunet
        except cv2.error:
            pass
    haar = cv2.CascadeClassifier(str(HAAR_PATH))
    if haar.empty():
        raise RuntimeError(f"No face detector available: could not load {YUNET_PATH} or {HAAR_PATH}")
    return "haar", haar


def _check_image(image: np.ndarray) -> None:
    """Raise ValueError unless image is a uint8 array of shape (H, W) or (H, W, 3)."""
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("image must be a uint8 NumPy array (0-255); un-normalise tensors first")
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
        raise ValueError(f"image must have shape (H, W) or (H, W, 3), got {image.shape}")


def detect_faces(image: np.ndarray) -> np.ndarray:
    """Find face boxes in an image. Used only to decide which pixels to blur, never to identify anyone.

    Args:
        image: uint8 array, (H, W, 3) RGB or (H, W) greyscale.

    Returns:
        int array of shape (N, 4) with one (x, y, w, h) box per face; shape (0, 4) if none.
    """
    _check_image(image)
    kind, detector = _load_detector()
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # OpenCV models expect BGR

    if kind == "yunet":
        h, w = bgr.shape[:2]
        detector.setInputSize((w, h))
        _, faces = detector.detect(bgr)
        if faces is None:
            return np.zeros((0, 4), dtype=int)
        # Each row: x, y, w, h, 5 landmarks (10 numbers), score. We keep only the box.
        return np.round(faces[:, :4]).astype(int)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    boxes = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=HAAR_MIN_NEIGHBORS, minSize=(12, 12))
    return np.asarray(boxes, dtype=int).reshape(-1, 4)


def _expand_box(box: Iterable[int], margin: float, height: int, width: int) -> tuple[int, int, int, int]:
    """Grow a box by ``margin`` of its size on every side and clip it to the image.

    The margin is rounded UP, so a box is never enlarged by less than asked.

    Returns:
        (x0, y0, x1, y1) pixel corners, with x1/y1 exclusive.
    """
    x, y, w, h = (int(v) for v in box)
    dx, dy = math.ceil(w * margin), math.ceil(h * margin)
    x0, y0 = max(0, x - dx), max(0, y - dy)
    x1, y1 = min(width, x + w + dx), min(height, y + h + dy)
    return x0, y0, x1, y1


def _pixelate(region: np.ndarray, blocks: int) -> np.ndarray:
    """Shrink a region to about ``blocks`` cells on its short side, then scale it back up with hard edges."""
    h, w = region.shape[:2]
    scale = blocks / min(h, w)
    small_w, small_h = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(region, (small_w, small_h), interpolation=cv2.INTER_AREA)  # average each block
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)             # blocky upscale


def _gaussian(region: np.ndarray, blocks: int) -> np.ndarray:
    """Gaussian-blur a region with a kernel about as wide as one pixelation block, times two."""
    h, w = region.shape[:2]
    k = max(3, (2 * min(h, w)) // blocks) | 1  # kernel size must be odd
    return cv2.GaussianBlur(region, (k, k), 0)


def _blur(region: np.ndarray, method: Method, blocks: int) -> np.ndarray:
    """Apply the chosen anonymisation method to one region."""
    if method == "pixelate":
        return _pixelate(region, blocks)
    if method == "gaussian":
        return _gaussian(region, blocks)
    raise ValueError(f"method must be 'pixelate' or 'gaussian', got {method!r}")


def blur_regions(image: np.ndarray, boxes: np.ndarray, method: Method = "pixelate",
                 margin: float = 0.25) -> np.ndarray:
    """Blur the given (x, y, w, h) boxes, each enlarged by ``margin``. Returns a new image.

    Args:
        image: uint8 array, (H, W, 3) or (H, W).
        boxes: array-like of shape (N, 4) with (x, y, w, h) boxes.
        method: "pixelate" (default) or "gaussian".
        margin: fraction of the box width/height added on every side (0.25 = 25 %).

    Returns:
        A copy of image with the same shape and dtype and the boxes anonymised.
    """
    _check_image(image)
    out = image.copy()
    height, width = image.shape[:2]
    for box in np.asarray(boxes).reshape(-1, 4):
        x0, y0, x1, y1 = _expand_box(box, margin, height, width)
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue  # box entirely outside the image
        out[y0:y1, x0:x1] = _blur(out[y0:y1, x0:x1], method, FACE_BLOCKS)
    return out


def blur_whole_frame(image: np.ndarray, method: Method = "pixelate") -> np.ndarray:
    """Anonymise the entire frame (used by strict mode). Shapes and actions stay visible, faces do not."""
    _check_image(image)
    return _blur(image.copy(), method, FRAME_BLOCKS)


def blur_faces(image: np.ndarray, method: Method = "pixelate", margin: float = 0.25,
               strict: bool = True, min_side: int = MIN_SIDE) -> np.ndarray:
    """Return a copy of a frame in which every detected face is strongly blurred.

    Face detection is used ONLY to locate pixels to hide. This function never recognises or
    identifies anyone, and it does not keep the detected boxes.

    With ``strict=True`` (default) the whole frame is pixelated when the frame's short side is
    below ``min_side`` or when no face is found, because CCTV faces are often too small for any
    detector. Our 224x224 training frames are therefore always fully pixelated in strict mode.

    Args:
        image: uint8 array, (H, W, 3) RGB or (H, W) greyscale.
        method: "pixelate" (default, irreversible and visibly anonymised) or "gaussian".
        margin: fraction of each face box added on every side before blurring.
        strict: if True, fall back to blurring the whole frame (see above).
        min_side: strict mode treats frames with min(H, W) < min_side as low resolution.

    Returns:
        A new array with the same shape and dtype as image.
    """
    _check_image(image)
    if strict and min(image.shape[:2]) < min_side:
        return blur_whole_frame(image, method)  # too small to trust detection: skip it
    boxes = detect_faces(image)
    if strict and len(boxes) == 0:
        return blur_whole_frame(image, method)
    return blur_regions(image, boxes, method=method, margin=margin)


def blur_video_frames(frames: Iterable[np.ndarray], **kwargs) -> list[np.ndarray]:
    """Apply blur_faces to every frame of a clip (for the app). The detector is loaded once and reused.

    Args:
        frames: iterable of uint8 frames, e.g. the output of a frame loader.
        **kwargs: passed to blur_faces (method, margin, strict, min_side).

    Returns:
        A list with one anonymised frame per input frame, in the same order.
    """
    return [blur_faces(frame, **kwargs) for frame in frames]
