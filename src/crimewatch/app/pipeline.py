"""Logic of the operator dashboard: score uploaded clips, rank them and prepare what the app shows.

Nothing here imports Streamlit, so every step is tested in tests/test_app.py; streamlit_app.py only
lays out the page.

For one clip, score_video:
    1. reads the clip's length with ffprobe and refuses clips longer than MAX_CLIP_SECONDS, before
       doing any work (some UCF videos are hours long);
    2. in a temporary folder: extracts 2 fps 224x224 frames (crimewatch.frames), builds the input the
       model expects (its attribute input_kind), cuts it into segments of 16 frames (8 s) and asks the
       model for one crime probability per segment. Two inputs exist:
         "features": ResNet-18 features of each frame (crimewatch.features), e.g. the DummyScorer;
         "frames":   the frames themselves, normalised exactly as in training
                     (crimewatch.datasets.build_frame_transform(train=False)), for the frame CNN;
    3. takes 3 frames of the most suspicious segment and blurs them with crimewatch.privacy.blur_faces
       in strict mode (UCF frames are below 480 px, so they are always fully pixelated);
    4. deletes the temporary folder. Only the scores and the blurred frames leave the function.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image

from crimewatch import config, frames, privacy, viz
from crimewatch.app.dummy import DummyScorer
from crimewatch.datasets import build_frame_transform
from crimewatch.features import extract_video_features, load_resnet18
from crimewatch.models.base import VideoScorer
from crimewatch.models.cnn import CNNScorer, FrameCNN
from crimewatch.share import evenly_spaced_indices
from crimewatch.utils import get_device

plt = viz.plt  # matplotlib with the shared report style (Agg backend: draws without a screen)

MAX_CLIP_SECONDS: float = 600.0                           # 10 minutes
SEGMENT_SECONDS: float = config.SEGMENT_LEN / config.FPS  # 16 frames at 2 fps = 8 s
N_KEYFRAMES: int = 3
DEMO_MODEL: str = DummyScorer.name
DEFAULT_THRESHOLD: float = 0.5
REVIEW_FLAG: str = "⚠ Review first"
PROB_FORMAT: str = "%.2f"  # how a crime probability is shown, in the table and in the clip headers
INPUT_KINDS: tuple[str, str] = ("features", "frames")
CNN_MODEL: str = "cnn_efficientnet_b0_binary"  # the app's default model (MODEL_LOADERS, at the bottom)


class ClipTooLongError(ValueError):
    """Raised when a clip is longer than the app accepts."""


@dataclass
class ClipResult:
    """Everything the app shows for one clip. It holds no raw footage: the keyframes are already blurred.

    Attributes:
        name: file name of the clip.
        duration_s: length of the clip in seconds.
        segments: one row per segment with columns segment_idx, start_sec, end_sec, score.
        video_score: crime probability of the whole clip (max over segments by default).
        top_segment: segment_idx of the highest score.
        keyframes: (time in seconds, blurred RGB uint8 image) for 3 frames of the top segment.
    """

    name: str
    duration_s: float
    segments: pd.DataFrame
    video_score: float
    top_segment: int
    keyframes: list[tuple[float, np.ndarray]]


# ---------------------------------------------------------------- small helpers

def missing_tools() -> list[str]:
    """Return the video tools the pipeline needs but cannot find (ffmpeg, ffprobe); empty if all are there.

    They come with the conda env, so they are missing when the app is started without
    `conda activate crimewatch`.
    """
    return [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]


def format_time(seconds: float) -> str:
    """Write a time as m:ss (e.g. 75.4 -> '1:15'), or h:mm:ss from one hour on."""
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def clip_duration(video_path: str | Path) -> float:
    """Return the clip's length in seconds with ffprobe (from the frame count if the container has no duration)."""
    meta = frames.read_video_metadata(video_path)
    if meta["duration_s"] > 0:
        return meta["duration_s"]
    return meta["n_frames"] / meta["orig_fps"] if meta["orig_fps"] else 0.0


def check_length(video_path: str | Path, max_seconds: float = MAX_CLIP_SECONDS) -> float:
    """Return the clip's length, or raise ClipTooLongError with a message the operator can act on."""
    duration = clip_duration(video_path)
    if duration > max_seconds:
        raise ClipTooLongError(
            f"{Path(video_path).name} is {format_time(duration)} long; the prototype accepts clips up to "
            f"{format_time(max_seconds)}. Cut the part around the time of interest and upload that.")
    return duration


def make_segments(features: np.ndarray, seg_len: int = config.SEGMENT_LEN) -> np.ndarray:
    """Cut per-frame features of shape (n_frames, d) into segments of shape (n_segments, seg_len, d).

    The last segment is padded by repeating the last frame (the project's rule for short videos): a
    20-frame clip gives frames 0-15, then frames 16-19 plus 12 copies of frame 19.

    Raises:
        ValueError: if there are no frames.
    """
    if len(features) == 0:
        raise ValueError("the clip has no frames")
    n_segments = math.ceil(len(features) / seg_len)
    pad = n_segments * seg_len - len(features)
    padded = np.concatenate([features, np.repeat(features[-1:], pad, axis=0)])
    return padded.reshape(n_segments, seg_len, *features.shape[1:])


def segment_table(scores: np.ndarray, duration_s: float) -> pd.DataFrame:
    """Turn segment scores into the segments table: segment_idx, start_sec, end_sec, score.

    Each segment covers 8 s; the last one ends at the end of the clip (at least one frame long).
    """
    idx = np.arange(len(scores))
    start = idx * SEGMENT_SECONDS
    end = np.maximum(np.minimum(start + SEGMENT_SECONDS, duration_s), start + 1 / config.FPS)
    return pd.DataFrame({"segment_idx": idx, "start_sec": start, "end_sec": np.round(end, 3),
                         "score": np.asarray(scores, dtype=float)})


def load_frames(frame_dir: str | Path) -> np.ndarray:
    """Read a clip's JPEG frames as the frame CNN saw them in training, shape (n_frames, 3, 224, 224).

    Each frame goes through build_frame_transform(train=False) from crimewatch.datasets, the same eval
    transform train_cnn.py used to score the val and test videos: resize to 224 x 224 (already the
    size of the extracted frames), then ImageNet normalisation.

    Raises:
        ValueError: if the folder has no frames.
    """
    paths = sorted(Path(frame_dir).glob("*.jpg"))
    if not paths:
        raise ValueError("the clip has no frames")
    transform = build_frame_transform(train=False)
    out = []
    for path in paths:
        with Image.open(path) as img:
            out.append(transform(img.convert("RGB")).numpy())
    return np.stack(out)


def video_score_of(scorer: VideoScorer, x: np.ndarray, scores: np.ndarray) -> float:
    """The clip's crime probability: max of the segment scores, unless the model defines its own.

    Both shortcuts give the same number as scorer.predict_video(x) without running the network a second time:
      - the default predict_video is the max over segments;
      - a CNNScorer with method "mean" averages all frame probabilities. Every segment holds exactly 16
        frames (the last one is padded), so the mean of the segment means IS the mean over all frames.
    Any other model that overrides predict_video is asked directly.
    """
    if type(scorer).predict_video is VideoScorer.predict_video:
        return float(np.max(scores))
    if isinstance(scorer, CNNScorer) and scorer.method == "mean":
        return float(np.mean(scores))
    return float(scorer.predict_video(x))


def blurred_keyframes(frame_dir: str | Path, segment_idx: int, n: int = N_KEYFRAMES) -> list[tuple[float, np.ndarray]]:
    """Return n evenly spaced frames of one segment, each passed through privacy.blur_faces (strict mode).

    This is the ONLY place where the app reads frames for display, so no unblurred frame can reach the page.

    Args:
        frame_dir: folder with the clip's JPEG frames (000001.jpg, ...).
        segment_idx: which segment to take the frames from.
        n: number of frames.

    Returns:
        List of (time in seconds, blurred RGB uint8 image).
    """
    paths = sorted(Path(frame_dir).glob("*.jpg"))
    first = segment_idx * config.SEGMENT_LEN
    in_segment = paths[first:first + config.SEGMENT_LEN]
    keyframes = []
    for i in evenly_spaced_indices(len(in_segment), n):
        with Image.open(in_segment[i]) as img:
            raw = np.asarray(img.convert("RGB"))
        keyframes.append(((first + i) / config.FPS, privacy.blur_faces(raw, strict=True)))
    return keyframes


# ---------------------------------------------------------------- one clip

def score_video(video_path: str | Path, scorer: VideoScorer, *, backbone: torch.nn.Module | None = None,
                device: torch.device | None = None, max_seconds: float = MAX_CLIP_SECONDS) -> ClipResult:
    """Score every 8-second segment of one clip and prepare what the app shows for it.

    Args:
        video_path: the clip (mp4 or avi, anything ffmpeg reads).
        scorer: any VideoScorer. Its attribute input_kind says what predict_segments expects:
            "features" (ResNet-18 features, shape (n_segments, 16, 512); the default) or
            "frames" (normalised frames, shape (n_segments, 16, 3, 224, 224)).
        backbone: ResNet-18 from crimewatch.features.load_resnet18, already on `device`, used only for
            "features". The app passes a cached one; if None, the pretrained network is loaded here.
        device: where to run the backbone (default: crimewatch.utils.get_device()). A frames model
            runs on its own device.
        max_seconds: longest clip accepted.

    Returns:
        ClipResult with the segment scores, the video score and 3 blurred keyframes of the top segment.

    Raises:
        ClipTooLongError: if the clip is longer than max_seconds (checked before any extraction).
        NotImplementedError: if the scorer needs an input the app cannot build yet.
    """
    video_path = Path(video_path)
    duration = check_length(video_path, max_seconds)
    kind = getattr(scorer, "input_kind", "features")
    if kind not in INPUT_KINDS:
        raise NotImplementedError(f"The app can build {INPUT_KINDS} inputs, not {kind!r}")
    if kind == "features":
        device = device or get_device()
        if backbone is None:
            backbone = load_resnet18().to(device)

    with tempfile.TemporaryDirectory(prefix="crimewatch_") as tmp:  # deleted at the end of the block
        frames.extract_frames(video_path, tmp)
        frame_dir = Path(tmp) / video_path.stem
        if kind == "features":
            x = make_segments(extract_video_features(backbone, frame_dir, device))
        else:
            x = make_segments(load_frames(frame_dir))
        scores = np.asarray(scorer.predict_segments(x), dtype=float).reshape(-1)
        top = int(np.argmax(scores))
        keyframes = blurred_keyframes(frame_dir, top)

    return ClipResult(name=video_path.name, duration_s=duration, segments=segment_table(scores, duration),
                      video_score=video_score_of(scorer, x, scores), top_segment=top, keyframes=keyframes)


# ---------------------------------------------------------------- several clips

def sort_clips(clips: list[ClipResult]) -> list[ClipResult]:
    """Clips from the highest to the lowest crime probability (ties: by name), the order operators review them."""
    return sorted(clips, key=lambda c: (-c.video_score, c.name))


def rank_clips(clips: list[ClipResult], threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    """The main table of the app: one row per clip, the most likely crime first.

    The "Review first" flag is written as text, not only as a colour, so it is readable for everyone.

    Args:
        clips: results of score_video.
        threshold: clips with a crime probability at or above it are flagged.

    Returns:
        DataFrame with columns Rank, Clip, Crime probability, Review first, Most suspicious part, Length.
    """
    rows = []
    for rank, clip in enumerate(sort_clips(clips), start=1):
        top = clip.segments.iloc[clip.top_segment]
        rows.append({
            "Rank": rank,
            "Clip": clip.name,
            "Crime probability": clip.video_score,  # full precision: rounded only when shown (PROB_FORMAT)
            "Review first": REVIEW_FLAG if clip.video_score >= threshold else "—",
            "Most suspicious part": f"{format_time(top.start_sec)}–{format_time(top.end_sec)}",
            "Length": format_time(clip.duration_s),
        })
    return pd.DataFrame(rows, columns=["Rank", "Clip", "Crime probability", "Review first",
                                       "Most suspicious part", "Length"])


def clip_header(rank: int, clip: ClipResult, threshold: float = DEFAULT_THRESHOLD) -> str:
    """Title of a clip's detail box, e.g. '1. camera_C.mp4: ⚠ Review first · crime probability 0.87'.

    The probability is formatted with PROB_FORMAT, the same format as the ranking table, so both always
    show the same number (rounding twice, e.g. 0.8451 -> 0.845 -> 0.84, could make them disagree).
    """
    flag = f"{REVIEW_FLAG} · " if clip.video_score >= threshold else ""
    return f"{rank}. {clip.name}: {flag}crime probability {PROB_FORMAT % clip.video_score}"


def timeline_figure(clip: ClipResult, threshold: float = DEFAULT_THRESHOLD) -> plt.Figure:
    """Segment scores of one clip over time, with the threshold line and the top segment highlighted.

    Same look as crimewatch.viz.plot_segment_timeline (Okabe-Ito colours, step line), but nothing is
    saved to disk: the app only displays it.
    """
    df = clip.segments
    top = df.iloc[clip.top_segment]
    fig, ax = plt.subplots(figsize=(9.0, 3.2))
    ax.axvspan(top.start_sec, top.end_sec, color=viz.PALETTE[1], alpha=0.3, linewidth=0,
               label=f"Most suspicious part ({format_time(top.start_sec)}–{format_time(top.end_sec)})")
    # Each segment's score holds from its start to its end: a step line, closed at the last end.
    x = np.append(df["start_sec"].to_numpy(), df["end_sec"].iloc[-1])
    y = np.append(df["score"].to_numpy(), df["score"].iloc[-1])
    ax.step(x, y, where="post", label="Segment score", **viz.style_for(0))
    ax.axhline(threshold, color=viz.GREY, linestyle="--", linewidth=1.2, label=f"Threshold = {threshold:.2f}")
    ax.set_xlim(0, x[-1])
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Crime probability over time: {clip.name}")
    ax.set_xlabel("Time in clip (s)")
    ax.set_ylabel("Crime probability")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3)  # below the axes: never covers a peak
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- models

class ModelNotReadyError(FileNotFoundError):
    """A model the app knows, but whose checkpoint or results files are not on this computer.

    The message tells the operator how to get them, so the app can show it instead of crashing.
    """


def load_frame_cnn(checkpoint: Path, results_folder: Path, device: torch.device | None = None) -> CNNScorer:
    """Load the fine-tuned frame CNN (crimewatch.models.cnn, trained by train_cnn.py) for the app.

    The settings come from the training run's results/<model>/config.json, not from guesses:
    arch, dropout and the aggregation (how frame probabilities become the clip score) chosen on
    validation. The weights come from the checkpoint, so nothing is downloaded (pretrained=False).

    Args:
        checkpoint: results/checkpoints/<model>.pt, saved by CNNScorer.save.
        results_folder: results/<model>/ with config.json.
        device: where to run it; default crimewatch.utils.get_device() (cuda -> mps -> cpu).

    Raises:
        ValueError: if the run was not binary, or config.json and the checkpoint disagree.
    """
    settings = json.loads((results_folder / "config.json").read_text())
    if settings.get("task") != "binary":
        raise ValueError(f"the app needs a binary model, {results_folder.name} is {settings.get('task')!r}")
    model = FrameCNN(settings["arch"], n_outputs=1, dropout=settings["dropout"], pretrained=False)
    scorer = CNNScorer(model, device=device, method=settings["aggregation"])
    scorer.load(checkpoint)  # raises ValueError if the checkpoint is another architecture
    if scorer.method != settings["aggregation"]:  # load() takes the method stored in the checkpoint
        raise ValueError(f"{checkpoint.name} aggregates with {scorer.method!r} but config.json says "
                         f"{settings['aggregation']!r}: checkpoint and results come from different runs")
    return scorer


# How to load each trained model: loader(checkpoint path, results/<name>/ folder) -> VideoScorer.
# Every model here is always listed in the selector (first = the default), even when its files are
# missing, so the operator gets a message instead of a model that silently disappears.
MODEL_LOADERS: dict[str, Callable[[Path, Path], VideoScorer]] = {
    CNN_MODEL: load_frame_cnn,
}
# Names shown in the selector. Results folders without an entry show their folder name.
MODEL_LABELS: dict[str, str] = {
    CNN_MODEL: "Frame CNN (EfficientNet-B0)",
    DEMO_MODEL: DEMO_MODEL,
}


def model_label(name: str) -> str:
    """The name shown in the selector, e.g. 'Frame CNN (EfficientNet-B0)'."""
    return MODEL_LABELS.get(name, name)


def find_checkpoint(name: str, checkpoints_dir: str | Path | None = None) -> Path | None:
    """Return results/checkpoints/<name>.<anything> (e.g. .pt or .joblib), or None if there is none."""
    matches = sorted(Path(checkpoints_dir or config.CHECKPOINTS_DIR).glob(f"{name}.*"))
    return matches[0] if matches else None


def available_models(results_dir: str | Path | None = None, checkpoints_dir: str | Path | None = None) -> list[str]:
    """Models the app can offer, the default first.

    Order: the models in MODEL_LOADERS (always, even with files missing), the DummyScorer, then any
    other results/<name>/ with a metrics.json and a checkpoint.
    """
    results_dir = Path(results_dir or config.RESULTS_DIR)
    names = [*MODEL_LOADERS, DEMO_MODEL]
    if results_dir.is_dir():
        for folder in sorted(results_dir.iterdir()):
            if (folder.is_dir() and folder.name not in names and (folder / "metrics.json").exists()
                    and find_checkpoint(folder.name, checkpoints_dir)):
                names.append(folder.name)
    return names


def model_problem(name: str, results_dir: str | Path | None = None,
                  checkpoints_dir: str | Path | None = None) -> str | None:
    """Say what is missing to run a model, and how to get it; None if it is ready (or is the DummyScorer)."""
    if name == DEMO_MODEL:
        return None
    if find_checkpoint(name, checkpoints_dir) is None:
        return (f"The checkpoint results/checkpoints/{name}.pt is missing. It is in the repo: run `git pull`. "
                "Fallback: download it from the team Drive folder \"CrimeWatch data\" > cnn_results/checkpoints/ "
                "and put it in results/checkpoints/.")
    folder = Path(results_dir or config.RESULTS_DIR) / name
    missing = [f for f in ("config.json", "metrics.json") if not (folder / f).exists()]
    if missing:
        return (f"results/{name}/{' and '.join(missing)} missing: the model's settings and validation threshold "
                "come from the training run's results folder. Run `git pull` once Massimo's CNN results PR is merged.")
    return None


def default_threshold(name: str, results_dir: str | Path | None = None) -> float:
    """The threshold chosen on validation (key "threshold" in results/<name>/metrics.json), else 0.5."""
    path = Path(results_dir or config.RESULTS_DIR) / name / "metrics.json"
    if name == DEMO_MODEL or not path.exists():
        return DEFAULT_THRESHOLD
    try:
        value = json.loads(path.read_text()).get("threshold")
    except (json.JSONDecodeError, AttributeError):
        return DEFAULT_THRESHOLD
    return float(value) if value is not None else DEFAULT_THRESHOLD


def load_scorer(name: str, checkpoints_dir: str | Path | None = None,
                results_dir: str | Path | None = None) -> VideoScorer:
    """Return the model to use: the DummyScorer, or a trained model loaded through MODEL_LOADERS.

    Raises:
        KeyError: if the model has results but no loader has been added to MODEL_LOADERS yet.
        ModelNotReadyError: if its checkpoint or results files are missing (the message says how to get them).
    """
    if name == DEMO_MODEL:
        return DummyScorer()
    if name not in MODEL_LOADERS:
        raise KeyError(f"'{name}' has results but no loader yet: add it to MODEL_LOADERS in crimewatch/app/pipeline.py")
    if problem := model_problem(name, results_dir, checkpoints_dir):
        raise ModelNotReadyError(problem)
    return MODEL_LOADERS[name](find_checkpoint(name, checkpoints_dir), Path(results_dir or config.RESULTS_DIR) / name)
