"""Tests for the operator dashboard: crimewatch.app.pipeline, the DummyScorer and the Streamlit page.

Clips are tiny synthetic videos (20 s, 10 fps, 64x48) and the ResNet-18 has random weights, so nothing
is downloaded and everything runs on the CPU in seconds.
"""

import json
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from conftest import write_video
from crimewatch import config, privacy
from crimewatch.app import pipeline
from crimewatch.app.dummy import DEMO_LABEL, DummyScorer
from crimewatch.datasets import build_frame_transform
from crimewatch.features import load_resnet18
from crimewatch.models.cnn import CNNScorer, FrameCNN

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                  reason="ffmpeg/ffprobe not installed")
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def backbone():
    return load_resnet18(pretrained=False)  # random weights: no download


@pytest.fixture
def clip(tmp_path):
    return write_video(tmp_path / "upload" / "Clip001.mp4", seconds=20)  # 40 frames at 2 fps -> 3 segments


def score(path, backbone, **kwargs):
    return pipeline.score_video(path, DummyScorer(), backbone=backbone, device=CPU, **kwargs)


def make_result(name, scores, duration=None):
    """A ClipResult without running the pipeline, for the ranking tests."""
    scores = np.asarray(scores, dtype=float)
    duration = duration or 8.0 * len(scores)
    return pipeline.ClipResult(name=name, duration_s=duration, segments=pipeline.segment_table(scores, duration),
                               video_score=float(scores.max()), top_segment=int(scores.argmax()), keyframes=[])


# ---------------------------------------------------------------- score_video

@needs_ffmpeg
def test_score_video_segments_and_cleanup(clip, backbone, tmp_path, monkeypatch):
    work = tmp_path / "tmp"
    work.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(work))  # TemporaryDirectory is created here
    result = score(clip, backbone)

    df = result.segments
    assert list(df.columns) == ["segment_idx", "start_sec", "end_sec", "score"]
    assert df["segment_idx"].tolist() == [0, 1, 2]
    assert df["start_sec"].tolist() == [0.0, 8.0, 16.0]
    assert df["end_sec"].tolist()[:2] == [8.0, 16.0]
    assert df["end_sec"].iloc[-1] == pytest.approx(20.0, abs=0.2)  # last segment ends with the clip
    assert df["score"].between(0, 1).all()
    assert result.video_score == pytest.approx(df["score"].max())
    assert result.top_segment == int(df["score"].idxmax())
    assert len(result.keyframes) == 3
    assert all(img.shape == (224, 224, 3) and img.dtype == np.uint8 for _, img in result.keyframes)
    assert list(work.iterdir()) == []  # frames deleted: nothing of the clip stays on disk


@needs_ffmpeg
def test_score_video_reads_avi(tmp_path, backbone):
    avi = tmp_path / "Clip002.avi"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=duration=12:size=64x48:rate=10",
                    str(avi)], check=True)
    result = score(avi, backbone)
    assert len(result.segments) == 2  # 12 s -> 24 frames -> 2 segments
    assert result.name == "Clip002.avi"


@needs_ffmpeg
def test_too_long_clip_is_refused_before_any_extraction(clip, backbone, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline.frames, "extract_frames", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(pipeline.ClipTooLongError, match=r"0:20 long.*up to 0:05"):
        score(clip, backbone, max_seconds=5)
    assert calls == []


@needs_ffmpeg
def test_every_displayed_frame_went_through_blur_faces(clip, backbone, monkeypatch):
    outputs, real = [], privacy.blur_faces

    def spy(image, **kwargs):
        assert kwargs.get("strict") is True  # strict mode, always
        out = real(image, **kwargs)
        outputs.append(out)
        return out

    monkeypatch.setattr(privacy, "blur_faces", spy)
    result = score(clip, backbone)
    assert len(outputs) == 3
    assert all(any(img is out for out in outputs) for _, img in result.keyframes)


def test_keyframes_are_fully_pixelated(frames_dir):
    # 224x224 frames are below blur_faces' 480 px limit, so strict mode pixelates the whole frame.
    from PIL import Image
    video_dir = frames_dir / "Abuse001_x264"
    paths = sorted(video_dir.glob("*.jpg"))
    for t, img in pipeline.blurred_keyframes(video_dir, 0):
        raw = np.asarray(Image.open(paths[round(t * config.FPS)]).convert("RGB"))
        assert np.array_equal(img, privacy.blur_whole_frame(raw))
        assert not np.array_equal(img, raw)


def test_scorer_needing_an_unknown_input_is_rejected_clearly(clip, backbone, monkeypatch):
    monkeypatch.setattr(pipeline, "check_length", lambda *args, **kwargs: 20.0)
    scorer = DummyScorer()
    scorer.input_kind = "i3d"
    with pytest.raises(NotImplementedError, match="i3d"):
        pipeline.score_video(clip, scorer, backbone=backbone, device=CPU)


# ---------------------------------------------------------------- frames input (frame CNN)

def tiny_cnn(method="mean"):
    """An EfficientNet-B0 frame CNN with random weights (nothing downloaded), as the app uses it."""
    scorer = CNNScorer(FrameCNN("efficientnet_b0", pretrained=False), device=CPU, method=method)
    scorer.input_kind = "frames"
    return scorer


@needs_ffmpeg
def test_frames_path_end_to_end(clip, monkeypatch):
    def no_backbone(*args, **kwargs):
        raise AssertionError("a frames model must not load the ResNet-18 backbone")

    monkeypatch.setattr(pipeline, "load_resnet18", no_backbone)
    result = pipeline.score_video(clip, tiny_cnn())   # no backbone, no device: the CNN has its own
    df = result.segments
    assert df["segment_idx"].tolist() == [0, 1, 2]   # 20 s -> 40 frames -> 3 segments of 8 s
    assert df["score"].between(0, 1).all()
    assert result.video_score == pytest.approx(df["score"].mean())   # aggregation "mean", not max
    assert result.top_segment == int(df["score"].idxmax())
    assert len(result.keyframes) == 3


def test_load_frames_uses_the_training_eval_transform(frames_dir):
    video_dir = frames_dir / "Abuse001_x264"
    x = pipeline.load_frames(video_dir)
    assert x.shape == (5, 3, 224, 224) and x.dtype == np.float32
    transform = build_frame_transform(train=False)
    first = transform(Image.open(video_dir / "000001.jpg").convert("RGB")).numpy()
    assert np.array_equal(x[0], first)
    with pytest.raises(ValueError, match="no frames"):
        pipeline.load_frames(frames_dir / "empty")


@pytest.mark.parametrize("method", ["mean", "max"])
def test_cnn_video_score_matches_predict_video(method):
    # The "mean" shortcut must give the model's own video score; other methods ask the model.
    torch.manual_seed(0)
    scorer = tiny_cnn(method)
    x = pipeline.make_segments(np.random.default_rng(0).normal(size=(20, 3, 64, 64)).astype(np.float32))
    scores = scorer.predict_segments(x)
    assert pipeline.video_score_of(scorer, x, scores) == pytest.approx(scorer.predict_video(x), abs=1e-6)


# ---------------------------------------------------------------- segments

def test_make_segments_pads_with_the_last_frame():
    features = np.arange(20, dtype=np.float32).reshape(20, 1)
    segments = pipeline.make_segments(features)
    assert segments.shape == (2, 16, 1)
    assert segments[1, :4, 0].tolist() == [16, 17, 18, 19]
    assert (segments[1, 4:, 0] == 19).all()


def test_segment_table_cuts_the_last_segment_at_the_end():
    df = pipeline.segment_table(np.array([0.1, 0.9]), duration_s=10.0)
    assert df["start_sec"].tolist() == [0.0, 8.0]
    assert df["end_sec"].tolist() == [8.0, 10.0]


def test_missing_tools(monkeypatch):
    monkeypatch.setattr(pipeline.shutil, "which", lambda tool: None if tool == "ffprobe" else f"/bin/{tool}")
    assert pipeline.missing_tools() == ["ffprobe"]


@pytest.mark.parametrize("seconds, expected",[(0, "0:00"), (75.4, "1:15"), (600, "10:00"), (3725, "1:02:05")])
def test_format_time(seconds, expected):
    assert pipeline.format_time(seconds) == expected


# ---------------------------------------------------------------- ranking and chart

def test_rank_clips_orders_by_probability_and_flags_above_threshold():
    clips = [make_result("low.mp4", [0.1, 0.2]), make_result("high.mp4", [0.3, 0.95, 0.4]),
             make_result("mid.mp4", [0.6, 0.5])]
    table = pipeline.rank_clips(clips, threshold=0.5)
    assert table["Clip"].tolist() == ["high.mp4", "mid.mp4", "low.mp4"]
    assert table["Rank"].tolist() == [1, 2, 3]
    assert table["Review first"].tolist() == [pipeline.REVIEW_FLAG, pipeline.REVIEW_FLAG, "—"]
    assert table["Most suspicious part"].iloc[0] == "0:08–0:16"
    # A higher threshold flags fewer clips, without rescoring anything.
    assert pipeline.rank_clips(clips, threshold=0.9)["Review first"].tolist() == [pipeline.REVIEW_FLAG, "—", "—"]


def test_timeline_figure_has_threshold_and_highlight():
    fig = pipeline.timeline_figure(make_result("a.mp4", [0.2, 0.8, 0.3]), threshold=0.6)
    ax = fig.axes[0]
    assert any(np.allclose(line.get_ydata(), 0.6) for line in ax.get_lines())  # threshold line
    labels = ax.get_legend_handles_labels()[1]
    assert "Most suspicious part (0:08–0:16)" in labels
    assert ax.get_title() and ax.get_xlabel() and ax.get_ylabel()
    pipeline.plt.close(fig)


# ---------------------------------------------------------------- DummyScorer

def test_dummy_scorer_is_deterministic_smooth_and_in_range():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(200, 16, 8)).astype(np.float32)
    scores = DummyScorer().predict_segments(x)
    assert scores.shape == (200,)
    assert ((scores > 0) & (scores < 1)).all()
    assert np.array_equal(scores, DummyScorer().predict_segments(x))           # same clip -> same curve
    assert not np.array_equal(scores, DummyScorer().predict_segments(x + 1))   # other clip -> other curve
    assert np.abs(np.diff(scores)).mean() < 0.15                               # smooth, not white noise
    assert "DEMO" in DummyScorer.name and DEMO_LABEL in DummyScorer.name


# ---------------------------------------------------------------- models

def test_available_models_threshold_and_loader(tmp_path):
    results, ckpts = tmp_path / "results", tmp_path / "results" / "checkpoints"
    ckpts.mkdir(parents=True)
    (results / "mil").mkdir()
    (results / "mil" / "metrics.json").write_text(json.dumps({"threshold": 0.42}))
    (ckpts / "mil.pt").write_bytes(b"")
    (results / "baseline").mkdir()
    (results / "baseline" / "metrics.json").write_text("{}")  # no checkpoint -> not offered
    (results / "figures").mkdir()                               # not a model folder

    assert pipeline.available_models(results, ckpts) == [pipeline.DEMO_MODEL, "mil"]
    assert pipeline.default_threshold("mil", results) == pytest.approx(0.42)
    assert pipeline.default_threshold(pipeline.DEMO_MODEL, results) == 0.5
    assert isinstance(pipeline.load_scorer(pipeline.DEMO_MODEL), DummyScorer)
    with pytest.raises(KeyError, match="MODEL_LOADERS"):
        pipeline.load_scorer("mil", ckpts)


# ---------------------------------------------------------------- Streamlit page

def test_streamlit_page_starts_with_demo_warning_and_limitations():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(config.PROJECT_ROOT / "src" / "crimewatch" / "app" / "streamlit_app.py"),
                            default_timeout=60).run()
    assert not app.exception
    assert any(DEMO_LABEL in e.value for e in app.error)          # red DEMO banner
    sidebar_text = " ".join(m.value for m in app.sidebar.markdown)
    assert "human" in sidebar_text.lower() and "not proof" in sidebar_text.lower()
    assert app.sidebar.slider[0].value == pytest.approx(0.5)
