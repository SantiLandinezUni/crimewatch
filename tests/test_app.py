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
from crimewatch.models import cnn as cnn_module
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
    return CNNScorer(FrameCNN("efficientnet_b0", pretrained=False), device=CPU, method=method)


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


@pytest.mark.parametrize("score, shown", [(0.8449, "0.84"), (0.8451, "0.85")])
def test_table_and_clip_header_show_the_same_probability(score, shown):
    # Rounding twice (0.8451 -> 0.845 -> "0.84") made the table say 0.84 while the header said 0.85.
    clip = make_result("a.mp4", [0.1, score])
    in_table = pipeline.rank_clips([clip])["Crime probability"].iloc[0]
    assert in_table == score                                   # stored at full precision
    assert pipeline.PROB_FORMAT % in_table == shown            # what the table column shows
    assert pipeline.clip_header(1, clip, threshold=0.5).endswith(f"crime probability {shown}")


def test_clip_header_flags_only_at_or_above_the_threshold():
    clip = make_result("a.mp4", [0.6])
    assert pipeline.clip_header(2, clip, threshold=0.6) == f"2. a.mp4: {pipeline.REVIEW_FLAG} · crime probability 0.60"
    assert pipeline.clip_header(2, clip, threshold=0.7) == "2. a.mp4: crime probability 0.60"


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

    # The frame CNN is always first (the default), even though its files are not in this folder.
    assert pipeline.available_models(results, ckpts) == [pipeline.CNN_MODEL, pipeline.DEMO_MODEL, "mil"]
    assert pipeline.default_threshold("mil", results) == pytest.approx(0.42)
    assert pipeline.default_threshold(pipeline.DEMO_MODEL, results) == 0.5
    assert isinstance(pipeline.load_scorer(pipeline.DEMO_MODEL), DummyScorer)
    with pytest.raises(KeyError, match="MODEL_LOADERS"):
        pipeline.load_scorer("mil", ckpts, results)
    assert pipeline.model_label(pipeline.CNN_MODEL) == "Frame CNN (EfficientNet-B0)"
    assert "DEMO" in pipeline.model_label(pipeline.DEMO_MODEL)


# ---------------------------------------------------------------- the frame CNN's files

@pytest.fixture
def cnn_files(tmp_path, monkeypatch):
    """A fake results/cnn_efficientnet_b0_binary/ (config.json, metrics.json) and a tiny random checkpoint."""
    monkeypatch.setattr(cnn_module, "get_device", lambda: CPU)  # tests run on the CPU
    results, ckpts = tmp_path / "results", tmp_path / "results" / "checkpoints"
    folder = results / pipeline.CNN_MODEL
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(
        {"task": "binary", "arch": "efficientnet_b0", "dropout": 0.3, "aggregation": "mean"}))
    (folder / "metrics.json").write_text(json.dumps({"threshold": 0.5158, "roc_auc": 0.9}))
    torch.manual_seed(0)
    tiny_cnn().save(ckpts / f"{pipeline.CNN_MODEL}.pt")
    return results, ckpts


def test_cnn_loads_with_the_settings_of_config_json(cnn_files):
    results, ckpts = cnn_files
    scorer = pipeline.load_scorer(pipeline.CNN_MODEL, ckpts, results)
    assert isinstance(scorer, CNNScorer)
    assert scorer.input_kind == "frames" and scorer.method == "mean" and scorer.model.arch == "efficientnet_b0"
    saved = torch.load(ckpts / f"{pipeline.CNN_MODEL}.pt", weights_only=True)["state_dict"]
    assert all(torch.equal(v, saved[k]) for k, v in scorer.model.state_dict().items())  # the trained weights
    assert pipeline.model_problem(pipeline.CNN_MODEL, results, ckpts) is None


def test_cnn_threshold_is_read_from_metrics_json(cnn_files):
    results, _ = cnn_files
    assert pipeline.default_threshold(pipeline.CNN_MODEL, results) == pytest.approx(0.5158)


@needs_ffmpeg
def test_cnn_from_checkpoint_scores_a_clip_end_to_end(cnn_files, clip):
    results, ckpts = cnn_files
    result = pipeline.score_video(clip, pipeline.load_scorer(pipeline.CNN_MODEL, ckpts, results))
    assert len(result.segments) == 3
    assert result.segments["score"].between(0, 1).all()
    assert result.video_score == pytest.approx(result.segments["score"].mean())


def test_missing_checkpoint_gives_a_clear_message(cnn_files):
    results, ckpts = cnn_files
    (ckpts / f"{pipeline.CNN_MODEL}.pt").unlink()
    assert pipeline.available_models(results, ckpts)[0] == pipeline.CNN_MODEL  # still offered, not hidden
    with pytest.raises(pipeline.ModelNotReadyError, match=r"git pull.*CrimeWatch data"):
        pipeline.load_scorer(pipeline.CNN_MODEL, ckpts, results)


def test_missing_results_files_give_a_clear_message(cnn_files):
    results, ckpts = cnn_files
    (results / pipeline.CNN_MODEL / "metrics.json").unlink()
    with pytest.raises(pipeline.ModelNotReadyError, match="metrics.json"):
        pipeline.load_scorer(pipeline.CNN_MODEL, ckpts, results)


@pytest.mark.parametrize("change", [{"aggregation": "max"}, {"arch": "resnet18"}, {"task": "multiclass"}])
def test_config_json_and_checkpoint_must_agree(cnn_files, change):
    results, ckpts = cnn_files
    path = results / pipeline.CNN_MODEL / "config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    with pytest.raises(ValueError):
        pipeline.load_scorer(pipeline.CNN_MODEL, ckpts, results)


# ---------------------------------------------------------------- Streamlit page

def start_page(results, ckpts, monkeypatch):
    """Run the Streamlit page with results/ and results/checkpoints/ pointed at test folders."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(config, "RESULTS_DIR", results)  # pipeline reads these at call time
    monkeypatch.setattr(config, "CHECKPOINTS_DIR", ckpts)
    return AppTest.from_file(str(config.PROJECT_ROOT / "src" / "crimewatch" / "app" / "streamlit_app.py"),
                             default_timeout=60).run()


def test_streamlit_page_starts_with_the_frame_cnn_and_its_threshold(cnn_files, monkeypatch):
    app = start_page(*cnn_files, monkeypatch)
    assert not app.exception
    assert app.sidebar.selectbox[0].value == pipeline.CNN_MODEL               # the default model
    assert app.sidebar.slider[0].value == pytest.approx(0.5158)               # threshold from metrics.json
    assert not any(DEMO_LABEL in e.value for e in app.error)                  # no DEMO banner
    sidebar_text = " ".join(" ".join(m.value for m in app.sidebar.markdown).lower().split())  # one line
    assert "human" in sidebar_text and "not proof" in sidebar_text
    assert "segment by segment on the timeline" in sidebar_text               # mean-over-clip caveat
    assert DEMO_LABEL.lower() not in sidebar_text                             # no demo bullet for a real model


def test_streamlit_page_explains_a_missing_checkpoint(cnn_files, monkeypatch):
    results, ckpts = cnn_files
    (ckpts / f"{pipeline.CNN_MODEL}.pt").unlink()
    app = start_page(results, ckpts, monkeypatch)
    assert not app.exception                                                  # a message, not a crash
    assert any("git pull" in e.value for e in app.error)


def test_streamlit_demo_model_still_shows_the_demo_warning(cnn_files, monkeypatch):
    app = start_page(*cnn_files, monkeypatch)
    app.sidebar.selectbox[0].select(pipeline.DEMO_MODEL).run()
    assert not app.exception
    assert any(DEMO_LABEL in e.value for e in app.error)                      # red DEMO banner
    assert any(DEMO_LABEL in m.value for m in app.sidebar.markdown)           # and the demo bullet
    assert app.sidebar.slider[0].value == pytest.approx(0.5)
