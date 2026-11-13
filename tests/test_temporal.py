"""Tests for crimewatch.models.temporal on tiny random tensors (CPU, no pretrained weights downloaded)."""

import numpy as np
import pytest
import torch

from crimewatch.datasets import pad_collate
from crimewatch.models.temporal import (CNNLSTM, CNNLSTMScorer, Video3DCNN, Video3DCNNScorer,
                                        extract_3dcnn_features, make_segments, topk_mean)

CPU = torch.device("cpu")
D = 8  # small feature size keeps the tests fast; the real one is 512


# ---------------------------------------------------------------- helpers

def test_make_segments_pads_with_last_real_frame():
    x = torch.arange(20, dtype=torch.float32).view(1, 20, 1)          # one video, 20 frames
    segments, mask = make_segments(x, torch.tensor([20]), seg_len=16)
    assert segments.shape == (1, 2, 16, 1)
    assert mask.tolist() == [[True, True]]
    assert segments[0, 1, :4, 0].tolist() == [16, 17, 18, 19]
    assert (segments[0, 1, 4:, 0] == 19).all()                        # padding repeats the last frame


def test_make_segments_masks_padding_of_short_videos():
    x = torch.randn(2, 40, D)
    _, mask = make_segments(x, torch.tensor([40, 5]), seg_len=16)
    assert mask.tolist() == [[True, True, True], [True, False, False]]


def test_topk_mean_ignores_masked_segments():
    scores = torch.tensor([[1.0, 5.0, 3.0, 100.0], [2.0, 4.0, 0.0, 0.0]])
    mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
    out = topk_mean(scores, mask, k=3)
    assert torch.allclose(out, torch.tensor([3.0, 3.0]))              # (1+5+3)/3 and (2+4)/2


# ---------------------------------------------------------------- CNN-LSTM

@pytest.mark.parametrize("encoder", ["lstm", "transformer"])
def test_cnnlstm_output_shapes(encoder):
    model = CNNLSTM(feature_dim=D, hidden=16, encoder=encoder).eval()
    video, seg, mask = model(torch.randn(3, 50, D), torch.tensor([50, 20, 3]))
    assert video.shape == (3,)
    assert seg.shape == mask.shape == (3, 4)
    assert mask.sum(1).tolist() == [4, 2, 1]


@pytest.mark.parametrize("encoder", ["lstm", "transformer"])
def test_padding_does_not_change_the_score(encoder):
    """A short video gives the same logits alone and inside a padded batch with a longer one."""
    torch.manual_seed(0)
    model = CNNLSTM(feature_dim=D, hidden=16, encoder=encoder).eval()
    short, long = torch.randn(20, D), torch.randn(70, D)
    alone, seg_alone, _ = model(short.unsqueeze(0), torch.tensor([20]))
    x, _, lengths = pad_collate([(short, torch.tensor(0.0)), (long, torch.tensor(1.0))])
    batched, seg_batched, mask = model(x, lengths)
    assert torch.allclose(alone[0], batched[0], atol=1e-5)
    assert torch.allclose(seg_alone[0], seg_batched[0][mask[0]], atol=1e-5)


def test_invalid_encoder_raises():
    with pytest.raises(ValueError):
        CNNLSTM(encoder="gru")


@pytest.mark.parametrize("encoder", ["lstm", "transformer"])
def test_cnnlstm_overfits_tiny_batch(encoder):
    """The loss must go down on 4 fake videos: the crime ones contain a few 'bright' frames."""
    torch.manual_seed(0)
    x = torch.randn(4, 48, D) * 0.1
    x[0, 20:30] += 2.0
    x[1, 5:12] += 2.0
    y = torch.tensor([1.0, 1.0, 0.0, 0.0])
    lengths = torch.tensor([48, 40, 48, 33])
    model = CNNLSTM(feature_dim=D, hidden=16, dropout=0.0, encoder=encoder)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    first = None
    for _ in range(40):
        opt.zero_grad()
        loss = loss_fn(model(x, lengths)[0], y)
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.5 * first


def test_cnnlstm_scorer_predicts_and_round_trips(tmp_path):
    torch.manual_seed(0)
    scorer = CNNLSTMScorer(CNNLSTM(feature_dim=D, hidden=16, k=2), device=CPU)
    feats = np.random.default_rng(0).normal(size=(37, D)).astype(np.float16)  # cached features are float16
    seg = scorer.predict_segments(feats)
    video = scorer.predict_video(feats)
    assert seg.shape == (3,) and np.all((seg >= 0) & (seg <= 1))
    assert 0.0 <= video <= 1.0
    scorer.save(tmp_path / "lstm.pt")
    other = CNNLSTMScorer(CNNLSTM(feature_dim=D, hidden=16), device=CPU)
    other.load(tmp_path / "lstm.pt")
    assert other.model.k == 2
    assert np.allclose(other.predict_segments(feats), seg)


# ---------------------------------------------------------------- 3D CNN

def tiny_clips(n: int = 2, size: int = 32) -> torch.Tensor:
    return torch.randn(n, 3, 16, size, size)


@pytest.mark.parametrize("freeze,expect_backbone_trainable", [("all", False), ("all_but_last", True), ("none", True)])
def test_video3dcnn_shapes_and_freezing(freeze, expect_backbone_trainable):
    model = Video3DCNN(freeze=freeze, pretrained=False).eval()
    assert model(tiny_clips()).shape == (2,)
    assert all(p.requires_grad for p in model.head.parameters())
    assert any(p.requires_grad for p in model.backbone.parameters()) == expect_backbone_trainable
    if freeze == "all_but_last":
        assert not any(p.requires_grad for p in model.backbone.stem.parameters())


def test_video3dcnn_scorer(tmp_path):
    torch.manual_seed(0)
    scorer = Video3DCNNScorer(Video3DCNN(freeze="all", pretrained=False), device=CPU, method="topk", k=2)
    clips = tiny_clips(3)
    probs = scorer.predict_segments(clips)
    assert probs.shape == (3,) and np.all((probs >= 0) & (probs <= 1))
    assert scorer.predict_video(clips) == pytest.approx(np.sort(probs)[-2:].mean())
    scorer.save(tmp_path / "r2p1d.pt")
    other = Video3DCNNScorer(Video3DCNN(freeze="all", pretrained=False), device=CPU)
    other.load(tmp_path / "r2p1d.pt")
    assert other.method == "topk"
    assert np.allclose(other.predict_segments(clips), probs, atol=1e-5)


def test_extract_3dcnn_features_on_fake_videos(frames_dir, tmp_path):
    """Two fake videos (5 and 3 frames) -> one padded 16-frame clip each -> (1, 512) float16; resumable."""
    out = tmp_path / "r2plus1d"
    done = extract_3dcnn_features(frames_dir, out, pretrained=False, device=CPU)
    assert sorted(done) == ["Abuse001_x264", "Arson002_x264"]
    for video_id in done:
        feats = np.load(out / f"{video_id}.npy")
        assert feats.shape == (1, 512) and feats.dtype == np.float16
    assert extract_3dcnn_features(frames_dir, out, pretrained=False, device=CPU) == []  # skipped


def test_extract_3dcnn_features_sharding(frames_dir, tmp_path):
    """Two shards together cover every video exactly once."""
    out = tmp_path / "r2plus1d"
    a = extract_3dcnn_features(frames_dir, out, shard=0, num_shards=2, pretrained=False, device=CPU)
    b = extract_3dcnn_features(frames_dir, out, shard=1, num_shards=2, pretrained=False, device=CPU)
    assert sorted(a + b) == ["Abuse001_x264", "Arson002_x264"] and not set(a) & set(b)
