"""Tests for crimewatch.models.cnn on tiny random batches (CPU, no pretrained weights downloaded)."""

import numpy as np
import pytest
import torch
from torch import nn

from crimewatch.models.cnn import AGGREGATIONS, CNNScorer, FrameCNN, aggregate_frame_scores

CPU = torch.device("cpu")


def make_model(arch: str = "resnet18", n_outputs: int = 1, dropout: float = 0.3) -> FrameCNN:
    """A small random-weight model (pretrained=False so nothing is downloaded)."""
    torch.manual_seed(0)
    return FrameCNN(arch=arch, n_outputs=n_outputs, dropout=dropout, pretrained=False)


@pytest.mark.parametrize("arch", ["resnet18", "efficientnet_b0"])
@pytest.mark.parametrize("n_outputs", [1, 14])
def test_forward_output_shape(arch, n_outputs):
    model = make_model(arch, n_outputs).eval()
    assert model(torch.randn(2, 3, 64, 64)).shape == (2, n_outputs)


def test_invalid_arch_raises():
    with pytest.raises(ValueError):
        FrameCNN(arch="vgg16", pretrained=False)


@pytest.mark.parametrize("arch", ["resnet18", "efficientnet_b0"])
def test_freeze_backbone_trains_only_the_head(arch):
    model = make_model(arch)
    model.freeze_backbone()
    head_ids = {id(p) for p in model.head_parameters()}
    for p in model.parameters():
        assert p.requires_grad == (id(p) in head_ids)


@pytest.mark.parametrize("arch", ["resnet18", "efficientnet_b0"])
def test_unfreeze_last_block_adds_only_the_last_block(arch):
    model = make_model(arch)
    model.freeze_backbone()
    n_trainable_before = sum(p.requires_grad for p in model.parameters())
    model.unfreeze_last_block()
    assert sum(p.requires_grad for p in model.parameters()) > n_trainable_before
    for block in model.last_blocks():
        assert all(p.requires_grad for p in block.parameters())
    first_layer = model.net.conv1 if arch == "resnet18" else model.net.features[0]
    assert not any(p.requires_grad for p in first_layer.parameters())  # the stem stays frozen


def test_frozen_batchnorm_stays_in_eval_mode():
    model = make_model("resnet18")
    model.freeze_backbone()
    model.train()
    assert not model.net.bn1.training                   # frozen BatchNorm: running stats must not change
    model.unfreeze_last_block()
    model.train()
    assert model.net.layer4[0].bn1.training             # unfrozen block trains normally
    assert not model.net.bn1.training                   # the stem is still frozen


def test_head_and_backbone_parameters_split_all_parameters():
    model = make_model("resnet18")
    head, backbone = model.head_parameters(), model.backbone_parameters()
    assert {id(p) for p in head}.isdisjoint({id(p) for p in backbone})
    assert len(head) + len(backbone) == len(list(model.parameters()))


def test_aggregate_frame_scores():
    scores = np.array([0.1, 0.2, 0.9, 0.8, 0.7])
    assert aggregate_frame_scores(scores, "mean") == pytest.approx(0.54)
    assert aggregate_frame_scores(scores, "max") == pytest.approx(0.9)
    assert aggregate_frame_scores(scores, "top3_mean") == pytest.approx(0.8)
    assert aggregate_frame_scores(np.array([0.2, 0.6]), "top3_mean") == pytest.approx(0.4)  # fewer than 3 frames
    assert set(AGGREGATIONS) == {"mean", "max", "top3_mean"}
    with pytest.raises(ValueError):
        aggregate_frame_scores(scores, "median")


def test_scorer_outputs_probabilities():
    scorer = CNNScorer(make_model(), device=CPU, method="top3_mean", batch_size=5)
    x = torch.randn(3, 4, 3, 64, 64)  # 3 segments of 4 frames (16 in real use; fewer here for speed)
    segments = scorer.predict_segments(x)
    assert segments.shape == (3,)
    assert np.all((segments >= 0) & (segments <= 1))
    assert 0.0 <= scorer.predict_video(x) <= 1.0


def test_scorer_result_does_not_depend_on_batch_size():
    model = make_model()
    x = torch.randn(2, 4, 3, 64, 64)
    small = CNNScorer(model, device=CPU, batch_size=3).predict_segments(x)
    large = CNNScorer(model, device=CPU, batch_size=64).predict_segments(x)
    np.testing.assert_allclose(small, large, rtol=1e-4, atol=1e-5)


def test_multiclass_scorer_returns_crime_probability():
    scorer = CNNScorer(make_model(n_outputs=14), device=CPU)
    segments = scorer.predict_segments(torch.randn(2, 4, 3, 64, 64))
    assert segments.shape == (2,)
    assert np.all((segments >= 0) & (segments <= 1))


def test_save_and_load_round_trip(tmp_path):
    x = torch.randn(2, 4, 3, 64, 64)
    first = CNNScorer(make_model(), device=CPU)
    torch.manual_seed(1)
    second = CNNScorer(FrameCNN(pretrained=False), device=CPU)  # different random weights
    assert not np.allclose(first.predict_segments(x), second.predict_segments(x))

    path = tmp_path / "ckpt" / "cnn.pt"
    first.save(path)
    second.load(path)
    np.testing.assert_allclose(first.predict_segments(x), second.predict_segments(x), rtol=1e-5, atol=1e-6)


def test_load_rejects_a_different_architecture(tmp_path):
    path = tmp_path / "cnn.pt"
    CNNScorer(make_model("resnet18"), device=CPU).save(path)
    with pytest.raises(ValueError):
        CNNScorer(make_model("resnet18", n_outputs=14), device=CPU).load(path)


def test_head_training_reduces_loss_on_a_tiny_batch():
    model = make_model(dropout=0.0)
    model.freeze_backbone()
    model.train()
    x = torch.randn(8, 3, 64, 64)
    y = torch.tensor([0.0, 1.0] * 4)
    loss_fn = nn.BCEWithLogitsLoss()
    optimiser = torch.optim.AdamW(model.head_parameters(), lr=1e-2)
    losses = []
    for _ in range(40):
        optimiser.zero_grad()
        loss = loss_fn(model(x)[:, 0], y)
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]

def test_scorer_declares_frames_input_for_the_app():
    assert CNNScorer.input_kind == "frames"
    assert CNNScorer(make_model(), CPU).input_kind == "frames"
