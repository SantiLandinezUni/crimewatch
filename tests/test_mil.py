"""Tests for crimewatch.models.mil: shapes, the loss on hand-computed numbers, save/load, a tiny training run."""

import numpy as np
import pytest
import torch

from crimewatch.models import mil as M
from crimewatch.utils import set_seed

CPU = torch.device("cpu")
D = 16  # small input size for the fake features


# ---------------------------------------------------------------- network

def test_milnet_scores_every_segment_between_0_and_1():
    out = M.MILNet(input_dim=D)(torch.randn(3, 32, D))
    assert out.shape == (3, 32)
    assert ((out >= 0) & (out <= 1)).all()


def test_milnet_default_is_i3d_size():
    assert M.MILNet().net[0].in_features == 2048


# ---------------------------------------------------------------- loss

def test_ranking_term_by_hand():
    crime = torch.tensor([[0.1, 0.9, 0.2]])
    normal = torch.tensor([[0.2, 0.1, 0.0]])
    # 1 - 0.9 + 0.2 = 0.3, constraints switched off
    loss = M.mil_ranking_loss(crime, normal, lambda_smooth=0, lambda_sparse=0)
    assert loss.item() == pytest.approx(0.3)


def test_ranking_term_is_zero_once_margin_is_met():
    crime = torch.tensor([[0.0, 1.0]])
    normal = torch.tensor([[0.0, 0.0]])
    assert M.mil_ranking_loss(crime, normal, 0, 0).item() == 0.0


def test_smoothness_and_sparsity_by_hand():
    crime = torch.tensor([[0.1, 0.9, 0.2]])
    normal = torch.tensor([[0.0, 0.0, 0.0]])
    ranking = 1 - 0.9 + 0.0
    smooth = (0.9 - 0.1) ** 2 + (0.2 - 0.9) ** 2        # 0.64 + 0.49 = 1.13
    sparse = 0.1 + 0.9 + 0.2                             # 1.2
    loss = M.mil_ranking_loss(crime, normal, lambda_smooth=0.5, lambda_sparse=0.1)
    assert loss.item() == pytest.approx(ranking + 0.5 * smooth + 0.1 * sparse)


def test_loss_averages_over_pairs_and_needs_equal_batches():
    crime = torch.tensor([[0.9, 0.0], [0.5, 0.0]])
    normal = torch.tensor([[0.2, 0.0], [0.5, 0.0]])
    assert M.mil_ranking_loss(crime, normal, 0, 0).item() == pytest.approx((0.3 + 1.0) / 2)
    with pytest.raises(ValueError, match="as many"):
        M.mil_ranking_loss(crime, normal[:1])


# ---------------------------------------------------------------- scorer

def test_scorer_predicts_segments_and_video_max():
    scorer = M.MILScorer(M.MILNet(input_dim=D), device=CPU)
    x = np.random.default_rng(0).normal(size=(7, D)).astype(np.float32)
    segs = scorer.predict_segments(x)
    assert segs.shape == (7,)                                   # any number of segments at inference
    assert scorer.predict_video(x) == pytest.approx(segs.max())


def test_scorer_accepts_app_shape_and_rejects_wrong_size():
    scorer = M.MILScorer(M.MILNet(input_dim=D), device=CPU)
    per_frame = np.random.default_rng(0).normal(size=(4, 16, D)).astype(np.float32)
    assert np.allclose(scorer.predict_segments(per_frame), scorer.predict_segments(per_frame.mean(axis=1)))
    with pytest.raises(ValueError, match="expected"):
        scorer.predict_segments(np.zeros((4, D + 1)))


def test_input_kind():
    assert M.MILScorer(M.MILNet(input_dim=512), device=CPU).input_kind == "features"
    assert M.MILScorer(M.MILNet(input_dim=2048), device=CPU).input_kind == "i3d"


def test_save_load_round_trip(tmp_path):
    set_seed(42)
    a = M.MILScorer(M.MILNet(input_dim=D), device=CPU)
    a.save(tmp_path / "mil.pt")
    b = M.MILScorer(M.MILNet(input_dim=D), device=CPU)      # different random weights
    b.load(tmp_path / "mil.pt")
    x = np.random.default_rng(1).normal(size=(5, D)).astype(np.float32)
    assert np.allclose(a.predict_segments(x), b.predict_segments(x))
    with pytest.raises(ValueError, match="input"):
        M.MILScorer(M.MILNet(input_dim=D + 1), device=CPU).load(tmp_path / "mil.pt")


# ---------------------------------------------------------------- tiny training run

def test_training_finds_the_crime_segment():
    """Fake bags: only ONE segment of each crime video carries a signal, at a random position.

    MIL is never told which one. After training, that segment should be the highest-scoring one.
    """
    set_seed(42)
    rng = np.random.default_rng(0)
    n, segs = 32, 32
    crime = rng.normal(0, 1, (n, segs, D)).astype(np.float32)
    normal = rng.normal(0, 1, (n, segs, D)).astype(np.float32)
    where = rng.integers(0, segs, n)
    crime[np.arange(n), where, 0] += 4.0                      # the hidden crime segment
    crime_t, normal_t = torch.from_numpy(crime), torch.from_numpy(normal)

    model = M.MILNet(input_dim=D)
    opt = torch.optim.Adagrad(model.parameters(), lr=0.01)
    losses = []
    for _ in range(150):
        model.train()
        loss = M.mil_ranking_loss(model(crime_t), model(normal_t))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert np.mean(losses[-10:]) < 0.5 * np.mean(losses[:10])
    scorer = M.MILScorer(model, device=CPU)
    found = [scorer.predict_segments(crime[i]).argmax() == where[i] for i in range(n)]
    assert np.mean(found) >= 0.9
