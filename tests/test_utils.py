"""Tests for crimewatch.utils: device selection and seeding."""

import random

import numpy as np
import torch

from crimewatch.utils import get_device, set_seed


def test_get_device_returns_a_usable_device():
    device = get_device()
    assert isinstance(device, torch.device)
    assert device.type in {"cuda", "mps", "cpu"}
    x = torch.ones(2, device=device)  # the device actually works
    assert x.sum().item() == 2


def test_get_device_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert get_device() == torch.device("cpu")


def _draw():
    return random.random(), np.random.rand(3), torch.rand(3)


def test_set_seed_makes_draws_reproducible():
    set_seed(42)
    first = _draw()
    set_seed(42)
    second = _draw()
    assert first[0] == second[0]
    assert np.array_equal(first[1], second[1])
    assert torch.equal(first[2], second[2])


def test_different_seeds_give_different_draws():
    set_seed(1)
    a = torch.rand(3)
    set_seed(2)
    b = torch.rand(3)
    assert not torch.equal(a, b)
