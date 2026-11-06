"""Tests for crimewatch.utils: device selection and seeding."""

import random

import numpy as np
import pytest
import torch

from crimewatch.utils import get_device, set_seed, shard_items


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


def test_shard_items_is_a_partition():
    items = [f"video{i:04d}" for i in range(1000)]
    shards = [shard_items(items, s, 4) for s in range(4)]
    assert sorted(sum(shards, [])) == items             # every item in some shard...
    assert sum(len(s) for s in shards) == len(items)    # ...and in only one
    assert all(200 <= len(s) <= 300 for s in shards)    # roughly balanced (250 each on average)


def test_shard_items_ignores_other_items():
    # A video stays in the same shard when other videos are added or deleted (needed for --delete-raw).
    items = [f"video{i:04d}" for i in range(100)]
    full = set(shard_items(items, 1, 3))
    fewer = set(shard_items(items[50:], 1, 3))
    assert fewer == {v for v in full if v in items[50:]}


def test_shard_items_single_shard_keeps_everything():
    assert shard_items(["b", "a"], 0, 1) == ["b", "a"]


def test_shard_items_rejects_bad_index():
    with pytest.raises(ValueError):
        shard_items(["a"], 2, 2)


@pytest.mark.parametrize("video_id, expected_shard", [
    ("Abuse001_x264", 2),
    ("Burglary005_x264", 1),
    ("Explosion002_x264", 4),
    ("Fighting003_x264", 6),
    ("Shooting048_x264", 0),
])
def test_shard_items_is_stable_across_runs(video_id, expected_shard):
    # Expected values are zlib.crc32(video_id) % 8. Python's built-in hash() of a string changes every
    # time Python starts, so it would send a video to different shards in different array tasks.
    found = [s for s in range(8) if shard_items([video_id], s, 8)]
    assert found == [expected_shard]
