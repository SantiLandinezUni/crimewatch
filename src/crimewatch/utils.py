"""Small helpers every script and notebook needs: picking the device, fixing the random seed and sharding work."""

import random
import zlib
from typing import Callable, Sequence, TypeVar

import numpy as np
import torch

T = TypeVar("T")


def get_device() -> torch.device:
    """Return the fastest device available: an NVIDIA GPU (cluster), then the Apple GPU (Mac), then the CPU.

    Code that always calls this, instead of writing "cuda" or "mps", runs unchanged on every machine.

    Returns:
        torch.device("cuda"), torch.device("mps") or torch.device("cpu").
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """Fix the random seed of Python, NumPy and PyTorch so that re-runs give the same numbers.

    torch.manual_seed also seeds the CUDA and MPS generators. GPU kernels can still be slightly
    non-deterministic, so results on another machine may differ in the last decimals.

    Args:
        seed: the seed to use. The project uses 42 everywhere (crimewatch.config.SEED).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def shard_items(items: Sequence[T], shard: int = 0, num_shards: int = 1,
                key: Callable[[T], str] = str) -> list[T]:
    """Return the part of a list that one parallel job (shard) should process.

    On the cluster a SLURM array job starts num_shards copies of the same script, each with its own
    index (0, 1, ..., num_shards - 1). Each item goes to shard crc32(key(item)) % num_shards: a fixed
    checksum of its name, so the same video always lands in the same shard, whatever other files are
    in the folder. This matters with --delete-raw, where finished videos disappear from the input
    folder while other jobs are still listing it: a position-based split (items[i::n]) would shift and
    could give one video to two jobs. With many items the shards end up almost the same size.

    Args:
        items: the full list (e.g. all video paths).
        shard: index of this job, from 0 to num_shards - 1.
        num_shards: total number of jobs.
        key: turns an item into the name used for hashing (e.g. the video_id). Default: str(item).

    Returns:
        The items of this shard, in the original order.

    Raises:
        ValueError: if num_shards < 1 or shard is not in [0, num_shards).
    """
    if num_shards < 1:
        raise ValueError(f"num_shards must be at least 1, got {num_shards}")
    if not 0 <= shard < num_shards:
        raise ValueError(f"shard must be between 0 and {num_shards - 1}, got {shard}")
    return [item for item in items if zlib.crc32(key(item).encode()) % num_shards == shard]
