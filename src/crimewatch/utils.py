"""Small helpers every script and notebook needs: picking the device and fixing the random seed."""

import random

import numpy as np
import torch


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
