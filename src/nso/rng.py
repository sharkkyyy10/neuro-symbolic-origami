"""The single source of randomness: every random draw in the package goes through :func:`rng`."""

from __future__ import annotations

import numpy as np
import torch


def rng(seed: int) -> np.random.Generator:
    """Return a NumPy generator seeded with ``seed`` (PCG64, stable across platforms)."""
    return np.random.default_rng(seed)


def torch_rng(seed: int) -> torch.Generator:
    """Return a CPU torch generator derived from :func:`rng` so both libraries share one seed source."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(rng(seed).integers(0, 2**63 - 1)))
    return gen
