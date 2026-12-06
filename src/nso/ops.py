"""Boolean operations on distance values, hard and smooth.

Smooth variants use the quadratic polynomial blend: ``smin(a, b, k) = min(a, b) - h^2 k / 4`` with
``h = max(k - |a - b|, 0) / k``. It differs from ``min`` by at most ``k / 4``, so it reduces to
``min`` as ``k -> 0`` (tested). ``k`` is a length: roughly the radius of the fillet it creates.
"""

from __future__ import annotations

import torch

from nso.sdf import Tensor

OP_KINDS: tuple[str, ...] = ("union", "inter", "diff")
K_MIN = 1e-12


def smin(a: Tensor, b: Tensor, k: Tensor | float) -> Tensor:
    kt = torch.as_tensor(k, dtype=a.dtype)
    kk = torch.clamp(kt.abs(), min=K_MIN)
    h = torch.clamp(kk - (a - b).abs(), min=0.0) / kk
    return torch.minimum(a, b) - h * h * kk * 0.25


def smax(a: Tensor, b: Tensor, k: Tensor | float) -> Tensor:
    return -smin(-a, -b, k)


def union(a: Tensor, b: Tensor, k: Tensor | float | None = None) -> Tensor:
    return torch.minimum(a, b) if k is None else smin(a, b, k)


def intersection(a: Tensor, b: Tensor, k: Tensor | float | None = None) -> Tensor:
    return torch.maximum(a, b) if k is None else smax(a, b, k)


def difference(a: Tensor, b: Tensor, k: Tensor | float | None = None) -> Tensor:
    return torch.maximum(a, -b) if k is None else smax(a, -b, k)


def apply(kind: str, a: Tensor, b: Tensor, k: Tensor | float | None = None) -> Tensor:
    if kind == "union":
        return union(a, b, k)
    if kind == "inter":
        return intersection(a, b, k)
    if kind == "diff":
        return difference(a, b, k)
    raise ValueError(f"unknown operation {kind}")
