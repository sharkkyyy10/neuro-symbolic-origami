"""Exact signed distance functions of the parametric primitives, in their local frame (y is the main axis).

Every function takes local points ``q`` of shape ``(N, 3)`` and a 1-D tensor of dimensions, and returns
``(N,)`` distances. All are exact Euclidean SDFs, so they are 1-Lipschitz (tested).
Dimensions are full sizes (width, height, ...), not half sizes, so they read naturally as edit handles.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from nso.sdf import EPS, Tensor, length, length2

KINDS: tuple[str, ...] = ("sphere", "box", "round_box", "cylinder", "capsule", "torus", "cone")

DIM_NAMES: dict[str, tuple[str, ...]] = {
    "sphere": ("radius",),
    "box": ("width", "height", "depth"),
    "round_box": ("width", "height", "depth", "radius"),
    "cylinder": ("radius", "height"),
    "capsule": ("radius", "length"),
    "torus": ("major", "minor"),
    "cone": ("r_bottom", "r_top", "height"),
}

# Primitives whose local y axis is special; for the others the axis code is meaningless.
AXIAL: frozenset[str] = frozenset({"cylinder", "capsule", "torus", "cone"})


def sphere(q: Tensor, d: Tensor) -> Tensor:
    return length(q) - d[0]


def _box(q: Tensor, half: Tensor) -> Tensor:
    e = q.abs() - half
    outside = length(torch.clamp(e, min=0.0))
    inside = torch.clamp(e.max(dim=-1).values, max=0.0)
    return outside + inside


def box(q: Tensor, d: Tensor) -> Tensor:
    return _box(q, d[:3] * 0.5)


def round_box(q: Tensor, d: Tensor) -> Tensor:
    half = d[:3] * 0.5
    r = torch.minimum(d[3].abs(), half.min())
    return _box(q, half - r) - r


def cylinder(q: Tensor, d: Tensor) -> Tensor:
    ex = length2(q[:, 0], q[:, 2]) - d[0]
    ey = q[:, 1].abs() - d[1] * 0.5
    outside = length2(torch.clamp(ex, min=0.0), torch.clamp(ey, min=0.0))
    return outside + torch.clamp(torch.maximum(ex, ey), max=0.0)


def capsule(q: Tensor, d: Tensor) -> Tensor:
    h = d[1] * 0.5
    y = q[:, 1] - torch.clamp(q[:, 1], -h, h)
    return torch.sqrt(q[:, 0] ** 2 + y**2 + q[:, 2] ** 2 + EPS) - d[0]


def torus(q: Tensor, d: Tensor) -> Tensor:
    return length2(length2(q[:, 0], q[:, 2]) - d[0], q[:, 1]) - d[1]


def cone(q: Tensor, d: Tensor) -> Tensor:
    """Capped cone: radius ``r_bottom`` at ``y = -h/2``, ``r_top`` at ``y = +h/2``."""
    r1, r2, h = d[0], d[1], d[2] * 0.5
    qx = length2(q[:, 0], q[:, 2])
    qy = q[:, 1]
    k1x, k1y = r2, h
    k2x, k2y = r2 - r1, 2.0 * h
    rr = torch.where(qy < 0.0, r1, r2)
    cax = qx - torch.minimum(qx, rr)
    cay = qy.abs() - h
    t = torch.clamp(((k1x - qx) * k2x + (k1y - qy) * k2y) / (k2x * k2x + k2y * k2y + EPS), 0.0, 1.0)
    cbx = qx - k1x + k2x * t
    cby = qy - k1y + k2y * t
    s = torch.where((cbx < 0.0) & (cay < 0.0), -1.0, 1.0).to(q.dtype)
    return s * torch.sqrt(torch.minimum(cax * cax + cay * cay, cbx * cbx + cby * cby) + EPS)


FUNCS: dict[str, Callable[[Tensor, Tensor], Tensor]] = {
    "sphere": sphere,
    "box": box,
    "round_box": round_box,
    "cylinder": cylinder,
    "capsule": capsule,
    "torus": torus,
    "cone": cone,
}


def evaluate(kind: str, q: Tensor, dims: Tensor) -> Tensor:
    return FUNCS[kind](q, dims)


def half_extent(kind: str, dims: tuple[float, ...]) -> tuple[float, float, float]:
    """Half extents of the local axis-aligned bounding box (x, y, z)."""
    if kind == "sphere":
        r = dims[0]
        return (r, r, r)
    if kind in ("box", "round_box"):
        return (dims[0] / 2, dims[1] / 2, dims[2] / 2)
    if kind == "cylinder":
        return (dims[0], dims[1] / 2, dims[0])
    if kind == "capsule":
        return (dims[0], dims[1] / 2 + dims[0], dims[0])
    if kind == "torus":
        return (dims[0] + dims[1], dims[1], dims[0] + dims[1])
    if kind == "cone":
        r = max(dims[0], dims[1])
        return (r, dims[2] / 2, r)
    raise ValueError(f"unknown primitive {kind}")
