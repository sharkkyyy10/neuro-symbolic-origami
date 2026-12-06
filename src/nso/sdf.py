"""Shared signed-distance helpers: safe norms, frames, grids and sampling.

Conventions used throughout the package:

* Space is right-handed, ``y`` points up, and every shape lives inside the cube ``[-1, 1]^3``.
* A primitive is defined in a local frame whose main axis is ``y``. Its ``axis`` code (0, 1, 2 for
  x, y, z) swaps that main axis onto a world axis at no parameter cost; an optional Euler rotation
  (XYZ order, radians) handles everything else.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import cast

import numpy as np
import torch

Tensor = torch.Tensor
SDF = Callable[[Tensor], Tensor]

BOUND = 1.0
EPS = 1e-18


def length(v: Tensor, dim: int = -1) -> Tensor:
    """Euclidean norm with a finite gradient at zero."""
    return torch.sqrt((v * v).sum(dim=dim) + EPS)


def length2(x: Tensor, y: Tensor) -> Tensor:
    return torch.sqrt(x * x + y * y + EPS)


def rotation_matrix(rx: Tensor, ry: Tensor, rz: Tensor) -> Tensor:
    """Rotation ``R = Rz @ Ry @ Rx`` (XYZ Euler angles, radians), differentiable."""
    cx, sx = torch.cos(rx), torch.sin(rx)
    cy, sy = torch.cos(ry), torch.sin(ry)
    cz, sz = torch.cos(rz), torch.sin(rz)
    one, zero = torch.ones_like(rx), torch.zeros_like(rx)
    mx = torch.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx]).reshape(3, 3)
    my = torch.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy]).reshape(3, 3)
    mz = torch.stack([cz, -sz, zero, sz, cz, zero, zero, zero, one]).reshape(3, 3)
    return mz @ my @ mx


def to_local(p: Tensor, pos: Tensor, rot: Tensor | None, axis: int) -> Tensor:
    """World points ``(N, 3)`` to a primitive's local frame (inverse of translate, rotate, axis swap)."""
    q = p - pos
    if rot is not None:
        r = rotation_matrix(rot[0], rot[1], rot[2])
        q = q @ r  # row vectors: q @ R == (R^T q^T)^T
    if axis == 0:
        q = q[:, [1, 0, 2]]
    elif axis == 2:
        q = q[:, [0, 2, 1]]
    return q


def grid_points(res: int, bound: float = BOUND, dtype: torch.dtype = torch.float32) -> Tensor:
    """Cell-centred points of a ``res^3`` grid over ``[-bound, bound]^3`` in ``ij`` order, ``(res^3, 3)``."""
    axis = (torch.arange(res, dtype=dtype) + 0.5) / res * (2 * bound) - bound
    gx, gy, gz = torch.meshgrid(axis, axis, axis, indexing="ij")
    return torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)


def evaluate_grid(fn: SDF, res: int, bound: float = BOUND, chunk: int = 262_144) -> np.ndarray:
    """Evaluate ``fn`` on a ``res^3`` grid and return a float32 array of shape ``(res, res, res)``."""
    pts = grid_points(res, bound)
    out = np.empty(pts.shape[0], dtype=np.float32)
    with torch.no_grad():
        for i in range(0, pts.shape[0], chunk):
            out[i : i + chunk] = fn(pts[i : i + chunk]).float().numpy()
    return out.reshape(res, res, res)


def evaluate_points(fn: SDF, pts: np.ndarray, chunk: int = 262_144) -> np.ndarray:
    out = np.empty(pts.shape[0], dtype=np.float32)
    with torch.no_grad():
        for i in range(0, pts.shape[0], chunk):
            out[i : i + chunk] = fn(torch.from_numpy(pts[i : i + chunk]).float()).float().numpy()
    return out


def deg(rad: float) -> float:
    return rad * 180.0 / math.pi


def marching_cubes(
    vol: np.ndarray, level: float = 0.0, bound: float = BOUND
) -> tuple[np.ndarray, np.ndarray]:
    """Mesh the ``level`` set of a cell-centred grid over ``[-bound, bound]^3``; returns (verts, faces)."""
    from skimage import measure

    res = vol.shape[0]
    step = 2 * bound / res
    verts, faces, _, _ = measure.marching_cubes(vol, level, spacing=(step, step, step))  # type: ignore[no-untyped-call]
    return cast(np.ndarray, verts) - bound + step / 2, cast(np.ndarray, faces)
