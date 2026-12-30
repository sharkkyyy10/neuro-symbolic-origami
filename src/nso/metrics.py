"""Quality metrics against the ground truth: volumetric IoU and symmetric Chamfer distance."""

from __future__ import annotations

import numpy as np

from nso.rng import rng
from nso.sdf import SDF, evaluate_grid, marching_cubes

IOU_RES = 128


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.logical_or(a, b).sum())
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def occupancy(fn: SDF, res: int = IOU_RES) -> np.ndarray:
    return evaluate_grid(fn, res) < 0


def surface_samples(vol: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Uniform samples on the zero level set of a cell-centred grid (empty if there is none)."""
    if np.min(vol) >= 0 or np.max(vol) <= 0:
        return np.zeros((0, 3), dtype=np.float64)
    verts, faces = marching_cubes(vol)
    tri = verts[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if area.sum() <= 0:
        return np.asarray(verts, dtype=np.float64)
    g = rng(seed)
    idx = g.choice(len(faces), size=count, p=area / area.sum())
    u, v = g.random(count), g.random(count)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[idx]
    return np.asarray(t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0]))


def chamfer(a: np.ndarray, b: np.ndarray) -> float:
    """Mean symmetric nearest-neighbour distance between two point sets (inf if one is empty)."""
    from scipy.spatial import cKDTree

    if len(a) == 0 or len(b) == 0:
        return float("inf")
    da, _ = cKDTree(b).query(a)
    db, _ = cKDTree(a).query(b)
    return float((np.mean(da) + np.mean(db)) / 2)


def chamfer_fields(fn: SDF, ref: SDF, res: int = 128, count: int = 30_000, seed: int = 0) -> float:
    return chamfer(
        surface_samples(evaluate_grid(fn, res), count, seed),
        surface_samples(evaluate_grid(ref, res), count, seed + 1),
    )
