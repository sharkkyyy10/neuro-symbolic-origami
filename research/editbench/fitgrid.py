"""A scoring grid fitted to each part, shared by every method.

Many Fusion parts are plates only a few cells thick on a uniform 128^3 grid over [-1, 1]^3, and some
fall between its cell centres entirely, so overlap there measures rounding. Here each axis puts
``FINE`` equal cells across the box holding the original and all its edited versions, then ``SIDE``
cells growing geometrically out to each bound, so material anywhere in [-1, 1]^3 still counts.
Overlap is weighted by cell volume. The box comes from the originals only, never from a method.
"""

from __future__ import annotations

import numpy as np

FINE, SIDE = 96, 32
RES = FINE + 2 * SIDE
PAD = 0.02


def _graded(first: float, total: float) -> np.ndarray:
    """``SIDE`` cell widths summing to ``total``, growing from about ``first`` by a fixed ratio."""
    if first * SIDE >= total:
        return np.full(SIDE, total / SIDE)
    lo, hi = 1.0, 4.0
    for _ in range(80):
        q = 0.5 * (lo + hi)
        lo, hi = (q, hi) if first * float(np.sum(q ** np.arange(SIDE))) < total else (lo, q)
    w = first * hi ** np.arange(SIDE)
    return w * (total / w.sum())


def edges(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Cell edges per axis, shape ``(3, RES + 1)``, for a box ``lo..hi`` inside [-1, 1]^3."""
    out = []
    for a, b in zip(lo, hi, strict=True):
        pad = PAD * (b - a)
        a, b = max(a - pad, -0.9999), min(b + pad, 0.9999)
        w = (b - a) / FINE
        widths = np.concatenate([_graded(w, a + 1.0)[::-1], np.full(FINE, w), _graded(w, 1.0 - b)])
        out.append(np.concatenate([[-1.0], -1.0 + np.cumsum(widths)]))
    return np.stack(out)


def points(e: np.ndarray) -> np.ndarray:
    c = 0.5 * (e[:, 1:] + e[:, :-1])
    return np.stack(np.meshgrid(*c, indexing="ij"), axis=-1).reshape(-1, 3)


def weights(e: np.ndarray) -> np.ndarray:
    w = np.diff(e, axis=1)
    return np.einsum("i,j,k->ijk", *w).reshape(-1)


def unpack(b: np.ndarray) -> np.ndarray:
    return np.unpackbits(b)[: RES**3].astype(bool)


def iou(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    """Volume-weighted IoU; 0 when either side is empty, so nothing can score by being absent."""
    if not a.any() or not b.any():
        return 0.0
    return float(w[a & b].sum() / w[a | b].sum())


def pick_radius(found: list[tuple[float, float]]) -> int:
    """Which of several circles on one axis an edit means, from (radius / edited radius, overlap).

    The closest radius wins; between radii within 5% of the closest, the larger overlap does.
    """
    gap = np.abs(np.log([f[0] for f in found]))
    near = np.flatnonzero(gap <= gap.min() + 0.05)
    return int(min(near, key=lambda i: (-found[i][1], gap[i])))


def fill(v: np.ndarray, f: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Occupancy of a closed, outward-oriented mesh at the grid's cell centres.

    One ray per (x, y) column: every triangle it crosses adds its orientation to the winding number
    of the cells below the crossing. The columns are nudged by about 1e-9 so none meets an edge.
    """
    cx, cy, cz = 0.5 * (e[:, 1:] + e[:, :-1])
    cx, cy = cx + 1.2345e-9, cy + 2.7182e-9
    wind = np.zeros((RES, RES, RES + 1), dtype=np.int32)
    tri = v[f]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    lo, hi = tri.min(1), tri.max(1)
    i0, i1 = np.searchsorted(cx, lo[:, 0]), np.searchsorted(cx, hi[:, 0])
    j0, j1 = np.searchsorted(cy, lo[:, 1]), np.searchsorted(cy, hi[:, 1])
    for t in np.flatnonzero((area != 0) & (i1 > i0) & (j1 > j0)):
        x, y = cx[i0[t] : i1[t], None], cy[None, j0[t] : j1[t]]
        (ax, ay, az), (bx, by, bz), (qx, qy, qz) = a[t], b[t], c[t]
        u = ((bx - x) * (qy - y) - (by - y) * (qx - x)) / area[t]
        w = ((qx - x) * (ay - y) - (qy - y) * (ax - x)) / area[t]
        s = 1.0 - u - w
        ii, jj = np.nonzero((u >= 0) & (w >= 0) & (s >= 0))
        z = (u * az + w * bz + s * qz)[ii, jj]
        k = np.searchsorted(cz, z)  # cells 0..k-1 lie below the crossing
        np.add.at(wind, (ii + i0[t], jj + j0[t], k), 1 if area[t] > 0 else -1)
    above = np.cumsum(wind[:, :, ::-1], axis=2)[:, :, ::-1][:, :, 1:]
    return (above > 0).reshape(-1)
