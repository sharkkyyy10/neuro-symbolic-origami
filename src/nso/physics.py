"""Physics of a program: mass, centre of mass, footprint and how far it can tilt before it tips.

The program is voxelised at ``res^3`` cell centres over the bounding cube and treated as solid material
of one density, with each cell weighted by its partial volume from the exact distance. The product
rests on its lowest point; the footprint is the convex hull of a fine slice just above the floor.
The tipping angle is ``atan(d / h)``, where ``d`` is the signed distance from
the centre of mass (seen from above) to the footprint's edge (negative outside) and ``h`` the height of
the centre of mass above the floor: the product stays up while it is tilted less than that.

The site's TypeScript twin (``site/src/physics``) runs the same algorithm on the same grid; shared
vectors pin the two together.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from nso import program as P
from nso.sdf import grid_points

RES = 64

DENSITY: dict[str, float] = {  # kg / m^3, solid material
    "oak": 750.0,
    "walnut": 640.0,
    "birch plywood": 680.0,
    "white laminate": 650.0,
    "black ash": 670.0,
    "powder-coated steel": 7850.0,
    "brushed aluminium": 2700.0,
    "terracotta": 1800.0,
}


@dataclass(frozen=True)
class Physics:
    volume_l: float  # litres
    mass_kg: float
    com_mm: tuple[float, float, float]  # centre of mass; y is measured up from the floor
    height_mm: float
    footprint_mm: list[tuple[float, float]]  # convex hull (x, z), counter-clockwise
    footprint_area_cm2: float
    tip_angle_deg: float  # negative: it falls over as it stands
    stable: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def hull(points: np.ndarray) -> np.ndarray:
    """Convex hull (Andrew's monotone chain), counter-clockwise, without repeated end point."""
    pts = sorted({(float(x), float(y)) for x, y in points})
    if len(pts) <= 2:
        return np.array(pts, dtype=np.float64).reshape(-1, 2)

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], dtype=np.float64)


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    t = 0.0 if denom == 0 else min(1.0, max(0.0, float((p - a) @ ab) / denom))
    return float(np.linalg.norm(p - (a + t * ab)))


def signed_distance_to_polygon(p: np.ndarray, poly: np.ndarray) -> float:
    """Distance from ``p`` to the polygon's boundary, positive inside (convex, CCW), negative outside."""
    n = len(poly)
    if n == 0:
        return -math.inf
    if n == 1:
        return -float(np.linalg.norm(p - poly[0]))
    edges = [(poly[i], poly[(i + 1) % n]) for i in range(n if n > 2 else 1)]
    d = min(_seg_dist(p, a, b) for a, b in edges)
    if n < 3:
        return -d  # a point or line contact cannot hold anything up
    inside = all((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0 for a, b in edges)
    return d if inside else -d


FOOT_RES = 256  # resolution of the floor slice used for the footprint


def footprint_slice(prog: P.Program, floor_y: float, res: int = FOOT_RES) -> np.ndarray:
    """Corners of every fine (x, z) cell whose centre is inside the program just above the floor."""
    cell = 2.0 / res
    axis = (np.arange(res) + 0.5) * cell - 1.0
    gx, gz = np.meshgrid(axis, axis, indexing="ij")
    y = np.full(gx.size, floor_y + cell)
    pts = torch.from_numpy(np.stack([gx.ravel(), y, gz.ravel()], axis=1))
    with torch.no_grad():
        inside = (P.sdf(prog, pts) < 0).numpy()
    c = np.stack([gx.ravel()[inside], gz.ravel()[inside]], axis=1)
    h = cell / 2
    return np.concatenate([c + np.array([dx, dz]) for dx in (-h, h) for dz in (-h, h)]) if len(c) else c


def analyse(prog: P.Program, mm_per_unit: float = 500.0, material: str = "oak", res: int = RES) -> Physics:
    """Mass properties and static stability; see the module docstring for the method."""
    if material not in DENSITY:
        raise ValueError(f"unknown material {material}")
    pts = grid_points(res).to(torch.float64)
    cell = 2.0 / res
    with torch.no_grad():
        d = P.sdf(prog, pts).numpy()
    w = np.clip(0.5 - d / cell, 0.0, 1.0)  # partial volume of each cell, from the exact distance
    occ = w > 0
    if not occ.any():
        raise ValueError("the program has no volume at this resolution")
    cells, wt = pts.numpy()[occ], w[occ]
    floor = float(np.min(cells[:, 1] + cell / 2 - wt * cell))  # a cell filled to w from its top
    volume_u = float(wt.sum()) * cell**3
    com = (cells * wt[:, None]).sum(axis=0) / wt.sum()
    poly = hull(footprint_slice(prog, floor))
    dist = signed_distance_to_polygon(com[[0, 2]], poly)
    h = float(com[1]) - floor
    tip = math.degrees(math.atan2(dist, h)) if math.isfinite(dist) else -90.0
    top = float(np.max(cells[:, 1] - cell / 2 + wt * cell))
    s = mm_per_unit
    area = 0.0
    if len(poly) >= 3:
        x, z = poly[:, 0], poly[:, 1]
        area = 0.5 * abs(float(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1))))
    volume_m3 = volume_u * (s / 1000.0) ** 3
    return Physics(
        volume_l=round(volume_m3 * 1000.0, 6),
        mass_kg=round(volume_m3 * DENSITY[material], 6),
        com_mm=(round(float(com[0]) * s, 3), round(h * s, 3), round(float(com[2]) * s, 3)),
        height_mm=round((top - floor) * s, 3),
        footprint_mm=[(round(float(a) * s, 3), round(float(b) * s, 3)) for a, b in poly],
        footprint_area_cm2=round(area * s * s / 100.0, 3),
        tip_angle_deg=round(tip, 4),
        stable=tip > 0,
    )
