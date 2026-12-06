"""Seeded procedural shapes with ground-truth programs, plus an organic blob set with none.

Every shape fits inside ``[-0.95, 0.95]^3`` and stands on ``y = -0.9`` where that makes sense.
The ``Shape.sdf`` callable is the *asset*: the encoder only ever sees samples of it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from nso import program as P
from nso.rng import rng
from nso.sdf import SDF, Tensor, evaluate_grid, marching_cubes

FLOOR = -0.9
CATEGORIES: tuple[str, ...] = ("chair", "table", "lamp", "vase", "mug", "bracket", "blob")


@dataclass(frozen=True)
class Shape:
    name: str
    seed: int
    program: P.Program | None
    sdf: SDF

    @property
    def category(self) -> str:
        return self.name


def _from_program(name: str, seed: int, prog: P.Program) -> Shape:
    prog = P.auto_name(prog)

    def fn(p: Tensor) -> Tensor:
        return P.sdf(prog, p.to(torch.float64)).to(p.dtype)

    return Shape(name, seed, prog, fn)


def chair(seed: int) -> Shape:
    g = rng(seed)
    seat_w, seat_d, seat_t = g.uniform(0.75, 1.0), g.uniform(0.65, 0.85), g.uniform(0.07, 0.1)
    seat_y = g.uniform(-0.15, 0.0)
    leg_r = g.uniform(0.035, 0.05)
    back_h, back_t = g.uniform(0.6, 0.8), g.uniform(0.06, 0.08)
    tilt = g.uniform(-0.25, -0.08)
    leg_h = seat_y - seat_t / 2 - FLOOR
    lx, lz = seat_w / 2 - leg_r * 1.5, seat_d / 2 - leg_r * 1.5
    seat = P.Prim("box", (seat_w, seat_t, seat_d), (0.0, seat_y, 0.0), name="seat")
    leg = P.Prim("cylinder", (leg_r, leg_h), (lx, FLOOR + leg_h / 2, lz), name="leg")
    legs = P.Mirror(0, P.Mirror(2, leg, name="legs_z"), name="legs")
    by = seat_y + seat_t / 2 + back_h / 2 * math.cos(tilt)
    bz = -seat_d / 2 + back_t / 2 + back_h / 2 * math.sin(tilt)
    back = P.Prim("box", (seat_w, back_h, back_t), (0.0, by, bz), rot=(tilt, 0.0, 0.0), name="back")
    root = P.union_all([seat, legs, back])
    return _from_program("chair", seed, P.Program(root, "chair"))


def table(seed: int) -> Shape:
    g = rng(seed)
    top_w, top_d, top_t = g.uniform(1.4, 1.8), g.uniform(0.8, 1.2), g.uniform(0.06, 0.1)
    top_y = g.uniform(0.1, 0.3)
    leg_s = g.uniform(0.06, 0.1)
    corner = g.uniform(0.01, 0.03)
    leg_h = top_y - top_t / 2 - FLOOR
    top = P.Prim("round_box", (top_w, top_t, top_d, corner), (0.0, top_y, 0.0), name="top")
    leg = P.Prim(
        "box",
        (leg_s, leg_h, leg_s),
        (top_w / 2 - leg_s, FLOOR + leg_h / 2, top_d / 2 - leg_s),
        name="leg",
    )
    root = P.union_all([top, P.Mirror(0, P.Mirror(2, leg, name="legs_z"), name="legs")])
    return _from_program("table", seed, P.Program(root, "table"))


def lamp(seed: int) -> Shape:
    g = rng(seed)
    base_r, base_h = g.uniform(0.3, 0.4), g.uniform(0.06, 0.1)
    pole_r = g.uniform(0.025, 0.04)
    shade_h = g.uniform(0.45, 0.6)
    shade_bottom, shade_top = g.uniform(0.45, 0.6), g.uniform(0.2, 0.3)
    wall = 0.035
    shade_y = 0.9 - shade_h / 2
    pole_h = shade_y - (FLOOR + base_h)
    base = P.Prim("cylinder", (base_r, base_h), (0.0, FLOOR + base_h / 2, 0.0), name="base")
    pole = P.Prim("cylinder", (pole_r, pole_h), (0.0, FLOOR + base_h + pole_h / 2, 0.0), name="pole")
    outer = P.Prim("cone", (shade_bottom, shade_top, shade_h), (0.0, shade_y, 0.0), name="shade")
    slope = (shade_bottom - shade_top) / shade_h
    inner = P.Prim(  # same slope, extended 0.1 past both ends so the shade is open
        "cone",
        (shade_bottom - wall + slope * 0.1, shade_top - wall - slope * 0.1, shade_h + 0.2),
        (0.0, shade_y, 0.0),
        name="shade_inner",
    )
    stand = P.Op("union", base, pole, k=float(g.uniform(0.04, 0.08)), name="stand")
    root = P.Op("union", stand, P.Op("diff", outer, inner, name="shade_shell"), name="lamp")
    return _from_program("lamp", seed, P.Program(root, "lamp"))


def vase(seed: int) -> Shape:
    """A revolved piecewise-linear profile: stacked capped cones, hollowed by a cylinder."""
    g = rng(seed)
    heights = g.dirichlet([3.0, 2.0, 1.5]) * g.uniform(1.4, 1.7)
    r0, r1, r2, r3 = g.uniform(0.25, 0.35), g.uniform(0.4, 0.55), g.uniform(0.15, 0.25), g.uniform(0.2, 0.3)
    radii = [r0, r1, r2, r3]
    y = FLOOR
    parts: list[P.Node] = []
    for i, h in enumerate(heights):
        parts.append(
            P.Prim("cone", (radii[i], radii[i + 1], float(h)), (0.0, y + h / 2, 0.0), name=f"band{i}")
        )
        y += float(h)
    body = P.union_all(parts, k=0.02)
    cavity_r = min(radii[2], radii[3]) - 0.04
    cavity = P.Prim(
        "cylinder", (cavity_r, y - FLOOR), (0.0, FLOOR + 0.08 + (y - FLOOR) / 2, 0.0), name="cavity"
    )
    root = P.Op("diff", body, cavity, name="vase")
    return _from_program("vase", seed, P.Program(root, "vase"))


def mug(seed: int) -> Shape:
    g = rng(seed)
    r, h, wall = g.uniform(0.4, 0.5), g.uniform(0.9, 1.2), g.uniform(0.04, 0.06)
    hr, ht = g.uniform(0.22, 0.3), g.uniform(0.05, 0.07)
    cy = FLOOR + h / 2
    body = P.Prim("cylinder", (r, h), (-0.15, cy, 0.0), name="body")
    handle = P.Prim("torus", (hr, ht), (-0.15 + r, cy, 0.0), axis=2, name="handle")
    inner = P.Prim("cylinder", (r - wall, h), (-0.15, cy + wall, 0.0), name="inside")
    root = P.Op("diff", P.Op("union", body, handle, name="outer"), inner, name="mug")
    return _from_program("mug", seed, P.Program(root, "mug"))


def bracket(seed: int) -> Shape:
    """An L bracket with a fillet (smooth union) and three drilled holes."""
    g = rng(seed)
    w, d, t = g.uniform(1.2, 1.6), g.uniform(0.8, 1.0), g.uniform(0.1, 0.16)
    h = g.uniform(0.9, 1.2)
    hole_r = g.uniform(0.07, 0.1)
    base = P.Prim("box", (w, t, d), (0.0, FLOOR + t / 2, 0.0), name="base")
    wall = P.Prim("box", (w, h, t), (0.0, FLOOR + h / 2, -d / 2 + t / 2), name="wall")
    body = P.Op("union", base, wall, k=float(g.uniform(0.06, 0.12)), name="body")
    hole = P.Prim("cylinder", (hole_r, t * 3), (w / 4, FLOOR + t / 2, d / 8), name="hole")
    holes = P.Mirror(0, hole, name="holes")
    slot = P.Prim("cylinder", (hole_r, t * 3), (0.0, FLOOR + h * 0.65, -d / 2 + t / 2), axis=2, name="slot")
    root = P.Op("diff", P.Op("diff", body, holes, name="drilled"), slot, name="bracket")
    return _from_program("bracket", seed, P.Program(root, "bracket"))


@dataclass(frozen=True)
class BlobField:
    """Level set of a sum of Gaussians; distance approximated by ``(T - f) / |grad f|``."""

    centers: np.ndarray
    sigmas: np.ndarray
    amps: np.ndarray
    level: float

    def __call__(self, p: Tensor) -> Tensor:
        c = torch.from_numpy(self.centers).to(p.dtype)
        s = torch.from_numpy(self.sigmas).to(p.dtype)
        a = torch.from_numpy(self.amps).to(p.dtype)
        diff = p[:, None, :] - c[None, :, :]
        r2 = (diff * diff).sum(-1)
        w = a * torch.exp(-r2 / (2 * s * s))
        f = w.sum(-1)
        grad = -(w[:, :, None] * diff / (s * s)[None, :, None]).sum(1)
        gnorm = torch.sqrt((grad * grad).sum(-1) + 1e-12)
        d = (self.level - f) / torch.clamp(gnorm, min=0.5)
        return torch.clamp(d, -1.0, 1.0)


def blob(seed: int) -> Shape:
    g = rng(seed)
    k = int(g.integers(6, 10))
    centers = g.uniform(-0.45, 0.45, size=(k, 3))
    sigmas = g.uniform(0.15, 0.28, size=k)
    amps = g.uniform(0.8, 1.2, size=k)
    return Shape("blob", seed, None, BlobField(centers, sigmas, amps, level=0.5))


GENERATORS: dict[str, Callable[[int], Shape]] = {
    "chair": chair,
    "table": table,
    "lamp": lamp,
    "vase": vase,
    "mug": mug,
    "bracket": bracket,
    "blob": blob,
}


def make(category: str, seed: int) -> Shape:
    if category not in GENERATORS:
        raise ValueError(f"unknown shape {category}; choose from {', '.join(CATEGORIES)}")
    return GENERATORS[category](seed)


# ---------------------------------------------------------------- the asset file (.npz)

OCC_RES = 128


@dataclass(frozen=True)
class Asset:
    """Samples of a shape: what the encoder sees, plus a reference occupancy grid for metrics."""

    name: str
    seed: int
    points: np.ndarray  # (N, 3) float32 sample positions
    sdf: np.ndarray  # (N,) float32 signed distances
    surface: np.ndarray  # (M, 3) float32 points on the surface
    occupancy: np.ndarray  # (OCC_RES,)*3 bool reference occupancy
    program_json: str  # ground-truth program, "" for the blob set


def surface_points(fn: SDF, count: int, seed: int, res: int = 96) -> np.ndarray:
    vol = evaluate_grid(fn, res)
    if vol.min() >= 0 or vol.max() <= 0:
        raise ValueError("shape has no surface inside the bounds")
    verts, faces = marching_cubes(vol)
    tri = verts[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    g = rng(seed)
    idx = g.choice(len(faces), size=count, p=area / area.sum())
    u, v = g.random(count), g.random(count)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[idx]
    pts = t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])
    return np.asarray(pts, dtype=np.float32)


def sample_asset(
    shape: Shape, n_surface: int = 60_000, n_near: int = 120_000, n_uniform: int = 60_000
) -> Asset:
    from nso.sdf import evaluate_points

    g = rng(shape.seed + 1_000_003)
    surf = surface_points(shape.sdf, n_surface, shape.seed + 17)
    near_src = surf[g.integers(0, len(surf), size=n_near)]
    sig = np.where(g.random(n_near) < 0.7, 0.01, 0.05)[:, None]
    near = near_src + g.normal(0.0, 1.0, size=near_src.shape) * sig
    uni = g.uniform(-1.0, 1.0, size=(n_uniform, 3))
    pts = np.clip(np.concatenate([near, uni]), -1.0, 1.0).astype(np.float32)
    d = evaluate_points(shape.sdf, pts)
    occ = evaluate_grid(shape.sdf, OCC_RES) < 0
    return Asset(
        shape.name,
        shape.seed,
        pts,
        d,
        surf,
        occ,
        "" if shape.program is None else P.to_json(shape.program),
    )


def save_asset(asset: Asset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        name=np.array(asset.name),
        seed=np.array(asset.seed),
        points=asset.points,
        sdf=asset.sdf,
        surface=asset.surface,
        occupancy=np.packbits(asset.occupancy.reshape(-1)),
        program=np.array(asset.program_json),
    )


def load_asset(path: Path) -> Asset:
    with np.load(path, allow_pickle=False) as z:
        occ = np.unpackbits(z["occupancy"])[: OCC_RES**3].astype(bool).reshape((OCC_RES,) * 3)
        return Asset(
            str(z["name"]),
            int(z["seed"]),
            z["points"],
            z["sdf"],
            z["surface"],
            occ,
            str(z["program"]),
        )
