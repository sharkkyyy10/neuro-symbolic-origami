"""Meaning Budget Benchmark (MBB) runner."""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import zstandard

from nso import __version__
from nso.rng import rng

PROTOCOL = "neuro-symbolic-origami"


@dataclass(frozen=True)
class Point:
    budget: float
    quality: float
    ci_low: float
    ci_high: float
    n: int


def bootstrap_ci(values: np.ndarray, seed: int, resamples: int = 1000) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean, seeded."""
    if values.size == 1:
        v = float(values[0])
        return v, v
    gen = rng(seed)
    idx = gen.integers(0, values.size, size=(resamples, values.size))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _grid(res: int) -> np.ndarray:
    axis = (np.arange(res) + 0.5) / res * 2.0 - 1.0
    return np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def run(quick: bool, seed: int = 1234) -> dict[str, Any]:
    """Bootstrap-stage benchmark: a sphere, its bounding-box program and a voxel baseline."""
    gen = rng(seed)
    radii = gen.uniform(0.4, 0.8, size=2 if quick else 6)
    ref = _grid(64)
    norm = np.linalg.norm(ref, axis=-1)
    ours: list[tuple[float, float]] = []
    vox: dict[int, list[tuple[float, float]]] = {16: [], 32: []}
    for r in radii:
        gt = norm < r
        box = np.all(np.abs(ref) < r, axis=-1)
        ours.append((12.0, _iou(gt, box)))
        for res in vox:
            occ = np.linalg.norm(_grid(res), axis=-1) < r
            size = len(zstandard.ZstdCompressor(level=19).compress(np.packbits(occ).tobytes()))
            up = occ.repeat(64 // res, 0).repeat(64 // res, 1).repeat(64 // res, 2)
            vox[res].append((float(size), _iou(gt, up)))

    def point(rows: list[tuple[float, float]], s: int) -> Point:
        arr = np.array(rows)
        q = arr[:, 1]
        lo, hi = bootstrap_ci(q, seed + s)
        return Point(float(arr[:, 0].mean()), float(q.mean()), lo, hi, len(rows))

    runs = [
        {"method": "ours_program", "points": [point(ours, 1).__dict__]},
        {
            "method": "baseline:voxel_zstd",
            "points": sorted((point(v, res).__dict__ for res, v in vox.items()), key=lambda p: p["budget"]),
        },
    ]
    return {
        "mbb_version": 1,
        "protocol": PROTOCOL,
        "protocol_version": __version__,
        "task": "sphere_bootstrap",
        "quality_metric": "iou_64",
        "budget_unit": "bytes",
        "runs": runs,
        "environment": {
            "python": platform.python_version(),
            "platform": f"{sys.platform}-{platform.machine()}",
            "seed": seed,
        },
        "generated_by": f"nso bench {'--quick' if quick else '--full'} --out results/mbb.json",
    }


def write(doc: dict[str, Any], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
