"""Meaning Budget Benchmark (MBB): shape quality (IoU at 128^3) against compressed size in bytes.

Every method compresses the same asset. Ours runs the real encoder (neural field, then search); the
baselines compress the asset directly. Each method contributes several (bytes, IoU) points; a point
is the mean over shapes, with a seeded 95% bootstrap interval over shapes.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import zstandard

from nso import __version__, container, metrics, neural, residual, search, shapes
from nso import program as P
from nso.pipeline import field_fn
from nso.rng import rng
from nso.sdf import evaluate_grid, marching_cubes

PROTOCOL = "neuro-symbolic-origami"
RES = metrics.IOU_RES


@dataclass(frozen=True)
class BenchConfig:
    name: str
    shapes: tuple[tuple[str, int], ...]
    field: neural.FieldConfig
    search: search.SearchConfig
    baseline_widths: tuple[int, ...]
    voxel_res: tuple[int, ...]
    mesh_res: tuple[int, ...]
    taus: tuple[float, ...]
    workers: int
    seed: int


def quick_config(seed: int = 1234) -> BenchConfig:
    return BenchConfig(
        name="quick",
        shapes=(("table", 0), ("mug", 0)),
        field=neural.FieldConfig(
            width=64, n_freq=16, steps=400, lr=5e-3, batch=3072, eik_batch=768, seed=seed % 1000
        ),
        search=search.SearchConfig(
            n_points=10_000,
            grid_res=48,
            max_steps=8,
            cand_steps=60,
            screen_keep=5,
            refine_every_steps=30,
            final_steps=150,
            prune_steps=30,
            seed=seed % 1000,
        ),
        baseline_widths=(),
        voxel_res=(16, 32),
        mesh_res=(16, 32),
        taus=(0.01,),
        workers=1,
        seed=seed,
    )


def full_config(seed: int = 1234) -> BenchConfig:
    cats = ("chair", "table", "lamp", "vase", "mug", "bracket", "blob")
    return BenchConfig(
        name="full",
        shapes=tuple((c, s) for c in cats for s in (11, 12)),
        field=neural.FieldConfig(seed=seed % 1000),
        search=search.SearchConfig(seed=seed % 1000),
        baseline_widths=(32, 64),
        voxel_res=(16, 32, 64),
        mesh_res=(16, 32, 64),
        taus=(0.02, 0.01, 0.005),
        workers=4,
        seed=seed,
    )


# ---------------------------------------------------------------- baselines


def zstd(raw: bytes) -> bytes:
    return zstandard.ZstdCompressor(level=19).compress(raw)


def voxel_baseline(occ: np.ndarray, res: int) -> tuple[int, np.ndarray]:
    """Occupancy at ``res^3`` (box-filtered from the reference), bit-packed and zstd'd."""
    f = RES // res
    coarse = occ.reshape(res, f, res, f, res, f).mean(axis=(1, 3, 5)) >= 0.5
    size = len(zstd(np.packbits(coarse).tobytes()))
    up = coarse.repeat(f, 0).repeat(f, 1).repeat(f, 2)
    return size, up


def rasterise(verts: np.ndarray, faces: np.ndarray, res: int = RES) -> np.ndarray:
    """Solid occupancy of a closed mesh at voxel centres, by ray parity along z.

    Each (triangle, xy column) pair that the column's centre hits contributes one crossing at height
    z; a voxel is inside when the number of crossings below its centre is odd.
    """
    voxel = 2.0 / res
    tri = verts[faces]  # (T, 3, 3)

    def centre(v: np.ndarray) -> np.ndarray:  # world -> fractional voxel index
        return np.asarray((v + 1.0) / voxel - 0.5)

    lo = np.clip(np.ceil(centre(tri[:, :, :2].min(axis=1))), 0, res - 1).astype(np.int64)
    hi = np.clip(np.floor(centre(tri[:, :, :2].max(axis=1))), 0, res - 1).astype(np.int64)
    span = np.maximum(hi - lo + 1, 0)
    valid = (span[:, 0] > 0) & (span[:, 1] > 0) & (centre(tri[:, :, :2].max(axis=1)) >= 0).all(axis=1)
    crossings = np.zeros((res, res, res + 1), dtype=np.int32)
    t_idx = np.nonzero(valid)[0]
    for start in range(0, len(t_idx), 20_000):
        ids = t_idx[start : start + 20_000]
        nx, ny = span[ids, 0], span[ids, 1]
        counts = nx * ny
        rep = np.repeat(np.arange(len(ids)), counts)
        offs = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        ix = lo[ids, 0][rep] + offs // ny[rep]
        iy = lo[ids, 1][rep] + offs % ny[rep]
        # rays sit a tiny irrational fraction off the voxel centres so they never graze mesh edges
        px = (ix + 0.5 + 1.4142e-4) * voxel - 1.0
        py = (iy + 0.5 + 1.7321e-4) * voxel - 1.0
        t = tri[ids][rep]
        ax, ay, bx, by, cx, cy = t[:, 0, 0], t[:, 0, 1], t[:, 1, 0], t[:, 1, 1], t[:, 2, 0], t[:, 2, 1]
        det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        ok = np.abs(det) > 1e-14
        det = np.where(ok, det, 1.0)
        w1 = ((bx - px) * (cy - py) - (cx - px) * (by - py)) / det
        w2 = ((cx - px) * (ay - py) - (ax - px) * (cy - py)) / det
        w3 = 1.0 - w1 - w2
        hit = ok & (w1 >= 0) & (w2 >= 0) & (w3 > 0)
        z = w1 * t[:, 0, 2] + w2 * t[:, 1, 2] + w3 * t[:, 2, 2]
        k = np.clip(np.ceil(centre(z)), 0, res).astype(np.int64)
        np.add.at(crossings, (ix[hit], iy[hit], k[hit]), 1)
    below = np.cumsum(crossings, axis=2)[:, :, :res]
    return np.asarray(below % 2 == 1)


def mesh_baseline(fn: Any, res: int, bits: int = 12) -> tuple[int, np.ndarray]:
    """Marching cubes on a ``res^3`` sampling of the asset's field, vertices quantised, all zstd'd."""
    coarse = evaluate_grid(fn, res)
    if np.min(coarse) >= 0 or np.max(coarse) <= 0:  # the shape vanished at this resolution
        return 8, np.zeros((RES, RES, RES), dtype=bool)
    verts, faces = marching_cubes(coarse)
    levels = (1 << bits) - 1
    q = np.round((verts + 1.0) / 2.0 * levels).astype(np.uint16)
    payload = q.tobytes() + faces.astype(np.uint32).tobytes()
    size = len(zstd(payload)) + 8  # + vertex and face counts
    deq = q.astype(np.float64) / levels * 2.0 - 1.0
    return size, rasterise(deq, faces)


# ---------------------------------------------------------------- one shape


def _occ(fn: Any) -> np.ndarray:
    return evaluate_grid(fn, RES) < 0


def run_shape(cat: str, seed: int, cfg: BenchConfig, threads: int) -> dict[str, Any]:
    torch.set_num_threads(threads)
    t0 = time.time()
    shape = shapes.make(cat, seed)
    asset = shapes.sample_asset(shape)
    ref = asset.occupancy
    rows: list[dict[str, Any]] = []

    def add(method: str, level: str, size: int, occ: np.ndarray, **extra: Any) -> None:
        rows.append({"method": method, "level": level, "bytes": size, "iou": metrics.iou(occ, ref), **extra})

    field = neural.train(asset, cfg.field)
    fn = field_fn(field)
    add("baseline:neural_fp16", f"w{cfg.field.width}", len(neural.to_fp16_bytes(field)), _occ(fn))
    for w in cfg.baseline_widths:
        small = neural.train(asset, neural.FieldConfig(width=w, steps=cfg.field.steps, seed=cfg.field.seed))
        add("baseline:neural_fp16", f"w{w}", len(neural.to_fp16_bytes(small)), _occ(field_fn(small)))
    t_field = time.time() - t0

    res = search.search(fn, asset.surface, cfg.search, name=cat)
    t_search = time.time() - t0 - t_field
    progs = [*res.snapshots, res.program]
    for i, prog in enumerate(progs):
        q = container.quantize(prog)
        data = container.encode(container.NsoFile(q))
        level = "final" if i == len(progs) - 1 else f"step{i + 1}"
        add("ours_program", level, len(data), _occ(residual.corrected(q, None)), params=P.count_params(q))
    final = container.quantize(res.program)
    for tau in cfg.taus:
        r = residual.fit_residual_samples(asset.points, asset.sdf, final, tau)
        f = container.NsoFile(final, r)
        add(
            "ours_program+residual", f"tau{tau}", len(container.encode(f)), _occ(residual.corrected(final, r))
        )
    for vr in cfg.voxel_res:
        size, occ = voxel_baseline(ref, vr)
        add("baseline:voxel_zstd", f"v{vr}", size, occ)
    for mr in cfg.mesh_res:
        size, occ = mesh_baseline(shape.sdf, mr)
        add("baseline:mesh_quantized", f"m{mr}", size, occ)
    final_fn = residual.corrected(final, None)
    return {
        "shape": cat,
        "seed": seed,
        "rows": rows,
        "program": P.to_json(P.auto_name(final)),
        "nso_bytes": len(container.encode(container.NsoFile(final))),
        "params": P.count_params(final),
        "iou_program": metrics.iou(_occ(final_fn), ref),
        "chamfer_program": metrics.chamfer_fields(final_fn, shape.sdf, res=96, count=20_000),
        "iou_field": metrics.iou(_occ(fn), ref),
        "history": res.history,
        "seconds": {
            "field": round(t_field, 1),
            "search": round(t_search, 1),
            "total": round(time.time() - t0, 1),
        },
    }


# ---------------------------------------------------------------- aggregation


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


def _ours_levels(per_shape: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Align program snapshots across shapes: level k = k-th step (or the shape's final if it stopped)."""
    series = [[r for r in s["rows"] if r["method"] == "ours_program"] for s in per_shape]
    depth = max(len(x) for x in series)
    out: list[list[dict[str, Any]]] = []
    for k in range(depth):
        out.append([x[min(k, len(x) - 1)] for x in series])
    return out


def aggregate(per_shape: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    groups: dict[str, list[list[dict[str, Any]]]] = {"ours_program": _ours_levels(per_shape)}
    levels: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for s in per_shape:
        for r in s["rows"]:
            if r["method"] != "ours_program":
                levels.setdefault((r["method"], r["level"]), []).append(r)
    for (method, _), rows in levels.items():
        groups.setdefault(method, []).append(rows)
    runs = []
    for i, (method, point_rows) in enumerate(groups.items()):
        points = []
        for j, rows in enumerate(point_rows):
            q = np.array([r["iou"] for r in rows])
            lo, hi = bootstrap_ci(q, seed + 97 * i + j)
            points.append(
                {
                    "budget": float(np.mean([r["bytes"] for r in rows])),
                    "quality": float(q.mean()),
                    "ci_low": lo,
                    "ci_high": hi,
                    "n": len(rows),
                }
            )
        points.sort(key=lambda p: p["budget"])
        dedup: list[dict[str, Any]] = []
        for p in points:  # budgets must be strictly increasing
            if dedup and p["budget"] <= dedup[-1]["budget"]:
                if p["quality"] > dedup[-1]["quality"]:
                    dedup[-1] = p
                continue
            dedup.append(p)
        runs.append({"method": method, "points": dedup})
    order = ["ours_program", "ours_program+residual"]
    runs.sort(key=lambda r: (order.index(r["method"]) if r["method"] in order else 2, r["method"]))
    return runs


def run(quick: bool, seed: int = 1234) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the benchmark; returns (MBB document, per-shape details)."""
    cfg = quick_config(seed) if quick else full_config(seed)
    workers = max(1, min(cfg.workers, len(cfg.shapes)))
    threads = max(1, min(4, (os.cpu_count() or 2) // workers))  # small tensors: more threads only spin
    t0 = time.time()
    if workers == 1:
        per_shape = [run_shape(c, s, cfg, threads) for c, s in cfg.shapes]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_shape, c, s, cfg, threads) for c, s in cfg.shapes]
            per_shape = [f.result() for f in futures]
    doc = {
        "mbb_version": 1,
        "protocol": PROTOCOL,
        "protocol_version": __version__,
        "task": "procedural_shapes_7x2" if not quick else "procedural_shapes_quick",
        "quality_metric": "iou_128",
        "budget_unit": "bytes",
        "runs": aggregate(per_shape, seed),
        "environment": {
            "python": platform.python_version(),
            "platform": f"{sys.platform}-{platform.machine()}",
            "seed": seed,
            "torch": torch.__version__,
        },
        "generated_by": f"nso bench {'--quick' if quick else '--full'} --out results/mbb.json",
    }
    details = {"config": cfg.name, "seconds": round(time.time() - t0, 1), "shapes": per_shape}
    return doc, details


def write(doc: dict[str, Any], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
