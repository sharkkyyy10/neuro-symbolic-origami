"""Stage 2 for our method: fit a program to each rebuilt part, then apply every edit by a fixed rule.

Two variants run the same search: ``field`` (the shipped encoder: neural field, then search on it)
and ``direct`` (no field: the search reads the part's exact SDF grid through trilinear lookup).

The matching rule sees only the edit's description (feature direction, extent, the feature's own
region, circle centre and radius) and the recovered program, never the edited original.
Output per part and variant: ``{id}.{variant}.npz`` (occupancy of the recovered and every edited
recovered program) and ``{id}.{variant}.json`` (bytes, timings, what each edit was matched to).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from nso import bench, container, metrics, neural, search
from nso import program as P
from nso.pipeline import field_fn
from nso.sdf import Tensor, rotation_matrix
from nso.shapes import OCC_RES, Asset

TOOL_RES = OCC_RES  # feature regions at the scoring grid; 64^3 misses small holes
ALIGN = 0.9  # |cos| between a primitive axis and the edit direction
MIN_OVERLAP = 0.3  # IoU between a primitive's region and the edited feature's region
PERM = {0: (1, 0, 2), 1: (0, 1, 2), 2: (0, 2, 1)}
LENGTH_DIMS = {"box": (0, 1, 2), "round_box": (0, 1, 2), "cylinder": (None, 1, None), "cone": (None, 2, None)}
RADIUS_DIMS = {"cylinder": (0,), "capsule": (0,), "cone": (0, 1)}


def unpack(bits: np.ndarray, res: int) -> np.ndarray:
    return np.unpackbits(bits)[: res**3].astype(bool).reshape((res,) * 3)


def load(path: Path) -> tuple[Asset, np.ndarray, dict[str, Any], Any]:
    z = np.load(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    occ = unpack(z["occupancy"], OCC_RES)
    asset = Asset(meta["id"], 0, z["points"], z["sdf"], z["surface"], occ, "")
    return asset, z["sdf_grid"], meta, z


def grid_fn(grid: np.ndarray):
    """Trilinear lookup in a cell-centred ij grid over [-1, 1]^3 (exact at cell centres)."""
    vol = torch.from_numpy(np.ascontiguousarray(grid, dtype=np.float32))[None, None]

    def fn(p: Tensor) -> Tensor:
        q = p.float().clamp(-1.0, 1.0)[:, [2, 1, 0]].reshape(1, -1, 1, 1, 3)
        out = F.grid_sample(vol, q, mode="bilinear", padding_mode="border", align_corners=False)
        return out.reshape(-1).to(p.dtype)

    return fn


def occupancy(prog: P.Program, res: int = OCC_RES) -> np.ndarray:
    return metrics.occupancy(lambda p: P.sdf(prog, p), res)


# ---------------------------------------------------------------- the program's leaves


def leaves(node: P.Node, chain: tuple[P.Node, ...] = ()) -> list[tuple[P.Prim, tuple[P.Node, ...]]]:
    """Every primitive with the Mirror/Repeat nodes above it, outermost first."""
    if isinstance(node, P.Prim):
        return [(node, chain)]
    if isinstance(node, P.Op):
        return leaves(node.a, chain) + leaves(node.b, chain)
    return leaves(node.child, (*chain, node))


def wrap(prim: P.Prim, chain: tuple[P.Node, ...]) -> P.Node:
    out: P.Node = prim
    for n in reversed(chain):
        out = replace(n, child=out)  # type: ignore[arg-type]
    return out


def axes(prim: P.Prim) -> np.ndarray:
    """World directions of the primitive's local x, y, z (after the axis swap), as rows."""
    r = np.eye(3)
    if prim.rot is not None:
        r = rotation_matrix(*(torch.tensor(a, dtype=torch.float64) for a in prim.rot)).numpy()
    return np.stack([r[:, PERM[prim.axis][j]] for j in range(3)])


def swap(node: P.Node, old: P.Prim, new: P.Prim) -> P.Node:
    if node is old:
        return new
    if isinstance(node, P.Op):
        return replace(node, a=swap(node.a, old, new), b=swap(node.b, old, new))
    if isinstance(node, P.Mirror | P.Repeat):
        return replace(node, child=swap(node.child, old, new))
    return node


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """IoU, but 0 when either side is empty: two empty regions must not count as a match."""
    return metrics.iou(a, b) if a.any() and b.any() else 0.0


_REGIONS: dict[int, np.ndarray] = {}


def region(prim: P.Prim, chain: tuple[P.Node, ...]) -> np.ndarray:
    """A primitive's own occupancy, with its mirror and repeat copies; cached for the current part."""
    key = id(prim)
    if key not in _REGIONS:
        _REGIONS[key] = occupancy(P.Program(wrap(prim, chain)), TOOL_RES)
    return _REGIONS[key]


# ---------------------------------------------------------------- the matching rule


def edit_extrude(
    prog: P.Program, rec: dict[str, Any], tool: np.ndarray, s: float
) -> tuple[P.Program | None, str]:
    n = np.array(rec["normal"])
    o = np.array(rec["plane_point"])
    lo, hi = rec["lo"], rec["hi"]
    symmetric = rec["extent_type"] == "SymmetricFeatureExtentType"
    if symmetric:
        move = {"both": (hi - lo) / 2 * s}
    elif rec["extent_type"] == "TwoSidesFeatureExtentType":
        move = {"hi": rec["distance"] * s}  # extent_one is the edited side, ending at hi
    else:
        move = {"hi": (hi - lo) * s}
    best: tuple[float, P.Prim, int, float] | None = None
    for prim, chain in leaves(prog.root):
        dims = LENGTH_DIMS.get(prim.kind)
        if dims is None:
            continue
        ax = axes(prim)
        for j in range(3):
            if dims[j] is None:
                continue
            cos = float(ax[j] @ n)
            if abs(cos) < ALIGN:
                continue
            score = overlap(region(prim, chain), tool)
            if score >= MIN_OVERLAP and (best is None or score > best[0]):
                best = (score, prim, j, cos)
    if best is None:
        return None, "no aligned primitive overlaps the feature"
    score, prim, j, cos = best
    k = LENGTH_DIMS[prim.kind][j]
    assert k is not None
    dims = list(prim.dims)
    pos = np.array(prim.pos, dtype=np.float64)
    axis_w = np.array(axes(prim)[j]) * np.sign(cos)  # the primitive axis, pointing along +n
    if "both" in move:
        dims[k] = abs(dims[k]) + 2 * move["both"]
    else:
        delta = move["hi"]  # signed along n: the far end of the feature moves by this much
        end_dir = 1.0 if hi >= lo else -1.0
        grow = delta * end_dir  # positive grows the feature
        far = o + n * hi
        ends = (pos + axis_w * dims[k] / 2, pos - axis_w * dims[k] / 2)
        near_end = 0 if np.linalg.norm(ends[0] - far) <= np.linalg.norm(ends[1] - far) else 1
        side = axis_w if near_end == 0 else -axis_w
        dims[k] = abs(dims[k]) + grow
        pos = pos + side * grow / 2
    if dims[k] <= 0:
        return None, "edit would give a negative length"
    new = replace(prim, dims=tuple(dims), pos=(float(pos[0]), float(pos[1]), float(pos[2])))
    return P.Program(swap(prog.root, prim, new), prog.name), f"{prim.kind} dim {k} (overlap {score:.2f})"


def edit_radius(
    prog: P.Program, rec: dict[str, Any], tool: np.ndarray, s: float
) -> tuple[P.Program | None, str]:
    n = np.array(rec["normal"])
    c = np.array(rec["centre"])
    r = rec["radius"]
    best: tuple[float, P.Prim] | None = None
    for prim, chain in leaves(prog.root):
        if prim.kind not in RADIUS_DIMS:
            continue
        a = axes(prim)[1]
        if abs(float(a @ n)) < ALIGN:
            continue
        d = c - np.array(prim.pos)
        off = float(np.linalg.norm(d - (d @ a) * a))
        radius = max(abs(prim.dims[i]) for i in RADIUS_DIMS[prim.kind])
        if off > max(0.5 * r, 2.0 / TOOL_RES) or not 0.5 * r <= radius <= 2.0 * r:
            continue
        score = overlap(region(prim, chain), tool)
        if best is None or score > best[0]:
            best = (score, prim)
    if best is None:
        return None, "no round primitive on the circle's axis"
    score, prim = best
    dims = list(prim.dims)
    for i in RADIUS_DIMS[prim.kind]:
        dims[i] = abs(dims[i]) * (1 + s)
    new = replace(prim, dims=tuple(dims))
    return P.Program(swap(prog.root, prim, new), prog.name), f"{prim.kind} radius (overlap {score:.2f})"


# ---------------------------------------------------------------- one part


def run(path: str, variant: str, threads: int) -> dict[str, Any]:
    torch.set_num_threads(threads)
    p = Path(path)
    out_json = p.with_suffix(f".{variant}.json")
    if out_json.exists():
        return json.loads(out_json.read_text())
    asset, grid, meta, _z = load(p)
    cfg = bench.full_config()
    t0 = time.time()
    if variant == "field":
        net = neural.train(asset, cfg.field)
        fn = field_fn(net)
    else:
        fn = grid_fn(grid)
    t1 = time.time()
    try:
        result = search.search(fn, asset.surface, cfg.search, name=asset.name)
    except ValueError as exc:  # e.g. a plate thinner than one search cell: a failure, scored as IoU 0
        info_fail: dict[str, Any] = {
            "id": meta["id"],
            "variant": variant,
            "ok": False,
            "reason": str(exc),
            "iou": 0.0,
            "bytes": 0,
            "edits": [],
        }
        np.savez_compressed(p.with_suffix(f".{variant}.npz"))
        out_json.write_text(json.dumps(info_fail, indent=1))
        return info_fail
    prog = container.quantize(result.program)
    data = container.encode(container.NsoFile(prog, None))
    t2 = time.time()
    _REGIONS.clear()
    tools = np.load(p.with_suffix(".tools.npz"))
    rec_occ = occupancy(prog)
    arrays = {"rec": np.packbits(rec_occ.reshape(-1))}
    info: dict[str, Any] = {
        "id": meta["id"],
        "variant": variant,
        "bytes": len(data),
        "params": P.count_params(prog),
        "iou": metrics.iou(rec_occ, asset.occupancy),
        "fit_seconds": t1 - t0,
        "search_seconds": t2 - t1,
        "program": P.to_json(prog),
        "edits": [],
    }
    for i, rec in enumerate(meta["edits"]):
        tool = unpack(tools[f"tool_{i}"], TOOL_RES)
        for res in rec["results"]:
            key = f"edit_{i}_{int(res['scale'] * 100)}"
            row = {"edit": i, "kind": rec["kind"], "scale": res["scale"], "key": key}
            if not res["ok"]:
                row.update(status="original edit failed")
            else:
                fn_edit = edit_extrude if rec["kind"] == "extrude" else edit_radius
                edited, why = fn_edit(prog, rec, tool, res["scale"])
                row["match"] = why
                if edited is None:
                    row.update(status="unmatched")
                else:
                    arrays[key] = np.packbits(occupancy(edited).reshape(-1))
                    row.update(status="edited")
            info["edits"].append(row)
    np.savez_compressed(p.with_suffix(f".{variant}.npz"), **arrays)
    out_json.write_text(json.dumps(info, indent=1))
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--variants", default="field,direct")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ids", nargs="*")
    a = ap.parse_args()
    data = Path(a.data)
    ids = a.ids or [
        i for lv in json.loads((data / "selection.json").read_text())["levels"].values() for i in lv["kept"]
    ]
    jobs = [(str(data / f"{i}.npz"), v, a.threads) for i in ids for v in a.variants.split(",")]
    with ProcessPoolExecutor(a.workers) as pool:
        for info in pool.map(run, *zip(*jobs, strict=False)):
            print(
                f"{info['id']} {info['variant']}: {info['bytes']} B, IoU {info['iou']:.3f}",
                file=sys.stderr,
                flush=True,
            )


if __name__ == "__main__":
    main()
