"""Site data: the showcase programs with parameter metadata, shaders and residual grids.

Programs come from the committed full benchmark run (``results/mbb.details.json``), so the site
shows exactly the files that were measured. Extracted programs are unlabeled; for display, each
node borrows the name of the nearest part in the shape generator's ground truth (the site says so).
"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nso import container, glsl, metrics, residual, shapes
from nso import program as P
from nso.rng import rng

SHOWCASE: tuple[str, ...] = ("chair", "table", "lamp", "vase", "mug", "blob")
TITLES = {
    "chair": "Chair",
    "table": "Table",
    "lamp": "Lamp",
    "vase": "Vase",
    "mug": "Mug",
    "blob": "Organic blob",
    "bracket": "Bracket",
}
TAU = 0.01


def _instances(node: P.Node, name: str = "") -> list[tuple[str, np.ndarray]]:
    """(part name, world position) of every primitive copy in a ground-truth tree."""
    if isinstance(node, P.Prim):
        return [(node.name or name, np.array(node.pos))]
    if isinstance(node, P.Op):
        return _instances(node.a) + _instances(node.b)
    if isinstance(node, P.Mirror):
        out = []
        for nm, pos in _instances(node.child):
            out.append((nm, pos))
            flipped = pos.copy()
            flipped[node.axis] = 2 * node.offset - flipped[node.axis]
            out.append((nm, flipped))
        return out
    copies = []
    u, v = {0: (1, 2), 1: (0, 2), 2: (0, 1)}[node.axis]
    for nm, pos in _instances(node.child):
        for i in range(node.n):
            a = 2 * math.pi * i / node.n
            p = pos.copy()
            p[u], p[v] = (
                pos[u] * math.cos(a) - pos[v] * math.sin(a),
                pos[u] * math.sin(a) + pos[v] * math.cos(a),
            )
            copies.append((nm, p))
    return copies


def transfer_names(prog: P.Program, truth: P.Program | None) -> P.Program:
    """Name each extracted node after the nearest ground-truth part; unique, readable, stable."""
    inst = _instances(truth.root) if truth is not None else []
    used: dict[str, int] = {}

    def unique(base: str) -> str:
        used[base] = used.get(base, 0) + 1
        return base if used[base] == 1 else f"{base}_{used[base]}"

    def go(node: P.Node) -> P.Node:
        if isinstance(node, P.Prim):
            if inst:
                d = [float(np.linalg.norm(pos - np.array(node.pos))) for _, pos in inst]
                base = inst[int(np.argmin(d))][0]
            else:
                base = f"part_{node.kind}"
            return P.Prim(node.kind, node.dims, node.pos, node.rot, node.axis, unique(base))
        if isinstance(node, P.Op):
            a, b = go(node.a), go(node.b)
            return P.Op(node.kind, a, b, node.k, unique(f"{node.kind}"))
        if isinstance(node, P.Mirror):
            child = go(node.child)
            return P.Mirror(
                node.axis, child, node.offset, unique(f"{child.name}_mirror_{P.AXIS_NAMES[node.axis]}")
            )
        child = go(node.child)
        return P.Repeat(node.axis, node.n, child, unique(f"{child.name}_ring"))

    return P.Program(go(prog.root), prog.name)


def param_range(kind: P.ParamKind, value: float) -> tuple[float, float]:
    if kind == "length":
        return max(0.005, value * 0.4), max(value * 1.8, value + 0.05)
    if kind == "angle":
        return value - 0.6, value + 0.6
    if kind == "blend":
        return 0.0, max(0.2, value * 3)
    return value - 0.4, value + 0.4  # position, offset


def _round(x: float) -> float:
    return float(f"{x:.6g}")


def program_entry(cat: str, seed: int, prog_json: str) -> dict[str, Any]:
    shape = shapes.make(cat, seed)
    asset = shapes.sample_asset(shape)
    prog = transfer_names(container.quantize(P.from_json(prog_json)), shape.program)
    prog = P.Program(prog.root, cat)
    res = residual.fit_residual_samples(asset.points, asset.sdf, prog, TAU)
    nso_named = container.encode(container.NsoFile(prog), names=True)
    nso_bare = container.encode(container.NsoFile(prog))
    nso_res = container.encode(container.NsoFile(prog, res))
    decoded = container.decode(nso_named).program
    plist = P.params(decoded)
    sh = glsl.compile_program(decoded, "array")
    ref = asset.occupancy
    iou_p = metrics.iou(metrics.occupancy(residual.corrected(decoded, None)), ref)
    iou_r = metrics.iou(metrics.occupancy(residual.corrected(decoded, res)), ref)
    params = []
    for i, p in enumerate(plist):
        lo, hi = param_range(p.kind, p.value)
        node, _, pname = p.path.rpartition(".")
        params.append(
            {
                "index": i,
                "path": p.path,
                "label": f"{node.split('.', 1)[-1]}.{pname}",
                "kind": p.kind,
                "value": p.value,  # exact float16 value, as stored in the file
                "min": _round(lo),
                "max": _round(hi),
            }
        )
    texture = res.data.transpose(2, 1, 0).astype(np.int8).tobytes()  # x fastest, then y, then z
    return {
        "id": cat,
        "title": TITLES[cat],
        "seed": seed,
        "organic": shape.program is None,
        "bytes": len(nso_named),
        "bytes_unnamed": len(nso_bare),
        "bytes_with_residual": len(nso_res),
        "nso_b64": base64.b64encode(nso_named).decode("ascii"),
        "n_params": len(plist),
        "n_primitives": len(P.prims(decoded.root)),
        "params": params,
        "tree": P.node_to_dict(decoded.root),
        "glsl": sh.source,
        "iou_program": round(iou_p, 4),
        "iou_residual": round(iou_r, 4),
        "residual": {
            "res": res.res,
            "scale": res.scale,
            "nonzero": round(res.nonzero_fraction(), 4),
            "bytes": len(res.to_bytes()),
            "b64": base64.b64encode(texture).decode("ascii"),
        },
    }


def kitchen_sink() -> P.Program:
    """Every primitive kind, axis code, rotation, smooth and hard op, a mirror and a repeat."""
    parts: list[P.Node] = [
        P.Prim("sphere", (0.2,), (-0.5, 0.5, 0.0)),
        P.Prim("box", (0.3, 0.2, 0.25), (0.5, 0.5, 0.1), rot=(0.3, -0.2, 0.5)),
        P.Prim("round_box", (0.3, 0.3, 0.2, 0.05), (0.0, 0.5, -0.4)),
        P.Prim("cylinder", (0.1, 0.5), (0.0, 0.0, 0.5), axis=0),
        P.Mirror(0, P.Prim("capsule", (0.06, 0.3), (0.6, -0.4, 0.0), axis=2), 0.05),
        P.Repeat(1, 5, P.Prim("cone", (0.12, 0.04, 0.3), (0.45, -0.6, 0.0))),
    ]
    acc: P.Node = parts[0]
    for i, n in enumerate(parts[1:]):
        acc = P.Op("union", acc, n, 0.04 if i % 2 else None)
    acc = P.Op("diff", acc, P.Prim("torus", (0.2, 0.05), (0.0, 0.5, -0.4), axis=2), 0.02)
    acc = P.Op("inter", acc, P.Prim("sphere", (1.2,)), 0.03)
    return P.auto_name(P.Program(acc, "sink"))


def glsl_check(cases: list[P.Program], count: int = 1000, seed: int = 7) -> dict[str, Any]:
    """Reference distances at random points, per program, for the WebGL readback test."""
    out = []
    for i, prog in enumerate(cases):
        pts = rng(seed + i).uniform(-1.0, 1.0, size=(count, 3))
        with torch.no_grad():
            d = P.sdf(prog, torch.from_numpy(pts)).numpy()
        sh = glsl.compile_program(prog, "array")
        out.append(
            {
                "name": prog.name,
                "glsl": sh.source,
                "tree": P.node_to_dict(P.auto_name(prog).root),
                "params": [_round(p.value) for p in P.params(prog)],
                "points": [[_round(float(x)) for x in p] for p in pts],
                "sdf": [float(x) for x in d],
            }
        )
    return {"tolerance": 1e-3, "cases": out}


def export(details_path: Path, out: Path) -> dict[str, Any]:
    details = json.loads(details_path.read_text())
    by_cat: dict[str, dict[str, Any]] = {}
    for s in details["shapes"]:
        by_cat.setdefault(s["shape"], s)  # first seed of each category
    entries = [program_entry(c, by_cat[c]["seed"], by_cat[c]["program"]) for c in SHOWCASE if c in by_cat]
    doc = {
        "version": 1,
        "generated_by": f"nso export-web --out {out.as_posix()}",
        "source": details_path.as_posix(),
        "residual_tau": TAU,
        "programs": entries,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    chair = container.decode(base64.b64decode(entries[0]["nso_b64"])).program
    check = glsl_check([container.quantize(kitchen_sink()), chair])
    (out.parent / "glsl-check.json").write_text(json.dumps(check, separators=(",", ":")) + "\n")
    return doc
