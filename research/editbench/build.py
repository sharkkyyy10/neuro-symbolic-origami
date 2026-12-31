"""Stage 1 of the edit test: rebuild Fusion 360 Gallery parts from their construction history.

Runs in a separate environment with CadQuery and libigl (Python 3.12), not in the package venv.
For each chosen part it writes one ``.npz`` with the original's samples and SDF grid, plus every
edited original (one extrude distance or one hole/boss radius changed by 10, 25 or 50%) as a
128^3 occupancy grid, and a JSON record of what was edited, in the normalised frame.

A rebuilt part is kept only if its volume and bounding box match the values Fusion stored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cadquery as cq
import igl
import numpy as np
import pyarrow.parquet as pq
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.Geom import Geom_BSplineCurve
from OCP.gp import gp_Pnt, gp_Vec
from OCP.TColgp import TColgp_Array1OfPnt
from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

HALF = 0.5  # the original's largest half extent after normalising, so +50% edits stay in bounds
OCC_RES = 128
SDF_RES = 128
TOOL_RES = 64
SCALES = (0.10, 0.25, 0.50)
SUPPORTED = {"Line3D", "Arc3D", "Circle3D", "NurbsCurve3D"}


class Unsupported(Exception):
    """The part uses something the rebuild does not cover; it is excluded and counted."""


def v3(d: dict[str, float]) -> np.ndarray:
    return np.array([d["x"], d["y"], d["z"]], dtype=np.float64)


@dataclass(frozen=True)
class Frame:
    origin: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray

    def world(self, p: np.ndarray) -> np.ndarray:
        return self.origin + p[0] * self.x + p[1] * self.y + p[2] * self.z

    def dir(self, v: np.ndarray) -> np.ndarray:
        return v[0] * self.x + v[1] * self.y + v[2] * self.z


def frame(sketch: dict[str, Any]) -> Frame:
    t = sketch["transform"]
    return Frame(v3(t["origin"]), v3(t["x_axis"]), v3(t["y_axis"]), v3(t["z_axis"]))


def vec(p: np.ndarray) -> cq.Vector:
    return cq.Vector(float(p[0]), float(p[1]), float(p[2]))


def edge(c: dict[str, Any], f: Frame, radius_scale: dict[str, float]) -> cq.Edge:
    kind = c["type"]
    if kind == "Line3D":
        return cq.Edge.makeLine(vec(f.world(v3(c["start_point"]))), vec(f.world(v3(c["end_point"]))))
    if kind == "Circle3D":
        r = c["radius"] * radius_scale.get(c.get("curve", ""), 1.0)
        return cq.Edge.makeCircle(r, vec(f.world(v3(c["center_point"]))), vec(f.dir(v3(c["normal"]))))
    if kind == "Arc3D":
        centre, ref, n = v3(c["center_point"]), v3(c["reference_vector"]), v3(c["normal"])
        ref = ref / np.linalg.norm(ref)
        perp = np.cross(n, ref)
        r = c["radius"]
        a0, a1 = c["start_angle"], c["end_angle"]

        def at(a: float) -> np.ndarray:
            return centre + r * (math.cos(a) * ref + math.sin(a) * perp)

        start, end = v3(c["start_point"]), v3(c["end_point"])
        if np.linalg.norm(at(a0) - start) > 1e-4 * max(1.0, r):
            raise Unsupported("arc angles do not match its end points")
        mid = at(0.5 * (a0 + a1))
        return cq.Edge.makeThreePointArc(vec(f.world(start)), vec(f.world(mid)), vec(f.world(end)))
    if kind == "NurbsCurve3D":
        pts = [f.world(v3(p)) for p in c["control_points"]]
        poles = TColgp_Array1OfPnt(1, len(pts))
        for i, p in enumerate(pts, 1):
            poles.SetValue(i, gp_Pnt(*map(float, p)))
        flat = c["knots"]
        uniq: list[float] = []
        mult: list[int] = []
        for k in flat:
            if uniq and abs(k - uniq[-1]) < 1e-12:
                mult[-1] += 1
            else:
                uniq.append(k)
                mult.append(1)
        knots = TColStd_Array1OfReal(1, len(uniq))
        mults = TColStd_Array1OfInteger(1, len(mult))
        for i, (k, m) in enumerate(zip(uniq, mult, strict=True), 1):
            knots.SetValue(i, k)
            mults.SetValue(i, m)
        if c.get("rational") and "weights" in c:
            w = TColStd_Array1OfReal(1, len(pts))
            for i, x in enumerate(c["weights"], 1):
                w.SetValue(i, float(x))
            curve = Geom_BSplineCurve(poles, w, knots, mults, c["degree"], bool(c.get("periodic")))
        else:
            curve = Geom_BSplineCurve(poles, knots, mults, c["degree"], bool(c.get("periodic")))
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge

        return cq.Edge(BRepBuilderAPI_MakeEdge(curve).Edge())
    raise Unsupported(f"curve type {kind}")


def wire(loop: dict[str, Any], f: Frame, tol: float, radius_scale: dict[str, float]) -> cq.Wire:
    edges = [edge(c, f, radius_scale) for c in loop["profile_curves"]]
    wires = cq.Wire.combine(edges, tol)
    if len(wires) != 1 or not wires[0].IsClosed():
        raise Unsupported("profile loop does not close")
    return wires[0]


def profile_face(profile: dict[str, Any], f: Frame, tol: float, radius_scale: dict[str, float]) -> cq.Face:
    outers = [lp for lp in profile["loops"] if lp["is_outer"]]
    inners = [lp for lp in profile["loops"] if not lp["is_outer"]]
    if len(outers) != 1:
        raise Unsupported("profile without exactly one outer loop")
    face = cq.Face.makeFromWires(
        wire(outers[0], f, tol, radius_scale), [wire(lp, f, tol, radius_scale) for lp in inners]
    )
    if not face.isValid():
        raise Unsupported("invalid profile face")
    return face


def prism(face: cq.Face, n: np.ndarray, lo: float, hi: float) -> cq.Shape:
    """The face swept from ``lo`` to ``hi`` along unit normal ``n``."""
    if hi < lo:
        lo, hi = hi, lo
    if hi - lo <= 0:
        raise Unsupported("zero-length extrude")
    base = face.translate(vec(n * lo))
    d = n * (hi - lo)
    return cq.Shape.cast(BRepPrimAPI_MakePrism(base.wrapped, gp_Vec(*map(float, d))).Shape())


def extent_range(e: dict[str, Any], scale_one: float) -> tuple[float, float]:
    """Signed start and end of an extrude along the sketch normal, in model units."""
    one = e["extent_one"]
    if abs(one.get("taper_angle", {}).get("value", 0.0)) > 1e-9:
        raise Unsupported("tapered extrude")
    two = e.get("extent_two", {}) if e["extent_type"] == "TwoSidesFeatureExtentType" else {}
    if abs(two.get("taper_angle", {}).get("value", 0.0)) > 1e-9:
        raise Unsupported("tapered extrude")
    off = 0.0
    if e["start_extent"]["type"] == "OffsetStartDefinition":
        off = e["start_extent"]["offset"]["value"]
    d1 = one["distance"]["value"] * scale_one
    kind = e["extent_type"]
    if kind == "OneSideFeatureExtentType":
        return off, off + d1
    if kind == "SymmetricFeatureExtentType":
        half = d1 / 2 if one.get("is_full_length") else d1
        return off - half, off + half
    if kind == "TwoSidesFeatureExtentType":
        d2 = e["extent_two"]["distance"]["value"]
        return off - d2, off + d1
    raise Unsupported(f"extent type {kind}")


@dataclass(frozen=True)
class Edit:
    kind: str  # "extrude" or "radius"
    target: str  # extrude uuid or circle curve uuid
    scale: float


def tool_body(design: dict[str, Any], ext_id: str, tol: float, edit: Edit | None = None) -> cq.Shape:
    ents = design["entities"]
    e = ents[ext_id]
    radius_scale = {edit.target: 1.0 + edit.scale} if edit and edit.kind == "radius" else {}
    s1 = 1.0 + edit.scale if edit and edit.kind == "extrude" and edit.target == ext_id else 1.0
    lo, hi = extent_range(e, s1)
    parts = []
    for ref in e["profiles"]:
        sk = ents[ref["sketch"]]
        f = frame(sk)
        face = profile_face(sk["profiles"][ref["profile"]], f, tol, radius_scale)
        parts.append(prism(face, f.z / np.linalg.norm(f.z), lo, hi))
    out = parts[0]
    for p in parts[1:]:
        out = out.fuse(p)
    return out


def extrudes(design: dict[str, Any]) -> list[str]:
    ents = design["entities"]
    return [t["entity"] for t in design["timeline"] if ents[t["entity"]]["type"] == "ExtrudeFeature"]


def build(design: dict[str, Any], edit: Edit | None = None) -> cq.Shape:
    ents = design["entities"]
    bb = design["properties"]["bounding_box"]
    diag = float(np.linalg.norm(v3(bb["max_point"]) - v3(bb["min_point"])))
    tol = max(1e-7, 1e-6 * diag)
    body: cq.Shape | None = None
    for eid in extrudes(design):
        op = ents[eid]["operation"]
        tool = tool_body(design, eid, tol, edit)
        if body is None:
            if op in ("CutFeatureOperation", "IntersectFeatureOperation"):
                raise Unsupported("first feature removes material")
            body = tool
        elif op in ("NewBodyFeatureOperation", "JoinFeatureOperation"):
            body = body.fuse(tool)
        elif op == "CutFeatureOperation":
            body = body.cut(tool)
        elif op == "IntersectFeatureOperation":
            body = body.intersect(tool)
        else:
            raise Unsupported(f"operation {op}")
    if body is None:
        raise Unsupported("no extrudes")
    return body.clean()


def curves_in_use(design: dict[str, Any]) -> list[str]:
    """Circle curves that bound a profile some extrude uses: the hole and boss radii."""
    ents = design["entities"]
    seen: list[str] = []
    for eid in extrudes(design):
        for ref in ents[eid]["profiles"]:
            for lp in ents[ref["sketch"]]["profiles"][ref["profile"]]["loops"]:
                for c in lp["profile_curves"]:
                    if c["type"] == "Circle3D" and c["curve"] not in seen:
                        seen.append(c["curve"])
    return seen


def check(design: dict[str, Any]) -> None:
    for e in design["entities"].values():
        if e["type"] == "Sketch":
            for p in e.get("profiles", {}).values():
                for lp in p["loops"]:
                    for c in lp["profile_curves"]:
                        if c["type"] not in SUPPORTED:
                            raise Unsupported(f"curve type {c['type']}")


# ---------------------------------------------------------------- grids and samples


def grid_points(res: int) -> np.ndarray:
    """Same cell-centred ij grid over [-1, 1]^3 as ``nso.sdf.grid_points``."""
    axis = (np.arange(res, dtype=np.float64) + 0.5) / res * 2.0 - 1.0
    gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)


def tess(shape: cq.Shape, centre: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    tol = 2e-4 / scale  # 2e-4 in normalised units
    vs, fs = shape.tessellate(tol, 0.1)
    v = (np.array([[p.x, p.y, p.z] for p in vs], dtype=np.float64) - centre) * scale
    f = np.array(fs, dtype=np.int64)
    if len(f) == 0:
        raise Unsupported("empty tessellation")
    return v, f


def inside(v: np.ndarray, f: np.ndarray, pts: np.ndarray) -> np.ndarray:
    w = igl.fast_winding_number(v, f, pts)
    return np.asarray(w) > 0.5


def signed_distance(v: np.ndarray, f: np.ndarray, pts: np.ndarray) -> np.ndarray:
    s = igl.signed_distance(pts, v, f, sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)[0]
    return np.asarray(s, dtype=np.float64)


def surface_samples(v: np.ndarray, f: np.ndarray, count: int, g: np.random.Generator) -> np.ndarray:
    tri = v[f]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    idx = g.choice(len(f), size=count, p=area / area.sum())
    u, w = g.random(count), g.random(count)
    flip = u + w > 1
    u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
    t = tri[idx]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + w[:, None] * (t[:, 2] - t[:, 0])


def part_seed(pid: str) -> int:
    return int(hashlib.sha256(pid.encode()).hexdigest()[:8], 16)


def choose_edits(design: dict[str, Any], g: np.random.Generator) -> list[tuple[str, str]]:
    """Up to two extrude distances and one circle radius per part, picked by the part's seed."""
    ex = extrudes(design)
    circ = curves_in_use(design)
    picks = [("extrude", ex[i]) for i in sorted(g.choice(len(ex), size=min(2, len(ex)), replace=False))]
    if circ:
        picks.append(("radius", circ[int(g.integers(len(circ)))]))
    return picks


def edit_record(
    design: dict[str, Any], kind: str, target: str, centre: np.ndarray, scale: float
) -> dict[str, Any]:
    """What the edit is, in the normalised frame: enough for a matching rule, nothing about the result."""
    ents = design["entities"]
    if kind == "extrude":
        e = ents[target]
        sk = ents[e["profiles"][0]["sketch"]]
        f = frame(sk)
        n = f.z / np.linalg.norm(f.z)
        lo, hi = extent_range(e, 1.0)
        return {
            "kind": kind,
            "target": target,
            "feature": e["name"],
            "operation": e["operation"],
            "extent_type": e["extent_type"],
            "normal": n.tolist(),
            "plane_point": ((f.origin - centre) * scale).tolist(),
            "lo": lo * scale,
            "hi": hi * scale,
            "distance": e["extent_one"]["distance"]["value"] * scale,
        }
    for eid in extrudes(design):
        e = ents[eid]
        for ref in e["profiles"]:
            sk = ents[ref["sketch"]]
            for lp in sk["profiles"][ref["profile"]]["loops"]:
                for c in lp["profile_curves"]:
                    if c["type"] == "Circle3D" and c["curve"] == target:
                        f = frame(sk)
                        n = f.dir(v3(c["normal"]))
                        return {
                            "kind": kind,
                            "target": target,
                            "feature": e["name"],
                            "extrude": eid,
                            "operation": e["operation"],
                            "inner_loop": not lp["is_outer"],
                            "normal": (n / np.linalg.norm(n)).tolist(),
                            "centre": ((f.world(v3(c["center_point"])) - centre) * scale).tolist(),
                            "radius": c["radius"] * scale,
                        }
    raise KeyError(target)


def process(pid: str, code: str, out_dir: str) -> dict[str, Any]:
    out = Path(out_dir) / f"{pid}.npz"
    meta_path = Path(out_dir) / f"{pid}.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    design = json.loads(code)
    info: dict[str, Any] = {"id": pid, "n_extrudes": len(extrudes(design))}
    try:
        check(design)
        shape = build(design)
        props = design["properties"]
        vol = shape.Volume()
        rel = abs(vol - props["volume"]) / max(props["volume"], 1e-12)
        bb = shape.BoundingBox()
        lo = np.array([bb.xmin, bb.ymin, bb.zmin])
        hi = np.array([bb.xmax, bb.ymax, bb.zmax])
        glo, ghi = v3(props["bounding_box"]["min_point"]), v3(props["bounding_box"]["max_point"])
        diag = float(np.linalg.norm(ghi - glo))
        bb_err = float(max(np.abs(lo - glo).max(), np.abs(hi - ghi).max()) / diag)
        info.update(volume_rel_err=rel, bbox_rel_err=bb_err)
        if rel > 2e-3 or bb_err > 2e-3:
            raise Unsupported(f"rebuild does not match Fusion (volume {rel:.2%}, bbox {bb_err:.2%})")
        centre = 0.5 * (glo + ghi)
        scale = HALF / float(np.max(0.5 * (ghi - glo)))
        g = np.random.default_rng(part_seed(pid))
        v, f = tess(shape, centre, scale)
        grid = grid_points(OCC_RES)
        sdf_grid = signed_distance(v, f, grid).reshape((SDF_RES,) * 3)
        occ = sdf_grid < 0
        surf = surface_samples(v, f, 60_000, g)
        near_src = surf[g.integers(0, len(surf), size=120_000)]
        sig = np.where(g.random(120_000) < 0.7, 0.01, 0.05)[:, None]
        near = near_src + g.normal(0.0, 1.0, size=near_src.shape) * sig
        uni = g.uniform(-1.0, 1.0, size=(60_000, 3))
        pts = np.clip(np.concatenate([near, uni]), -1.0, 1.0)
        d = signed_distance(v, f, pts)
        arrays: dict[str, np.ndarray] = {
            "points": pts.astype(np.float32),
            "sdf": d.astype(np.float32),
            "surface": surf.astype(np.float32),
            "sdf_grid": sdf_grid.astype(np.float32),
            "occupancy": np.packbits(occ.reshape(-1)),
        }
        edits = []
        tool_grid = grid_points(TOOL_RES)
        for kind, target in choose_edits(design, g):
            rec = edit_record(design, kind, target, centre, scale)
            eid = target if kind == "extrude" else rec["extrude"]
            bb_d = float(np.linalg.norm(ghi - glo))
            tv, tf = tess(tool_body(design, eid, max(1e-7, 1e-6 * bb_d)), centre, scale)
            rec["tool_key"] = f"tool_{len(edits)}"
            arrays[rec["tool_key"]] = np.packbits(inside(tv, tf, tool_grid))
            rec["results"] = []
            for s in SCALES:
                key = f"edit_{len(edits)}_{int(s * 100)}"
                try:
                    es = build(design, Edit(kind, target, s))
                    ev, ef = tess(es, centre, scale)
                    eo = inside(ev, ef, grid)
                    if np.abs(ev).max() > 0.999:
                        raise Unsupported("edited part leaves the bounds")
                    arrays[key] = np.packbits(eo)
                    rec["results"].append({"scale": s, "key": key, "ok": True})
                except Exception as exc:
                    rec["results"].append({"scale": s, "ok": False, "reason": f"{type(exc).__name__}: {exc}"})
            edits.append(rec)
        info.update(ok=True, centre=centre.tolist(), scale=scale, edits=edits, faces=props.get("face_count"))
        np.savez_compressed(out, **arrays)
    except Unsupported as exc:
        info.update(ok=False, reason=str(exc))
    except Exception as exc:
        info.update(ok=False, reason=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc()[-800:])
    meta_path.write_text(json.dumps(info, indent=1))
    return info


def level(n: int) -> str:
    return "1" if n == 1 else "2-3" if n <= 3 else "4+"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("out")
    ap.add_argument("--quota", default="17,17,16", help="parts kept per level: 1, 2-3, 4+ extrudes")
    ap.add_argument("--pool", type=int, default=3, help="candidates drawn per kept part")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    rows = pq.read_table(a.parquet, columns=["id", "code"]).to_pylist()
    g = np.random.default_rng(a.seed)
    by_level: dict[str, list[dict[str, str]]] = {"1": [], "2-3": [], "4+": []}
    for r in rows:
        d = json.loads(r["code"])
        by_level[level(len(extrudes(d)))].append(r)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    quota = dict(zip(by_level, (int(q) for q in a.quota.split(",")), strict=True))
    selection: dict[str, Any] = {"seed": a.seed, "quota": quota, "levels": {}}
    with ProcessPoolExecutor(a.workers) as pool:
        for lv, items in by_level.items():
            order = g.permutation(len(items))
            kept: list[str] = []
            tried: list[dict[str, Any]] = []
            start = 0
            while len(kept) < quota[lv] and start < len(order):
                need = quota[lv] - len(kept)
                batch = [items[i] for i in order[start : start + need * a.pool]]
                start += len(batch)
                infos = pool.map(
                    process, [r["id"] for r in batch], [r["code"] for r in batch], [a.out] * len(batch)
                )
                for r, info in zip(batch, infos, strict=True):
                    tried.append({"id": r["id"], "ok": info["ok"], "reason": info.get("reason", "")})
                    if info["ok"] and len(kept) < quota[lv]:
                        kept.append(r["id"])
                print(f"level {lv}: kept {len(kept)} of {len(tried)} tried", file=sys.stderr, flush=True)
            selection["levels"][lv] = {"population": len(items), "kept": kept, "tried": tried}
    Path(a.out, "selection.json").write_text(json.dumps(selection, indent=1))


if __name__ == "__main__":
    main()
