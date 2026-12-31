"""Stage 2 for CAD-Recode: run its code, then apply every edit by the same fixed rule as ``ours.py``.

The rule mirrors ours: an extrude edit goes to the extrude, box or cylinder whose axis lies along
the edit direction (|cos| >= 0.9) and whose own solid overlaps the edited feature's region most
(IoU >= 0.3); it gets the same absolute length change, at the end nearest the feature's moving end.
A radius edit goes to a sketch circle or cylinder on the circle's axis with a radius within a
factor of two, scaled by the same factor. No candidate: the edit is unmatched.

Calls are recorded and overridden by hooking CadQuery's ``_extrude``, ``box``, ``cylinder`` and
``Sketch.circle``. Each part runs in its own subprocess with a timeout.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cadquery as cq
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build import grid_points, inside
from recode import FRAME, safe

OCC_RES = 128
TOOL_RES = OCC_RES  # feature regions at the scoring grid; 64^3 misses small holes
_REGIONS: dict[int, np.ndarray] = {}
ALIGN = 0.9
MIN_OVERLAP = 0.3


class Hooks:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.overrides: dict[int, dict[str, Any]] = {}
        self.recording = True
        self.sketch_circles: dict[int, list[int]] = {}

    def next(self, kind: str, **info: Any) -> tuple[int, dict[str, Any]]:
        i = len(self.calls)
        self.calls.append({"kind": kind, **info})
        return i, self.overrides.get(i, {})


H = Hooks()
_extrude0 = cq.Workplane._extrude
_box0 = cq.Workplane.box
_cyl0 = cq.Workplane.cylinder
_circle0 = cq.Sketch.circle


def v(x: cq.Vector) -> list[float]:
    return [x.x, x.y, x.z]


def _extrude(self, distance=None, both=False, taper=None, upToFace=None, additive=True):
    plane = self.plane
    sketches = [o for o in self.objects if isinstance(o, cq.Sketch)]
    i, ov = H.next("extrude", origin=v(plane.origin), normal=v(plane.zDir), distance=distance, both=both)
    for s in sketches:  # circles drawn in this sketch now have a world position
        for c in H.sketch_circles.get(id(s), []):
            x, y = H.calls[c]["local"]
            H.calls[c]["centre"] = v(plane.toWorldCoords((x, y, 0)))
            H.calls[c]["normal"] = v(plane.zDir)
            H.calls[c]["extrude"] = i
    solid = _extrude0(self, ov.get("distance", distance), both, taper, upToFace, additive)
    if "shift" in ov:
        solid = solid.translate(cq.Vector(*ov["shift"]))
    if H.recording:
        H.calls[i]["tool"] = solid
    return solid


def _box(self, length, width, height, centered=True, combine=True, clean=True):
    p = self.plane
    i, ov = H.next(
        "box",
        origin=v(p.origin),
        axes=[v(p.xDir), v(p.yDir), v(p.zDir)],
        dims=[length, width, height],
        centered=centered,
    )
    dims = ov.get("dims", [length, width, height])
    res = _box0(self, *dims, centered=centered, combine=False, clean=clean)
    solids = [s.translate(cq.Vector(*ov["shift"])) if "shift" in ov else s for s in res.vals()]
    if H.recording:
        H.calls[i]["tool"] = cq.Compound.makeCompound(solids)
        H.calls[i]["centre"] = v(solids[0].Center())  # where the solid sits, after moveTo/pushPoints
        H.calls[i]["copies"] = len(solids)
    return self._combineWithBase(solids, combine, clean)


def _cylinder(self, height, radius, direct=None, angle=360, centered=True, combine=True, clean=True):
    direct = cq.Vector(0, 0, 1) if direct is None else direct
    p = self.plane
    axis = p.toWorldCoords(cq.Vector(direct)) - p.toWorldCoords((0, 0, 0))
    i, ov = H.next(
        "cylinder", origin=v(p.origin), axis=v(axis.normalized()), dims=[height, radius], centered=centered
    )
    h, r = ov.get("dims", [height, radius])
    res = _cyl0(self, h, r, direct, angle, centered, combine=False, clean=clean)
    solids = [s.translate(cq.Vector(*ov["shift"])) if "shift" in ov else s for s in res.vals()]
    if H.recording:
        H.calls[i]["tool"] = cq.Compound.makeCompound(solids)
        H.calls[i]["centre"] = v(solids[0].Center())
        H.calls[i]["copies"] = len(solids)
    return self._combineWithBase(solids, combine, clean)


def _circle(self, r, mode="a", tag=None):
    sel = self._selection or []
    locs = [loc.toTuple()[0] for loc in sel if isinstance(loc, cq.Location)]
    local = (locs[0][0], locs[0][1]) if len(locs) == 1 else (0.0, 0.0)
    i, ov = H.next("circle", r=r, local=local, mode=mode, copies=max(1, len(sel)))
    H.sketch_circles.setdefault(id(self), []).append(i)
    return _circle0(self, ov.get("r", r), mode, tag)


cq.Workplane._extrude = _extrude
cq.Workplane.box = _box
cq.Workplane.cylinder = _cylinder
cq.Sketch.circle = _circle


def execute(code: str, overrides: dict[int, dict[str, Any]], recording: bool) -> cq.Shape:
    H.calls, H.overrides, H.recording, H.sketch_circles = [], overrides, recording, {}
    scope: dict[str, Any] = {"cq": cq}
    exec(code.replace("import cadquery as cq", ""), scope)
    return scope["r"].val()


def occ(shape: cq.Shape, res: int) -> np.ndarray:
    vs, fs = shape.tessellate(0.02, 0.1)  # recode units; 1e-4 of our frame
    if not fs:
        return np.zeros((res,) * 3, dtype=bool)
    verts = np.array([[p.x, p.y, p.z] for p in vs]) * FRAME
    return inside(verts, np.array(fs), grid_points(res)).reshape((res,) * 3)


def region(c: dict[str, Any]) -> np.ndarray:
    """A call's own solid as occupancy, cached for the current part."""
    key = id(c["tool"])
    if key not in _REGIONS:
        _REGIONS[key] = occ(c["tool"], TOOL_RES)
    return _REGIONS[key]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = int((a | b).sum())
    return float((a & b).sum() / u) if u else 1.0


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """IoU, but 0 when either side is empty: two empty regions must not count as a match."""
    return iou(a, b) if a.any() and b.any() else 0.0


# ---------------------------------------------------------------- the matching rule


def feature_axes(c: dict[str, Any]) -> list[tuple[int, np.ndarray]]:
    """(dim index, world axis) for each lengthwise handle of a call."""
    if c["kind"] == "extrude" and isinstance(c["distance"], int | float):
        return [(0, np.array(c["normal"]))]
    if c["kind"] == "box":
        return [(j, np.array(c["axes"][j])) for j in range(3)]
    if c["kind"] == "cylinder":
        return [(0, np.array(c["axis"]))]
    return []


def extrude_override(
    c: dict[str, Any], j: int, axis: np.ndarray, rec: dict[str, Any], s: float
) -> dict[str, Any] | None:
    """Same change as the original: ``grow`` at the end nearest the feature's moving end (or both)."""
    n = np.array(rec["normal"])
    o = np.array(rec["plane_point"])
    lo, hi = rec["lo"], rec["hi"]
    if rec["extent_type"] == "SymmetricFeatureExtentType":
        both, grow = True, (hi - lo) / 2 * s
    else:
        delta = rec["distance"] * s if rec["extent_type"] == "TwoSidesFeatureExtentType" else (hi - lo) * s
        both, grow = False, delta * (1.0 if hi >= lo else -1.0)
    far = o + n * hi
    g = grow / FRAME  # in recode units
    if c["kind"] == "extrude":
        d = float(c["distance"])
        sd = float(np.sign(d)) or 1.0
        start = np.array(c["origin"]) * FRAME
        dirn = np.array(c["normal"]) * sd
        if c["both"]:  # spans start -/+ |d|
            if both:
                return {"distance": d + sd * g}
            plus = start + dirn * abs(d) * FRAME
            minus = start - dirn * abs(d) * FRAME
            side = dirn if np.linalg.norm(plus - far) <= np.linalg.norm(minus - far) else -dirn
            return {"distance": d + sd * g / 2, "shift": list(side * g / 2)}
        end = start + dirn * abs(d) * FRAME
        if both:
            return {"distance": d + sd * 2 * g, "shift": list(-dirn * g)}
        if np.linalg.norm(end - far) <= np.linalg.norm(start - far):
            return {"distance": d + sd * g}
        return {"distance": d + sd * g, "shift": list(-dirn * g)}
    dims = list(c["dims"])
    k = j if c["kind"] == "box" else 0
    centred = c["centered"] if isinstance(c["centered"], bool) else c["centered"][k]
    if not centred:
        return None  # CAD-Recode does not emit corner-anchored solids; skip rather than guess
    axis_n = axis * float(np.sign(axis @ n))
    centre = np.array(c["centre"]) * FRAME
    half = abs(dims[k]) * FRAME / 2
    if both:
        dims[k] = abs(dims[k]) + 2 * g
        return {"dims": dims}
    ends = (centre + axis_n * half, centre - axis_n * half)
    side = axis_n if np.linalg.norm(ends[0] - far) <= np.linalg.norm(ends[1] - far) else -axis_n
    dims[k] = abs(dims[k]) + g
    return {"dims": dims, "shift": list(side * g / 2)}


def match_extrude(calls: list[dict[str, Any]], rec: dict[str, Any], tool: np.ndarray, s: float):
    n = np.array(rec["normal"])
    best = None
    for i, c in enumerate(calls):
        if "tool" not in c:
            continue
        for j, axis in feature_axes(c):
            if abs(float(axis @ n)) < ALIGN:
                continue
            score = overlap(region(c), tool)
            if score >= MIN_OVERLAP and (best is None or score > best[0]):
                best = (score, i, j, axis)
    if best is None:
        return None, "no aligned feature overlaps the feature"
    score, i, j, axis = best
    ov = extrude_override(calls[i], j, axis, rec, s)
    if ov is None:
        return None, "matched feature has no supported handle"
    return {i: ov}, f"{calls[i]['kind']} dim {j} (overlap {score:.2f})"


def match_radius(calls: list[dict[str, Any]], rec: dict[str, Any], tool: np.ndarray, s: float):
    n = np.array(rec["normal"])
    c0 = np.array(rec["centre"])
    r0 = rec["radius"]
    best = None
    for i, c in enumerate(calls):
        if c["kind"] == "circle" and "centre" in c and c["copies"] == 1:
            axis, centre, radius = np.array(c["normal"]), np.array(c["centre"]) * FRAME, abs(c["r"]) * FRAME
            body = calls[c["extrude"]] if "tool" in calls[c["extrude"]] else None
        elif c["kind"] == "cylinder" and c.get("copies", 1) == 1:
            axis, centre, radius = (
                np.array(c["axis"]),
                np.array(c["centre"]) * FRAME,
                abs(c["dims"][1]) * FRAME,
            )
            body = c if "tool" in c else None
        else:
            continue
        if abs(float(axis @ n)) < ALIGN or body is None:
            continue
        d = c0 - centre
        off = float(np.linalg.norm(d - (d @ axis) * axis))
        if off > max(0.5 * r0, 2.0 / TOOL_RES) or not 0.5 * r0 <= radius <= 2.0 * r0:
            continue
        score = overlap(region(body), tool)
        if best is None or score > best[0]:
            best = (score, i)
    if best is None:
        return None, "no circle or cylinder on the circle's axis"
    score, i = best
    c = calls[i]
    ov = (
        {"r": c["r"] * (1 + s)} if c["kind"] == "circle" else {"dims": [c["dims"][0], c["dims"][1] * (1 + s)]}
    )
    return {i: ov}, f"{c['kind']} radius (overlap {score:.2f})"


def one(data: Path, pid: str) -> None:
    code = (data / f"{pid}.recode.py").read_text()
    meta = json.loads((data / f"{pid}.json").read_text())
    z = np.load(data / f"{pid}.npz")
    tools = np.load(data / f"{pid}.tools.npz")
    info: dict[str, Any] = {"id": pid, "variant": "recode", "chars": len(code), "edits": []}
    arrays: dict[str, np.ndarray] = {}
    calls: list[dict[str, Any]] = []
    try:
        if not safe(code):
            raise ValueError("code failed the safety screen")
        shape = execute(code, {}, recording=True)
        calls = H.calls
        rec_occ = occ(shape, OCC_RES)
        arrays["rec"] = np.packbits(rec_occ.reshape(-1))
        ref = np.unpackbits(z["occupancy"])[: OCC_RES**3].astype(bool).reshape((OCC_RES,) * 3)
        info.update(ok=True, iou=iou(rec_occ, ref), calls=[c["kind"] for c in calls])
    except Exception as exc:
        info.update(ok=False, iou=0.0, reason=f"{type(exc).__name__}: {exc}"[:300])
    for i, rec in enumerate(meta["edits"]):
        tool = np.unpackbits(tools[f"tool_{i}"])[: TOOL_RES**3].astype(bool).reshape((TOOL_RES,) * 3)
        for res in rec["results"]:
            key = f"edit_{i}_{int(res['scale'] * 100)}"
            row: dict[str, Any] = {"edit": i, "kind": rec["kind"], "scale": res["scale"], "key": key}
            if not res["ok"]:
                row["status"] = "original edit failed"
            elif not info["ok"]:
                row.update(status="unmatched", match="no valid program")
            else:
                fn = match_extrude if rec["kind"] == "extrude" else match_radius
                ov, why = fn(calls, rec, tool, res["scale"])
                row["match"] = why
                if ov is None:
                    row["status"] = "unmatched"
                else:
                    try:
                        arrays[key] = np.packbits(
                            occ(execute(code, ov, recording=False), OCC_RES).reshape(-1)
                        )
                        row["status"] = "edited"
                    except Exception as exc:
                        row.update(status="edit failed to rebuild", reason=str(exc)[:200])
            info["edits"].append(row)
    np.savez_compressed(data / f"{pid}.recode.npz", **arrays)
    (data / f"{pid}.recode.json").write_text(json.dumps(info, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--one")
    ap.add_argument("--timeout", type=int, default=900)
    a = ap.parse_args()
    data = Path(a.data)
    if a.one:
        one(data, a.one)
        return
    ids = [
        i for lv in json.loads((data / "selection.json").read_text())["levels"].values() for i in lv["kept"]
    ]
    for pid in ids:
        if (data / f"{pid}.recode.json").exists() or not (data / f"{pid}.recode.py").exists():
            continue
        try:
            subprocess.run(
                [sys.executable, __file__, str(data), "--one", pid], timeout=a.timeout, check=False
            )
        except subprocess.TimeoutExpired:
            (data / f"{pid}.recode.json").write_text(
                json.dumps(
                    {
                        "id": pid,
                        "variant": "recode",
                        "ok": False,
                        "iou": 0.0,
                        "reason": "timeout",
                        "edits": [],
                    }
                )
            )
        print(pid, file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
