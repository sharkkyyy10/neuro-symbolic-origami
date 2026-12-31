"""Edits on model-written CadQuery: run the code, then apply every edit by the same fixed rule as ``ours.py``.

The rule mirrors ours: an extrude edit goes to the extrude, cylinder, box side or sketched
rectangle side that lies along the edit direction (|cos| >= 0.9) and whose own solid
overlaps the edited feature's region most (IoU >= 0.3); it gets the same absolute length change, at
the end nearest the feature's moving end.
A radius edit goes to a sketch circle or cylinder on the circle's axis with a radius within a
factor of two, scaled by the same factor. A dimension shared by several copies changes them all, as
it does for our mirrored and repeated primitives. No candidate: the edit is unmatched.

Calls are recorded and overridden by hooking CadQuery's ``_extrude``, ``box``, ``cylinder``,
``Sketch.circle`` and ``Sketch.rect``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import cadquery as cq
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from cadcode import FRAME
from fitgrid import pick_radius

AXIS_SLACK = 2.0 / 128  # an axis this close counts as the same one, however small the circle
_REGIONS: dict[int, np.ndarray] = {}
ALIGN = 0.9
MIN_OVERLAP = 0.3


class Hooks:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.overrides: dict[int, dict[str, Any]] = {}
        self.recording = True
        self.sketch_calls: dict[int, list[int]] = {}

    def next(self, kind: str, **info: Any) -> tuple[int, dict[str, Any]]:
        i = len(self.calls)
        self.calls.append({"kind": kind, **info})
        return i, self.overrides.get(i, {})


H = Hooks()
_extrude0 = cq.Workplane._extrude
_box0 = cq.Workplane.box
_cyl0 = cq.Workplane.cylinder
_circle0 = cq.Sketch.circle
_rect0 = cq.Sketch.rect


def v(x: cq.Vector) -> list[float]:
    return [x.x, x.y, x.z]


def _extrude(self, distance=None, both=False, taper=None, upToFace=None, additive=True):
    plane = self.plane
    sketches = [o for o in self.objects if isinstance(o, cq.Sketch)]
    i, ov = H.next("extrude", origin=v(plane.origin), normal=v(plane.zDir), distance=distance, both=both)
    for s in sketches:  # circles and rectangles drawn in this sketch now have a world position
        for c in H.sketch_calls.get(id(s), []):
            call = H.calls[c]
            call["centres"] = [v(plane.toWorldCoords((x, y, 0))) for x, y in call["locals"]]
            call["centre"] = call["centres"][0]
            call["normal"] = v(plane.zDir)
            call["axes"] = [v(plane.xDir), v(plane.yDir)]
            call["extrude"] = i
            if call["kind"] == "rect" and isinstance(distance, int | float):
                w, h = (abs(d) for d in call["dims"])
                z0, dz = (-abs(distance), 2 * abs(distance)) if both else (min(distance, 0), abs(distance))
                call["tool"] = cq.Compound.makeCompound(
                    [
                        cq.Solid.makeBox(w, h, dz).moved(
                            plane.location * cq.Location(cq.Vector(x - w / 2, y - h / 2, z0))
                        )
                        for x, y in call["locals"]
                    ]
                )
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
        H.calls[i]["centres"] = [v(o.Center()) for o in solids]
        H.calls[i]["centre"] = H.calls[i]["centres"][0]
    return self._combineWithBase(solids, combine, clean)


def _places(sketch) -> list[tuple[float, float]]:
    """Where the next shape of a sketch lands: one place per pushed point, else the origin."""
    locs = [
        (o if isinstance(o, cq.Location) else cq.Location(o.Center())).toTuple()[0]
        for o in (sketch._selection or [])
    ]
    return [(p[0], p[1]) for p in locs] or [(0.0, 0.0)]


def _circle(self, r, mode="a", tag=None):
    i, ov = H.next("circle", r=r, locals=_places(self), mode=mode)
    H.sketch_calls.setdefault(id(self), []).append(i)
    return _circle0(self, ov.get("r", r), mode, tag)


def _rect(self, w, h, angle=0, mode="a", tag=None):
    if angle:
        return _rect0(self, w, h, angle, mode, tag)  # a turned rectangle has no aligned dimension
    i, ov = H.next("rect", dims=[w, h], locals=_places(self), mode=mode, centered=True)
    H.sketch_calls.setdefault(id(self), []).append(i)
    w, h = ov.get("dims", [w, h])
    if "shift" not in ov:
        return _rect0(self, w, h, angle, mode, tag)
    axes = np.array(ov["axes"])
    dx, dy = axes @ np.array(ov["shift"])
    kept = self._selection
    self._selection = [cq.Location(cq.Vector(x + dx, y + dy, 0)) for x, y in _places(self)]
    res = _rect0(self, w, h, angle, mode, tag)
    self._selection = kept
    return res


cq.Workplane._extrude = _extrude
cq.Workplane.box = _box
cq.Workplane.cylinder = _cylinder
cq.Sketch.circle = _circle
cq.Sketch.rect = _rect


def execute(code: str, overrides: dict[int, dict[str, Any]], recording: bool) -> cq.Shape:
    H.calls, H.overrides, H.recording, H.sketch_calls = [], overrides, recording, {}
    scope: dict[str, Any] = {"cq": cq}
    exec(code.replace("import cadquery as cq", ""), scope)
    return scope["r"].val()


def occ(shape: cq.Shape) -> np.ndarray:
    raise NotImplementedError("rescore.py supplies the part's fitted grid")


def region(c: dict[str, Any]) -> np.ndarray:
    """A call's own solid as occupancy, cached for the current part."""
    key = id(c["tool"])
    if key not in _REGIONS:
        _REGIONS[key] = occ(c["tool"])
    return _REGIONS[key]


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    raise NotImplementedError("rescore.py supplies the part's cell volumes")


# ---------------------------------------------------------------- the matching rule


def feature_axes(c: dict[str, Any]) -> list[tuple[int, np.ndarray]]:
    """(dim index, world axis) for each lengthwise handle of a call."""
    if c["kind"] == "extrude" and isinstance(c["distance"], int | float):
        return [(0, np.array(c["normal"]))]
    if c["kind"] == "box":
        return [(j, np.array(c["axes"][j])) for j in range(3)]
    if c["kind"] == "rect":
        return [(j, np.array(c["axes"][j])) for j in range(2)]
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
    k = j if c["kind"] in ("box", "rect") else 0
    centred = c["centered"] if isinstance(c["centered"], bool) else c["centered"][k]
    if not centred:
        return None  # CAD-Recode does not emit corner-anchored solids; skip rather than guess
    axis_n = axis * float(np.sign(axis @ n))
    centre = (
        np.array(c["tool"].Center().toTuple()) if c["kind"] == "rect" else np.array(c["centre"])
    ) * FRAME
    half = abs(dims[k]) * FRAME / 2
    if both:
        dims[k] = abs(dims[k]) + 2 * g
        return {"dims": dims, "axes": c.get("axes")}
    ends = (centre + axis_n * half, centre - axis_n * half)
    side = axis_n if np.linalg.norm(ends[0] - far) <= np.linalg.norm(ends[1] - far) else -axis_n
    dims[k] = abs(dims[k]) + g
    return {"dims": dims, "shift": list(side * g / 2), "axes": c.get("axes")}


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
    found = []
    for i, c in enumerate(calls):
        if c["kind"] == "circle" and "centres" in c:
            axis, radius = np.array(c["normal"]), abs(c["r"]) * FRAME
            body = calls[c["extrude"]] if "tool" in calls[c["extrude"]] else None
        elif c["kind"] == "cylinder" and "centres" in c:
            axis, radius = np.array(c["axis"]), abs(c["dims"][1]) * FRAME
            body = c if "tool" in c else None
        else:
            continue
        if abs(float(axis @ n)) < ALIGN or body is None:
            continue
        d = c0 - np.array(c["centres"]) * FRAME  # one row per copy; the nearest one counts
        off = float(np.linalg.norm(d - np.outer(d @ axis, axis), axis=1).min())
        if off > max(0.5 * r0, AXIS_SLACK) or not 0.5 * r0 <= radius <= 2.0 * r0:
            continue
        found.append((radius / r0, overlap(region(body), tool), i))
    if not found:
        return None, "no circle or cylinder on the circle's axis"
    _, score, i = found[pick_radius([f[:2] for f in found])]
    c = calls[i]
    ov = (
        {"r": c["r"] * (1 + s)} if c["kind"] == "circle" else {"dims": [c["dims"][0], c["dims"][1] * (1 + s)]}
    )
    return {i: ov}, f"{c['kind']} radius (overlap {score:.2f})"
