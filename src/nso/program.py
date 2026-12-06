"""Symbolic programs: CSG trees of parametric primitives.

A program is an immutable tree of four node types:

* :class:`Prim`: a primitive with dimensions, a position, an axis code and an optional Euler rotation.
* :class:`Op`: a binary boolean (``union``, ``inter``, ``diff``); smooth when ``k`` is set.
* :class:`Mirror`: evaluates its child on ``p[axis] -> offset + |p[axis] - offset|``.
* :class:`Repeat`: ``n`` copies of its child rotated about a world axis through the origin.

Parameters are flattened in one fixed order (:func:`params`). :func:`sdf` accepts an optional flat tensor
``theta`` that replaces the stored values, which is how the fitter differentiates through a program.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import torch

from nso import ops, primitives
from nso.sdf import Tensor, to_local

Vec3 = tuple[float, float, float]
ParamKind = Literal["length", "position", "angle", "blend", "offset"]


@dataclass(frozen=True)
class Prim:
    kind: str
    dims: tuple[float, ...]
    pos: Vec3 = (0.0, 0.0, 0.0)
    rot: Vec3 | None = None
    axis: int = 1
    name: str = ""

    def __post_init__(self) -> None:
        if self.kind not in primitives.KINDS:
            raise ValueError(f"unknown primitive {self.kind}")
        if len(self.dims) != len(primitives.DIM_NAMES[self.kind]):
            raise ValueError(f"{self.kind} needs {len(primitives.DIM_NAMES[self.kind])} dimensions")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1 or 2")


@dataclass(frozen=True)
class Op:
    kind: str
    a: Node
    b: Node
    k: float | None = None
    name: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ops.OP_KINDS:
            raise ValueError(f"unknown operation {self.kind}")


@dataclass(frozen=True)
class Mirror:
    axis: int
    child: Node
    offset: float = 0.0
    name: str = ""


@dataclass(frozen=True)
class Repeat:
    axis: int
    n: int
    child: Node
    name: str = ""

    def __post_init__(self) -> None:
        if not 2 <= self.n <= 64:
            raise ValueError("repeat count must be in [2, 64]")


Node = Prim | Op | Mirror | Repeat


@dataclass(frozen=True)
class Program:
    root: Node
    name: str = "shape"
    meta: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)


@dataclass(frozen=True)
class Param:
    path: str
    value: float
    kind: ParamKind


AXIS_NAMES = ("x", "y", "z")


# ---------------------------------------------------------------- traversal and parameters


def walk(node: Node) -> Iterator[Node]:
    """Pre-order traversal."""
    yield node
    if isinstance(node, Op):
        yield from walk(node.a)
        yield from walk(node.b)
    elif isinstance(node, Mirror | Repeat):
        yield from walk(node.child)


def node_label(node: Node) -> str:
    if isinstance(node, Prim):
        return node.kind
    if isinstance(node, Op):
        return ("s" if node.k is not None else "") + node.kind
    if isinstance(node, Mirror):
        return f"mirror_{AXIS_NAMES[node.axis]}"
    return f"repeat_{AXIS_NAMES[node.axis]}"


def auto_name(program: Program) -> Program:
    """Give every unnamed node a unique name (``box0``, ``mirror_x1`` ...); keep existing names."""
    taken = {n.name for n in walk(program.root) if n.name}
    counter = 0

    def fresh(base: str) -> str:
        nonlocal counter
        while True:
            cand = f"{base}{counter}"
            counter += 1
            if cand not in taken:
                taken.add(cand)
                return cand

    def go(node: Node) -> Node:
        name = node.name or fresh(node_label(node))
        if isinstance(node, Prim):
            return replace(node, name=name)
        if isinstance(node, Op):
            return replace(node, a=go(node.a), b=go(node.b), name=name)
        return replace(node, child=go(node.child), name=name)

    return replace(program, root=go(program.root))


def node_params(node: Node) -> list[tuple[str, float, ParamKind]]:
    """The node's own parameters (not its children's), in flattening order."""
    if isinstance(node, Prim):
        out: list[tuple[str, float, ParamKind]] = [
            (n, v, "length") for n, v in zip(primitives.DIM_NAMES[node.kind], node.dims, strict=True)
        ]
        out += [(a, v, "position") for a, v in zip(AXIS_NAMES, node.pos, strict=True)]
        if node.rot is not None:
            out += [(f"r{a}", v, "angle") for a, v in zip(AXIS_NAMES, node.rot, strict=True)]
        return out
    if isinstance(node, Op):
        return [] if node.k is None else [("k", node.k, "blend")]
    if isinstance(node, Mirror):
        return [("offset", node.offset, "offset")]
    return []


def count_params(program: Program) -> int:
    return sum(len(node_params(n)) for n in walk(program.root))


def with_params(program: Program, values: Tensor | list[float]) -> Program:
    """Return a copy of ``program`` with its flat parameter vector replaced by ``values``."""
    flat = [float(v) for v in (values.detach().tolist() if isinstance(values, Tensor) else values)]
    cursor = 0

    def take(n: int) -> tuple[float, ...]:
        nonlocal cursor
        out = tuple(flat[cursor : cursor + n])
        cursor += n
        return out

    def go(node: Node) -> Node:
        if isinstance(node, Prim):
            dims = take(len(node.dims))
            px, py, pz = take(3)
            rot: Vec3 | None = None
            if node.rot is not None:
                rx, ry, rz = take(3)
                rot = (rx, ry, rz)
            return replace(node, dims=dims, pos=(px, py, pz), rot=rot)
        if isinstance(node, Op):
            a, b = go(node.a), go(node.b)
            k = take(1)[0] if node.k is not None else None
            return replace(node, a=a, b=b, k=k)
        if isinstance(node, Mirror):
            child = go(node.child)
            return replace(node, child=child, offset=take(1)[0])
        return replace(node, child=go(node.child))

    root = go(program.root)
    if cursor != len(flat):
        raise ValueError(f"expected {cursor} parameters, got {len(flat)}")
    return replace(program, root=root)


# ---------------------------------------------------------------- evaluation


class _Cursor:
    def __init__(self, t: Tensor | None) -> None:
        self.t = t
        self.i = 0

    def take(self, stored: tuple[float, ...], dtype: torch.dtype) -> Tensor:
        n = len(stored)
        if self.t is None:
            return torch.tensor(stored, dtype=dtype)
        out = self.t[self.i : self.i + n].to(dtype)
        self.i += n
        return out


def _polar_fold(p: Tensor, axis: int, n: int) -> Tensor:
    u_idx, v_idx = {0: (1, 2), 1: (0, 2), 2: (0, 1)}[axis]
    u, v = p[:, u_idx], p[:, v_idx]
    sector = 2.0 * math.pi / n
    ang = torch.atan2(v, u)
    ang = torch.remainder(ang + sector / 2, sector) - sector / 2
    r = torch.sqrt(u * u + v * v)
    out = p.clone()
    out[:, u_idx] = r * torch.cos(ang)
    out[:, v_idx] = r * torch.sin(ang)
    return out


def _eval(node: Node, p: Tensor, cur: _Cursor) -> Tensor:
    if isinstance(node, Prim):
        dims = cur.take(node.dims, p.dtype)
        pos = cur.take(node.pos, p.dtype)
        rot = cur.take(node.rot, p.dtype) if node.rot is not None else None
        return primitives.evaluate(node.kind, to_local(p, pos, rot, node.axis), dims.abs())
    if isinstance(node, Op):
        a = _eval(node.a, p, cur)
        b = _eval(node.b, p, cur)
        k = cur.take((node.k,), p.dtype)[0] if node.k is not None else None
        return ops.apply(node.kind, a, b, k)
    if isinstance(node, Mirror):
        # Parameters are flattened child-first for Mirror (see with_params), so read the child first
        # on a placeholder and patch the offset in afterwards.
        start = cur.i
        child_count = sum(len(node_params(n)) for n in walk(node.child))
        if cur.t is None:
            offset = torch.tensor(node.offset, dtype=p.dtype)
        else:
            offset = cur.t[start + child_count].to(p.dtype)
        q = p.clone()
        q[:, node.axis] = offset + (p[:, node.axis] - offset).abs()
        out = _eval(node.child, q, cur)
        if cur.t is not None:
            cur.i += 1
        return out
    return _eval(node.child, _polar_fold(p, node.axis, node.n), cur)


def sdf(program: Program, p: Tensor, values: Tensor | None = None) -> Tensor:
    """Signed distance of ``program`` at points ``p`` ``(N, 3)``; ``values`` overrides the parameters."""
    cur = _Cursor(values)
    out = _eval(program.root, p, cur)
    if values is not None and cur.i != values.numel():
        raise ValueError(f"program has {cur.i} parameters, got {values.numel()}")
    return out


# ---------------------------------------------------------------- flat parameter order
# Primitives store dims, pos, rot in place; an Op's ``k`` and a Mirror's ``offset`` come *after* their
# children. sdf(), with_params(), params() and flat_values() all follow this one order.


def flat_order(node: Node) -> Iterator[tuple[Node, str, float, ParamKind]]:
    if isinstance(node, Prim):
        for pname, value, kind in node_params(node):
            yield node, pname, value, kind
    elif isinstance(node, Op):
        yield from flat_order(node.a)
        yield from flat_order(node.b)
        if node.k is not None:
            yield node, "k", node.k, "blend"
    elif isinstance(node, Mirror):
        yield from flat_order(node.child)
        yield node, "offset", node.offset, "offset"
    else:
        yield from flat_order(node.child)


def params(program: Program) -> list[Param]:
    """Parameters in the exact order of the flat vector used by :func:`sdf` and :func:`with_params`."""
    named = auto_name(program)
    return [Param(f"{program.name}.{n.name}.{pn}", float(v), k) for n, pn, v, k in flat_order(named.root)]


def flat_values(program: Program, dtype: torch.dtype = torch.float64) -> Tensor:
    return torch.tensor([v for _, _, v, _ in flat_order(program.root)], dtype=dtype)


# ---------------------------------------------------------------- serialisation


def node_to_dict(node: Node) -> dict[str, Any]:
    if isinstance(node, Prim):
        return {
            "type": "prim",
            "kind": node.kind,
            "dims": list(node.dims),
            "pos": list(node.pos),
            "rot": None if node.rot is None else list(node.rot),
            "axis": node.axis,
            "name": node.name,
        }
    if isinstance(node, Op):
        return {
            "type": "op",
            "kind": node.kind,
            "k": node.k,
            "a": node_to_dict(node.a),
            "b": node_to_dict(node.b),
            "name": node.name,
        }
    if isinstance(node, Mirror):
        return {
            "type": "mirror",
            "axis": node.axis,
            "offset": node.offset,
            "child": node_to_dict(node.child),
            "name": node.name,
        }
    return {
        "type": "repeat",
        "axis": node.axis,
        "n": node.n,
        "child": node_to_dict(node.child),
        "name": node.name,
    }


def node_from_dict(d: dict[str, Any]) -> Node:
    t = d["type"]
    if t == "prim":
        rot = d.get("rot")
        return Prim(
            kind=d["kind"],
            dims=tuple(float(x) for x in d["dims"]),
            pos=(float(d["pos"][0]), float(d["pos"][1]), float(d["pos"][2])),
            rot=None if rot is None else (float(rot[0]), float(rot[1]), float(rot[2])),
            axis=int(d.get("axis", 1)),
            name=d.get("name", ""),
        )
    if t == "op":
        k = d.get("k")
        return Op(
            d["kind"],
            node_from_dict(d["a"]),
            node_from_dict(d["b"]),
            None if k is None else float(k),
            d.get("name", ""),
        )
    if t == "mirror":
        return Mirror(
            int(d["axis"]), node_from_dict(d["child"]), float(d.get("offset", 0.0)), d.get("name", "")
        )
    if t == "repeat":
        return Repeat(int(d["axis"]), int(d["n"]), node_from_dict(d["child"]), d.get("name", ""))
    raise ValueError(f"unknown node type {t}")


def to_json(program: Program) -> str:
    return json.dumps({"name": program.name, "root": node_to_dict(program.root)}, separators=(",", ":"))


def from_json(text: str) -> Program:
    d = json.loads(text)
    return Program(root=node_from_dict(d["root"]), name=d.get("name", "shape"))


# ---------------------------------------------------------------- builders


def union_all(nodes: list[Node], k: float | None = None) -> Node:
    """Left fold of ``nodes`` with (smooth) union."""
    if not nodes:
        raise ValueError("need at least one node")
    acc = nodes[0]
    for n in nodes[1:]:
        acc = Op("union", acc, n, k)
    return acc


def prims(node: Node) -> list[Prim]:
    return [n for n in walk(node) if isinstance(n, Prim)]
