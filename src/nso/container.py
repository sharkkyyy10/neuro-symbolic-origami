"""The ``.nso`` container: a program as opcodes and float16 parameters, plus optional extras.

Layout (little-endian)::

    "NSO" | version u8 | flags u8 | bound f16 | program bytes | [names] | [u32 length | residual]

``flags`` bit 0: residual present; bit 1: node names present.

Program bytes are a pre-order stream. Each node starts with one opcode byte:

* ``00kkkaar`` primitive: kind ``k`` (0-6), axis ``a``, ``r`` = has rotation; then float16 dims,
  position (3) and rotation (3, if ``r``).
* ``01oos000`` operation: kind ``o`` (union, inter, diff), ``s`` = smooth; then float16 ``k`` if
  smooth, then the two children.
* ``10aa0000`` mirror about axis ``a``; then float16 offset, then the child.
* ``11aa0000`` repeat about axis ``a``; then u8 count, then the child.

Names, when present, are UTF-8 strings each ended by a zero byte, in pre-order.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from nso import ops, primitives
from nso import program as P
from nso.residual import Residual
from nso.sdf import BOUND

MAGIC = b"NSO"
VERSION = 1
F_RESIDUAL = 1
F_NAMES = 2
MAX_NODES = 4096


def _f16(values: list[float]) -> bytes:
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(np.abs(arr) > 65504):
        raise ValueError("parameter outside the float16 range")
    return arr.astype("<f2").tobytes()


class _Reader:
    def __init__(self, data: bytes, pos: int = 0) -> None:
        self.data = data
        self.pos = pos

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.data):
            raise ValueError("truncated program")
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out

    def u8(self) -> int:
        return self.take(1)[0]

    def f16(self, n: int) -> list[float]:
        vals = [float(x) for x in np.frombuffer(self.take(2 * n), dtype="<f2")]
        if not all(np.isfinite(vals)):
            raise ValueError("non-finite parameter")  # inf/NaN would poison every distance downstream
        return vals


def encode_program(node: P.Node) -> bytes:
    out = bytearray()

    def go(n: P.Node) -> None:
        if isinstance(n, P.Prim):
            kind = primitives.KINDS.index(n.kind)
            out.append((kind << 3) | (n.axis << 1) | (1 if n.rot is not None else 0))
            out.extend(_f16([*n.dims, *n.pos, *(n.rot or ())]))
        elif isinstance(n, P.Op):
            out.append(0x40 | (ops.OP_KINDS.index(n.kind) << 4) | (0x08 if n.k is not None else 0))
            if n.k is not None:
                out.extend(_f16([n.k]))
            go(n.a)
            go(n.b)
        elif isinstance(n, P.Mirror):
            out.append(0x80 | (n.axis << 4))
            out.extend(_f16([n.offset]))
            go(n.child)
        else:
            out.append(0xC0 | (n.axis << 4))
            out.append(n.n)
            go(n.child)

    go(node)
    return bytes(out)


def decode_program(data: bytes, pos: int = 0) -> tuple[P.Node, int]:
    """Decode one program starting at ``pos``; returns (root, position after it)."""
    r = _Reader(data, pos)
    count = 0

    def go(depth: int) -> P.Node:
        nonlocal count
        count += 1
        if count > MAX_NODES or depth > 256:
            raise ValueError("program too large")
        op = r.u8()
        t = op >> 6
        if t == 0:
            k = (op >> 3) & 7
            if k >= len(primitives.KINDS):
                raise ValueError(f"bad primitive kind {k}")
            kind = primitives.KINDS[k]
            axis = (op >> 1) & 3
            if axis > 2:
                raise ValueError("bad axis")
            nd = len(primitives.DIM_NAMES[kind])
            vals = r.f16(nd + 3 + (3 if op & 1 else 0))
            rot = (vals[nd + 3], vals[nd + 4], vals[nd + 5]) if op & 1 else None
            return P.Prim(kind, tuple(vals[:nd]), (vals[nd], vals[nd + 1], vals[nd + 2]), rot, axis)
        if t == 1:
            o = (op >> 4) & 3
            if o >= len(ops.OP_KINDS):
                raise ValueError("bad operation")
            kval = r.f16(1)[0] if op & 0x08 else None
            a = go(depth + 1)
            b = go(depth + 1)
            return P.Op(ops.OP_KINDS[o], a, b, kval)
        axis = (op >> 4) & 3
        if axis > 2:
            raise ValueError("bad axis")
        if t == 2:
            off = r.f16(1)[0]
            return P.Mirror(axis, go(depth + 1), off)
        n = r.u8()
        return P.Repeat(axis, n, go(depth + 1))

    root = go(0)
    return root, r.pos


def _names(node: P.Node) -> list[str]:
    return [n.name for n in P.walk(node)]


def _apply_names(node: P.Node, names: list[str]) -> P.Node:
    it = iter(names)

    def go(n: P.Node) -> P.Node:
        name = next(it)
        if isinstance(n, P.Prim):
            return P.Prim(n.kind, n.dims, n.pos, n.rot, n.axis, name)
        if isinstance(n, P.Op):
            return P.Op(n.kind, go(n.a), go(n.b), n.k, name)
        if isinstance(n, P.Mirror):
            return P.Mirror(n.axis, go(n.child), n.offset, name)
        return P.Repeat(n.axis, n.n, go(n.child), name)

    return go(node)


@dataclass(frozen=True)
class NsoFile:
    program: P.Program
    residual: Residual | None = None
    bound: float = BOUND


def encode(f: NsoFile, names: bool = False) -> bytes:
    flags = (F_RESIDUAL if f.residual is not None else 0) | (F_NAMES if names else 0)
    out = bytearray(MAGIC)
    out += bytes([VERSION, flags])
    out += _f16([f.bound])
    out += encode_program(f.program.root)
    if names:
        named = P.auto_name(f.program)
        for nm in [f.program.name, *_names(named.root)]:
            raw = nm.encode("utf-8")
            if b"\x00" in raw:
                raise ValueError("names may not contain NUL")
            out += raw + b"\x00"
    if f.residual is not None:
        blob = f.residual.to_bytes()
        out += struct.pack("<I", len(blob)) + blob
    return bytes(out)


def decode(data: bytes) -> NsoFile:
    if len(data) < 7 or data[:3] != MAGIC:
        raise ValueError("not an .nso file")
    if data[3] != VERSION:
        raise ValueError(f"unsupported .nso version {data[3]}")
    flags = data[4]
    bound = float(np.frombuffer(data[5:7], dtype="<f2")[0])
    root, pos = decode_program(data, 7)
    name = "shape"
    if flags & F_NAMES:
        n_nodes = sum(1 for _ in P.walk(root))
        names: list[str] = []
        for _ in range(n_nodes + 1):
            end = data.find(b"\x00", pos)
            if end < 0:
                raise ValueError("truncated names")
            names.append(data[pos:end].decode("utf-8"))
            pos = end + 1
        name = names[0]
        root = _apply_names(root, names[1:])
    residual = None
    if flags & F_RESIDUAL:
        if pos + 4 > len(data):
            raise ValueError("truncated residual")
        (length,) = struct.unpack("<I", data[pos : pos + 4])
        pos += 4
        if pos + length > len(data):
            raise ValueError("truncated residual")
        residual = Residual.from_bytes(data[pos : pos + length])
        pos += length
    if pos != len(data):
        raise ValueError("trailing bytes after .nso payload")
    return NsoFile(P.Program(root, name), residual, bound)


def quantize(prog: P.Program) -> P.Program:
    """The program exactly as a decoder will see it (float16 parameters)."""
    root, _ = decode_program(encode_program(prog.root))
    return P.Program(_apply_names(root, _names(prog.root)), prog.name)
