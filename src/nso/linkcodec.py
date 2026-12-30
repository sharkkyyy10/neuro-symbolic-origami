"""Configurator links: a whole product (program, ranges, constraints, materials) in a URL fragment.

Binary layout (little-endian), sent as unpadded base64url in ``/c#p=<payload>[&k=<public key>]``::

    version u8 = 1 | flags u8 (1 signed, 2 price, 4 title)
    program bytes (as in .nso)
    n_exposed u8, then per parameter: index u16 | min f16 | max f16 | label (u8 length + UTF-8)
    n_constraints u8, then per constraint: kind u8, then
        1 = ratio: a u16 | b u16 | lo f16 | hi f16;  2 = stability: minimum tipping angle f16 (degrees)
    n_materials u8 | material ids u8... | selected u8
    mm_per_unit u16
    [title: u8 length + UTF-8]
    [price: cents u32 | ISO 4217 currency, 3 ASCII bytes]
    [signature: 64 bytes Ed25519 over every byte before it]

The public key never travels inside the payload: the merchant passes it in the embed URL, so a
forger cannot bring their own key. A viewer clamps out-of-range values and flags them.
"""

from __future__ import annotations

import base64
import json
import struct
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from nso import container, physics
from nso import program as P

VERSION = 1
F_SIGNED, F_PRICE, F_TITLE = 1, 2, 4
MATERIALS: tuple[str, ...] = (
    "oak",
    "walnut",
    "birch plywood",
    "white laminate",
    "black ash",
    "powder-coated steel",
    "brushed aluminium",
    "terracotta",
)


def q16(v: float) -> float:
    """The value exactly as float16 stores it."""
    return float(np.float16(v))


@dataclass(frozen=True)
class Exposed:
    index: int
    lo: float
    hi: float
    label: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "lo", q16(self.lo))
        object.__setattr__(self, "hi", q16(self.hi))


@dataclass(frozen=True)
class Ratio:
    a: int
    b: int
    lo: float
    hi: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "lo", q16(self.lo))
        object.__setattr__(self, "hi", q16(self.hi))


@dataclass(frozen=True)
class Link:
    program: P.Program
    exposed: tuple[Exposed, ...] = ()
    ratios: tuple[Ratio, ...] = ()
    materials: tuple[int, ...] = (0,)
    selected: int = 0
    mm_per_unit: int = 500
    title: str = ""
    price_cents: int | None = None
    currency: str = "EUR"
    min_tip_deg: float | None = None  # stability constraint: must stand when tilted this far
    signature: bytes | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.min_tip_deg is not None:
            object.__setattr__(self, "min_tip_deg", q16(self.min_tip_deg))


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def unb64url(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _f16(v: float) -> bytes:
    return np.array([v], dtype="<f2").tobytes()


def _text(s: str) -> bytes:
    raw = s.encode("utf-8")
    if len(raw) > 255:
        raise ValueError("text too long")
    return bytes([len(raw)]) + raw


def body(link: Link) -> bytes:
    """Every byte except the signature."""
    flags = (F_PRICE if link.price_cents is not None else 0) | (F_TITLE if link.title else 0)
    flags |= F_SIGNED if link.signature is not None else 0
    n = P.count_params(link.program)
    out = bytearray([VERSION, flags])
    out += container.encode_program(link.program.root)
    if len(link.exposed) > 255 or len(link.ratios) > 255 or len(link.materials) > 255:
        raise ValueError("too many entries")
    out.append(len(link.exposed))
    for e in link.exposed:
        if not 0 <= e.index < n:
            raise ValueError("exposed parameter out of range")
        out += struct.pack("<H", e.index) + _f16(e.lo) + _f16(e.hi) + _text(e.label)
    out.append(len(link.ratios) + (link.min_tip_deg is not None))
    for r in link.ratios:
        out += bytes([1]) + struct.pack("<HH", r.a, r.b) + _f16(r.lo) + _f16(r.hi)
    if link.min_tip_deg is not None:
        out += bytes([2]) + _f16(link.min_tip_deg)
    if link.selected not in link.materials or any(not 0 <= m < len(MATERIALS) for m in link.materials):
        raise ValueError("bad material list")
    out.append(len(link.materials))
    out += bytes(link.materials) + bytes([link.selected])
    out += struct.pack("<H", link.mm_per_unit)
    if link.title:
        out += _text(link.title)
    if link.price_cents is not None:
        cur = link.currency.encode("ascii")
        if len(cur) != 3:
            raise ValueError("currency must be 3 letters")
        out += struct.pack("<I", link.price_cents) + cur
    return bytes(out)


def encode(link: Link) -> bytes:
    data = body(link)
    return data + (link.signature or b"")


def sign(link: Link, key: Ed25519PrivateKey) -> Link:
    unsigned = replace(link, signature=b"\x00" * 64)  # sets the signed flag in the body
    return replace(link, signature=key.sign(body(unsigned)))


def verify(payload: bytes, public_key: bytes) -> bool:
    if len(payload) < 66 or not payload[1] & F_SIGNED:
        return False
    try:
        Ed25519PublicKey.from_public_bytes(public_key).verify(payload[-64:], payload[:-64])
    except Exception:
        return False
    return True


MAX_PAYLOAD = 4096  # bytes; a product is a few hundred, so anything larger is hostile or broken
MAX_MAGNITUDE = 16.0  # model units; shapes live in [-1, 1]^3, so larger values cannot be a real product


def decode(payload: bytes) -> Link:
    if len(payload) > MAX_PAYLOAD:
        raise ValueError(f"link payload larger than {MAX_PAYLOAD} bytes")
    if len(payload) < 2 or payload[0] != VERSION:
        raise ValueError("unsupported link version")
    flags = payload[1]
    root, pos = container.decode_program(payload, 2)
    if any(abs(v) > MAX_MAGNITUDE for v in P.flat_values(P.Program(root)).tolist()):
        raise ValueError("implausible parameter magnitude")

    def take(n: int) -> bytes:
        nonlocal pos
        if pos + n > len(payload):
            raise ValueError("truncated link")
        out = payload[pos : pos + n]
        pos += n
        return out

    def f16() -> float:
        v = float(np.frombuffer(take(2), dtype="<f2")[0])
        if not np.isfinite(v):
            raise ValueError("non-finite value in link")
        return v

    def text() -> str:
        return take(take(1)[0]).decode("utf-8")

    exposed = []
    for _ in range(take(1)[0]):
        (idx,) = struct.unpack("<H", take(2))
        lo, hi = f16(), f16()
        exposed.append(Exposed(idx, lo, hi, text()))
    ratios = []
    min_tip: float | None = None
    for _ in range(take(1)[0]):
        kind = take(1)[0]
        if kind == 1:
            a, b = struct.unpack("<HH", take(4))
            ratios.append(Ratio(a, b, f16(), f16()))
        elif kind == 2 and min_tip is None:
            min_tip = f16()
            if not 0.0 <= min_tip <= 89.0:
                raise ValueError("stability angle out of range")
        else:
            raise ValueError("unknown or repeated constraint kind")
    mats = tuple(take(take(1)[0]))
    selected = take(1)[0]
    (mm,) = struct.unpack("<H", take(2))
    title = text() if flags & F_TITLE else ""
    price, currency = None, "EUR"
    if flags & F_PRICE:
        (price,) = struct.unpack("<I", take(4))
        currency = take(3).decode("ascii")
    sig = take(64) if flags & F_SIGNED else None
    if pos != len(payload):
        raise ValueError("trailing bytes in link")
    n = P.count_params(P.Program(root))
    if any(not 0 <= e.index < n for e in exposed) or any(not (0 <= r.a < n and 0 <= r.b < n) for r in ratios):
        raise ValueError("constraint refers to a missing parameter")
    if not mats or any(m >= len(MATERIALS) for m in mats) or selected >= len(MATERIALS):
        raise ValueError("unknown material")
    return Link(
        P.Program(root),
        tuple(exposed),
        tuple(ratios),
        mats,
        selected,
        mm,
        title,
        price,
        currency,
        min_tip,
        sig,
    )


# ---------------------------------------------------------------- constraints


@dataclass(frozen=True)
class Checked:
    values: list[float]
    flags: list[str]
    selected: int


def enforce(link: Link) -> Checked:
    """Clamp exposed parameters into range, then ratios; fall back to an allowed material."""
    values = [float(v) for v in P.flat_values(link.program).tolist()]
    flags: list[str] = []
    for e in link.exposed:
        v = values[e.index]
        c = min(max(v, e.lo), e.hi)
        if c != v:
            flags.append(f"{e.label} clamped to [{e.lo:g}, {e.hi:g}]")
            values[e.index] = c
    for r in link.ratios:
        b = values[r.b]
        if b == 0:
            continue
        ratio = values[r.a] / b
        if ratio < r.lo or ratio > r.hi:
            values[r.a] = b * min(max(ratio, r.lo), r.hi)
            flags.append(f"ratio of parameters {r.a}/{r.b} clamped to [{r.lo:g}, {r.hi:g}]")
    selected = link.selected
    if selected not in link.materials:
        selected = link.materials[0]
        flags.append("material not allowed; replaced")
    return Checked(values, flags, selected)


# ---------------------------------------------------------------- test vectors


def chair_six_parts() -> P.Program:
    """A six-primitive chair (seat, four legs, back) with plain names, for links and vectors."""
    seat_y, leg_r, leg_h = -0.05, 0.04, 0.8
    legs = [
        P.Prim("cylinder", (leg_r, leg_h), (sx * 0.38, -0.9 + leg_h / 2, sz * 0.33), name=f"leg_{n}")
        for n, (sx, sz) in zip(("fl", "fr", "bl", "br"), ((1, 1), (-1, 1), (1, -1), (-1, -1)), strict=True)
    ]
    seat = P.Prim("box", (0.85, 0.08, 0.75), (0.0, seat_y, 0.0), name="seat")
    back = P.Prim("box", (0.85, 0.7, 0.06), (0.0, 0.33, -0.4), rot=(-0.15, 0.0, 0.0), name="back")
    return P.Program(P.union_all([seat, *legs, back]), "chair")


def chair_link(prog: P.Program | None = None) -> Link:
    prog = container.quantize(prog or chair_six_parts())
    paths = [p.path for p in P.params(prog)]

    def idx(path: str) -> int:
        return paths.index(path)

    return Link(
        prog,
        exposed=(
            Exposed(idx("chair.seat.width"), 0.6, 1.2, "Seat width"),
            Exposed(idx("chair.seat.depth"), 0.55, 1.0, "Seat depth"),
            Exposed(idx("chair.back.height"), 0.4, 1.0, "Back height"),
            Exposed(idx("chair.back.rx"), -0.45, 0.0, "Back tilt"),
            Exposed(idx("chair.leg_fl.radius"), 0.025, 0.07, "Leg thickness"),
        ),
        ratios=(
            Ratio(idx("chair.back.width"), idx("chair.seat.width"), 0.9, 1.1),
            # one slider drives all four legs: the others follow the front-left leg exactly
            *(
                Ratio(idx(f"chair.leg_{n}.radius"), idx("chair.leg_fl.radius"), 1.0, 1.0)
                for n in ("fr", "bl", "br")
            ),
        ),
        materials=(0, 1, 2, 4),
        selected=1,
        mm_per_unit=500,
        title="Oslo chair",
        min_tip_deg=8.0,
    )


def vectors(seed: int = 7) -> dict[str, Any]:
    """Shared Python/TypeScript test vectors (deterministic key from a fixed seed)."""
    key = Ed25519PrivateKey.from_private_bytes(bytes(range(seed, seed + 32)))
    pub = key.public_key().public_bytes_raw()
    base = chair_link()
    priced = replace(base, price_cents=34900, currency="EUR")
    signed = sign(priced, key)
    signed_bytes = encode(signed)
    tampered = bytearray(signed_bytes)
    tampered[10] ^= 0x01
    vals = P.flat_values(base.program)
    seat_w = base.exposed[0].index
    vals[seat_w] = 2.0
    out_of_range = replace(base, program=P.with_params(base.program, vals))
    tippy = Link(  # a tall column on a small foot, offset: it falls over as it stands
        container.quantize(
            P.Program(
                P.Op(
                    "union",
                    P.Prim("cylinder", (0.12, 0.1), (0.0, -0.85, 0.0)),
                    P.Prim("box", (0.3, 1.2, 0.3), (0.3, -0.2, 0.0)),
                ),
                "column",
            )
        ),
        materials=(5,),
        selected=5,
        mm_per_unit=400,
        title="Leaning column",
        min_tip_deg=5.0,
    )
    cases = []
    for name, link in (
        ("chair", base),
        ("priced", priced),
        ("signed", signed),
        ("out_of_range", out_of_range),
        ("tippy", tippy),
    ):
        data = encode(link)
        checked = enforce(link)
        cases.append(
            {
                "name": name,
                "b64url": b64url(data),
                "bytes": len(data),
                "tree": P.node_to_dict(link.program.root),
                "params": [float(v) for v in P.flat_values(link.program).tolist()],
                "exposed": [e.__dict__ for e in link.exposed],
                "ratios": [r.__dict__ for r in link.ratios],
                "materials": list(link.materials),
                "selected": link.selected,
                "mm_per_unit": link.mm_per_unit,
                "title": link.title,
                "price_cents": link.price_cents,
                "currency": link.currency,
                "signed": link.signature is not None,
                "min_tip_deg": link.min_tip_deg,
                "physics": physics.analyse(
                    P.with_params(link.program, checked.values),
                    link.mm_per_unit,
                    MATERIALS[checked.selected],
                ).to_dict(),
                "enforced": {
                    "values": checked.values,
                    "flags": len(checked.flags),
                    "selected": checked.selected,
                },
            }
        )
    return {
        "public_key": b64url(pub),
        "tampered_b64url": b64url(bytes(tampered)),
        "materials": list(MATERIALS),
        "cases": cases,
    }


def write_vectors(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vectors(), indent=1) + "\n")
