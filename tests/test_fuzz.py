"""Hostile-input hardening: the decoders either succeed with sane values or raise ValueError."""

import math
import struct

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from nso import container
from nso import linkcodec as L
from nso import program as P

VALID = L.encode(L.chair_link())


def _sane(link: L.Link) -> None:
    vals = P.flat_values(link.program).tolist()
    assert all(math.isfinite(v) and abs(v) <= L.MAX_MAGNITUDE for v in vals)
    for e in link.exposed:
        assert math.isfinite(e.lo) and math.isfinite(e.hi)
    L.enforce(link)  # constraint enforcement must not crash on anything the decoder accepts


@settings(max_examples=600, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.binary(max_size=300))
def test_random_link_bytes(blob: bytes) -> None:
    try:
        link = L.decode(b"\x01" + blob)
    except ValueError:
        return
    _sane(link)


@settings(max_examples=800, deadline=None)
@given(st.integers(0, len(VALID) - 1), st.integers(1, 255))
def test_single_byte_mutations_of_a_real_link(pos: int, xor: int) -> None:
    data = bytearray(VALID)
    data[pos] ^= xor
    try:
        link = L.decode(bytes(data))
    except ValueError:
        return
    _sane(link)


@settings(max_examples=400, deadline=None)
@given(st.binary(max_size=200))
def test_random_container_bytes(blob: bytes) -> None:
    try:
        f = container.decode(b"NSO\x01\x00" + blob)
    except ValueError:
        return
    assert all(math.isfinite(v) for v in P.flat_values(f.program).tolist())


@pytest.mark.parametrize("bits", [0x7C00, 0xFC00, 0x7E00])  # +inf, -inf, NaN
def test_non_finite_parameters_are_rejected(bits: int) -> None:
    box = bytes([0x08]) + struct.pack("<H", bits) + b"\x00\x00" * 5  # box: 3 dims + 3 position
    with pytest.raises(ValueError, match="non-finite"):
        container.decode_program(box)


def test_oversized_and_implausible_links_are_rejected() -> None:
    with pytest.raises(ValueError, match="larger than"):
        L.decode(VALID + b"\x00" * L.MAX_PAYLOAD)
    big = P.Program(P.Prim("sphere", (100.0,)))
    with pytest.raises(ValueError, match="implausible"):
        L.decode(L.encode(L.Link(big)))
