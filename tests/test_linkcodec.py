from dataclasses import replace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from nso import linkcodec as L
from nso import program as P


def test_six_part_chair_link_is_under_600_bytes() -> None:
    link = L.chair_link()
    assert len(P.prims(link.program.root)) == 6
    data = L.encode(link)
    assert len(data) < 600
    assert len(L.b64url(data)) < 600
    assert len(f"/c#p={L.b64url(data)}") < 1024


def test_roundtrip_all_fields() -> None:
    link = replace(L.chair_link(), price_cents=34900, currency="EUR")
    back = L.decode(L.unb64url(L.b64url(L.encode(link))))
    assert L.encode(back) == L.encode(link)
    assert back.exposed == link.exposed and back.ratios == link.ratios
    assert (back.title, back.price_cents, back.currency, back.materials, back.selected) == (
        link.title,
        link.price_cents,
        link.currency,
        link.materials,
        link.selected,
    )
    assert P.flat_values(back.program).tolist() == P.flat_values(link.program).tolist()


def test_out_of_range_parameter_is_clamped_and_flagged() -> None:
    link = L.chair_link()
    vals = P.flat_values(link.program)
    seat = link.exposed[0]
    vals[seat.index] = 2.0
    bad = replace(link, program=P.with_params(link.program, vals))
    checked = L.enforce(L.decode(L.encode(bad)))
    assert checked.values[seat.index] == seat.hi
    assert any("Seat width" in f for f in checked.flags)
    assert not L.enforce(link).flags


def test_ratio_and_material_constraints() -> None:
    link = L.chair_link()
    r = link.ratios[0]
    vals = P.flat_values(link.program)
    vals[r.a] = vals[r.b] * 1.5
    checked = L.enforce(
        replace(link, program=P.with_params(link.program, vals), selected=7, materials=(0, 1, 7))
    )
    assert checked.values[r.a] == pytest.approx(checked.values[r.b] * r.hi)
    assert checked.selected == 7
    with pytest.raises(ValueError):
        L.encode(replace(link, selected=5))


def test_signature_verifies_and_tampering_fails() -> None:
    key = Ed25519PrivateKey.generate()
    pub = key.public_key().public_bytes_raw()
    signed = L.encode(L.sign(L.chair_link(), key))
    assert L.verify(signed, pub)
    tampered = bytearray(signed)
    tampered[12] ^= 1
    assert not L.verify(bytes(tampered), pub)
    other = Ed25519PrivateKey.generate().public_key().public_bytes_raw()
    assert not L.verify(signed, other)
    assert not L.verify(L.encode(L.chair_link()), pub)  # unsigned


def test_vectors_are_deterministic_and_consistent() -> None:
    v1, v2 = L.vectors(), L.vectors()
    assert v1 == v2
    signed = next(c for c in v1["cases"] if c["name"] == "signed")
    pub = L.unb64url(v1["public_key"])
    assert L.verify(L.unb64url(signed["b64url"]), pub)
    assert not L.verify(L.unb64url(v1["tampered_b64url"]), pub)
    oor = next(c for c in v1["cases"] if c["name"] == "out_of_range")
    assert oor["enforced"]["flags"] == 2  # seat width clamped, which then violates the back/seat ratio


@pytest.mark.parametrize("junk", [b"", b"\x02\x00", b"\x01\x00\x08", L.encode(L.chair_link())[:-1]])
def test_rejects_malformed_links(junk: bytes) -> None:
    with pytest.raises(ValueError):
        L.decode(junk)
