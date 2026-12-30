import math

import pytest

from nso import linkcodec as L
from nso import physics
from nso import program as P


@pytest.mark.parametrize(("w", "h", "d"), [(0.4, 1.2, 0.8), (0.9, 0.3, 0.5), (0.33, 1.5, 0.61)])
def test_box_matches_closed_form(w: float, h: float, d: float) -> None:
    r = physics.analyse(P.Program(P.Prim("box", (w, h, d), (0.02, -0.9 + h / 2, -0.03))), 1000, "oak")
    assert r.tip_angle_deg == pytest.approx(math.degrees(math.atan(min(w, d) / h)), abs=0.4)
    assert r.volume_l == pytest.approx(w * h * d * 1000, rel=0.005)
    assert r.mass_kg == pytest.approx(w * h * d * 750, rel=0.005)
    assert r.com_mm[1] == pytest.approx(h * 500, abs=1.0)
    assert r.height_mm == pytest.approx(h * 1000, abs=1.0)
    assert r.footprint_area_cm2 == pytest.approx(w * d * 1e4, rel=0.03)
    assert r.stable


def test_cylinder_and_density_scaling() -> None:
    cyl = P.Program(P.Prim("cylinder", (0.3, 0.8), (0.0, -0.5, 0.0)))
    oak = physics.analyse(cyl, 1000, "oak")
    steel = physics.analyse(cyl, 1000, "powder-coated steel")
    assert oak.tip_angle_deg == pytest.approx(math.degrees(math.atan(0.3 / 0.4)), abs=0.5)
    assert oak.volume_l == pytest.approx(math.pi * 0.09 * 0.8 * 1000, rel=0.005)
    assert steel.mass_kg / oak.mass_kg == pytest.approx(7850 / 750)


def test_scale_is_cubic_for_mass_and_linear_for_lengths() -> None:
    prog = L.chair_link().program
    a, b = physics.analyse(prog, 500, "walnut"), physics.analyse(prog, 1000, "walnut")
    assert b.mass_kg == pytest.approx(8 * a.mass_kg)
    assert b.height_mm == pytest.approx(2 * a.height_mm)
    assert b.tip_angle_deg == pytest.approx(a.tip_angle_deg)


def test_offset_column_tips_and_chair_stands() -> None:
    column = P.Program(
        P.Op(
            "union",
            P.Prim("cylinder", (0.12, 0.1), (0.0, -0.85, 0.0)),
            P.Prim("box", (0.3, 1.2, 0.3), (0.3, -0.2, 0.0)),
        )
    )
    r = physics.analyse(column)
    assert not r.stable and r.tip_angle_deg < 0
    chair = physics.analyse(L.chair_link().program, 500, "walnut")
    assert chair.stable and chair.tip_angle_deg > 8.0
    assert len(chair.footprint_mm) >= 4  # four legs span a polygon


def test_polygon_helpers() -> None:
    import numpy as np

    sq = physics.hull(np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]]))
    assert len(sq) == 4
    assert physics.signed_distance_to_polygon(np.array([0.5, 0.5]), sq) == pytest.approx(0.5)
    assert physics.signed_distance_to_polygon(np.array([2.0, 0.5]), sq) == pytest.approx(-1.0)
    line = physics.hull(np.array([[0, 0], [1, 0]]))
    assert physics.signed_distance_to_polygon(np.array([0.5, 0.0]), line) <= 0  # a line holds nothing up


def test_errors() -> None:
    with pytest.raises(ValueError, match="material"):
        physics.analyse(L.chair_link().program, 500, "granite")
    with pytest.raises(ValueError, match="no volume"):
        physics.analyse(P.Program(P.Prim("sphere", (0.1,), (5.0, 5.0, 5.0))))  # entirely outside the cube


def test_stability_constraint_roundtrips_and_is_validated() -> None:
    link = L.chair_link()
    assert link.min_tip_deg == 8.0
    back = L.decode(L.encode(link))
    assert back.min_tip_deg == 8.0 and L.encode(back) == L.encode(link)
    data = bytearray(L.encode(link))
    i = data.rindex(bytes([2]) + L._f16(8.0))
    data[i + 1 : i + 3] = L._f16(120.0)
    with pytest.raises(ValueError, match="stability"):
        L.decode(bytes(data))


def test_cli_physics(tmp_path: object) -> None:
    import json
    from pathlib import Path

    from typer.testing import CliRunner

    from nso import container
    from nso.cli import app

    f = Path(str(tmp_path)) / "chair.nso"
    f.write_bytes(container.encode(container.NsoFile(L.chair_link().program)))
    r = CliRunner().invoke(app, ["physics", str(f), "--material", "walnut"])
    assert r.exit_code == 0, r.output
    out = json.loads(r.stdout)
    assert out["stable"] is True and out["mass_kg"] > 0
    bad = CliRunner().invoke(app, ["physics", str(f), "--material", "granite"])
    assert bad.exit_code != 0
