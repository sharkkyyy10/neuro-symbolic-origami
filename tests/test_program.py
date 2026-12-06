import math

import numpy as np
import pytest
import torch

from nso import program as P
from nso import shapes
from nso.sdf import grid_points

torch.set_default_dtype(torch.float64)
PTS = torch.rand(2000, 3, generator=torch.Generator().manual_seed(1), dtype=torch.float64) * 2 - 1


def test_mirror_equals_two_copies() -> None:
    leg = P.Prim("cylinder", (0.05, 0.8), (0.4, 0.0, 0.3))
    twin = P.Prim("cylinder", (0.05, 0.8), (-0.4, 0.0, 0.3))
    a = P.sdf(P.Program(P.Mirror(0, leg)), PTS)
    b = P.sdf(P.Program(P.Op("union", leg, twin)), PTS)
    assert torch.allclose(a, b, atol=1e-9)


def test_repeat_equals_rotated_copies_near_instances() -> None:
    n, radius = 5, 0.5
    child = P.Prim("sphere", (0.1,), (radius, 0.0, 0.0))
    rep = P.Program(P.Repeat(1, n, child))
    copies = [
        P.Prim(
            "sphere",
            (0.1,),
            (radius * math.cos(2 * math.pi * i / n), 0.0, radius * math.sin(2 * math.pi * i / n)),
        )
        for i in range(n)
    ]
    ref = P.Program(P.union_all(list(copies)))
    a, b = P.sdf(rep, PTS), P.sdf(ref, PTS)
    near = b < 0.1
    assert near.sum() > 10
    assert torch.allclose(a[near], b[near], atol=1e-9)
    assert torch.all(a >= b - 1e-9)  # folding never overestimates the union's inside


def test_params_roundtrip_and_override() -> None:
    prog = shapes.chair(3).program
    assert prog is not None
    flat = P.flat_values(prog)
    assert len(P.params(prog)) == flat.numel() == P.count_params(prog)
    again = P.with_params(prog, flat)
    assert again == prog
    assert torch.allclose(P.sdf(prog, PTS), P.sdf(prog, PTS, flat))
    bumped = flat.clone()
    names = [p.path for p in P.params(prog)]
    bumped[names.index("chair.seat.width")] += 0.2
    assert not torch.allclose(P.sdf(prog, PTS), P.sdf(prog, PTS, bumped))
    assert torch.allclose(P.sdf(P.with_params(prog, bumped), PTS), P.sdf(prog, PTS, bumped))


def test_params_are_differentiable() -> None:
    prog = shapes.lamp(2).program
    assert prog is not None
    theta = P.flat_values(prog).requires_grad_(True)
    P.sdf(prog, PTS, theta).abs().mean().backward()
    assert theta.grad is not None
    assert torch.isfinite(theta.grad).all()
    assert theta.grad.abs().sum() > 0


def test_param_paths_are_unique_and_named() -> None:
    prog = shapes.chair(0).program
    assert prog is not None
    paths = [p.path for p in P.params(prog)]
    assert len(paths) == len(set(paths))
    assert "chair.leg.height" in paths
    assert "chair.back.rx" in paths
    assert "chair.legs.offset" in paths


def test_json_roundtrip() -> None:
    for cat in shapes.CATEGORIES:
        shape = shapes.make(cat, 5)
        if shape.program is None:
            continue
        again = P.from_json(P.to_json(shape.program))
        assert again == shape.program


@pytest.mark.parametrize("cat", shapes.CATEGORIES)
def test_shapes_are_seeded_bounded_and_solid(cat: str) -> None:
    a, b, c = shapes.make(cat, 1), shapes.make(cat, 1), shapes.make(cat, 2)
    g = grid_points(48).to(torch.float64)
    da, db, dc = a.sdf(g), b.sdf(g), c.sdf(g)
    assert torch.equal(da, db)
    assert not torch.equal(da, dc)
    inside = (da < 0).double().mean()
    assert 0.01 < inside < 0.6
    # nothing touches the boundary of the cube
    shell = (g.abs() > 0.96).any(dim=1)
    assert bool((da[shell] > 0).all())


def test_chair_back_meets_the_seat() -> None:
    prog = shapes.chair(4).program
    assert prog is not None
    back = next(p for p in P.prims(prog.root) if p.name == "back")
    seat = next(p for p in P.prims(prog.root) if p.name == "seat")
    seat_top = seat.pos[1] + seat.dims[1] / 2
    probe = torch.tensor([[0.0, seat_top + 0.02, -seat.dims[2] / 2 + 0.03]])
    assert float(P.sdf(P.Program(back), probe)[0]) < 0


def test_unknown_shape() -> None:
    with pytest.raises(ValueError, match="unknown shape"):
        shapes.make("teapot", 0)


def test_asset_roundtrip(tmp_path: object) -> None:
    from pathlib import Path

    shape = shapes.mug(0)
    asset = shapes.sample_asset(shape, n_surface=2000, n_near=4000, n_uniform=2000)
    out = Path(str(tmp_path)) / "mug.npz"
    shapes.save_asset(asset, out)
    back = shapes.load_asset(out)
    assert back.name == "mug" and back.seed == 0
    assert np.array_equal(back.points, asset.points)
    assert np.array_equal(back.occupancy, asset.occupancy)
    assert P.from_json(back.program_json) == shape.program
    # surface samples sit on the zero level set
    d = shape.sdf(torch.from_numpy(back.surface).double())
    assert float(d.abs().max()) < 2 / 96
