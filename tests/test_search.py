import math

import numpy as np
import pytest
import torch

from nso import program as P
from nso import search, shapes
from nso.sdf import evaluate_grid

torch.set_num_threads(min(8, torch.get_num_threads()))
ChairRun = tuple[shapes.Shape, search.SearchResult, search.SearchConfig]


def run(shape: shapes.Shape, **kw: object) -> search.SearchResult:
    surf = shapes.surface_points(shape.sdf, 20_000, 1)
    return search.search(shape.sdf, surf, search.SearchConfig(**kw), name=shape.name)  # type: ignore[arg-type]


def assert_close(found: P.Prim, truth: P.Prim) -> None:
    assert found.kind == truth.kind and found.axis == truth.axis
    for f, t in zip(found.dims, truth.dims, strict=True):
        assert abs(f - t) / t < 0.02, (found, truth)
    for f, t in zip(found.pos, truth.pos, strict=True):
        assert abs(f - t) < 0.02, (found, truth)  # 1% of the bounding cube's edge


def test_recovers_a_single_box() -> None:
    truth = P.Prim("box", (0.8, 0.5, 0.6), (0.1, -0.1, 0.05))
    res = run(shapes.from_program("box", 0, P.Program(truth)))
    found = P.prims(res.program.root)
    assert len(found) == 1
    assert_close(found[0], truth)


def test_recovers_box_union_cylinder() -> None:
    box = P.Prim("box", (0.9, 0.3, 0.7), (0.0, -0.3, 0.0))
    cyl = P.Prim("cylinder", (0.2, 0.8), (0.1, 0.25, 0.0))
    res = run(shapes.from_program("bc", 0, P.Program(P.Op("union", box, cyl))))
    found = sorted(P.prims(res.program.root), key=lambda p: p.kind)
    assert [p.kind for p in found] == ["box", "cylinder"]
    assert_close(found[0], box)
    assert_close(found[1], cyl)
    assert P.count_params(res.program) == 11


@pytest.fixture(scope="module")
def chair_result() -> ChairRun:
    shape = shapes.chair(0)
    cfg = search.SearchConfig()
    return shape, run(shape), cfg


def test_chair_reaches_iou_within_budget(chair_result: ChairRun) -> None:
    shape, res, cfg = chair_result
    found = evaluate_grid(lambda p: P.sdf(res.program, p.double()), 128) < 0
    ref = evaluate_grid(shape.sdf, 128) < 0
    iou = (found & ref).sum() / (found | ref).sum()
    assert iou >= 0.9
    assert P.count_params(res.program) <= cfg.max_params


def test_symmetry_is_detected_on_a_chair(chair_result: ChairRun) -> None:
    _, res, _ = chair_result
    assert any(isinstance(n, P.Mirror) for n in P.walk(res.program.root))
    assert any(h.startswith("symmetry: mirror") for h in res.history)


def test_mirror_pair_and_ring_detection() -> None:
    a = P.Prim("cylinder", (0.05, 0.6), (0.4, -0.5, 0.3))
    b = P.Prim("cylinder", (0.05, 0.6), (-0.4, -0.5, 0.3))
    m = search.mirror_pair(a, b, 0, 0.03)
    assert isinstance(m, P.Mirror) and m.axis == 0 and abs(m.offset) < 1e-9
    assert search.mirror_pair(a, b, 2, 0.03) is None
    assert search.mirror_pair(a, P.Prim("box", (0.1, 0.6, 0.1), (-0.4, -0.5, 0.3)), 0, 0.03) is None
    n = 5
    spheres: list[P.Node] = [
        P.Prim(
            "sphere", (0.1,), (0.5 * math.cos(2 * math.pi * i / n), 0.2, 0.5 * math.sin(2 * math.pi * i / n))
        )
        for i in range(n)
    ]
    rep = search.ring(spheres, 1, 0.03)
    assert isinstance(rep, P.Repeat) and rep.n == n
    pts = torch.rand(4000, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64) * 2 - 1
    ref = P.sdf(P.Program(P.union_all(spheres)), pts)
    got = P.sdf(P.Program(rep), pts)
    near = ref < 0.05
    assert torch.allclose(got[near], ref[near], atol=1e-6)


def test_symmetry_pass_folds_four_legs() -> None:
    legs = [
        search.Element(P.Prim("box", (0.08, 0.7, 0.08), (sx * 0.5, -0.5, sz * 0.4)), None, "union")
        for sx in (1, -1)
        for sz in (1, -1)
    ]
    steps, notes = search._sym_pass(legs, 0.03)
    assert len(steps) == 1 and len(notes) == 3
    node = steps[0].node
    assert isinstance(node, P.Mirror) and isinstance(node.child, P.Mirror)


def test_circle_fit_recovers_a_handle_ring() -> None:
    t = np.linspace(-1.2, 1.2, 200)
    pts = np.stack([0.3 + 0.22 * np.cos(t), -0.4 + 0.22 * np.sin(t), np.zeros_like(t)], axis=1)
    tor = search.circle_torus(pts, 2, 0.0, 0.05)
    assert tor is not None
    assert tor.dims[0] == pytest.approx(0.22, abs=1e-6)
    assert tor.pos[0] == pytest.approx(0.3, abs=1e-6) and tor.pos[1] == pytest.approx(-0.4, abs=1e-6)


def test_split_parts_separates_a_seat_from_its_legs() -> None:
    m = np.zeros((32, 32, 32), dtype=bool)
    m[4:28, 20:22, 4:28] = True  # seat
    for x in (5, 25):
        for z in (5, 25):
            m[x : x + 2, 2:20, z : z + 2] = True  # legs
    parts = search.split_parts(m, 3)
    assert len(parts) >= 2
    sizes = sorted(int(p.sum()) for p in parts)
    assert sizes[-1] == 24 * 2 * 24


def test_state_roundtrip() -> None:
    steps = [
        search.Element(P.Prim("box", (0.5, 0.5, 0.5)), None, "union"),
        search.Element(P.Prim("sphere", (0.3,), (0.3, 0, 0)), 0.05, "union"),
        search.Element(P.Prim("cylinder", (0.1, 1.0)), None, "diff"),
        search.Element(P.Prim("sphere", (0.2,), (-0.4, 0, 0)), None, "union"),
    ]
    prog = search.State(steps).program()
    again = search.state_from_program(prog)
    assert again.program() == prog


def test_empty_target_is_rejected() -> None:
    def outside(p: torch.Tensor) -> torch.Tensor:
        return torch.ones(p.shape[0], dtype=p.dtype)

    surf = np.zeros((10, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        search.search(outside, surf, search.SearchConfig(max_steps=2))
