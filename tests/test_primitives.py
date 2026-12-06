import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from nso import ops, primitives
from nso import program as P

torch.set_default_dtype(torch.float64)


def ev(prim: P.Prim, pts: list[list[float]]) -> list[float]:
    out = P.sdf(P.Program(prim), torch.tensor(pts, dtype=torch.float64))
    return [float(v) for v in out]


@pytest.mark.parametrize(
    ("prim", "pts", "expected"),
    [
        (P.Prim("sphere", (0.5,)), [[0, 0, 0], [1, 0, 0], [0, 0.5, 0]], [-0.5, 0.5, 0.0]),
        (
            P.Prim("box", (1.0, 0.4, 0.6)),
            [[0, 0, 0], [1, 0, 0], [1, 0.6, 0]],
            [-0.2, 0.5, math.hypot(0.5, 0.4)],
        ),
        (P.Prim("round_box", (1.0, 1.0, 1.0, 0.1)), [[0, 0, 0], [1, 0, 0]], [-0.5, 0.5]),
        (
            P.Prim("cylinder", (0.3, 1.0)),
            [[0, 0, 0], [0.5, 0, 0], [0, 1, 0], [0.6, 0.9, 0]],
            [-0.3, 0.2, 0.5, 0.5],
        ),
        (P.Prim("capsule", (0.2, 1.0)), [[0, 0, 0], [0, 1, 0], [0.5, 0.3, 0]], [-0.2, 0.3, 0.3]),
        (P.Prim("torus", (0.5, 0.1)), [[0.5, 0, 0], [0, 0, 0], [0, 0, 1]], [-0.1, 0.4, 0.4]),
        (
            P.Prim("cone", (0.5, 0.25, 1.0)),
            [[0, -1, 0], [0, 1, 0], [0, 0, 0]],
            [0.5, 0.5, -0.375 / math.hypot(1, 0.25)],
        ),
    ],
)
def test_exact_values(prim: P.Prim, pts: list[list[float]], expected: list[float]) -> None:
    assert ev(prim, pts) == pytest.approx(expected, abs=1e-5)


def test_round_box_corner_is_rounded() -> None:
    d = ev(P.Prim("round_box", (1.0, 1.0, 1.0, 0.2)), [[0.5, 0.5, 0.5]])[0]
    assert d == pytest.approx(math.sqrt(3 * 0.2**2) - 0.2, abs=1e-6)


def test_axis_code_moves_the_main_axis() -> None:
    along_x = P.Prim("cylinder", (0.2, 1.0), axis=0)
    assert ev(along_x, [[0.45, 0, 0], [0, 0.45, 0]]) == pytest.approx([-0.05, 0.25], abs=1e-6)


def test_rotation_matches_axis_code() -> None:
    a = P.Prim("cone", (0.4, 0.1, 0.8), axis=0)
    # local y -> world x: rotate by -90 degrees about z
    b = P.Prim("cone", (0.4, 0.1, 0.8), rot=(0.0, 0.0, -math.pi / 2))
    pts = torch.rand(200, 3, generator=torch.Generator().manual_seed(0)) * 2 - 1
    assert torch.allclose(P.sdf(P.Program(a), pts), P.sdf(P.Program(b), pts), atol=1e-6)


coord = st.floats(-1.5, 1.5, allow_nan=False)
point = st.tuples(coord, coord, coord)
angle = st.floats(-math.pi, math.pi, allow_nan=False)
size = st.floats(0.05, 0.8, allow_nan=False)


@st.composite
def any_prim(draw: st.DrawFn) -> P.Prim:
    kind = draw(st.sampled_from(primitives.KINDS))
    dims = tuple(draw(size) for _ in primitives.DIM_NAMES[kind])
    rot = draw(st.none() | st.tuples(angle, angle, angle))
    return P.Prim(
        kind,
        dims,
        pos=draw(st.tuples(*(st.floats(-0.5, 0.5),) * 3)),
        rot=rot,
        axis=draw(st.sampled_from([0, 1, 2])),
    )


@settings(max_examples=300, deadline=None)
@given(any_prim(), point, point)
def test_primitives_are_1_lipschitz(prim: P.Prim, a: tuple[float, ...], b: tuple[float, ...]) -> None:
    da, db = ev(prim, [list(a), list(b)])
    assert abs(da - db) <= math.dist(a, b) * (1 + 1e-6) + 1e-5


@settings(max_examples=100, deadline=None)
@given(st.floats(-2, 2), st.floats(-2, 2))
def test_smin_reduces_to_min(a: float, b: float) -> None:
    ta, tb = torch.tensor([a]), torch.tensor([b])
    for k in (0.5, 0.1, 1e-2, 1e-4):
        gap = float(torch.minimum(ta, tb) - ops.smin(ta, tb, k))
        assert 0.0 <= gap <= k / 4 + 1e-12
    assert float(ops.smin(ta, tb, 1e-9)) == pytest.approx(min(a, b), abs=1e-8)


def test_hard_ops() -> None:
    a, b = torch.tensor([0.3, -0.2]), torch.tensor([-0.1, 0.4])
    assert ops.apply("union", a, b).tolist() == pytest.approx([-0.1, -0.2])
    assert ops.apply("inter", a, b).tolist() == pytest.approx([0.3, 0.4])
    assert ops.apply("diff", a, b).tolist() == pytest.approx([0.3, -0.2])
