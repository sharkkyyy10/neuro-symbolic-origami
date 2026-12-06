import contextlib

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from nso import container, metrics, residual, shapes
from nso import program as P

PTS = torch.rand(3000, 3, generator=torch.Generator().manual_seed(2), dtype=torch.float64) * 2 - 1


@pytest.mark.parametrize("cat", [c for c in shapes.CATEGORIES if c != "blob"])
def test_roundtrip_is_exact_after_quantisation(cat: str) -> None:
    prog = shapes.make(cat, 4).program
    assert prog is not None
    data = container.encode(container.NsoFile(prog))
    back = container.decode(data)
    q = container.quantize(prog)
    assert container.encode(container.NsoFile(back.program)) == data
    assert torch.allclose(P.sdf(back.program, PTS), P.sdf(q, PTS))
    # float16 storage moves the surface by well under a voxel at 128^3
    assert float((P.sdf(back.program, PTS) - P.sdf(prog, PTS)).abs().max()) < 2e-3


def test_names_are_optional_and_preserved() -> None:
    prog = P.auto_name(shapes.chair(1).program)  # type: ignore[arg-type]
    bare = container.encode(container.NsoFile(prog))
    named = container.encode(container.NsoFile(prog), names=True)
    assert len(named) > len(bare)
    back = container.decode(named).program
    assert back.name == "chair"
    assert [n.name for n in P.walk(back.root)] == [n.name for n in P.walk(prog.root)]
    assert container.decode(bare).program.name == "shape"


def test_six_part_chair_is_tiny() -> None:
    prog = shapes.chair(3).program
    assert prog is not None
    assert len(container.encode(container.NsoFile(prog))) < 120


def test_rejects_garbage() -> None:
    prog = shapes.mug(0).program
    assert prog is not None
    data = container.encode(container.NsoFile(prog))
    for bad in (b"", b"XYZ\x01\x00\x00\x00", data[:-3], data + b"\x00", data[:3] + b"\x09" + data[4:]):
        with pytest.raises(ValueError):
            container.decode(bad)


@settings(max_examples=200, deadline=None)
@given(st.binary(max_size=64))
def test_decoder_never_crashes_on_random_bytes(blob: bytes) -> None:
    with contextlib.suppress(ValueError):
        container.decode(b"NSO\x01" + blob)


def test_residual_roundtrip_and_correction() -> None:
    shape = shapes.mug(2)
    assert shape.program is not None
    rough = P.Program(P.Prim("cylinder", (0.45, 1.0), (-0.15, -0.4, 0.0)), "rough")
    res = residual.fit_residual(shape.sdf, rough, tau=0.005)
    assert 0 < res.nonzero_fraction() < 0.5
    back = residual.Residual.from_bytes(res.to_bytes())
    assert back.res == res.res and np.array_equal(back.data, res.data)
    ref = metrics.occupancy(shape.sdf, 64)
    plain = metrics.iou(metrics.occupancy(residual.corrected(rough, None), 64), ref)
    fixed = metrics.iou(metrics.occupancy(residual.corrected(rough, back), 64), ref)
    assert fixed > plain + 0.05
    f = container.NsoFile(rough, back)
    again = container.decode(container.encode(f))
    assert again.residual is not None and np.array_equal(again.residual.data, res.data)


def test_residual_sample_matches_grid_values() -> None:
    data = np.zeros((32, 32, 32), dtype=np.int8)
    data[10, 20, 5] = 100
    r = residual.Residual(32, 0.01, data)
    centre = torch.tensor(
        [[(10.5 / 32) * 2 - 1, (20.5 / 32) * 2 - 1, (5.5 / 32) * 2 - 1]], dtype=torch.float64
    )
    assert float(r.sample(centre)[0]) == pytest.approx(1.0, rel=1e-3)
    assert float(r.sample(torch.tensor([[0.9, 0.9, 0.9]], dtype=torch.float64))[0]) == 0.0


def test_metrics_basics() -> None:
    a = np.zeros((8, 8, 8), dtype=bool)
    a[:4] = True
    b = np.zeros_like(a)
    b[2:6] = True
    assert metrics.iou(a, a) == 1.0
    assert metrics.iou(a, b) == pytest.approx(1 / 3)
    pts = np.random.default_rng(0).random((100, 3))
    assert metrics.chamfer(pts, pts) == 0.0
    assert metrics.chamfer(pts, pts + np.array([0.1, 0.0, 0.0])) == pytest.approx(0.1, abs=0.03)
    s1 = shapes.from_program("s", 0, P.Program(P.Prim("sphere", (0.5,))))
    s2 = shapes.from_program("s", 0, P.Program(P.Prim("sphere", (0.55,))))
    assert metrics.chamfer_fields(s1.sdf, s2.sdf, res=64, count=5000) == pytest.approx(0.05, abs=0.01)


def test_ply_is_wound_outward(tmp_path: object) -> None:
    from pathlib import Path

    from nso import pipeline

    sphere = shapes.from_program("s", 0, P.Program(P.Prim("sphere", (0.5,))))
    verts, faces = pipeline.mesh(sphere.sdf, 64)
    out = Path(str(tmp_path)) / "s.ply"
    pipeline.write_ply(verts, faces, str(out))
    raw = out.read_bytes()
    body = raw[raw.index(b"end_header\n") + 11 :]
    v = np.frombuffer(body[: 12 * len(verts)], dtype="<f4").reshape(-1, 3).astype(np.float64)
    rec = np.frombuffer(body[12 * len(verts) :], dtype=[("n", "u1"), ("i", "<i4", (3,))])
    assert (rec["n"] == 3).all() and len(rec) == len(faces)
    t = v[rec["i"]]
    volume = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6
    assert volume == pytest.approx(4 / 3 * np.pi * 0.125, rel=0.02)


def test_sample_residual_corrects_toward_the_data() -> None:
    shape = shapes.mug(1)
    assert shape.program is not None
    asset = shapes.sample_asset(shape, n_surface=20_000, n_near=60_000, n_uniform=20_000)
    flat = P.flat_values(shape.program)
    rough = P.with_params(shape.program, flat * 1.04)  # every size and position 4% off
    res = residual.fit_residual_samples(asset.points, asset.sdf, rough, tau=0.005)
    ref = metrics.occupancy(shape.sdf, 96)
    plain = metrics.iou(metrics.occupancy(residual.corrected(rough, None), 96), ref)
    fixed = metrics.iou(metrics.occupancy(residual.corrected(rough, res), 96), ref)
    assert fixed > plain + 0.03
    exact = residual.fit_residual_samples(asset.points, asset.sdf, shape.program, tau=0.005)
    assert exact.nonzero_fraction() == 0.0
