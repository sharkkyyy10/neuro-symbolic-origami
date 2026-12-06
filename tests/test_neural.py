import numpy as np
import pytest
import torch

from nso import neural, shapes
from nso import program as P
from nso.sdf import evaluate_grid


@pytest.fixture(scope="module")
def sphere_asset() -> shapes.Asset:
    shape = shapes.from_program("sphere", 0, P.Program(P.Prim("sphere", (0.55,), (0.1, -0.05, 0.0))))
    return shapes.sample_asset(shape, n_surface=8000, n_near=16000, n_uniform=8000)


@pytest.fixture(scope="module")
def field(sphere_asset: shapes.Asset) -> neural.NeuralField:
    cfg = neural.FieldConfig(width=64, n_freq=8, steps=300, lr=1e-2, batch=2048, eik_batch=512, seed=3)
    return neural.train(sphere_asset, cfg)


def test_field_fits_a_sphere(field: neural.NeuralField, sphere_asset: shapes.Asset) -> None:
    occ = evaluate_grid(field, 128) < 0
    iou = (occ & sphere_asset.occupancy).sum() / (occ | sphere_asset.occupancy).sum()
    assert iou > 0.97
    with torch.no_grad():
        surf_err = field(torch.from_numpy(sphere_asset.surface[:2000])).abs().mean().item()
    assert surf_err < 0.01


def test_eikonal_keeps_gradients_near_unit(field: neural.NeuralField, sphere_asset: shapes.Asset) -> None:
    p = torch.from_numpy(sphere_asset.surface[:1000]).requires_grad_(True)
    (g,) = torch.autograd.grad(field(p).sum(), p)
    assert abs(float(g.norm(dim=-1).mean()) - 1.0) < 0.15


def test_training_is_deterministic(sphere_asset: shapes.Asset) -> None:
    cfg = neural.FieldConfig(width=32, steps=30, batch=512, eik_batch=128, seed=5)
    a, b = neural.train(sphere_asset, cfg), neural.train(sphere_asset, cfg)
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(pa, pb)


def test_fp16_payload_roundtrip(field: neural.NeuralField) -> None:
    data = neural.to_fp16_bytes(field)
    assert len(data) == 12 + 2 * field.n_params()
    back = neural.from_fp16_bytes(data)
    pts = torch.rand(500, 3, generator=torch.Generator().manual_seed(0)) * 2 - 1
    with torch.no_grad():
        assert float((field(pts) - back(pts)).abs().max()) < 5e-3
    with pytest.raises(ValueError, match="does not match"):
        neural.from_fp16_bytes(data[:-2])


def test_state_dict_roundtrip(field: neural.NeuralField, tmp_path: object) -> None:
    import io

    buf = io.BytesIO()
    neural.save(field, buf)
    buf.seek(0)
    back = neural.load(buf)
    pts = torch.from_numpy(np.zeros((1, 3), dtype=np.float32))
    with torch.no_grad():
        assert torch.equal(field(pts), back(pts))
