import json
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from nso import __version__
from nso.bench import bootstrap_ci
from nso.cli import app
from nso.rng import rng, torch_rng


def test_rng_is_deterministic() -> None:
    assert rng(7).random() == rng(7).random()
    assert rng(7).random() != rng(8).random()
    import torch

    assert torch.equal(torch.rand(3, generator=torch_rng(3)), torch.rand(3, generator=torch_rng(3)))


def test_bootstrap_ci_brackets_mean() -> None:
    values = rng(0).normal(0.5, 0.1, size=50)
    lo, hi = bootstrap_ci(values, seed=1)
    assert lo <= values.mean() <= hi
    assert bootstrap_ci(values, seed=1) == (lo, hi)


def test_cli_version() -> None:
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_bench_requires_one_mode(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["bench", "--out", str(tmp_path / "m.json")])
    assert result.exit_code != 0


def test_committed_results_match_site_copy() -> None:
    root = Path(__file__).resolve().parents[1]
    a = json.loads((root / "results" / "mbb.json").read_text())
    b = json.loads((root / "site" / "public" / "data" / "mbb.json").read_text())
    assert a == b
    assert np.isfinite([p["quality"] for r in a["runs"] for p in r["points"]]).all()


def test_cli_shape_writes_asset(tmp_path: Path) -> None:
    from nso.shapes import load_asset

    out = tmp_path / "chair.npz"
    result = CliRunner().invoke(app, ["shape", "chair", "--seed", "3", "--out", str(out)])
    assert result.exit_code == 0, result.output
    asset = load_asset(out)
    assert asset.name == "chair" and asset.seed == 3
    assert asset.points.shape[0] == asset.sdf.shape[0] > 100_000
    bad = CliRunner().invoke(app, ["shape", "teapot", "--out", str(tmp_path / "x.npz")])
    assert bad.exit_code != 0


def test_cli_encode_and_decode(tmp_path: Path) -> None:
    from nso import container
    from nso import program as P

    asset = tmp_path / "box.npz"
    from nso import shapes

    shape = shapes.from_program("box", 0, P.Program(P.Prim("box", (0.8, 0.5, 0.6))))
    shapes.save_asset(shapes.sample_asset(shape, 6000, 12000, 6000), asset)
    nso = tmp_path / "box.nso"
    r = CliRunner().invoke(
        app, ["encode", str(asset), "--out", str(nso), "--steps", "300", "--residual", "on", "--names"]
    )
    assert r.exit_code == 0, r.output
    f = container.decode(nso.read_bytes())
    assert f.residual is not None and f.program.name == "box"
    ply = tmp_path / "box.ply"
    r = CliRunner().invoke(app, ["decode", str(nso), "--out", str(ply), "--res", "48"])
    assert r.exit_code == 0, r.output
    assert ply.read_bytes().startswith(b"ply\n")
    bad = CliRunner().invoke(app, ["encode", str(asset), "--out", str(nso), "--residual", "maybe"])
    assert bad.exit_code != 0
