import json
import time
from pathlib import Path

import numpy as np
import pytest

from nso import bench, metrics, shapes
from nso import program as P
from nso.sdf import evaluate_grid, marching_cubes


def test_rasterise_matches_the_reference_at_full_resolution() -> None:
    for prog in (P.Program(P.Prim("sphere", (0.5,))), shapes.mug(0).program):
        assert prog is not None
        fn = shapes.from_program("x", 0, prog).sdf
        ref = evaluate_grid(fn, 128) < 0
        v, f = marching_cubes(evaluate_grid(fn, 128))
        assert metrics.iou(bench.rasterise(v, f), ref) > 0.99


def test_voxel_baseline_is_exact_at_full_resolution() -> None:
    occ = evaluate_grid(lambda p: p.norm(dim=1) - 0.6, 128) < 0
    size, up = bench.voxel_baseline(occ, 128)
    assert np.array_equal(up, occ) and size > 0
    small, _ = bench.voxel_baseline(occ, 16)
    assert small < size


def test_vanished_shape_scores_zero() -> None:
    size, occ = bench.mesh_baseline(lambda p: p.norm(dim=1) - 0.01, 16)
    assert size == 8 and not occ.any()


def test_aggregate_orders_budgets_and_brackets_means() -> None:
    def shape(ious: list[float]) -> dict[str, object]:
        rows = [
            {"method": "ours_program", "level": f"step{i}", "bytes": 10 * (i + 1), "iou": q}
            for i, q in enumerate(ious)
        ]
        rows.append({"method": "baseline:voxel_zstd", "level": "v16", "bytes": 50, "iou": 0.5})
        return {"rows": rows}

    runs = bench.aggregate([shape([0.5, 0.8, 0.9]), shape([0.6, 0.7])], seed=1)
    ours = next(r for r in runs if r["method"] == "ours_program")
    budgets = [p["budget"] for p in ours["points"]]
    assert budgets == sorted(budgets) and len(set(budgets)) == len(budgets)
    assert all(p["ci_low"] <= p["quality"] <= p["ci_high"] for p in ours["points"])
    assert ours["points"][-1]["quality"] == pytest.approx((0.9 + 0.7) / 2)


def test_quick_bench_is_fast_and_valid(tmp_path: Path) -> None:
    cfg = bench.quick_config()
    assert len(cfg.shapes) == 2 and cfg.field.steps < bench.full_config().field.steps
    t0 = time.time()
    doc, details = bench.run(quick=True)
    assert time.time() - t0 < 120
    assert doc["protocol"] == "neuro-symbolic-origami" and doc["budget_unit"] == "bytes"
    methods = {r["method"] for r in doc["runs"]}
    assert {
        "ours_program",
        "ours_program+residual",
        "baseline:voxel_zstd",
        "baseline:mesh_quantized",
        "baseline:neural_fp16",
    } <= methods
    assert len(details["shapes"]) == 2
    out = tmp_path / "mbb.json"
    bench.write(doc, out)
    assert json.loads(out.read_text()) == doc
