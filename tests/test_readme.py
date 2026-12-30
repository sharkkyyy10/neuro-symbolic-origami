"""The README quotes only measured numbers: recompute the key ones from the committed results."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
MBB = json.loads((ROOT / "results" / "mbb.json").read_text())
DETAILS = json.loads((ROOT / "results" / "mbb.details.json").read_text())


def run(method: str) -> list[dict[str, float]]:
    return next(r["points"] for r in MBB["runs"] if r["method"] == method)


def test_headline_row_matches_results() -> None:
    final = run("ours_program")[-1]
    ci = f"{final['ci_low']:.3f} to {final['ci_high']:.3f}"
    assert f"| **{round(final['budget'])}** | **{final['quality']:.3f}** | {ci} |" in README


def test_baseline_rows_match_results() -> None:
    for method in (
        "baseline:neural_fp16",
        "baseline:mesh_quantized",
        "baseline:voxel_zstd",
        "ours_program+residual",
    ):
        last = run(method)[-1]
        ci = f"{last['ci_low']:.3f} to {last['ci_high']:.3f}"
        assert f"{round(last['budget']):,} | {last['quality']:.3f} | {ci} |" in README, method


def test_ratio_and_ranges_match_results() -> None:
    ratio = run("baseline:neural_fp16")[-1]["budget"] / run("ours_program")[-1]["budget"]
    assert f"about **{round(ratio, -1):,.0f} times smaller**" in README
    sizes = [s["nso_bytes"] for s in DETAILS["shapes"]]
    params = [s["params"] for s in DETAILS["shapes"]]
    assert f"{min(sizes)} to {max(sizes)} bytes with {min(params)} to {max(params)} parameters" in README
    worst = min(DETAILS["shapes"], key=lambda s: s["iou_program"])
    assert f"IoU {worst['iou_program']:.3f} with the largest program ({worst['nso_bytes']}" in README
    assert worst["nso_bytes"] == max(sizes)


def test_link_sizes_match_vectors() -> None:
    vectors = json.loads((ROOT / "site" / "public" / "data" / "link-vectors.json").read_text())
    by = {c["name"]: c["bytes"] for c in vectors["cases"]}
    assert f"{by['chair']}-byte payload ({by['signed']} bytes when signed)" in README


def test_physics_numbers_match_vectors() -> None:
    vectors = json.loads((ROOT / "site" / "public" / "data" / "link-vectors.json").read_text())
    by = {c["name"]: c for c in vectors["cases"]}
    ph = by["chair"]["physics"]
    assert (
        f"{ph['mass_kg']:.1f} kg in solid walnut and stands until tilted past {ph['tip_angle_deg']:.1f}°"
        in README
    )
    assert f"(tipping angle {by['tippy']['physics']['tip_angle_deg']:.1f}°)" in README
