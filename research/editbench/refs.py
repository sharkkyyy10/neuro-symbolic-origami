"""Reference occupancy on each part's fitted grid: the original, its edits and the edited features.

usage: refs.py test.parquet DATA OUT
"""

from __future__ import annotations

import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
import fitgrid
from build import Edit, build, tess, tool_body, v3


def one(pid: str, code: str, data: str, out: str) -> str:
    dst = Path(out) / f"{pid}.npz"
    if dst.exists():
        return f"{pid} kept"
    design = json.loads(code)
    meta = json.loads((Path(data) / f"{pid}.json").read_text())
    bb = design["properties"]["bounding_box"]
    diag = float(np.linalg.norm(v3(bb["max_point"]) - v3(bb["min_point"])))
    centre, scale = np.array(meta["centre"]), meta["scale"]
    meshes = {"occupancy": tess(build(design), centre, scale)}
    for rec in meta["edits"]:
        for res in rec["results"]:
            if res["ok"]:
                shape = build(design, Edit(rec["kind"], rec["target"], res["scale"]))
                meshes[res["key"]] = tess(shape, centre, scale)
    e = fitgrid.edges(
        np.min([v.min(0) for v, _ in meshes.values()], axis=0),
        np.max([v.max(0) for v, _ in meshes.values()], axis=0),
    )
    for i, rec in enumerate(meta["edits"]):
        eid = rec["target"] if rec["kind"] == "extrude" else rec["extrude"]
        meshes[f"tool_{i}"] = tess(tool_body(design, eid, max(1e-7, 1e-6 * diag)), centre, scale)
    occ = {k: fitgrid.fill(v, f, e) for k, (v, f) in meshes.items()}
    true = design["properties"]["volume"] * scale**3
    meta["grid_volume_err"] = abs(float(fitgrid.weights(e)[occ["occupancy"]].sum()) / true - 1.0)
    np.savez_compressed(dst, edges=e, **{k: np.packbits(o) for k, o in occ.items()})
    (Path(out) / f"{pid}.json").write_text(json.dumps(meta, indent=1))
    return f"{pid} volume error {meta['grid_volume_err']:.4f}"


def main() -> None:
    parquet, data, out = sys.argv[1:4]
    Path(out).mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(data) / "selection.json", out)
    sel = json.loads((Path(data) / "selection.json").read_text())
    ids = {i for lv in sel["levels"].values() for i in lv["kept"]}
    rows = [r for r in pq.read_table(parquet, columns=["id", "code"]).to_pylist() if r["id"] in ids]
    n = len(rows)
    with ProcessPoolExecutor(5) as pool:
        for msg in pool.map(one, [r["id"] for r in rows], [r["code"] for r in rows], [data] * n, [out] * n):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
