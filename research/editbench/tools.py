"""Each edited feature's own region (its extruded tool body) at the 128^3 scoring grid.

The 64^3 regions that ``build.py`` stores miss small holes and cuts entirely, which would leave
those edits unmatchable for every method. Writes ``{id}.tools.npz`` with ``tool_0``, ``tool_1``, ...
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
from build import OCC_RES, grid_points, inside, tess, tool_body, v3


def one(pid: str, code: str, data: str) -> str:
    out = Path(data) / f"{pid}.tools.npz"
    if out.exists():
        return pid
    design = json.loads(code)
    meta = json.loads((Path(data) / f"{pid}.json").read_text())
    bb = design["properties"]["bounding_box"]
    diag = float(np.linalg.norm(v3(bb["max_point"]) - v3(bb["min_point"])))
    centre, scale = np.array(meta["centre"]), meta["scale"]
    grid = grid_points(OCC_RES)
    arrays = {}
    for i, rec in enumerate(meta["edits"]):
        eid = rec["target"] if rec["kind"] == "extrude" else rec["extrude"]
        v, f = tess(tool_body(design, eid, max(1e-7, 1e-6 * diag)), centre, scale)
        arrays[f"tool_{i}"] = np.packbits(inside(v, f, grid))
    np.savez_compressed(out, **arrays)
    return pid


def main() -> None:
    parquet, data = sys.argv[1], sys.argv[2]
    sel = json.loads((Path(data) / "selection.json").read_text())
    ids = {i for lv in sel["levels"].values() for i in lv["kept"]}
    rows = [r for r in pq.read_table(parquet, columns=["id", "code"]).to_pylist() if r["id"] in ids]
    with ProcessPoolExecutor(6) as pool:
        for pid in pool.map(one, [r["id"] for r in rows], [r["code"] for r in rows], [data] * len(rows)):
            print(pid, file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
