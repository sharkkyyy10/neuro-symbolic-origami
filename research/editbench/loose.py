"""Edits that leave the edited original in more separate pieces than before. Added after the results.

The construction data does not say which sketches sat on which faces, so an edit can detach a feature
that a designer's model would have carried along. This finds those edits and repeats the main
numbers without them.

usage (CadQuery environment, for SciPy): loose.py FIT
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import label

sys.path.insert(0, str(Path(__file__).parent))
import fitgrid
from fitgrid import RES, unpack
from report import boot, by_part, spearman


def pieces(b: np.ndarray, w: np.ndarray) -> int:
    """Connected pieces holding more than 0.1% of the volume (smaller ones are grid noise)."""
    lab, n = label(b.reshape((RES,) * 3), structure=np.ones((3, 3, 3)))
    vol = np.bincount(lab.reshape(-1), weights=w, minlength=n + 1)[1:]
    return int((vol > 1e-3 * vol.sum()).sum())


def one(job: tuple[str, str, list[str]]) -> dict[str, bool]:
    fit, pid, keys = job
    z = np.load(Path(fit) / f"{pid}.npz")
    w = fitgrid.weights(z["edges"])
    base = pieces(unpack(z["occupancy"]), w)
    return {f"{pid}/{k}": pieces(unpack(z[k]), w) > base for k in keys}


def main() -> None:
    fit = Path(sys.argv[1])
    d = json.loads((fit / "report.json").read_text())
    rows = d["rows"]
    keys: dict[str, set[str]] = {}
    for r in rows:
        r["key"] = f"edit_{r['edit']}_{int(r['scale'] * 100)}"
        keys.setdefault(r["id"], set()).add(r["key"])
    with ProcessPoolExecutor(4) as pool:
        parts = pool.map(one, [(str(fit), p, sorted(k)) for p, k in keys.items()], chunksize=4)
        loose = {k: v for x in parts for k, v in x.items()}
    out = {"edits": len(loose), "loose": sum(loose.values()), "methods": {}}
    for m in d["summary"]["methods"]:
        kept = [r for r in rows if r["method"] == m and not loose[f"{r['id']}/{r['key']}"]]
        mean = {k: float(np.mean(v)) for k, v in by_part(kept, "agree").items()}
        iou = {i: json.loads((fit / f"{i}.{m}.json").read_text())["iou"] for i in mean}
        cut = [r["agree"] for r in kept if r["op"] == "Cut" and r["kind"] == "extrude"]
        out["methods"][m] = {
            "agree": boot(by_part(kept, "agree")),
            "spearman": spearman(np.array(list(iou.values())), np.array(list(mean.values()))),
            "cut_depth": [float(np.mean(cut)), len(cut)],
            "high": boot(by_part([r for r in kept if iou[r["id"]] >= 0.9], "agree")),
        }
    (fit / "loose.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
