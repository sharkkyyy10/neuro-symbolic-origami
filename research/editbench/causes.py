"""Why edits disagree on parts whose shape was recovered well. Added after the results were seen.

Each edit of a part with shape IoU of at least 0.9 falls in one class:
unmatched; rebuild failed; good (agreement >= 0.5); offset (the right amount of material, within 20%,
but agreement under 0.5, so it changed in a slightly or entirely different place); other.
For offsets it also gives the agreement left after allowing for the error the shape already had:
the edited shapes' new IoU against the IoU before editing.

usage: causes.py FIT
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import fitgrid
from fitgrid import unpack


def one(job: tuple[str, str, list[dict]]) -> list[dict]:
    fit, pid, rows = job
    z = np.load(Path(fit) / f"{pid}.npz")
    w = fitgrid.weights(z["edges"])
    o = unpack(z["occupancy"])
    out = []
    for m in sorted({r["method"] for r in rows}):
        rec = np.load(Path(fit) / f"{pid}.{m}.npz")
        for r in (r for r in rows if r["method"] == m):
            key = f"edit_{r['edit']}_{int(r['scale'] * 100)}"
            ratio = float("nan")
            if r["status"] == "edited":
                a = float(w[unpack(z[key]) ^ o].sum())
                ratio = float(w[unpack(rec[key]) ^ unpack(rec["rec"])].sum()) / a
            if not r["matched"]:
                c = "unmatched"
            elif r["status"] != "edited":
                c = "rebuild failed"
            elif r["agree"] >= 0.5:
                c = "good"
            else:
                c = "offset" if 0.8 <= ratio <= 1.25 else "other"
            out.append({**r, "cause": c, "ratio": ratio})
    return out


def main() -> None:
    fit = sys.argv[1]
    d = json.loads((Path(fit) / "report.json").read_text())
    iou = {}
    for r in d["rows"]:
        k = (r["id"], r["method"])
        if k not in iou:
            iou[k] = json.loads((Path(fit) / f"{r['id']}.{r['method']}.json").read_text())["iou"]
    per = defaultdict(list)
    for r in d["rows"]:
        per[r["id"]].append(r)
    with ProcessPoolExecutor(4) as pool:
        rows = [r for x in pool.map(one, [(fit, p, v) for p, v in per.items()]) for r in x]
    for label, lo in (("all parts", -1.0), ("shape IoU >= 0.9", 0.9)):
        print(label)
        for m in ("recode", "cadrille", "reasoner", "direct"):
            s = [r for r in rows if r["method"] == m and iou[(r["id"], m)] >= lo]
            c = Counter(r["cause"] for r in s)
            print(f"  {m:9} n={len(s):4}", {k: f"{v / len(s):.1%}" for k, v in c.most_common()})
            off = [r for r in s if r["cause"] == "offset"]
            by = Counter(r["scale"] for r in off)
            print(
                "            offsets by size",
                dict(by),
                "median gain",
                np.median([r["gain"] for r in off] or [0]),
            )
    (Path(fit) / "causes.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
