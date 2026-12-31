"""The best any single dimension could do, whatever the matching rule says. Added after the results.

For every distance edit whose agreement is under 0.5, try each dimension of the recovered program
that lies along the edit direction: grow or shrink it by the edit's length, at either end (or at both
for symmetric edits). Keep the best agreement with the edited original. This looks at the answer, so
it is an upper bound for one-number edits, not a score.

usage: oracle.py METHOD DATA FIT [--workers N] [--one ID]   (writes FIT/{id}.{method}.oracle.json)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import fitgrid
import rescore
from report import agreement

Try = tuple[str, Callable[[], np.ndarray]]


def length(rec: dict[str, Any], s: float) -> tuple[float, bool]:
    """How far the edited end moves, and whether both ends do."""
    span = abs(rec["hi"] - rec["lo"])
    if rec["extent_type"] == "SymmetricFeatureExtentType":
        return span / 2 * s, True
    if rec["extent_type"] == "TwoSidesFeatureExtentType":
        return abs(rec["distance"]) * s, False
    return span * s, False


def our_tries(n: np.ndarray, d: float, both: bool) -> Iterator[Try]:
    from dataclasses import replace

    import ours

    prog = STATE["prog"]
    for prim, _ in ours.leaves(prog.root):
        dims = ours.LENGTH_DIMS.get(prim.kind)
        for j in range(3):
            k = dims[j] if dims else None
            axis = ours.axes(prim)[j]
            if k is None or abs(float(axis @ n)) < ours.ALIGN:
                continue
            for g in (d, -d):
                for side in (0.0,) if both else (1.0, -1.0):
                    new = list(prim.dims)
                    new[k] = abs(new[k]) + (2 * g if both else g)
                    if new[k] <= 0:
                        continue
                    pos = np.array(prim.pos) + axis * side * g / 2
                    p = replace(prim, dims=tuple(new), pos=tuple(float(x) for x in pos))
                    edited = ours.P.Program(ours.swap(prog.root, prim, p), prog.name)
                    yield f"{prim.kind} {k} {g:+.4f} {side:+.0f}", lambda e=edited: ours.occupancy(e)


def code_tries(n: np.ndarray, d: float, both: bool) -> Iterator[Try]:
    import recode_edit as R

    code, calls = STATE["code"], STATE["calls"]
    kind = "SymmetricFeatureExtentType" if both else "OneSideFeatureExtentType"
    for i, c in enumerate(calls):
        if "tool" not in c:
            continue
        for j, axis in R.feature_axes(c):
            if abs(float(axis @ n)) < R.ALIGN:
                continue
            for side in (1.0,) if both else (1.0, -1.0):
                for g in (d, -d):
                    # a made-up edit of length 1 whose moving end lies far out on the chosen side
                    far = np.array(c["tool"].Center().toTuple()) * R.FRAME + axis * side * 10
                    rec = {"normal": (axis * side).tolist(), "plane_point": far.tolist(), "lo": 0.0}
                    rec |= {"hi": 2.0 if both else 1.0, "distance": 1.0, "extent_type": kind}
                    ov = R.extrude_override(c, j, axis, rec, g)
                    if ov is not None:
                        yield (
                            f"{c['kind']} {j} {g:+.4f} {side:+.0f}",
                            lambda i=i, ov=ov: R.occ(R.execute(code, {i: ov}, recording=False)),
                        )


STATE: dict[str, Any] = {}


def one(method: str, data: Path, fit: Path, pid: str) -> None:
    meta = json.loads((fit / f"{pid}.json").read_text())
    z = np.load(fit / f"{pid}.npz")
    e = z["edges"]
    w = fitgrid.weights(e)
    if method in rescore.OURS:
        old = json.loads((data / f"{pid}.{method}.json").read_text())
        rec_occ, _ = rescore.our_side(old, e, w)
        import ours

        STATE["prog"], tries = ours.P.from_json(old["program"]), our_tries
    else:
        code = (data / f"{pid}.{method}.py").read_text()
        rec_occ, _ = rescore.recode_side(code, e, w)
        import recode_edit as R

        STATE["code"], STATE["calls"], tries = code, R.H.calls, code_tries
    orig = fitgrid.unpack(z["occupancy"])
    out = []
    for row in STATE["low"]:
        rec = meta["edits"][row["edit"]]
        eo = fitgrid.unpack(z[f"edit_{row['edit']}_{int(row['scale'] * 100)}"])
        d, both = length(rec, row["scale"])
        best, how, n_tries = row["agree"], "rule", 0
        for name, run in tries(np.array(rec["normal"]), d, both):
            n_tries += 1
            try:
                a = agreement(orig, eo, rec_occ, run(), w)
            except Exception:
                continue
            if a > best:
                best, how = a, name
        out.append({**row, "best": best, "how": how, "tries": n_tries})
    (fit / f"{pid}.{method}.oracle.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("data", type=Path)
    ap.add_argument("fit", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--one")
    a = ap.parse_args()
    rows = json.loads((a.fit / "report.json").read_text())["rows"]
    low = [r for r in rows if r["method"] == a.method and r["kind"] == "extrude" and r["agree"] < 0.5]
    if a.one:
        STATE["low"] = [r for r in low if r["id"] == a.one]
        one(a.method, a.data, a.fit, a.one)
        return
    # cut depths first; parts without a valid program have nothing to try
    order = sorted(
        {r["id"] for r in low}, key=lambda i: (not any(r["op"] == "Cut" for r in low if r["id"] == i), i)
    )
    valid = [i for i in order if json.loads((a.fit / f"{i}.{a.method}.json").read_text())["ok"]]
    todo = [i for i in valid if not (a.fit / f"{i}.{a.method}.oracle.json").exists()]

    def spawn(pid: str) -> None:
        cmd = [sys.executable, __file__, a.method, str(a.data), str(a.fit), "--one", pid]
        try:
            code = subprocess.run(cmd, timeout=1500, check=False, capture_output=True, text=True)
            print(
                pid, a.method, "done" if code.returncode == 0 else "FAILED " + code.stderr[-300:], flush=True
            )
        except subprocess.TimeoutExpired:
            print(pid, a.method, "FAILED timeout", flush=True)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(spawn, todo))


if __name__ == "__main__":
    main()
