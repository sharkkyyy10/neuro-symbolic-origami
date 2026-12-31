"""Score stored recoveries and their edits on each part's fitted grid (see ``fitgrid.py``).

The recovered programs and the matching rules of ``ours.py`` and ``recode_edit.py`` are unchanged;
only the grid that measures overlap is. Our programs need the project environment, the models'
code the CadQuery one. Everything runs each part in its own process, with a timeout.

usage: rescore.py field|direct|recode|cadrille|reasoner DATA OUT [--workers N] [--one ID]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import fitgrid
from cadcode import safe

OURS = ("field", "direct")


def our_side(old: dict[str, Any], e: np.ndarray, w: np.ndarray):
    """(recovered occupancy, edit function) for one of our programs."""
    import ours
    import torch

    from nso import program as P

    torch.set_num_threads(2)
    pts = torch.from_numpy(fitgrid.points(e))
    prog = P.from_json(old["program"])

    def occupancy(p: P.Program) -> np.ndarray:
        with torch.no_grad():
            return torch.cat([P.sdf(p, c) for c in pts.split(262_144)]).numpy() < 0

    ours.occupancy = occupancy
    ours.overlap = lambda a, b: fitgrid.iou(a, b, w)

    def edit(rec: dict[str, Any], tool: np.ndarray, s: float):
        new, why = (ours.edit_extrude if rec["kind"] == "extrude" else ours.edit_radius)(prog, rec, tool, s)
        return (None if new is None else lambda: occupancy(new)), why

    return occupancy(prog), edit


def recode_side(code: str, e: np.ndarray, w: np.ndarray):
    """(recovered occupancy, edit function) for a model's CadQuery code."""
    import recode_edit as R

    def occ(shape: Any) -> np.ndarray:
        vs, fs = shape.tessellate(0.02, 0.1)
        if not fs:
            return np.zeros(fitgrid.RES**3, dtype=bool)
        return fitgrid.fill(np.array([[p.x, p.y, p.z] for p in vs]) * R.FRAME, np.array(fs), e)

    R.occ = occ
    R.overlap = lambda a, b: fitgrid.iou(a, b, w)
    if not safe(code):
        raise ValueError("code failed the safety screen")
    rec_occ = occ(R.execute(code, {}, recording=True))
    calls = R.H.calls

    def edit(rec: dict[str, Any], tool: np.ndarray, s: float):
        ov, why = (R.match_extrude if rec["kind"] == "extrude" else R.match_radius)(calls, rec, tool, s)
        return (None if ov is None else lambda: occ(R.execute(code, ov, recording=False))), why

    return rec_occ, edit


def one(method: str, data: Path, out: Path, pid: str) -> None:
    meta = json.loads((out / f"{pid}.json").read_text())
    z = np.load(out / f"{pid}.npz")
    e = z["edges"]
    w = fitgrid.weights(e)
    info: dict[str, Any] = {"id": pid, "variant": method, "ok": True, "iou": 0.0, "edits": []}
    arrays: dict[str, np.ndarray] = {}
    edit = None
    try:
        if method not in OURS:
            code = (data / f"{pid}.{method}.py").read_text()
            info["chars"] = len(code)
            rec_occ, edit = recode_side(code, e, w)
        else:
            old = json.loads((data / f"{pid}.{method}.json").read_text())
            info["bytes"] = old["bytes"]
            if "program" not in old:
                raise ValueError(old["reason"])
            rec_occ, edit = our_side(old, e, w)
        arrays["rec"] = np.packbits(rec_occ)
        info["iou"] = fitgrid.iou(rec_occ, fitgrid.unpack(z["occupancy"]), w)
    except Exception as exc:
        info.update(ok=False, reason=f"{type(exc).__name__}: {exc}"[:300])
        edit = None
    for i, rec in enumerate(meta["edits"]):
        tool = fitgrid.unpack(z[f"tool_{i}"])
        for res in rec["results"]:
            key = f"edit_{i}_{int(res['scale'] * 100)}"
            row: dict[str, Any] = {"edit": i, "kind": rec["kind"], "scale": res["scale"], "key": key}
            info["edits"].append(row)
            if not res["ok"]:
                row["status"] = "original edit failed"
                continue
            apply, why = edit(rec, tool, res["scale"]) if edit else (None, "no valid program")
            row.update(match=why, status="unmatched")
            if apply is not None:
                try:
                    arrays[key] = np.packbits(apply())
                    row["status"] = "edited"
                except Exception as exc:
                    row.update(status="edit failed to rebuild", reason=str(exc)[:200])
    np.savez_compressed(out / f"{pid}.{method}.npz", **arrays)
    (out / f"{pid}.{method}.json").write_text(json.dumps(info, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=[*OURS, "recode", "cadrille", "reasoner"])
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--one")
    a = ap.parse_args()
    if a.one:
        one(a.method, a.data, a.out, a.one)
        return
    sel = json.loads((a.out / "selection.json").read_text())
    ids = [i for lv in sel["levels"].values() for i in lv["kept"]]
    src = f"{a.method}.json" if a.method in OURS else f"{a.method}.py"
    todo = [
        i for i in ids if (a.data / f"{i}.{src}").exists() and not (a.out / f"{i}.{a.method}.json").exists()
    ]

    def spawn(pid: str) -> None:
        cmd = [sys.executable, __file__, a.method, str(a.data), str(a.out), "--one", pid]
        try:
            code = subprocess.run(cmd, timeout=a.timeout, check=False).returncode
            why = f"exit code {code}"
        except subprocess.TimeoutExpired:
            why = "timeout"
        done = (a.out / f"{pid}.{a.method}.json").exists()
        print(f"{pid} {a.method} {'done' if done else 'NOT SCORED: ' + why}", flush=True)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(spawn, todo))


if __name__ == "__main__":
    main()
