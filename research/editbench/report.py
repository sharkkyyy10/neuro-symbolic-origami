"""The benchmark's tables, as fixed in ``PROTOCOL.md``, from the outputs of ``rescore.py``.

usage: report.py FIT [--methods recode,cadrille,reasoner,direct] [--min-overlap 0.3]
       [--max-volume-err X] [--out report.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import fitgrid
from fitgrid import iou, unpack

NULL_EDIT = 0.995
WORSE = -0.002
Rows = list[dict[str, Any]]


def agreement(o: np.ndarray, eo: np.ndarray, r: np.ndarray, er: np.ndarray, w: np.ndarray) -> float:
    """Volume added by both and removed by both, over volume added or removed by either."""
    ao, ro, ar, rr = eo & ~o, o & ~eo, er & ~r, r & ~er
    num = float(w[ao & ar].sum() + w[ro & rr].sum())
    den = float(w[ao | ar].sum() + w[ro | rr].sum())
    return num / den if den else 0.0


def boot(per_part: dict[str, list[float]], seed: int = 7, n: int = 2000) -> list[float]:
    """Mean over all rows with a 95% interval from resampling parts: [mean, low, high]."""
    parts = [v for v in per_part.values() if v]
    if not parts:
        return [float("nan")] * 3
    tot, cnt = np.array([sum(v) for v in parts]), np.array([len(v) for v in parts])
    pick = np.random.default_rng(seed).integers(0, len(parts), (n, len(parts)))
    means = tot[pick].sum(1) / cnt[pick].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(tot.sum() / cnt.sum()), float(lo), float(hi)]


def ranks(x: np.ndarray) -> np.ndarray:
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2)[inv]


def spearman(x: np.ndarray, y: np.ndarray, seed: int = 7) -> list[float]:
    def rho(i: np.ndarray) -> float:
        a, b = ranks(x[i]), ranks(y[i])
        return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0

    g = np.random.default_rng(seed)
    draws = [rho(g.integers(0, len(x), len(x))) for _ in range(2000)]
    return [rho(np.arange(len(x))), *(float(v) for v in np.percentile(draws, [2.5, 97.5]))]


def level(n: int) -> str:
    return "1" if n == 1 else "2-3" if n <= 3 else "4+"


def part(job: tuple[str, str, list[str]]) -> dict[str, Any]:
    """Every scored edit of one part, for every method."""
    fit, pid, methods = job
    data = Path(fit)
    meta = json.loads((data / f"{pid}.json").read_text())
    z = np.load(data / f"{pid}.npz")
    w = fitgrid.weights(z["edges"])
    orig = unpack(z["occupancy"])
    out: dict[str, Any] = {"id": pid, "level": level(meta["n_extrudes"]), "null": 0, "failed": 0}
    out.update(volume_err=meta["grid_volume_err"], shape={}, valid={}, rows=[])
    edits = []
    for i, rec in enumerate(meta["edits"]):
        for res in rec["results"]:
            if not res["ok"]:
                out["failed"] += 1
                continue
            eo = unpack(z[res["key"]])
            same = iou(orig, eo, w)
            if same > NULL_EDIT:
                out["null"] += 1
                continue
            op = rec["operation"].replace("FeatureOperation", "")
            edits.append((i, rec["kind"], op, res["scale"], res["key"], eo, 1 - same))
    for m in methods:
        info = json.loads((data / f"{pid}.{m}.json").read_text())
        rec_npz = np.load(data / f"{pid}.{m}.npz")
        r = unpack(rec_npz["rec"]) if "rec" in rec_npz else np.zeros_like(orig)
        out["shape"][m], out["valid"][m] = float(info["iou"]), bool(info["ok"])
        by_key = {(e["edit"], e["scale"]): e for e in info["edits"]}
        for i, kind, op, scale, key, eo, change in edits:
            e = by_key[(i, scale)]
            noedit = iou(r, eo, w)
            ie, ag = noedit, 0.0
            if e["status"] == "edited":
                er = unpack(rec_npz[key])
                ie, ag = iou(er, eo, w), agreement(orig, eo, r, er, w)
            found = re.search(r"overlap ([\d.]+)", e.get("match", ""))
            row = {"id": pid, "level": out["level"], "edit": i, "kind": kind, "op": op, "scale": scale}
            row.update(method=m, change=change, status=e["status"], agree=ag, iou_edit=ie, gain=ie - noedit)
            row.update(iou_noedit=noedit, overlap=float(found[1]) if found else 0.0)
            row["matched"] = e["status"] in ("edited", "edit failed to rebuild")
            row["broken"] = e["status"] == "edit failed to rebuild" or ie - noedit < WORSE
            out["rows"].append(row)
    return out


def by_part(rows: Rows, key: str) -> dict[str, list[float]]:
    per: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        per[r["id"]].append(float(r[key]))
    return per


def fmt(v: list[float]) -> str:
    return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--methods", default="recode,cadrille,reasoner,direct")
    ap.add_argument("--min-overlap", type=float, default=0.3, help="stricter matching, applied afterwards")
    ap.add_argument("--max-volume-err", type=float, default=float("inf"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    methods = a.methods.split(",")
    sel = json.loads((a.data / "selection.json").read_text())["levels"]
    ids = [i for lv in sel.values() for i in lv["kept"]]
    with ProcessPoolExecutor(a.workers) as pool:
        parts = list(pool.map(part, [(str(a.data), i, methods) for i in ids]))
    parts = [p for p in parts if p["volume_err"] <= a.max_volume_err]
    rows: Rows = [r for p in parts for r in p["rows"]]
    for r in rows:
        if r["kind"] == "extrude" and r["matched"] and r["overlap"] < a.min_overlap:
            r.update(matched=False, broken=False, agree=0.0, gain=0.0, iou_edit=r["iou_noedit"])
    of = {m: [r for r in rows if r["method"] == m] for m in methods}
    out: dict[str, Any] = {
        "parts": len(parts),
        "parts_with_edits": len({r["id"] for r in rows}),
        "edits": len(of[methods[0]]),
        "null_edits": sum(p["null"] for p in parts),
        "failed_originals": sum(p["failed"] for p in parts),
        "methods": {},
        "paired": {},
        "by": {},
    }
    print({k: v for k, v in out.items() if not isinstance(v, dict)})

    print("\n1. method | edit agreement | match rate | broken | gain | shape IoU (median) | valid programs")
    for m in methods:
        shape = {p["id"]: [p["shape"][m]] for p in parts}
        res = {k: boot(by_part(of[m], k)) for k in ("agree", "matched", "broken", "gain")}
        res["shape_iou"] = boot(shape)
        res["shape_median"] = float(np.median([v[0] for v in shape.values()]))
        res["valid"] = sum(p["valid"][m] for p in parts)
        hit = [r for r in of[m] if r["matched"]]
        res["agree_when_matched"] = boot(by_part(hit, "agree"))
        out["methods"][m] = res
        print(
            f"{m:9} {fmt(res['agree'])} | {res['matched'][0]:.1%} | {res['broken'][0]:.1%} | "
            f"{fmt(res['gain'])} | {fmt(res['shape_iou'])} ({res['shape_median']:.3f}) | {res['valid']}"
            f" | when matched {fmt(res['agree_when_matched'])}"
        )
    print("\npaired differences (first minus second): agreement | shape IoU")
    for m1, m2 in combinations(methods, 2):
        d: dict[str, list[float]] = defaultdict(list)
        for x, y in zip(of[m1], of[m2], strict=True):
            assert (x["id"], x["edit"], x["scale"]) == (y["id"], y["edit"], y["scale"])
            d[x["id"]].append(x["agree"] - y["agree"])
        s = boot({p["id"]: [p["shape"][m1] - p["shape"][m2]] for p in parts})
        out["paired"][f"{m1}-{m2}"] = {"agree": boot(d), "shape_iou": s}
        print(f"  {m1} - {m2}: {fmt(boot(d))} | {fmt(s)}")

    print("\n2. does shape IoU predict edit agreement? (one point per part)")
    for m in methods:
        mean = {k: float(np.mean(v)) for k, v in by_part(of[m], "agree").items()}
        shape1 = {p["id"]: p["shape"][m] for p in parts}
        keys = list(mean)
        rho = spearman(np.array([shape1[k] for k in keys]), np.array([mean[k] for k in keys]))
        res = {"spearman": rho}
        line = f"{m:9} Spearman {fmt(rho)}"
        for t in (0.9, 0.95):
            high = [r for r in of[m] if shape1[r["id"]] >= t]
            per = by_part(high, "agree")
            zero = float(np.mean([r["agree"] < 0.5 for r in high])) if high else float("nan")
            res[f"iou>={t}"] = {"parts": len(per), "edits": len(high), "agree": boot(per), "below_half": zero}
            line += f" | IoU>={t}: {fmt(boot(per))}, {zero:.0%} of edits under 0.5 ({len(per)} parts)"
        out["methods"][m]["overlap_vs_edit"] = res
        print(line)

    print("\n3. breakdowns: agreement / match rate (edits)")
    for key in ("level", "kind", "op", "scale"):
        out["by"][key] = {}
        for g in sorted({r[key] for r in rows}, key=str):
            line = f"  {key} {g!s:10}"
            out["by"][key][str(g)] = {}
            for m in methods:
                s_rows = [r for r in of[m] if r[key] == g]
                v = {"agree": boot(by_part(s_rows, "agree")), "n": len(s_rows)}
                v["matched"] = float(np.mean([r["matched"] for r in s_rows]))
                out["by"][key][str(g)][m] = v
                line += f" | {m} {v['agree'][0]:.2f} / {v['matched']:.0%}"
            print(line, f"({len(s_rows)})")
    out["shape_by_level"] = {
        lv: {m: float(np.mean([p["shape"][m] for p in parts if p["level"] == lv])) for m in methods}
        for lv in sorted({p["level"] for p in parts})
    }
    print("\nshape IoU by level:", json.dumps(out["shape_by_level"]))
    if a.out:
        a.out.write_text(json.dumps({"summary": out, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
