"""The pilot's numbers and its go/stop verdict, from the stage-2 outputs of every method.

Every method is scored on the same edits: those whose original rebuilt and actually changed the
part (IoU(original, edited original) <= 0.995). Overlaps are volumes on each part's fitted grid.
For each edit and method:

- ``iou_edit``: IoU(edited recovered, edited original); an unmatched edit leaves the recovered
  shape as it was, so it scores ``iou_noedit``.
- ``gain = iou_edit - iou_noedit``: what the edit bought over doing nothing.
- ``agree``: did the method add and remove the same material as the original? (Sum of added and
  removed overlaps over their unions; 0 when unmatched.)
- broken: matched, but the edit made the shape worse than not editing (gain < -0.002) or failed.

Means carry a 95% bootstrap interval over parts (seeded); method differences are paired by part.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import fitgrid
from fitgrid import iou
from fitgrid import unpack as bits

NULL_EDIT = 0.995
WORSE = -0.002


def agreement(o: np.ndarray, eo: np.ndarray, r: np.ndarray, er: np.ndarray, w: np.ndarray) -> float:
    ao, ro, ar, rr = eo & ~o, o & ~eo, er & ~r, r & ~er
    num = float(w[ao & ar].sum() + w[ro & rr].sum())
    den = float(w[ao | ar].sum() + w[ro | rr].sum())
    return num / den if den else 0.0


def boot(per_part: dict[str, list[float]], seed: int = 7, n: int = 2000) -> tuple[float, float, float]:
    """Mean over all rows, with a 95% interval from resampling parts."""
    parts = [v for v in per_part.values() if v]
    if not parts:
        return float("nan"), float("nan"), float("nan")
    flat = np.concatenate([np.array(v) for v in parts])
    g = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        pick = g.integers(0, len(parts), len(parts))
        means.append(np.concatenate([np.array(parts[i]) for i in pick]).mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(flat.mean()), float(lo), float(hi)


def level(n: int) -> str:
    return "1" if n == 1 else "2-3" if n <= 3 else "4+"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--methods", default="field,direct,recode")
    ap.add_argument("--out")
    ap.add_argument(
        "--max-volume-err", type=float, default=float("inf"), help="drop parts the grid cannot resolve"
    )
    a = ap.parse_args()
    data = Path(a.data)
    methods = a.methods.split(",")
    sel = json.loads((data / "selection.json").read_text())
    ids = [i for lv in sel["levels"].values() for i in lv["kept"]]
    shape: dict[str, dict[str, float]] = defaultdict(dict)
    size: dict[str, dict[str, int]] = defaultdict(dict)
    rows: list[dict[str, Any]] = []
    missing: dict[str, list[str]] = defaultdict(list)
    unresolved: list[str] = []
    null_edits = failed_originals = 0
    for pid in ids:
        meta = json.loads((data / f"{pid}.json").read_text())
        if meta["grid_volume_err"] > a.max_volume_err:
            unresolved.append(pid)
            continue
        z = np.load(data / f"{pid}.npz")
        orig = bits(z["occupancy"])
        w = fitgrid.weights(z["edges"])
        lv = level(meta["n_extrudes"])
        infos = {}
        for m in methods:
            f = data / f"{pid}.{m}.json"
            if not f.exists():
                missing[m].append(pid)
                continue
            infos[m] = json.loads(f.read_text())
            shape[m][pid] = float(infos[m]["iou"]) if infos[m].get("ok", True) else 0.0
            size[m][pid] = int(infos[m].get("bytes", infos[m].get("chars", 0)))
        recs = {m: np.load(data / f"{pid}.{m}.npz") for m in infos if (data / f"{pid}.{m}.npz").exists()}
        for i, rec in enumerate(meta["edits"]):
            for res in rec["results"]:
                if not res["ok"]:
                    failed_originals += 1
                    continue
                eo = bits(z[res["key"]])
                if iou(orig, eo, w) > NULL_EDIT:
                    null_edits += 1
                    continue
                base = {
                    "id": pid,
                    "level": lv,
                    "edit": i,
                    "kind": rec["kind"],
                    "op": rec["operation"].replace("FeatureOperation", ""),
                    "scale": res["scale"],
                    "change": 1 - iou(orig, eo, w),
                }
                for m, info in infos.items():
                    erow = next(
                        (e for e in info["edits"] if e["edit"] == i and e["scale"] == res["scale"]), None
                    )
                    status = erow["status"] if erow else "unmatched"
                    r = bits(recs[m]["rec"]) if m in recs and "rec" in recs[m] else np.zeros_like(orig)
                    noedit = iou(r, eo, w)
                    if status == "edited":
                        er = bits(recs[m][res["key"]])
                        ie, ag = iou(er, eo, w), agreement(orig, eo, r, er, w)
                    else:
                        ie, ag = noedit, 0.0
                    rows.append(
                        {
                            **base,
                            "method": m,
                            "status": status,
                            "iou_edit": ie,
                            "iou_noedit": noedit,
                            "gain": ie - noedit,
                            "agree": ag,
                            "matched": status in ("edited", "edit failed to rebuild"),
                            "broken": status == "edit failed to rebuild"
                            or (status == "edited" and ie - noedit < WORSE),
                        }
                    )

    out: dict[str, Any] = {
        "parts": len(ids) - len(unresolved),
        "unresolved": unresolved,
        "edits_scored": len({(r["id"], r["edit"], r["scale"]) for r in rows}),
        "null_edits_dropped": null_edits,
        "original_edits_failed": failed_originals,
        "missing": dict(missing),
        "methods": {},
    }
    print(
        f"parts {out['parts']}; edits scored {out['edits_scored']}; null edits dropped {null_edits}; "
        f"original edits that failed to rebuild {failed_originals}"
    )
    for m in methods:
        if m in missing:
            print(f"  {m}: missing {len(missing[m])} parts")
    print()
    print(
        f"{'method':8} {'IoU':>22} {'median':>7} {'size':>7} | {'matched':>7} {'broken':>7} "
        f"{'gain':>24} {'agree':>7} {'IoU after edit':>15}"
    )
    for m in methods:
        mr = [r for r in rows if r["method"] == m]
        if not shape[m]:
            continue
        s_mean, s_lo, s_hi = boot({k: [v] for k, v in shape[m].items()})
        per = defaultdict(list)
        for r in mr:
            per[r["id"]].append(r["gain"])
        g_mean, g_lo, g_hi = boot(per)
        res = {
            "shape_iou": [s_mean, s_lo, s_hi],
            "shape_iou_median": float(np.median(list(shape[m].values()))),
            "size_median": float(np.median(list(size[m].values()))),
            "matched": float(np.mean([r["matched"] for r in mr])) if mr else 0.0,
            "broken": float(np.mean([r["broken"] for r in mr])) if mr else 0.0,
            "gain": [g_mean, g_lo, g_hi],
            "agree": float(np.mean([r["agree"] for r in mr])) if mr else 0.0,
            "iou_edit": float(np.mean([r["iou_edit"] for r in mr])) if mr else 0.0,
        }
        out["methods"][m] = res
        print(
            f"{m:8} {s_mean:6.3f} [{s_lo:.3f}, {s_hi:.3f}] {res['shape_iou_median']:7.3f} "
            f"{res['size_median']:7.0f} | {res['matched']:7.1%} {res['broken']:7.1%} "
            f"{g_mean:+.3f} [{g_lo:+.3f}, {g_hi:+.3f}] {res['agree']:7.3f} {res['iou_edit']:15.3f}"
        )
    print("\nsize: our .nso bytes; CAD-Recode code characters (uncompressed)")

    def table(key: str, label: str) -> None:
        print(f"\nby {label}: matched / broken / mean gain / agree (n)")
        groups = sorted({r[key] for r in rows}, key=str)
        out.setdefault("by", {})[key] = {}
        for gname in groups:
            line = f"  {gname!s:12}"
            out["by"][key][str(gname)] = {}
            for m in methods:
                mr = [r for r in rows if r["method"] == m and r[key] == gname]
                if not mr:
                    continue
                vals = {
                    "matched": float(np.mean([r["matched"] for r in mr])),
                    "broken": float(np.mean([r["broken"] for r in mr])),
                    "gain": float(np.mean([r["gain"] for r in mr])),
                    "agree": float(np.mean([r["agree"] for r in mr])),
                    "n": len(mr),
                }
                out["by"][key][str(gname)][m] = vals
                line += (
                    f" | {m} {vals['matched']:4.0%} {vals['broken']:4.0%} "
                    f"{vals['gain']:+.3f} {vals['agree']:.2f} ({vals['n']})"
                )
            print(line)

    table("scale", "edit size")
    table("kind", "edit kind")
    table("op", "feature operation")
    table("level", "difficulty (extrudes)")

    print("\nshape IoU by difficulty:")
    for lv in ("1", "2-3", "4+"):
        line = f"  {lv:4}"
        for m in methods:
            v = [
                shape[m][p]
                for p in shape[m]
                if level(json.loads((data / f"{p}.json").read_text())["n_extrudes"]) == lv
            ]
            if v:
                line += f" | {m} {np.mean(v):.3f} (n={len(v)})"
        print(line)

    # paired differences in gain, by part
    def paired(m1: str, m2: str) -> tuple[float, float, float] | None:
        per: dict[str, list[float]] = defaultdict(list)
        by_key = {(r["id"], r["edit"], r["scale"], r["method"]): r for r in rows}
        for (pid, e, s, m), r in by_key.items():
            if m == m1 and (pid, e, s, m2) in by_key:
                per[pid].append(r["gain"] - by_key[(pid, e, s, m2)]["gain"])
        return boot(per) if per else None

    print("\npaired difference in gain (first minus second), 95% interval over parts:")
    out["paired_gain"] = {}
    for m1, m2 in (("field", "recode"), ("direct", "recode"), ("direct", "field")):
        if m1 in out["methods"] and m2 in out["methods"]:
            d = paired(m1, m2)
            if d:
                out["paired_gain"][f"{m1}-{m2}"] = list(d)
                print(f"  {m1} - {m2}: {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]")

    # the gate: stop if mean overlap < 0.8 AND no edit advantage over the best open method
    ours = [m for m in ("field", "direct") if m in out["methods"]]
    if ours and "recode" in out["methods"]:
        best = max(ours, key=lambda m: out["methods"][m]["shape_iou"][0])
        low = out["methods"][best]["shape_iou"][0] < 0.8
        d = out["paired_gain"].get(f"{best}-recode")
        advantage = bool(d and d[1] > 0)
        verdict = "STOP" if (low and not advantage) else "GO"
        out["gate"] = {
            "ours": best,
            "shape_iou_below_0.8": low,
            "edit_advantage_over_recode": advantage,
            "verdict": verdict,
        }
        print(
            f"\ngate: ours={best}, mean IoU below 0.8: {low}; edit advantage over CAD-Recode "
            f"(paired gain interval above 0): {advantage} -> {verdict}"
        )
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": out, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
