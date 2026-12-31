"""Numbers, tables and figures of the paper, all read from the benchmark's result files.

usage (CadQuery environment, for Pillow): figures.py FIT FIT_BEFORE_FIX PAPER_DIR
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "editbench"))
from fitgrid import unpack
from report import boot, by_part, spearman

NAMES = {
    "recode": "CAD-Recode v1.5",
    "cadrille": "cadrille (RL)",
    "reasoner": "CADReasoner (points)",
    "direct": "Primitive search",
}
WORD = {"recode": "Rec", "cadrille": "Cad", "reasoner": "Rea", "direct": "Pri"}
EXAMPLE = ("146102_93e433ac_0004", 1, 50, "cadrille")  # part, edit, percent, method


def ci(v: list[float], d: int = 2) -> str:
    a, b, c = (f"{x + 0.0:.{d}f}".replace("-", "$-$") for x in v)
    return f"{a} {{\\scriptsize[{b}, {c}]}}"


def grid_slice(fit: Path, out: Path) -> dict[str, float]:
    """One plane through the edited feature: kept, added and removed material, original and model."""
    pid, edit, pct, method = EXAMPLE
    z, rec = np.load(fit / f"{pid}.npz"), np.load(fit / f"{pid}.{method}.npz")
    meta = json.loads((fit / f"{pid}.json").read_text())["edits"][edit]
    e = z["edges"]
    res = e.shape[1] - 1
    shape = (res,) * 3
    key = f"edit_{edit}_{pct}"
    o, eo = unpack(z["occupancy"]).reshape(shape), unpack(z[key]).reshape(shape)
    r = unpack(rec["rec"]).reshape(shape)
    er = unpack(rec[key]).reshape(shape) if key in rec else r
    # cut along the edit direction, through the middle of the material that changes
    along = int(np.argmax(np.abs(meta["normal"])))
    changed = np.argwhere(o ^ eo)
    across = min((a for a in range(3) if a != along), key=lambda a: np.ptp(e[a][changed[:, a]]))
    k = int(np.median(changed[:, across]))
    keep = [a for a in range(3) if a != across]
    solid = np.argwhere(o | eo | r | er)
    lo = [e[a][solid[:, a].min()] for a in keep]
    hi = [e[a][solid[:, a].max() + 1] for a in keep]
    pad = 0.04 * max(h - low for h, low in zip(hi, lo, strict=True))
    n = 900 / max(h - low + 2 * pad for h, low in zip(hi, lo, strict=True))
    ax = [np.arange(low - pad, h + pad, 1 / n) for low, h in zip(lo, hi, strict=True)]
    idx = [np.clip(np.searchsorted(e[a], x) - 1, 0, res - 1) for a, x in zip(keep, ax, strict=True)]
    for name, a, b in (("original", o, eo), ("model", r, er)):
        a, b = (np.take(v, k, axis=across)[np.ix_(*idx)] for v in (a, b))
        img = np.full((*a.shape, 3), 255, np.uint8)
        img[a & b] = (196, 202, 210)
        img[b & ~a] = (0, 114, 178)
        img[a & ~b] = (213, 94, 0)
        if img.shape[0] > img.shape[1]:
            img = img.transpose(1, 0, 2)
        Image.fromarray(img[::-1]).save(out / f"example_{name}.png")
    info = json.loads((fit / f"{pid}.{method}.json").read_text())
    return {"iou": info["iou"]}


def upper_bound(fit: Path, rows: list[dict], shape: dict, mac: dict[str, str]) -> list[str]:
    """Distance edits again, with the best single dimension in place of the rule's (``oracle.py``)."""
    best = {}
    for f in fit.glob("*.oracle.json"):
        for r in json.loads(f.read_text()):
            best[(r["id"], r["method"], r["edit"], r["scale"])] = r["best"]
    dist = [r for r in rows if r["kind"] == "extrude"]
    for r in dist:
        r["best"] = best.get((r["id"], r["method"], r["edit"], r["scale"]), r["agree"])
    table = []
    of = {m: [r for r in dist if r["method"] == m] for m in NAMES}
    for m, name in NAMES.items():
        cut = [r for r in of[m] if r["op"] == "Cut"]
        cells = [ci(boot(by_part(x, k))) for x in (of[m], cut) for k in ("agree", "best")]
        table.append(f"{name} & " + " & ".join(cells) + r" \\")
        mean = {i: float(np.mean(v)) for i, v in by_part(of[m], "best").items()}
        rho = spearman(np.array([shape[(i, m)] for i in mean]), np.array(list(mean.values())))
        high = [r for r in of[m] if shape[(r["id"], m)] >= 0.9]
        w = WORD[m]
        mac[f"{w}BestCut"] = f"{boot(by_part(cut, 'best'))[0]:.2f}"
        mac[f"{w}BestDist"] = f"{boot(by_part(of[m], 'best'))[0]:.2f}"
        mac[f"{w}RuleDist"] = f"{boot(by_part(of[m], 'agree'))[0]:.2f}"
        mac[f"{w}BestRho"] = f"{rho[0]:.2f}"
        mac[f"{w}BestHighBad"] = f"{np.mean([r['best'] < 0.5 for r in high]):.0%}"
        if m != "direct":
            d = defaultdict(list)
            for a, b in zip(of["direct"], of[m], strict=True):
                if a["op"] == "Cut":
                    d[a["id"]].append(a["best"] - b["best"])
            mac[f"{w}CutGap"] = ci(boot(d))
    pid, edit, pct, method = EXAMPLE
    mac["ExampleBest"] = f"{best[(pid, method, edit, pct / 100)]:.2f}"
    return table


def main() -> None:
    fit, before, out = (Path(p) for p in sys.argv[1:4])
    d = json.loads((fit / "report.json").read_text())
    s, rows = d["summary"], d["rows"]
    old = json.loads((before / "report.json").read_text())["summary"]
    strict = json.loads((fit / "report_strict.json").read_text())["summary"]
    solved = json.loads((fit / "report_resolved.json").read_text())["summary"]
    loose = json.loads((fit / "loose.json").read_text())
    causes = json.loads((fit / "causes.json").read_text())
    shape = {}
    for r in rows:
        k = (r["id"], r["method"])
        if k not in shape:
            shape[k] = json.loads((fit / f"{r['id']}.{r['method']}.json").read_text())["iou"]
    mac: dict[str, str] = {
        "Parts": str(s["parts"]),
        "PartsEdited": str(s["parts_with_edits"]),
        "Edits": f"{s['edits']:,}",
        "NullEdits": str(s["null_edits"]),
        "FailedOriginals": str(s["failed_originals"]),
        "ExampleIoU": f"{grid_slice(fit, out)['iou']:.2f}",
        "LooseEdits": str(loose["loose"]),
        "SolvedParts": str(solved["parts"]),
    }
    main_t, break_t, check_t = [], [], []
    for m, name in NAMES.items():
        v, w = s["methods"][m], WORD[m]
        o = v["overlap_vs_edit"]
        main_t.append(
            f"{name} & {ci(v['shape_iou'])} & {v['shape_median']:.2f} & {v['valid']} & {ci(v['agree'])} & "
            f"{v['matched'][0]:.0%} & {ci(v['agree_when_matched'])} & {v['broken'][0]:.0%} \\\\"
        )
        cells = []
        for key, group in (
            ("level", ("1", "2-3", "4+")),
            ("op", ("NewBody", "Join", "Cut")),
            ("kind", ("extrude", "radius")),
        ):
            cells += [f"{s['by'][key][g][m]['agree'][0]:.2f}" for g in group]
        break_t.append(f"{name} & " + " & ".join(cells) + r" \\")
        check_t.append(
            f"{name} & {v['agree'][0]:.2f} & {old['methods'][m]['agree'][0]:.2f} & "
            f"{strict['methods'][m]['agree'][0]:.2f} & {solved['methods'][m]['agree'][0]:.2f} & "
            f"{loose['methods'][m]['agree'][0]:.2f} \\\\"
        )
        mac |= {
            f"{w}IoU": f"{v['shape_iou'][0]:.2f}",
            f"{w}Agree": f"{v['agree'][0]:.2f}",
            f"{w}Match": f"{v['matched'][0]:.0%}",
            f"{w}Rho": ci(o["spearman"]),
            f"{w}RhoVal": f"{o['spearman'][0]:.2f}",
            f"{w}High": ci(o["iou>=0.9"]["agree"]),
            f"{w}HighVal": f"{o['iou>=0.9']['agree'][0]:.2f}",
            f"{w}HighBad": f"{o['iou>=0.9']['below_half']:.0%}",
            f"{w}HighN": str(o["iou>=0.9"]["parts"]),
            f"{w}Top": ci(o["iou>=0.95"]["agree"]),
            f"{w}TopVal": f"{o['iou>=0.95']['agree'][0]:.2f}",
            f"{w}TopBad": f"{o['iou>=0.95']['below_half']:.0%}",
        }
        for kind, tag in (("extrude", "CutDepth"), ("radius", "CutRadius")):
            x = [r for r in rows if r["method"] == m and r["op"] == "Cut" and r["kind"] == kind]
            mac[f"{w}{tag}"] = f"{np.mean([r['agree'] for r in x]):.2f}"
            mac[f"{tag}N"], mac[f"{tag}Parts"] = str(len(x)), str(len({r["id"] for r in x}))
        x = [r for r in causes if r["method"] == m and shape[(r["id"], m)] >= 0.9]
        c = Counter(r["cause"] for r in x)
        for cause, tag in (("unmatched", "Unm"), ("other", "Oth"), ("offset", "Off")):
            mac[f"{w}High{tag}"] = f"{c[cause] / len(x):.0%}"
    for pair, v in s["paired"].items():
        a, b = pair.split("-")
        mac[f"D{WORD[a]}{WORD[b]}Agree"] = ci(v["agree"])
        mac[f"D{WORD[a]}{WORD[b]}IoU"] = ci(v["shape_iou"])
    for g in s["by"]["op"]:
        mac[f"N{g}"] = str(s["by"]["op"][g]["recode"]["n"])
    bound_t = upper_bound(fit, rows, shape, mac)
    tex = lambda t: t.replace("%", r"\%")  # noqa: E731
    lines = [f"\\newcommand{{\\{k}}}{{{tex(v)}}}" for k, v in sorted(mac.items())]
    (out / "numbers.tex").write_text("\n".join(lines) + "\n")
    for name, t in (("main", main_t), ("breakdown", break_t), ("checks", check_t), ("bound", bound_t)):
        (out / f"table_{name}.tex").write_text(tex("\n".join(t)) + "\n")
    for m in NAMES:
        per = defaultdict(list)
        for r in rows:
            if r["method"] == m:
                per[r["id"]].append(r["agree"])
        pts = [f"{shape[(i, m)]:.4f} {np.mean(v):.4f}" for i, v in sorted(per.items())]
        (out / f"scatter_{m}.dat").write_text("iou agree\n" + "\n".join(pts) + "\n")
    print((out / "numbers.tex").read_text())


if __name__ == "__main__":
    main()
