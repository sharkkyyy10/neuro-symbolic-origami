"""Write each released model's CadQuery program for every part: ``{id}.{method}.py``.

- ``recode``: CAD-Recode v1.5; ``cadrille``: cadrille's RL checkpoint, point-cloud input. Both read
  the same 256 points and decode greedily.
- ``reasoner``: CADReasoner's point-cloud checkpoint: a greedy first program, then two refinements
  from the mismatch between the target and the last program that ran. Of the three programs, the one
  with the smallest Chamfer distance to the *input* shape is kept. (The authors also draw four
  samples per step; this is the cheaper single-sample setting.)

The model classes of the last two come from the authors' repositories (``--repos``), unchanged.
Runs in the CadQuery environment with torch and transformers 4.47.1.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import recode

HERE = Path(__file__).parent
NAMES = {  # repository and the exact revision used
    "cadrille": ("maksimko123/cadrille-rl", "712489b5890a0ce81b18cf441e14b2ed2eadc02a"),
    "reasoner": ("kulibinai/cadreasoner-pc", "f36acf94666fa66bc3a580e12baec255580a986a"),
}
CODE_DIR = {"cadrille": "cadrille", "reasoner": "CADReasoner/pc_cm"}


def seed_of(pid: str) -> int:
    return int.from_bytes(pid.encode()[:4], "little")


def load_qwen_vl(method: str, repos: Path, device: str):
    sys.path.insert(0, str(repos / CODE_DIR[method]))
    from cadrille import Cadrille
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2-VL-2B-Instruct", padding_side="left")
    name, revision = NAMES[method]
    model = Cadrille.from_pretrained(
        name, revision=revision, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    del model.visual  # the image tower is never used with point input
    return model.eval().to(device), tok


def ask(model, tok, clouds: list[np.ndarray], prompts: list[str], new_tokens: int) -> list[str]:
    n = clouds[0].shape[0]
    texts = [
        tok.pad_token * n
        + tok.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": p}]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in prompts
    ]
    x = tok(texts, padding=True, return_tensors="pt").to(model.device)
    k = len(texts)
    with torch.no_grad():
        out = model.generate(
            **x,
            point_clouds=torch.tensor(np.stack(clouds), device=model.device),
            is_pc=torch.ones(k, dtype=torch.bool, device=model.device),
            is_img=torch.zeros(k, dtype=torch.bool, device=model.device),
            max_new_tokens=new_tokens,
            do_sample=False,
        )
    return tok.batch_decode(out[:, x["input_ids"].shape[1] :], skip_special_tokens=True)


def mesh_of(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Run one program in its own process; None when it fails, hangs or is empty."""
    out = path.with_suffix(".mesh.npz")
    try:
        cmd = [sys.executable, str(HERE / "cadcode.py"), str(path), str(out)]
        subprocess.run(cmd, timeout=60, check=True, capture_output=True)
        z = np.load(out)
        return z["v"] / 100.0, z["f"]
    except (subprocess.SubprocessError, OSError):
        return None


def chamfer(a, b) -> float:
    import trimesh
    from scipy.spatial import cKDTree

    p = trimesh.sample.sample_surface(a, 8192, seed=1)[0]
    q = trimesh.sample.sample_surface(b, 8192, seed=1)[0]
    return float((cKDTree(p).query(q)[0] ** 2).mean() + (cKDTree(q).query(p)[0] ** 2).mean())


def reason(model, tok, data: Path, ids: list[str], steps: int = 3) -> None:
    import trimesh
    from pc_utils import make_pc_far

    tmp = data / "reasoner"
    tmp.mkdir(exist_ok=True)
    target = {}
    for i in ids:
        z = np.load(data / f"{i}.npz")
        target[i] = trimesh.Trimesh(z["mesh_v"] * recode.TO_RECODE, z["mesh_f"], process=True)
    pred: dict[str, trimesh.Trimesh | None] = dict.fromkeys(ids)
    code = dict.fromkeys(ids, "import cadquery as cq\n")
    tried: dict[str, list[tuple[float, str]]] = {i: [] for i in ids}
    for step in range(steps):
        clouds = []
        for i in ids:
            np.random.seed(seed_of(i) % 2**31 + step)
            clouds.append(make_pc_far(target[i], pred[i], m_each=128, thresh_percentile=90))
        new = ask(model, tok, clouds, [code[i][:1500] for i in ids], 1500)
        paths = []
        for i, c in zip(ids, new, strict=True):
            paths.append(tmp / f"{i}.{step}.py")
            paths[-1].write_text(c)
        with ThreadPoolExecutor(4) as pool:
            meshes = list(pool.map(mesh_of, paths))
        for i, c, m in zip(ids, new, meshes, strict=True):
            if m is None:
                tried[i].append((float("inf"), c))
                continue
            pred[i], code[i] = trimesh.Trimesh(*m, process=True), c
            tried[i].append((chamfer(target[i], pred[i]), c))
    for i in ids:
        best = min(range(steps), key=lambda k: tried[i][k][0])
        (data / f"{i}.reasoner.py").write_text(tried[i][best][1])
        note = {"chamfer": [t[0] if np.isfinite(t[0]) else None for t in tried[i]], "kept": best}
        (tmp / f"{i}.json").write_text(json.dumps(note))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=["recode", "cadrille", "reasoner"])
    ap.add_argument("data", type=Path)
    ap.add_argument("--repos", type=Path, default=Path.home() / "datasets/baselines")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    sel = json.loads((a.data / "selection.json").read_text())["levels"]
    ids = [i for lv in sel.values() for i in lv["kept"]]
    ids = [i for i in ids if not (a.data / f"{i}.{a.method}.py").exists()][: a.limit]
    if not ids:
        return
    if a.method == "recode":
        model, tok = recode.load()
        model.to(a.device)
    else:
        model, tok = load_qwen_vl(a.method, a.repos, a.device)
    for k in range(0, len(ids), a.batch):
        chunk = ids[k : k + a.batch]
        t = time.time()
        if a.method == "reasoner":
            reason(model, tok, a.data, chunk)
        else:
            clouds = [recode.cloud(np.load(a.data / f"{i}.npz")["surface"], seed_of(i)) for i in chunk]
            if a.method == "recode":
                codes = recode.generate(model, tok, clouds)
            else:
                codes = ask(model, tok, clouds, ["Generate cadquery code"] * len(chunk), 768)
            for i, c in zip(chunk, codes, strict=True):
                (a.data / f"{i}.{a.method}.py").write_text(c)
        print(f"{a.method} {k + len(chunk)}/{len(ids)} {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
