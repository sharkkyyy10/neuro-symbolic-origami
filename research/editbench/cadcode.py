"""Screening and running of CadQuery code written by a model.

usage (one program, in its own process): cadcode.py CODE.py OUT.npz
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

FRAME = 0.5 / 100.0  # the models' [-100, 100] output units -> our normalised frame (half side 0.5)

ALLOWED = re.compile(r"^(import cadquery as cq|import math|[\sA-Za-z0-9_.,()\[\]=+\-*/'\"#:<>|]*)$")
BANNED = re.compile(
    r"__|\b(open|exec|eval|compile|os|sys|subprocess|lambda|getattr|setattr|globals|locals|vars|input"
    r"|exporters|importers|while|def|class|with)\b"
)


def safe(code: str) -> bool:
    """The model's code is run only if it is plain CadQuery: no other imports, dunders or builtins."""
    lines = code.splitlines()
    if any("import" in s and s.strip() not in ("import cadquery as cq", "import math") for s in lines):
        return False
    return all(ALLOWED.match(s) for s in lines) and not BANNED.search(code)


def main() -> None:
    import cadquery as cq

    code = Path(sys.argv[1]).read_text()
    if not safe(code):
        raise SystemExit("code failed the safety screen")
    scope: dict = {}
    exec(code, scope)
    r = scope["r"]
    shape = r.val() if isinstance(r, cq.Workplane) else r
    vs, fs = shape.tessellate(0.02, 0.1)
    if not fs:
        raise SystemExit("empty solid")
    np.savez(sys.argv[2], v=np.array([[p.x, p.y, p.z] for p in vs]), f=np.array(fs))


if __name__ == "__main__":
    main()
