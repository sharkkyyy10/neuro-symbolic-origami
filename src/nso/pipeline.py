"""The encoder end to end: asset samples -> neural field -> program -> optional residual -> .nso."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field as dc_field

import numpy as np
import torch

from nso import container, neural, residual, search
from nso import program as P
from nso.sdf import SDF, Tensor, evaluate_grid, marching_cubes
from nso.shapes import Asset


@dataclass(frozen=True)
class EncodeConfig:
    field: neural.FieldConfig = dc_field(default_factory=neural.FieldConfig)
    search: search.SearchConfig = dc_field(default_factory=search.SearchConfig)
    residual: bool = False
    tau: float = 0.01


@dataclass(frozen=True)
class Encoded:
    file: container.NsoFile
    field: neural.NeuralField
    result: search.SearchResult

    def to_bytes(self, names: bool = False) -> bytes:
        return container.encode(self.file, names=names)


def field_fn(net: neural.NeuralField) -> SDF:
    def fn(p: Tensor) -> Tensor:
        with torch.no_grad():
            out: Tensor = net(p.float())
        return out.to(p.dtype)

    return fn


def encode_asset(
    asset: Asset,
    cfg: EncodeConfig | None = None,
    log: Callable[[str], None] | None = None,
    field: neural.NeuralField | None = None,
) -> Encoded:
    cfg = cfg or EncodeConfig()
    say = log or (lambda _m: None)
    if field is None:
        say(f"training neural field ({cfg.field.steps} steps)")
        field = neural.train(asset, cfg.field)
    say("searching for a program")
    result = search.search(field_fn(field), asset.surface, cfg.search, name=asset.name, log=say)
    prog = container.quantize(result.program)
    res = residual.fit_residual_samples(asset.points, asset.sdf, prog, cfg.tau) if cfg.residual else None
    return Encoded(container.NsoFile(prog, res), field, result)


def decoded_sdf(f: container.NsoFile) -> SDF:
    return residual.corrected(f.program, f.residual)


def mesh(fn: SDF, res: int) -> tuple[np.ndarray, np.ndarray]:
    vol = evaluate_grid(fn, res)
    if np.min(vol) >= 0 or np.max(vol) <= 0:
        raise ValueError("decoded field has no surface inside the bounds")
    return marching_cubes(vol)


def write_ply(verts: np.ndarray, faces: np.ndarray, path: str) -> None:
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\n"
        f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    face_rec = np.empty(len(faces), dtype=[("n", "u1"), ("i", "<i4", (3,))])
    face_rec["n"] = 3
    face_rec["i"] = faces  # already wound outward (tested)
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(verts.astype("<f4").tobytes())
        fh.write(face_rec.tobytes())


def summary(f: container.NsoFile, data: bytes) -> str:
    n_prims = len(P.prims(f.program.root))
    extra = f", residual {f.residual.nonzero_fraction():.1%} non-zero" if f.residual is not None else ""
    return f"{len(data)} bytes, {n_prims} primitives, {P.count_params(f.program)} parameters{extra}"
