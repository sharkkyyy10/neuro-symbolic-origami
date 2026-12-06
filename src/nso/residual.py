"""The correction grid: what the program could not explain.

A ``32^3`` grid over the bounding cube stores int8 offsets ``target - program`` in the shell near the
surface, wherever the error exceeds ``tau``; everything else is zero, so zstd squeezes it well.
Decoding adds the trilinearly interpolated offset to the program's distance.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np
import torch
import zstandard

from nso import program as P
from nso.sdf import BOUND, SDF, Tensor, grid_points

RES = 32
SHELL = 0.12  # only correct within this distance of the target surface


@dataclass(frozen=True)
class Residual:
    res: int
    scale: float  # metres per int8 step
    data: np.ndarray  # (res, res, res) int8

    def nonzero_fraction(self) -> float:
        return float((self.data != 0).mean())

    def to_bytes(self) -> bytes:
        raw = self.data.astype(np.int8).tobytes()
        body = zstandard.ZstdCompressor(level=19).compress(raw)
        return struct.pack("<Be", self.res, self.scale) + body

    @staticmethod
    def from_bytes(blob: bytes) -> Residual:
        res, scale = struct.unpack("<Be", blob[:3])
        raw = zstandard.ZstdDecompressor().decompress(blob[3:], max_output_size=res**3)
        if len(raw) != res**3:
            raise ValueError("residual grid has the wrong size")
        return Residual(res, float(scale), np.frombuffer(raw, dtype=np.int8).reshape(res, res, res).copy())

    def sample(self, p: Tensor) -> Tensor:
        """Trilinear interpolation of the offsets at world points ``(N, 3)`` (zero outside the cube)."""
        grid = torch.from_numpy(self.data.astype(np.float32) * np.float32(self.scale)).to(p.dtype)
        # grid_sample wants (N, C, D, H, W) with coordinates (x -> W, y -> H, z -> D); our array is [x, y, z]
        vol = grid.permute(2, 1, 0)[None, None]
        coords = (p / BOUND)[None, None, None]  # (1, 1, 1, N, 3) in [-1, 1], align_corners=False
        out = torch.nn.functional.grid_sample(
            vol, coords, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        return out.reshape(-1)


def fit_residual(fn: SDF, prog: P.Program, tau: float = 0.01, res: int = RES) -> Residual:
    """Quantise ``fn - prog`` on the grid inside the surface shell where it exceeds ``tau``."""
    pts = grid_points(res).to(torch.float64)
    with torch.no_grad():
        t = fn(pts.float()).double()
        q = P.sdf(prog, pts)
    diff = (t - q).numpy()
    keep = (np.abs(t.numpy()) < SHELL) | (np.abs(q.numpy()) < SHELL)
    diff = np.where(keep & (np.abs(diff) > tau), diff, 0.0)
    peak = float(np.abs(diff).max())
    scale = max(peak / 127.0, 1e-4)
    scale = float(np.float16(scale))
    data = np.clip(np.round(diff / scale), -127, 127).astype(np.int8).reshape(res, res, res)
    return Residual(res, scale, data)


def corrected(prog: P.Program, residual: Residual | None) -> SDF:
    """The decoded distance field: program plus (optional) correction."""

    def fn(p: Tensor) -> Tensor:
        d = P.sdf(prog, p.to(torch.float64))
        if residual is not None:
            d = d + residual.sample(p.to(torch.float64))
        return d.to(p.dtype)

    return fn
