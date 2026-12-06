"""A small neural signed distance field: Fourier features and a 4 x 128 MLP, trained on CPU.

The field is the encoder's smooth, queryable view of the asset: program search samples it anywhere.
Its weights stored as float16 are also the ``neural_fp16`` baseline (implicit neural compression in
the style of COIN). The Fourier matrix is regenerated from a seed, so it costs four bytes.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from nso.rng import rng, torch_rng
from nso.sdf import Tensor
from nso.shapes import Asset

TRUNC = 0.3  # distances are learned up to this magnitude; further out only the sign matters


@dataclass(frozen=True)
class FieldConfig:
    width: int = 128
    depth: int = 4
    n_freq: int = 32
    freq_scale: float = 1.5
    steps: int = 3000
    batch: int = 6144
    eik_batch: int = 1536
    lr: float = 2e-3
    eik_weight: float = 0.05
    surface_weight: float = 1.0
    anneal_frac: float = 0.5
    seed: int = 0


class NeuralField(nn.Module):
    def __init__(self, cfg: FieldConfig) -> None:
        super().__init__()
        self.cfg = cfg
        g = rng(cfg.seed + 7919)
        b = g.normal(0.0, cfg.freq_scale, size=(3, cfg.n_freq)).astype(np.float32)
        b = b[:, np.argsort(np.linalg.norm(b, axis=0))]  # low to high frequency, for annealing
        self.register_buffer("B", torch.from_numpy(b))
        self.register_buffer("band", torch.ones(cfg.n_freq))
        layers: list[nn.Module] = []
        in_dim = 3 + 2 * cfg.n_freq
        for _ in range(cfg.depth):
            layers += [nn.Linear(in_dim, cfg.width), nn.SiLU()]
            in_dim = cfg.width
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)
        gen = torch_rng(cfg.seed)
        with torch.no_grad():
            for m in self.net:
                if isinstance(m, nn.Linear):
                    bound = math.sqrt(6.0 / m.in_features)
                    m.weight.uniform_(-bound, bound, generator=gen)
                    m.bias.zero_()
            last = self.net[-1]
            assert isinstance(last, nn.Linear)
            last.weight.mul_(0.1)

    def forward(self, p: Tensor) -> Tensor:
        b: Tensor = self.B  # type: ignore[assignment]
        band: Tensor = self.band  # type: ignore[assignment]
        proj = (p.float() @ b) * (2 * math.pi)
        feats = torch.cat([p.float(), torch.sin(proj) * band, torch.cos(proj) * band], dim=-1)
        out: Tensor = self.net(feats).squeeze(-1)
        return out

    def anneal(self, progress: float) -> None:
        """Coarse-to-fine: open frequency bands one by one over ``progress`` in [0, 1]."""
        alpha = progress * self.cfg.n_freq
        j = torch.arange(self.cfg.n_freq, dtype=torch.float32)
        w = torch.clamp(alpha - j, 0.0, 1.0)
        band: Tensor = self.band  # type: ignore[assignment]
        band.copy_((1 - torch.cos(math.pi * w)) / 2)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())


def truncated_l1(pred: Tensor, target: Tensor) -> Tensor:
    """L1 to the target, except that beyond the truncation only the right side counts.

    Where the clamped target sits at +-TRUNC, any prediction at least that far out on the same side is
    exact; a prediction on the wrong side keeps its full gradient, so spurious regions get removed.
    """
    beyond = target.abs() >= TRUNC - 1e-6
    side = torch.sign(target)
    err = torch.where(beyond, torch.relu(TRUNC - pred * side), (pred - target).abs())
    return err.mean()


def _gradient(field: NeuralField, p: Tensor) -> Tensor:
    p = p.requires_grad_(True)
    d = field(p)
    (g,) = torch.autograd.grad(d.sum(), p, create_graph=True)
    return g


def train(asset: Asset, cfg: FieldConfig | None = None, log_every: int = 0) -> NeuralField:
    """Fit a field to the asset's samples: truncated L1 on distances, zero on surface, eikonal."""
    cfg = cfg or FieldConfig()
    torch.manual_seed(cfg.seed)
    field = NeuralField(cfg)
    gen = torch_rng(cfg.seed + 1)
    pts = torch.from_numpy(asset.points)
    tgt = torch.from_numpy(asset.sdf).clamp(-TRUNC, TRUNC)
    surf = torch.from_numpy(asset.surface)
    opt = torch.optim.Adam(field.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, total_steps=cfg.steps, pct_start=0.05, final_div_factor=200.0
    )
    for step in range(cfg.steps):
        field.anneal(min(1.0, step / max(1, int(cfg.steps * cfg.anneal_frac))))
        idx = torch.randint(0, pts.shape[0], (cfg.batch,), generator=gen)
        sidx = torch.randint(0, surf.shape[0], (cfg.batch // 4,), generator=gen)
        loss = truncated_l1(field(pts[idx]), tgt[idx])
        loss = loss + cfg.surface_weight * field(surf[sidx]).abs().mean()
        if cfg.eik_weight > 0:
            ep = torch.rand(cfg.eik_batch, 3, generator=gen) * 2 - 1
            ep = torch.cat([ep, pts[idx[: cfg.eik_batch]]])
            grad = _gradient(field, ep)
            loss = loss + cfg.eik_weight * ((grad.norm(dim=-1) - 1.0) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if log_every and (step % log_every == 0 or step == cfg.steps - 1):
            print(f"step {step:5d} loss {loss.item():.5f}")
    field.anneal(1.0)
    field.eval()
    return field


# ---------------------------------------------------------------- float16 weight storage


def to_fp16_bytes(field: NeuralField) -> bytes:
    """Serialise the MLP weights as raw float16 (the neural_fp16 payload), plus a 12-byte header."""
    cfg = field.cfg
    header = np.array([cfg.width, cfg.depth, cfg.n_freq, cfg.seed], dtype=np.uint16).tobytes()
    header += np.array([cfg.freq_scale], dtype=np.float32).tobytes()
    flat = torch.cat([p.detach().reshape(-1) for p in field.net.parameters()]).to(torch.float16)
    return header + flat.numpy().tobytes()


def from_fp16_bytes(data: bytes) -> NeuralField:
    width, depth, n_freq, seed = (int(x) for x in np.frombuffer(data[:8], dtype=np.uint16))
    scale = float(np.frombuffer(data[8:12], dtype=np.float32)[0])
    field = NeuralField(FieldConfig(width=width, depth=depth, n_freq=n_freq, freq_scale=scale, seed=seed))
    flat = torch.from_numpy(np.frombuffer(data[12:], dtype=np.float16).astype(np.float32))
    if flat.numel() != field.n_params():
        raise ValueError("weight payload does not match the declared architecture")
    i = 0
    with torch.no_grad():
        for p in field.net.parameters():
            n = p.numel()
            p.copy_(flat[i : i + n].reshape(p.shape))
            i += n
    field.eval()
    return field


def save(field: NeuralField, path: io.BytesIO | str) -> None:
    torch.save({"cfg": field.cfg.__dict__, "state": field.state_dict()}, path)


def load(path: io.BytesIO | str) -> NeuralField:
    blob = torch.load(path, weights_only=True)
    field = NeuralField(FieldConfig(**blob["cfg"]))
    field.load_state_dict(blob["state"])
    field.eval()
    return field
