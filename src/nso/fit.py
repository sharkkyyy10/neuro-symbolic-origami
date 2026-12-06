"""Parameter fitting: gradient descent on the analytic SDF of a program against target samples."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from nso import ops
from nso import program as P
from nso.sdf import Tensor

DELTA = 0.1  # truncation band for fitting: the surface matters, the far field only by its sign
MIN_LEN = 2e-3
OVERFILL = 4.0


@dataclass(frozen=True)
class Target:
    """Sample points and target distances (float64)."""

    points: Tensor
    values: Tensor

    def subset(self, mask: Tensor) -> Target:
        return Target(self.points[mask], self.values[mask])

    @property
    def n(self) -> int:
        return int(self.points.shape[0])


def truncated_l1(pred: Tensor, target: Tensor, delta: float = DELTA) -> Tensor:
    """Per-point error between distances truncated to ``[-delta, delta]`` (bounded by ``2 * delta``).

    Saturating both sides keeps the loss consistent with an empty program (every point at +delta) and
    stops one large primitive from being rewarded merely for reaching far-away material.
    """
    return (pred.clamp(-delta, delta) - target.clamp(-delta, delta)).abs()


def conservative_l1(pred: Tensor, target: Tensor, op: str, overfill: float = OVERFILL) -> Tensor:
    """Truncated L1 that weighs claiming wrong material ``overfill`` times more than leaving a gap.

    For a union, the costly error is the program reading more "inside" than the target (pred < t);
    for a cut it is the reverse. Greedy steps then fit one part well and leave the rest to later steps.
    """
    err = truncated_l1(pred, target)
    t = target.clamp(-DELTA, DELTA)
    bad = pred < t - 1e-4 if op == "union" else pred > t + 1e-4
    return err * torch.where(bad, overfill, 1.0)


def loss_of(pred: Tensor, target: Target) -> float:
    return float(truncated_l1(pred, target.values).mean())


def _project(theta: Tensor, kinds: list[P.ParamKind]) -> None:
    with torch.no_grad():
        for i, k in enumerate(kinds):
            if k == "length":
                theta[i] = theta[i].abs().clamp(min=MIN_LEN)
            elif k == "blend":
                theta[i] = theta[i].abs().clamp(min=1e-4, max=0.5)


def fit_program(
    prog: P.Program,
    target: Target,
    steps: int = 300,
    lr: float = 0.01,
    frozen: Callable[[P.Param], bool] | None = None,
) -> tuple[P.Program, float]:
    """Jointly optimise every parameter of ``prog`` (Adam, cosine decay); returns (program, loss)."""
    plist = P.params(prog)
    if not plist:
        return prog, loss_of(P.sdf(prog, target.points), target)
    kinds = [p.kind for p in plist]
    theta = P.flat_values(prog).clone().requires_grad_(True)
    mask = torch.tensor([0.0 if frozen and frozen(p) else 1.0 for p in plist], dtype=theta.dtype)
    opt = torch.optim.Adam([theta], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.02)
    best = theta.detach().clone()
    best_loss = float("inf")
    for _ in range(steps):
        loss = truncated_l1(P.sdf(prog, target.points, theta), target.values).mean()
        lv = float(loss.detach())
        if lv < best_loss:
            best_loss, best = lv, theta.detach().clone()
        opt.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        if theta.grad is not None:
            theta.grad.mul_(mask)
        opt.step()
        sched.step()
        _project(theta, kinds)
    with torch.no_grad():
        final = loss_of(P.sdf(prog, target.points, theta), target)
    if final < best_loss:
        best_loss, best = final, theta.detach().clone()
    return P.with_params(prog, best), best_loss


# ---------------------------------------------------------------- fitting one new primitive


def node_values(node: P.Node, theta: Tensor | None, pts: Tensor) -> Tensor:
    """Distances of a sub-tree, with its flat parameters optionally replaced by ``theta``."""
    return P.sdf(P.Program(node), pts, theta)


def combine(op: str, acc: Tensor, val: Tensor, k: Tensor | None) -> Tensor:
    if op == "union":
        return ops.union(acc, val, k)
    if op == "diff":
        return ops.difference(acc, val, k)
    return ops.intersection(acc, val, k)


def fit_candidate(
    node: P.Node,
    op: str,
    acc: Tensor,
    target: Target,
    steps: int,
    lr: float = 0.01,
    smooth_k: float | None = None,
    overfill: float = OVERFILL,
    post: Callable[[Tensor], Tensor] | None = None,
) -> tuple[P.Node, float | None, float]:
    """Fit a sub-tree combined with fixed program values ``acc``; returns (node, k, mean loss).

    ``post`` re-applies later steps (fixed) on top, for a candidate inserted before existing cuts.
    """
    sub = P.Program(node)
    plist = P.params(sub)
    kinds = [p.kind for p in plist]
    n = len(plist)
    init = P.flat_values(sub)
    if smooth_k is not None:
        init = torch.cat([init, torch.tensor([smooth_k], dtype=torch.float64)])
        blend: P.ParamKind = "blend"
        kinds.append(blend)
    theta = init.clone().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.05)

    def evaluate(th: Tensor) -> Tensor:
        val = node_values(node, th[:n], target.points)
        k = th[n] if smooth_k is not None else None
        out = combine(op, acc, val, k)
        if post is not None:
            out = post(out)
        return conservative_l1(out, target.values, op, overfill).mean()

    best, best_loss = theta.detach().clone(), float("inf")
    for _ in range(steps):
        loss = evaluate(theta)
        lv = float(loss.detach())
        if lv < best_loss:
            best_loss, best = lv, theta.detach().clone()
        opt.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        sched.step()
        _project(theta, kinds)
    with torch.no_grad():
        final = float(evaluate(theta))
    if final < best_loss:
        best_loss, best = final, theta.detach().clone()
    out = P.with_params(sub, best[:n]).root
    return out, (abs(float(best[n])) if smooth_k is not None else None), best_loss
