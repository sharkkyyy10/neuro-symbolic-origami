"""Program search: greedy residual fitting with an MDL stop, then pruning and a symmetry pass.

The search builds a program as an ordered chain of steps, ``((e0 op1 e1) op2 e2) ...``, where each
op is a (possibly smooth) union or a difference. Each step finds the region where the target and
the program disagree most (missing or excess material), proposes primitives of every kind
initialised from that region's extent and principal axes, fits each by gradient descent on its
analytic SDF, and keeps the best one if its loss reduction beats a minimum-description-length
penalty per parameter. Candidates are fitted and scored with a loss that punishes claiming wrong
material more than leaving a gap, so a step explains one part well instead of everything roughly.
Pruning, rotation snapping and a symmetry pass (mirrored pairs to ``Mirror``, rings to
``Repeat``) follow, each kept only when it pays under the same MDL rule.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from nso import fit, primitives
from nso import program as P
from nso.fit import Target
from nso.rng import rng
from nso.sdf import SDF, Tensor, grid_points, rotation_matrix

Log = Callable[[str], None]


@dataclass(frozen=True)
class SearchConfig:
    n_points: int = 24_000
    grid_res: int = 64
    max_params: int = 96
    max_steps: int = 24
    overfill: float = 2.0  # weight of claiming wrong material while choosing a step
    mdl: float = 4e-5  # loss reduction a parameter must buy (mean truncated-L1 units)
    min_region: int = 3  # voxels
    regions_per_step: int = 6
    screen_keep: int = 8
    cand_steps: int = 120
    refine_every_steps: int = 60
    prune_steps: int = 80
    final_steps: int = 500
    kinds: tuple[str, ...] = primitives.KINDS
    symmetry: bool = True
    seed: int = 0


@dataclass
class Element:
    node: P.Node
    k: float | None = None  # smooth radius; None for a hard boolean
    op: str = "union"  # how the element joins everything before it ("union" or "diff")


@dataclass
class State:
    """An ordered list of steps: ``((e0 op1 e1) op2 e2) ...``, exactly the order they were scored in."""

    steps: list[Element] = field(default_factory=list)

    def program(self, name: str = "shape") -> P.Program:
        if not self.steps:
            raise ValueError("empty program")
        acc = self.steps[0].node
        for e in self.steps[1:]:
            acc = P.Op(e.op, acc, e.node, e.k)
        return P.Program(acc, name)

    def copy(self) -> State:
        return State(list(self.steps))


def state_from_program(prog: P.Program) -> State:
    """Inverse of :meth:`State.program` for left-deep union/diff chains."""
    steps: list[Element] = []
    node = prog.root
    while isinstance(node, P.Op) and node.kind in ("union", "diff"):
        steps.insert(0, Element(node.b, node.k, node.kind))
        node = node.a
    steps.insert(0, Element(node, None, "union"))
    return State(steps)


def _normalise(state: State) -> State:
    """The first step must be a plain add."""
    if state.steps and (state.steps[0].op != "union" or state.steps[0].k is not None):
        first = state.steps[0]
        if first.op == "diff":
            return State(state.steps[1:]) if len(state.steps) > 1 else state
        state = State([Element(first.node, None, "union"), *state.steps[1:]])
    return state


# ---------------------------------------------------------------- sampling


def make_target(fn: SDF, surface: np.ndarray, cfg: SearchConfig) -> Target:
    """Sample points around the surface and uniformly, and evaluate the target there (float64)."""
    g = rng(cfg.seed + 101)
    n = cfg.n_points
    n_tight, n_loose = int(n * 0.3), int(n * 0.3)
    n_uni = n - n_tight - n_loose
    src = surface[g.integers(0, len(surface), size=n_tight + n_loose)]
    sig = np.concatenate([np.full(n_tight, 0.006), np.full(n_loose, 0.03)])[:, None]
    near = src + g.normal(size=src.shape) * sig
    uni = g.uniform(-1, 1, size=(n_uni, 3))
    pts = torch.from_numpy(np.clip(np.concatenate([near, uni]), -1, 1)).to(torch.float64)
    with torch.no_grad():
        vals = torch.cat([fn(pts[i : i + 65536].float()).to(torch.float64) for i in range(0, n, 65536)])
    return Target(pts, vals)


# ---------------------------------------------------------------- residual regions


@dataclass(frozen=True)
class Region:
    op: str  # "union" (missing material) or "diff" (excess material)
    points: np.ndarray  # voxel centres (M, 3)
    mass: float


def split_parts(mask: np.ndarray, min_voxels: int, depth: int = 0) -> list[np.ndarray]:
    """Split a voxel region where its cross-section area jumps along an axis, recursively.

    Manufactured shapes change cross-section abruptly where parts meet (a seat over four legs, a
    shade over a pole); cutting there yields part-sized proposals instead of one bounding blob.
    """
    if depth >= 4 or mask.sum() < 2 * min_voxels:
        return [mask]
    best: tuple[float, int, int] | None = None
    for axis in range(3):
        area = mask.sum(axis=tuple(i for i in range(3) if i != axis)).astype(np.float64)
        nz = np.nonzero(area)[0]
        for i in range(nz[0], nz[-1]):
            lo, hi = area[i], area[i + 1]
            if lo > 0 and hi > 0:
                jump = abs(math.log(hi / lo))
                if best is None or jump > best[0]:
                    best = (jump, axis, i + 1)
    if best is None or best[0] < math.log(2.5):
        return [mask]
    _, axis, cut = best
    idx = np.arange(mask.shape[axis]).reshape([-1 if i == axis else 1 for i in range(3)])
    halves = [mask & (idx < cut), mask & (idx >= cut)]
    out: list[np.ndarray] = []
    for h in halves:
        if h.sum() >= min_voxels:
            out.extend(split_parts(h, min_voxels, depth + 1))
    return out or [mask]


def find_regions(t_grid: np.ndarray, p_grid: np.ndarray, res: int, cfg: SearchConfig) -> list[Region]:
    """Residual regions (missing or excess material) and their part-sized pieces, by residual mass."""
    from scipy import ndimage

    centres = grid_points(res).numpy().reshape(res, res, res, 3)
    resid = np.minimum(np.abs(t_grid - p_grid), 0.2)
    out: list[Region] = []
    for op, mask in (("union", (t_grid < 0) & (p_grid >= 0)), ("diff", (t_grid >= 0) & (p_grid < 0))):
        labels, n = ndimage.label(mask)
        for i in range(1, n + 1):
            comp = labels == i
            if comp.sum() < cfg.min_region:
                continue
            pieces = [comp]
            for part in split_parts(comp, cfg.min_region):
                sub, m = ndimage.label(part)
                pieces.extend(sub == j for j in range(1, m + 1))
            seen: set[bytes] = set()
            for piece in pieces:
                if piece.sum() < cfg.min_region:
                    continue
                key = np.packbits(piece).tobytes()
                if key in seen:
                    continue
                seen.add(key)
                out.append(Region(op, centres[piece], float(resid[piece].sum())))
    out.sort(key=lambda r: -r.mass)
    return out[: cfg.regions_per_step]


# ---------------------------------------------------------------- candidate proposals


def _euler_from_matrix(r: np.ndarray) -> tuple[float, float, float]:
    ry = math.asin(max(-1.0, min(1.0, -float(r[2, 0]))))
    rx = math.atan2(float(r[2, 1]), float(r[2, 2]))
    rz = math.atan2(float(r[1, 0]), float(r[0, 0]))
    return rx, ry, rz


def _dims_from_half(kind: str, hx: float, hy: float, hz: float) -> tuple[float, ...]:
    radial = max((hx + hz) / 2, 0.01)
    if kind == "sphere":
        return (max((hx + hy + hz) / 3, 0.01),)
    if kind == "box":
        return (2 * hx, 2 * hy, 2 * hz)
    if kind == "round_box":
        return (2 * hx, 2 * hy, 2 * hz, 0.2 * min(hx, hy, hz))
    if kind == "cylinder":
        return (radial, 2 * hy)
    if kind == "capsule":
        return (radial, max(2 * hy - 2 * radial, 0.01))
    if kind == "torus":
        minor = max(hy, 0.01)
        return (max(radial - minor, 0.01), minor)
    if kind == "cone":
        return (radial * 1.15, radial * 0.85, 2 * hy)
    raise ValueError(kind)


SHELL_KINDS = ("cylinder", "cone")
WALL = 0.04


def shells(prim: P.Prim) -> list[P.Node]:
    """Hollow versions of an axial primitive: open at both ends, and a cup open at the +axis end."""
    out: list[P.Node] = []
    h_idx = len(prim.dims) - 1
    radii = [max(d - WALL, 0.005) for d in prim.dims[:h_idx]]
    h = prim.dims[h_idx]
    up = [0.0, 0.0, 0.0]
    up[prim.axis] = WALL
    for extra, shift in ((0.2, 0.0), (0.0, 1.0)):
        pos = tuple(c + s * shift for c, s in zip(prim.pos, up, strict=True))
        inner = replace(prim, dims=(*radii, h + extra), pos=(pos[0], pos[1], pos[2]))
        out.append(P.Op("diff", prim, inner))
    return out


def circle_torus(pts: np.ndarray, axis: int, along: float, minor: float) -> P.Prim | None:
    """A torus from a least-squares circle (Kasa fit) through the region, seen along ``axis``.

    Recovers the centre and major radius even from a partial arc such as a mug handle.
    """
    if len(pts) < 8:
        return None
    u_i, v_i = {0: (1, 2), 1: (0, 2), 2: (0, 1)}[axis]
    u, v = pts[:, u_i], pts[:, v_i]
    a = np.stack([u, v, np.ones_like(u)], axis=1)
    sol, *_ = np.linalg.lstsq(a, -(u * u + v * v), rcond=None)
    cu, cv = -sol[0] / 2, -sol[1] / 2
    r2 = cu * cu + cv * cv - sol[2]
    if not np.isfinite(r2) or r2 <= 0:
        return None
    major = float(np.sqrt(r2))
    if not 0.02 < major < 1.0:
        return None
    pos = [0.0, 0.0, 0.0]
    pos[u_i], pos[v_i], pos[axis] = float(cu), float(cv), along
    return P.Prim("torus", (major, max(minor, 0.01)), (pos[0], pos[1], pos[2]), None, axis)


def propose(region: Region, kinds: tuple[str, ...], voxel: float) -> list[P.Node]:
    pts = region.points
    lo, hi = np.percentile(pts, 2, axis=0), np.percentile(pts, 98, axis=0)
    centre = (lo + hi) / 2
    half = (hi - lo) / 2 + voxel / 2
    out: list[P.Node] = []
    for kind in kinds:
        axes = (0, 1, 2) if kind in primitives.AXIAL else (1,)
        for a in axes:
            # local half extents: local y is world axis a (see sdf.to_local)
            if a == 1:
                hx, hy, hz = half
            elif a == 0:
                hy, hx, hz = half
            else:
                hx, hz, hy = half
            dims = _dims_from_half(kind, float(hx), float(hy), float(hz))
            prim = P.Prim(kind, dims, (float(centre[0]), float(centre[1]), float(centre[2])), None, a)
            out.append(prim)
            if kind in SHELL_KINDS:
                out.extend(shells(prim))
            if kind == "torus":
                ring_fit = circle_torus(pts, a, float(centre[a]), float(hy))
                if ring_fit is not None:
                    out.append(ring_fit)
    if len(pts) >= 6:
        mean = pts.mean(axis=0)
        cov = np.cov((pts - mean).T)
        w, v = np.linalg.eigh(cov)  # ascending
        order = np.argsort(-w)
        e = v[:, order]  # columns: principal, middle, minor
        if not np.allclose(np.abs(e), np.eye(3)[:, order], atol=0.15):
            proj = (pts - mean) @ e
            plo, phi = np.percentile(proj, 2, axis=0), np.percentile(proj, 98, axis=0)
            pc = mean + e @ ((plo + phi) / 2)
            ph = (phi - plo) / 2 + voxel / 2
            for kind in kinds:
                if kind == "sphere":
                    continue
                if kind == "torus":
                    cols, hs = (e[:, 0], e[:, 2], e[:, 1]), (ph[0], ph[2], ph[1])
                else:
                    cols, hs = (e[:, 1], e[:, 0], e[:, 2]), (ph[1], ph[0], ph[2])
                r = np.stack(cols, axis=1)
                if np.linalg.det(r) < 0:
                    r[:, 2] *= -1
                dims = _dims_from_half(kind, float(hs[0]), float(hs[1]), float(hs[2]))
                out.append(
                    P.Prim(kind, dims, (float(pc[0]), float(pc[1]), float(pc[2])), _euler_from_matrix(r), 1)
                )
    return out


# ---------------------------------------------------------------- the search


@dataclass(frozen=True)
class SearchResult:
    program: P.Program
    loss: float
    history: list[str]
    snapshots: list[P.Program] = field(default_factory=list)  # the program after each greedy step


def _local_mask(target: Target, node: P.Node, margin: float = 0.12) -> Tensor:
    """Sample points near a candidate (its primitives' boxes, grown by ``margin``)."""
    mask = torch.zeros(target.n, dtype=torch.bool)
    for prim in P.prims(node):
        ext = max(primitives.half_extent(prim.kind, prim.dims)) * 1.8 + margin
        c = torch.tensor(prim.pos, dtype=torch.float64)
        mask |= ((target.points - c).abs() <= ext).all(dim=1)
    return mask


def _values(prog: P.Program, pts: Tensor) -> Tensor:
    with torch.no_grad():
        return P.sdf(prog, pts)


def _grid_values(prog: P.Program | None, grid: Tensor, res: int) -> np.ndarray:
    if prog is None:
        return np.full((res, res, res), 1.0, dtype=np.float32)
    return _values(prog, grid).numpy().reshape(res, res, res)


def _split_shell(e: Element) -> list[Element]:
    """A hollow candidate becomes two steps (add the outside, cut the inside) so later parts can go
    between them."""
    n = e.node
    if e.op == "union" and isinstance(n, P.Op) and n.kind == "diff" and n.k is None:
        return [Element(n.a, e.k, "union"), Element(n.b, None, "diff")]
    return [e]


@dataclass(frozen=True)
class Slot:
    """Where a candidate step would go: after ``index`` existing steps, with the rest re-applied."""

    index: int
    acc: Tensor  # program values of the steps before the slot
    suffix: tuple[tuple[str, Tensor, float | None], ...]  # (op, values, k) of the steps after it
    current: Tensor  # values of the whole current program
    tvals: Tensor  # target values

    @staticmethod
    def at(state: State, index: int, target: Target) -> Slot:
        if index == 0:
            acc = torch.full((target.n,), fit.DELTA, dtype=torch.float64)  # "nothing here"
        else:
            acc = _values(State(state.steps[:index]).program(), target.points)
        suffix = tuple(
            (e.op, fit.node_values(e.node, None, target.points).detach(), e.k) for e in state.steps[index:]
        )
        current = acc
        for op, vals, k in suffix:
            current = fit.combine(op, current, vals, None if k is None else torch.tensor(k))
        return Slot(index, acc, suffix, current.detach(), target.values)

    def base(self, op: str, overfill: float) -> float:
        return float(fit.conservative_l1(self.current, self.tvals, op, overfill).mean())

    def post(self, mask: Tensor) -> Callable[[Tensor], Tensor] | None:
        if not self.suffix:
            return None
        parts = [(op, vals[mask], k) for op, vals, k in self.suffix]

        def run(v: Tensor) -> Tensor:
            for op, vals, k in parts:
                v = fit.combine(op, v, vals, None if k is None else torch.tensor(k, dtype=v.dtype))
            return v

        return run

    def apply(self, op: str, val: Tensor, k: Tensor | None) -> Tensor:
        v = fit.combine(op, self.acc, val, k)
        for sop, vals, sk in self.suffix:
            v = fit.combine(sop, v, vals, None if sk is None else torch.tensor(sk))
        return v


def _score_loss(pred: Tensor, target: Target, op: str, overfill: float) -> float:
    return float(fit.conservative_l1(pred, target.values, op, overfill).mean())


def search(
    fn: SDF,
    surface: np.ndarray,
    cfg: SearchConfig | None = None,
    name: str = "shape",
    log: Log | None = None,
) -> SearchResult:
    """Extract a program from a target SDF (a neural field or an analytic function)."""
    cfg = cfg or SearchConfig()
    say: Log = log or (lambda _m: None)
    history: list[str] = []

    def note(msg: str) -> None:
        history.append(msg)
        say(msg)

    target = make_target(fn, surface, cfg)
    res = cfg.grid_res
    grid = grid_points(res).to(torch.float64)
    with torch.no_grad():
        t_grid = torch.cat([fn(grid[i : i + 65536].float()) for i in range(0, grid.shape[0], 65536)])
    t_grid_np = t_grid.double().numpy().reshape(res, res, res)
    voxel = 2.0 / res

    state = State()
    snapshots: list[P.Program] = []
    acc = torch.full((target.n,), fit.DELTA, dtype=torch.float64)  # "nothing here", at the band edge
    params_used = 0

    for step in range(cfg.max_steps):
        prog = state.program(name) if state.steps else None
        regions = find_regions(t_grid_np, _grid_values(prog, grid, res), res, cfg)
        if not regions:
            note(f"step {step}: no residual regions left")
            break
        # Slots: append at the end, or (for unions) insert before the trailing run of cuts so that
        # material added now is still hollowed or drilled by them.
        slots = [Slot.at(state, len(state.steps), target)]
        tail = len(state.steps)
        while tail > 1 and state.steps[tail - 1].op == "diff":
            tail -= 1
        if tail < len(state.steps):
            slots.append(Slot.at(state, tail, target))
        # one shared screen over every region's proposals, ranked by unfitted gain
        screened: list[tuple[float, str, P.Node, Slot]] = []
        with torch.no_grad():
            for region in regions:
                op = region.op if state.steps else "union"
                for c in propose(region, cfg.kinds, voxel):
                    val = fit.node_values(c, None, target.points)
                    for slot in slots if op == "union" else slots[:1]:
                        new = _score_loss(slot.apply(op, val, None), target, op, cfg.overfill)
                        screened.append((slot.base(op, cfg.overfill) - new, op, c, slot))
        screened.sort(key=lambda sc: -sc[0])
        best: tuple[float, Element, Slot] | None = None
        for _, op, c, slot in screened[: cfg.screen_keep]:
            mask = _local_mask(target, c)
            fitted, _, _ = fit.fit_candidate(
                c,
                op,
                slot.acc[mask],
                target.subset(mask),
                cfg.cand_steps,
                overfill=cfg.overfill,
                post=slot.post(mask),
            )
            with torch.no_grad():
                val = fit.node_values(fitted, None, target.points)
                new = _score_loss(slot.apply(op, val, None), target, op, cfg.overfill)
            score = (slot.base(op, cfg.overfill) - new) - cfg.mdl * P.count_params(P.Program(fitted))
            if best is None or score > best[0]:
                best = (score, Element(fitted, None, op), slot)
        if best is not None and best[1].op == "union" and state.steps:
            # the winner again with a smooth blend (+1 parameter)
            node, slot = best[1].node, best[2]
            mask = _local_mask(target, node)
            sp, k, _ = fit.fit_candidate(
                node,
                "union",
                slot.acc[mask],
                target.subset(mask),
                cfg.cand_steps // 2,
                0.004,
                0.03,
                cfg.overfill,
                slot.post(mask),
            )
            with torch.no_grad():
                val = fit.node_values(sp, None, target.points)
                new = _score_loss(slot.apply("union", val, torch.tensor(k)), target, "union", cfg.overfill)
            s_score = (slot.base("union", cfg.overfill) - new) - cfg.mdl * (P.count_params(P.Program(sp)) + 1)
            if s_score > best[0] + cfg.mdl:
                best = (s_score, Element(sp, k, "union"), slot)
        if best is None or best[0] <= 0:
            note(f"step {step}: best gain does not pay for its parameters; stop")
            break
        score, elem, slot = best
        n_new = _elem_params(elem)
        if params_used + n_new > cfg.max_params:
            note(f"step {step}: parameter budget {cfg.max_params} reached; stop")
            break
        for j, e in enumerate(_split_shell(elem)):
            state.steps.insert(slot.index + j, e)
        params_used += n_new
        prog, _ = fit.fit_program(state.program(name), target, cfg.refine_every_steps, lr=0.004)
        state = state_from_program(prog)
        acc = _values(prog, target.points)
        snapshots.append(P.auto_name(prog))
        kind = elem.node.kind if isinstance(elem.node, P.Prim) else "node"
        blend = " smooth" if elem.k is not None else ""
        where = "" if slot.index == len(state.steps) - len(_split_shell(elem)) else " (before cuts)"
        note(
            f"step {step}: {elem.op}{blend} {kind}{where} (+{n_new} params, "
            f"loss {fit.loss_of(acc, target):.5f}, score {score:.5f})"
        )

    if not state.steps:
        raise ValueError("search found nothing to fit: the target has no inside")
    prog, _ = fit.fit_program(state.program(name), target, cfg.final_steps, lr=0.004)
    state = state_from_program(prog)
    state, prog, loss = prune(state, target, cfg, name, note)
    state, prog, loss = snap_rotations(state, target, cfg, name, note)
    if cfg.symmetry:
        state, prog, loss = symmetrize(state, target, cfg, name, note)
    return SearchResult(P.auto_name(prog), loss, history, snapshots)


# ---------------------------------------------------------------- clean-up passes


def _refit(state: State, target: Target, name: str, steps: int) -> tuple[State, P.Program, float]:
    prog, loss = fit.fit_program(_normalise(state).program(name), target, steps, lr=0.003)
    return state_from_program(prog), prog, loss


def _elem_params(e: Element) -> int:
    return sum(len(P.node_params(n)) for n in P.walk(e.node)) + (1 if e.k is not None else 0)


def prune(
    state: State, target: Target, cfg: SearchConfig, name: str, note: Log
) -> tuple[State, P.Program, float]:
    """Drop any step whose removal (after a short refit) costs less loss than its parameters are worth."""
    loss = fit.loss_of(_values(state.program(name), target.points), target)
    i = len(state.steps) - 1
    while i >= 0 and len(state.steps) > 1:
        trial = _normalise(State(state.steps[:i] + state.steps[i + 1 :]))
        removed = state.steps[i]
        t_state, _, t_loss = _refit(trial, target, name, cfg.prune_steps)
        if t_loss - loss < cfg.mdl * _elem_params(removed):
            note(f"prune: removed a {removed.op} step (loss {loss:.5f} -> {t_loss:.5f})")
            state, loss = t_state, t_loss
            i = min(i, len(state.steps) - 1)
            continue
        i -= 1
    return _refit(state, target, name, cfg.final_steps // 4)


def snap_rotations(
    state: State, target: Target, cfg: SearchConfig, name: str, note: Log
) -> tuple[State, P.Program, float]:
    """Replace a rotation by an axis code when that costs less than the three angles are worth."""
    loss = fit.loss_of(_values(state.program(name), target.points), target)
    for i in range(len(state.steps)):
        e = state.steps[i]
        node = e.node
        if not isinstance(node, P.Prim) or node.rot is None:
            continue
        for cand in _axis_snaps(node):
            trial = state.copy()
            trial.steps[i] = Element(cand, e.k, e.op)
            t_state, _, t_loss = _refit(trial, target, name, cfg.prune_steps)
            if t_loss - loss < cfg.mdl * 3:
                note(f"snap: rotation of {node.kind} replaced by axis {P.AXIS_NAMES[cand.axis]}")
                state, loss = t_state, t_loss
                break
    prog = state.program(name)
    return state, prog, fit.loss_of(_values(prog, target.points), target)


def _axis_snaps(node: P.Prim) -> list[P.Prim]:
    """Axis-aligned alternatives to a rotated primitive whose main axis is close to a world axis."""
    assert node.rot is not None
    rm = rotation_matrix(*[torch.tensor(a, dtype=torch.float64) for a in node.rot]).numpy()
    main = rm[:, 1]  # world direction of the local y axis
    out: list[P.Prim] = []
    a = int(np.argmax(np.abs(main)))
    if abs(main[a]) > 0.97:
        axes = [a] if node.kind in primitives.AXIAL else [1]
        for ax in axes:
            dims = node.dims
            if node.kind in ("box", "round_box"):
                # express the box's extents along world axes
                ext = np.abs(rm) @ np.array(node.dims[:3])
                dims = (float(ext[0]), float(ext[1]), float(ext[2]), *node.dims[3:])
            out.append(replace(node, rot=None, axis=ax, dims=dims))
    return out


# ---------------------------------------------------------------- symmetry


def _mirror_rot(rot: P.Vec3 | None, axis: int) -> P.Vec3 | None:
    if rot is None:
        return None
    rx, ry, rz = rot
    return [(rx, -ry, -rz), (-rx, ry, -rz), (-rx, -ry, rz)][axis]


def _close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def _angles_close(a: P.Vec3 | None, b: P.Vec3 | None, tol: float = 0.12) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return all(abs(math.remainder(x - y, 2 * math.pi)) <= tol for x, y in zip(a, b, strict=True))


def _node_frame(node: P.Node) -> tuple[str, tuple[float, ...], P.Vec3, P.Vec3 | None, int] | None:
    """(signature, dims, position, rotation, axis) of a Prim or of the child of nested mirrors."""
    if isinstance(node, P.Prim):
        return (node.kind, node.dims, node.pos, node.rot, node.axis)
    return None


def mirror_pair(a: P.Node, b: P.Node, axis: int, tol: float) -> P.Node | None:
    """If ``b`` is ``a`` reflected across a plane normal to ``axis``, return the ``Mirror`` node."""
    if isinstance(a, P.Mirror) and isinstance(b, P.Mirror):
        if a.axis != b.axis or a.axis == axis or not _close(a.offset, b.offset, tol):
            return None
        inner = mirror_pair(a.child, b.child, axis, tol)
        if inner is None or not isinstance(inner, P.Mirror):
            return None
        return P.Mirror(axis, P.Mirror(a.axis, inner.child, a.offset), inner.offset)
    fa, fb = _node_frame(a), _node_frame(b)
    if fa is None or fb is None or fa[0] != fb[0] or fa[4] != fb[4]:
        return None
    scale = max(max(fa[1]), 0.05)
    if not all(_close(x, y, max(tol, 0.08 * scale)) for x, y in zip(fa[1], fb[1], strict=True)):
        return None
    pa, pb = fa[2], fb[2]
    if not all(_close(pa[i], pb[i], tol) for i in range(3) if i != axis):
        return None
    if abs(pa[axis] - pb[axis]) < 4 * tol:
        return None
    if not _angles_close(_mirror_rot(fa[3], axis), fb[3]):
        return None
    plane = (pa[axis] + pb[axis]) / 2
    keep = a if pa[axis] > pb[axis] else b
    assert isinstance(keep, P.Prim)
    other = b if keep is a else a
    assert isinstance(other, P.Prim)
    dims = tuple((x + y) / 2 for x, y in zip(keep.dims, other.dims, strict=True))
    pos = list(keep.pos)
    for i in range(3):
        if i != axis:
            pos[i] = (keep.pos[i] + other.pos[i]) / 2
    child = replace(keep, dims=dims, pos=(pos[0], pos[1], pos[2]))
    return P.Mirror(axis, child, plane)


def ring(nodes: list[P.Node], axis: int, tol: float) -> P.Node | None:
    """If ``nodes`` are ``n >= 3`` equal, rotation-invariant copies evenly spaced around ``axis``."""
    n = len(nodes)
    if n < 3 or not all(isinstance(x, P.Prim) for x in nodes):
        return None
    ps = [x for x in nodes if isinstance(x, P.Prim)]
    k0 = ps[0]
    invariant = k0.kind == "sphere" or (k0.kind in primitives.AXIAL and k0.axis == axis)
    if not invariant or any(p.rot is not None for p in ps):
        return None
    if any(p.kind != k0.kind or p.axis != k0.axis for p in ps):
        return None
    if not all(
        _close(x, y, max(tol, 0.08 * max(k0.dims))) for p in ps for x, y in zip(p.dims, k0.dims, strict=True)
    ):
        return None
    u, v = {0: (1, 2), 1: (0, 2), 2: (0, 1)}[axis]
    radii = [math.hypot(p.pos[u], p.pos[v]) for p in ps]
    r = sum(radii) / n
    if r < 4 * tol or any(abs(x - r) > tol for x in radii):
        return None
    if any(abs(p.pos[axis] - k0.pos[axis]) > tol for p in ps):
        return None
    angles = sorted(math.atan2(p.pos[v], p.pos[u]) for p in ps)
    gaps = [(angles[(i + 1) % n] - angles[i]) % (2 * math.pi) for i in range(n)]
    if any(abs(g - 2 * math.pi / n) > 0.12 for g in gaps):
        return None
    # the folded sector is centred on angle 0, so rotate the ring to put a copy there
    phase = angles[0]
    if abs(math.remainder(phase * n, 2 * math.pi)) > 0.12:
        return None
    pos = [0.0, 0.0, 0.0]
    pos[u], pos[axis] = r, sum(p.pos[axis] for p in ps) / n
    dims = tuple(sum(p.dims[i] for p in ps) / n for i in range(len(k0.dims)))
    return P.Repeat(axis, n, replace(k0, pos=(pos[0], pos[1], pos[2]), dims=dims))


def _sym_pass(steps: list[Element], tol: float) -> tuple[list[Element], list[str]]:
    """Merge mirrored pairs (same op and blend type) and rings of copies; merged nodes take the first slot."""
    notes: list[str] = []
    for axis in (0, 2, 1):
        merged = True
        while merged:
            merged = False
            for i in range(len(steps)):
                for j in range(i + 1, len(steps)):
                    ei, ej = steps[i], steps[j]
                    if ei.op != ej.op or (ei.k is None) != (ej.k is None):
                        continue
                    m = mirror_pair(ei.node, ej.node, axis, tol)
                    if m is None:
                        continue
                    k = None if ei.k is None or ej.k is None else (ei.k + ej.k) / 2
                    steps = [*steps[:i], Element(m, k, ei.op), *steps[i + 1 : j], *steps[j + 1 :]]
                    notes.append(f"symmetry: mirror across {P.AXIS_NAMES[axis]}")
                    merged = True
                    break
                if merged:
                    break
    for axis in (1, 0, 2):
        groups: dict[tuple[str, int, str, bool], list[int]] = {}
        for i, e in enumerate(steps):
            if isinstance(e.node, P.Prim):
                groups.setdefault((e.node.kind, e.node.axis, e.op, e.k is None), []).append(i)
        for idx in groups.values():
            if len(idx) < 3:
                continue
            rep = ring([steps[i].node for i in idx], axis, tol)
            if rep is None:
                continue
            first = steps[idx[0]]
            keep = [e for i, e in enumerate(steps) if i not in idx]
            keep.insert(min(idx), Element(rep, first.k, first.op))
            steps = keep
            notes.append(f"symmetry: {len(idx)}-fold repeat about {P.AXIS_NAMES[axis]}")
            break
    return steps, notes


def symmetrize(
    state: State, target: Target, cfg: SearchConfig, name: str, note: Log
) -> tuple[State, P.Program, float]:
    """Fold mirrored pairs and rings into Mirror and Repeat nodes when that pays under the MDL rule."""
    base_prog = state.program(name)
    base_loss = fit.loss_of(_values(base_prog, target.points), target)
    base_params = P.count_params(base_prog)
    steps, notes = _sym_pass(list(state.steps), tol=0.03)
    if not notes:
        return state, base_prog, base_loss
    t_state, t_prog, t_loss = _refit(State(steps), target, name, cfg.final_steps // 2)
    saved = base_params - P.count_params(t_prog)
    if t_loss - base_loss <= cfg.mdl * saved:
        for m in notes:
            note(m)
        note(f"symmetry: {saved} parameters saved (loss {base_loss:.5f} -> {t_loss:.5f})")
        return t_state, t_prog, t_loss
    note("symmetry: folds rejected (loss rose more than the saved parameters are worth)")
    return state, base_prog, base_loss
