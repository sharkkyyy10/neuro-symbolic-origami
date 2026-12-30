// Float64 signed distance of a program on the CPU: the twin of src/nso/program.py, primitives.py and
// ops.py, used for physics. Tests compare it with Python on the shader check points.
import type { Node, Prim } from "../nso";

type V = [number, number, number];
const EPS = 1e-18;
const len3 = (x: number, y: number, z: number) => Math.sqrt(x * x + y * y + z * z + EPS);
const len2 = (x: number, y: number) => Math.sqrt(x * x + y * y + EPS);

function boxHalf(q: V, h: V): number {
  const ex = Math.abs(q[0]) - h[0];
  const ey = Math.abs(q[1]) - h[1];
  const ez = Math.abs(q[2]) - h[2];
  return len3(Math.max(ex, 0), Math.max(ey, 0), Math.max(ez, 0)) + Math.min(Math.max(ex, ey, ez), 0);
}

export function primitive(kind: Prim["kind"], q: V, d: number[]): number {
  const a = (i: number) => Math.abs(d[i] ?? 0);
  switch (kind) {
    case "sphere":
      return len3(q[0], q[1], q[2]) - a(0);
    case "box":
      return boxHalf(q, [a(0) / 2, a(1) / 2, a(2) / 2]);
    case "round_box": {
      const h: V = [a(0) / 2, a(1) / 2, a(2) / 2];
      const r = Math.min(a(3), Math.min(...h));
      return boxHalf(q, [h[0] - r, h[1] - r, h[2] - r]) - r;
    }
    case "cylinder": {
      const ex = len2(q[0], q[2]) - a(0);
      const ey = Math.abs(q[1]) - a(1) / 2;
      return len2(Math.max(ex, 0), Math.max(ey, 0)) + Math.min(Math.max(ex, ey), 0);
    }
    case "capsule": {
      const h = a(1) / 2;
      const y = q[1] - Math.min(Math.max(q[1], -h), h);
      return Math.sqrt(q[0] * q[0] + y * y + q[2] * q[2] + EPS) - a(0);
    }
    case "torus":
      return len2(len2(q[0], q[2]) - a(0), q[1]) - a(1);
    case "cone": {
      const r1 = a(0);
      const r2 = a(1);
      const h = a(2) / 2;
      const qx = len2(q[0], q[2]);
      const qy = q[1];
      const k2x = r2 - r1;
      const k2y = 2 * h;
      const rr = qy < 0 ? r1 : r2;
      const cax = qx - Math.min(qx, rr);
      const cay = Math.abs(qy) - h;
      const t = Math.min(Math.max(((r2 - qx) * k2x + (h - qy) * k2y) / (k2x * k2x + k2y * k2y + EPS), 0), 1);
      const cbx = qx - r2 + k2x * t;
      const cby = qy - h + k2y * t;
      const s = cbx < 0 && cay < 0 ? -1 : 1;
      return s * Math.sqrt(Math.min(cax * cax + cay * cay, cbx * cbx + cby * cby) + EPS);
    }
  }
}

function toLocal(p: V, n: Prim): V {
  let x = p[0] - n.pos[0];
  let y = p[1] - n.pos[1];
  let z = p[2] - n.pos[2];
  if (n.rot) {
    const [cx, sx, cy, sy, cz, sz] = [
      Math.cos(n.rot[0]),
      Math.sin(n.rot[0]),
      Math.cos(n.rot[1]),
      Math.sin(n.rot[1]),
      Math.cos(n.rot[2]),
      Math.sin(n.rot[2]),
    ];
    // R = Rz Ry Rx; local = row-vector q @ R
    const r = [
      [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
      [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
      [-sy, cy * sx, cy * cx],
    ] as const;
    const lx = x * r[0][0] + y * r[1][0] + z * r[2][0];
    const ly = x * r[0][1] + y * r[1][1] + z * r[2][1];
    const lz = x * r[0][2] + y * r[1][2] + z * r[2][2];
    [x, y, z] = [lx, ly, lz];
  }
  if (n.axis === 0) return [y, x, z];
  if (n.axis === 2) return [x, z, y];
  return [x, y, z];
}

function smin(a: number, b: number, k: number): number {
  const kk = Math.max(Math.abs(k), 1e-12);
  const h = Math.max(kk - Math.abs(a - b), 0) / kk;
  return Math.min(a, b) - h * h * kk * 0.25;
}

export function sdf(n: Node, p: V): number {
  if (n.type === "prim") return primitive(n.kind, toLocal(p, n), n.dims);
  if (n.type === "op") {
    const a = sdf(n.a, p);
    const b = sdf(n.b, p);
    if (n.kind === "union") return n.k === null ? Math.min(a, b) : smin(a, b, n.k);
    if (n.kind === "inter") return n.k === null ? Math.max(a, b) : -smin(-a, -b, n.k);
    return n.k === null ? Math.max(a, -b) : -smin(-a, b, n.k);
  }
  if (n.type === "mirror") {
    const q: V = [p[0], p[1], p[2]];
    const c = p[n.axis as 0 | 1 | 2];
    q[n.axis as 0 | 1 | 2] = n.offset + Math.abs(c - n.offset);
    return sdf(n.child, q);
  }
  const [u, v] = (n.axis === 0 ? [1, 2] : n.axis === 1 ? [0, 2] : [0, 1]) as [0 | 1 | 2, 0 | 1 | 2];
  const sector = (2 * Math.PI) / n.n;
  let ang = Math.atan2(p[v], p[u]);
  ang = ang + sector / 2 - Math.floor((ang + sector / 2) / sector) * sector - sector / 2;
  const r = Math.sqrt(p[u] * p[u] + p[v] * p[v]);
  const q: V = [p[0], p[1], p[2]];
  q[u] = r * Math.cos(ang);
  q[v] = r * Math.sin(ang);
  return sdf(n.child, q);
}
