// Mass, centre of mass, footprint and tipping angle of a program: the twin of src/nso/physics.py.
import type { Node } from "../nso";
import { sdf } from "./sdf";

export const RES = 64;
export const FOOT_RES = 256;
export const DENSITY: Record<string, number> = {
  oak: 750,
  walnut: 640,
  "birch plywood": 680,
  "white laminate": 650,
  "black ash": 670,
  "powder-coated steel": 7850,
  "brushed aluminium": 2700,
  terracotta: 1800,
};

export interface Physics {
  volumeL: number;
  massKg: number;
  comMm: [number, number, number]; // y measured up from the floor
  heightMm: number;
  footprintMm: [number, number][];
  footprintAreaCm2: number;
  tipAngleDeg: number; // negative: it falls over as it stands
  stable: boolean;
}

type P2 = [number, number];

export function hull(points: P2[]): P2[] {
  const key = new Set<string>();
  const pts: P2[] = [];
  for (const p of points) {
    const k = `${p[0]},${p[1]}`;
    if (!key.has(k)) {
      key.add(k);
      pts.push(p);
    }
  }
  pts.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (pts.length <= 2) return pts;
  const cross = (o: P2, a: P2, b: P2) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: P2[] = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2] as P2, lower[lower.length - 1] as P2, p) <= 0)
      lower.pop();
    lower.push(p);
  }
  const upper: P2[] = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i] as P2;
    while (upper.length >= 2 && cross(upper[upper.length - 2] as P2, upper[upper.length - 1] as P2, p) <= 0)
      upper.pop();
    upper.push(p);
  }
  return [...lower.slice(0, -1), ...upper.slice(0, -1)];
}

function segDist(p: P2, a: P2, b: P2): number {
  const abx = b[0] - a[0];
  const aby = b[1] - a[1];
  const den = abx * abx + aby * aby;
  const t = den === 0 ? 0 : Math.min(1, Math.max(0, ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / den));
  return Math.hypot(p[0] - (a[0] + t * abx), p[1] - (a[1] + t * aby));
}

export function signedDistanceToPolygon(p: P2, poly: P2[]): number {
  const n = poly.length;
  if (n === 0) return Number.NEGATIVE_INFINITY;
  if (n === 1) return -Math.hypot(p[0] - (poly[0] as P2)[0], p[1] - (poly[0] as P2)[1]);
  const edges: [P2, P2][] = [];
  for (let i = 0; i < (n > 2 ? n : 1); i++) edges.push([poly[i] as P2, poly[(i + 1) % n] as P2]);
  const d = Math.min(...edges.map(([a, b]) => segDist(p, a, b)));
  if (n < 3) return -d;
  const inside = edges.every(([a, b]) => (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0);
  return inside ? d : -d;
}

export function analyse(tree: Node, mmPerUnit: number, material: string, res = RES): Physics {
  const density = DENSITY[material];
  if (density === undefined) throw new Error(`unknown material ${material}`);
  const cell = 2 / res;
  let wsum = 0;
  let cx = 0;
  let cy = 0;
  let cz = 0;
  let floor = Number.POSITIVE_INFINITY;
  let top = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < res; i++) {
    const x = (i + 0.5) * cell - 1;
    for (let j = 0; j < res; j++) {
      const y = (j + 0.5) * cell - 1;
      for (let k = 0; k < res; k++) {
        const z = (k + 0.5) * cell - 1;
        const w = Math.min(Math.max(0.5 - sdf(tree, [x, y, z]) / cell, 0), 1);
        if (w <= 0) continue;
        wsum += w;
        cx += x * w;
        cy += y * w;
        cz += z * w;
        floor = Math.min(floor, y + cell / 2 - w * cell);
        top = Math.max(top, y - cell / 2 + w * cell);
      }
    }
  }
  if (wsum === 0) throw new Error("the program has no volume at this resolution");
  const com: [number, number, number] = [cx / wsum, cy / wsum, cz / wsum];
  // footprint: corners of fine cells inside the program just above the floor
  const fc = 2 / FOOT_RES;
  const corners: P2[] = [];
  const ys = floor + fc;
  for (let i = 0; i < FOOT_RES; i++) {
    const x = (i + 0.5) * fc - 1;
    for (let k = 0; k < FOOT_RES; k++) {
      const z = (k + 0.5) * fc - 1;
      if (sdf(tree, [x, ys, z]) < 0) {
        const h = fc / 2;
        corners.push([x - h, z - h], [x - h, z + h], [x + h, z - h], [x + h, z + h]);
      }
    }
  }
  const poly = hull(corners);
  const d = signedDistanceToPolygon([com[0], com[2]], poly);
  const h = com[1] - floor;
  const tip = Number.isFinite(d) ? (Math.atan2(d, h) * 180) / Math.PI : -90;
  let area = 0;
  if (poly.length >= 3) {
    for (let i = 0; i < poly.length; i++) {
      const a = poly[i] as P2;
      const b = poly[(i + 1) % poly.length] as P2;
      area += a[0] * b[1] - b[0] * a[1];
    }
    area = Math.abs(area) / 2;
  }
  const s = mmPerUnit;
  const volumeM3 = wsum * cell ** 3 * (s / 1000) ** 3;
  return {
    volumeL: volumeM3 * 1000,
    massKg: volumeM3 * density,
    comMm: [com[0] * s, h * s, com[2] * s],
    heightMm: (top - floor) * s,
    footprintMm: poly.map(([a, b]) => [a * s, b * s]),
    footprintAreaCm2: (area * s * s) / 100,
    tipAngleDeg: tip,
    stable: tip > 0,
  };
}
