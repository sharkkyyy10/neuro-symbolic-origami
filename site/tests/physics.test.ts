import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { decode, MATERIALS, unb64url } from "../src/link/codec";
import { enforce } from "../src/link/constraints";
import type { Node } from "../src/nso";
import { withParams } from "../src/nso";
import { analyse, hull, signedDistanceToPolygon } from "../src/physics/physics";
import { sdf } from "../src/physics/sdf";

const check = JSON.parse(readFileSync("public/data/glsl-check.json", "utf8")) as {
  cases: { name: string; tree: Node; points: number[][]; sdf: number[] }[];
};
interface PhysVec {
  volume_l: number;
  mass_kg: number;
  com_mm: number[];
  height_mm: number;
  footprint_area_cm2: number;
  tip_angle_deg: number;
  stable: boolean;
}
const vectors = JSON.parse(readFileSync("public/data/link-vectors.json", "utf8")) as {
  cases: { name: string; b64url: string; min_tip_deg: number | null; physics: PhysVec }[];
};

describe("CPU distance function agrees with Python", () => {
  for (const c of check.cases) {
    it(`matches 1,000 Python distances for ${c.name}`, () => {
      let worst = 0;
      c.points.forEach((p, i) => {
        worst = Math.max(worst, Math.abs(sdf(c.tree, [p[0] ?? 0, p[1] ?? 0, p[2] ?? 0]) - (c.sdf[i] ?? 0)));
      });
      expect(worst).toBeLessThan(1e-5); // the stored points are rounded to 6 significant digits
    });
  }
});

describe("physics agrees with Python", () => {
  for (const c of vectors.cases) {
    it(`matches the Python analysis of ${c.name}`, () => {
      const link = decode(unb64url(c.b64url));
      expect(link.minTipDeg).toBe(c.min_tip_deg);
      const chk = enforce(link);
      const r = analyse(withParams(link.tree, chk.values), link.mmPerUnit, MATERIALS[chk.selected] ?? "oak");
      const py = c.physics;
      expect(r.volumeL).toBeCloseTo(py.volume_l, 3);
      expect(r.massKg).toBeCloseTo(py.mass_kg, 3);
      r.comMm.forEach((v, i) => {
        expect(v).toBeCloseTo(py.com_mm[i] ?? 0, 1);
      });
      expect(r.heightMm).toBeCloseTo(py.height_mm, 1);
      expect(r.footprintAreaCm2).toBeCloseTo(py.footprint_area_cm2, 1);
      expect(r.tipAngleDeg).toBeCloseTo(py.tip_angle_deg, 2);
      expect(r.stable).toBe(py.stable);
    });
  }
  it("flags the leaning column and keeps the chair above its stability minimum", () => {
    const tippy = vectors.cases.find((c) => c.name === "tippy");
    const chair = vectors.cases.find((c) => c.name === "chair");
    expect(tippy?.physics.stable).toBe(false);
    expect(chair?.physics.tip_angle_deg).toBeGreaterThan(chair?.min_tip_deg ?? 99);
  });
});

describe("polygon helpers", () => {
  it("hulls and measures signed distance", () => {
    const sq = hull([
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
      [0.5, 0.5],
    ]);
    expect(sq).toHaveLength(4);
    expect(signedDistanceToPolygon([0.5, 0.5], sq)).toBeCloseTo(0.5, 12);
    expect(signedDistanceToPolygon([2, 0.5], sq)).toBeCloseTo(-1, 12);
    expect(
      signedDistanceToPolygon(
        [0.5, 0],
        hull([
          [0, 0],
          [1, 0],
        ]),
      ),
    ).toBeLessThanOrEqual(0);
  });
});
