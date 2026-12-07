import { readFileSync } from "node:fs";
import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { bom, bomCsv, instances } from "../src/factory/bom";
import { cutList } from "../src/factory/cutlist";
import { type Item, pack, SHEET } from "../src/factory/pack";
import { compute } from "../src/factory/panel";
import { layoutSvg } from "../src/factory/svg";
import { decode, unb64url } from "../src/link/codec";
import { enforce } from "../src/link/constraints";
import type { Node } from "../src/nso";

const vectors = JSON.parse(readFileSync("public/data/link-vectors.json", "utf8")) as {
  cases: { name: string; b64url: string }[];
};
const chair = decode(unb64url(vectors.cases.find((c) => c.name === "chair")?.b64url ?? ""));

describe("bill of materials", () => {
  it("lists every part of the program with final dimensions", () => {
    const { lines, cuts } = bom(chair.tree, chair.mmPerUnit, "walnut");
    expect(lines.reduce((s, l) => s + l.quantity, 0)).toBe(6);
    expect(lines.find((l) => l.kind === "cylinder")?.quantity).toBe(4); // identical legs group together
    expect(cuts).toEqual([]);
    const boxes = lines.filter((l) => l.kind === "box");
    expect(boxes).toHaveLength(2);
    const seat = boxes.find((b) => (b.dims.height ?? 0) < 100);
    expect(seat?.dims.width).toBeCloseTo(0.85 * 500, 0);
    expect(lines.every((l) => l.material === "walnut")).toBe(true);
  });
  it("expands mirrors and repeats, and separates cuts from parts", () => {
    const leg: Node = {
      type: "prim",
      kind: "cylinder",
      dims: [0.05, 0.8],
      pos: [0.4, -0.5, 0.3],
      rot: null,
      axis: 1,
      name: "leg",
    };
    const tree: Node = {
      type: "op",
      kind: "diff",
      k: null,
      name: "",
      a: {
        type: "mirror",
        axis: 0,
        offset: 0,
        name: "",
        child: { type: "mirror", axis: 2, offset: 0, name: "", child: leg },
      },
      b: {
        type: "repeat",
        axis: 1,
        n: 3,
        name: "",
        child: { type: "prim", kind: "sphere", dims: [0.02], pos: [0.2, 0, 0], rot: null, axis: 1, name: "" },
      },
    };
    const { parts, cuts } = instances(tree, 1000, "oak");
    expect(parts).toHaveLength(4);
    expect(new Set(parts.map((p) => `${p.position[0]},${p.position[2]}`)).size).toBe(4);
    expect(cuts).toHaveLength(3);
    const b = bom(tree, 1000, "oak");
    expect(b.lines).toEqual([
      { id: "leg", kind: "cylinder", dims: { radius: 50, height: 800 }, quantity: 4, material: "oak" },
    ]);
    expect(b.cuts[0]?.quantity).toBe(3);
    expect(bomCsv(b.lines)).toContain("leg,cylinder,radius 50; height 800,4,oak");
  });
});

describe("cut list", () => {
  it("turns boxes into panels with thickness smallest and grain along the longest side", () => {
    const panels = cutList(bom(chair.tree, chair.mmPerUnit, "oak").lines);
    expect(panels).toHaveLength(2);
    for (const p of panels) {
      expect(p.thickness).toBeLessThanOrEqual(p.width);
      expect(p.width).toBeLessThanOrEqual(p.length);
    }
  });
});

const overlap = (a: { x: number; y: number; length: number; width: number }, b: typeof a) =>
  a.x < b.x + b.length && b.x < a.x + a.length && a.y < b.y + b.width && b.y < a.y + a.width;

describe("packing", () => {
  it("never overlaps and stays within the sheets (property)", () => {
    fc.assert(
      fc.property(
        fc.array(
          fc.record({
            length: fc.integer({ min: 20, max: 2600 }),
            width: fc.integer({ min: 20, max: 1300 }),
          }),
          { minLength: 1, maxLength: 40 },
        ),
        fc.boolean(),
        fc.integer({ min: 0, max: 6 }),
        (dims, allowRotate, kerf) => {
          const items: Item[] = dims.map((d, i) => ({ id: `p${i}`, ...d }));
          const p = pack(items, { kerf, allowRotate });
          expect(p.placements.length + p.oversize.length).toBe(items.length);
          for (const a of p.placements) {
            expect(a.x).toBeGreaterThanOrEqual(0);
            expect(a.y).toBeGreaterThanOrEqual(0);
            expect(a.x + a.length).toBeLessThanOrEqual(SHEET.length);
            expect(a.y + a.width).toBeLessThanOrEqual(SHEET.width);
            expect(a.sheet).toBeLessThan(p.sheets);
            if (!allowRotate) expect(a.rotated).toBe(false);
          }
          for (let i = 0; i < p.placements.length; i++) {
            for (let j = i + 1; j < p.placements.length; j++) {
              const a = p.placements[i] as (typeof p.placements)[number];
              const b = p.placements[j] as (typeof p.placements)[number];
              if (a.sheet === b.sheet) expect(overlap(a, b)).toBe(false);
            }
          }
        },
      ),
      { numRuns: 300, seed: 42 },
    );
  });
  it("reports waste correctly on a known layout", () => {
    const two = pack(
      [
        { id: "a", length: 1220, width: 1220 },
        { id: "b", length: 1220, width: 1220 },
      ],
      { kerf: 0 },
    );
    expect(two.sheets).toBe(1);
    expect(two.waste).toBeCloseTo(0, 12);
    const one = pack([{ id: "a", length: 1000, width: 500 }], { kerf: 3 });
    expect(one.waste).toBeCloseTo(1 - (1000 * 500) / (2440 * 1220), 12);
    const big = pack([{ id: "door", length: 2500, width: 600 }]);
    expect(big.oversize).toEqual(["door"]);
  });
});

describe("flat-pack SVG", () => {
  it("is well-formed and its rectangles match the panels", () => {
    const r = compute({ link: chair, values: enforce(chair).values, selected: chair.selected });
    const svg = layoutSvg(r.packing);
    expect(svg.startsWith('<svg xmlns="http://www.w3.org/2000/svg"')).toBe(true);
    expect(svg.trim().endsWith("</svg>")).toBe(true);
    const rects = [
      ...svg.matchAll(
        /<g class="panel" data-id="[^"]*"><rect x="[\d.]+" y="[\d.]+" width="([\d.]+)" height="([\d.]+)"/g,
      ),
    ];
    expect(rects.length).toBe(r.packing.placements.length);
    rects.forEach((m, i) => {
      const pl = r.packing.placements[i];
      expect([Number(m[1]), Number(m[2])]).toEqual([pl?.length, pl?.width]);
    });
    const opened = (svg.match(/<(g|svg)\b/g) ?? []).length;
    const closed = (svg.match(/<\/(g|svg)>/g) ?? []).length;
    expect(opened).toBe(closed);
    expect(svg).not.toMatch(/&(?!amp;|lt;|gt;|quot;)/);
  });
});
