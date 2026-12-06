import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import type { ProgramsDoc } from "../src/data";
import {
  base64ToBytes,
  decodeProgram,
  encodeProgram,
  flatParams,
  fromHalf,
  type Node,
  toHalf,
  withParams,
} from "../src/nso";
import { compileProgram } from "../src/render/compile";

const programs = JSON.parse(readFileSync("public/data/programs.json", "utf8")) as ProgramsDoc;
const check = JSON.parse(readFileSync("public/data/glsl-check.json", "utf8")) as {
  cases: { name: string; glsl: string; tree: Node; params: number[] }[];
};

const stripNames = (n: Node): Node => {
  if (n.type === "prim") return { ...n, name: "" };
  if (n.type === "op") return { ...n, a: stripNames(n.a), b: stripNames(n.b), name: "" };
  return { ...n, child: stripNames(n.child), name: "" };
};

describe("TypeScript GLSL compiler", () => {
  for (const p of programs.programs) {
    it(`matches the Python shader byte for byte: ${p.id}`, () => {
      expect(compileProgram(p.tree).source).toBe(p.glsl);
    });
  }
  for (const c of check.cases) {
    it(`matches the Python shader for the check case ${c.name}`, () => {
      expect(compileProgram(c.tree).source).toBe(c.glsl);
    });
  }
});

describe(".nso program bytes", () => {
  for (const p of programs.programs) {
    it(`decodes the committed file and re-encodes it identically: ${p.id}`, () => {
      const bytes = base64ToBytes(p.nso_b64);
      expect(bytes.length).toBe(p.bytes);
      expect(String.fromCharCode(...bytes.slice(0, 3))).toBe("NSO");
      const { node } = decodeProgram(bytes, 7);
      expect(node).toEqual(stripNames(p.tree));
      const again = encodeProgram(node);
      expect(Array.from(again)).toEqual(Array.from(bytes.slice(7, 7 + again.length)));
      expect(flatParams(node).map((f) => f.value)).toEqual(p.params.map((q) => q.value));
      expect(p.n_params).toBe(p.params.length);
    });
  }
  it("rejects truncated and malformed programs", () => {
    expect(() => decodeProgram(new Uint8Array([0x08]))).toThrow();
    expect(() => decodeProgram(new Uint8Array([0x38]))).toThrow(/kind/);
    expect(() => decodeProgram(new Uint8Array([0xc0, 1]))).toThrow(/repeat/);
  });
  it("replaces parameters in flat order", () => {
    const tree = programs.programs[0]?.tree as Node;
    const vals = flatParams(tree).map((f, i) => f.value + i);
    expect(flatParams(withParams(tree, vals)).map((f) => f.value)).toEqual(vals);
    expect(() => withParams(tree, vals.slice(1))).toThrow();
  });
});

describe("float16", () => {
  it("round-trips representable values and rounds to nearest even", () => {
    for (const v of [0, 1, -2.5, 0.000061035156, 65504, 0.1, -0.333]) {
      expect(fromHalf(toHalf(fromHalf(toHalf(v))))).toBe(fromHalf(toHalf(v)));
    }
    expect(fromHalf(toHalf(1))).toBe(1);
    expect(fromHalf(toHalf(0.1))).toBeCloseTo(0.0999755859375, 12);
    expect(toHalf(1 + 2 ** -11)).toBe(0x3c00); // tie rounds to even
    expect(toHalf(1 + 3 * 2 ** -11)).toBe(0x3c02);
    expect(fromHalf(toHalf(1e-8))).toBe(0);
  });
});
