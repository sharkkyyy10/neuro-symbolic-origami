import { readFileSync } from "node:fs";
import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { decode, MAX_MAGNITUDE, MAX_PAYLOAD, unb64url } from "../src/link/codec";
import { enforce } from "../src/link/constraints";
import { decodeProgram, flatParams } from "../src/nso";

const vectors = JSON.parse(readFileSync("public/data/link-vectors.json", "utf8")) as {
  cases: { name: string; b64url: string }[];
};
const valid = unb64url(vectors.cases.find((c) => c.name === "chair")?.b64url ?? "");

function check(bytes: Uint8Array): void {
  let link: ReturnType<typeof decode>;
  try {
    link = decode(bytes);
  } catch (e) {
    expect(e).toBeInstanceOf(Error); // clean failure, never a crash of another kind
    return;
  }
  for (const p of flatParams(link.tree)) {
    expect(Number.isFinite(p.value)).toBe(true);
    expect(Math.abs(p.value)).toBeLessThanOrEqual(MAX_MAGNITUDE);
  }
  expect(() => enforce(link)).not.toThrow(); // whatever decodes must be enforceable
}

describe("hostile links", () => {
  it("random bytes decode cleanly or fail cleanly", () => {
    fc.assert(
      fc.property(fc.uint8Array({ maxLength: 300 }), (b) => check(Uint8Array.from([1, ...b]))),
      { numRuns: 1500, seed: 7 },
    );
  });
  it("single-byte mutations of a real link decode cleanly or fail cleanly", () => {
    fc.assert(
      fc.property(
        fc.integer({ min: 0, max: valid.length - 1 }),
        fc.integer({ min: 1, max: 255 }),
        (pos, x) => {
          const b = valid.slice();
          b[pos] = (b[pos] ?? 0) ^ x;
          check(b);
        },
      ),
      { numRuns: 2000, seed: 11 },
    );
  });
  it("rejects non-finite floats, oversized payloads and implausible magnitudes", () => {
    expect(() => decodeProgram(Uint8Array.from([0x08, 0x00, 0x7c, 0, 0, 0, 0, 0, 0]))).toThrow(/non-finite/);
    expect(() => decodeProgram(Uint8Array.from([0x08, 0x00, 0x7e, 0, 0, 0, 0, 0, 0]))).toThrow(/non-finite/);
    const big = new Uint8Array(MAX_PAYLOAD + 1);
    big[0] = 1;
    expect(() => decode(big)).toThrow(/larger than/);
    // sphere of radius 100 (float16 0x5640)
    expect(() =>
      decode(Uint8Array.from([1, 0, 0x08, 0x40, 0x56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xf4, 0x01])),
    ).toThrow(/implausible/);
  });
  it("rejects malformed base64url in the fragment", () => {
    expect(() => unb64url("abc$")).toThrow();
  });
});
