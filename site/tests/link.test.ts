import { readFileSync } from "node:fs";
import { ed25519 } from "@noble/curves/ed25519.js";
import { describe, expect, it } from "vitest";
import { b64url, customise, decode, encode, MATERIALS, unb64url } from "../src/link/codec";
import { enforce } from "../src/link/constraints";
import { verify } from "../src/link/verify";
import { flatParams, type Node } from "../src/nso";

interface Case {
  name: string;
  b64url: string;
  bytes: number;
  tree: Node;
  params: number[];
  exposed: { index: number; lo: number; hi: number; label: string }[];
  ratios: { a: number; b: number; lo: number; hi: number }[];
  materials: number[];
  selected: number;
  mm_per_unit: number;
  title: string;
  price_cents: number | null;
  currency: string;
  signed: boolean;
  enforced: { values: number[]; flags: number; selected: number };
}
const vectors = JSON.parse(readFileSync("public/data/link-vectors.json", "utf8")) as {
  public_key: string;
  tampered_b64url: string;
  materials: string[];
  cases: Case[];
};
const strip = (n: Node): Node =>
  n.type === "prim"
    ? { ...n, name: "" }
    : n.type === "op"
      ? { ...n, a: strip(n.a), b: strip(n.b), name: "" }
      : { ...n, child: strip(n.child), name: "" };

describe("link codec agrees with Python", () => {
  it("shares the material palette", () => {
    expect([...MATERIALS]).toEqual(vectors.materials);
  });
  for (const c of vectors.cases) {
    it(`decodes and re-encodes ${c.name}`, () => {
      const payload = unb64url(c.b64url);
      expect(payload.length).toBe(c.bytes);
      const link = decode(payload);
      expect(link.tree).toEqual(strip(c.tree));
      expect(flatParams(link.tree).map((p) => p.value)).toEqual(c.params);
      expect(link.exposed).toEqual(c.exposed);
      expect(link.ratios).toEqual(c.ratios);
      expect([link.materials, link.selected, link.mmPerUnit, link.title]).toEqual([
        c.materials,
        c.selected,
        c.mm_per_unit,
        c.title,
      ]);
      expect([link.priceCents, link.currency, link.signature !== null]).toEqual([
        c.price_cents,
        c.currency,
        c.signed,
      ]);
      expect(b64url(encode(link))).toBe(c.b64url);
      const checked = enforce(link);
      expect(checked.values).toEqual(c.enforced.values);
      expect(checked.flags.length).toBe(c.enforced.flags);
      expect(checked.selected).toBe(c.enforced.selected);
    });
  }
  it("encodes the six-part chair in under 600 bytes", () => {
    const chair = vectors.cases.find((c) => c.name === "chair") as Case;
    expect(chair.bytes).toBeLessThan(600);
    expect(`/c#p=${chair.b64url}`.length).toBeLessThan(1024);
  });
  it("clamps and flags an out-of-range parameter", () => {
    const c = vectors.cases.find((x) => x.name === "out_of_range") as Case;
    const checked = enforce(decode(unb64url(c.b64url)));
    const seat = c.exposed[0] as Case["exposed"][number];
    expect(checked.values[seat.index]).toBe(seat.hi);
    expect(checked.flags[0]).toContain("Seat width");
  });
  it("rejects malformed payloads", () => {
    expect(() => decode(new Uint8Array([2, 0]))).toThrow(/version/);
    const good = unb64url((vectors.cases[0] as Case).b64url);
    expect(() => decode(good.subarray(0, good.length - 1))).toThrow();
    expect(() => unb64url("not base64!")).toThrow();
  });
  it("drops the signature on any customisation", () => {
    const signed = decode(unb64url((vectors.cases.find((c) => c.name === "signed") as Case).b64url));
    const values = flatParams(signed.tree).map((p) => p.value);
    const custom = customise(signed, values);
    expect(custom.signature).toBeNull();
    expect((encode(custom)[1] ?? 0) & 1).toBe(0);
  });
});

describe("signatures", () => {
  const pub = unb64url(vectors.public_key);
  const signed = unb64url((vectors.cases.find((c) => c.name === "signed") as Case).b64url);
  it("verifies a merchant-signed link with WebCrypto", async () => {
    expect(await verify(signed, pub)).toBe("valid");
  });
  it("rejects a tampered link", async () => {
    expect(await verify(unb64url(vectors.tampered_b64url), pub)).toBe("invalid");
  });
  it("reports unsigned links and missing keys", async () => {
    expect(await verify(unb64url((vectors.cases[0] as Case).b64url), pub)).toBe("unsigned");
    expect(await verify(signed, null)).toBe("no-key");
  });
  it("the pinned noble fallback agrees", () => {
    const sig = signed.subarray(signed.length - 64);
    const msg = signed.subarray(0, signed.length - 64);
    expect(ed25519.verify(sig, msg, pub)).toBe(true);
    const bad = unb64url(vectors.tampered_b64url);
    expect(ed25519.verify(bad.subarray(bad.length - 64), bad.subarray(0, bad.length - 64), pub)).toBe(false);
  });
});
