// Configurator link codec: the TypeScript twin of src/nso/linkcodec.py (layout documented there).
import { decodeProgram, encodeProgram, flatParams, fromHalf, type Node, toHalf, withParams } from "../nso";

export const VERSION = 1;
export const F_SIGNED = 1;
export const F_PRICE = 2;
export const F_TITLE = 4;
export const MATERIALS = [
  "oak",
  "walnut",
  "birch plywood",
  "white laminate",
  "black ash",
  "powder-coated steel",
  "brushed aluminium",
  "terracotta",
] as const;

export interface Exposed {
  index: number;
  lo: number;
  hi: number;
  label: string;
}
export interface Ratio {
  a: number;
  b: number;
  lo: number;
  hi: number;
}
export interface Link {
  tree: Node;
  exposed: Exposed[];
  ratios: Ratio[];
  materials: number[];
  selected: number;
  mmPerUnit: number;
  title: string;
  priceCents: number | null;
  currency: string;
  /** Stability constraint: the product must stand when tilted this far (degrees). */
  minTipDeg: number | null;
  signature: Uint8Array | null;
}

export function b64url(data: Uint8Array): string {
  let bin = "";
  for (const b of data) bin += String.fromCharCode(b);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export function unb64url(text: string): Uint8Array {
  if (!/^[A-Za-z0-9_-]*$/.test(text)) throw new Error("not base64url");
  const pad = "=".repeat((4 - (text.length % 4)) % 4);
  const bin = atob(text.replace(/-/g, "+").replace(/_/g, "/") + pad);
  return Uint8Array.from(bin, (c) => c.charCodeAt(0));
}

const enc = new TextEncoder();
const dec = new TextDecoder("utf-8", { fatal: true });

/** Every byte except the signature. */
export function body(link: Link, signed = link.signature !== null): Uint8Array {
  const out: number[] = [];
  const u16 = (v: number) => out.push(v & 0xff, (v >>> 8) & 0xff);
  const f16 = (v: number) => u16(toHalf(v));
  const text = (s: string) => {
    const raw = enc.encode(s);
    if (raw.length > 255) throw new Error("text too long");
    out.push(raw.length, ...raw);
  };
  const flags =
    (link.priceCents !== null ? F_PRICE : 0) | (link.title ? F_TITLE : 0) | (signed ? F_SIGNED : 0);
  out.push(VERSION, flags, ...encodeProgram(link.tree));
  out.push(link.exposed.length);
  for (const e of link.exposed) {
    u16(e.index);
    f16(e.lo);
    f16(e.hi);
    text(e.label);
  }
  out.push(link.ratios.length + (link.minTipDeg !== null ? 1 : 0));
  for (const r of link.ratios) {
    out.push(1);
    u16(r.a);
    u16(r.b);
    f16(r.lo);
    f16(r.hi);
  }
  if (link.minTipDeg !== null) {
    out.push(2);
    f16(link.minTipDeg);
  }
  if (!link.materials.includes(link.selected)) throw new Error("selected material is not allowed");
  out.push(link.materials.length, ...link.materials, link.selected);
  u16(link.mmPerUnit);
  if (link.title) text(link.title);
  if (link.priceCents !== null) {
    const p = link.priceCents;
    out.push(
      p & 0xff,
      (p >>> 8) & 0xff,
      (p >>> 16) & 0xff,
      (p >>> 24) & 0xff,
      ...enc.encode(link.currency.slice(0, 3)),
    );
  }
  return Uint8Array.from(out);
}

export function encode(link: Link): Uint8Array {
  const b = body(link);
  if (!link.signature) return b;
  const out = new Uint8Array(b.length + 64);
  out.set(b);
  out.set(link.signature, b.length);
  return out;
}

export const MAX_PAYLOAD = 4096; // a product is a few hundred bytes; larger is hostile or broken
export const MAX_MAGNITUDE = 16; // model units; shapes live in [-1, 1]^3

export function decode(payload: Uint8Array): Link {
  if (payload.length > MAX_PAYLOAD) throw new Error(`link payload larger than ${MAX_PAYLOAD} bytes`);
  if (payload.length < 2 || payload[0] !== VERSION) throw new Error("unsupported link version");
  const flags = payload[1] ?? 0;
  const { node, end } = decodeProgram(payload, 2);
  if (flatParams(node).some((p) => Math.abs(p.value) > MAX_MAGNITUDE))
    throw new Error("implausible parameter magnitude");
  let pos = end;
  const take = (n: number) => {
    if (pos + n > payload.length) throw new Error("truncated link");
    const out = payload.subarray(pos, pos + n);
    pos += n;
    return out;
  };
  const u8 = () => take(1)[0] ?? 0;
  const u16 = () => {
    const b = take(2);
    return (b[0] ?? 0) | ((b[1] ?? 0) << 8);
  };
  const f16 = () => {
    const v = fromHalf(u16());
    if (!Number.isFinite(v)) throw new Error("non-finite value in link");
    return v;
  };
  const text = () => dec.decode(take(u8()));
  const exposed: Exposed[] = [];
  for (let i = 0, n = u8(); i < n; i++) exposed.push({ index: u16(), lo: f16(), hi: f16(), label: text() });
  const ratios: Ratio[] = [];
  let minTipDeg: number | null = null;
  for (let i = 0, n = u8(); i < n; i++) {
    const kind = u8();
    if (kind === 1) ratios.push({ a: u16(), b: u16(), lo: f16(), hi: f16() });
    else if (kind === 2 && minTipDeg === null) {
      minTipDeg = f16();
      if (minTipDeg < 0 || minTipDeg > 89) throw new Error("stability angle out of range");
    } else throw new Error("unknown or repeated constraint kind");
  }
  const materials = Array.from(take(u8()));
  const selected = u8();
  const mmPerUnit = u16();
  const title = flags & F_TITLE ? text() : "";
  let priceCents: number | null = null;
  let currency = "EUR";
  if (flags & F_PRICE) {
    const b = take(4);
    priceCents = ((b[0] ?? 0) | ((b[1] ?? 0) << 8) | ((b[2] ?? 0) << 16)) + (b[3] ?? 0) * 2 ** 24;
    currency = dec.decode(take(3));
  }
  const signature = flags & F_SIGNED ? take(64).slice() : null;
  if (pos !== payload.length) throw new Error("trailing bytes in link");
  const n = flatParams(node).length;
  const ok = (i: number) => i >= 0 && i < n;
  if (exposed.some((e) => !ok(e.index)) || ratios.some((r) => !ok(r.a) || !ok(r.b))) {
    throw new Error("constraint refers to a missing parameter");
  }
  if (!materials.length || materials.some((m) => m >= MATERIALS.length) || selected >= MATERIALS.length) {
    throw new Error("unknown material");
  }
  return {
    tree: node,
    exposed,
    ratios,
    materials,
    selected,
    mmPerUnit,
    title,
    priceCents,
    currency,
    minTipDeg,
    signature,
  };
}

/** A customised variant: new parameter values, and no signature (the merchant did not issue it). */
export function customise(link: Link, values: ArrayLike<number>, selected = link.selected): Link {
  return { ...link, tree: withParams(link.tree, values), selected, signature: null };
}
