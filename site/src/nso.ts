// Programs: tree types, the flat parameter order, float16, and the .nso program encoding.
// Mirrors src/nso/program.py and src/nso/container.py; tests pin both against Python output.

export const KINDS = ["sphere", "box", "round_box", "cylinder", "capsule", "torus", "cone"] as const;
export type Kind = (typeof KINDS)[number];
export const OP_KINDS = ["union", "inter", "diff"] as const;
export type OpKind = (typeof OP_KINDS)[number];

export const DIM_NAMES: Record<Kind, readonly string[]> = {
  sphere: ["radius"],
  box: ["width", "height", "depth"],
  round_box: ["width", "height", "depth", "radius"],
  cylinder: ["radius", "height"],
  capsule: ["radius", "length"],
  torus: ["major", "minor"],
  cone: ["r_bottom", "r_top", "height"],
};

export interface Prim {
  type: "prim";
  kind: Kind;
  dims: number[];
  pos: [number, number, number];
  rot: [number, number, number] | null;
  axis: number;
  name: string;
}
export interface Op {
  type: "op";
  kind: OpKind;
  k: number | null;
  a: Node;
  b: Node;
  name: string;
}
export interface Mirror {
  type: "mirror";
  axis: number;
  offset: number;
  child: Node;
  name: string;
}
export interface Repeat {
  type: "repeat";
  axis: number;
  n: number;
  child: Node;
  name: string;
}
export type Node = Prim | Op | Mirror | Repeat;

export type ParamKind = "length" | "position" | "angle" | "blend" | "offset";
export interface FlatParam {
  node: Node;
  name: string;
  kind: ParamKind;
  value: number;
}

const AXES = ["x", "y", "z"];

/** Parameters in the exact flat order used by the Python evaluator and the shaders. */
export function flatParams(node: Node, out: FlatParam[] = []): FlatParam[] {
  if (node.type === "prim") {
    DIM_NAMES[node.kind].forEach((n, i) => {
      out.push({ node, name: n, kind: "length", value: node.dims[i] ?? 0 });
    });
    node.pos.forEach((v, i) => {
      out.push({ node, name: AXES[i] ?? "x", kind: "position", value: v });
    });
    if (node.rot) {
      node.rot.forEach((v, i) => {
        out.push({ node, name: `r${AXES[i]}`, kind: "angle", value: v });
      });
    }
  } else if (node.type === "op") {
    flatParams(node.a, out);
    flatParams(node.b, out);
    if (node.k !== null) out.push({ node, name: "k", kind: "blend", value: node.k });
  } else if (node.type === "mirror") {
    flatParams(node.child, out);
    out.push({ node, name: "offset", kind: "offset", value: node.offset });
  } else {
    flatParams(node.child, out);
  }
  return out;
}

/** A deep copy of ``node`` with its flat parameters replaced by ``values``. */
export function withParams(node: Node, values: ArrayLike<number>): Node {
  let i = 0;
  const take = () => {
    const v = values[i++];
    if (v === undefined) throw new Error("not enough parameter values");
    return v;
  };
  const go = (n: Node): Node => {
    if (n.type === "prim") {
      const dims = n.dims.map(() => take());
      const pos: [number, number, number] = [take(), take(), take()];
      const rot: [number, number, number] | null = n.rot ? [take(), take(), take()] : null;
      return { ...n, dims, pos, rot };
    }
    if (n.type === "op") {
      const a = go(n.a);
      const b = go(n.b);
      return { ...n, a, b, k: n.k === null ? null : take() };
    }
    if (n.type === "mirror") {
      const child = go(n.child);
      return { ...n, child, offset: take() };
    }
    return { ...n, child: go(n.child) };
  };
  const out = go(node);
  if (i !== values.length) throw new Error(`expected ${i} parameter values, got ${values.length}`);
  return out;
}

export function walk(node: Node, out: Node[] = []): Node[] {
  out.push(node);
  if (node.type === "op") {
    walk(node.a, out);
    walk(node.b, out);
  } else if (node.type === "mirror" || node.type === "repeat") {
    walk(node.child, out);
  }
  return out;
}

// ---------------------------------------------------------------- float16

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** Round-to-nearest-even float32 -> float16 bits. */
export function toHalf(value: number): number {
  f32[0] = value;
  const x = u32[0] ?? 0;
  const sign = (x >>> 16) & 0x8000;
  let exp = (x >>> 23) & 0xff;
  let mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  exp = exp - 127 + 15;
  if (exp >= 0x1f) return sign | 0x7c00;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - exp;
    let half = mant >>> shift;
    const rem = mant & ((1 << shift) - 1);
    const mid = 1 << (shift - 1);
    if (rem > mid || (rem === mid && half & 1)) half++;
    return sign | half;
  }
  let half = sign | (exp << 10) | (mant >>> 13);
  const rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && half & 1)) half++;
  return half;
}

export function fromHalf(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >>> 10) & 0x1f;
  const mant = h & 0x3ff;
  if (exp === 0) return sign * 2 ** -14 * (mant / 1024);
  if (exp === 0x1f) return mant ? Number.NaN : sign * Number.POSITIVE_INFINITY;
  return sign * 2 ** (exp - 15) * (1 + mant / 1024);
}

export const quantize = (v: number): number => fromHalf(toHalf(v));

// ---------------------------------------------------------------- program bytes

export function encodeProgram(node: Node): Uint8Array {
  const out: number[] = [];
  const f16 = (vals: number[]) => {
    for (const v of vals) {
      if (!Number.isFinite(v) || Math.abs(v) > 65504) throw new Error("parameter outside the float16 range");
      const h = toHalf(v);
      out.push(h & 0xff, h >>> 8);
    }
  };
  const go = (n: Node) => {
    if (n.type === "prim") {
      out.push((KINDS.indexOf(n.kind) << 3) | (n.axis << 1) | (n.rot ? 1 : 0));
      f16([...n.dims, ...n.pos, ...(n.rot ?? [])]);
    } else if (n.type === "op") {
      out.push(0x40 | (OP_KINDS.indexOf(n.kind) << 4) | (n.k !== null ? 0x08 : 0));
      if (n.k !== null) f16([n.k]);
      go(n.a);
      go(n.b);
    } else if (n.type === "mirror") {
      out.push(0x80 | (n.axis << 4));
      f16([n.offset]);
      go(n.child);
    } else {
      out.push(0xc0 | (n.axis << 4), n.n);
      go(n.child);
    }
  };
  go(node);
  return Uint8Array.from(out);
}

export const MAX_NODES = 4096;

export function decodeProgram(data: Uint8Array, start = 0): { node: Node; end: number } {
  let pos = start;
  let count = 0;
  const u8 = () => {
    const v = data[pos];
    if (v === undefined) throw new Error("truncated program");
    pos++;
    return v;
  };
  const f16 = (n: number) => {
    const vals: number[] = [];
    for (let i = 0; i < n; i++) {
      const lo = u8();
      const hi = u8();
      const v = fromHalf(lo | (hi << 8));
      if (!Number.isFinite(v)) throw new Error("non-finite parameter");
      vals.push(v);
    }
    return vals;
  };
  const axisOf = (bits: number) => {
    if (bits > 2) throw new Error("bad axis");
    return bits;
  };
  const go = (depth: number): Node => {
    if (++count > MAX_NODES || depth > 256) throw new Error("program too large");
    const op = u8();
    const t = op >> 6;
    if (t === 0) {
      const kind = KINDS[(op >> 3) & 7];
      if (!kind) throw new Error("bad primitive kind");
      const axis = axisOf((op >> 1) & 3);
      const nd = DIM_NAMES[kind].length;
      const v = f16(nd + 3 + (op & 1 ? 3 : 0));
      const at = (i: number) => v[i] ?? 0;
      return {
        type: "prim",
        kind,
        dims: v.slice(0, nd),
        pos: [at(nd), at(nd + 1), at(nd + 2)],
        rot: op & 1 ? [at(nd + 3), at(nd + 4), at(nd + 5)] : null,
        axis,
        name: "",
      };
    }
    if (t === 1) {
      const kind = OP_KINDS[(op >> 4) & 3];
      if (!kind) throw new Error("bad operation");
      const k = op & 0x08 ? (f16(1)[0] ?? 0) : null;
      const a = go(depth + 1);
      const b = go(depth + 1);
      return { type: "op", kind, k, a, b, name: "" };
    }
    const axis = axisOf((op >> 4) & 3);
    if (t === 2) {
      const offset = f16(1)[0] ?? 0;
      return { type: "mirror", axis, offset, child: go(depth + 1), name: "" };
    }
    const n = u8();
    if (n < 2 || n > 64) throw new Error("bad repeat count");
    return { type: "repeat", axis, n, child: go(depth + 1), name: "" };
  };
  const node = go(0);
  return { node, end: pos };
}

export function base64ToBytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
