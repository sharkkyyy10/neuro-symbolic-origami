// Bill of materials: every primitive copy that adds material is a part with final dimensions.
import { DIM_NAMES, type Kind, type Node } from "../nso";

export interface Part {
  id: string;
  kind: Kind;
  /** Full dimensions in millimetres, named as in the program (width, height, radius ...). */
  dims: Record<string, number>;
  /** World position of this copy's centre, millimetres. */
  position: [number, number, number];
  material: string;
}

export interface BomLine {
  id: string;
  kind: Kind;
  dims: Record<string, number>;
  quantity: number;
  material: string;
}

export interface Cut {
  kind: Kind;
  dims: Record<string, number>;
  quantity: number;
}

const round = (v: number) => Math.round(v * 2) / 2; // half-millimetre

/** Walk the tree, expanding mirrors and repeats; parts add material, cuts remove it. */
export function instances(root: Node, mmPerUnit: number, material: string): { parts: Part[]; cuts: Part[] } {
  const parts: Part[] = [];
  const cuts: Part[] = [];
  // unnamed parts are lettered by shape and size, so identical parts share a name and group together
  const letters = new Map<string, string>();
  const go = (n: Node, adding: boolean, copies: ((p: number[]) => number[])[]): void => {
    if (n.type === "prim") {
      const dims: Record<string, number> = {};
      DIM_NAMES[n.kind].forEach((d, i) => {
        dims[d] = round(Math.abs(n.dims[i] ?? 0) * mmPerUnit);
      });
      const sig = `${n.kind}|${JSON.stringify(dims)}`;
      if (!letters.has(sig)) letters.set(sig, String.fromCharCode(65 + (letters.size % 26)));
      const id = n.name || `${n.kind.replace("_", " ")} ${letters.get(sig)}`;
      for (const t of copies) {
        const p = t([...n.pos]);
        const position: [number, number, number] = [
          round((p[0] ?? 0) * mmPerUnit),
          round((p[1] ?? 0) * mmPerUnit),
          round((p[2] ?? 0) * mmPerUnit),
        ];
        (adding ? parts : cuts).push({ id, kind: n.kind, dims, position, material });
      }
      return;
    }
    if (n.type === "op") {
      go(n.a, adding, copies);
      go(n.b, n.kind === "diff" ? !adding : adding, copies);
      return;
    }
    if (n.type === "mirror") {
      const flip = (p: number[]) => {
        const q = [...p];
        q[n.axis] = 2 * n.offset - (q[n.axis] ?? 0);
        return q;
      };
      go(
        n.child,
        adding,
        copies.flatMap((t) => [t, (p: number[]) => flip(t(p))]),
      );
      return;
    }
    const [u, v] = n.axis === 0 ? [1, 2] : n.axis === 1 ? [0, 2] : [0, 1];
    const rots = Array.from({ length: n.n }, (_, i) => (p: number[]) => {
      const a = (2 * Math.PI * i) / n.n;
      const q = [...p];
      q[u] = (p[u] ?? 0) * Math.cos(a) - (p[v] ?? 0) * Math.sin(a);
      q[v] = (p[u] ?? 0) * Math.sin(a) + (p[v] ?? 0) * Math.cos(a);
      return q;
    });
    go(
      n.child,
      adding,
      copies.flatMap((t) => rots.map((r) => (p: number[]) => r(t(p)))),
    );
  };
  go(root, true, [(p) => p]);
  return { parts, cuts };
}

function group<T extends { id: string; kind: Kind; dims: Record<string, number> }>(
  items: T[],
): (T & { quantity: number })[] {
  const map = new Map<string, T & { quantity: number }>();
  for (const it of items) {
    const key = `${it.id}|${it.kind}|${JSON.stringify(it.dims)}`;
    const g = map.get(key);
    if (g) g.quantity++;
    else map.set(key, { ...it, quantity: 1 });
  }
  return [...map.values()];
}

export function bom(root: Node, mmPerUnit: number, material: string): { lines: BomLine[]; cuts: Cut[] } {
  const { parts, cuts } = instances(root, mmPerUnit, material);
  return {
    lines: group(parts).map(({ id, kind, dims, quantity }) => ({ id, kind, dims, quantity, material })),
    cuts: group(cuts.map((c) => ({ ...c, id: "" }))).map(({ kind, dims, quantity }) => ({
      kind,
      dims,
      quantity,
    })),
  };
}

export function bomCsv(lines: BomLine[]): string {
  const rows = [["part", "shape", "dimensions_mm", "quantity", "material"]];
  for (const l of lines) {
    const d = Object.entries(l.dims)
      .map(([k, v]) => `${k} ${v}`)
      .join("; ");
    rows.push([l.id, l.kind, d, String(l.quantity), l.material]);
  }
  return `${rows.map((r) => r.map((c) => (/[",\n]/.test(c) ? `"${c.replace(/"/g, '""')}"` : c)).join(",")).join("\n")}\n`;
}
