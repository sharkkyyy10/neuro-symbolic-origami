// Greedy guillotine packing of panels onto standard sheets, with a saw kerf.
export const SHEET = { length: 2440, width: 1220 } as const;

export interface Item {
  id: string;
  length: number; // along the grain
  width: number;
}

export interface Placement {
  id: string;
  sheet: number;
  x: number; // along the sheet length
  y: number;
  length: number; // as placed, along x
  width: number;
  rotated: boolean;
}

export interface Packing {
  placements: Placement[];
  sheets: number;
  oversize: string[];
  waste: number; // 1 - used area / sheet area, over the sheets used
  usedArea: number;
}

interface Free {
  sheet: number;
  x: number;
  y: number;
  w: number;
  h: number;
}

export function pack(
  items: Item[],
  opts: { kerf?: number; allowRotate?: boolean; sheet?: { length: number; width: number } } = {},
): Packing {
  const kerf = opts.kerf ?? 3;
  const sheet = opts.sheet ?? SHEET;
  const order = [...items].sort((a, b) => b.length * b.width - a.length * a.width || b.length - a.length);
  const free: Free[] = [];
  const placements: Placement[] = [];
  const oversize: string[] = [];
  let sheets = 0;
  const fits = (f: Free, l: number, w: number) => l <= f.w && w <= f.h;
  for (const it of order) {
    const options: [number, number, boolean][] = [[it.length, it.width, false]];
    if (opts.allowRotate) options.push([it.width, it.length, true]);
    if (!options.some(([l, w]) => l <= sheet.length && w <= sheet.width)) {
      oversize.push(it.id);
      continue;
    }
    let best: { i: number; l: number; w: number; rot: boolean; score: number } | null = null;
    free.forEach((f, i) => {
      for (const [l, w, rot] of options) {
        if (!fits(f, l, w)) continue;
        const score = Math.min(f.w - l, f.h - w) + f.sheet * 1e7;
        if (!best || score < best.score) best = { i, l, w, rot, score };
      }
    });
    if (!best) {
      free.push({ sheet: sheets, x: 0, y: 0, w: sheet.length, h: sheet.width });
      sheets++;
      const f = free[free.length - 1] as Free;
      for (const [l, w, rot] of options) {
        if (fits(f, l, w)) {
          best = { i: free.length - 1, l, w, rot, score: 0 };
          break;
        }
      }
    }
    const b = best as unknown as { i: number; l: number; w: number; rot: boolean };
    const f = free[b.i] as Free;
    placements.push({ id: it.id, sheet: f.sheet, x: f.x, y: f.y, length: b.l, width: b.w, rotated: b.rot });
    free.splice(b.i, 1);
    // guillotine split along the shorter leftover, keeping the kerf between pieces
    const right = { sheet: f.sheet, x: f.x + b.l + kerf, y: f.y, w: f.w - b.l - kerf, h: b.w };
    const top = { sheet: f.sheet, x: f.x, y: f.y + b.w + kerf, w: f.w, h: f.h - b.w - kerf };
    if (f.w - b.l < f.h - b.w) {
      right.h = b.w;
    } else {
      right.h = f.h;
      top.w = b.l;
    }
    for (const r of [right, top]) if (r.w > 0 && r.h > 0) free.push(r);
  }
  const usedArea = placements.reduce((s, p) => s + p.length * p.width, 0);
  const total = sheets * sheet.length * sheet.width;
  return { placements, sheets, oversize, waste: total ? 1 - usedArea / total : 0, usedArea };
}
