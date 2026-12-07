// Cut list: box-like parts become panels. Thickness is the smallest dimension; the grain runs
// along the longest.
import type { BomLine } from "./bom";

export interface Panel {
  id: string;
  length: number; // along the grain, mm
  width: number;
  thickness: number;
  quantity: number;
  grain: "length";
  material: string;
}

export function cutList(lines: BomLine[]): Panel[] {
  const out: Panel[] = [];
  for (const l of lines) {
    if (l.kind !== "box" && l.kind !== "round_box") continue;
    const [t, w, len] = [l.dims.width ?? 0, l.dims.height ?? 0, l.dims.depth ?? 0].sort((a, b) => a - b);
    out.push({
      id: l.id,
      length: len ?? 0,
      width: w ?? 0,
      thickness: t ?? 0,
      quantity: l.quantity,
      grain: "length",
      material: l.material,
    });
  }
  return out;
}
