// Enforce a link's declared constraints so it cannot request an impossible product.
import { flatParams } from "../nso";
import type { Link } from "./codec";

export interface Checked {
  values: number[];
  flags: string[];
  selected: number;
}

const g = (v: number) => String(Number(v.toPrecision(6)));

export function enforce(link: Link): Checked {
  const values = flatParams(link.tree).map((p) => p.value);
  const flags: string[] = [];
  for (const e of link.exposed) {
    const v = values[e.index];
    if (v === undefined) throw new Error("exposed parameter out of range");
    const c = Math.min(Math.max(v, e.lo), e.hi);
    if (c !== v) {
      flags.push(`${e.label} clamped to [${g(e.lo)}, ${g(e.hi)}]`);
      values[e.index] = c;
    }
  }
  for (const r of link.ratios) {
    const a = values[r.a];
    const b = values[r.b];
    if (a === undefined || b === undefined) throw new Error("ratio refers to a missing parameter");
    if (b === 0) continue;
    const ratio = a / b;
    if (ratio < r.lo || ratio > r.hi) {
      values[r.a] = b * Math.min(Math.max(ratio, r.lo), r.hi);
      flags.push(`ratio of parameters ${r.a}/${r.b} clamped to [${g(r.lo)}, ${g(r.hi)}]`);
    }
  }
  let selected = link.selected;
  if (!link.materials.includes(selected)) {
    selected = link.materials[0] ?? 0;
    flags.push("material not allowed; replaced");
  }
  return { values, flags, selected };
}
