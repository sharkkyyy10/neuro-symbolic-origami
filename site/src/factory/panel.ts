// "Make it": the configured product as a bill of materials, a cut list and a flat-pack layout.
import { type Link, MATERIALS } from "../link/codec";
import { withParams } from "../nso";
import { bom, bomCsv } from "./bom";
import { cutList } from "./cutlist";
import { pack } from "./pack";
import { layoutSvg } from "./svg";

export interface FactoryState {
  link: Link;
  values: number[];
  selected: number;
}

const GRAINLESS = new Set(["white laminate", "powder-coated steel", "brushed aluminium", "terracotta"]);

export function compute(state: FactoryState) {
  const material = MATERIALS[state.selected] ?? "unknown";
  const tree = withParams(state.link.tree, state.values);
  const b = bom(tree, state.link.mmPerUnit, material);
  const panels = cutList(b.lines);
  const items = panels.flatMap((p) =>
    Array.from({ length: p.quantity }, (_, i) => ({
      id: p.quantity > 1 ? `${p.id} #${i + 1}` : p.id,
      length: p.length,
      width: p.width,
    })),
  );
  const packing = pack(items, { kerf: 3, allowRotate: GRAINLESS.has(material) });
  return { material, bom: b, panels, packing, svg: layoutSvg(packing), csv: bomCsv(b.lines) };
}

function table(head: string[], rows: string[][], caption: string): HTMLTableElement {
  const t = document.createElement("table");
  t.className = "results";
  t.createCaption().textContent = caption;
  const hr = t.createTHead().insertRow();
  for (const h of head) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = h;
    hr.append(th);
  }
  const body = t.createTBody();
  for (const r of rows) {
    const tr = body.insertRow();
    for (const c of r) tr.insertCell().textContent = c;
  }
  return t;
}

export function mountFactory(section: HTMLElement, get: () => FactoryState): () => void {
  if (!__MOONSHOT__) return () => {};
  section.hidden = false;
  const h = document.createElement("h2");
  h.id = "factory-title";
  h.textContent = "Make it";
  const intro = document.createElement("p");
  intro.className = "note";
  intro.textContent =
    "Derived from this link alone, in your browser: parts, panels and how they lay out on 2440 × 1220 mm sheets.";
  const body = document.createElement("div");
  section.append(h, intro, body);
  let urls: string[] = [];
  const refresh = () => {
    for (const u of urls) URL.revokeObjectURL(u);
    urls = [];
    const r = compute(get());
    const dims = (d: Record<string, number>) =>
      Object.entries(d)
        .map(([k, v]) => `${k} ${v}`)
        .join(", ");
    const bomT = table(
      ["Part", "Shape", "Dimensions (mm)", "Qty"],
      r.bom.lines.map((l) => [l.id, l.kind, dims(l.dims), String(l.quantity)]),
      `Bill of materials (${r.material})`,
    );
    bomT.id = "bom";
    const cutT = table(
      ["Panel", "Length × width × thickness (mm)", "Qty", "Grain"],
      r.panels.map((p) => [
        p.id,
        `${p.length} × ${p.width} × ${p.thickness}`,
        String(p.quantity),
        "along length",
      ]),
      "Cut list",
    );
    cutT.id = "cutlist";
    const summary = document.createElement("p");
    summary.id = "pack-summary";
    summary.dataset.waste = r.packing.waste.toFixed(4);
    summary.textContent = `${r.packing.placements.length} panels on ${r.packing.sheets} sheet(s); waste ${(r.packing.waste * 100).toFixed(1)}%${r.packing.oversize.length ? `; too large for a sheet: ${r.packing.oversize.join(", ")}` : ""}.`;
    const parsed = new DOMParser().parseFromString(r.svg, "image/svg+xml");
    const broken = parsed.getElementsByTagName("parsererror").length > 0;
    const preview = broken
      ? Object.assign(document.createElement("p"), { textContent: "The layout SVG could not be parsed." })
      : (document.importNode(parsed.documentElement, true) as unknown as HTMLElement);
    preview.id = "layout";
    preview.classList.add("layout");
    preview.setAttribute("role", "img");
    preview.setAttribute("aria-label", summary.textContent);
    preview.dataset.valid = String(!broken);
    const svgUrl = URL.createObjectURL(new Blob([r.svg], { type: "image/svg+xml" }));
    const csvUrl = URL.createObjectURL(new Blob([r.csv], { type: "text/csv" }));
    urls.push(svgUrl, csvUrl);
    const links = document.createElement("p");
    const a1 = Object.assign(document.createElement("a"), {
      href: svgUrl,
      download: "flat-pack.svg",
      textContent: "Download flat-pack SVG",
      id: "download-svg",
    });
    const a2 = Object.assign(document.createElement("a"), {
      href: csvUrl,
      download: "bill-of-materials.csv",
      textContent: "Download bill of materials (CSV)",
    });
    links.append(a1, " · ", a2);
    body.replaceChildren(bomT, cutT, summary, preview, links);
  };
  refresh();
  return refresh;
}
