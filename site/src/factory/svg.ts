// Flat-pack layout as SVG, in millimetres (1 user unit = 1 mm).
import type { Packing } from "./pack";
import { SHEET } from "./pack";

const esc = (s: string) =>
  s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

export function layoutSvg(p: Packing, sheet: { length: number; width: number } = SHEET, gap = 100): string {
  const n = Math.max(1, p.sheets);
  const h = n * sheet.width + (n - 1) * gap;
  const parts: string[] = [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${sheet.length}mm" height="${h}mm" viewBox="0 0 ${sheet.length} ${h}">`,
    `<title>Flat-pack layout: ${p.placements.length} panels on ${p.sheets} sheet(s), waste ${(p.waste * 100).toFixed(1)}%</title>`,
  ];
  for (let s = 0; s < p.sheets; s++) {
    const y0 = s * (sheet.width + gap);
    parts.push(
      `<rect class="sheet" x="0" y="${y0}" width="${sheet.length}" height="${sheet.width}" fill="#FBFAF6" stroke="#1F2328" stroke-width="4"/>`,
    );
  }
  for (const pl of p.placements) {
    const y = pl.sheet * (sheet.width + gap) + pl.y;
    parts.push(
      `<g class="panel" data-id="${esc(pl.id)}"><rect x="${pl.x}" y="${y}" width="${pl.length}" height="${pl.width}" fill="#F3D9C9" stroke="#D9480F" stroke-width="3"/>` +
        `<text x="${pl.x + 12}" y="${y + 48}" font-family="monospace" font-size="40" fill="#1F2328">${esc(pl.id)} ${pl.length}×${pl.width}</text></g>`,
    );
  }
  parts.push("</svg>");
  return parts.join("\n");
}
