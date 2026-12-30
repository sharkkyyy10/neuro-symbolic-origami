// "Will it stand?": mass, centre of mass and tipping angle of the configured product.
import type { Node } from "../nso";
import { analyse, type Physics } from "./physics";

const NS = "http://www.w3.org/2000/svg";

export interface PhysicsRequest {
  tree: Node;
  mmPerUnit: number;
  material: string;
  minTipDeg: number | null;
}

function topView(r: Physics): SVGSVGElement {
  const pts = r.footprintMm;
  const xs = [...pts.map((p) => p[0]), r.comMm[0]];
  const zs = [...pts.map((p) => p[1]), r.comMm[2]];
  const pad = 40;
  const minX = Math.min(...xs) - pad;
  const minZ = Math.min(...zs) - pad;
  const w = Math.max(...xs) + pad - minX;
  const h = Math.max(...zs) + pad - minZ;
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `${minX} ${minZ} ${w} ${h}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Top view: the footprint on the floor and the centre of mass");
  svg.classList.add("topview");
  const poly = document.createElementNS(NS, "polygon");
  poly.setAttribute("points", pts.map((p) => `${p[0]},${p[1]}`).join(" "));
  poly.setAttribute("class", "foot");
  const dot = document.createElementNS(NS, "circle");
  dot.setAttribute("cx", String(r.comMm[0]));
  dot.setAttribute("cy", String(r.comMm[2]));
  dot.setAttribute("r", String(Math.max(w, h) * 0.025));
  dot.setAttribute("class", r.stable ? "com" : "com bad");
  svg.append(poly, dot);
  return svg;
}

export function mountPhysics(
  section: HTMLElement,
  onFlag: (flag: string | null) => void,
): (req: PhysicsRequest) => void {
  section.hidden = false;
  const title = Object.assign(document.createElement("h2"), {
    id: "physics-title",
    textContent: "Will it stand?",
  });
  const body = document.createElement("div");
  body.className = "physics-body";
  const note = Object.assign(document.createElement("p"), {
    className: "note",
    textContent:
      "Computed in your browser from the link: parts treated as solid, voxelised at 64³, resting on their lowest point.",
  });
  section.append(title, body, note);
  let worker: Worker | null = null;
  try {
    worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  } catch {
    worker = null;
  }
  let latest = 0;
  let timer = 0;
  const show = (r: Physics, req: PhysicsRequest) => {
    const verdict = !r.stable
      ? `Falls over as it stands (needs ${(-r.tipAngleDeg).toFixed(1)}° of support it does not have).`
      : `Stands; it tips only when tilted past ${r.tipAngleDeg.toFixed(1)}°.`;
    const fails = req.minTipDeg !== null && r.tipAngleDeg < req.minTipDeg;
    section.dataset.stable = String(r.stable);
    section.dataset.tip = r.tipAngleDeg.toFixed(2);
    section.dataset.ok = String(!fails);
    const dl = document.createElement("dl");
    const rows: [string, string][] = [
      ["Mass", `${r.massKg.toFixed(1)} kg in solid ${req.material}`],
      ["Height", `${Math.round(r.heightMm)} mm`],
      ["Footprint", `${Math.round(r.footprintAreaCm2).toLocaleString("en")} cm²`],
      ["Centre of mass", `${Math.round(r.comMm[1])} mm above the floor`],
      [
        "Tipping angle",
        `${r.tipAngleDeg.toFixed(1)}°${req.minTipDeg !== null ? ` (merchant minimum ${req.minTipDeg}°)` : ""}`,
      ],
    ];
    for (const [k, v] of rows)
      dl.append(
        Object.assign(document.createElement("dt"), { textContent: k }),
        Object.assign(document.createElement("dd"), { textContent: v }),
      );
    const p = Object.assign(document.createElement("p"), { id: "physics-verdict", textContent: verdict });
    body.replaceChildren(topView(r), dl, p);
    onFlag(
      fails
        ? `Tips over at ${r.tipAngleDeg.toFixed(1)}°, below the ${req.minTipDeg}° stability minimum`
        : null,
    );
  };
  return (req: PhysicsRequest) => {
    const id = ++latest;
    clearTimeout(timer);
    timer = window.setTimeout(() => {
      const fallback = () => {
        try {
          show(analyse(req.tree, req.mmPerUnit, req.material), req);
        } catch (e) {
          body.textContent = `Physics unavailable: ${String(e)}`;
        }
      };
      if (!worker) return fallback();
      worker.onmessage = (e: MessageEvent<{ id: number; result?: Physics; error?: string }>) => {
        if (e.data.id !== latest) return; // a newer configuration is already on its way
        if (e.data.result) show(e.data.result, req);
        else body.textContent = `Physics unavailable: ${e.data.error ?? "unknown error"}`;
      };
      worker.onerror = () => {
        worker = null;
        fallback();
      };
      worker.postMessage({ id, tree: req.tree, mmPerUnit: req.mmPerUnit, material: req.material });
    }, 150);
  };
}
