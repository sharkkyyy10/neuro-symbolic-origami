// The interactive figure: the compressed file *is* the model, so its parameters are sliders.
import type { ParamMeta, ProgramEntry } from "./data";
import { motionAllowed } from "./motion";
import { base64ToBytes, type Node, quantize } from "./nso";
import { Raymarcher } from "./render/raymarch";

const fmt = (v: number) => (Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(3));
const AXES = ["x", "y", "z"];

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs: Record<string, string> = {},
  text?: string,
): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}

export function describeNode(n: Node): string {
  if (n.type === "prim") {
    const axis = n.axis === 1 ? "" : ` along ${AXES[n.axis]}`;
    return `${n.kind.replace("_", " ")}${axis}${n.rot ? ", rotated" : ""}`;
  }
  if (n.type === "op")
    return `${n.k !== null ? "smooth " : ""}${n.kind === "inter" ? "intersection" : n.kind === "diff" ? "difference" : "union"}`;
  if (n.type === "mirror") return `mirror across ${AXES[n.axis]}`;
  return `${n.n} copies around ${AXES[n.axis]}`;
}

function treeView(n: Node): HTMLElement {
  const li = el("li");
  const label = el("span", { class: "node-kind" }, describeNode(n));
  li.append(label);
  if (n.name) li.append(" ", el("code", {}, n.name));
  const kids = n.type === "op" ? [n.a, n.b] : n.type === "prim" ? [] : [n.child];
  if (kids.length) {
    const ul = el("ul");
    for (const k of kids) ul.append(treeView(k));
    li.append(ul);
  }
  return li;
}

export function residualTexture(entry: ProgramEntry): Int8Array {
  const raw = base64ToBytes(entry.residual.b64);
  return new Int8Array(raw.buffer, raw.byteOffset, raw.byteLength);
}

export class Figure {
  private rm: Raymarcher | null = null;
  private entry: ProgramEntry | null = null;
  private values: number[] = [];
  private spinning = false;
  private frame = 0;
  private pending = false;
  readonly canvas: HTMLCanvasElement;
  private panel: HTMLElement;
  private badge: HTMLElement;
  private tree: HTMLElement;
  private toggle: HTMLInputElement;
  private toggleNote: HTMLElement;
  private gallery: HTMLElement;
  private download: HTMLAnchorElement;
  private status: HTMLElement;

  constructor(
    root: HTMLElement,
    private programs: ProgramEntry[],
  ) {
    root.classList.add("figure");
    const stage = el("div", { class: "stage" });
    this.canvas = el("canvas", {
      id: "viewport",
      tabindex: "0",
      role: "img",
      "aria-label": "Raymarched render of the selected shape. Drag or use arrow keys to orbit.",
    });
    this.badge = el("p", { id: "size-badge", class: "badge", "aria-live": "polite" });
    this.status = el("p", { class: "status", role: "status" });
    stage.append(this.canvas, this.badge, this.status);
    this.gallery = el("div", { class: "gallery", role: "group", "aria-label": "Choose a shape" });
    const left = el("div", { class: "figure-left" });
    left.append(stage, this.gallery);

    const right = el("div", { class: "figure-right" });
    const head = el("h3", { class: "panel-title" }, "Parameters");
    this.panel = el("div", { class: "params", id: "params" });
    const tl = el("label", { class: "toggle" });
    this.toggle = el("input", { type: "checkbox", id: "residual-toggle" });
    this.toggleNote = el("span");
    tl.append(this.toggle, this.toggleNote);
    const details = el("details", { class: "tree" });
    details.append(el("summary", {}, "Program tree"));
    this.tree = el("ul", { class: "tree-root" });
    details.append(this.tree);
    this.download = el("a", { class: "download", download: "shape.nso" }, "Download this .nso file");
    right.append(head, this.panel, tl, details, this.download);
    root.append(left, right);

    for (const p of programs) {
      const b = el("button", { type: "button", "data-id": p.id, "aria-pressed": "false" }, p.title);
      b.addEventListener("click", () => {
        this.stopSpin();
        this.select(p.id);
      });
      this.gallery.append(b);
    }
    this.toggle.addEventListener("change", () => {
      if (!this.rm) return;
      this.rm.useResidual = this.toggle.checked;
      this.updateToggleNote();
      this.requestRender();
    });
    this.bindOrbit();
    try {
      this.rm = new Raymarcher(this.canvas);
    } catch (e) {
      this.status.textContent = `This figure needs WebGL2, which is unavailable here (${String(e)}).`;
    }
    new ResizeObserver(() => this.requestRender()).observe(this.canvas);
  }

  select(id: string): void {
    const entry = this.programs.find((p) => p.id === id);
    if (!entry) return;
    this.entry = entry;
    this.values = entry.params.map((p) => p.value);
    for (const b of this.gallery.querySelectorAll("button")) {
      b.setAttribute("aria-pressed", String(b.dataset.id === id));
    }
    this.badge.textContent = `This ${entry.title.toLowerCase()} is ${entry.bytes} bytes (${entry.bytes_unnamed} without part names)`;
    this.badge.dataset.bytes = String(entry.bytes);
    this.badge.dataset.id = entry.id;
    this.tree.replaceChildren(treeView(entry.tree));
    this.buildPanel(entry.params);
    const blob = new Blob([base64ToBytes(entry.nso_b64) as Uint8Array<ArrayBuffer>], {
      type: "application/octet-stream",
    });
    this.download.href = URL.createObjectURL(blob);
    this.download.download = `${entry.id}.nso`;
    this.toggle.checked = false;
    this.updateToggleNote();
    if (this.rm) {
      try {
        this.rm.setShader(entry.glsl, this.values);
        this.rm.setResidual({
          res: entry.residual.res,
          scale: entry.residual.scale,
          data: residualTexture(entry),
        });
        this.rm.useResidual = false;
        this.status.textContent = "";
      } catch (e) {
        this.status.textContent = `Shader error: ${String(e)}`;
      }
    }
    this.requestRender();
  }

  private updateToggleNote(): void {
    const e = this.entry;
    if (!e) return;
    const iou = this.toggle.checked ? e.iou_residual : e.iou_program;
    this.toggleNote.textContent = ` Add the correction grid (+${e.bytes_with_residual - e.bytes_unnamed} bytes). IoU ${iou.toFixed(3)}`;
  }

  private buildPanel(params: ParamMeta[]): void {
    const groups = new Map<string, ParamMeta[]>();
    for (const p of params) {
      const node = p.label.split(".")[0] ?? p.label;
      const g = groups.get(node) ?? [];
      g.push(p);
      groups.set(node, g);
    }
    this.panel.replaceChildren();
    for (const [node, ps] of groups) {
      const fs = el("fieldset");
      fs.append(el("legend", {}, node));
      for (const p of ps) {
        const id = `p-${p.index}`;
        const row = el("div", { class: "param" });
        const name = p.label.split(".").slice(1).join(".");
        const lab = el("label", { for: id }, name);
        const out = el("output", { for: id, class: "mono" }, fmt(p.value));
        const input = el("input", {
          id,
          type: "range",
          min: String(p.min),
          max: String(p.max),
          step: String((p.max - p.min) / 500),
          value: String(p.value),
          "data-path": p.path,
          "aria-label": `${node} ${name}`,
        });
        input.addEventListener("input", () => {
          this.stopSpin();
          const v = quantize(Number(input.value));
          this.values[p.index] = v;
          out.textContent = fmt(v);
          this.rm?.setValue(p.index, v);
          this.requestRender();
        });
        row.append(lab, input, out);
        fs.append(row);
      }
      this.panel.append(fs);
    }
  }

  private bindOrbit(): void {
    let drag: { x: number; y: number } | null = null;
    this.canvas.addEventListener("pointerdown", (e) => {
      this.stopSpin();
      drag = { x: e.clientX, y: e.clientY };
      this.canvas.setPointerCapture(e.pointerId);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (!drag || !this.rm) return;
      this.orbit((e.clientX - drag.x) * 0.01, (e.clientY - drag.y) * 0.01);
      drag = { x: e.clientX, y: e.clientY };
    });
    this.canvas.addEventListener("pointerup", () => {
      drag = null;
    });
    this.canvas.addEventListener("keydown", (e) => {
      const step = 0.12;
      const moves: Record<string, [number, number]> = {
        ArrowLeft: [-step, 0],
        ArrowRight: [step, 0],
        ArrowUp: [0, -step],
        ArrowDown: [0, step],
      };
      const m = moves[e.key];
      if (!m) return;
      e.preventDefault();
      this.stopSpin();
      this.orbit(m[0], m[1]);
    });
  }

  private orbit(dYaw: number, dPitch: number): void {
    if (!this.rm) return;
    const c = this.rm.camera;
    c.yaw -= dYaw;
    c.pitch = Math.min(1.2, Math.max(0.02, c.pitch + dPitch));
    this.requestRender();
  }

  startSpin(): void {
    if (!motionAllowed() || !this.rm) return;
    this.spinning = true;
    let last = performance.now();
    const tick = (t: number) => {
      if (!this.spinning || !this.rm) return;
      this.rm.camera.yaw += (t - last) * 0.00015;
      last = t;
      this.draw();
      this.frame = requestAnimationFrame(tick);
    };
    this.frame = requestAnimationFrame(tick);
  }

  stopSpin(): void {
    this.spinning = false;
    cancelAnimationFrame(this.frame);
  }

  requestRender(): void {
    if (this.pending || this.spinning) return;
    this.pending = true;
    requestAnimationFrame(() => {
      this.pending = false;
      this.draw();
    });
  }

  draw(): void {
    if (!this.rm) return;
    const r = this.canvas.getBoundingClientRect();
    this.rm.resize(r.width, r.height);
    this.rm.render();
    this.canvas.dataset.frames = String(Number(this.canvas.dataset.frames ?? "0") + 1);
  }
}
