import "@fontsource/newsreader/400.css";
import "@fontsource/newsreader/600.css";
import "@fontsource/ibm-plex-mono/400.css";
import "./styles.css";
import { mountFactory } from "./factory/panel";
import { b64url, customise, decode, encode, type Link, MATERIALS, unb64url } from "./link/codec";
import { enforce } from "./link/constraints";
import { verify } from "./link/verify";
import { initMotion } from "./motion";
import { flatParams, quantize, withParams } from "./nso";
import { mountPhysics } from "./physics/panel";
import { compileProgram } from "./render/compile";
import { Raymarcher } from "./render/raymarch";

initMotion();

export const MATERIAL_COLORS: Record<number, [number, number, number]> = {
  0: [0.78, 0.63, 0.4],
  1: [0.42, 0.27, 0.16],
  2: [0.89, 0.79, 0.6],
  3: [0.93, 0.92, 0.89],
  4: [0.17, 0.16, 0.16],
  5: [0.36, 0.4, 0.44],
  6: [0.73, 0.75, 0.77],
  7: [0.75, 0.39, 0.25],
};

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

function parseHash(): { p: string | null; k: string | null } {
  const h = new URLSearchParams(location.hash.slice(1));
  return { p: h.get("p"), k: h.get("k") };
}

async function defaultPayload(): Promise<string> {
  const v = (await (await fetch("/data/link-vectors.json")).json()) as {
    cases: { name: string; b64url: string }[];
  };
  return v.cases.find((c) => c.name === "chair")?.b64url ?? "";
}

async function main(): Promise<void> {
  const hash = parseHash();
  const payloadText = hash.p ?? (await defaultPayload());
  const payload = unb64url(payloadText);
  const original = decode(payload);
  const key = hash.k ? unb64url(hash.k) : null;
  const verdict = await verify(payload, key);
  const checked = enforce(original);
  let values = checked.values;
  let selected = checked.selected;
  let current: Link = customise(original, values, selected);
  const pristine = checked.flags.length === 0;
  if (pristine) current = original; // keep the merchant's signature until something changes

  $("product-title").textContent = original.title || "Configurator";
  document.title = `Neuro-Symbolic Origami · ${original.title || "configurator"}`;
  const sig = $("signature");
  const price =
    original.priceCents !== null
      ? new Intl.NumberFormat("en", { style: "currency", currency: original.currency }).format(
          original.priceCents / 100,
        )
      : "";
  const describe = (custom: boolean) => {
    if (custom && verdict !== "unsigned") return "Customised: no longer the merchant's signed quote.";
    if (verdict === "valid")
      return `Signed by the merchant${price ? ` at ${price}` : ""}. Signature verified in your browser.`;
    if (verdict === "invalid")
      return "Signature does not match: this link was altered or forged. No price is shown.";
    if (verdict === "no-key")
      return "This link carries a signature, but no merchant key was given to check it.";
    return price ? `${price} (unsigned)` : "Unsigned configuration.";
  };
  sig.textContent = describe(!pristine);
  sig.dataset.verdict = pristine ? verdict : "custom";

  const flags = $("flags");
  const showFlags = (list: string[]) => {
    flags.replaceChildren(
      ...list.map((f) => Object.assign(document.createElement("li"), { textContent: f })),
    );
    flags.dataset.count = String(list.length);
  };
  let constraintFlags = checked.flags;
  let physicsFlag: string | null = null;
  const renderFlags = () => showFlags(physicsFlag ? [...constraintFlags, physicsFlag] : constraintFlags);
  renderFlags();
  const refreshPhysics = mountPhysics($("physics"), (flag) => {
    physicsFlag = flag;
    renderFlags();
  });

  const canvas = $<HTMLCanvasElement>("viewport");
  let rm: Raymarcher | null = null;
  try {
    rm = new Raymarcher(canvas);
    rm.camera = { yaw: 0.75, pitch: 0.3, distance: 3.4 };
    rm.setShader(compileProgram(original.tree).source, values);
  } catch (e) {
    $("link-size").textContent = `WebGL2 unavailable: ${String(e)}`;
  }
  const draw = () => {
    if (!rm) return;
    rm.accent = MATERIAL_COLORS[selected] ?? [0.6, 0.6, 0.6];
    const r = canvas.getBoundingClientRect();
    rm.resize(r.width, r.height);
    rm.setValues(values);
    rm.render();
    canvas.dataset.frames = String(Number(canvas.dataset.frames ?? "0") + 1);
  };
  let pending = false;
  const requestDraw = () => {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => {
      pending = false;
      draw();
    });
  };

  let refreshFactory = () => {};
  const sync = (changed: boolean) => {
    if (changed) {
      current = customise(original, values, selected);
      sig.textContent = describe(true);
      sig.dataset.verdict = "custom";
      constraintFlags = enforce(current).flags;
      renderFlags();
    }
    const bytes = encode(current);
    const frag = `p=${b64url(bytes)}${hash.k ? `&k=${hash.k}` : ""}`;
    if (location.hash.slice(1) !== frag) history.replaceState(null, "", `#${frag}`);
    $("link-size").textContent = `This product is ${bytes.length} bytes of link`;
    $("link-size").dataset.bytes = String(bytes.length);
    $("embed-code").textContent =
      `<iframe src="${location.origin}/c#${frag}" width="720" height="560" style="border:0" title="${original.title || "Product configurator"}"></iframe>`;
    refreshFactory();
    refreshPhysics({
      tree: withParams(original.tree, values),
      mmPerUnit: original.mmPerUnit,
      material: MATERIALS[selected] ?? "oak",
      minTipDeg: original.minTipDeg,
    });
    requestDraw();
  };

  const panel = $("cfg-params");
  const names = flatParams(original.tree);
  for (const e of original.exposed) {
    const row = document.createElement("div");
    row.className = "param";
    const id = `cfg-${e.index}`;
    const label = Object.assign(document.createElement("label"), { htmlFor: id, textContent: e.label });
    const out = Object.assign(document.createElement("output"), { className: "mono" });
    const input = Object.assign(document.createElement("input"), {
      id,
      type: "range",
      min: String(e.lo),
      max: String(e.hi),
      step: String((e.hi - e.lo) / 200),
      value: String(values[e.index]),
    });
    input.dataset.index = String(e.index);
    input.dataset.param = names[e.index]?.name ?? "";
    const fmt = (v: number) =>
      names[e.index]?.kind === "angle" ? `${((v * 180) / Math.PI).toFixed(1)}°` : v.toFixed(3);
    out.textContent = fmt(values[e.index] ?? 0);
    input.addEventListener("input", () => {
      values = [...values];
      values[e.index] = quantize(Number(input.value));
      const re = enforce(customise(original, values, selected));
      values = re.values;
      out.textContent = fmt(values[e.index] ?? 0);
      sync(true);
    });
    row.append(label, input, out);
    panel.append(row);
  }

  const mats = $("materials");
  for (const m of original.materials) {
    const lab = document.createElement("label");
    const radio = Object.assign(document.createElement("input"), {
      type: "radio",
      name: "material",
      value: String(m),
      checked: m === selected,
    });
    radio.addEventListener("change", () => {
      selected = m;
      sync(true);
    });
    lab.append(radio, ` ${MATERIALS[m] ?? `material ${m}`}`);
    mats.append(lab);
  }

  $("copy-link").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(location.href);
      $("copy-status").textContent = "Copied.";
    } catch {
      $("copy-status").textContent = "Copy failed: select the address bar instead.";
    }
  });

  new ResizeObserver(requestDraw).observe(canvas);
  refreshFactory = mountFactory($("factory"), () => ({ link: current, values, selected }));
  sync(false);
}

main().catch((e: unknown) => {
  $("product-title").textContent = "This link could not be read";
  $("signature").textContent = String(e);
  $("signature").dataset.verdict = "error";
});
