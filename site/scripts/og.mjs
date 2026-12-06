// Render the 1200x630 Open Graph card to public/og.png with the Playwright browser.
// Run with `npm run og`; the PNG is committed as a designed asset.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";

const here = dirname(fileURLToPath(import.meta.url));
const font = (p) => readFileSync(join(here, "..", "node_modules", p)).toString("base64");
const serif = font("@fontsource/newsreader/files/newsreader-latin-600-normal.woff2");
const mono = font("@fontsource/ibm-plex-mono/files/ibm-plex-mono-latin-400-normal.woff2");

const html = `<!doctype html><html><head><style>
@font-face{font-family:S;src:url(data:font/woff2;base64,${serif})}
@font-face{font-family:M;src:url(data:font/woff2;base64,${mono})}
body{margin:0;width:1200px;height:630px;background:#FBFAF6;color:#1F2328;font-family:M;overflow:hidden;position:relative;
background-image:linear-gradient(#E6E2D8 1px,transparent 1px),linear-gradient(90deg,#E6E2D8 1px,transparent 1px);background-size:40px 40px}
.c{position:absolute;left:88px;top:96px;width:640px}
.k{color:#B33A0B;letter-spacing:.12em;text-transform:uppercase;font-size:22px}
h1{font-family:S;font-weight:600;font-size:76px;line-height:1.05;margin:24px 0}
p{font-size:26px;color:#545B64;margin:0;line-height:1.4}
svg{position:absolute;right:80px;top:120px}
</style></head><body>
<svg width="360" height="400" viewBox="0 0 360 400" fill="none" stroke-linejoin="round" stroke-width="10">
<path d="M70 60 L110 70 L110 210 L70 200 Z" stroke="#1F2328"/>
<path d="M70 200 L250 200 L290 230 L110 230 Z" stroke="#D9480F"/>
<path d="M110 230 L110 360 M290 230 L290 360 M70 200 L70 330 M250 200 L250 330" stroke="#1F2328"/>
</svg>
<div class="c"><div class="k">Meaning Budget Lab</div><h1>Neuro-Symbolic Origami</h1>
<p>Compression that hands you back an editable model: a chair in a few hundred bytes of geometry.</p></div>
</body></html>`;

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1200, height: 630 } });
await page.setContent(html);
await page.waitForTimeout(200);
writeFileSync(join(here, "..", "public", "og.png"), await page.screenshot({ type: "png" }));
await browser.close();
console.log("wrote public/og.png");
