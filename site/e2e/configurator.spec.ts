import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { expect, type Page, test } from "@playwright/test";

const vectors = JSON.parse(readFileSync("public/data/link-vectors.json", "utf8")) as {
  public_key: string;
  tampered_b64url: string;
  cases: { name: string; b64url: string }[];
};
const payload = (name: string) => vectors.cases.find((c) => c.name === name)?.b64url ?? "";

async function frames(page: Page): Promise<number> {
  return Number((await page.locator("#viewport").getAttribute("data-frames")) ?? "0");
}

async function pixelHash(page: Page): Promise<string> {
  const url = await page.evaluate(() =>
    (document.getElementById("viewport") as HTMLCanvasElement).toDataURL("image/png"),
  );
  return createHash("sha256").update(url).digest("hex");
}

test.use({ viewport: { width: 1100, height: 800 } });

test("changing a slider updates the URL, and reloading it reproduces the identical render", async ({
  page,
}) => {
  await page.goto(`/c#p=${payload("chair")}`);
  await expect.poll(() => frames(page)).toBeGreaterThan(0);
  const before = page.url();
  const n = await frames(page);
  const slider = page.locator("#cfg-params input[type=range]").first();
  await slider.focus();
  for (let i = 0; i < 25; i++) await page.keyboard.press("ArrowRight");
  await expect.poll(() => page.url()).not.toBe(before);
  await expect.poll(() => frames(page)).toBeGreaterThan(n);
  await page.waitForTimeout(300);
  const edited = page.url();
  const hash = await pixelHash(page);
  await expect(page.locator("#signature")).toHaveAttribute("data-verdict", "custom");

  await page.goto("about:blank");
  await page.goto(edited);
  await expect.poll(() => frames(page)).toBeGreaterThan(0);
  await page.waitForTimeout(300);
  expect(page.url()).toBe(edited);
  expect(await pixelHash(page)).toBe(hash);
});

test("a merchant-signed link verifies and shows its price", async ({ page }) => {
  await page.goto(`/c#p=${payload("signed")}&k=${vectors.public_key}`);
  const sig = page.locator("#signature");
  await expect(sig).toHaveAttribute("data-verdict", "valid");
  await expect(sig).toContainText("€349.00");
});

test("a tampered signed link fails verification", async ({ page }) => {
  await page.goto(`/c#p=${vectors.tampered_b64url}&k=${vectors.public_key}`);
  await expect(page.locator("#signature")).toHaveAttribute("data-verdict", /invalid|error/);
});

test("an out-of-range parameter is clamped and flagged", async ({ page }) => {
  await page.goto(`/c#p=${payload("out_of_range")}`);
  await expect(page.locator("#flags")).toContainText("Seat width clamped");
  const seat = page.locator("#cfg-params input[type=range]").first();
  expect(Number(await seat.inputValue())).toBeLessThanOrEqual(Number(await seat.getAttribute("max")));
});

test("the configurator loads with no console errors and offers an embed snippet", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/c");
  await expect(page.locator("#product-title")).toHaveText("Oslo chair");
  await expect(page.locator("#embed-code")).toContainText("<iframe");
  await expect.poll(() => page.url()).toContain("#p=");
  expect(errors).toEqual([]);
});

test("the link compiles into a bill of materials, a cut list and a valid flat-pack SVG", async ({ page }) => {
  await page.goto(`/c#p=${payload("chair")}`);
  const bom = page.locator("#bom tbody tr");
  await expect(bom.first()).toBeVisible();
  const qty = await bom.evaluateAll((rows) =>
    rows.reduce((s, r) => s + Number(r.lastElementChild?.textContent ?? 0), 0),
  );
  expect(qty).toBe(6);
  await expect(page.locator("#bom tbody tr")).toHaveCount(3); // seat, four legs, back
  await expect(page.locator("#cutlist tbody tr")).toHaveCount(2);
  await expect(page.locator("#pack-summary")).toContainText("waste");
  const layout = page.locator("#layout");
  await expect(layout).toHaveAttribute("data-valid", "true");
  const svgOk = await layout.evaluate((el) => ({
    error: el.tagName.toLowerCase() === "svg" ? 0 : 1,
    panels: el.querySelectorAll("g.panel").length,
  }));
  expect(svgOk.error).toBe(0);
  expect(svgOk.panels).toBe(2);
});

test("physics: the chair stands, and the tipping angle follows the sliders", async ({ page }) => {
  await page.goto(`/c#p=${payload("chair")}`);
  const phys = page.locator("#physics");
  await expect(phys).toHaveAttribute("data-stable", "true", { timeout: 20_000 });
  await expect(phys).toHaveAttribute("data-ok", "true");
  await expect(page.locator("#physics-verdict")).toContainText("Stands");
  await expect(phys).toContainText("kg in solid walnut");
  const before = await phys.getAttribute("data-tip");
  const back = page.locator("#cfg-params input[type=range]").nth(2); // back height
  await back.focus();
  for (let i = 0; i < 30; i++) await page.keyboard.press("ArrowRight");
  await expect.poll(() => phys.getAttribute("data-tip"), { timeout: 20_000 }).not.toBe(before);
});

test("physics: a link that would topple is flagged against its stability minimum", async ({ page }) => {
  await page.goto(`/c#p=${payload("tippy")}`);
  const phys = page.locator("#physics");
  await expect(phys).toHaveAttribute("data-stable", "false", { timeout: 20_000 });
  await expect(phys).toHaveAttribute("data-ok", "false");
  await expect(page.locator("#flags")).toContainText("stability minimum");
  await expect(page.locator("#physics-verdict")).toContainText("Falls over");
});

test("axe reports no serious or critical violations on the configurator", async ({ page }) => {
  const { default: AxeBuilder } = await import("@axe-core/playwright");
  await page.goto(`/c#p=${payload("chair")}`);
  await expect(page.locator("#physics")).toHaveAttribute("data-stable", /true|false/, { timeout: 20_000 });
  const results = await new AxeBuilder({ page }).analyze();
  const bad = results.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
  expect(bad.map((v) => `${v.id}: ${v.help}`)).toEqual([]);
});
