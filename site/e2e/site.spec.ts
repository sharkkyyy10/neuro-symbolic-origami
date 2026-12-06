import { expect, type Page, test } from "@playwright/test";

async function pixels(page: Page): Promise<string> {
  return page.evaluate(() => {
    const c = document.getElementById("viewport") as HTMLCanvasElement;
    return c.toDataURL("image/png");
  });
}

async function frames(page: Page): Promise<number> {
  return Number((await page.locator("#viewport").getAttribute("data-frames")) ?? "0");
}

async function settled(page: Page): Promise<void> {
  await expect.poll(() => frames(page), { timeout: 30_000 }).toBeGreaterThan(0);
}

test.describe("interactive figure", () => {
  test.use({ reducedMotion: "reduce" }); // no turntable, so frames only change on input

  test("dragging a parameter slider changes the rendered pixels", async ({ page }) => {
    await page.goto("/");
    await settled(page);
    const before = await pixels(page);
    const n = await frames(page);
    const slider = page.locator('#params input[type="range"]').first();
    await slider.focus();
    for (let i = 0; i < 40; i++) await page.keyboard.press("ArrowRight");
    await expect.poll(() => frames(page)).toBeGreaterThan(n);
    expect(await pixels(page)).not.toBe(before);
  });

  test("the size badge matches the committed file", async ({ page }) => {
    await page.goto("/");
    const badge = page.locator("#size-badge");
    await expect(badge).toHaveAttribute("data-bytes", /\d+/);
    const id = await badge.getAttribute("data-id");
    const shown = Number(await badge.getAttribute("data-bytes"));
    const actual = await page.evaluate(async (pid) => {
      const doc = await (await fetch("/data/programs.json")).json();
      const p = doc.programs.find((q: { id: string }) => q.id === pid);
      return atob(p.nso_b64).length;
    }, id);
    expect(shown).toBe(actual);
    await expect(badge).toContainText(`${actual} bytes`);
  });

  test("the gallery switches shapes and the correction grid changes the render", async ({ page }) => {
    await page.goto("/");
    await settled(page);
    const buttons = page.locator(".gallery button");
    await expect(buttons).toHaveCount(6);
    const blob = page.locator('.gallery button[data-id="blob"]');
    let n = await frames(page);
    await blob.click();
    await expect(blob).toHaveAttribute("aria-pressed", "true");
    await expect(page.locator("#size-badge")).toHaveAttribute("data-id", "blob");
    await expect.poll(() => frames(page)).toBeGreaterThan(n);
    const plain = await pixels(page);
    n = await frames(page);
    await page.locator("#residual-toggle").check();
    await expect.poll(() => frames(page)).toBeGreaterThan(n);
    expect(await pixels(page)).not.toBe(plain);
  });
});

test("compiled shaders run in the browser and match Python within 1e-3", async ({ page }) => {
  await page.goto("/glsl-check.html");
  const out = page.locator("#result");
  await expect(out).not.toHaveAttribute("data-status", "running", { timeout: 60_000 });
  const report = JSON.parse((await out.textContent()) ?? "{}");
  expect(await out.getAttribute("data-status"), JSON.stringify(report)).toBe("pass");
  expect(report.rows.length).toBeGreaterThanOrEqual(4);
  for (const r of report.rows) {
    expect(r.points).toBe(1000);
    expect(r.maxError).toBeLessThanOrEqual(1e-3);
    expect(r.identical).toBe(true);
  }
});

test("results chart and table are drawn from mbb.json", async ({ page }) => {
  await page.goto("/");
  await expect(page.locator("#chart-root svg.chart g[data-method]")).toHaveCount(5);
  await expect(page.locator("table.results tbody tr").first()).toBeVisible();
  await expect(page.locator("#results-summary")).toContainText("bytes at IoU");
});
