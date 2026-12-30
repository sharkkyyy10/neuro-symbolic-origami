import { describe, expect, it } from "vitest";

interface WorkerModule {
  default: {
    fetch(req: Request, env: { ASSETS: { fetch(r: Request): Promise<Response> } }): Promise<Response>;
  };
}
const path = new URL("../../worker/index.js", import.meta.url).href;
const worker = ((await import(/* @vite-ignore */ path)) as WorkerModule).default;

const env = {
  ASSETS: {
    async fetch(r: Request): Promise<Response> {
      const p = new URL(r.url).pathname;
      if (p === "/index.html" || p === "/")
        return new Response("<title>home</title>", { headers: { "content-type": "text/html" } });
      if (p === "/c") return new Response("<title>c</title>", { headers: { "content-type": "text/html" } });
      if (p === "/old") return new Response(null, { status: 307, headers: { location: "/new" } });
      return new Response("missing", { status: 404 });
    },
  },
};
const get = (p: string, accept = "text/html") =>
  worker.fetch(new Request(`https://x.test${p}`, { headers: { accept } }), env);

describe("edge worker", () => {
  it("adds security headers and refuses framing on ordinary pages", async () => {
    const res = await get("/");
    const csp = res.headers.get("content-security-policy") ?? "";
    expect(csp).toContain("frame-ancestors 'none'");
    expect(csp).toContain("object-src 'none'");
    expect(res.headers.get("x-frame-options")).toBe("DENY");
    expect(res.headers.get("x-content-type-options")).toBe("nosniff");
    expect(res.headers.get("referrer-policy")).toBe("no-referrer");
    expect(res.headers.get("permissions-policy")).toContain("camera=()");
  });
  it("lets merchants frame the configurator", async () => {
    const res = await get("/c");
    expect(res.headers.get("content-security-policy")).toContain("frame-ancestors *");
    expect(res.headers.get("x-frame-options")).toBeNull();
    expect(await res.text()).toContain("<title>c</title>");
  });
  it("keeps the health check, SPA fallback, redirects and 404s working", async () => {
    const h = await get("/healthz", "*/*");
    expect(await h.text()).toBe("ok");
    expect(h.headers.get("cache-control")).toBe("no-store");
    expect(await (await get("/some/route")).text()).toContain("<title>home</title>");
    const r = await get("/old");
    expect(r.status).toBe(307);
    expect(r.headers.get("location")).toBe("/new");
    const miss = await get("/missing.json", "application/json");
    expect(miss.status).toBe(404);
    expect(miss.headers.get("x-content-type-options")).toBe("nosniff");
  });
});
