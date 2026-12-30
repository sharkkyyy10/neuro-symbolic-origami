// Edge entry point: serves the static site and a health check, and adds security headers.
// The configurator (/c) may be framed by merchants; every other page refuses framing.
const CSP =
  "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; " +
  "img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; worker-src 'self' blob:; " +
  "object-src 'none'; base-uri 'none'; form-action 'none'";

export function securityHeaders(pathname) {
  const embeddable = pathname === "/c" || pathname === "/c/" || pathname === "/c.html";
  return {
    "content-security-policy": `${CSP}; frame-ancestors ${embeddable ? "*" : "'none'"}`,
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "permissions-policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=(), interest-cohort=()",
    "cross-origin-opener-policy": "same-origin",
    ...(embeddable ? {} : { "x-frame-options": "DENY" }),
  };
}

function withHeaders(res, pathname) {
  const out = new Response(res.body, res);
  for (const [k, v] of Object.entries(securityHeaders(pathname))) out.headers.set(k, v);
  return out;
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/healthz") {
      return withHeaders(
        new Response("ok", { headers: { "content-type": "text/plain", "cache-control": "no-store" } }),
        url.pathname,
      );
    }
    let res = await env.ASSETS.fetch(request);
    if (res.status === 404 && (request.headers.get("accept") || "").includes("text/html")) {
      res = await env.ASSETS.fetch(new Request(new URL("/index.html", url), request));
    }
    return withHeaders(res, url.pathname);
  },
};
