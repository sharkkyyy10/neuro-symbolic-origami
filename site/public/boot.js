// Right after a deploy the edge can briefly serve a new page with old assets (or the reverse).
// If a hashed asset fails to load, reload once; a session flag prevents loops.
(() => {
  const KEY = "nso-asset-reload";
  const reloadOnce = () => {
    const last = Number(sessionStorage.getItem(KEY) || 0);
    if (Date.now() - last < 60_000) return;
    sessionStorage.setItem(KEY, String(Date.now()));
    location.reload();
  };
  window.addEventListener(
    "error",
    (e) => {
      const t = e.target;
      const src = t && (t.src || t.href);
      if (typeof src === "string" && src.includes("/assets/")) reloadOnce();
    },
    true,
  );
  window.addEventListener("vite:preloadError", reloadOnce);
})();
