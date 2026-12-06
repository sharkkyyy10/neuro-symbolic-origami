/** Reflect the user's motion preference on <html data-motion> so CSS and scripts can honour it. */
export function initMotion(): boolean {
  const query = window.matchMedia("(prefers-reduced-motion: reduce)");
  const apply = () => {
    document.documentElement.dataset.motion = query.matches ? "off" : "on";
  };
  apply();
  query.addEventListener("change", apply);
  return !query.matches;
}

export function motionAllowed(): boolean {
  return document.documentElement.dataset.motion !== "off";
}
