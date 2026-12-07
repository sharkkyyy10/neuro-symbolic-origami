import { resolve } from "node:path";
import { defineConfig } from "vite";

export default defineConfig({
  appType: "mpa",
  define: {
    __MOONSHOT__: JSON.stringify((process.env.MOONSHOT ?? "1") === "1"), // on by default: its acceptance checks pass
  },
  build: {
    target: "es2022",
    assetsInlineLimit: 0,
    rollupOptions: {
      input: {
        main: resolve(import.meta.dirname, "index.html"),
        check: resolve(import.meta.dirname, "glsl-check.html"),
        c: resolve(import.meta.dirname, "c.html"),
      },
    },
  },
});
