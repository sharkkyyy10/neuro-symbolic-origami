import { defineConfig } from "vitest/config";

export default defineConfig({
  define: { __MOONSHOT__: "true" },
  test: {
    include: ["tests/**/*.test.ts"],
    environment: "node",
  },
});
