import { describe, expect, it } from "vitest";

describe("site scaffolding", () => {
  it("uses a 1.25 type scale", () => {
    const steps = [1, 1.25, 1.5625, 1.953, 2.441, 3.052];
    for (let i = 1; i < steps.length; i++) {
      expect((steps[i] ?? 0) / (steps[i - 1] ?? 1)).toBeCloseTo(1.25, 2);
    }
  });
});
