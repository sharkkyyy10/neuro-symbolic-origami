// Shader self-test: GLSL from the Python and the TypeScript compilers against Python distances.
import type { Node } from "./nso";
import { compileProgram } from "./render/compile";
import { gpuDistances } from "./render/readback";

interface Case {
  name: string;
  glsl: string;
  tree: Node;
  params: number[];
  points: number[][];
  sdf: number[];
}

async function run(): Promise<void> {
  const out = document.getElementById("result");
  if (!out) return;
  try {
    const data = (await (await fetch("/data/glsl-check.json")).json()) as {
      tolerance: number;
      cases: Case[];
    };
    const rows: Record<string, unknown>[] = [];
    for (const c of data.cases) {
      const ts = compileProgram(c.tree).source;
      for (const [label, src] of [
        ["python", c.glsl],
        ["typescript", ts],
      ] as const) {
        const got = gpuDistances(src, c.params, c.points);
        let max = 0;
        c.sdf.forEach((v, i) => {
          max = Math.max(max, Math.abs((got[i] ?? Number.NaN) - v));
        });
        rows.push({
          case: c.name,
          compiler: label,
          points: c.points.length,
          maxError: max,
          identical: ts === c.glsl,
        });
      }
    }
    const ok = rows.every((r) => (r.maxError as number) <= data.tolerance);
    out.textContent = JSON.stringify({ ok, tolerance: data.tolerance, rows }, null, 2);
    out.dataset.status = ok ? "pass" : "fail";
  } catch (e) {
    out.textContent = String(e);
    out.dataset.status = "error";
  }
}

void run();
