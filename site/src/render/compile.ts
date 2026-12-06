// GLSL ES 3.0 for a program: a TypeScript port of src/nso/glsl.py ("array" mode).
// tests/compile.test.ts requires byte-identical output to the Python compiler.
import { flatParams, type Node } from "../nso";

export const LIBRARY =
  "float nso_len2(vec2 v) { return length(v); }\nmat3 nso_rot(vec3 r) {\n  float cx = cos(r.x), sx = sin(r.x), cy = cos(r.y), sy = sin(r.y), cz = cos(r.z), sz = sin(r.z);\n  mat3 mx = mat3(1.0, 0.0, 0.0, 0.0, cx, sx, 0.0, -sx, cx);\n  mat3 my = mat3(cy, 0.0, -sy, 0.0, 1.0, 0.0, sy, 0.0, cy);\n  mat3 mz = mat3(cz, sz, 0.0, -sz, cz, 0.0, 0.0, 0.0, 1.0);\n  return mz * my * mx;\n}\nvec3 nso_axis(vec3 q, int a) { return a == 0 ? q.yxz : (a == 2 ? q.xzy : q); }\nfloat sd_sphere(vec3 q, float r) { return length(q) - abs(r); }\nfloat sd_box_half(vec3 q, vec3 h) {\n  vec3 e = abs(q) - h;\n  return length(max(e, 0.0)) + min(max(e.x, max(e.y, e.z)), 0.0);\n}\nfloat sd_box(vec3 q, vec3 d) { return sd_box_half(q, abs(d) * 0.5); }\nfloat sd_round_box(vec3 q, vec3 d, float r) {\n  vec3 h = abs(d) * 0.5;\n  float rr = min(abs(r), min(h.x, min(h.y, h.z)));\n  return sd_box_half(q, h - rr) - rr;\n}\nfloat sd_cylinder(vec3 q, float r, float h) {\n  vec2 e = vec2(length(q.xz) - abs(r), abs(q.y) - abs(h) * 0.5);\n  return min(max(e.x, e.y), 0.0) + length(max(e, 0.0));\n}\nfloat sd_capsule(vec3 q, float r, float l) {\n  float hh = abs(l) * 0.5;\n  q.y -= clamp(q.y, -hh, hh);\n  return length(q) - abs(r);\n}\nfloat sd_torus(vec3 q, float R, float r) { return length(vec2(length(q.xz) - abs(R), q.y)) - abs(r); }\nfloat sd_cone(vec3 p, float r1, float r2, float hh) {\n  r1 = abs(r1); r2 = abs(r2); float h = abs(hh) * 0.5;\n  vec2 q = vec2(length(p.xz), p.y);\n  vec2 k1 = vec2(r2, h);\n  vec2 k2 = vec2(r2 - r1, 2.0 * h);\n  vec2 ca = vec2(q.x - min(q.x, (q.y < 0.0) ? r1 : r2), abs(q.y) - h);\n  vec2 cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / dot(k2, k2), 0.0, 1.0);\n  float s = (cb.x < 0.0 && ca.y < 0.0) ? -1.0 : 1.0;\n  return s * sqrt(min(dot(ca, ca), dot(cb, cb)));\n}\nfloat nso_smin(float a, float b, float k) {\n  k = max(abs(k), 1e-12);\n  float h = max(k - abs(a - b), 0.0) / k;\n  return min(a, b) - h * h * k * 0.25;\n}\nfloat nso_smax(float a, float b, float k) { return -nso_smin(-a, -b, k); }\nvec3 nso_polar(vec3 p, int axis, float n) {\n  vec2 uv = axis == 0 ? p.yz : (axis == 1 ? p.xz : p.xy);\n  float sector = 6.283185307179586 / n;\n  float a = atan(uv.y, uv.x);\n  a = mod(a + sector * 0.5, sector) - sector * 0.5;\n  float r = length(uv);\n  vec2 f = vec2(r * cos(a), r * sin(a));\n  if (axis == 0) return vec3(p.x, f.x, f.y);\n  if (axis == 1) return vec3(f.x, p.y, f.y);\n  return vec3(f.x, f.y, p.z);\n}";

export interface Compiled {
  source: string;
  nParams: number;
}

export function compileProgram(root: Node, arrayName = "u_p"): Compiled {
  const flat = flatParams(root);
  const index = new Map<Node, Map<string, number>>();
  flat.forEach((p, i) => {
    let m = index.get(p.node);
    if (!m) {
      m = new Map();
      index.set(p.node, m);
    }
    m.set(p.name, i);
  });
  const ref = (node: Node, name: string): string => {
    const i = index.get(node)?.get(name);
    if (i === undefined) throw new Error(`no parameter ${name}`);
    return `${arrayName}[${i}]`;
  };
  const lines: string[] = [];
  let counter = 0;
  const tmp = (prefix: string) => `${prefix}${++counter}`;

  const go = (node: Node, p: string): string => {
    if (node.type === "prim") {
      const q = tmp("q");
      const pos = `vec3(${ref(node, "x")}, ${ref(node, "y")}, ${ref(node, "z")})`;
      let expr = `${p} - ${pos}`;
      if (node.rot) {
        const rot = `vec3(${ref(node, "rx")}, ${ref(node, "ry")}, ${ref(node, "rz")})`;
        expr = `(${expr}) * nso_rot(${rot})`;
      }
      lines.push(`  vec3 ${q} = nso_axis(${expr}, ${node.axis});`);
      const d = flat.filter((f) => f.node === node && f.kind === "length").map((f) => ref(node, f.name));
      let call: string;
      if (node.kind === "sphere") call = `sd_sphere(${q}, ${d[0]})`;
      else if (node.kind === "box") call = `sd_box(${q}, vec3(${d.slice(0, 3).join(", ")}))`;
      else if (node.kind === "round_box")
        call = `sd_round_box(${q}, vec3(${d.slice(0, 3).join(", ")}), ${d[3]})`;
      else call = `sd_${node.kind}(${q}, ${d.join(", ")})`;
      const out = tmp("d");
      lines.push(`  float ${out} = ${call};`);
      return out;
    }
    if (node.type === "op") {
      const a = go(node.a, p);
      const b = go(node.b, p);
      const out = tmp("d");
      let expr: string;
      if (node.k === null) {
        expr =
          node.kind === "union"
            ? `min(${a}, ${b})`
            : node.kind === "inter"
              ? `max(${a}, ${b})`
              : `max(${a}, -${b})`;
      } else {
        const k = ref(node, "k");
        expr =
          node.kind === "union"
            ? `nso_smin(${a}, ${b}, ${k})`
            : node.kind === "inter"
              ? `nso_smax(${a}, ${b}, ${k})`
              : `nso_smax(${a}, -${b}, ${k})`;
      }
      lines.push(`  float ${out} = ${expr};`);
      return out;
    }
    if (node.type === "mirror") {
      const m = tmp("p");
      const c = "xyz"[node.axis];
      const off = ref(node, "offset");
      lines.push(`  vec3 ${m} = ${p}; ${m}.${c} = ${off} + abs(${p}.${c} - ${off});`);
      return go(node.child, m);
    }
    const r = tmp("p");
    lines.push(`  vec3 ${r} = nso_polar(${p}, ${node.axis}, ${node.n}.0);`);
    return go(node.child, r);
  };

  const result = go(root, "p");
  const decl = `uniform float ${arrayName}[${Math.max(1, flat.length)}];`;
  const body = `float nso_sdf(vec3 p) {\n${lines.join("\n")}\n  return ${result};\n}`;
  return { source: `${decl}\n${LIBRARY}\n${body}\n`, nParams: flat.length };
}
