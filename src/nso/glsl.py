"""Compile a program into a GLSL ES 3.0 signed distance function.

Two parameter modes:

* ``array``: every parameter is ``u_p[i]`` in the flat order of :func:`nso.program.params`; the site
  uses this so a slider only updates one uniform.
* ``named``: one ``uniform float`` per parameter, named by its node path with dots replaced
  (``chair.leg.height`` becomes ``u_chair_leg_height``); the path-to-uniform map is returned too.

The generated ``float nso_sdf(vec3 p)`` mirrors :func:`nso.program.sdf` operation for operation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from nso import primitives
from nso import program as P

LIBRARY = """
float nso_len2(vec2 v) { return length(v); }
mat3 nso_rot(vec3 r) {
  float cx = cos(r.x), sx = sin(r.x), cy = cos(r.y), sy = sin(r.y), cz = cos(r.z), sz = sin(r.z);
  mat3 mx = mat3(1.0, 0.0, 0.0, 0.0, cx, sx, 0.0, -sx, cx);
  mat3 my = mat3(cy, 0.0, -sy, 0.0, 1.0, 0.0, sy, 0.0, cy);
  mat3 mz = mat3(cz, sz, 0.0, -sz, cz, 0.0, 0.0, 0.0, 1.0);
  return mz * my * mx;
}
vec3 nso_axis(vec3 q, int a) { return a == 0 ? q.yxz : (a == 2 ? q.xzy : q); }
float sd_sphere(vec3 q, float r) { return length(q) - abs(r); }
float sd_box_half(vec3 q, vec3 h) {
  vec3 e = abs(q) - h;
  return length(max(e, 0.0)) + min(max(e.x, max(e.y, e.z)), 0.0);
}
float sd_box(vec3 q, vec3 d) { return sd_box_half(q, abs(d) * 0.5); }
float sd_round_box(vec3 q, vec3 d, float r) {
  vec3 h = abs(d) * 0.5;
  float rr = min(abs(r), min(h.x, min(h.y, h.z)));
  return sd_box_half(q, h - rr) - rr;
}
float sd_cylinder(vec3 q, float r, float h) {
  vec2 e = vec2(length(q.xz) - abs(r), abs(q.y) - abs(h) * 0.5);
  return min(max(e.x, e.y), 0.0) + length(max(e, 0.0));
}
float sd_capsule(vec3 q, float r, float l) {
  float hh = abs(l) * 0.5;
  q.y -= clamp(q.y, -hh, hh);
  return length(q) - abs(r);
}
float sd_torus(vec3 q, float R, float r) { return length(vec2(length(q.xz) - abs(R), q.y)) - abs(r); }
float sd_cone(vec3 p, float r1, float r2, float hh) {
  r1 = abs(r1); r2 = abs(r2); float h = abs(hh) * 0.5;
  vec2 q = vec2(length(p.xz), p.y);
  vec2 k1 = vec2(r2, h);
  vec2 k2 = vec2(r2 - r1, 2.0 * h);
  vec2 ca = vec2(q.x - min(q.x, (q.y < 0.0) ? r1 : r2), abs(q.y) - h);
  vec2 cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / dot(k2, k2), 0.0, 1.0);
  float s = (cb.x < 0.0 && ca.y < 0.0) ? -1.0 : 1.0;
  return s * sqrt(min(dot(ca, ca), dot(cb, cb)));
}
float nso_smin(float a, float b, float k) {
  k = max(abs(k), 1e-12);
  float h = max(k - abs(a - b), 0.0) / k;
  return min(a, b) - h * h * k * 0.25;
}
float nso_smax(float a, float b, float k) { return -nso_smin(-a, -b, k); }
vec3 nso_polar(vec3 p, int axis, float n) {
  vec2 uv = axis == 0 ? p.yz : (axis == 1 ? p.xz : p.xy);
  float sector = 6.283185307179586 / n;
  float a = atan(uv.y, uv.x);
  a = mod(a + sector * 0.5, sector) - sector * 0.5;
  float r = length(uv);
  vec2 f = vec2(r * cos(a), r * sin(a));
  if (axis == 0) return vec3(p.x, f.x, f.y);
  if (axis == 1) return vec3(f.x, p.y, f.y);
  return vec3(f.x, f.y, p.z);
}
""".strip()


def uniform_name(path: str) -> str:
    return "u_" + re.sub(r"[^A-Za-z0-9_]", "_", path)


@dataclass(frozen=True)
class Shader:
    source: str  # declarations + library + nso_sdf
    n_params: int
    uniforms: dict[str, str]  # parameter path -> uniform name (named mode only)


def _float(v: float) -> str:
    s = repr(float(v))
    return s if ("." in s or "e" in s) else s + ".0"


def compile_program(prog: P.Program, mode: str = "array", array_name: str = "u_p") -> Shader:
    if mode not in ("array", "named"):
        raise ValueError("mode must be 'array' or 'named'")
    named = P.auto_name(prog)
    plist = P.params(named)
    index: dict[tuple[int, str], int] = {}
    for i, (node, pname, _, _) in enumerate(P.flat_order(named.root)):
        index[(id(node), pname)] = i
    uniforms = {p.path: uniform_name(p.path) for p in plist} if mode == "named" else {}

    def ref(node: P.Node, pname: str) -> str:
        i = index[(id(node), pname)]
        return f"{array_name}[{i}]" if mode == "array" else uniforms[plist[i].path]

    lines: list[str] = []
    counter = 0

    def tmp(prefix: str) -> str:
        nonlocal counter
        counter += 1
        return f"{prefix}{counter}"

    def go(node: P.Node, p: str) -> str:
        if isinstance(node, P.Prim):
            q = tmp("q")
            pos = f"vec3({ref(node, 'x')}, {ref(node, 'y')}, {ref(node, 'z')})"
            expr = f"{p} - {pos}"
            if node.rot is not None:
                rot = f"vec3({ref(node, 'rx')}, {ref(node, 'ry')}, {ref(node, 'rz')})"
                expr = f"({expr}) * nso_rot({rot})"
            lines.append(f"  vec3 {q} = nso_axis({expr}, {node.axis});")
            d = [ref(node, n) for n in primitives.DIM_NAMES[node.kind]]
            vec = f"vec3({', '.join(d[:3])})" if node.kind in ("box", "round_box") else ""
            if node.kind == "sphere":
                call = f"sd_sphere({q}, {d[0]})"
            elif node.kind == "box":
                call = f"sd_box({q}, {vec})"
            elif node.kind == "round_box":
                call = f"sd_round_box({q}, {vec}, {d[3]})"
            else:
                call = f"sd_{node.kind}({q}, {', '.join(d)})"
            out = tmp("d")
            lines.append(f"  float {out} = {call};")
            return out
        if isinstance(node, P.Op):
            a = go(node.a, p)
            b = go(node.b, p)
            out = tmp("d")
            if node.k is None:
                expr = {"union": f"min({a}, {b})", "inter": f"max({a}, {b})", "diff": f"max({a}, -{b})"}[
                    node.kind
                ]
            else:
                k = ref(node, "k")
                expr = {
                    "union": f"nso_smin({a}, {b}, {k})",
                    "inter": f"nso_smax({a}, {b}, {k})",
                    "diff": f"nso_smax({a}, -{b}, {k})",
                }[node.kind]
            lines.append(f"  float {out} = {expr};")
            return out
        if isinstance(node, P.Mirror):
            m = tmp("p")
            c = "xyz"[node.axis]
            off = ref(node, "offset")
            lines.append(f"  vec3 {m} = {p}; {m}.{c} = {off} + abs({p}.{c} - {off});")
            return go(node.child, m)
        r = tmp("p")
        lines.append(f"  vec3 {r} = nso_polar({p}, {node.axis}, {_float(node.n)});")
        return go(node.child, r)

    result = go(named.root, "p")
    if mode == "array":
        decl = f"uniform float {array_name}[{max(1, len(plist))}];"
    else:
        decl = "\n".join(f"uniform float {u};" for u in uniforms.values())
    body = "float nso_sdf(vec3 p) {\n" + "\n".join(lines) + f"\n  return {result};\n}}"
    return Shader(f"{decl}\n{LIBRARY}\n{body}\n", len(plist), uniforms)


def validation_shader(prog: P.Program, mode: str = "named") -> str:
    """A complete fragment shader around ``nso_sdf`` for offline validators such as glslangValidator."""
    sh = compile_program(prog, mode)
    return (
        "#version 300 es\nprecision highp float;\n"
        + sh.source
        + "out vec4 color;\n"
        + "void main() { color = vec4(nso_sdf(vec3(gl_FragCoord.xy, 0.0)), 0.0, 0.0, 1.0); }\n"
    )
