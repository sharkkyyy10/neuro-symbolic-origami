// WebGL2 sphere tracer for a compiled program: a full-screen triangle, soft shadows and ambient
// occlusion, rendered on demand (no animation loop unless the caller asks for frames).

const VERT = `#version 300 es
in vec2 a_pos;
void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }
`;

const HEADER = `#version 300 es
precision highp float;
precision highp sampler3D;
uniform vec2 u_res;
uniform vec3 u_eye;
uniform mat3 u_cam;
uniform int u_use_resid;
uniform sampler3D u_resid;
uniform float u_resid_scale;
uniform vec3 u_accent;
out vec4 frag;
`;

const MAIN = `
float map(vec3 p) {
  float d = nso_sdf(p);
  if (u_use_resid == 1) {
    vec3 t = p * 0.5 + 0.5;
    if (all(greaterThan(t, vec3(0.0))) && all(lessThan(t, vec3(1.0)))) d += texture(u_resid, t).r * u_resid_scale;
  }
  return d;
}
float scene(vec3 p) { return min(map(p), p.y + 0.9); }
vec3 normal(vec3 p) {
  const vec2 e = vec2(1.0, -1.0) * 0.0015;
  return normalize(e.xyy * map(p + e.xyy) + e.yyx * map(p + e.yyx) + e.yxy * map(p + e.yxy) + e.xxx * map(p + e.xxx));
}
float shadow(vec3 ro, vec3 rd) {
  float res = 1.0;
  float t = 0.02;
  for (int i = 0; i < 48; i++) {
    float h = map(ro + rd * t);
    res = min(res, 10.0 * h / t);
    t += clamp(h, 0.01, 0.2);
    if (res < 0.002 || t > 4.0) break;
  }
  return clamp(res, 0.0, 1.0);
}
float occlusion(vec3 p, vec3 n) {
  float occ = 0.0;
  float w = 1.0;
  for (int i = 1; i <= 5; i++) {
    float h = 0.03 * float(i);
    occ += (h - scene(p + n * h)) * w;
    w *= 0.7;
  }
  return clamp(1.0 - 2.5 * occ, 0.0, 1.0);
}
void main() {
  vec2 uv = (2.0 * gl_FragCoord.xy - u_res) / u_res.y;
  vec3 rd = normalize(u_cam * vec3(uv, 2.2));
  vec3 ro = u_eye;
  vec3 paper = vec3(0.984, 0.980, 0.965);
  vec3 col = paper;
  float t = 0.0;
  bool hit = false;
  bool floorHit = false;
  for (int i = 0; i < 160; i++) {
    vec3 p = ro + rd * t;
    float dm = map(p);
    float df = p.y + 0.9;
    float d = min(dm, df);
    if (d < 0.0006 * t) { hit = true; floorHit = df < dm; break; }
    t += d * 0.9;
    if (t > 8.0) break;
  }
  vec3 light = normalize(vec3(-0.5, 0.9, 0.6));
  if (hit) {
    vec3 p = ro + rd * t;
    if (floorHit) {
      vec2 g = abs(fract(p.xz * 4.0 - 0.5) - 0.5) / fwidth(p.xz * 4.0);
      float line = 1.0 - min(min(g.x, g.y), 1.0);
      vec3 base = mix(paper, vec3(0.902, 0.886, 0.847), line * 0.8);
      float sh = shadow(p + vec3(0.0, 0.001, 0.0), light);
      float fade = exp(-0.15 * dot(p.xz, p.xz));
      col = mix(paper, base * (0.72 + 0.28 * sh), fade);
    } else {
      vec3 n = normal(p);
      float dif = clamp(dot(n, light), 0.0, 1.0) * shadow(p + n * 0.003, light);
      float ao = occlusion(p, n);
      float rim = pow(1.0 - clamp(dot(n, -rd), 0.0, 1.0), 3.0);
      vec3 albedo = u_accent;
      col = albedo * (0.28 * ao + 0.85 * dif) + vec3(0.12) * rim * ao + vec3(0.05) * ao;
    }
  }
  col = pow(col, vec3(0.92));
  frag = vec4(col, 1.0);
}
`;

export interface Camera {
  yaw: number;
  pitch: number;
  distance: number;
}

export interface Residual {
  res: number;
  scale: number;
  data: Int8Array; // x fastest, then y, then z
}

export class Raymarcher {
  readonly gl: WebGL2RenderingContext;
  private program: WebGLProgram | null = null;
  private uParams: WebGLUniformLocation | null = null;
  private values = new Float32Array(1);
  private residualTex: WebGLTexture | null = null;
  private residualScale = 0;
  useResidual = false;
  camera: Camera = { yaw: 0.65, pitch: 0.32, distance: 3.6 };
  accent: [number, number, number] = [0.851, 0.282, 0.059];

  constructor(readonly canvas: HTMLCanvasElement) {
    const gl = canvas.getContext("webgl2", { preserveDrawingBuffer: true, antialias: false });
    if (!gl) throw new Error("WebGL2 is not available");
    this.gl = gl;
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  }

  /** Compile a program's GLSL (from compileProgram); throws with the driver log on failure. */
  setShader(sdfSource: string, values: ArrayLike<number>): void {
    const gl = this.gl;
    const vs = compile(gl, gl.VERTEX_SHADER, VERT);
    const fs = compile(gl, gl.FRAGMENT_SHADER, HEADER + sdfSource + MAIN);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.bindAttribLocation(prog, 0, "a_pos");
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(`link failed: ${gl.getProgramInfoLog(prog) ?? ""}`);
    }
    if (this.program) gl.deleteProgram(this.program);
    this.program = prog;
    this.uParams = gl.getUniformLocation(prog, "u_p[0]") ?? gl.getUniformLocation(prog, "u_p");
    this.values = Float32Array.from(values);
  }

  setValues(values: ArrayLike<number>): void {
    this.values = Float32Array.from(values);
  }

  setValue(index: number, value: number): void {
    this.values[index] = value;
  }

  setResidual(r: Residual | null): void {
    const gl = this.gl;
    if (this.residualTex) gl.deleteTexture(this.residualTex);
    this.residualTex = null;
    if (!r) return;
    const tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_3D, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8_SNORM, r.res, r.res, r.res, 0, gl.RED, gl.BYTE, r.data);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER])
      gl.texParameteri(gl.TEXTURE_3D, p, gl.LINEAR);
    for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) {
      gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
    }
    this.residualTex = tex;
    this.residualScale = r.scale * 127;
  }

  resize(cssWidth: number, cssHeight: number, maxPixels = 640 * 480): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    let w = Math.max(1, Math.round(cssWidth * dpr));
    let h = Math.max(1, Math.round(cssHeight * dpr));
    const s = Math.min(1, Math.sqrt(maxPixels / (w * h)));
    w = Math.round(w * s);
    h = Math.round(h * s);
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  render(): void {
    const gl = this.gl;
    const prog = this.program;
    if (!prog) return;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.useProgram(prog);
    const { yaw, pitch, distance } = this.camera;
    const target = [0, -0.15, 0];
    const eye = [
      (target[0] ?? 0) + distance * Math.cos(pitch) * Math.sin(yaw),
      (target[1] ?? 0) + distance * Math.sin(pitch),
      (target[2] ?? 0) + distance * Math.cos(pitch) * Math.cos(yaw),
    ];
    const fwd = norm(sub(target, eye));
    const right = norm(cross(fwd, [0, 1, 0]));
    const up = cross(right, fwd);
    const u = (n: string) => gl.getUniformLocation(prog, n);
    gl.uniform2f(u("u_res"), this.canvas.width, this.canvas.height);
    gl.uniform3fv(u("u_eye"), eye);
    gl.uniformMatrix3fv(u("u_cam"), false, [...right, ...up, ...fwd]);
    gl.uniform3fv(u("u_accent"), this.accent);
    if (this.uParams) gl.uniform1fv(this.uParams, this.values);
    const useRes = this.useResidual && this.residualTex !== null;
    gl.uniform1i(u("u_use_resid"), useRes ? 1 : 0);
    gl.uniform1f(u("u_resid_scale"), this.residualScale);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_3D, this.residualTex);
    gl.uniform1i(u("u_resid"), 0);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}

export function compile(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const sh = gl.createShader(type);
  if (!sh) throw new Error("could not create shader");
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    throw new Error(`shader compile failed: ${gl.getShaderInfoLog(sh) ?? ""}`);
  }
  return sh;
}

type V3 = number[];
const sub = (a: V3, b: V3): V3 => a.map((v, i) => v - (b[i] ?? 0));
const cross = (a: V3, b: V3): V3 => [
  (a[1] ?? 0) * (b[2] ?? 0) - (a[2] ?? 0) * (b[1] ?? 0),
  (a[2] ?? 0) * (b[0] ?? 0) - (a[0] ?? 0) * (b[2] ?? 0),
  (a[0] ?? 0) * (b[1] ?? 0) - (a[1] ?? 0) * (b[0] ?? 0),
];
const norm = (a: V3): V3 => {
  const l = Math.hypot(...a) || 1;
  return a.map((v) => v / l);
};
