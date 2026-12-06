// Evaluate a compiled SDF at arbitrary points on the GPU and read the distances back (float32).
import { compile } from "./raymarch";

const VERT = `#version 300 es
in vec2 a_pos;
void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }
`;

export function gpuDistances(sdfSource: string, params: ArrayLike<number>, points: number[][]): Float32Array {
  const canvas = document.createElement("canvas");
  const gl = canvas.getContext("webgl2");
  if (!gl) throw new Error("WebGL2 is not available");
  if (!gl.getExtension("EXT_color_buffer_float")) throw new Error("EXT_color_buffer_float is not available");
  const n = points.length;
  const width = Math.min(n, 256);
  const height = Math.ceil(n / width);
  const ptsData = new Float32Array(width * height * 4);
  points.forEach((p, i) => {
    ptsData.set([p[0] ?? 0, p[1] ?? 0, p[2] ?? 0, 1], i * 4);
  });
  const ptsTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, ptsTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, width, height, 0, gl.RGBA, gl.FLOAT, ptsData);
  for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER])
    gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
  const outTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, outTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, width, height, 0, gl.RED, gl.FLOAT, null);
  const fb = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, outTex, 0);
  const frag = `#version 300 es
precision highp float;
uniform highp sampler2D u_pts;
out float outDist;
${sdfSource}
void main() { outDist = nso_sdf(texelFetch(u_pts, ivec2(gl_FragCoord.xy), 0).xyz); }
`;
  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VERT));
  gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, frag));
  gl.bindAttribLocation(prog, 0, "a_pos");
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS))
    throw new Error(gl.getProgramInfoLog(prog) ?? "link failed");
  gl.useProgram(prog);
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, ptsTex);
  gl.uniform1i(gl.getUniformLocation(prog, "u_pts"), 0);
  const loc = gl.getUniformLocation(prog, "u_p[0]") ?? gl.getUniformLocation(prog, "u_p");
  if (loc) gl.uniform1fv(loc, Float32Array.from(params));
  gl.viewport(0, 0, width, height);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  const out = new Float32Array(width * height);
  gl.readPixels(0, 0, width, height, gl.RED, gl.FLOAT, out);
  return out.subarray(0, n);
}
