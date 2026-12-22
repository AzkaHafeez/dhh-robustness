// The dome (greyscale, ordered pixels) and the ring (green, behind ribbed glass), each one WebGL quad.
// Every visual state is a uniform, so any state can be drawn again exactly.

const VERT = "attribute vec2 p; void main() { gl_Position = vec4(p, 0., 1.); }";

const COMMON = `
precision highp float;
uniform vec2 uRes;       // canvas size, CSS px
uniform float uDpr, uTime, uScatter;
uniform sampler2D uBands; // energy of the example bark: time across, 6 frequency bands down
float hash(vec2 p) { p = fract(p * vec2(.1031, .1030)); p += dot(p, p.yx + 33.33); return fract((p.x + p.y) * p.x); }
float b2(vec2 a) { a = floor(a); return fract(a.x / 2. + a.y * a.y * .75); }
float b4(vec2 a) { return b2(.5 * a) * .25 + b2(a); }
float bayer(vec2 a) { return b4(.5 * a) * .25 + b2(a); }
float band(float t, float i) { return texture2D(uBands, vec2(t, (i + .5) / 6.)).r; }
`;

const DOME = COMMON + `
uniform vec3 uDome;      // centre x, centre y (from the bottom), radius
uniform float uHill, uCell, uGrow;     // uGrow: 0 nothing, 1 the whole dome (the opening of the page)
float field(vec2 q) {
  float depth = uDome.z - distance(q, uDome.xy);
  if (depth < 0.) return 0.;
  float half_w = sqrt(max(uDome.z * uDome.z - uDome.y * uDome.y, 1.));
  float x = (q.x - uDome.x) / half_w;                       // -1 .. 1 along the base
  float drawn = smoothstep(0., .06, uGrow * 1.7 - (x * .5 + .5)), risen = smoothstep(.35, 1., uGrow);
  float L = .03 + .46 * exp(-depth / 20.) + .33 * exp(-depth / 85.);
  L += .10 * smoothstep(.15, -.7, x) * smoothstep(0., uDome.z * .35, depth);        // light falls from the left
  L *= risen;
  float edge = smoothstep(1., .72, abs(x));
  for (int k = 0; k < 6; k++) {
    float i = float(k);
    float e = band((x * .5 + .5) * .56, i);                 // the first 2.8 s, where the barks are
    float h = uHill * (1. - .11 * i) * smoothstep(.16, .80 - .07 * i, e) * edge * (.92 + .08 * sin(uTime * .7 + i * 1.3 + x * 3.)) * drawn;
    float body = smoothstep(h + 5., h - 5., q.y) * step(3., h);
    L += body * mix(.17, .10, clamp(q.y / max(h, 1.), 0., 1.));
    L += .42 * exp(-abs(q.y - h) / 2.4) * step(6., h);
  }
  L += .50 * exp(-q.y / 15.) * edge * drawn;
  return L;
}
void main() {
  vec2 px = gl_FragCoord.xy / uDpr;
  vec2 at = (px - vec2(uDome.x, 0.)) / uCell;               // the grid grows from the middle of the base
  vec2 cell = floor(at);
  float n = hash(cell + floor(uTime * 9.) * 17.);
  float L = field((cell + .5) * uCell + vec2(uDome.x, 0.));
  L = L * mix(1., .62, uScatter) + uScatter * step(.001, L) * (n - .4) * .6;
  float t = mix(bayer(cell), hash(cell * 1.7 + 5.), uScatter * .85);
  vec2 l = abs(fract(at) - .5);
  float on = step(t + .02, L) * step(max(l.x, l.y), mix(.32, .52, step(.80, L)));
  float v = on * mix(.38, .92, smoothstep(.15, 1.05, L));
  float out_d = distance(px, uDome.xy) - uDome.z;
  float up = clamp((px.y - uDome.y) / uDome.z, 0., 1.);
  float halo = step(0., out_d) * (.13 * exp(-out_d / 22.) + .07 * exp(-out_d / 90.));
  float rim = exp(-abs(out_d) / 1.1) * mix(.15, .6, up * up);
  float inside = step(out_d, 0.);
  vec3 base = mix(vec3(.0902, .0941, .0941), vec3(.018, .019, .019), inside);
  gl_FragColor = vec4(base + v + (halo + rim * .6) * smoothstep(.35, 1., uGrow), 1.);
}`;

const RING = COMMON + `
uniform vec3 uRing;      // centre, radius
float ring(vec2 q) {
  vec2 d = q - uRing.xy;
  float a = atan(d.y, d.x), r = length(d) / uRing.z;
  float e = band(abs(a) / 3.14159 * .5, 1.) - .45;                    // the bark bends the outline
  float r0 = 1. + .15 * sin(a * 2. + .9) + .08 * sin(a * 3. - 1.4) + .13 * e;
  float w = .19 + .05 * sin(a + 2.2) + .04 * sin(a * 2. - .6);
  float g = (r - r0) / w;
  float light = .74 + .20 * sin(a * 2. + 2.6) + .10 * sin(a * 3. + .4);  // brighter and dimmer stretches
  return light * exp(-g * g * mix(1., .55, step(0., -g))) + .26 * exp(-abs(g) * .62);
}
void main() {
  vec2 px = (floor(gl_FragCoord.xy / uDpr / 3.) + .5) * 3.;
  float w = clamp(uRes.x * .043, 26., 72.);
  float last = uRing.x + uRing.z * .12;                      // clear glass to the right of this line
  float k = floor((px.x - last) / w), f = fract((px.x - last) / w);
  float ribbed = step(px.x, last);
  vec2 q = px;
  q.x += ribbed * (f - .5) * w * 1.15;                      // each rib repeats part of its neighbours' view
  float g = ring(q);
  float shade = mix(1., mix(.72, 1.12, f), ribbed);
  vec3 deep = vec3(.125, .196, .110), sig = vec3(.659, .961, .604);
  float wash = smoothstep(uRes.x * .28, uRes.x, px.x);
  vec3 c = vec3(.016, .019, .016) + deep * wash * wash * mix(1., .75 + .45 * f, ribbed);
  c += mix(deep * 1.3, sig, smoothstep(.05, 1.05, g)) * g * shade * .92;
  c = mix(c, c * (.75 + .5 * hash(floor(px / 3.))), uScatter);
  gl_FragColor = vec4(min(c, sig), 1.);
}`;

function program(gl, frag) {
  const p = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, frag]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  return p;
}

/** layout(width, height) returns the uniforms that depend on the size of the canvas. */
export function field(canvas, kind, layout) {
  const gl = canvas.getContext("webgl", { antialias: false, alpha: false, powerPreference: "low-power" });
  if (!gl) { canvas.classList.add("no-webgl"); return { set() {}, bands() {}, draw() {} }; }
  canvas.style.visibility = "hidden";                         // an undrawn canvas is a black box
  const prog = program(gl, kind === "dome" ? DOME : RING);
  gl.useProgram(prog);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(gl.getAttribLocation(prog, "p"));
  gl.vertexAttribPointer(gl.getAttribLocation(prog, "p"), 2, gl.FLOAT, false, 0, 0);
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  for (const [k, v] of [["WRAP_S", "CLAMP_TO_EDGE"], ["WRAP_T", "CLAMP_TO_EDGE"], ["MIN_FILTER", "LINEAR"], ["MAG_FILTER", "LINEAR"]])
    gl.texParameteri(gl.TEXTURE_2D, gl["TEXTURE_" + k], gl[v]);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

  const values = { uTime: 0, uScatter: 0, uGrow: 1 };
  const at = {};
  let queued = false;
  const draw = () => {
    queued = false;
    const w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    if (!w || !h) return;
    const W = Math.round(w * dpr), H = Math.round(h * dpr);
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; gl.viewport(0, 0, W, H); }
    const all = { uRes: [w, h], uDpr: dpr, ...layout(w, h), ...values };
    for (const [k, v] of Object.entries(all)) {
      const loc = (at[k] ??= gl.getUniformLocation(prog, k));
      if (Array.isArray(v)) gl[`uniform${v.length}f`](loc, ...v); else gl.uniform1f(loc, v);
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    canvas.style.visibility = "";
  };
  const request = () => { if (!queued) { queued = true; requestAnimationFrame(draw); } };
  new ResizeObserver(request).observe(canvas);
  return {
    set(v) { Object.assign(values, v); request(); },
    bands(rows) {
      const data = new Uint8Array(rows.flat().map((v) => Math.round(v * 255)));
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE, rows[0].length, rows.length, 0, gl.LUMINANCE, gl.UNSIGNED_BYTE, data);
      request();
    },
    draw,
  };
}
