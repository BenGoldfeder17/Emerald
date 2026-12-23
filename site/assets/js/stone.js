// The emerald of the hero: the 16 x 16 pixel mark as a solid of small blocks, drawn with plain WebGL.
// The page shows a still picture first (assets/stone.webp). This file replaces it once the first frame is ready,
// and leaves it alone without WebGL or when the visitor asks for less motion.

const ROWS = `
................
.....aaaaaa.....
....abbbbcca....
...abddbbccea...
..abdbbbbcceea..
..abbdddddceea..
..abbdbbbcfeea..
..abbdbbccfefa..
..abcdbcccfefa..
..accdcccefffa..
..acccfffffefa..
..acceeeeeeffa..
...aceeeefffa...
....aeeffffa....
.....aaaaaa.....
................`.trim().split("\n");
const COLORS = { a: "07331b", b: "68ec96", c: "22c860", d: "dcffe8", e: "129644", f: "0b6e34" };

// The pose of the still picture. The turning starts from it, so the change from picture to canvas is not seen.
export const REST = { yaw: -0.52, pitch: 0.16 };

const VERTEX = `
attribute vec3 position, normal, tint;
attribute vec2 corner;
attribute float shade;
uniform mat3 turn;
uniform float zoom;
varying vec3 vNormal, vTint, vPlace;
varying vec2 vCorner;
varying float vShade;
void main() {
  vec3 p = turn * position;
  vPlace = p; vNormal = normal; vTint = tint; vCorner = corner; vShade = shade;
  float w = 46.0 - p.z;                       // the camera stands 46 blocks away
  gl_Position = vec4(p.xy * zoom, (0.5 - p.z / 40.0) * w * 0.5, w);
}`;

const FRAGMENT = `
precision highp float;
uniform mat3 turn;
varying vec3 vNormal, vTint, vPlace;
varying vec2 vCorner;
varying float vShade;

// A room with a large window up on the left, a strip light on the right and a dim green floor.
float box(vec3 d, vec3 to, float size, float soft) { return smoothstep(size - soft, size + soft, dot(d, to)); }
vec3 room(vec3 d) {
  vec3 c = mix(vec3(.015, .07, .04), vec3(.10, .24, .17), smoothstep(-.8, .9, d.y));
  c += vec3(.96, 1., .95) * 2.3 * box(d, normalize(vec3(-.55, .62, .56)), .90, .035);
  c += vec3(.72, 1., .86) * 1.2 * box(d, normalize(vec3(.86, .18, .48)), .955, .02);
  c += vec3(.45, 1., .70) * .8 * box(d, normalize(vec3(.25, -.75, .35)), .90, .08);
  return c;
}

void main() {
  // Each block gets a rounded edge: near a border the normal leans outward, as a small chamfer would.
  vec3 n = vNormal, side = abs(n.x) > .5 ? vec3(0., 0., 1.) : vec3(1., 0., 0.), up = cross(n, side);
  vec2 e = vCorner * 2. - 1., lean = sign(e) * smoothstep(.76, 1., abs(e));
  n = normalize(turn * normalize(n + side * lean.x * .75 + up * lean.y * .75));

  vec3 look = normalize(vec3(0., 0., 46.) - vPlace), back = reflect(-look, n);
  float facing = max(dot(n, look), 0.), glance = pow(1. - facing, 4.);
  float key = max(dot(n, normalize(vec3(-.5, .68, .6))), 0.), fill = max(dot(n, normalize(vec3(.8, -.05, .45))), 0.);
  float seam = 1. - .42 * smoothstep(.93, 1., max(abs(e.x), abs(e.y)));

  vec3 c = vTint * (.30 + 1.02 * key + .30 * fill) * vShade * seam;
  c += vTint * vTint * .35 * (1. - facing);                    // light that has passed through the stone
  c += room(back) * mix(.055, .55, glance) * mix(.6, 1., vShade);
  c = c / (1. + .16 * c);
  gl_FragColor = vec4(pow(c, vec3(1. / 2.2)), 1.);
}`;

/** The visible faces of the solid. Its thickness grows toward the middle, so that it is a cut stone from the side too. */
function build() {
  const at = (x, y) => (ROWS[y] || "")[x] || ".", filled = (x, y) => at(x, y) !== ".";
  const depth = (x, y) => {                                    // 1 at the rim, 2 inside it, 3 on the table
    if (!filled(x, y)) return 0;
    for (let r = 1; r < 3; r++) if (![[r, 0], [-r, 0], [0, r], [0, -r]].every(([a, b]) => filled(x + a, y + b))) return r;
    return 3;
  };
  const solid = (x, y, z) => Math.abs(z) < depth(x, y);
  const linear = (hex) => [0, 2, 4].map((i) => (parseInt(hex.slice(i, i + 2), 16) / 255) ** 2.2);
  const out = [], index = [];
  const DIRS = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) for (let z = -2; z <= 2; z++) {
    if (!solid(x, y, z)) continue;
    const vary = 0.93 + 0.14 * (((x * 73 + y * 151 + z * 37) % 17) / 16), tint = linear(COLORS[at(x, y)]).map((v) => v * vary);
    for (const n of DIRS) {
      // n is in the picture's axes (y down); up in the scene is -y.
      if (solid(x + n[0], y + n[1], z + n[2])) continue;
      const N = [n[0], -n[1], n[2]];
      const s = Math.abs(N[0]) > 0.5 ? [0, 0, 1] : [1, 0, 0];
      const u = [N[1] * s[2] - N[2] * s[1], N[2] * s[0] - N[0] * s[2], N[0] * s[1] - N[1] * s[0]];
      const first = out.length / 12;
      for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
        const p = [0, 1, 2].map((i) => (N[i] + s[i] * a + u[i] * b) / 2);
        // Corners that touch a neighbor in front of the face are darker.
        const near = (i, j) => solid(x + n[0] + s[0] * i + u[0] * j, y + n[1] - s[1] * i - u[1] * j, z + n[2] + s[2] * i + u[2] * j) ? 1 : 0;
        const hits = near(a, 0) + near(0, b) + near(a, b);
        out.push(x - 7.5 + p[0], 7.5 - y + p[1], z + p[2], ...N, ...tint, (a + 1) / 2, (b + 1) / 2, 1 - 0.17 * hits);
      }
      index.push(first, first + 1, first + 2, first, first + 2, first + 3);
    }
  }
  return { data: new Float32Array(out), index: new Uint16Array(index) };
}

/** Prepares a canvas and returns draw(yaw, pitch), or null where WebGL is not to be had. */
export function createStone(canvas) {
  const gl = canvas.getContext("webgl", { alpha: true, antialias: true, powerPreference: "low-power" });
  if (!gl) return null;
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source); gl.compileShader(shader); gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
  gl.useProgram(program);
  const { data, index } = build();
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, index, gl.STATIC_DRAW);
  let offset = 0;
  for (const [name, size] of [["position", 3], ["normal", 3], ["tint", 3], ["corner", 2], ["shade", 1]]) {
    const at = gl.getAttribLocation(program, name);
    gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, size, gl.FLOAT, false, 48, offset); offset += size * 4;
  }
  const turn = gl.getUniformLocation(program, "turn"), zoom = gl.getUniformLocation(program, "zoom");
  gl.enable(gl.DEPTH_TEST); gl.clearColor(0, 0, 0, 0);
  return (yaw, pitch) => {
    const a = Math.cos(yaw), b = Math.sin(yaw), c = Math.cos(pitch), d = Math.sin(pitch);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix3fv(turn, false, [a, d * b, -c * b, 0, c, d, b, -d * a, c * a]);
    gl.uniform1f(zoom, 5.55);
    gl.drawElements(gl.TRIANGLES, index.length, gl.UNSIGNED_SHORT, 0);
  };
}

/** Puts the turning stone over the still picture. `button` stops and starts it. */
export function mountStone(figure, button) {
  const less = matchMedia("(prefers-reduced-motion: reduce)");
  if (less.matches) return;
  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-hidden", "true");
  const draw = createStone(canvas);
  if (!draw) return;

  let yaw = REST.yaw, last = 0, frame = 0, speed = 0, seen = true, stopped = false, gone = false;
  const aim = { x: 0, y: 0 }, lean = { x: 0, y: 0 };            // where the pointer is, and how far the stone has followed

  const size = () => {
    const side = Math.round(figure.clientWidth * Math.min(devicePixelRatio || 1, 2));
    if (canvas.width !== side) canvas.width = canvas.height = side;
  };
  const paint = () => draw(yaw + lean.x, REST.pitch + lean.y);
  const step = (now) => {
    const dt = Math.min((now - last) / 1000, 0.05); last = now;
    speed += ((stopped ? 0 : 1) - speed) * Math.min(dt * 1.6, 1);
    yaw += dt * speed * 0.42 * (1 - 0.55 * Math.cos(2 * yaw));  // it lingers on its two faces and passes its edge quickly
    for (const k of ["x", "y"]) lean[k] += ((stopped ? 0 : aim[k]) - lean[k]) * Math.min(dt * 3, 1);
    paint();
    const still = stopped && speed < 0.004 && Math.abs(lean.x) + Math.abs(lean.y) < 0.002;
    frame = still ? 0 : requestAnimationFrame(step);
  };
  const run = () => {
    const wanted = !gone && seen && !document.hidden && !less.matches;
    if (wanted && !frame) { last = performance.now(); frame = requestAnimationFrame(step); }
    if (!wanted && frame) { cancelAnimationFrame(frame); frame = 0; }
  };

  size(); paint();
  figure.append(canvas); figure.classList.add("is-live");
  button.hidden = false;
  button.addEventListener("click", () => {
    stopped = !stopped;
    button.querySelector("span").textContent = stopped ? "Turn again" : "Stop turning";
    button.classList.toggle("is-stopped", stopped);
    run();
  });
  addEventListener("pointermove", (e) => {
    if (gone || !seen || stopped || e.pointerType !== "mouse") return;
    const r = figure.getBoundingClientRect(), clamp = (v) => Math.max(-1, Math.min(1, v));
    aim.x = 0.34 * clamp((e.clientX - r.left - r.width / 2) / innerWidth * 1.6);
    aim.y = 0.24 * clamp((e.clientY - r.top - r.height / 2) / innerHeight * 1.6);
  }, { passive: true });
  const sizes = new ResizeObserver(() => { size(); paint(); }), sight = new IntersectionObserver((list) => { seen = list.at(-1).isIntersecting; run(); });
  sizes.observe(figure); sight.observe(figure);
  document.addEventListener("visibilitychange", run);
  // Back to the still picture, for good.
  const back = () => { gone = true; run(); sizes.disconnect(); sight.disconnect(); canvas.remove(); figure.classList.remove("is-live"); button.hidden = true; };
  less.addEventListener("change", () => { if (less.matches) back(); });
  canvas.addEventListener("webglcontextlost", back);
  run();
}
