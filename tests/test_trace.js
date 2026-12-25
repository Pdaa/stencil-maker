// Every result is redrawn from its final outlines at 2x and flood-filled: it must be exactly one piece.
const T = require('../web/trace.js'), assert = require('assert');
function raster(r, w, h, framed, k = 2) {
  const M = r.margin, W = (w + 2 * M) * k, H = (h + 2 * M) * k, m = new Uint8Array(W * H), rings = [...r.holes]; if (!framed) rings.push(r.outer);
  for (let y = 0; y < H; y++) { const Y = (y + .5) / k - M, xs = [];
    for (const p of rings) for (let i = 0, j = p.length - 1; i < p.length; j = i++) if ((p[i][1] > Y) !== (p[j][1] > Y)) xs.push((p[j][0] - p[i][0]) * (Y - p[i][1]) / (p[j][1] - p[i][1]) + p[i][0]);
    xs.sort((a, b) => a - b); let q = 0;
    for (let x = 0; x < W; x++) { const X = (x + .5) / k - M; while (q < xs.length && xs[q] < X) q++; m[y * W + x] = (q & 1) ^ (framed ? 1 : 0); } }
  return { m, W, H };
}
let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const pics = {
  rings: (x, y) => (Math.floor(Math.hypot(x - 200, y - 150) / 18) % 2 ? 0 : 255),
  dots: (x, y) => (Math.hypot(x % 50 - 25, y % 50 - 25) < 15 ? 0 : 255),
  checker: (x, y) => ((x / 40 | 0) + (y / 40 | 0)) % 2 ? 0 : 255,
  hairlines: (x, y) => (x % 23 < 2 || y % 61 < 1 ? 0 : 255),
  black: () => 0, white: () => 255,
};
const w = 400, h = 300, base = { margin: 30, thr: 128, minArea: 30, minWidth: 5, bridge: 7, supports: 2, style: 'auto', kerf: 0.5, edits: [] };
for (let k = 0; k < 6; k++) { const n = T.blur(Float32Array.from({ length: w * h }, () => rnd() * 255), w, h, 2 + k * 1.5); let lo = 255, hi = 0; for (const v of n) { lo = Math.min(lo, v); hi = Math.max(hi, v); } pics['noise' + k] = (x, y) => (n[y * w + x] - lo) / (hi - lo) * 255; }
let n = 0;
for (const [name, f] of Object.entries(pics)) {
  const g = new Float32Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) g[y * w + x] = f(x, y);
  for (const dark of ['cut', 'keep']) for (const framed of dark === 'cut' ? [true] : [true, false]) for (const style of ['auto', 'vertical', 'horizontal']) for (const kerf of [0, 0.5, 5]) {
    const edits = style === 'auto' ? [] : [{ type: 'cut', pts: [[50, 20], [350, 280]], r: 6 }, { type: 'ban', pts: [[200, 150]], r: 60 }];
    const r = T.trace(g, w, h, { ...base, dark, framed, style, kerf, edits });
    if (!framed && !r.outer) { assert(name === 'white'); continue; }
    const q = raster(r, w, h, framed), L = T.label(q.m, q.W, q.H, 1, false);
    assert.strictEqual(L.area.filter(a => a > 0).length, 1, `${name} ${dark} framed=${framed} ${style} kerf=${kerf}: ${L.n} pieces ${L.area.slice(1, 6)}`); n++;
  }
}
const flat = Float32Array.from({ length: 4000 }, (_, i) => [10, 64, 124, 192, 255][i % 5]);
assert.deepStrictEqual(T.tones(flat, 4).map((t, i) => t > [192, 124, 64, 10][i] && t <= [255, 192, 124, 64][i]), [true, true, true, true]);
console.log(n + ' sheets, each exactly one piece');
