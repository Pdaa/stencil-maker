/* Tracing engine: grey picture in, one connected sheet of material out. Works in pixels; the page converts to mm.
   Material pixels are 1, cut-away pixels 0. Material is joined edge to edge (4 neighbours), so a corner touch never counts as connected. */
(function (root) {
  'use strict';
  const INF = 1e12;

  function blur(src, w, h, sigma) {
    if (sigma < 0.05) return Float32Array.from(src);
    const r = Math.ceil(sigma * 3), k = []; let s = 0;
    for (let i = -r; i <= r; i++) { const v = Math.exp(-(i * i) / (2 * sigma * sigma)); k.push(v); s += v; }
    for (let i = 0; i < k.length; i++) k[i] /= s;
    const a = new Float32Array(w * h), b = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let v = 0; const o = y * w;
      if (x >= r && x < w - r) for (let i = -r; i <= r; i++) v += src[o + x + i] * k[i + r];
      else for (let i = -r; i <= r; i++) v += src[o + Math.min(w - 1, Math.max(0, x + i))] * k[i + r];
      a[o + x] = v;
    }
    for (let y = 0; y < h; y++) for (let i = -r; i <= r; i++) {
      const o = Math.min(h - 1, Math.max(0, y + i)) * w, t = y * w, q = k[i + r];
      for (let x = 0; x < w; x++) b[t + x] += a[o + x] * q;
    }
    return b;
  }
  function boxBlur(src, w, h, r) {   // wide blur for local contrast
    let a = Float32Array.from(src);
    for (let n = 0; n < 2; n++) for (const [len, cnt, st, ln] of [[w, h, 1, w], [h, w, w, 1]]) {
      const b = new Float32Array(w * h), c = v => v < 0 ? 0 : v >= len ? len - 1 : v;
      for (let j = 0; j < cnt; j++) {
        const o = j * ln; let s = 0;
        for (let i = -r; i <= r; i++) s += a[o + c(i) * st];
        for (let i = 0; i < len; i++) { b[o + i * st] = s / (2 * r + 1); s += a[o + c(i + r + 1) * st] - a[o + c(i - r) * st]; }
      }
      a = b;
    }
    return a;
  }
  function otsu(g) {
    const H = new Float64Array(256); for (const v of g) H[Math.max(0, Math.min(255, v | 0))]++;
    let sum = 0; for (let i = 0; i < 256; i++) sum += i * H[i];
    let wb = 0, sb = 0, best = -1, lo = 128, hi = 128;
    for (let i = 0; i < 256; i++) {
      wb += H[i]; if (!wb) continue; const wf = g.length - wb; if (!wf) break;
      sb += i * H[i]; const d = sb / wb - (sum - sb) / wf, v = wb * wf * d * d;
      if (v > best * (1 + 1e-9)) { best = v; lo = hi = i; } else if (v >= best * (1 - 1e-9)) hi = i;
    }
    return Math.round((lo + hi) / 2) + 1;
  }

  /* n thresholds, light to dark, that split the picture into its n + 1 most natural tones */
  function tones(g, n) {
    if (n < 2) return [otsu(g)];
    const P = new Float64Array(257), Q = new Float64Array(257), R = new Float64Array(257), H = new Float64Array(256); for (const v of g) H[Math.max(0, Math.min(255, v | 0))]++;
    for (let i = 0; i < 256; i++) { P[i + 1] = P[i] + H[i]; Q[i + 1] = Q[i] + i * H[i]; R[i + 1] = R[i] + i * i * H[i]; }
    const cost = (a, b) => { const w = P[b] - P[a], s = Q[b] - Q[a]; return w ? R[b] - R[a] - s * s / w : 0; }, mean = (a, b) => P[b] > P[a] ? (Q[b] - Q[a]) / (P[b] - P[a]) : (a + b) / 2;
    let D = Float64Array.from({ length: 257 }, (_, b) => cost(0, b)); const back = [];
    for (let k = 1; k <= n; k++) { const E = new Float64Array(257).fill(INF * 1e6), B = new Int32Array(257); for (let b = k + 1; b <= 256; b++) for (let a = k; a < b; a++) { const c = D[a] + cost(a, b); if (c < E[b]) { E[b] = c; B[b] = a; } } D = E; back.push(B); }
    const cut = [256]; for (let k = n - 1; k >= 0; k--) cut.unshift(back[k][cut[0]]); cut.unshift(0);
    const out = []; for (let i = 1; i <= n; i++) out.unshift(Math.round((mean(cut[i - 1], cut[i]) + mean(cut[i], cut[i + 1])) / 2)); return out;
  }

  /* squared distance from every pixel to the nearest pixel where test[i] === want, and which pixel that is */
  function edt(m, w, h, want) {
    const N = w * h, d = new Float64Array(N), f = new Int32Array(N).fill(-1), n = Math.max(w, h);
    for (let x = 0; x < w; x++) {
      let last = -1;
      for (let y = 0; y < h; y++) { const i = y * w + x; if (m[i] === want) last = y; if (last < 0) d[i] = INF; else { d[i] = (y - last) ** 2; f[i] = last * w + x; } }
      last = -1;
      for (let y = h - 1; y >= 0; y--) { const i = y * w + x; if (m[i] === want) last = y; if (last >= 0 && (last - y) ** 2 < d[i]) { d[i] = (last - y) ** 2; f[i] = last * w + x; } }
    }
    const v = new Int32Array(n), z = new Float64Array(n + 1), g = new Float64Array(n), gf = new Int32Array(n);
    for (let y = 0; y < h; y++) {
      const o = y * w; let k = -1;
      for (let x = 0; x < w; x++) { g[x] = d[o + x]; gf[x] = f[o + x]; }
      for (let q = 0; q < w; q++) {
        if (g[q] >= INF) continue;
        let s = -INF;
        while (k >= 0) { s = ((g[q] + q * q) - (g[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]); if (s <= z[k]) k--; else break; }
        if (k < 0) s = -INF;
        k++; v[k] = q; z[k] = s; z[k + 1] = INF;
      }
      if (k < 0) continue;
      let j = 0;
      for (let q = 0; q < w; q++) { while (j < k && z[j + 1] < q) j++; d[o + q] = (q - v[j]) ** 2 + g[v[j]]; f[o + q] = gf[v[j]]; }
    }
    return { d, f };
  }

  function label(m, w, h, val, eight) {
    const N = w * h, L = new Int32Array(N), st = new Int32Array(N), area = [0], cx = [0], cy = [0], box = [null]; let n = 0;
    for (let s = 0; s < N; s++) {
      if (m[s] !== val || L[s]) continue;
      L[s] = ++n; let p = 0, a = 0, X = 0, Y = 0, x0 = w, x1 = 0, y0 = h, y1 = 0; st[p++] = s;
      while (p) {
        const i = st[--p], x = i % w, y = (i - x) / w; a++; X += x; Y += y;
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          if ((!dx && !dy) || (!eight && dx && dy)) continue;
          const u = x + dx, t = y + dy; if (u < 0 || t < 0 || u >= w || t >= h) continue;
          const j = t * w + u; if (m[j] === val && !L[j]) { L[j] = n; st[p++] = j; }
        }
      }
      area.push(a); cx.push(X / a); cy.push(Y / a); box.push([x0, y0, x1, y1]);
    }
    return { L, n, area, cx, cy, box };
  }

  function disc(m, w, h, cx, cy, r, val) {
    for (let y = Math.max(0, Math.ceil(cy - r)); y <= Math.min(h - 1, cy + r); y++) for (let x = Math.max(0, Math.ceil(cx - r)); x <= Math.min(w - 1, cx + r); x++)
      if ((x - cx) ** 2 + (y - cy) ** 2 <= r * r) m[y * w + x] = val;
  }
  function bar(m, w, h, ax, ay, bx, by, bw, ext, val) {   // a straight strip of width bw from a to b, running ext into the material at each end
    const L = Math.hypot(bx - ax, by - ay) || 1, ux = (bx - ax) / L, uy = (by - ay) / L, r = bw / 2 + ext + 1;
    for (let y = Math.max(0, Math.floor(Math.min(ay, by) - r)); y <= Math.min(h - 1, Math.max(ay, by) + r); y++)
      for (let x = Math.max(0, Math.floor(Math.min(ax, bx) - r)); x <= Math.min(w - 1, Math.max(ax, bx) + r); x++) {
        const t = (x - ax) * ux + (y - ay) * uy, s = Math.abs((x - ax) * uy - (y - ay) * ux);
        if (t >= -ext && t <= L + ext && s <= bw / 2) m[y * w + x] = val;
      }
  }

  /* Widen material that is thinner than 2r: necks and thin lines, but not the points of sharp corners. */
  function thicken(m, w, h, r) {
    if (r < 1) return 0;
    const N = w * h, D = edt(m, w, h, 0).d, core = new Uint8Array(N);
    for (let i = 0; i < N; i++) core[i] = m[i] && D[i] >= r * r ? 1 : 0;
    const O = edt(core, w, h, 1).d, thin = new Uint8Array(N);
    for (let i = 0; i < N; i++) thin[i] = m[i] && O[i] > (r + 0.7) ** 2 ? 1 : 0;
    const T = label(thin, w, h, 1, true); if (!T.n) return 0;
    const far = new Float64Array(T.n + 1), touch = new Uint8Array(N);
    for (let i = 0; i < N; i++) if (thin[i]) {
      if (O[i] > far[T.L[i]]) far[T.L[i]] = O[i];
      const x = i % w, y = (i / w) | 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const u = x + dx, t = y + dy; if (u < 0 || t < 0 || u >= w || t >= h) continue; const j = t * w + u; if (m[j] && !thin[j]) { touch[i] = 1; } }
    }
    const C = label(touch, w, h, 1, true), ends = new Int32Array(T.n + 1), seen = new Uint8Array(C.n + 1);
    for (let i = 0; i < N; i++) if (touch[i] && !seen[C.L[i]]) { seen[C.L[i]] = 1; ends[T.L[i]]++; }
    const list = [];
    for (let i = 0; i < N; i++) if (thin[i]) { const k = T.L[i]; if (ends[k] !== 1 || Math.sqrt(far[k]) > 5 * r) list.push(i); }
    if (!list.length) return 0;
    const s = Uint8Array.from(m), at = (x, y) => x < 0 || y < 0 || x >= w || y >= h ? 1 : s[y * w + x];   // Zhang-Suen thinning of just those parts
    let live = list;
    for (let it = 0; it < r + 3; it++) for (let ph = 0; ph < 2; ph++) {
      const del = [];
      for (const i of live) {
        const x = i % w, y = (i / w) | 0, p = [at(x, y - 1), at(x + 1, y - 1), at(x + 1, y), at(x + 1, y + 1), at(x, y + 1), at(x - 1, y + 1), at(x - 1, y), at(x - 1, y - 1)];
        let b = 0, a = 0; for (let k = 0; k < 8; k++) { b += p[k]; if (!p[k] && p[(k + 1) & 7]) a++; }
        if (b < 2 || b > 6 || a !== 1) continue;
        if (ph ? (p[0] * p[2] * p[6] || p[0] * p[4] * p[6]) : (p[0] * p[2] * p[4] || p[2] * p[4] * p[6])) continue;
        del.push(i);
      }
      if (!del.length) continue;
      for (const i of del) s[i] = 0;
      live = live.filter(i => s[i]);
    }
    for (const i of live) disc(m, w, h, i % w, (i / w) | 0, r, 1);
    return live.length;
  }

  /* Join every loose piece of material to the rest with bridges. Returns the bridges drawn. */
  function connect(m, w, h, o, tone, first) {
    const { L, n, cx, cy, area, box } = label(m, w, h, 1, false); if (n < 2) return [];
    let main = 1; if (o.framed) main = L[0]; else for (let i = 2; i <= n; i++) if (area[i] > area[main]) main = i;
    const { f } = edt(m, w, h, 1), C = [], ban = o.bans || [], bw = o.bridge;
    const price = (a, b, extra) => {
      const ax = a % w, ay = (a / w) | 0, bx = b % w, by = (b / w) | 0, dx = bx - ax, dy = by - ay, len = Math.hypot(dx, dy);
      let t = 0; for (let k = 1; k < 8; k++) t += tone[Math.round(ay + dy * k / 8) * w + Math.round(ax + dx * k / 8)];
      let c = (len + bw * 0.5) * (0.35 + t / 7) * (1 + 0.2 * (2 * dx * dy / (len * len || 1)) ** 2) + extra, bad = false;   // hides in the tones closest to material; straight up or across wins ties
      for (const q of ban) {
        const s = Math.max(0, Math.min(1, ((q.x - ax) * dx + (q.y - ay) * dy) / (len * len || 1)));
        if (Math.hypot(ax + dx * s - q.x, ay + dy * s - q.y) < q.r) { c = c * 60 + 1e4; bad = true; }
      }
      return { a, b, A: L[a], B: L[b], c, bad };
    };
    const seen = new Set(), wantV = o.style === 'vertical', wantH = o.style === 'horizontal', pen = wantV || wantH ? 25 : 1;
    const add = (a, b) => { const k = a < b ? a * w * h + b : b * w * h + a; if (seen.has(k)) return; seen.add(k); const q = price(a, b, 0); q.c = q.c * pen + (pen > 1 ? 1e3 : 0); C.push(q); };
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (x + 1 < w && L[f[i]] !== L[f[i + 1]]) add(f[i], f[i + 1]);
      if (y + 1 < h && L[f[i]] !== L[f[i + w]]) add(f[i], f[i + w]);
    }
    if (pen > 1) {   // straight up-down or left-right crossings, best through the middle of the part, like stencil lettering
      const [P, Q, sp, sq] = wantV ? [w, h, 1, w] : [h, w, w, 1], mid = wantV ? cx : cy;
      for (let p = 0; p < P; p++) { let last = -1; for (let q = 0; q < Q; q++) {
        const i = p * sp + q * sq; if (!m[i]) continue;
        if (last >= 0 && L[last] !== L[i]) { const s = L[i] === main ? L[last] : L[last] === main ? L[i] : area[L[i]] < area[L[last]] ? L[i] : L[last]; C.push(price(last, i, 0.8 * Math.abs(p - mid[s]))); }
        last = i;
      } }
    }
    C.sort((p, q) => p.c - q.c);
    const up = Int32Array.from({ length: n + 1 }, (_, i) => i), find = i => { while (up[i] !== i) i = up[i] = up[up[i]]; return i; };
    const used = [], at = Array.from({ length: n + 1 }, () => []);
    const ang = (k, p) => Math.atan2(((p / w) | 0) - cy[k], p % w - cx[k]);
    const take = q => { used.push(q); at[q.A].push(ang(q.A, q.a)); at[q.B].push(ang(q.B, q.b)); };
    for (const q of C) { const a = find(q.A), b = find(q.B); if (a !== b) { up[a] = b; take(q); } }
    if (o.supports > 1 && first) {   // more holding points, spread around the part
      const per = Array.from({ length: n + 1 }, () => []);
      for (const q of C) if (!q.bad) { if (q.A !== main) per[q.A].push(q); if (q.B !== main) per[q.B].push(q); }
      const order = []; for (let i = 1; i <= n; i++) if (i !== main) order.push(i);
      order.sort((a, b) => area[b] - area[a]);
      for (const k of order) {
        const size = Math.max(box[k][2] - box[k][0], box[k][3] - box[k][1]), want = size < bw * 2.5 ? 1 : size < bw * 6 ? Math.min(2, o.supports) : o.supports, ideal = 2 * Math.PI / want;
        while (at[k].length < want && per[k].length) {
          let best = null, bc = INF; const cap = per[k][0].c * 6 + bw * 6;
          for (const q of per[k]) {
            if (q.c > cap || q.c >= bc) break;
            const t = ang(k, q.A === k ? q.a : q.b); let sep = Math.PI;
            for (const u of at[k]) { let d = Math.abs(t - u) % (2 * Math.PI); if (d > Math.PI) d = 2 * Math.PI - d; sep = Math.min(sep, d); }
            if (sep < ideal * 0.45) continue;
            const c = q.c * (1 + 2 * (1 - Math.min(1, sep / Math.min(ideal, Math.PI))));
            if (c < bc) { bc = c; best = q; }
          }
          if (!best) break; take(best);
        }
      }
    }
    return used.map(q => { const b = { ax: q.a % w, ay: (q.a / w) | 0, bx: q.b % w, by: (q.b / w) | 0 }; bar(m, w, h, b.ax, b.ay, b.bx, b.by, bw, bw * 0.3 + 1, 1); return b; });
  }

  /* Outlines where the field crosses iso, by marching squares. Positive area = outside edge of material, negative = hole. */
  function contours(F, w, h, iso, pad) {
    const W = w + 2, H = h + 2, G = new Float32Array(W * H).fill(pad);
    for (let y = 0; y < h; y++) G.set(F.subarray(y * w, y * w + w), (y + 1) * W + 1);
    const next = new Int32Array(2 * W * H).fill(-1), SEG = [[], ['T', 'L'], ['R', 'T'], ['R', 'L'], ['B', 'R'], ['T', 'L', 'B', 'R'], ['B', 'T'], ['B', 'L'], ['L', 'B'], ['T', 'B'], ['R', 'T', 'L', 'B'], ['R', 'B'], ['L', 'R'], ['T', 'R'], ['L', 'T'], []];
    for (let y = 0; y < H - 1; y++) for (let x = 0; x < W - 1; x++) {
      const i = y * W + x, c = (G[i] >= iso ? 1 : 0) | (G[i + 1] >= iso ? 2 : 0) | (G[i + W + 1] >= iso ? 4 : 0) | (G[i + W] >= iso ? 8 : 0), s = SEG[c];
      if (!s.length) continue;
      const e = k => k === 'T' ? 2 * i : k === 'B' ? 2 * (i + W) : k === 'L' ? 2 * i + 1 : 2 * (i + 1) + 1;
      for (let k = 0; k < s.length; k += 2) next[e(s[k])] = e(s[k + 1]);
    }
    const out = [];
    for (let s = 0; s < next.length; s++) {
      if (next[s] < 0) continue;
      const pts = []; let e = s;
      while (next[e] >= 0) {
        const i = e >> 1, x = i % W, y = (i / W) | 0, j = e & 1 ? i + W : i + 1, t = Math.max(0, Math.min(1, (iso - G[i]) / (G[j] - G[i] || 1)));
        pts.push(e & 1 ? [x - 1, y - 1 + t] : [x - 1 + t, y - 1]);
        const q = next[e]; next[e] = -1; e = q;
      }
      if (pts.length > 2) out.push(pts);
    }
    return out;
  }
  function areaOf(p) { let a = 0; for (let i = 0, j = p.length - 1; i < p.length; j = i++) a += p[j][0] * p[i][1] - p[i][0] * p[j][1]; return a / 2; }
  function inside(p, x, y) { let c = false; for (let i = 0, j = p.length - 1; i < p.length; j = i++) if ((p[i][1] > y) !== (p[j][1] > y) && x < (p[j][0] - p[i][0]) * (y - p[i][1]) / (p[j][1] - p[i][1]) + p[i][0]) c = !c; return c; }
  function simplify(p, tol) {
    const n = p.length; if (n < 8) return p;
    let far = 0, bd = -1; for (let i = 1; i < n; i++) { const d = (p[i][0] - p[0][0]) ** 2 + (p[i][1] - p[0][1]) ** 2; if (d > bd) { bd = d; far = i; } }
    const q = p.concat([p[0]]), keep = new Uint8Array(n + 1), st = [[0, far], [far, n]]; keep[0] = keep[far] = keep[n] = 1;
    while (st.length) {
      const [a, b] = st.pop(), [ax, ay] = q[a], dx = q[b][0] - ax, dy = q[b][1] - ay, L2 = dx * dx + dy * dy; let m = tol * tol, k = -1;
      for (let i = a + 1; i < b; i++) { const ex = q[i][0] - ax, ey = q[i][1] - ay, t = L2 ? Math.max(0, Math.min(1, (ex * dx + ey * dy) / L2)) : 0, d = (ex - t * dx) ** 2 + (ey - t * dy) ** 2; if (d > m) { m = d; k = i; } }
      if (k > 0) { keep[k] = 1; st.push([a, k], [k, b]); }
    }
    const r = p.filter((_, i) => keep[i]); return r.length > 2 ? r : p;
  }
  function phi(z) { const t = 1 / (1 + 0.2316419 * Math.abs(z)), d = 0.3989423 * Math.exp(-z * z / 2), p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); return z > 0 ? 1 - p : p; }

  /* g: grey picture 0..255, w x h.
     o: dark ('cut' = dark is cut away, 'keep' = dark stays), framed, margin, thr, minArea, minWidth, bridge, supports, style, kerf (all px),
        edits [{type:'fill'|'cut', pts:[[x,y]], r}, {type:'bridge', pts}, {type:'ban', pts}] in picture pixels */
  function trace(g, w, h, o) {
    const M0 = Math.max(4, Math.round(o.margin)), W = w + 2 * M0, H = h + 2 * M0, N = W * H, pad = o.framed ? 1 : 0;
    const m = new Uint8Array(N).fill(pad), tone = new Float32Array(N).fill(1), keep = o.dark === 'keep';
    const lo = Math.max(1, o.thr), hi = Math.max(1, 255 - o.thr);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const v = g[y * w + x], i = (y + M0) * W + x + M0, dark = v < o.thr;
      m[i] = dark === keep ? 1 : 0;
      tone[i] = Math.min(1, dark ? (o.thr - v) / lo : (v - o.thr) / hi);
    }
    let dropped = 0;
    if (o.minArea > 1) {
      const c = label(m, W, H, 0, true); for (let i = 0; i < N; i++) if (!m[i] && c.area[c.L[i]] < o.minArea) m[i] = 1;
      const k = label(m, W, H, 1, false), big = Math.max(...k.area.slice(0, 5e4)); for (let i = 1; i <= k.n; i++) if (k.area[i] < o.minArea && k.area[i] < big) dropped++;
      for (let i = 0; i < N; i++) if (m[i] && k.area[k.L[i]] < o.minArea && k.area[k.L[i]] < big) m[i] = 0;
    }
    thicken(m, W, H, o.minWidth / 2);
    const E = (o.edits || []).map(e => ({ ...e, pts: e.pts.map(p => [p[0] + M0, p[1] + M0]) })), bw = Math.max(3, o.bridge), bridges = [];
    for (const e of E) if (e.type === 'fill' || e.type === 'cut') {
      const val = e.type === 'fill' ? 1 : 0, p = e.pts;
      disc(m, W, H, p[0][0], p[0][1], e.r, val);
      for (let i = 1; i < p.length; i++) { bar(m, W, H, p[i - 1][0], p[i - 1][1], p[i][0], p[i][1], 2 * e.r, 0, val); disc(m, W, H, p[i][0], p[i][1], e.r, val); }
      if (pad) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (x < M0 || y < M0 || x >= W - M0 || y >= H - M0) m[y * W + x] = 1;   // the frame stays whole
    }
    E.forEach((e, id) => { if (e.type !== 'bridge') return; const [[ax, ay], [bx, by]] = e.pts; bar(m, W, H, ax, ay, bx, by, bw, 0, 1); bridges.push({ ax, ay, bx, by, edit: id }); });
    const pieces = label(m, W, H, 1, false).n;
    const opt = { framed: !!pad, bridge: bw, supports: o.supports, style: o.style, bans: E.filter(e => e.type === 'ban').map(e => ({ x: e.pts[0][0], y: e.pts[0][1], r: e.r })) };
    const S = 1, nw = Math.max(4, Math.min(o.minWidth, bw)); let F, bin = m, necks = 0;
    for (let it = 0; it < 10; it++) {
      bridges.push(...connect(bin, W, H, opt, tone, it === 0));
      F = blur(bin, W, H, S);
      const b = new Uint8Array(N); for (let i = 0; i < N; i++) b[i] = F[i] >= 0.5 ? 1 : 0;
      const c = label(b, W, H, 1, false);
      if (c.n < 2) {                                             // checked on the smoothed shape, the one that gets cut
        const e = Math.max(1.01, 0.3 * nw), D = edt(b, W, H, 0).d, core = new Uint8Array(N);   // one piece, but is it held by a thread? shave the edges and see
        for (let i = 0; i < N; i++) core[i] = b[i] && D[i] > e * e ? 1 : 0;
        const k = label(core, W, H, 1, false); if (k.n < 2 || it === 9) break;
        const small = Math.max(6, o.minArea * 0.25); let n = 0;
        for (let i = 0; i < N; i++) if (core[i] && k.area[k.L[i]] < small) core[i] = 0;
        for (const q of connect(core, W, H, { ...opt, bridge: nw, bans: [], style: 'auto', supports: 1 }, tone, false)) { bar(b, W, H, q.ax, q.ay, q.bx, q.by, nw, nw * 0.3 + 1, 1); necks++; n++; }
        if (!n) break;
        bin = b; continue;
      }
      const top = Math.max(...c.area.slice(0, 5e4));             // rounding left crumbs: drop the tiny ones, bridge the rest again
      for (let i = 0; i < N; i++) if (b[i] && c.area[c.L[i]] < top && (it > 6 || c.area[c.L[i]] < Math.max(12, o.minArea))) b[i] = 0;
      bin = b;
    }
    let grow = Math.max(0, o.kerf / 2); const whole = Math.floor(grow);
    if (whole) { const d = edt(bin, W, H, 1).d, b = new Uint8Array(N); for (let i = 0; i < N; i++) b[i] = d[i] <= whole * whole ? 1 : 0; F = blur(b, W, H, S); grow -= whole; }
    const all = contours(F, W, H, Math.max(0.02, phi(-grow / S)), pad).map(p => ({ p, a: areaOf(p) }));
    let holes = all.filter(c => c.a < -2).map(c => c.p), outer = null;
    if (!pad) {
      const outs = all.filter(c => c.a > 0).sort((a, b) => b.a - a.a); outer = outs.length ? outs[0].p : null;
      if (outs.length > 1) holes = holes.filter(q => inside(outer, q[0][0], q[0][1]));
    }
    const tol = 0.13, off = p => p.map(q => [q[0] + 0.5 - M0, q[1] + 0.5 - M0]);
    return { outer: outer && off(simplify(outer, tol)), holes: holes.map(p => off(simplify(p, tol))), margin: M0, pieces, dropped, necks, bridges: bridges.map(b => ({ ...b, ax: b.ax + 0.5 - M0, ay: b.ay + 0.5 - M0, bx: b.bx + 0.5 - M0, by: b.by + 0.5 - M0 })) };
  }

  const api = { trace, blur, boxBlur, otsu, tones, label, edt, contours, areaOf, inside, simplify };
  if (typeof importScripts === 'function') self.onmessage = e => { const { id, g, w, h, o } = e.data; try { self.postMessage({ id, r: trace(g, w, h, o) }); } catch (err) { self.postMessage({ id, err: String(err) }); } };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.Tracer = api;
})(typeof self !== 'undefined' ? self : this);
