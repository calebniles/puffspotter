/* Puff Spotter engine: the analysis of prototype/pipeline.py and prototype/horizon.py, ported to run
 * in the browser. A video element is the frame source; frames are decoded on demand (seek + draw to
 * a canvas), so nothing is uploaded and no large cache is kept.
 *
 * Steps per frame: find the horizon -> level the frame -> fine ripple energy and brightness ->
 * map onto a top-down grid of the water (metres) and average over the patch scale -> compare with a
 * baseline of the same distance over recent seconds (robust z) -> average over time in a world-fixed
 * frame (camera pan removed) -> threshold -> patches with outlines.
 */
(function () {
  "use strict";

  const PROC_FPS = 10;        // frames analysed per second of video
  const WORK = 1280;          // long side of the frame used for analysis, px
  const HZ_W = 640;           // width used by the horizon finder, px
  const NEAR_R = 100;         // closer than this only part of a puff fits in view
  const BAND_FRAC = 0.08;     // baseline range bands grow 8% per band
  const NAN16 = -32768;       // "no data" in quantised grids

  const DEFAULTS = {
    height: 5.0, hfov: 65, rmin: 4, rmax: 500,
    hp_sigma: 1.4, tex_x: 2.0, tex_y: 0.7, glint: 99.5, lens_fix: true,
    scale: 20, baseline: 10, signal: "both", tau: 1.5, z: 1.0, min_area: 300,
  };

  // ------------------------------------------------------------------ small numeric helpers
  const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);

  function percentile(arr, q) {
    const a = Float32Array.from(arr).sort();
    if (!a.length) return NaN;
    const pos = (a.length - 1) * q / 100, lo = Math.floor(pos), hi = Math.ceil(pos);
    return a[lo] + (a[hi] - a[lo]) * (pos - lo);
  }

  function median(a) {           // a: typed array (sorted in place)
    if (!a.length) return NaN;
    a.sort();
    const m = a.length >> 1;
    return a.length % 2 ? a[m] : 0.5 * (a[m - 1] + a[m]);
  }

  function movingAvg(x, k) {     // like np.convolve(np.pad(x, k//2, 'edge'), ones(k)/k, 'valid')
    k = Math.max(3, k | 1);
    const r = k >> 1, n = x.length, out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let j = -r; j <= r; j++) s += x[clamp(i + j, 0, n - 1)];
      out[i] = s / k;
    }
    return out;
  }

  // separable blur: exact Gaussian for small sigma, three box passes for large (fast at any size)
  function gaussKernel(s) {
    const r = Math.max(1, Math.ceil(3 * s)), k = new Float32Array(2 * r + 1);
    let sum = 0;
    for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-i * i / (2 * s * s)); sum += k[i + r]; }
    for (let i = 0; i < k.length; i++) k[i] /= sum;
    return k;
  }
  function convPass(src, dst, w, h, k, horiz) {
    const r = (k.length - 1) >> 1;
    if (horiz) {
      for (let y = 0; y < h; y++) {
        const o = y * w;
        for (let x = 0; x < w; x++) {
          let acc = 0;
          for (let j = -r; j <= r; j++) acc += src[o + clamp(x + j, 0, w - 1)] * k[j + r];
          dst[o + x] = acc;
        }
      }
    } else {
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          let acc = 0;
          for (let j = -r; j <= r; j++) acc += src[clamp(y + j, 0, h - 1) * w + x] * k[j + r];
          dst[y * w + x] = acc;
        }
      }
    }
  }
  function boxesForGauss(sigma, n) {
    const wIdeal = Math.sqrt(12 * sigma * sigma / n + 1);
    let wl = Math.floor(wIdeal); if (wl % 2 === 0) wl--;
    const wu = wl + 2;
    const m = Math.round((12 * sigma * sigma - n * wl * wl - 4 * n * wl - 3 * n) / (-4 * wl - 4));
    const out = []; for (let i = 0; i < n; i++) out.push(i < m ? wl : wu);
    return out;
  }
  function boxPass(src, dst, w, h, r, horiz) {
    const inv = 1 / (2 * r + 1);
    if (horiz) {
      for (let y = 0; y < h; y++) {
        const o = y * w;
        let acc = 0;
        for (let j = -r - 1; j < r; j++) acc += src[o + clamp(j, 0, w - 1)];
        for (let x = 0; x < w; x++) {
          acc += src[o + Math.min(x + r, w - 1)] - src[o + Math.max(x - r - 1, 0)];
          dst[o + x] = acc * inv;
        }
      }
    } else {
      for (let x = 0; x < w; x++) {
        let acc = 0;
        for (let j = -r - 1; j < r; j++) acc += src[clamp(j, 0, h - 1) * w + x];
        for (let y = 0; y < h; y++) {
          acc += src[Math.min(y + r, h - 1) * w + x] - src[Math.max(y - r - 1, 0) * w + x];
          dst[y * w + x] = acc * inv;
        }
      }
    }
  }
  function blur1(src, w, h, sigma, horiz) {
    const out = new Float32Array(src.length);
    if (!(sigma > 0.05)) { out.set(src); return out; }
    if (sigma < 2.5) { convPass(src, out, w, h, gaussKernel(sigma), horiz); return out; }
    const tmp = new Float32Array(src.length);
    let a = src, b = out;
    const boxes = boxesForGauss(sigma, 3);
    boxPass(a, tmp, w, h, (boxes[0] - 1) >> 1, horiz);
    boxPass(tmp, b, w, h, (boxes[1] - 1) >> 1, horiz);
    boxPass(b, tmp, w, h, (boxes[2] - 1) >> 1, horiz);
    out.set(tmp);
    return out;
  }
  function blur(src, w, h, sx, sy) { return blur1(blur1(src, w, h, sx, true), w, h, sy === undefined ? sx : sy, false); }

  // ------------------------------------------------------------------ geometry
  class Camera {
    constructor(w, h, hfov, height) {
      this.w = w; this.h = h; this.cx = w / 2; this.cy = h / 2;
      this.f = (Math.max(w, h) / 2) / Math.tan(hfov * Math.PI / 360);
      this.height = height; this.p = 0;
    }
    setHorizon(hr) { this.p = Math.atan((this.cy - hr) / this.f); }
    groundToImage(X, Y) {
      const cp = Math.cos(this.p), sp = Math.sin(this.p);
      const fwd = Y * cp + this.height * sp, dwn = -Y * sp + this.height * cp;
      return [this.cx + this.f * X / fwd, this.cy + this.f * dwn / fwd, fwd > 0];
    }
  }

  function levelMatrix(row, slope, w) {   // same as cv2.getRotationMatrix2D((w/2,row), deg(atan(slope)), 1)
    const a = Math.atan(slope), al = Math.cos(a), be = Math.sin(a), cx = w / 2, cy = row;
    return [[al, be, (1 - al) * cx - be * cy], [-be, al, be * cx + (1 - al) * cy]];
  }
  function invertAffine(M) {
    const [[a, b, c], [d, e, f]] = M, det = a * e - b * d;
    const ia = e / det, ib = -b / det, id = -d / det, ie = a / det;
    return [[ia, ib, -(ia * c + ib * f)], [id, ie, -(id * c + ie * f)]];
  }

  // ------------------------------------------------------------------ horizon (port of horizon.py)
  function findHorizon(rgba, w, h, nStrips = 16) {
    const n = w * h, lum = new Float32Array(n), blue = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const r = rgba[4 * i], g = rgba[4 * i + 1], b = rgba[4 * i + 2];
      lum[i] = 0.114 * b + 0.587 * g + 0.299 * r;
      blue[i] = b - r;
    }
    const k121 = Float32Array.from([0.25, 0.5, 0.25]);
    const t1 = new Float32Array(n), bl = new Float32Array(n);
    convPass(lum, t1, w, h, k121, true); convPass(t1, bl, w, h, k121, false);
    const tex = new Float32Array(n);
    for (let y = 0; y < h; y++) {
      const ym = Math.max(0, y - 1), yp = Math.min(h - 1, y + 1);
      for (let x = 0; x < w; x++) {
        const xm = Math.max(0, x - 1), xp = Math.min(w - 1, x + 1), c = bl[y * w + x];
        tex[y * w + x] = Math.abs(bl[ym * w + x] + bl[yp * w + x] + bl[y * w + xm] + bl[y * w + xp] - 4 * c);
      }
    }
    const stripW = Math.floor(w / nStrips), maxShore = Math.floor(h * 0.08), run = Math.max(6, Math.floor(h * 0.10));
    const cols = [], rows = [];
    for (let s = 0; s < nStrips; s++) {
      const c0 = s * stripW, c1 = c0 + stripW;
      const pbr = new Float32Array(h), ptr = new Float32Array(h);
      for (let y = 0; y < h; y++) {
        let sb = 0, st = 0;
        for (let x = c0; x < c1; x++) { sb += blue[y * w + x]; st += tex[y * w + x]; }
        pbr[y] = sb / stripW; ptr[y] = st / stripW;
      }
      const pb = movingAvg(pbr, 3), pt = movingAvg(ptr, 3);
      const st = Math.max(0.2, percentile(pt, 10)), wt = percentile(pt, 70);
      if (wt < 3 * st) continue;
      const thr = Math.sqrt(st * wt);
      const cum = new Float32Array(h + 1);
      for (let y = 0; y < h; y++) cum[y + 1] = cum[y] + (pt[y] > thr ? 1 : 0);
      let y1 = -1;
      for (let y = 2; y < h - run; y++) {
        if (pt[y] > thr && (cum[y + run] - cum[y]) / run >= 0.85) { y1 = y; break; }
      }
      if (y1 < 0) continue;
      const wb = median(pb.slice(y1, y1 + run));
      let y = y1;
      while (y < Math.min(h - 1, y1 + maxShore) && pb[y] < 0.4 * wb) y++;
      cols.push((c0 + c1) / 2); rows.push(y);
    }
    const cx = w / 2, need = Math.max(4, Math.floor(nStrips / 3));
    if (cols.length < need) return { row: NaN, slope: 0, ok: false };
    const fit = (keep) => {
      let sx = 0, sy = 0, sxx = 0, sxy = 0, m = 0;
      for (let i = 0; i < cols.length; i++) if (keep[i]) {
        const x = cols[i] - cx; sx += x; sy += rows[i]; sxx += x * x; sxy += x * rows[i]; m++;
      }
      const a = (m * sxy - sx * sy) / (m * sxx - sx * sx || 1e-9);
      return [a, (sy - a * sx) / m];
    };
    let keep = cols.map(() => true);
    for (let it = 0; it < 3; it++) {
      const [a, c] = fit(keep);
      const res = cols.map((x, i) => Math.abs(rows[i] - (a * (x - cx) + c)));
      const kr = res.filter((_, i) => keep[i]);
      const thr = Math.max(2, 2.5 * median(Float32Array.from(kr)));
      const nk = res.map((r) => r <= thr);
      if (nk.filter(Boolean).length < 4) break;
      keep = nk;
    }
    const [a, c] = fit(keep);
    return { row: c, slope: a, ok: keep.filter(Boolean).length >= need };
  }

  // ------------------------------------------------------------------ texture
  function textureMaps(gray, w, h, hr, p, lens) {
    // only the water matters: work on the rows from just above the horizon down
    const ys = clamp(Math.floor(hr) + 3 - 12, 0, h - 1);
    gray = gray.subarray(ys * w);
    h = h - ys; hr = hr - ys;
    const r0 = Math.floor(hr) + 3, n = w * h;
    // glint cap: percentile of the water brightness (histogram of 8-bit values)
    let cap = 255;
    if (r0 + 2 < h) {
      const hist = new Uint32Array(256);
      for (let i = (r0 + 2) * w; i < n; i++) hist[gray[i]]++;
      const tot = n - (r0 + 2) * w, target = tot * p.glint / 100;
      let acc = 0;
      for (let v = 0; v < 256; v++) { acc += hist[v]; if (acc >= target) { cap = v; break; } }
    }
    const g = new Float32Array(n);
    for (let i = 0; i < n; i++) g[i] = Math.min(gray[i], cap);
    const lo = blur(g, w, h, p.hp_sigma);
    const hp2 = new Float32Array(n);
    for (let i = 0; i < n; i++) { const d = g[i] - lo[i]; hp2[i] = d * d; }
    const e = blur(hp2, w, h, p.tex_x, p.tex_y);
    for (let i = 0; i < n; i++) e[i] = Math.log(e[i] + 1);
    const b = blur(g, w, h, p.tex_x, p.tex_y);
    if (lens) {
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { e[y * w + x] -= lens[0][x]; b[y * w + x] -= lens[1][x]; }
    }
    return [e, b, ys];
  }

  function columnProfile(arr, w, h, r0) {
    const rows = h - r0, dev = new Float32Array(rows * w), rowBuf = new Float32Array(w);
    for (let y = r0; y < h; y++) {
      rowBuf.set(arr.subarray(y * w, y * w + w));
      const m = median(rowBuf);
      for (let x = 0; x < w; x++) dev[x * rows + (y - r0)] = arr[y * w + x] - m;
    }
    const prof = new Float32Array(w);
    for (let x = 0; x < w; x++) prof[x] = median(dev.subarray(x * rows, (x + 1) * rows));
    return prof;
  }

  // ------------------------------------------------------------------ ground grid
  class GroundGrid {
    constructor(p) {
      this.cell = Math.max(0.5, p.rmax / 400);
      const halfW = p.rmax * 0.65;
      this.x0 = -halfW; this.y0 = p.rmax;
      this.nx = Math.ceil(2 * halfW / this.cell); this.ny = Math.ceil(p.rmax / this.cell);
      const n = this.nx * this.ny;
      this.R = new Float32Array(n); this.band = new Int16Array(n); this.fband = new Float32Array(n);
      const lr = Math.log1p(BAND_FRAC);
      let maxb = -1;
      for (let iy = 0; iy < this.ny; iy++) for (let ix = 0; ix < this.nx; ix++) {
        const i = iy * this.nx + ix;
        const x = this.x0 + (ix + 0.5) * this.cell, y = this.y0 - (iy + 0.5) * this.cell;
        const R = Math.hypot(x, y);
        this.R[i] = R;
        if (R < p.rmin || R >= p.rmax) { this.band[i] = -1; this.fband[i] = -1; continue; }
        const fb = Math.log(R / p.rmin) / lr;
        this.band[i] = Math.floor(fb); this.fband[i] = fb - 0.5;
        if (this.band[i] > maxb) maxb = this.band[i];
      }
      this.nBands = maxb + 1;
      this.cx0 = -this.x0 / this.cell; this.cy0 = p.rmax / this.cell;
    }
    bandStats(a) {               // median and MAD per band (NaN where < 20 cells)
      const nb = this.nBands, counts = new Int32Array(nb);
      for (let i = 0; i < a.length; i++) { const b = this.band[i]; if (b >= 0 && a[i] === a[i]) counts[b]++; }
      const offs = new Int32Array(nb + 1);
      for (let b = 0; b < nb; b++) offs[b + 1] = offs[b] + counts[b];
      const vals = new Float32Array(offs[nb]), fill = offs.slice(0, nb);
      for (let i = 0; i < a.length; i++) { const b = this.band[i]; if (b >= 0 && a[i] === a[i]) vals[fill[b]++] = a[i]; }
      const med = new Float32Array(nb).fill(NaN), mad = new Float32Array(nb).fill(NaN);
      for (let b = 0; b < nb; b++) {
        if (counts[b] < 20) continue;
        const seg = vals.subarray(offs[b], offs[b + 1]);
        const m = median(seg);
        const dv = new Float32Array(seg.length);
        for (let k = 0; k < seg.length; k++) dv[k] = Math.abs(seg[k] - m);
        med[b] = m; mad[b] = median(dv);
      }
      return [med, mad];
    }
    perCell(stat) {              // band statistic -> every cell, interpolated smoothly with distance
      const nb = stat.length, filled = Float32Array.from(stat);
      const idx = []; for (let b = 0; b < nb; b++) if (filled[b] === filled[b]) idx.push(b);
      const out = new Float32Array(this.R.length).fill(NaN);
      if (!idx.length) return out;
      for (let b = 0; b < nb; b++) {
        if (filled[b] === filled[b]) continue;
        let lo = -1, hi = -1;
        for (const k of idx) { if (k < b) lo = k; else if (hi < 0) hi = k; }
        filled[b] = lo < 0 ? stat[hi] : hi < 0 ? stat[lo] : stat[lo] + (stat[hi] - stat[lo]) * (b - lo) / (hi - lo);
      }
      for (let i = 0; i < out.length; i++) {
        const fb = this.fband[i];
        if (this.band[i] < 0) continue;
        const f = clamp(fb, 0, nb - 1), b0 = Math.floor(f), b1 = Math.min(nb - 1, b0 + 1);
        out[i] = filled[b0] + (filled[b1] - filled[b0]) * (f - b0);
      }
      return out;
    }
    rotate(z, dyaw) {            // grid taken at heading dyaw (rad, right +) -> reference heading
      if (Math.abs(dyaw) < 1e-4) return z;
      const c = Math.cos(dyaw), s = Math.sin(dyaw), nx = this.nx, ny = this.ny, cx0 = this.cx0, cy0 = this.cy0;
      const out = new Float32Array(z.length).fill(NaN);
      // inverse map: destination (c',r') -> source (c,r)
      for (let r2 = 0; r2 < ny; r2++) for (let c2 = 0; c2 < nx; c2++) {
        const dx = c2 - cx0, dy = r2 - cy0;
        const sc = cx0 + c * dx + s * dy, sr = cy0 - s * dx + c * dy;
        const x0 = Math.floor(sc), y0 = Math.floor(sr);
        if (x0 < 0 || y0 < 0 || x0 >= nx - 1 || y0 >= ny - 1) continue;
        const fx = sc - x0, fy = sr - y0, i = y0 * nx + x0;
        out[r2 * nx + c2] = (z[i] * (1 - fx) + z[i + 1] * fx) * (1 - fy) + (z[i + nx] * (1 - fx) + z[i + nx + 1] * fx) * fy;
      }
      return out;
    }
  }

  function quant(a, scale) {
    const q = new Int16Array(a.length);
    for (let i = 0; i < a.length; i++) q[i] = a[i] === a[i] ? clamp(Math.round(a[i] * scale), -32767, 32767) : NAN16;
    return q;
  }
  function dequant(q, scale) {
    const a = new Float32Array(q.length), inv = 1 / scale;
    for (let i = 0; i < q.length; i++) a[i] = q[i] === NAN16 ? NaN : q[i] * inv;
    return a;
  }

  // ------------------------------------------------------------------ patches
  function diskOffsets(k) {
    const r = (k - 1) / 2, out = [];
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) if (dx * dx + dy * dy <= r * r + 0.5) out.push([dx, dy]);
    return out;
  }
  function morph(mask, w, h, offs, erode) {
    const out = new Uint8Array(mask.length);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let v = erode ? 1 : 0;
      for (const [dx, dy] of offs) {
        const xx = x + dx, yy = y + dy;
        const m = xx >= 0 && yy >= 0 && xx < w && yy < h ? mask[yy * w + xx] : 0;
        if (erode && !m) { v = 0; break; }
        if (!erode && m) { v = 1; break; }
      }
      out[y * w + x] = v;
    }
    return out;
  }
  function label(mask, w, h) {
    const lab = new Int32Array(mask.length), comps = [];
    const stack = new Int32Array(mask.length);
    let id = 0;
    for (let i = 0; i < mask.length; i++) {
      if (!mask[i] || lab[i]) continue;
      id++;
      let sp = 0, area = 0, sx = 0, sy = 0;
      stack[sp++] = i; lab[i] = id;
      while (sp) {
        const j = stack[--sp], x = j % w, y = (j / w) | 0;
        area++; sx += x; sy += y;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx, yy = y + dy;
          if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
          const k = yy * w + xx;
          if (mask[k] && !lab[k]) { lab[k] = id; stack[sp++] = k; }
        }
      }
      comps.push({ id, area, cx: sx / area, cy: sy / area, start: i });
    }
    return [lab, comps];
  }
  const DIRS = [[-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1]];  // clockwise from W
  function traceBoundary(lab, w, h, id, start) {
    const sx = start % w, sy = (start / w) | 0;
    const inside = (x, y) => x >= 0 && y >= 0 && x < w && y < h && lab[y * w + x] === id;
    const pts = [[sx, sy]];
    let cx = sx, cy = sy, bdir = 0;
    const startB = 0;
    for (let steps = 0; steps < 4 * w * h; steps++) {
      let found = false;
      for (let k = 1; k <= 8; k++) {
        const d = (bdir + k) % 8, nx = cx + DIRS[d][0], ny = cy + DIRS[d][1];
        if (inside(nx, ny)) {
          const pd = (bdir + k - 1) % 8, px = cx + DIRS[pd][0], py = cy + DIRS[pd][1];
          cx = nx; cy = ny;
          bdir = DIRS.findIndex(([ddx, ddy]) => cx + ddx === px && cy + ddy === py);
          if (bdir < 0) bdir = 0;
          found = true;
          break;
        }
      }
      if (!found) break;                                  // single pixel
      if (cx === sx && cy === sy && bdir === startB) break;
      if (cx === sx && cy === sy && pts.length > 2) break;
      pts.push([cx, cy]);
    }
    return pts;
  }
  function simplify(pts, eps) {     // Douglas-Peucker on a closed polygon
    if (pts.length < 4) return pts;
    const keep = new Uint8Array(pts.length); keep[0] = keep[pts.length - 1] = 1;
    const st = [[0, pts.length - 1]];
    while (st.length) {
      const [a, b] = st.pop();
      const [ax, ay] = pts[a], [bx, by] = pts[b];
      const dx = bx - ax, dy = by - ay, L = Math.hypot(dx, dy) || 1;
      let best = -1, bi = -1;
      for (let i = a + 1; i < b; i++) {
        const d = Math.abs(dy * (pts[i][0] - ax) - dx * (pts[i][1] - ay)) / L;
        if (d > best) { best = d; bi = i; }
      }
      if (best > eps) { keep[bi] = 1; st.push([a, bi], [bi, b]); }
    }
    return pts.filter((_, i) => keep[i]);
  }

  function colorize(z, zlim = 2.5, alpha = 255) {
    const out = new Uint8ClampedArray(z.length * 4);
    for (let i = 0; i < z.length; i++) {
      const v = z[i];
      if (v !== v) continue;
      const t = clamp(v / zlim, -1, 1);
      let r = 235, g = 235, b = 235;
      if (t > 0) { r = 235 * (1 - t) + 220 * t; g = 235 * (1 - t) + 40 * t; b = 235 * (1 - t) + 40 * t; }
      else if (t < 0) { const u = -t; r = 235 * (1 - u) + 30 * u; g = 235 * (1 - u) + 110 * u; b = 235 * (1 - u) + 200 * u; }
      out[4 * i] = r; out[4 * i + 1] = g; out[4 * i + 2] = b; out[4 * i + 3] = alpha;
    }
    return out;
  }

  class LRU {
    constructor(max) { this.max = max; this.m = new Map(); }
    get(k) { if (!this.m.has(k)) return undefined; const v = this.m.get(k); this.m.delete(k); this.m.set(k, v); return v; }
    set(k, v) { this.m.delete(k); this.m.set(k, v); while (this.m.size > this.max) this.m.delete(this.m.keys().next().value); }
    has(k) { return this.m.has(k); }
    clear() { this.m.clear(); }
  }

  // ------------------------------------------------------------------ engine
  class Engine {
    constructor(video) {
      this.video = video;
      this.hzCanvas = document.createElement("canvas");
      this.workCanvas = document.createElement("canvas");
      this.raw = new Map();             // frame -> raw horizon {row, slope, ok} (work px)
      this.frames = new LRU(70);        // frame -> {gray, row, slope, prof}
      this.stage1 = new LRU(90);        // frame -> quantised grids + band stats
      this.stage1Key = null;
      this.lens = new Map();
      this.dx = new Map();              // frame -> pan step from previous frame, px
    }

    async load(url) {
      const v = this.video;
      this.raw.clear(); this.frames.clear(); this.stage1.clear(); this.lens.clear(); this.dx.clear();
      this.stage1Key = null;
      await new Promise((res, rej) => {
        const ok = () => { v.removeEventListener("loadeddata", ok); v.removeEventListener("error", bad); res(); };
        const bad = () => { v.removeEventListener("loadeddata", ok); v.removeEventListener("error", bad);
          rej(new Error("This browser cannot play that video file.")); };
        v.addEventListener("loadeddata", ok); v.addEventListener("error", bad);
        v.muted = true; v.playsInline = true; v.preload = "auto"; v.src = url; v.load();
      });
      const vw = v.videoWidth, vh = v.videoHeight, s = WORK / Math.max(vw, vh);
      this.W = Math.round(vw * s); this.H = Math.round(vh * s);
      this.n = Math.max(1, Math.floor(v.duration * PROC_FPS));
      this.fps = PROC_FPS;
      this.workCanvas.width = this.W; this.workCanvas.height = this.H;
      this.hzCanvas.width = HZ_W; this.hzCanvas.height = Math.round(this.H * HZ_W / this.W);
      return { W: this.W, H: this.H, n: this.n, fps: PROC_FPS, duration: v.duration, srcW: vw, srcH: vh };
    }

    frameTime(j) { return Math.min(this.video.duration - 0.02, j / PROC_FPS + 0.001); }

    async seek(j) {
      const v = this.video, t = this.frameTime(j);
      if (this._at === j && !v.seeking) return;
      // wait until the new frame is actually presented: "seeked" alone can come before the
      // decoded picture is available to drawImage
      const framed = v.requestVideoFrameCallback
        ? new Promise((r) => v.requestVideoFrameCallback(() => r(true)))
        : null;
      await new Promise((res) => {
        const done = () => { v.removeEventListener("seeked", done); res(); };
        v.addEventListener("seeked", done);
        v.currentTime = t;
      });
      if (framed) await Promise.race([framed, new Promise((r) => setTimeout(() => r(false), 250))]);
      this._at = j;
    }

    finalHorizon(j) {
      // reject jumps against the median of recent frames (as pipeline.prepare does)
      const r = this.raw.get(j), nb = [];
      for (let k = j - 5; k <= j + 5; k++) { const q = this.raw.get(k); if (q && q.ok) nb.push(q); }
      const fallback = { row: this.H * 0.35, slope: 0 };
      if (!nb.length) return r && r.ok ? r : (this._lastHz || fallback);
      const mr = median(Float32Array.from(nb.map((q) => q.row))), ms = median(Float32Array.from(nb.map((q) => q.slope)));
      if (!r || !r.ok || Math.abs(r.slope - ms) > 0.04 || Math.abs(r.row - mr) > 0.12 * this.H) return { row: mr, slope: ms };
      return { row: r.row, slope: r.slope };
    }

    async decode(j) {
      const hit = this.frames.get(j);
      if (hit) return hit;
      await this.seek(j);
      const v = this.video, W = this.W, H = this.H;
      // 1. horizon on the unlevelled frame
      const hc = this.hzCanvas, hctx = hc.getContext("2d", { willReadFrequently: true });
      hctx.setTransform(1, 0, 0, 1, 0, 0);
      hctx.drawImage(v, 0, 0, hc.width, hc.height);
      const hzImg = hctx.getImageData(0, 0, hc.width, hc.height).data;
      const hz = findHorizon(hzImg, hc.width, hc.height);
      const sc = W / HZ_W;
      this.raw.set(j, { row: hz.row * sc, slope: hz.slope, ok: hz.ok });
      const fin = this.finalHorizon(j);
      this._lastHz = fin;
      // 2. levelled greyscale frame at work size
      const M = levelMatrix(fin.row, fin.slope, W);
      const ctx = this.workCanvas.getContext("2d", { willReadFrequently: true });
      ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, W, H);
      ctx.setTransform(M[0][0], M[1][0], M[0][1], M[1][1], M[0][2], M[1][2]);
      ctx.drawImage(v, 0, 0, W, H);
      const px = ctx.getImageData(0, 0, W, H).data;
      const gray = new Uint8Array(W * H);
      for (let y = 0; y < H; y++) {
        let last = -1;
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (px[4 * i + 3] > 250) { gray[i] = Math.round(0.299 * px[4 * i] + 0.587 * px[4 * i + 1] + 0.114 * px[4 * i + 2]); last = gray[i]; }
          else if (last >= 0) gray[i] = last;
          else gray[i] = 0xff00 & 0;   // filled below
        }
        // fill the left edge from the first valid pixel (rotation corners)
        let first = -1;
        for (let x = 0; x < W; x++) if (px[4 * (y * W + x) + 3] > 250) { first = x; break; }
        if (first > 0) for (let x = 0; x < first; x++) gray[y * W + x] = gray[y * W + first];
        if (first < 0 && y > 0) gray.copyWithin(y * W, (y - 1) * W, y * W);
      }
      // 3. pan profile: mean of each column over the strip just above the horizon
      const y0 = Math.max(0, Math.floor(fin.row - 0.08 * H)), y1 = Math.min(H, Math.floor(fin.row + 2));
      let prof = null;
      if (y1 - y0 > 8) {
        prof = new Float32Array(W);
        for (let y = y0; y < y1; y++) for (let x = 0; x < W; x++) prof[x] += gray[y * W + x];
        const lo = blur1(prof, W, 1, 25, true);
        for (let x = 0; x < W; x++) prof[x] = (prof[x] - lo[x]) / (y1 - y0);
      }
      const fr = { gray, row: fin.row, slope: fin.slope, prof };
      this.frames.set(j, fr);
      return fr;
    }

    panStep(j, from) {    // pan between frame `from` and j, px (scene shift; + = scene moved right)
      const key = j + ":" + from;
      if (this.dx.has(key)) return this.dx.get(key);
      const a = this.frames.get(from), b = this.frames.get(j);
      if (!a || !b) return 0;                     // not decoded: caller decodes first
      if (!a.prof || !b.prof) { this.dx.set(key, 0); return 0; }
      const W = this.W, maxS = Math.floor(0.25 * W), pa = a.prof, pb = b.prof;
      let best = -Infinity, bs = 0;
      const score = (s) => {
        let num = 0, da = 0, db = 0;
        const x0 = Math.max(0, -s), x1 = Math.min(W, W - s);
        for (let x = x0; x < x1; x++) { const u = pa[x], v = pb[x + s]; num += u * v; da += u * u; db += v * v; }
        return num / Math.sqrt(da * db + 1e-9);
      };
      const sc = new Float32Array(2 * maxS + 1);
      for (let s = -maxS; s <= maxS; s++) { const v = score(s); sc[s + maxS] = v; if (v > best) { best = v; bs = s; } }
      let dx = 0;
      if (best > 0.5) {
        const i = bs + maxS, l = sc[i - 1] ?? best, r = sc[i + 1] ?? best, den = l - 2 * best + r;
        dx = bs + (den < 0 ? 0.5 * (l - r) / den : 0);
      }
      this.dx.set(key, dx);
      return dx;
    }

    async lensProfile(p, progress) {
      const key = [p.hp_sigma, p.tex_x, p.tex_y, p.glint].join();
      if (this.lens.has(key)) return this.lens.get(key);
      const pe = [], pb = [], picks = Math.min(12, this.n);
      for (let k = 0; k < picks; k++) {
        const j = Math.round(k * (this.n - 1) / Math.max(1, picks - 1));
        const fr = await this.decode(j);
        const r0 = Math.floor(fr.row) + 3;
        if (r0 >= this.H - 40) continue;
        const [e, b, ys] = textureMaps(fr.gray, this.W, this.H, fr.row, p, null);
        pe.push(columnProfile(e, this.W, this.H - ys, r0 - ys)); pb.push(columnProfile(b, this.W, this.H - ys, r0 - ys));
        progress && progress(`Learning lens edges… ${Math.round(100 * (k + 1) / picks)}%`);
      }
      const W = this.W;
      const comb = (list) => {
        const out = new Float32Array(W);
        if (!list.length) return out;
        const col = new Float32Array(list.length);
        for (let x = 0; x < W; x++) { for (let k = 0; k < list.length; k++) col[k] = list[k][x]; out[x] = median(col); }
        return blur1(out, W, 1, 25, true);
      };
      const res = [comb(pe), comb(pb)];
      this.lens.set(key, res);
      return res;
    }

    async stage1For(j, p, grid, lens) {
      const key = [p.height, p.hfov, p.rmin, p.rmax, p.scale, p.lens_fix, p.hp_sigma, p.tex_x, p.tex_y, p.glint].join();
      if (key !== this.stage1Key) { this.stage1Key = key; this.stage1.clear(); }
      const hit = this.stage1.get(j);
      if (hit) return hit;
      const fr = await this.decode(j);
      const W = this.W, H = this.H, hr = fr.row;
      const cam = new Camera(W, H, p.hfov, p.height); cam.setHorizon(hr);
      const [e, b, ys] = textureMaps(fr.gray, W, H, hr, p, p.lens_fix ? lens : null);
      const nx = grid.nx, ny = grid.ny, n = nx * ny, cell = grid.cell;
      const cnt = new Float32Array(n), se = new Float32Array(n), sb = new Float32Array(n);
      const cp = Math.cos(cam.p), sp = Math.sin(cam.p), f = cam.f, h = p.height;
      const r0 = Math.floor(hr) + 3;
      for (let v = r0; v < H; v++) {
        const dd = (v + 0.5 - cam.cy) / f, down = dd * cp + sp;
        if (down <= 1e-6) continue;
        const t = h / down, Y = t * (cp - dd * sp);
        const iy = Math.floor((grid.y0 - Y) / cell);
        if (iy < 0 || iy >= ny) continue;
        for (let u = 0; u < W; u++) {
          const X = t * (u + 0.5 - cam.cx) / f;
          const ix = Math.floor((X - grid.x0) / cell);
          if (ix < 0 || ix >= nx) continue;
          const idx = iy * nx + ix, pi = (v - ys) * W + u;
          cnt[idx] += 1; se[idx] += e[pi]; sb[idx] += b[pi];
        }
      }
      const sigFar = p.scale / cell / 2, sigNear = Math.max(1, sigFar * 0.15);
      const lv = [sigNear, sigFar].map((sg) => [blur(se, nx, ny, sg), blur(sb, nx, ny, sg), blur(cnt, nx, ny, sg)]);
      const cntm = new Float32Array(n);
      for (let iy = 0; iy < ny; iy++) for (let ix = 0; ix < nx; ix++) {
        let any = 0;
        for (let dy = -1; dy <= 1 && !any; dy++) for (let dx = -1; dx <= 1; dx++) {
          const xx = ix + dx, yy = iy + dy;
          if (xx >= 0 && yy >= 0 && xx < nx && yy < ny && cnt[yy * nx + xx] > 0) { any = 1; break; }
        }
        cntm[iy * nx + ix] = any;
      }
      const reachN = blur(cntm, nx, ny, sigNear), reachF = blur(cntm, nx, ny, Math.max(1, sigFar / 2));
      const E = new Float32Array(n), B = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const R = grid.R[i], w = clamp((R - 0.15 * NEAR_R) / (0.85 * NEAR_R), 0, 1);
        const [en, bn, cn] = lv[0], [ef, bf, cf] = lv[1];
        const vn = cn[i] > 1e-9, vf = cf[i] > 1e-9;
        let Ev = NaN, Bv = NaN;
        if (w <= 0 && vn) { Ev = en[i] / cn[i]; Bv = bn[i] / cn[i]; }
        else if (w >= 1 && vf) { Ev = ef[i] / cf[i]; Bv = bf[i] / cf[i]; }
        else if (vn && vf) { Ev = (1 - w) * en[i] / cn[i] + w * ef[i] / cf[i]; Bv = (1 - w) * bn[i] / cn[i] + w * bf[i] / cf[i]; }
        const cb = w < 1 ? cn[i] : cf[i];
        const reach = R < NEAR_R ? reachN[i] > 0.5 : reachF[i] > 0.5;
        if (cb < 0.01 || grid.band[i] < 0 || !reach) { Ev = NaN; Bv = NaN; }
        E[i] = Ev; B[i] = Bv;
      }
      const res = { E: quant(E, 1000), B: quant(B, 100), se: grid.bandStats(E), sb: grid.bandStats(B) };
      this.stage1.set(j, res);
      return res;
    }

    async analyze(i, params, opts = {}, progress) {
      const p = { ...DEFAULTS, ...params };
      p.rmin = Math.max(1, Math.min(p.rmin, p.rmax - 10));
      i = clamp(Math.round(i), 0, this.n - 1);
      const t0 = performance.now();
      const grid = new GroundGrid(p), W = this.W, H = this.H;
      const cam = new Camera(W, H, p.hfov, p.height);
      const lens = p.lens_fix ? await this.lensProfile(p, progress) : null;

      // baseline frames: fixed stride so neighbouring frames share them
      let base = [i];
      if (p.baseline > 0) {
        const span = Math.round(p.baseline * PROC_FPS), stride = Math.max(2, Math.floor(span / 10));
        base = [];
        for (let j = Math.max(0, i - span); j <= i; j++) if (j % stride === 0) base.push(j);
        if (!base.length) base = [i];
      }
      const K = p.tau <= 0 ? 0 : Math.min(60, Math.ceil(2 * p.tau * PROC_FPS));
      const win = [];
      for (let j = Math.max(0, i - K); j < i; j++) if (j % 2 === 0) win.push(j);
      win.push(i);
      const todo = [...new Set([...base, ...win])].sort((a, b) => a - b);
      let done = 0;
      const st = new Map();
      for (const j of todo) {
        st.set(j, await this.stage1For(j, p, grid, lens));
        done++;
        if (progress && todo.length > 3 && done % 3 === 0) progress(`Analysing… ${Math.round(100 * done / todo.length)}%`);
      }
      const medOf = (key, idx) => {
        const nb = grid.nBands, out = new Float32Array(nb).fill(NaN), col = new Float32Array(base.length);
        for (let b = 0; b < nb; b++) {
          let m = 0;
          for (const j of base) { const v = st.get(j)[key][idx][b]; if (v === v) col[m++] = v; }
          if (m) out[b] = median(col.subarray(0, m));
        }
        return out;
      };
      const me = grid.perCell(medOf("se", 0)), de = grid.perCell(medOf("se", 1));
      const mb = grid.perCell(medOf("sb", 0)), db = grid.perCell(medOf("sb", 1));

      // pan: cumulative relative to frame i (radians, + = camera panned right)
      // pan steps are measured between consecutive window frames (two frames apart)
      const yaw = new Map(); yaw.set(i, 0);
      for (let k = win.length - 1; k > 0; k--) {
        const a = win[k - 1], b = win[k];
        if (!this.dx.has(b + ":" + a)) { await this.decode(a); await this.decode(b); }
        yaw.set(a, yaw.get(b) + this.panStep(b, a) / cam.f);
      }

      const n = grid.nx * grid.ny;
      let ema = null, zi = null, prevJ = null;
      for (const j of win) {
        const alpha = p.tau <= 0 ? 1 : 1 - Math.exp(-(prevJ === null ? 1 : j - prevJ) / PROC_FPS / p.tau);
        prevJ = j;
        const s1 = st.get(j), E = dequant(s1.E, 1000), B = dequant(s1.B, 100);
        let z = new Float32Array(n);
        for (let k = 0; k < n; k++) {
          if (grid.band[k] < 0) { z[k] = NaN; continue; }
          const ze = (E[k] - me[k]) / (1.4826 * de[k] + 1e-6), zb = (B[k] - mb[k]) / (1.4826 * db[k] + 1e-6);
          z[k] = p.signal === "texture" ? ze : p.signal === "dark" ? -zb : (ze - zb) / Math.SQRT2;
        }
        z = grid.rotate(z, yaw.get(j) || 0);
        if (!ema) ema = Float32Array.from(z);
        else for (let k = 0; k < n; k++) {
          const v = z[k];
          if (v !== v) continue;
          if (ema[k] !== ema[k]) ema[k] = v; else ema[k] += alpha * (v - ema[k]);
        }
        zi = z;
      }
      const top = new Float32Array(n);
      for (let k = 0; k < n; k++) top[k] = zi[k] === zi[k] ? ema[k] : NaN;

      const fr = this.frames.get(i) || (await this.decode(i));
      const hr = fr.row;
      cam.setHorizon(hr);
      const nx = grid.nx, ny = grid.ny, cell = grid.cell;
      const patches = [];
      const ksz = Math.max(3, Math.round(5 / cell) | 1), offs = diskOffsets(ksz);
      for (const kind of ["rough", "smooth"]) {
        const mask = new Uint8Array(n);
        for (let k = 0; k < n; k++) { const v = top[k]; mask[k] = v === v && (kind === "rough" ? v > p.z : v < -p.z) ? 1 : 0; }
        const opened = morph(morph(mask, nx, ny, offs, true), nx, ny, offs, false);
        const [lab, comps] = label(opened, nx, ny);
        for (const c of comps) {
          const area = c.area * cell * cell;
          const xm = grid.x0 + (c.cx + 0.5) * cell, ym = grid.y0 - (c.cy + 0.5) * cell, rc = Math.hypot(xm, ym);
          const need = Math.max(4 * cell * cell, p.min_area * Math.min(1, (rc / NEAR_R) ** 2));
          if (area < need) continue;
          let sum = 0;
          for (let k = 0; k < n; k++) if (lab[k] === c.id) sum += top[k];
          const pts = simplify(traceBoundary(lab, nx, ny, c.id, c.start), 1.0);
          const map = pts.map(([x, y]) => [grid.x0 + (x + 0.5) * cell, grid.y0 - (y + 0.5) * cell]);
          const img = map.map(([x, y]) => { const [u, v] = cam.groundToImage(x, y); return [u, v]; });
          patches.push({ kind, range: Math.round(rc), bearing: Math.round(Math.atan2(xm, ym) * 1800 / Math.PI) / 10,
            area: Math.round(area), z: Math.round(sum / c.area * 100) / 100, map, img });
        }
      }
      patches.sort((a, b) => a.range - b.range);

      const marks = [];
      for (const R of [10, 25, 50, 100, 150, 200, 300, 400, 500, 750, 1000, 1500]) {
        if (R >= p.rmin && R <= p.rmax) marks.push({ R, v: cam.groundToImage(0, R)[1] });
      }
      const M = levelMatrix(hr, fr.slope, W);
      const cum = win.length > 1 ? -(yaw.get(win[0]) || 0) * cam.f : 0;   // pan over the averaging window
      const out = {
        i, t: i / PROC_FPS, n: this.n, W, H, horizon: hr, roll: Math.atan(fr.slope) * 180 / Math.PI,
        pitch: cam.p * 180 / Math.PI, yaw: -cum / cam.f * 180 / Math.PI,
        fov_half: Math.atan((W / 2) / cam.f) * 180 / Math.PI, M, Minv: invertAffine(M), patches, marks,
        map: { xmin: grid.x0, xmax: grid.x0 + nx * cell, ymax: p.rmax },
      };
      if (opts.heat) {
        const q = 4, hw = Math.floor(W / q), hh = Math.floor(H / q), z = new Float32Array(hw * hh).fill(NaN);
        const cp = Math.cos(cam.p), sp = Math.sin(cam.p);
        for (let y = 0; y < hh; y++) {
          const v = (y + 0.5) * q;
          if (v < hr + 3) continue;
          const dd = (v - cam.cy) / cam.f, down = dd * cp + sp;
          if (down <= 1e-6) continue;
          const t = p.height / down, Y = t * (cp - dd * sp);
          for (let x = 0; x < hw; x++) {
            const X = t * ((x + 0.5) * q - cam.cx) / cam.f;
            const gx = (X - grid.x0) / cell - 0.5, gy = (grid.y0 - Y) / cell - 0.5;
            const x0 = Math.floor(gx), y0 = Math.floor(gy);
            if (x0 < 0 || y0 < 0 || x0 >= nx - 1 || y0 >= ny - 1) continue;
            const fx = gx - x0, fy = gy - y0, k = y0 * nx + x0;
            z[y * hw + x] = (top[k] * (1 - fx) + top[k + 1] * fx) * (1 - fy) + (top[k + nx] * (1 - fx) + top[k + nx + 1] * fx) * fy;
          }
        }
        out.heat = new ImageData(colorize(z, 2.5, 150), hw, hh);
      }
      if (opts.mapHeat) out.mapHeat = new ImageData(colorize(top), nx, ny);
      out.ms = Math.round(performance.now() - t0);
      return out;
    }

    async showFrame(i) { await this.seek(clamp(Math.round(i), 0, this.n - 1)); }
  }

  window.PuffEngine = { Engine, DEFAULTS, PROC_FPS, _internals: { textureMaps, GroundGrid, findHorizon, columnProfile, blur } };
})();
