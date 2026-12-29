// JavaScript port of the codec in pipeline/. walkthrough/check.py compares it with the Python.
// As in the code, a filter is stored as A = [1, -a1, ..., -ap], where a_i are the paper's coefficients.
(function (root) {
  'use strict';
  const SR = 16000, L = 160, P = 16, GAMMA = 0.85, POLE_MARGIN = 0.994;
  const DELTA_RATIO = 0.60 / (Math.PI / 11);
  const zeros = n => new Float64Array(n);
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  const energy = a => dot(a, a);
  const maxAbs = a => { let m = 0; for (const v of a) m = Math.max(m, Math.abs(v)); return m; };
  const allFinite = a => a.every(Number.isFinite);
  const roundEven = v => { const f = Math.floor(v), d = v - f; return d < .5 ? f : d > .5 ? f + 1 : f % 2 ? f + 1 : f; };

  // ---- synth_core.py ----
  function autocorr(x, p) {
    const r = zeros(p + 1);
    for (let k = 0; k <= p; k++) for (let n = k; n < x.length; n++) r[k] += x[n] * x[n - k];
    return r;
  }
  // Also returns the prediction-error energy after each order, for the plots.
  function levinson(x, p) {
    const r = autocorr(x, p), errs = [r[0]];
    if (!(r[0] > 0)) return null;
    let a = zeros(p + 1), E = r[0]; a[0] = 1;
    for (let i = 1; i <= p; i++) {
      let acc = r[i];
      for (let j = 1; j < i; j++) acc += a[j] * r[i - j];
      const k = -acc / E, b = a.slice();
      b[i] = k;
      for (let j = 1; j < i; j++) b[j] = a[j] + k * a[i - j];
      a = b; E *= 1 - k * k; errs.push(E);
      if (E <= 0) return null;
    }
    return { A: a, errs };
  }
  const identity = p => { const a = zeros(p + 1); a[0] = 1; return a; };
  function lfilter(b, a, x) {
    const y = zeros(x.length);
    for (let n = 0; n < x.length; n++) {
      let s = 0;
      for (let k = 0; k < b.length && k <= n; k++) s += b[k] * x[n - k];
      for (let k = 1; k < a.length && k <= n; k++) s -= a[k] * y[n - k];
      y[n] = s;
    }
    return y;
  }
  const unit = n => { const u = zeros(n); u[0] = 1; return u; };
  const impulseResponse = (A, n) => lfilter([1], A, unit(n));
  const bandwidthExpand = (A, g) => Float64Array.from(A, (v, i) => v * g ** i);
  function zeroInput(A, hist, n) {
    const p = A.length - 1, y = zeros(n);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let k = 1; k <= p; k++) s -= A[k] * (i - k >= 0 ? y[i - k] : hist[k - i - 1]);
      y[i] = s;
    }
    return y;
  }
  function convolve(e, h, n) {
    const y = zeros(n);
    for (let i = 0; i < e.length; i++) if (e[i]) for (let k = 0; i + k < n && k < h.length; k++) y[i + k] += e[i] * h[k];
    return y;
  }

  // ---- lsf.py ----
  function buildPQ(A) {
    const p = A.length - 1, Pz = zeros(p + 2), Qz = zeros(p + 2);
    for (let i = 0; i <= p + 1; i++) {
      const u = i <= p ? A[i] : 0, v = i >= 1 ? A[p + 1 - i] : 0;
      Pz[i] = u + v; Qz[i] = u - v;
    }
    return { P: Pz, Q: Qz };
  }
  function deflate(c, sign) {
    const q = zeros(c.length - 1); q[0] = c[0];
    for (let i = 1; i < q.length; i++) q[i] = c[i] - sign * q[i - 1];
    return q;
  }
  function cosEval(c, w) {
    const half = (c.length - 1) / 2; let v = c[half];
    for (let k = 0; k < half; k++) v += 2 * c[k] * Math.cos((half - k) * w);
    return v;
  }
  function bisectRoots(c, grid, iters) {
    const v = grid.map(w => cosEval(c, w)), out = [];
    for (let i = 0; i < grid.length; i++) {
      if (v[i] === 0) out.push(grid[i]);
      if (i + 1 < grid.length && v[i] * v[i + 1] < 0) {
        let lo = grid[i], hi = grid[i + 1], flo = v[i];
        for (let k = 0; k < iters; k++) {
          const mid = .5 * (lo + hi), fm = cosEval(c, mid);
          if (flo * fm <= 0) hi = mid; else { lo = mid; flo = fm; }
        }
        out.push(.5 * (lo + hi));
      }
    }
    return out.sort((a, b) => a - b);
  }
  // Returns null where the Python raises (roots missed or out of order).
  function lpcToLsf(A, gridSize, iters = 8) {
    const p = A.length - 1, n = gridSize || Math.max(256, 16 * (p + 1));
    const { P: Pz, Q: Qz } = buildPQ(A), a = 1e-4, st = (Math.PI - 2e-4) / (n - 1);
    const grid = Array.from({ length: n }, (_, i) => a + i * st);
    const pr = bisectRoots(deflate(Pz, 1), grid, iters), qr = bisectRoots(deflate(Qz, -1), grid, iters);
    if (pr.length !== p / 2 || qr.length !== p / 2) return null;
    const w = zeros(p);
    for (let i = 0; i < p / 2; i++) { w[2 * i] = pr[i]; w[2 * i + 1] = qr[i]; }
    for (let i = 1; i < p; i++) if (!(w[i] > w[i - 1])) return null;
    return w;
  }
  // Fine grid for display and dragging.
  const lsfFine = A => lpcToLsf(A, 4096, 40) || lpcToLsf(A, 32768, 40);
  const polymul = (a, b) => { const c = zeros(a.length + b.length - 1); a.forEach((u, i) => b.forEach((v, j) => { c[i + j] += u * v; })); return c; };
  function lsfToLpc(w) {
    w = Float64Array.from(w).sort();
    let a = [1], b = [1];
    w.forEach((v, i) => { const q = [1, -2 * Math.cos(v), 1]; if (i % 2) b = polymul(b, q); else a = polymul(a, q); });
    a = polymul(a, [1, 1]); b = polymul(b, [1, -1]);
    return Float64Array.from(a.slice(0, -1), (v, i) => .5 * (v + b[i]));
  }
  const deltaMax = p => DELTA_RATIO * Math.PI / (p + 1);
  function quantizeLsf(lsf, bits, gap = 0.02) {
    const p = lsf.length, top = 2 ** bits - 1, step = deltaMax(p) / top, q = zeros(p);
    let prev = 0;
    for (let i = 0; i < p; i++) {
      const idx = Math.min(Math.max(roundEven((lsf[i] - prev) / step), 0), top);
      prev += Math.max(idx * step, gap); q[i] = prev;
    }
    for (let i = p - 1; i >= 0; i--) q[i] = Math.min(q[i], i === p - 1 ? Math.PI - gap : q[i + 1] - gap);
    return q;
  }
  function quantizeExc(m, bits) {
    const s = maxAbs(m), lv = 2 ** (bits - 1) - 1;
    if (s < 1e-12) return Float64Array.from(m);
    return Float64Array.from(m, v => Math.min(Math.max(roundEven(v / s * lv), -lv), lv) / lv * s);
  }

  // ---- algorithms.py ----
  function correlate(r, h) {                       // H^T r
    const N = r.length, c = zeros(N);
    for (let i = 0; i < N; i++) { let s = 0; for (let n = i; n < N; n++) s += r[n] * h[n - i]; c[i] = s; }
    return c;
  }
  const argmaxAbs = c => { let b = 0; for (let i = 1; i < c.length; i++) if (Math.abs(c[i]) > Math.abs(c[b])) b = i; return b; };
  const column = (h, i) => { const a = zeros(h.length); for (let n = i; n < h.length; n++) a[n] = h[n - i]; return a; };
  // Least squares built up one column at a time (Gram-Schmidt, applied twice for accuracy).
  function growingLS(s) {
    const Q = [], R = [], z = [], err = Float64Array.from(s);
    return {
      err,
      add(col) {
        const v = Float64Array.from(col), rc = zeros(Q.length + 1);
        for (let pass = 0; pass < 2; pass++) Q.forEach((q, j) => { const d = dot(q, v); rc[j] += d; for (let n = 0; n < v.length; n++) v[n] -= d * q[n]; });
        const nv = Math.sqrt(energy(v)); rc[Q.length] = nv;
        for (let n = 0; n < v.length; n++) v[n] /= nv;
        const c = dot(v, err);
        for (let n = 0; n < v.length; n++) err[n] -= c * v[n];
        Q.push(v); R.push(rc); z.push(c);
      },
      solve() {
        const k = Q.length, m = zeros(k);
        for (let i = k - 1; i >= 0; i--) { let t = z[i]; for (let j = i + 1; j < k; j++) t -= R[j][i] * m[j]; m[i] = t / R[i][i]; }
        return m;
      }
    };
  }
  // Every search returns { loc, mag }. With trace, steps[k] = { crit, pick, err }:
  // the criterion it looked at, the position it picked, and the error energy so far.
  function search(name, h, s, K, trace) {
    const N = s.length, steps = trace ? [] : null;
    K = Math.min(K, N);
    if (name === 'mpog') {
      const r = Float64Array.from(s), mag = zeros(N);
      for (let k = 0; k < K; k++) {
        const c = correlate(r, h), o = argmaxAbs(c);
        let g = 0; for (let n = 0; n < N - o; n++) g += h[n] * h[n];
        const v = c[o] / g;
        for (let n = o; n < N; n++) r[n] -= v * h[n - o];
        mag[o] += v;
        if (trace) steps.push({ crit: c, pick: o, err: energy(r) });
      }
      const loc = []; mag.forEach((v, i) => { if (v !== 0) loc.push(i); });
      return { loc, mag: loc.map(i => mag[i]), steps };
    }
    const ls = growingLS(s), loc = [];
    let c = correlate(s, h);
    const take = o => { const crit = trace && Float64Array.from(c); loc.push(o); ls.add(column(h, o)); if (trace) steps.push({ crit, pick: o, err: energy(ls.err) }); };
    if (name === 'lst') {
      const order = Array.from(c, (_, i) => i).sort((a, b) => Math.abs(c[b]) - Math.abs(c[a]) || a - b);
      order.slice(0, K).forEach(o => { take(o); c[o] = 0; });
    } else if (name === 'gclst') {
      const auto = correlate(h, h), gram = zeros(N);
      for (let k = 0; k < K; k++) {
        const o = argmaxAbs(c);
        let g = 0; for (let n = 0; n < N - o; n++) g += h[n] * h[n];
        take(o);
        for (let i = 0; i < N; i++) if (c[i] !== 0) gram[i] = auto[Math.abs(i - o)];
        const v = c[o] / g;
        for (let i = 0; i < N; i++) c[i] -= gram[i] * v;
        for (const j of loc) c[j] = 0;
      }
    } else if (name === 'omp') {
      for (let k = 0; k < K; k++) {
        if (k) { c = correlate(ls.err, h); for (const j of loc) c[j] = 0; }
        take(argmaxAbs(c));
      }
    } else throw new Error('unknown search ' + name);
    return { loc, mag: ls.solve(), steps };
  }

  // ---- synthesize_mpe ----
  const DEFAULTS = { alg: 'gclst', K: 8, p: P, gamma: GAMMA, lsfBits: 3, excBits: 3 };
  // Search + synthesis for one frame, given its filter and the memory of the previous one.
  function codeFrame(f, o) {
    const Aw = bandwidthExpand(f.A, o.gamma);
    const target = f.seg.map((v, i) => v - f.ring[i]);
    const h = impulseResponse(f.A, L), hw = impulseResponse(Aw, L), xw = lfilter(f.A, Aw, target);
    const { loc, mag } = search(o.alg, hw, xw, o.K), m = quantizeExc(mag, o.excBits), e = zeros(L);
    loc.forEach((l, i) => { e[l] = m[i]; });
    const y = convolve(e, h, L);
    return { target, h, hw, xw, loc, mag, e, out: y.map((v, i) => v + f.ring[i]) };
  }
  function encode(x, opts) {
    const o = Object.assign({}, DEFAULTS, opts), p = o.p, nF = Math.floor(x.length / L);
    const out = zeros(x.length), exc = zeros(x.length), frames = [], scale = maxAbs(x) + 1e-9, clamp = 20 * scale;
    for (let i = 0; i < nF; i++) {
      const start = i * L, seg = Float64Array.from(x.slice(start, start + L));
      const hist = zeros(p); for (let k = 0; k < p && start - 1 - k >= 0; k++) hist[k] = out[start - 1 - k];
      const f = { seg, hist, silent: energy(seg) < 1e-12, quantized: false };
      const fit = f.silent ? null : levinson(seg, p);
      f.Atrue = fit ? fit.A : identity(p); f.errs = fit ? fit.errs : [0];
      f.A = f.Atrue; f.lsf = lpcToLsf(f.Atrue);
      if (f.lsf) {
        f.lsfHat = quantizeLsf(f.lsf, o.lsfBits);
        const cand = bandwidthExpand(lsfToLpc(f.lsfHat), POLE_MARGIN), ring = zeroInput(cand, hist, L);
        if (!f.silent && allFinite(ring) && maxAbs(ring) < 50 * scale) { f.A = cand; f.quantized = true; }
      }
      f.ring = f.silent ? zeros(L) : zeroInput(f.A, hist, L);
      const h = impulseResponse(f.A, L);
      f.skipped = f.silent || !allFinite(h) || maxAbs(h) > 1e6;
      if (f.skipped) Object.assign(f, { target: zeros(L), h, hw: h, xw: zeros(L), loc: [], mag: [], e: zeros(L), out: zeros(L) });
      else {
        Object.assign(f, codeFrame(f, o));
        f.out = f.out.map(v => Math.min(Math.max(v, -clamp), clamp));
        out.set(f.out, start); exc.set(f.e, start);
      }
      frames.push(f);
    }
    return { out, exc, frames, opts: o };
  }

  // ---- display helpers (not in pipeline/) ----
  function polyEval(c, w) { let re = 0, im = 0; for (let k = 0; k < c.length; k++) { re += c[k] * Math.cos(k * w); im -= c[k] * Math.sin(k * w); } return [re, im]; }
  const polyMag = (c, w) => Math.hypot(...polyEval(c, w));
  const db = v => 20 * Math.log10(Math.max(v, 1e-9));
  // Roots of c0 z^p + c1 z^(p-1) + ... by Aberth's method.
  function roots(c) {
    const n = c.length - 1, z = [];
    const rad = Math.min(1.2, Math.max(.4, Math.abs(c[n] / c[0]) ** (1 / n) || .5));
    for (let i = 0; i < n; i++) { const t = 2 * Math.PI * i / n + .4; z.push([rad * Math.cos(t), rad * Math.sin(t)]); }
    const div = (a, b) => { const d = b[0] * b[0] + b[1] * b[1] || 1e-300; return [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d]; };
    for (let it = 0; it < 200; it++) {
      let move = 0;
      for (let i = 0; i < n; i++) {
        let f = [c[0], 0], d = [0, 0]; const [x, y] = z[i];
        for (let k = 1; k <= n; k++) { d = [d[0] * x - d[1] * y + f[0], d[0] * y + d[1] * x + f[1]]; f = [f[0] * x - f[1] * y + c[k], f[0] * y + f[1] * x]; }
        const w = div(f, d); let s = [0, 0];
        for (let j = 0; j < n; j++) if (j !== i) { const q = div([1, 0], [x - z[j][0], y - z[j][1]]); s[0] += q[0]; s[1] += q[1]; }
        const st = div(w, [1 - (w[0] * s[0] - w[1] * s[1]), -(w[0] * s[1] + w[1] * s[0])]);
        if (Number.isFinite(st[0] + st[1])) { z[i] = [x - st[0], y - st[1]]; move = Math.max(move, Math.hypot(...st)); }
      }
      if (move < 1e-13) break;
    }
    return z;
  }
  // Poles kept as conjugate pairs { re, im > 0 } plus real ones { re, im: 0 }.
  function polePairs(A) {
    return roots(A).filter(r => r[1] > -1e-7).map(r => ({ re: r[0], im: r[1] < 1e-7 ? 0 : r[1] })).sort((a, b) => Math.atan2(a.im, a.re) - Math.atan2(b.im, b.re));
  }
  function fromPairs(ps) {
    let a = Float64Array.of(1);
    for (const q of ps) a = polymul(a, q.im ? [1, -2 * q.re, q.re * q.re + q.im * q.im] : [1, -q.re]);
    return a;
  }
  // Magnitude spectrum of a frame, Hann-windowed by default; bins 0..nfft/2.
  function spectrum(x, nfft = 512, window = true) {
    const N = x.length, m = nfft / 2, out = zeros(m + 1);
    for (let k = 0; k <= m; k++) {
      let re = 0, im = 0; const st = 2 * Math.PI * k / nfft;
      for (let n = 0; n < N; n++) { const v = x[n] * (window ? .5 - .5 * Math.cos(2 * Math.PI * (n + .5) / N) : 1); re += v * Math.cos(st * n); im -= v * Math.sin(st * n); }
      out[k] = Math.hypot(re, im);
    }
    return out;
  }
  const api = { SR, L, P, GAMMA, POLE_MARGIN, DEFAULTS, zeros, dot, energy, maxAbs, levinson, autocorr, lfilter, impulseResponse, bandwidthExpand, zeroInput, convolve, buildPQ, lpcToLsf, lsfFine, lsfToLpc, deltaMax, quantizeLsf, quantizeExc, correlate, column, search, codeFrame, encode, polyMag, db, roots, polePairs, fromPairs, spectrum };
  root.DSP = api;
  if (typeof module !== 'undefined') module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
