// Page logic. S holds everything shared: the clip, the codec settings, its output, and the selected frame.
(function () {
  'use strict';
  const D = window.DSP, { fig, drag } = window.PLOT, A = window.AUDIO, L = D.L, PI = Math.PI;
  const $ = id => document.getElementById(id), clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const ALGS = { lst: 'NT', gclst: 'GCT', mpog: 'MP', omp: 'OMP' };
  const S = { x: null, opts: { alg: 'gclst', K: 8, gamma: .85, lsfBits: 3 }, enc: null, enc1: null, i: 0, t: null };
  const F = () => S.enc.frames[S.i];
  const calm = matchMedia('(prefers-reduced-motion: reduce)');
  const NF = 257, W = Float64Array.from({ length: NF }, (_, k) => PI * k / (NF - 1)), kHz = Array.from(W, w => w / PI * 8);
  const hz = w => Math.round(w / PI * 8000) + ' Hz';
  const resp = a => Array.from(W, w => -D.db(D.polyMag(a, w)));
  const FT = { xt: [0, 1, 2, 3, 4, 5, 6, 7, 8], xl: 'kHz' };
  const span = (arrs, pad = 5, floor = 55) => { let hi = -1e9, lo = 1e9; arrs.forEach(a => a.forEach(v => { hi = Math.max(hi, v); lo = Math.min(lo, v); })); hi += pad; return [Math.max(lo - pad, hi - floor), hi]; };
  const dbt = r => { const o = []; for (let v = Math.ceil(r[0] / 20) * 20; v <= r[1]; v += 20) o.push(v); return o; };
  const peak = (...a) => Math.max(1e-9, ...a.map(D.maxAbs));
  const amp = (x, m) => [[-1.1 * m, 1.1 * m], x];
  const figs = {}, onFrame = [];
  const add = (id, o, d) => (figs[id] = fig(id, o, (g, f) => { if (S.enc) d(g, f); }));
  const redraw = (...ids) => ids.forEach(i => figs[i].redraw());
  const slider = (id, show, fn) => { const el = $(id), o = $(id + 'o'), up = () => { o.textContent = show(+el.value); }; up(); el.addEventListener('input', () => { up(); fn(+el.value); }); return { el, up }; };

  // ---- shared state ----
  function recode() {
    S.enc = D.encode(S.x, S.opts); S.enc1 = null; S.i = Math.min(S.i, S.enc.frames.length - 1);
    let n = 0, d = 0; S.x.forEach((v, k) => { n += v * v; d += (v - S.enc.out[k]) ** 2; });
    const bits = 16 * S.opts.lsfBits + S.opts.K * 11 + 6;
    $('snr').innerHTML = `Waveform match (SNR): <b>${(10 * Math.log10(n / d)).toFixed(1)} dB</b>. Rate with plainly coded positions: <b>${(bits / 10).toFixed(1)} kbit/s</b>, against 256 for the original.`;
    frame();
  }
  let queued = false;
  function recodeSoon() { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; recode(); }); } }
  function frame() {
    const f = F(); $('where').innerHTML = `Frame ${S.i + 1}<br>${(S.i / 100).toFixed(2)} s${f.skipped ? ', silent' : ''}`;
    onFrame.forEach(fn => fn(f)); Object.values(figs).forEach(g => g.redraw());
  }
  const setFrame = i => { S.i = clamp(i, 0, S.enc.frames.length - 1); frame(); };
  const gamma1 = () => S.enc1 || (S.enc1 = D.encode(S.x, Object.assign({}, S.opts, { gamma: 1 })));
  function load(x) {
    S.x = x; let b = 0, m = -1;
    for (let i = 0; i + L <= x.length; i += L) { const e = D.energy(x.subarray(i, i + L)); if (e > m) { m = e; b = i / L; } }
    S.i = b; recode();
  }

  // ---- playback ----
  let active = null;
  document.querySelectorAll('[data-play]').forEach(b => { b.dataset.label = b.textContent; b.addEventListener('click', () => {
    if (active === b) return A.stop();
    A.stop(); const k = b.dataset.play, x = S.x, diff = o => x.map((v, i) => v - o[i]);
    const sig = { x: () => x, y: () => S.enc.out, e: () => S.enc.exc, err: () => diff(S.enc.out), y1: () => gamma1().out, err1: () => diff(gamma1().out) }[k]();
    // Both error buttons share one gain so they can be compared.
    const gain = k === 'e' ? .5 / peak(sig) : k.startsWith('err') ? .7 / peak(diff(S.enc.out), diff(gamma1().out)) : 1;
    b.textContent = '■ Stop'; b.classList.add('on'); active = b;
    A.play(sig, { gain, rate: $('slow').checked ? .25 : 1, tick: t => { S.t = t; live(); }, done: (t, fin) => {
      b.textContent = b.dataset.label; b.classList.remove('on'); active = null; S.t = null;
      if (fin) frame(); else setFrame(Math.floor(t * 100));
    } });
  }); });
  const live = () => { redraw('wave', 'fE', 'fF', 'fX'); head(); };
  const cur = () => S.t === null ? S.i : clamp(Math.floor(S.t * 100), 0, S.enc.frames.length - 1);

  // ---- head drawing ----
  const NS = 'http://www.w3.org/2000/svg', tract = $('tract'), TL = tract.getTotalLength(), dots = Array.from({ length: 6 }, () => { const c = document.createElementNS(NS, 'circle'); $('dots').append(c); return c; });
  function head() {
    const f = S.enc.frames[cur()], ref = peak(S.enc.exc), lvl = clamp(Math.sqrt(D.energy(f.e)) / ref, 0, 1), loud = clamp(Math.sqrt(D.energy(f.out) / L) / (.35 * peak(S.x)), 0, 1);
    const ph = S.t === null || calm.matches ? 0 : S.t * 6;
    dots.forEach((c, k) => { const u = (ph + k / 6) % 1, p = tract.getPointAtLength(u * TL); c.setAttribute('cx', p.x); c.setAttribute('cy', p.y); c.setAttribute('r', 3 + 8 * lvl); });
    [...$('waves').children].forEach((w, k) => w.setAttribute('opacity', clamp(loud * 3 - k, .12, 1)));
  }
  onFrame.push(head);

  // ---- hero plots and the frame bar ----
  function rolling(sig, back, color, stems) {
    return g => {
      const c = (S.t === null ? S.i * L + L / 2 : S.t * D.SR), a = Math.round(c - 320), n = 640, m = peak(sig()), at = (s, k) => k >= 0 && k < s.length ? s[k] : 0;
      const xs = Array.from({ length: n }, (_, k) => (k - 320) / 16);
      g.axes([-20, 20], [-1.1 * m, 1.1 * m], { xt: [-20, -10, 0, 10, 20], xl: 'ms around this frame' });
      if (S.t === null) g.shade(-5, 5, 'ink', .08); else g.v(0, 'soft');
      if (back) g.line(xs, xs.map((_, k) => at(S.x, a + k)), 'soft', { w: 1.5, a: .6 });
      if (stems) { g.xr = [a, a + n]; g.stems(Array.from({ length: n }, (_, k) => at(sig(), a + k)), color, { x0: a, r: 2.5 }); }
      else g.line(xs, xs.map((_, k) => at(sig(), a + k)), color);
    };
  }
  const slim = { h: 170, l: 8 };
  add('fE', slim, rolling(() => S.enc.exc, false, 'src', true));
  add('fX', slim, rolling(() => S.enc.out, true, 'ink'));
  add('fF', slim, g => { const y = resp(S.enc.frames[cur()].A); g.axes([0, 8], [-25, 45], FT); g.line(kHz, y, 'fil', { w: 3 }); });
  add('wave', { h: 52, l: 0, r: 0, t: 2, b: 2 }, g => {
    const n = S.x.length, w = Math.floor(g.w), m = peak(S.x), c = g.c; g.xr = [0, n / L]; g.yr = [-m, m];
    c.fillStyle = getComputedStyle(document.body).color; c.globalAlpha = .55;
    for (let p = 0; p < w; p++) { let a = 0; for (let k = Math.floor(p * n / w); k < (p + 1) * n / w && k < n; k++) a = Math.max(a, Math.abs(S.x[k])); const h = Math.max(1, a / m * 48); c.fillRect(p, 26 - h / 2, 1, h); }
    c.globalAlpha = 1; const i = cur(); g.shade(i - .4, i + 1.4, 'src', .35); g.v(i + .5, 'src', { w: 3 });
  });
  drag(figs.wave, { touch: 'pan-y', down: px => { A.stop(); setFrame(Math.floor(figs.wave.g.invX(px))); }, key: k => { if (k[0]) setFrame(S.i + k[0]); } });
  $('prev').onclick = () => { A.stop(); setFrame(S.i - 1); }; $('next').onclick = () => { A.stop(); setFrame(S.i + 1); };
  slider('K', v => v, v => { A.stop(); S.opts.K = v; recodeSoon(); });
  document.querySelectorAll('[data-alg]').forEach(s => {
    s.innerHTML = Object.entries(ALGS).map(([k, v]) => `<option value="${k}">${v}</option>`).join(''); s.value = S.opts.alg;
    s.addEventListener('change', () => { A.stop(); S.opts.alg = s.value; document.querySelectorAll('[data-alg]').forEach(o => { o.value = s.value; }); recode(); });
  });
  $('mic').onclick = async () => {
    const b = $('mic'), msg = $('micmsg'); b.disabled = true; msg.textContent = 'Waiting for permission…';
    try { const x = await A.record(3, () => { msg.textContent = 'Recording, speak now…'; }); load(x); $('reset').hidden = false; msg.textContent = 'Now using your voice.'; }
    catch (e) { msg.textContent = e.message === 'silent' ? 'That recording was silent, so nothing changed.' : 'No microphone access, so the page keeps the current clip.'; }
    b.disabled = false;
  };
  $('reset').onclick = () => { A.stop(); load(A.sample()); $('reset').hidden = true; $('micmsg').textContent = ''; };

  // ---- coefficients and poles ----
  const ed = { A: null, ps: [], sel: 0, ci: 0 };
  const setCoefs = a => { ed.A = Float64Array.from(a); ed.ps = D.polePairs(a); ed.sel = Math.min(ed.sel, ed.ps.length - 1); };
  const mags = ps => Math.max(...ps.map(q => Math.hypot(q.re, q.im)));
  function edShow() {
    const r = mags(ed.ps); $('stable').innerHTML = r < 1 ? `Stable: the largest pole radius is ${r.toFixed(3)}.` : `<span class="bad">Unstable:</span> a pole is at radius ${r.toFixed(3)}, so the output grows without limit.`;
    const w = $('probe').value / 8000 * PI, z = [Math.cos(w), Math.sin(w)]; let prod = 1, near = 9;
    ed.ps.forEach(q => (q.im ? [1, -1] : [1]).forEach(s => { const d = Math.hypot(z[0] - q.re, z[1] - s * q.im); prod *= d; near = Math.min(near, d); }));
    $('proberead').innerHTML = `Multiply the distances from that point on the circle to all 16 poles, then take 1 over it: <b>${D.db(1 / prod).toFixed(1)} dB</b>. The nearest pole is ${near.toFixed(2)} away.`;
    redraw('zp', 'env', 'coefs');
  }
  onFrame.push(f => { setCoefs(f.Atrue); edShow(); });
  function zplane(g, r = 1.2) {
    const c = g.c, R = Math.min(g.w, g.h) / 2 / r, cx = g.w / 2, cy = g.h / 2;
    g.v0 = (re, im) => [cx + re * R, cy - im * R]; g.inv = (px, py) => [(px - cx) / R, (cy - py) / R];
    g.xr = [0, 1]; c.lineWidth = 1.5; c.strokeStyle = getComputedStyle(document.body).color; c.globalAlpha = .7; c.beginPath(); c.arc(cx, cy, R, 0, 7); c.stroke(); c.globalAlpha = .2;
    c.beginPath(); c.moveTo(cx - R * r, cy); c.lineTo(cx + R * r, cy); c.moveTo(cx, cy - R * r); c.lineTo(cx, cy + R * r); c.stroke(); c.globalAlpha = 1;
    g.text('0 Hz', cx + R - 6, cy + 12, 'soft', 'right'); g.text('8 kHz', cx - R + 6, cy + 12, 'soft'); g.text('4 kHz', cx + 5, cy - R + 12, 'soft');
  }
  const sq = { h: 400, square: true, l: 0, r: 0, t: 0, b: 0 };
  add('zp', sq, g => {
    zplane(g, 1.25); const w = $('probe').value / 8000 * PI, c = g.c, p = g.v0(Math.cos(w), Math.sin(w));
    ed.ps.forEach((q, k) => (q.im ? [1, -1] : [1]).forEach(s => { const t = g.v0(q.re, s * q.im); c.strokeStyle = getComputedStyle(document.body).color; c.globalAlpha = .18; c.lineWidth = 1; c.beginPath(); c.moveTo(...p); c.lineTo(...t); c.stroke(); c.globalAlpha = 1; g.cross(...t, s > 0 ? 7 : 5, Math.hypot(q.re, q.im) >= 1 ? 'src' : 'fil', k === ed.sel ? 4 : 2.2); }));
    g.dot(...p, 6, 'err');
  });
  const usePoles = () => { ed.A = D.fromPairs(ed.ps); edShow(); };
  drag(figs.zp, {
    down(px, py) { const g = figs.zp.g; let b = 1e9; ed.ps.forEach((q, k) => [1, -1].forEach(s => { const t = g.v0(q.re, s * q.im), d = Math.hypot(t[0] - px, t[1] - py); if (d < b) { b = d; ed.sel = k; ed.side = s; } })); if (b > 40) return false; redraw('zp'); },
    move(px, py) { let [x, y] = figs.zp.g.inv(px, py); const q = ed.ps[ed.sel], r = Math.hypot(x, y); if (r > 1.15) { x *= 1.15 / r; y *= 1.15 / r; } q.re = x; if (q.im) q.im = Math.max(.01, y * ed.side); usePoles(); },
    key(k, shift) { if (k === 'del') return; if (k[0]) ed.sel = (ed.sel + k[0] + ed.ps.length) % ed.ps.length; else { const q = ed.ps[ed.sel]; let r = Math.hypot(q.re, q.im), t = Math.atan2(q.im, q.re); if (shift && q.im) t = clamp(t + .02 * k[1], .01, PI - .01); else r = clamp(r + .01 * k[1], .01, 1.15); q.re = r * Math.cos(t); if (q.im) q.im = r * Math.sin(t); } usePoles(); }
  });
  const gainDb = f => 10 * Math.log10(Math.max(1e-12, f.errs[f.errs.length - 1]));
  add('env', { h: 240 }, g => {
    const f = F(), G = gainDb(f), sp = Array.from(D.spectrum(f.seg, 512, false), D.db), o = resp(f.Atrue).map(v => v + G), y = resp(ed.A).map(v => v + G), r = span([sp, o], 8, 75);
    g.axes([0, 8], r, Object.assign({ yt: dbt(r), yl: 'dB' }, FT)); g.line(kHz, sp, 'soft', { w: 1.3 }); g.line(kHz, o, 'fil', { w: 1.5, dash: [4, 4] }); g.line(kHz, y, 'fil', { w: 3 });
    g.v($('probe').value / 1000, 'err');
  });
  add('coefs', { h: 170 }, g => {
    const a = Array.from(ed.A.slice(1), v => -v), m = Math.max(3, D.maxAbs(a) * 1.1); g.axes([.4, 16.6], [-m, m], { xt: Array.from({ length: 16 }, (_, i) => i + 1), yt: [-2, 0, 2], xl: 'i' });
    g.shade(ed.ci + .6, ed.ci + 1.4, 'ink', .08); g.stems(a, 'fil', { x0: 1, w: 8, r: 5, all: true });
  });
  const setA = (i, v) => { const a = ed.A.slice(); a[i + 1] = -v; setCoefs(a); edShow(); };
  drag(figs.coefs, {
    down(px, py) { ed.ci = clamp(Math.round(figs.coefs.g.invX(px)) - 1, 0, 15); this.off = figs.coefs.g.invY(py) + ed.A[ed.ci + 1]; redraw('coefs'); },
    move(px, py) { setA(ed.ci, clamp(figs.coefs.g.invY(py) - this.off, -6, 6)); },
    key(k) { if (k === 'del') return; if (k[0]) { ed.ci = clamp(ed.ci + k[0], 0, 15); redraw('coefs'); } else setA(ed.ci, -ed.A[ed.ci + 1] + .02 * k[1]); }
  });
  $('coefreset').onclick = () => { setCoefs(F().Atrue); edShow(); };
  slider('probe', v => v + ' Hz', edShow);

  // ---- LSFs ----
  const ls = { w: null, base: null, A: null, sel: 2 }, pq = i => i % 2 ? 'qq' : 'pp';
  const flat = () => Float64Array.from({ length: 16 }, (_, i) => PI * (i + 1) / 17);
  function lsShow() {
    ls.A = D.lsfToLpc(ls.w); const w = ls.w, i = ls.sel, d = Math.min(i ? w[i] - w[i - 1] : 9, i < 15 ? w[i + 1] - w[i] : 9);
    $('lsfread').innerHTML = `<b class="${pq(i)}">ω<sub>${i + 1}</sub></b> = ${w[i].toFixed(3)} rad = ${hz(w[i])}, ${hz(d)} from its nearest neighbour`;
    redraw('pqbars', 'circ', 'lsfenv', 'pqmag');
  }
  onFrame.push(f => { ls.base = D.lsfFine(f.Atrue) || f.lsf || flat(); ls.w = ls.base.slice(); lsShow(); });
  add('pqbars', { h: 400, l: 10, t: 0, b: 0 }, g => {
    const a = ls.A, n = 18, pad = Array.from({ length: n }, (_, i) => i < 17 ? a[i] : 0), rev = pad.slice().reverse(), { P, Q } = D.buildPQ(a), m = peak(P, Q, pad);
    [['A, padded with a zero', pad, 'fil'], ['A reversed', rev, 'fil'], ['P = sum: a mirror image of itself', P, 'pp'], ['Q = difference: mirrored with the sign flipped', Q, 'qq']].forEach(([t, v, col], r) => {
      const top = r * 100; g.text(t, 10, top + 12, col, 'left', true); g.xr = [-.5, n - .5]; g.yr = [-m, m]; const Y = g.Y; g.Y = u => top + 60 - u / m * 34; g.stems(v, col, { w: 6, r: 4, all: true }); g.Y = Y;
    });
    g.v(8.5, 'soft', { dash: [3, 4], y0: 395, y1: 222 });
  });
  add('circ', sq, g => {
    zplane(g, 1.15); D.roots(ls.A).forEach(r => { g.c.globalAlpha = .35; g.cross(...g.v0(...r), 5, 'fil', 2); g.c.globalAlpha = 1; });
    ls.w.forEach((w, i) => { [1, -1].forEach(s => { g.c.globalAlpha = s > 0 ? 1 : .35; g.dot(...g.v0(Math.cos(w), s * Math.sin(w)), i === ls.sel && s > 0 ? 9 : 6, pq(i)); }); g.c.globalAlpha = 1; });
    g.dot(...g.v0(-1, 0), 5, 'pp', true); g.dot(...g.v0(1, 0), 5, 'qq', true);
  });
  add('lsfenv', { h: 250 }, g => {
    const y = resp(ls.A), o = resp(D.lsfToLpc(ls.base)), r = span([y, o], 6, 70); g.axes([0, 8], r, Object.assign({ yt: dbt(r), yl: '1/|A|, dB' }, FT));
    ls.w.forEach((w, i) => g.v(w / PI * 8, pq(i), { w: i === ls.sel ? 4 : 2 })); g.line(kHz, o, 'fil', { w: 1.5, dash: [4, 4] }); g.line(kHz, y, 'fil', { w: 3 });
  });
  add('pqmag', { h: 210 }, g => {
    const { P, Q } = D.buildPQ(ls.A), half = c => Array.from(W, w => D.db(D.polyMag(c, w) / 2)), p = half(P), q = half(Q), a = resp(ls.A).map(v => -v), top = Math.max(...a) + 6;
    g.axes([0, 8], [top - 65, top], Object.assign({ yt: dbt([top - 65, top]), yl: 'dB: ½|P|, ½|Q| and |A| (thick)' }, FT)); g.line(kHz, p, 'pp', { w: 1.8 }); g.line(kHz, q, 'qq', { w: 1.8 }); g.line(kHz, a, 'fil', { w: 3 });
  });
  const moveLsf = v => { const w = ls.w, i = ls.sel; w[i] = clamp(v, (i ? w[i - 1] : 0) + .004, (i < 15 ? w[i + 1] : PI) - .004); lsShow(); };
  drag(figs.lsfenv, {
    touch: 'pan-y',
    down(px) { const g = figs.lsfenv.g; let b = 1e9; ls.w.forEach((w, i) => { const d = Math.abs(g.X(w / PI * 8) - px); if (d < b) { b = d; ls.sel = i; } }); if (b > 24) return false; lsShow(); },
    move(px) { moveLsf(figs.lsfenv.g.invX(px) / 8 * PI); },
    key(k) { if (k === 'del') return; if (k[0]) { ls.sel = clamp(ls.sel + k[0], 0, 15); lsShow(); } else moveLsf(ls.w[ls.sel] + .01 * k[1]); }
  });
  $('lsfreset').onclick = () => { ls.w = ls.base.slice(); lsShow(); };

  const nudged = which => {
    const i = $('ni').value - 1, d = +$('nd').value;
    if (which === 'a') { const a = F().Atrue.slice(); a[i + 1] -= d; return { a, moved: d }; }
    const w = ls.base.slice(), o = w[i]; w[i] = clamp(o + d, (i ? w[i - 1] : 0) + .004, (i < 15 ? w[i + 1] : PI) - .004); return { a: D.lsfToLpc(w), moved: w[i] - o };
  };
  const nudgeFig = (id, which) => add(id, { h: 220 }, g => {
    const { a, moved } = nudged(which), o = resp(D.lsfToLpc(ls.base)), y = resp(a), r = span([o], 14, 80), bad = mags(D.polePairs(a)) >= 1, i = $('ni').value;
    g.axes([0, 8], r, Object.assign({ yt: dbt(r), yl: 'dB' }, FT)); if (which === 'l') g.v(ls.base[i - 1] / PI * 8, pq(i - 1), { dash: [4, 4] });
    g.line(kHz, o, 'soft', { w: 2 }); g.line(kHz, y, bad ? 'src' : 'fil', { w: 3 });
    const e = Math.sqrt(y.reduce((s, v, k) => s + (v - o[k]) ** 2, 0) / NF);
    $(id + 'r').innerHTML = `${which === 'l' ? 'ω' : 'a'}<sub>${i}</sub> moved by ${moved.toFixed(2)}. Average envelope change: <b>${e.toFixed(1)} dB</b>. ${bad ? '<span class="bad">Now unstable.</span>' : 'Still stable.'}`;
  });
  nudgeFig('nl', 'l'); nudgeFig('na', 'a');
  slider('ni', v => v, () => redraw('nl', 'na')); slider('nd', v => (v > 0 ? '+' : '') + v.toFixed(2), () => redraw('nl', 'na'));

  add('qfig', { h: 300 }, g => {
    const w = ls.base, q = D.quantizeLsf(w, S.opts.lsfBits), o = resp(D.lsfToLpc(w)), y = resp(D.lsfToLpc(q)), r = span([o, y], 6, 70), c = g.c;
    r[1] += (r[1] - r[0]) * .32; g.axes([0, 8], r, Object.assign({ yt: dbt(r).filter(v => v < Math.max(...o, ...y) + 5) }, FT));
    g.text('ω', 24, 24, 'ink', 'left', true, 16); g.text('ω̂', 24, 66, 'ink', 'left', true, 16);
    w.forEach((v, i) => { const X = g.X(v / PI * 8), Z = g.X(q[i] / PI * 8); g.v(v / PI * 8, pq(i), { w: 3, y0: 32, y1: 14 }); g.v(q[i] / PI * 8, pq(i), { w: 3, y0: 74, y1: 56 }); c.globalAlpha = .5; c.lineWidth = 1; c.beginPath(); c.moveTo(X, 33); c.lineTo(Z, 55); c.stroke(); c.globalAlpha = 1; });
    g.line(kHz, o, 'soft', { w: 2 }); g.line(kHz, y, 'fil', { w: 3 });
    const e = Math.sqrt(y.reduce((s, v, k) => s + (v - o[k]) ** 2, 0) / NF);
    $('b1r').innerHTML = `16 × ${S.opts.lsfBits} = <b>${16 * S.opts.lsfBits} bits</b> per frame. Step ${(D.deltaMax(16) / (2 ** S.opts.lsfBits - 1) / PI * 8000).toFixed(0)} Hz. Envelope off by <b>${e.toFixed(1)} dB</b> on average.`;
  });
  slider('b1', v => v, v => { A.stop(); S.opts.lsfBits = v; recodeSoon(); });

  // ---- impulse response and H ----
  let n4 = 24, timer = null;
  const recS = slider('recn', v => v, v => { halt(); n4 = v; recShow(); });
  function recShow() {
    redraw('rec'); const f = F(), h = f.h, t = [];
    for (let i = 1; i <= 16 && i <= n4; i++) t.push([i, -f.A[i], h[n4 - i]]);
    t.sort((a, b) => Math.abs(b[1] * b[2]) - Math.abs(a[1] * a[2]));
    $('recread').innerHTML = n4 ? `<b>h[${n4}] = ${h[n4].toFixed(3)}</b>, a sum of ${t.length} past values. The largest: ${t.slice(0, 3).map(([i, a, v]) => `<span class="fil">${a.toFixed(2)}</span> × h[${n4 - i}]`).join(', ')}.` : '<b>h[0] = 1</b>: the pulse itself, with no past to repeat.';
  }
  onFrame.push(recShow);
  add('rec', { h: 230 }, g => {
    const h = F().h, m = peak(h); g.axes([-1, 160], [-1.1 * m, 1.1 * m], { xt: [0, 40, 80, 120, 160], yt: [0], xl: 'sample n (10 ms = 160)' });
    if (n4) g.shade(Math.max(-.5, n4 - 16.5), n4 - .5, 'fil', .14); g.line(null, h, 'soft', { w: 1, a: .35 });
    g.stems(h.slice(0, n4), 'fil', { r: 2.5, w: 1.5 }); g.dot(g.X(n4), g.Y(h[n4]), 6, 'src'); if (n4 > 16) g.text('the 16 values it uses', g.X(n4 - 16), g.y1 + 6, 'fil');
  });
  const halt = () => { clearInterval(timer); timer = null; $('recplay').textContent = '▶ Run'; };
  $('recplay').onclick = () => { if (timer) return halt(); if (n4 >= 159) n4 = 0; $('recplay').textContent = '■ Stop'; timer = setInterval(() => { n4 = Math.min(159, n4 + 1); recS.el.value = n4; recS.up(); recShow(); if (n4 === 159) halt(); }, 60); };

  const he = { e: D.zeros(L), at: 20, m: 1 };
  const coded = () => { he.e = F().e.slice(); he.m = peak(F().e) * 1.3; };
  onFrame.push(f => { he.m = f.skipped ? 1 : peak(f.e) * 1.3; he.e = D.zeros(L); if (!f.skipped) [[20, .7], [60, -.5], [105, .35]].forEach(([i, v]) => { he.e[i] = v * he.m; }); });
  const T = { l: 40 }, heShow = () => redraw('he', 'hH', 'hy');
  add('he', Object.assign({ h: 120, t: 6, b: 6 }, T), g => { g.axes([-.5, 159.5], ...amp({ yt: [0] }, he.m)); g.v(he.at, 'soft', { dash: [2, 4] }); g.stems(he.e, 'src', { w: 3, r: 5 }); g.text('e', 14, 20, 'src', 'left', true, 17); });
  add('hH', Object.assign({ h: 260, t: 0, b: 0 }, T), g => {
    const h = F().h; g.xr = [-.5, 159.5]; g.heat(g.x0, 0, g.x1 - g.x0, 260, 160, 160, (r, c) => r >= c ? h[r - c] : 0); g.text('H', 14, 20, 'fil', 'left', true, 17);
    he.e.forEach((v, i) => { if (v) g.v(i, 'src', { w: 2, y0: 0, y1: 260 * i / 160 }); });
  });
  add('hy', Object.assign({ h: 200, t: 8 }, T), g => {
    const f = F(), y = D.convolve(he.e, f.h, L), z = $('hzi').checked ? f.ring : D.zeros(L), sum = y.map((v, i) => v + z[i]), m = peak(sum, f.seg);
    g.axes([-.5, 159.5], ...amp({ yt: [0], xt: [0, 40, 80, 120, 160], xl: 'sample n' }, m)); g.line(null, f.seg, 'soft', { w: 2, a: .6 });
    he.e.forEach((v, i) => { if (v) g.line(null, D.column(f.h, i).map(u => u * v), 'src', { w: 1, a: .45 }); }); if ($('hzi').checked) g.line(null, z, 'err', { w: 2 }); g.line(null, sum, 'ink', { w: 2.8 });
    g.text($('hzi').checked ? 'He+ĥ' : 'He', 2, 20, 'ink', 'left', true, 14);
  });
  const setE = v => { he.e[he.at] = Math.abs(v) < .04 * he.m ? 0 : clamp(v, -he.m, he.m); heShow(); };
  drag(figs.he, {
    down(px, py) { const g = figs.he.g, i = clamp(Math.round(g.invX(px)), 0, 159); he.at = i; for (let d = 0; d <= Math.ceil(8 * 160 / g.w); d++) { if (he.e[i - d]) { he.at = i - d; break; } if (he.e[i + d]) { he.at = i + d; break; } } setE(g.invY(py)); },
    move(px, py) { setE(figs.he.g.invY(py)); },
    key(k) { if (k === 'del') setE(0); else if (k[0]) { he.at = clamp(he.at + k[0], 0, 159); heShow(); } else { const v = he.e[he.at] + .05 * he.m * k[1]; he.e[he.at] = Math.abs(v) < 1e-9 ? 0 : clamp(v, -he.m, he.m); heShow(); } }
  });
  $('hclear').onclick = () => { he.e = D.zeros(L); heShow(); }; $('hload').onclick = () => { coded(); heShow(); }; $('hzi').onchange = heShow;

  // ---- weighting ----
  const un = { f: null };
  onFrame.push(f => {
    un.f = f.skipped ? f : D.codeFrame(f, Object.assign({}, D.DEFAULTS, S.opts, { gamma: 1 })); const s = o => (10 * Math.log10(D.energy(f.seg) / D.energy(f.seg.map((v, i) => v - o[i])))).toFixed(1);
    const same = f.loc.filter(l => un.f.loc.includes(l)).length;
    $('wr').innerHTML = f.skipped ? 'This frame is silent, so there is nothing to code.' : `<span class="er">Your γ:</span> SNR <b>${s(f.out)} dB</b>. <span class="qq">γ = 1:</span> <b>${s(un.f.out)} dB</b>. ${same} of ${f.loc.length} pulse positions are the same.`;
  });
  add('wf', { h: 230 }, g => {
    const f = F(), a = resp(f.A), b = resp(D.bandwidthExpand(f.A, S.opts.gamma)), w = a.map((v, i) => b[i] - v), r = span([a, w], 8, 80); g.axes([0, 8], r, Object.assign({ yt: dbt(r), yl: 'dB' }, FT));
    g.line(kHz, a, 'fil', { w: 3 }); g.line(kHz, b, 'fil', { w: 1.8, dash: [6, 5] }); g.line(kHz, w, 'err', { w: 3 });
  });
  add('we', { h: 230 }, g => {
    const f = F(), sp = o => Array.from(D.spectrum(o), D.db), d = o => sp(f.seg.map((v, i) => v - o[i])), s = sp(f.seg), r = span([s], 6, 65); g.axes([0, 8], r, Object.assign({ yt: dbt(r), yl: 'dB' }, FT));
    g.line(kHz, s, 'soft', { w: 2 }); g.line(kHz, d(un.f.out), 'qq', { w: 2, dash: [2, 4] }); g.line(kHz, d(f.out), 'err', { w: 2.6 });
  });
  add('wp', { h: 150 }, g => { const f = F(), m = peak(f.e, un.f.e); g.axes([-.5, 159.5], ...amp({ yt: [0], xt: [0, 40, 80, 120, 160], xl: 'sample n' }, m)); g.stems(un.f.e, 'qq', { w: 7, r: 0, a: .3 }); g.stems(f.e, 'err', { w: 2.5, r: 4 }); });
  slider('gam', v => v.toFixed(2), v => { A.stop(); S.opts.gamma = v; recodeSoon(); });

  // ---- the two regressions ----
  const mat = { l: 0, r: 0, t: 0, b: 0, h: 330 };
  add('r1', mat, g => {
    const f = F(), p = +$('rp').value, fit = D.levinson(f.seg, p), a = fit ? Array.from(fit.A.slice(1), v => -v) : new Array(p).fill(0), N = L + p, at = n => n >= 0 && n < L ? f.seg[n] : 0;
    const e = Array.from({ length: N }, (_, n) => at(n) - a.reduce((s, v, i) => s + v * at(n - i - 1), 0)), m = peak(f.seg), H = 270, y = 30, cw = 26, X = g.w - 3 * cw - 90;
    const v = (px, t, fn, rows, col, neg) => { g.heat(px, y, cw, rows === N ? H : H * rows / 24, rows, 1, fn, col, neg); g.text(t, px + cw / 2, 14, col === 'ink' ? 'ink' : col, 'center', true, 17); };
    v(4, 'x', at, N, 'ink', 'err'); g.text('=', cw + 18, 160, 'ink', 'center', true, 18);
    const x0 = cw + 34; g.heat(x0, y, X, H, N, p, (r, c) => at(r - c - 1), 'ink', 'err'); g.text(`X, ${N} × ${p}`, x0 + X / 2, 14, 'ink', 'center', true, 17);
    v(x0 + X + 12, 'a', r => a[r], p, 'fil', 'err'); g.text('+', x0 + X + cw + 32, 160, 'ink', 'center', true, 18);
    // e is drawn on the same scale as x, so it looks as small as it is
    const ex = x0 + X + cw + 52; g.heat(ex, y, cw, H, N, 1, r => e[r], 'src', 'err', D.maxAbs(e) / m); g.text('e', ex + cw / 2, 14, 'src', 'center', true, 17);
    g.text('time runs down each column', 4, 316, 'soft');
  });
  add('r1e', { h: 190, l: 48 }, g => {
    const fit = D.levinson(F().seg, 24), e = fit ? fit.errs.map(v => 100 * v / fit.errs[0]) : new Array(25).fill(0), p = +$('rp').value; g.axes([0, 24], [0, 105], { xt: [0, 4, 8, 12, 16, 20, 24], yt: [0, 50, 100], yf: v => v + '%', xl: 'order p' });
    g.line(null, e, 'fil', { w: 2.5 }); g.dot(g.X(p), g.Y(e[p]), 6, 'src'); $('r1r').innerHTML = `At <i>p</i> = ${p}, the residual <span class="src">e</span> holds <b>${e[p].toFixed(1)}%</b> of the frame's energy.`;
  });
  slider('rp', v => v, () => redraw('r1', 'r1e'));

  const tr = { all: {}, k: 4 };
  onFrame.push(f => { tr.all = {}; for (const a in ALGS) tr.all[a] = f.skipped ? { loc: [], mag: [], steps: [] } : D.search(a, f.hw, f.xw, 35, true); trShow(); });
  function trShow() {
    const s = tr.all[S.opts.alg].steps, k = tr.k, nx = s[k]; if (figs.r2) redraw('r2', 'r2c', 'r2e'); const seen = s.slice(0, k).map(q => q.pick);
    $('r2r').innerHTML = !s.length ? 'This frame is silent.' : nx ? `Next pick: position <b>${nx.pick}</b>${seen.includes(nx.pick) ? ', which it has already used once' : ''}.` : 'All 35 pulses are placed.';
  }
  add('r2', mat, g => {
    const f = F(), k = tr.k, r = f.skipped ? { loc: [], mag: [] } : D.search(S.opts.alg, f.hw, f.xw, k), e = D.zeros(L), H = 270, y = 30, cw = 26, X = g.w - 2 * cw - 52; r.loc.forEach((l, i) => { e[l] = r.mag[i]; });
    g.heat(4, y, cw, H, L, 1, q => f.xw[q], 'ink', 'err'); g.text('xw', 4 + cw / 2, 14, 'ink', 'center', true, 17); g.text('≈', cw + 18, 160, 'ink', 'center', true, 18);
    const x0 = cw + 34; g.c.globalAlpha = r.loc.length ? .35 : 1; g.heat(x0, y, X, H, L, L, (q, c) => q >= c ? f.hw[q - c] : 0); g.c.globalAlpha = 1; g.text(`Hw, using ${r.loc.length} of 160 columns`, x0 + X / 2, 14, 'fil', 'center', true, g.w < 420 ? 14 : 17);
    g.xr = [-.5, 159.5]; r.loc.forEach(l => { const px = x0 + (l + .5) / L * X; g.heat(px - 1.5, y, 3, H, L, 1, q => q >= l ? f.hw[q - l] : 0); });
    const ex = x0 + X + 14; g.heat(ex, y, cw, H, L, 1, () => 0); g.text('e', ex + cw / 2, 14, 'src', 'center', true, 17); const m = peak(e);
    r.loc.forEach(l => { const Y = y + (l + .5) / L * H, w = Math.abs(e[l]) / m * cw; g.c.fillStyle = getComputedStyle(document.querySelector('.src')).color; g.c.fillRect(ex, Y - 1.5, Math.max(3, w), 3); });
    g.text('bar length in e = pulse size', 4, 316, 'soft');
  });
  add('r2c', { h: 190 }, g => {
    const s = tr.all[S.opts.alg].steps, k = Math.min(tr.k, 34), q = s[k]; if (!q) return; const c = Array.from(q.crit, Math.abs), m = peak(s[0].crit);
    g.axes([-.5, 159.5], [0, 1.1 * m], { yt: [0], xt: [0, 40, 80, 120, 160], xl: 'candidate position', yl: '|correlation|' }); s.slice(0, tr.k).forEach(u => g.v(u.pick, 'src', { a: .3 })); g.line(null, c, 'fil', { w: 2 });
    if (tr.k < 35) g.dot(g.X(q.pick), g.Y(c[q.pick]), 7, 'src');
  });
  add('r2e', { h: 220, l: 48 }, g => {
    const T0 = D.energy(F().xw) || 1, C = { lst: 'soft', gclst: 'fil', mpog: 'err', omp: 'qq' }; const c = {}; let lo = 0;
    for (const a in ALGS) { c[a] = [0, ...tr.all[a].steps.map(q => 10 * Math.log10(Math.max(q.err, 1e-12) / T0))]; lo = Math.min(lo, ...c[a]); }
    lo = Math.min(-10, Math.floor(lo / 10) * 10); g.axes([0, 35], [lo, 3], { xt: [0, 5, 10, 15, 20, 25, 30, 35], yt: dbt([lo, 0]).concat(lo > -20 ? [lo] : []), yl: 'dB', xl: 'pulses so far' });
    for (const a in ALGS) g.line(null, c[a], C[a], { w: a === S.opts.alg ? 4 : 1.8 }); g.v(tr.k, 'soft', { dash: [3, 4] });
    Object.keys(ALGS).forEach((a, i) => g.text(ALGS[a], g.x1 - 172 + i * 44, g.y1 + 2, C[a], 'left', true, 14));
  });
  slider('rk', v => v, v => { tr.k = v; trShow(); });

  // ---- Fig. 1 and the symbol table ----
  const box = (x, y, t, to) => `<a href="#${to}"><rect x="${x}" y="${y}" width="150" height="64" rx="6"/>${t.map((s, i) => `<text x="${x + 75}" y="${y + (t.length > 1 ? 28 + 21 * i : 38)}">${s}</text>`).join('')}</a>`;
  const sy = (x, y, s, sub) => `<text class="v" x="${x}" y="${y}">${s}${sub ? `<tspan font-size="16" dy="5">${sub}</tspan>` : ''}</text>`, ar = d => `<path d="${d}" marker-end="url(#ah)"/>`;
  const sum = y => `<circle cx="110" cy="${y}" r="12" style="fill:none;stroke:var(--ink)"/><path d="M103 ${y}H117M110 ${y - 7}V${y + 7}"/>`;
  $('fig1').innerHTML = [
    '<defs><marker id="ah" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto"><path d="M0 0L8 4L0 8Z" style="fill:var(--ink);stroke:none"/></marker></defs>',
    // encoder, top row: filter
    sy(30, 218, 'x'), ar('M30 192V52H138'), box(140, 20, ['LPC analysis', '(order p)'], 'coef'), ar('M290 52H478'), sy(384, 40, 'a'), box(480, 20, ['LPC to LSF'], 'lsf'), ar('M630 52H1035V228'), sy(832, 40, 'ω'),
    // encoder, second row: excitation
    ar('M46 210H96'), sum(210), ar('M122 210H308'), box(310, 160, ['Weighting', 'filter'], 'weight'),
    ar('M460 176H608'), sy(534, 162, 'H', 'w'), ar('M460 210H608'), sy(534, 238, 'x', 'w'), box(610, 160, ['Pulse search'], 'reg'), ar('M760 192H880V248H958'), sy(820, 180, 'e'), box(960, 230, ['Quantization'], 'lsf'),
    // decoder
    ar('M1035 294V378'), sy(1060, 344, 'ω̂'), box(960, 380, ['LSF to LPC'], 'lsf'), ar('M960 412H852'), sy(906, 398, 'â'), box(700, 380, ['Toeplitz', 'expansion'], 'imp'), ar('M700 412H342'), sy(540, 398, 'Ĥ'), box(190, 380, ['Synthesis'], 'imp'),
    // the same quantized filter goes back to the encoder; the e-hat line hops over it
    ar('M385 412V226'), '<circle cx="385" cy="412" r="4.5" style="fill:var(--ink)"/>',
    ar('M960 280H394A9 9 0 0 0 376 280H265V378'), sy(700, 312, 'ê'), ar('M190 412H124'), sum(412), ar('M96 412H48'), sy(30, 420, 'x̂'),
    ar('M110 311V224'), ar('M110 311V398'), sy(72, 318, 'ĥ', 'zi'), sy(128, 244, '−'), sy(128, 390, '+'),
    '<text class="side" x="685" y="128">Encoder</text><text class="side" x="620" y="350">Decoder</text>'
  ].join('');
  $('sym').innerHTML = [
    ['<b>x</b>', 'one frame, 160 samples (10 ms at 16 kHz)', 'seg in synthesize_mpe'], ['<b>a</b>, A(z)', 'prediction coefficients and inverse filter; the code stores [1, −a]', 'fit_lpc, levinson_durbin'],
    ['<b>ω</b>, <b>ω̂</b>', 'LSFs before and after rounding to b₁ bits', 'lpc_to_lsf, quantize_lsfs, lsf_to_lpc'], ['h, <b>H</b>', 'impulse response; its shifted copies form H', 'frame_impulse_response'],
    ['<b>ĥ</b><sub>zi</sub>', 'ringing from the previous frame', '_zero_input_response'], ['W<sub>γ</sub>, <b>x</b><sub>w</sub>, <b>H</b><sub>w</sub>', 'weighting filter, weighted target and weighted synthesis matrix', 'weighting_filter, target_w, h_w'],
    ['<b>e</b>, <b>ê</b>', 'excitation before and after rounding to b₂ bits', 'quantize_excitation'], ['K', 'pulses per frame', 'K'], ['NT', 'naive thresholding', 'lst'], ['GCT', 'Gram-corrected thresholding', 'gclst'], ['MP', 'matching pursuit; this page adds up repeated picks', 'mpog'], ['OMP', 'orthogonal matching pursuit', 'omp (comp is the Cholesky version)']
  ].map(r => `<tr><td><span class="m">${r[0]}</span></td><td>${r[1]}</td><td><code>${r[2]}</code></td></tr>`).join('');

  window.WALK = { S, ed, ls, he, tr, figs, setFrame, load };   // for testing from the console
  load(A.sample());
})();
