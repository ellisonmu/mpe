// Small canvas plotting helpers. fig() redraws itself when its size or the theme changes.
(function () {
  'use strict';
  const figs = [];
  const css = n => getComputedStyle(probe(n)).color;
  const probes = {};
  function probe(n) {            // resolves light-dark() to a plain colour that canvas accepts
    if (!probes[n]) { const s = document.createElement('span'); s.style.cssText = `color:var(--${n});display:none`; document.body.append(s); probes[n] = s; }
    return probes[n];
  }
  let cache = {};
  const col = n => cache[n] || (cache[n] = css(n));
  function fig(id, o, draw) {
    const cv = document.getElementById(id), f = { cv, o: Object.assign({ h: 200, l: 40, t: 10, b: 36 }, o), draw };
    f.redraw = () => {
      const w = cv.clientWidth; if (!w) return;
      const h = f.o.square ? Math.min(w, f.o.h) : f.o.h, d = window.devicePixelRatio || 1;
      if (cv.width !== Math.round(w * d) || cv.height !== Math.round(h * d)) { cv.width = Math.round(w * d); cv.height = Math.round(h * d); cv.style.height = h + 'px'; }
      const c = cv.getContext('2d'); c.setTransform(d, 0, 0, d, 0, 0); c.clearRect(0, 0, w, h);
      f.w = w; f.H = h; f.g = make(c, w, h, f.o); draw(f.g, f);
    };
    new ResizeObserver(f.redraw).observe(cv);
    figs.push(f); return f;
  }
  function make(c, w, h, o) {
    const x0 = o.l, x1 = w - (o.r === undefined ? (w < 480 ? Math.min(10, o.l) : o.l) : o.r),   // equal side margins unless space is tight
      y0 = h - o.b, y1 = o.t;
    const g = {
      c, w, h, x0, x1, y0, y1, xr: [0, 1], yr: [0, 1],
      X: v => x0 + (v - g.xr[0]) / (g.xr[1] - g.xr[0]) * (x1 - x0),
      Y: v => y0 + (v - g.yr[0]) / (g.yr[1] - g.yr[0]) * (y1 - y0),
      invX: px => g.xr[0] + (px - x0) / (x1 - x0) * (g.xr[1] - g.xr[0]),
      invY: py => g.yr[0] + (py - y0) / (y1 - y0) * (g.yr[1] - g.yr[0]),
      axes(xr, yr, a = {}) {
        g.xr = xr; g.yr = yr; c.lineWidth = 1; c.font = '13px "Avenir Next",system-ui,sans-serif';
        c.strokeStyle = col('line'); c.fillStyle = col('soft');
        (a.yt || []).forEach(v => { c.beginPath(); c.moveTo(x0, g.Y(v)); c.lineTo(x1, g.Y(v)); c.stroke(); c.textAlign = 'right'; c.textBaseline = 'middle'; c.fillText(a.yf ? a.yf(v) : v, x0 - 6, g.Y(v)); });
        c.textBaseline = 'top';
        const xt = a.xt || [], fit = Math.max(1, Math.ceil(xt.length * 34 / (x1 - x0)));
        xt.forEach((v, i) => { if (i % fit) return; c.textAlign = i === 0 ? 'left' : i === xt.length - 1 ? 'right' : 'center'; c.fillText(a.xf ? a.xf(v) : v, g.X(v), y0 + 5); });
        if (a.xl) { c.textAlign = 'right'; c.fillText(a.xl, x1, y0 + 19); }
        if (a.yl) { c.textAlign = 'left'; c.fillText(a.yl, x0 + 4, y1 - 2); }
      },
      clip(fn) { c.save(); c.beginPath(); c.rect(x0, y1 - 3, x1 - x0, y0 - y1 + 6); c.clip(); fn(); c.restore(); },
      line(xs, ys, color, k = {}) {
        g.clip(() => {
          c.strokeStyle = col(color); c.lineWidth = k.w || 2; c.globalAlpha = k.a || 1; c.setLineDash(k.dash || []); c.lineJoin = 'round'; c.beginPath();
          for (let i = 0; i < ys.length; i++) { const X = g.X(xs ? xs[i] : i), Y = Math.max(-1e4, Math.min(1e4, g.Y(ys[i]))); i ? c.lineTo(X, Y) : c.moveTo(X, Y); }
          c.stroke();
        });
      },
      stems(ys, color, k = {}) {
        c.strokeStyle = c.fillStyle = col(color); c.globalAlpha = k.a || 1; c.lineWidth = k.w || 2; const z = g.Y(0);
        for (let i = 0; i < ys.length; i++) if (ys[i] || k.all) { const X = g.X((k.x0 || 0) + i), Y = g.Y(ys[i]); c.beginPath(); c.moveTo(X, z); c.lineTo(X, Y); c.stroke(); if (k.r !== 0) { c.beginPath(); c.arc(X, Y, k.r || 3.5, 0, 7); c.fill(); } }
        c.globalAlpha = 1;
      },
      v(x, color, k = {}) { c.strokeStyle = col(color); c.globalAlpha = k.a || 1; c.lineWidth = k.w || 1.5; c.setLineDash(k.dash || []); c.beginPath(); c.moveTo(g.X(x), k.y0 === undefined ? y0 : k.y0); c.lineTo(g.X(x), k.y1 === undefined ? y1 : k.y1); c.stroke(); c.setLineDash([]); c.globalAlpha = 1; },
      shade(a, b, color, al = .12) { c.fillStyle = col(color); c.globalAlpha = al; c.fillRect(g.X(a), y1, g.X(b) - g.X(a), y0 - y1); c.globalAlpha = 1; },
      dot(px, py, r, color, hollow) { c.beginPath(); c.arc(px, py, r, 0, 7); if (hollow) { c.fillStyle = col('bg'); c.fill(); c.strokeStyle = col(color); c.lineWidth = 2; c.stroke(); } else { c.fillStyle = col(color); c.fill(); } },
      cross(px, py, r, color, w = 2.5) { c.strokeStyle = col(color); c.lineWidth = w; c.beginPath(); c.moveTo(px - r, py - r); c.lineTo(px + r, py + r); c.moveTo(px - r, py + r); c.lineTo(px + r, py - r); c.stroke(); },
      text(s, px, py, color = 'ink', al = 'left', bold, size = 13) { c.font = `${bold ? 600 : 400} ${size}px "Avenir Next",system-ui,sans-serif`; c.textAlign = al; c.textBaseline = 'middle'; c.fillStyle = col(color); c.fillText(s, px, py); },
      // Matrix as an image: value(row, col), positive in one colour and negative in another.
      heat(px, py, pw, ph, rows, cols, value, pos = 'fil', neg = 'err', gain = 1) {
        const im = new ImageData(cols, rows), rgb = n => col(n).match(/[\d.]+/g).map(Number), P = rgb(pos), N = rgb(neg);
        let mx = 1e-12; for (let r = 0; r < rows; r++) for (let q = 0; q < cols; q++) mx = Math.max(mx, Math.abs(value(r, q)));
        for (let r = 0; r < rows; r++) for (let q = 0; q < cols; q++) { const v = value(r, q) / mx * gain, C = v >= 0 ? P : N, k = 4 * (r * cols + q); im.data[k] = C[0]; im.data[k + 1] = C[1]; im.data[k + 2] = C[2]; im.data[k + 3] = 255 * Math.min(1, Math.abs(v)) ** .6; }
        const t = document.createElement('canvas'); t.width = cols; t.height = rows; t.getContext('2d').putImageData(im, 0, 0);
        c.imageSmoothingEnabled = false; c.drawImage(t, px, py, pw, ph); c.strokeStyle = col('line'); c.lineWidth = 1; c.strokeRect(px, py, pw, ph);
      }
    };
    return g;
  }
  // Pointer + keyboard control of a canvas. Handlers get canvas pixel positions.
  function drag(f, h) {
    const cv = f.cv, at = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }; let on = false;
    cv.tabIndex = 0; cv.style.touchAction = h.touch || 'none';
    cv.addEventListener('pointerdown', e => { on = h.down(...at(e)) !== false; if (on) cv.setPointerCapture(e.pointerId); });
    cv.addEventListener('pointermove', e => { if (on) h[h.move ? 'move' : 'down'](...at(e)); });
    for (const t of ['pointerup', 'pointercancel']) cv.addEventListener(t, () => { on = false; });
    if (h.key) cv.addEventListener('keydown', e => { const k = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1], Delete: 'del', Backspace: 'del' }[e.key]; if (k) { e.preventDefault(); h.key(k, e.shiftKey); } });
  }
  const themed = () => { cache = {}; figs.forEach(f => f.redraw()); };
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', themed);
  new MutationObserver(themed).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  window.PLOT = { fig, drag };
})();
