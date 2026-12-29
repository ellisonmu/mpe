// Playback, the embedded clip, and microphone capture. Nothing is sent anywhere.
(function () {
  'use strict';
  const SR = 16000; let ctx, now = null;
  const context = () => { ctx = ctx || new AudioContext(); ctx.resume(); return ctx; };
  function sample() {
    const s = atob(window.CLIP_B64), x = new Float64Array(s.length / 2);
    for (let i = 0; i < x.length; i++) { let v = s.charCodeAt(2 * i) | s.charCodeAt(2 * i + 1) << 8; if (v > 32767) v -= 65536; x[i] = v / 32768; }
    return x;
  }
  function stop() { if (now) { const n = now; now = null; cancelAnimationFrame(n.raf); n.node.onended = null; try { n.node.stop(); } catch (e) { /* already stopped */ } n.done(n.pos(), false); } }
  // tick(seconds into the clip) runs once per screen refresh; done(position, finished) once at the end.
  function play(x, { rate = 1, gain = 1, tick = () => {}, done = () => {} }) {
    stop(); const c = context(), b = c.createBuffer(1, x.length, SR), d = b.getChannelData(0);
    for (let i = 0; i < x.length; i++) d[i] = Math.max(-1, Math.min(1, x[i] * gain));
    const node = c.createBufferSource(); node.buffer = b; node.playbackRate.value = rate; node.connect(c.destination);
    const t0 = c.currentTime + .03, me = { node, done, pos: () => Math.min(x.length / SR, Math.max(0, (c.currentTime - t0) * rate)) };
    node.start(t0); now = me;
    const loop = () => { if (now !== me) return; tick(me.pos()); me.raf = requestAnimationFrame(loop); }; loop();
    node.onended = () => { if (now === me) { now = null; cancelAnimationFrame(me.raf); done(me.pos(), true); } };
  }
  async function record(seconds, onStart) {
    stop();
    if (!navigator.mediaDevices || !window.MediaRecorder) throw new Error('unsupported');
    const c = context(), stream = await navigator.mediaDevices.getUserMedia({ audio: true }), parts = [];
    try {
      const rec = new MediaRecorder(stream), ended = new Promise(r => { rec.onstop = r; });
      rec.ondataavailable = e => parts.push(e.data); rec.start(); onStart();
      await new Promise(r => setTimeout(r, seconds * 1000)); rec.stop(); await ended;
    } finally { stream.getTracks().forEach(t => t.stop()); }
    const buf = await c.decodeAudioData(await new Blob(parts, { type: parts[0].type }).arrayBuffer());
    const n = Math.min(Math.floor(buf.duration * SR), seconds * SR), off = new OfflineAudioContext(1, n, SR), s = off.createBufferSource();
    s.buffer = buf; s.connect(off.destination); s.start();
    const x = Float64Array.from((await off.startRendering()).getChannelData(0)); let m = 0; for (const v of x) m = Math.max(m, Math.abs(v));
    if (m < .005) throw new Error('silent');
    return x.map(v => v * .7 / m);
  }
  window.AUDIO = { sample, play, stop, record };
})();
