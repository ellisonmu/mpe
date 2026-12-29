"""Check that walkthrough/js/dsp.js computes the same thing as pipeline/.

Encodes the page's sample clip with both and compares every frame. Needs Node.
Usage: python walkthrough/check.py
"""
import base64
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pipeline"))
from lsf import delta_max_for_order, lpc_to_lsf, quantize_lsfs
from synth_core import GAMMA, L, METHODS, fit_lpc, synthesize_mpe

P = 16
CASES = [(alg, K) for alg in ("lst", "gclst", "mpog", "omp") for K in (1, 8, 35)]
TOL = 1e-6      # largest allowed difference, relative to the largest value compared

NODE = """
const D = require(process.argv[1]);
const { x, cases } = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const f64 = a => Array.from(a);
const res = cases.map(([alg, K]) => {
  const r = D.encode(Float64Array.from(x), { alg, K });
  return { out: f64(r.out), e: f64(r.exc), hw: r.frames.filter(f => !f.skipped).map(f => f64(f.hw)),
           xw: r.frames.filter(f => !f.skipped).map(f => f64(f.xw)),
           A: r.frames.map(f => f64(f.Atrue)), lsf: r.frames.map(f => f.lsf && f64(f.lsf)),
           lsfHat: r.frames.map(f => f.lsfHat && f64(f.lsfHat)) };
});
process.stdout.write(JSON.stringify(res));
"""


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b)) / (np.max(np.abs(a)) + 1e-12))


def main():
    src = open(os.path.join(HERE, "js", "clip.js")).read()
    pcm = base64.b64decode(re.search(r"CLIP_B64 = '([^']+)'", src).group(1))
    x = np.frombuffer(pcm, "<i2").astype(float) / 32768
    run = subprocess.run(["node", "-e", NODE, os.path.join(HERE, "js", "dsp.js")],
                         input=json.dumps({"x": x.tolist(), "cases": CASES}),
                         capture_output=True, text=True, check=True)
    js = json.loads(run.stdout)

    segs = x[:len(x) // L * L].reshape(-1, L)
    A = [fit_lpc(s, P)[0] for s in segs]
    lsf = []
    for a in A:
        try:
            lsf.append(lpc_to_lsf(a))
        except RuntimeError:
            lsf.append(None)
    hat = [None if w is None else quantize_lsfs(w, delta_max=delta_max_for_order(P)) for w in lsf]
    worst = {"a": rel(A, js[0]["A"])}
    for name, py in (("lsf", lsf), ("lsfHat", hat)):
        same = all((p is None) == (q is None) for p, q in zip(py, js[0][name]))
        worst[name] = max(rel(p, q) for p, q in zip(py, js[0][name]) if p is not None) if same else float("inf")

    for (alg, K), j in zip(CASES, js):
        cap, exc = [], []
        out = synthesize_mpe(METHODS[alg], x, P, L, K, gamma=GAMMA, capture=cap, exc_capture=exc)
        worst[f"{alg} K={K}"] = max(rel(out, j["out"]), rel(np.concatenate(exc), j["e"]),
                                    rel([c[0] for c in cap], j["hw"]), rel([c[1] for c in cap], j["xw"]))

    bad = [k for k, v in worst.items() if not v < TOL]
    for k, v in worst.items():
        print(f"  {'FAIL' if k in bad else 'ok  '} {k:12s} worst difference {v:.1e}")
    print(f"{len(segs)} frames, {len(CASES)} search settings: {'MISMATCH' if bad else 'JS matches Python'}")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
