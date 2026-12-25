import { Linear, Optimizer, add, bceLogits, matmul, noGrad, op, rng, tanh, tensor } from '../core/engine.js';
import { color } from '../core/ui.js';

export const HIDDEN = 24, PRETRAIN = 1200;
export function spiral(n = 240, seed = 5) {
  const r = rng(seed), out = [];
  for (let i = 0; i < n; i++) { const c = i % 2, t = 0.1 + (i / n) * 0.85, a = t * 7 + c * Math.PI; out.push({ x: t * Math.cos(a) + r.normal() * 0.025, y: t * Math.sin(a) + r.normal() * 0.025, c }); }
  return out;
}
export const inputs = (d) => tensor(Float32Array.from(d.flatMap((p) => [p.x, p.y])), [d.length, 2]);

/**
 * Round a weight matrix [inputs, neurons] onto a symmetric grid of `bits`-bit levels.
 * perNeuron gives each column its own step size. clip < 1 shrinks the range and saturates outliers.
 * One bit keeps only the sign, times the mean magnitude. → { out, steps, q }
 */
export function quantize(w, [rows, cols], { bits, perNeuron = true, clip = 1 }) {
  const q = 2 ** (bits - 1) - 1, groups = perNeuron ? cols : 1, big = new Float64Array(groups), total = new Float64Array(groups);
  for (let i = 0; i < w.length; i++) { const g = perNeuron ? i % cols : 0, a = Math.abs(w[i]); big[g] = Math.max(big[g], a); total[g] += a; }
  const steps = Array.from(big, (m, g) => (bits === 1 ? total[g] / (perNeuron ? rows : w.length) : m * clip / q) || 1);
  const out = Float32Array.from(w, (v, i) => { const s = steps[perNeuron ? i % cols : 0]; return bits === 1 ? (v >= 0 ? s : -s) : Math.max(-q, Math.min(q, Math.round(v / s))) * s; });
  return { out, steps, q: bits === 1 ? 1 : q };
}
/** Quantise in the forward pass, but let the gradient through unchanged (a straight-through estimator). */
export function fakeQuant(w, opts) {
  return op(quantize(w.data, w.shape, opts).out, w.shape, [w], (o) => { const g = w.g(); for (let i = 0; i < g.length; i++) g[i] += o.grad[i]; });
}
export class QNet {
  constructor(seed = 1) { const r = rng(seed); this.layers = [new Linear(2, HIDDEN, r, { gain: 2 }), new Linear(HIDDEN, HIDDEN, r), new Linear(HIDDEN, 1, r)]; }
  get params() { return this.layers.flatMap((l) => l.params); }
  save() { return this.params.map((p) => p.data.slice()); }
  load(w) { this.params.forEach((p, i) => { p.data.set(w[i]); p.grad = null; }); }
  /** opts null (or 32 bits) = full precision. Biases always stay at 32 bits. */
  f(x, opts) {
    this.layers.forEach((l, i) => { const w = opts && opts.bits < 32 ? fakeQuant(l.w, opts) : l.w; x = add(matmul(x, w), l.b); if (i < 2) x = tanh(x); });
    return x;
  }
  /** Bytes to store: weights at `bits` each, plus 32-bit biases and step sizes. */
  bytes({ bits, perNeuron }) {
    const w = this.layers.reduce((n, l) => n + l.w.size, 0), b = this.layers.reduce((n, l) => n + l.b.size, 0);
    return Math.ceil(w * bits / 8) + 4 * b + (bits < 32 ? 4 * (perNeuron ? b : 3) : 0);
  }
}
export const accuracy = (net, x, d, opts) => { const z = noGrad(() => net.f(x, opts)).data; return d.reduce((n, p, i) => n + ((z[i] > 0) === !!p.c), 0) / d.length; };
export const modelBytes = (params, bits) => params * bits / 8;

const RES = 48;
const grid = tensor(Float32Array.from({ length: RES * RES * 2 }, (_, i) => { const k = i >> 1; return i % 2 ? 1 - 2 * (Math.floor(k / RES) + .5) / RES : -1 + 2 * (k % RES + .5) / RES; }), [RES * RES, 2]);
function drawField(g, w, h, net, data, opts) {
  const z = noGrad(() => net.f(grid, opts)).data, c = document.createElement('canvas'); c.width = c.height = RES;
  const cg = c.getContext('2d'), im = cg.createImageData(RES, RES);
  for (let i = 0; i < RES * RES; i++) im.data.set([...color.divergeRGB(Math.tanh(z[i] / 2) * 0.62), 255], i * 4);
  cg.putImageData(im, 0, 0); g.imageSmoothingEnabled = true; g.drawImage(c, 0, 0, w, h);
  for (const p of data) {
    const x = (p.x + 1) / 2 * w, y = (1 - p.y) / 2 * h;
    g.beginPath(); if (p.c) g.arc(x, y, 3.6, 0, 7); else g.rect(x - 3.2, y - 3.2, 6.4, 6.4);
    g.fillStyle = color.get(p.c ? 'pos' : 'neg'); g.fill(); g.strokeStyle = color.get('paper'); g.lineWidth = 1; g.stroke();
  }
}
const pct = (v) => `${Math.floor(v * 100 + 1e-6)}%`; // round down, so 100% means all of them
const bytesText = (b) => { const u = ['B', 'KB', 'MB', 'GB', 'TB']; let i = 0; while (b >= 1000 && i < 4) { b /= 1000; i++; } return `${b >= 100 ? b.toFixed(0) : +b.toPrecision(3)} ${u[i]}`; };
const paramText = (n) => (n >= 1e12 ? `${+(n / 1e12).toPrecision(3)} trillion` : n >= 1e9 ? `${+(n / 1e9).toPrecision(3)} billion` : `${+(n / 1e6).toPrecision(3)} million`);
const BITS = [32, 8, 6, 4, 3, 2, 1];

export default {
  id: 'quantize',
  tagline: 'Store every weight with fewer bits. The network shrinks, holds on, then falls apart.',
  depths: {
    intuition: `<p>A trained network is a list of numbers, usually kept with far more precision than it needs. Quantising rounds each one to the nearest of a few allowed levels, like snapping to marks on a ruler.</p>
      <p>At 8 bits the marks are so close together that you cannot see a change. At 4 bits there are 15 marks, and with one ruler for a whole layer a few points already go wrong in the picture on the right. At 3 bits only seven marks are left and about a third of the points are wrong. At 1 bit only the sign survives.</p>
      <p>The marks have to stretch to reach the largest weight, so one big weight spoils the ruler for all the small ones. That is why giving <b>each neuron its own ruler</b> helps so much: at 3 bits it gets every point right again.</p>`,
    mechanics: `<p>The left picture always uses the original weights. The right one runs the same network with weights that have really been rounded.</p>
      <ul><li><b>One step for the layer</b>: cheapest to store, but the largest weight in the layer sets the spacing.</li>
      <li><b>One step per neuron</b>: one extra number per neuron, and each spacing fits its own weights. Often called per-channel.</li>
      <li><b>Clipping</b>: deliberately cut off the biggest weights so the rest get finer steps. It is a trade: it can help a shared step, and it usually hurts when each neuron already has its own.</li>
      <li><b>Fine-tuning through the rounding</b>: keep training, but let the network feel the rounding on every forward pass, so it finds weights that still work once rounded.</li></ul>
      <p>Only weights are rounded here. Biases and step sizes stay at 32 bits and are counted in the size, which is why this tiny network cannot shrink by the full 32 times.</p>`,
    maths: `<p>With <i>b</i> bits and symmetric levels, Q = 2<sup>b−1</sup> − 1. For a group of weights with step <i>s</i>:</p>
      <p class="eq">s = c · max|w| / Q     (c = clip, 1 means no clipping)</p><p class="eq">ŵ = s · clamp(round(w / s), −Q, Q)</p>
      <p>Inside the range the error is at most s/2. If errors are spread evenly, their mean square is s²/12, so each bit removed makes the error about four times larger.</p>
      <p>At 1 bit this lab uses ŵ = sign(w) · mean|w|, the scale that gives the least squared error.</p>
      <p>Rounding is flat almost everywhere, so its true gradient is 0 and nothing would learn. The <b>straight-through estimator</b> pretends that ∂ŵ/∂w = 1 on the way back. It is a useful fiction, not a true derivative.</p>`,
  },
  code: `
import torch

def quantize(w, bits=4, clip=1.0):               # w: [neurons, inputs], 2 bits or more
    q = 2 ** (bits - 1) - 1
    s = clip * w.abs().amax(dim=1, keepdim=True) / q      # one step per neuron
    return s * torch.clamp(torch.round(w / s), -q, q)

def fake_quant(w, bits):                         # for fine-tuning
    # forward: rounded weights. backward: gradient passes straight through.
    return w + (quantize(w, bits) - w).detach()

out = torch.nn.functional.linear(x, fake_quant(layer.weight, bits=2), layer.bias)`,
  experiments: [
    { id: 'small', text: 'Without fine-tuning, shrink the network to under a quarter of its size and still get every point right.' },
    { id: 'neuron', text: 'Find a bit width where a step per neuron beats a shared step by 20 points or more.' },
    { id: 'rescue', text: 'Rescue a 1-bit or 2-bit network: fine-tune it to 95%.' },
    { id: 'break', text: 'Break it: round until accuracy is below 65%.' },
  ],
  mount({ stage, ui, achieve }) {
    const before = ui.panel(stage, 'Original, 32 bits'), after = ui.panel(stage, 'After rounding');
    const perf = ui.panel(stage, 'Performance', { wide: true });
    const hist = ui.panel(stage, 'Weights and their allowed levels', { wide: true });
    const calc = ui.panel(stage, 'How big is a large model?', { wide: true });

    let g = ui.group('Rounding');
    const bits = ui.select({ key: 'bits', label: 'Bits per weight', options: BITS.map((b) => [b, `${b} bit${b > 1 ? 's' : ''}`]), value: 4, parent: g }, changed);
    const per = ui.select({ key: 'scale', label: 'Step size', options: [['layer', 'Per layer'], ['neuron', 'Per neuron']], value: 'layer', parent: g }, changed);
    const clip = ui.slider({ key: 'clip', label: 'Clip range', min: 0.2, max: 1, step: 0.05, value: 1, format: (v) => `${Math.round(v * 100)}%`, hint: 'Share of the largest weight that the levels reach. Not used at 1 bit.', parent: g }, changed);
    g = ui.group('Fine-tuning');
    const qat = ui.toggle({ label: 'Fine-tune through the rounding', value: false, hint: 'Off puts the original weights back.', parent: g }, (v) => { changed(); if (!v) return; if (pre) { trainer.steps = 0; trainer.play(); } });
    const lr = ui.slider({ key: 'lr', label: 'Learning rate', min: 0.0003, max: 0.1, log: true, value: 0.003, parent: g }, (v) => { if (pre && opt) opt.lr = v; });

    const data = spiral(), x = inputs(data), y = data.map((p) => p.c), orig = new QNet(), net = new QNet();
    let opt = new Optimizer(orig.params, { lr: 0.01 }), pre = null, n = 0, tuned = 0, base = 0, acc = 0, other = 0, trainer;
    const cfg = (over) => ({ bits: +bits.value, perNeuron: per.value === 'neuron', clip: clip.value, ...over });

    const cap = (p) => { const e = ui.el('p', { class: 'note' }); p.append(e); return e; };
    const capA = cap(before), capB = cap(after), square = (w) => Math.min(w, 340);
    const cvA = ui.canvas(before, { label: 'Decision regions of the original network', height: square, draw: (c, w, h) => drawField(c, w, h, orig, data) });
    const cvB = ui.canvas(after, { label: 'Decision regions of the rounded network', height: square, draw: (c, w, h) => drawField(c, w, h, net, data, cfg()) });
    const stats = ui.stats(perf, ['accuracy', 'size', 'of original', 'levels', 'fine-tune steps']);
    const note = cap(perf);
    const bars = ui.canvas(perf, { label: 'Accuracy at each bit width for both kinds of step', height: 190, draw: drawBars });

    const layer = ui.select({ label: 'Show layer', options: [['0', 'First'], ['1', 'Middle'], ['2', 'Last']], value: '1', parent: ui.group('View') }, () => cvH.redraw());
    const capH = cap(hist);
    const cvH = ui.canvas(hist, { label: 'Weights of each neuron, with the levels they are rounded to', height: () => 300, draw: drawWeights });

    g = ui.group('Size calculator');
    const size = ui.slider({ key: 'params', label: 'Parameters', min: 1e8, max: 2e12, log: true, value: 7e10, format: paramText, parent: g }, () => cvC.redraw());
    cap(calc).textContent = 'Arithmetic only: parameters × bits ÷ 8. Large models are usually released at 16 bits. Running a model also needs memory for its activations, attention cache and step sizes.';
    const cvC = ui.canvas(calc, { label: 'Storage for the chosen number of parameters at each bit width', height: 224, draw: drawCalc });

    let sweep = [];
    /** Accuracy of the untouched weights at every bit width, for both scalings. */
    const runSweep = () => { sweep = BITS.slice(1).map((b) => ({ b, layer: accuracy(orig, x, data, { bits: b, perNeuron: false, clip: clip.value }), neuron: accuracy(orig, x, data, { bits: b, perNeuron: true, clip: clip.value }) })); bars.redraw(); };
    function drawBars(c, w, h) {
      const L = 36, T = 24, B = h - 22, cell = (w - L) / Math.max(1, sweep.length), bw = Math.min(30, cell * 0.36), Y = (v) => B - v * (B - T);
      c.textBaseline = 'middle'; c.lineWidth = 1;
      for (const t of [0, 0.5, 1]) { c.strokeStyle = color.get('line'); c.beginPath(); c.moveTo(L, Y(t)); c.lineTo(w, Y(t)); c.stroke(); c.fillStyle = color.get('muted'); c.textAlign = 'right'; c.fillText(pct(t), L - 5, Y(t)); }
      c.textAlign = 'left'; let lx = L;
      for (const [k, name] of [['layer', 'per layer'], ['neuron', 'per neuron']]) { fillFor(c, k); c.fillRect(lx, 5, 10, 10); outline(c, k, lx, 5, 10, 10); c.fillStyle = color.get('ink'); c.fillText(name, lx + 15, 10); lx += 110; }
      sweep.forEach((s, i) => { const m = L + (i + .5) * cell;
        ['layer', 'neuron'].forEach((k, j) => { const x0 = m + (j ? 1 : -bw - 1), y0 = Y(s[k]); fillFor(c, k); c.fillRect(x0, y0, bw, B - y0); outline(c, k, x0, y0, bw, B - y0); });
        const here = s.b === +bits.value; c.fillStyle = color.get(here ? 'ink' : 'muted'); c.textAlign = 'center'; c.fillText(cell > 52 ? `${s.b} bit${s.b > 1 ? 's' : ''}` : s.b, m, h - 10);
        if (here) c.fillRect(m - bw, h - 2, bw * 2, 2); });
    }
    const fillFor = (c, k) => { c.fillStyle = k === 'layer' ? color.get('line') : color.get('ink'); };
    const outline = (c, k, a, b, w, h) => { c.strokeStyle = color.get(k === 'layer' ? 'muted' : 'ink'); c.strokeRect(a + .5, b + .5, Math.max(0, w - 1), Math.max(0, h - 1)); };

    /** Top: histogram. Below: one row per neuron, faint marks are levels, dots are weights before rounding. */
    function drawWeights(c, w, h) {
      const W = net.layers[+layer.value].w, [rows, cols] = W.shape, o = cfg(), Q = o.bits < 32 ? quantize(W.data, W.shape, o) : null;
      const mx = W.data.reduce((m, v) => Math.max(m, Math.abs(v)), 1e-6) * 1.05, L = 8, X = (v) => L + (v / mx + 1) / 2 * (w - 2 * L), H = 96, bins = 61, counts = new Array(bins).fill(0);
      for (const v of W.data) counts[Math.min(bins - 1, Math.floor((v / mx + 1) / 2 * bins))]++;
      const top = Math.max(...counts), bw = (w - 2 * L) / bins;
      counts.forEach((n2, i) => { c.fillStyle = color.get(i < 30 ? 'neg' : i > 30 ? 'pos' : 'muted'); const bh = n2 / top * (H - 8); c.fillRect(L + i * bw, H - bh, Math.max(1, bw - 1), bh); });
      const y0 = H + 12, rh = (h - y0 - 20) / cols;
      for (let j = 0; j < cols; j++) {
        const y = y0 + (j + .5) * rh;
        if (Q && Q.q <= 31) { const s = Q.steps[o.perNeuron ? j : 0]; c.strokeStyle = color.get(Q.q <= 3 ? 'ink' : 'muted'); c.globalAlpha = Q.q > 7 ? 0.35 : 0.8; c.lineWidth = Q.q <= 3 ? 2 : 1; c.beginPath();
          for (let k = -Q.q; k <= Q.q; k++) if (o.bits > 1 || k) { const p = X(k * s); if (p < 0 || p > w) continue; c.moveTo(p, y - Math.min(rh, 40) * .48); c.lineTo(p, y + Math.min(rh, 40) * .48); } c.stroke(); c.globalAlpha = 1; }
        for (let i = 0; i < rows; i++) { const v = W.data[i * cols + j]; c.fillStyle = color.get(v >= 0 ? 'pos' : 'neg'); c.beginPath(); c.arc(X(v), y, Math.min(2.6, Math.max(1.6, rh * .36)), 0, 7); c.fill(); }
      }
      c.fillStyle = color.get('muted'); c.textBaseline = 'middle'; [[-mx, 'left'], [0, 'center'], [mx, 'right']].forEach(([v, a]) => { c.textAlign = a; c.fillText(ui.fmt(v, 2), X(v), h - 7); });
      capH.textContent = `Top: how many weights have each value. Below: one row per neuron, dots are weights, upright marks are the levels they snap to.${!Q ? ' At 32 bits there are no visible levels.' : Q.q > 31 ? ' At 8 bits the marks would touch, so they are not drawn.' : ''}`;
    }
    function drawCalc(c, w, h) {
      const rows = [32, 16, ...BITS.slice(1)], rh = h / rows.length, big = modelBytes(size.value, 32), L = 58, R = 84; c.textBaseline = 'middle';
      rows.forEach((b, i) => { const v = modelBytes(size.value, b), y = i * rh, len = v / big * (w - L - R), here = b === +bits.value;
        c.fillStyle = color.get(here ? 'ink' : 'muted'); c.textAlign = 'left'; c.fillText(`${b} bit${b > 1 ? 's' : ''}`, 0, y + rh / 2);
        c.fillStyle = color.get(here ? 'pos' : 'muted'); c.fillRect(L, y + 4, Math.max(1, len), rh - 8); c.fillStyle = color.get('ink'); c.fillText(bytesText(v), L + len + 7, y + rh / 2); });
    }

    function show() {
      const o = cfg(), full = orig.bytes({ bits: 32 }), mine = net.bytes(o);
      base = accuracy(orig, x, data); acc = accuracy(net, x, data, o);
      capA.textContent = pre ? `${pct(base)} of points right` : `Learning the spiral first: ${pct(base)}`; capB.textContent = `${pct(acc)} of points right`;
      stats.set({ accuracy: pct(acc), size: `${mine} B`, 'of original': pct(mine / full), levels: o.bits === 32 ? 'float' : o.bits === 1 ? '2' : String(2 ** o.bits - 1), 'fine-tune steps': String(tuned) });
      note.textContent = pre ? 'Bars: the original weights rounded at every bit width, without fine-tuning.' : 'The bars appear when the network has learned the spiral. This takes a few seconds.';
      cvB.redraw(); cvH.redraw(); if (!pre) { cvA.redraw(); return; }
      if (!tuned && o.bits < 32) {
        other = accuracy(orig, x, data, { ...o, perNeuron: !o.perNeuron });
        if (mine < full / 4 && acc === 1) achieve('small');
        if (o.perNeuron && acc - other >= 0.2) achieve('neuron');
        if (acc < 0.65) achieve('break');
      }
      if (tuned && o.bits <= 2 && acc >= 0.95) achieve('rescue');
    }
    /** Any rounding control changed: start again from the original weights. */
    function changed() {
      cvC.redraw(); if (!pre) { cvH.redraw(); return; }
      net.load(pre); tuned = 0; opt = new Optimizer(net.params, { lr: lr.value }); runSweep(); show();
    }
    function step() {
      if (!pre) {
        const t = performance.now(); let L; // pretraining is the warm-up, so it may fill the frame
        do { L = bceLogits(orig.f(x), y); L.backward(); opt.step(); n++; } while (n < PRETRAIN && performance.now() - t < 10);
        net.load(orig.save());
        if (n >= PRETRAIN) { pre = orig.save(); changed(); trainer.steps = 0; if (!qat.value) trainer.pause(); }
        return L.item();
      }
      if (!qat.value) qat.set(true, true);
      const L = bceLogits(net.f(x, cfg()), y); L.backward(); opt.step(); tuned++; return L.item();
    }
    trainer = ui.trainer({ step, parent: qat.el.parentElement, stepsPerFrame: 2, maxSteps: 1500, restart: () => { changed(); }, onFrame: () => show() });
    show();
  },
};
