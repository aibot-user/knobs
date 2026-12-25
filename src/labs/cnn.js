import { Conv, Linear, Optimizer, crossEntropy, maxPool, noGrad, relu, reshape, rng, softmax, tensor } from '../core/engine.js';
import { color, fmt } from '../core/ui.js';
import { digitBatch, digitStrokes, fitStrokes, paintImage, renderStrokes } from '../core/glyphs.js';

export const N = 16;
const BATCH = 16, HELD = 200, TILE = 4;

export class CNN {
  constructor(filters, seed = 1) {
    const r = rng(seed); this.k = filters;
    this.c1 = new Conv(1, filters, 3, r, 1); this.c2 = new Conv(filters, 2 * filters, 3, r, 1); this.out = new Linear(2 * filters * 16, 10, r);
  }
  get params() { return [...this.c1.params, ...this.c2.params, ...this.out.params]; }
  /** x: count·N·N greys → logits [count, 10]. Keeps both sets of feature maps to draw. */
  f(x, count) {
    this.m1 = relu(this.c1.f(tensor(x, [count, 1, N, N])));
    this.m2 = relu(this.c2.f(maxPool(this.m1)));
    return this.out.f(reshape(maxPool(this.m2), [count, -1]));
  }
  probs(x, count = 1) { return noGrad(() => softmax(this.f(x, count))).data; }
}
export const best = (p, i = 0) => { let b = 0; for (let j = 1; j < 10; j++) if (p[i * 10 + j] > p[i * 10 + b]) b = j; return b; };
/** Strokes from any canvas → the network's input, centred and scaled like the training digits. */
export const prepare = (strokes) => renderStrokes(fitStrokes(strokes, .74), N, .1);
/** Cover one patch at a time and record how much the chosen class loses. Returns N×N values in -1..1. */
export function occlusion(net, x, cls, p0) {
  const at = []; for (let r = 0; r <= N - TILE; r += 2) for (let c = 0; c <= N - TILE; c += 2) at.push([r, c]);
  const batch = new Float32Array(at.length * N * N);
  at.forEach(([r, c], i) => { batch.set(x, i * N * N); for (let a = 0; a < TILE; a++) batch.fill(0, i * N * N + (r + a) * N + c, i * N * N + (r + a) * N + c + TILE); });
  const p = net.probs(batch, at.length), sum = new Float32Array(N * N), n = new Float32Array(N * N);
  at.forEach(([r, c], i) => { for (let a = 0; a < TILE; a++) for (let b = 0; b < TILE; b++) { const q = (r + a) * N + c + b; sum[q] += p0 - p[i * 10 + cls]; n[q]++; } });
  return sum.map((v, i) => v / (n[i] || 1));
}

export default {
  id: 'cnn',
  tagline: 'It starts out knowing nothing about digits. Watch it learn to read, then try to fool it.',
  depths: {
    intuition: `<p>Each small coloured square is a kernel, the same kind of nine numbers you slid over a picture in the last lab. They start random. Training turns them into whatever helps tell digits apart: often edges at different angles.</p>
      <p>The first layer’s pictures show where each kernel found its pattern. The second layer looks at all of those pictures together, not at your drawing, so it can respond to combinations such as corners and curve ends. The last step weighs all of that up and votes for a digit.</p>
      <p>The digits here are <b>synthetic</b>: pen strokes bent and slanted at random by the page. The network has never seen real handwriting, including yours, so if you write a digit in a style it was not shown, it can be confidently wrong.</p>`,
    mechanics: `<p>The path is: 16×16 image → 3×3 convolution → ReLU → max pool (8×8) → 3×3 convolution → ReLU → max pool (4×4) → one fully connected layer → 10 scores. The second layer has twice as many filters as the first.</p>
      <p>Every step uses 16 freshly generated digits, so no training image is seen twice. <b>Held-out accuracy</b> is measured on 200 fixed digits that are never trained on. A few are re-checked after each step, so the figure lags slightly.</p>
      <p>Your drawing is centred and scaled first, just like the training digits. <b>What mattered</b> covers part of the drawing, asks again, and records how far the winning probability fell. Orange parts supported the answer. Blue parts argued against it.</p>
      <p>There is no “none of these” option. Whatever you draw, the ten probabilities add up to 100%.</p>`,
    maths: `<p>A filter <i>o</i> in a convolution layer adds up over input channels <i>c</i>:</p><p class="eq">Y<sub>o</sub> = ReLU( b<sub>o</sub> + Σ<sub>c</sub> K<sub>o,c</sub> ⋆ X<sub>c</sub> )</p>
      <p>With F filters in the first layer the weights and biases number</p><p class="eq">(9 + 1)·F + (9F + 1)·2F + (32F + 1)·10</p>
      <p>Scores z become probabilities by softmax, and the loss is the surprise at the right label y:</p><p class="eq">p<sub>j</sub> = e<sup>z<sub>j</sub></sup> / Σ<sub>k</sub> e<sup>z<sub>k</sub></sup>,  L = −log p<sub>y</sub></p>
      <p>Guessing evenly gives L = log 10 ≈ 2.3, so an untrained network starts close to that.</p>`,
  },
  code: `
import torch, torch.nn as nn

F = 4
net = nn.Sequential(
    nn.Conv2d(1, F, 3, padding=1),     nn.ReLU(), nn.MaxPool2d(2),   # 16 -> 8
    nn.Conv2d(F, 2 * F, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   #  8 -> 4
    nn.Flatten(), nn.Linear(2 * F * 4 * 4, 10))
opt = torch.optim.Adam(net.parameters(), lr=0.003)

for images, labels in loader:          # images: 16, 1, 16, 16
    loss = nn.functional.cross_entropy(net(images), labels)
    opt.zero_grad()
    loss.backward()
    opt.step()`,
  experiments: [
    { id: 'read', text: 'Draw a digit, say what you meant, and have it recognised with at least 90% confidence.' },
    { id: 'fool', text: 'Fool it: once held-out accuracy passes 80%, draw something, say what you meant, and get a wrong answer with over 80% confidence.' },
    { id: 'one', text: 'Reach 85% held-out accuracy with a single first-layer filter.' },
    { id: 'break', text: 'Break it: raise the learning rate until accuracy is still under 25% after 150 steps.' },
  ],
  mount({ stage, ui, achieve }) {
    const pDraw = ui.panel(stage, 'Draw a digit', { note: 'Use a finger or mouse. It answers as you draw.' });
    const pBars = ui.panel(stage, 'What it thinks', { note: 'Probability of each digit.' });
    const pWhy = ui.panel(stage, 'What mattered', { note: 'Your drawing as the network gets it. Orange: hiding this part lowers its confidence. Blue: raises it.' });
    const pConf = ui.panel(stage, 'Where it goes wrong', { note: 'Held-out digits. Rows: the true digit. Columns: its answer. Mistakes are off the diagonal.' });
    const pIn = ui.panel(stage, 'Inside, looking at your drawing', { wide: true, note: 'One column per first-layer filter. Below each kernel is where it fired. Every second-layer map combines all the layer 1 maps, not only the one above it. Each square is shaded to its own strongest value.' });
    const perf = ui.panel(stage, 'Performance', { wide: true });

    let g = ui.group('Your drawing');
    const meant = ui.select({ label: 'I meant to draw', options: [['', 'Not said'], ...'0123456789', ['x', 'Not a digit']], parent: g }, () => { guessed = false; });
    g = ui.group('Network');
    const filters = ui.slider({ key: 'filters', label: 'First-layer filters', min: 1, max: 8, step: 1, value: 4, parent: g }, () => reset());
    g = ui.group('Training');
    const lr = ui.slider({ key: 'lr', label: 'Learning rate', min: .0003, max: 1, log: true, value: .003, parent: g }, (v) => { opt.lr = v; });

    const held = digitBatch(HELD, rng(12345), N), ex = rng(8);
    let r, net, opt, seed = 1, loss, answers, cursor, seen, strokes, mine, input, probs, why, dirty = true, whyAge = 1e9, guessed = true, drawing = false, still = 0;
    let acc = 0;

    const pad = ui.canvas(pDraw, { label: 'Drawing area', height: (w) => Math.min(w, 300), draw(c, w, h) {
      const s = Math.min(w, h), ox = (w - s) / 2; c.strokeStyle = color.get('line'); c.lineWidth = 1; c.strokeRect(ox + .5, .5, s - 1, s - 1);
      c.strokeStyle = c.fillStyle = color.get('ink'); c.lineWidth = s * .075; c.lineCap = c.lineJoin = 'round';
      for (const st of strokes) { c.beginPath(); st.forEach(([x, y]) => c.lineTo(ox + x * s, y * s)); if (st.length === 1) c.lineTo(ox + st[0][0] * s + .1, st[0][1] * s); c.stroke(); }
    }, onPointer(e) {
      const s = Math.min(pad.w, pad.h), p = [(e.x - (pad.w - s) / 2) / s, e.y / s].map((v) => Math.max(0, Math.min(1, v)));
      if (e.type === 'down') { if (!mine) { strokes = []; own(); } drawing = true; strokes.push([p]); }
      else if (e.type === 'move' && e.down && strokes.length) { const st = strokes.at(-1), q = st.at(-1); if (Math.hypot(q[0] - p[0], q[1] - p[1]) > .01) st.push(p); } else { if (e.type === 'up') drawing = false; return; }
      changed();
    } });
    pad.el.parentElement.append(ui.el('div', { style: 'height:10px' }));
    ui.buttons([{ label: 'Clear', onClick() { strokes = []; guessed = true; own(); changed(); } }, { label: 'Show an example', onClick: example }], pDraw);
    const bars = ui.canvas(pBars, { label: 'Probability for each digit', height: 300, draw(c, w, h) {
      const s = h / 10, top = strokes.length ? best(probs) : -1; c.textBaseline = 'middle';
      for (let i = 0; i < 10; i++) {
        const y = i * s, p = strokes.length ? probs[i] : 0; c.font = `${i === top ? 700 : 400} 15px ui-monospace, Menlo, monospace`;
        c.fillStyle = color.get('ink'); c.textAlign = 'left'; c.fillText(i, 2, y + s / 2);
        c.fillStyle = color.get('line'); c.fillRect(22, y + 5, w - 74, s - 10); c.fillStyle = color.get(i === top ? 'pos' : 'muted'); c.fillRect(22, y + 5, (w - 74) * p, s - 10);
        c.fillStyle = color.get('ink'); c.textAlign = 'right'; c.fillText(`${Math.round(p * 100)}%`, w, y + s / 2);
      }
    } });
    const whyCv = ui.canvas(pWhy, { label: 'Parts of the drawing that support or oppose the answer', height: (w) => Math.min(w, 280), draw(c, w, h) {
      const s = Math.min(w, h), ox = (w - s) / 2, m = Math.max(.02, ...why.map(Math.abs));
      paintImage(c, (i) => why[i] / m * .75, N, N, ox, 0, s, s, 'diverge');
      const q = s / N; c.fillStyle = color.get('ink'); for (let i = 0; i < N * N; i++) if (input[i] > .05) { const k = q * Math.sqrt(input[i]) * .62; c.fillRect(ox + (i % N + .5) * q - k / 2, (Math.floor(i / N) + .5) * q - k / 2, k, k); }
    } });
    const conf = ui.heatmap(pConf, { label: 'Confusion matrix', rows: 10, cols: 10, mode: 'seq', rowLabels: [...'0123456789'], colLabels: [...'0123456789'], height: 280, values: true });
    const inside = ui.canvas(pIn, { label: 'Kernels and feature maps', height: (w) => (w < 480 ? 300 : 400), draw(c, w, h) {
      const F = net.k, rows = ['kernel', 'layer 1', 'layer 2', 'layer 2'], lab = 58, s = Math.min((w - lab) / F, h / 4) - 5, gap = Math.min(s + 90, (w - lab) / F), rh = h / 4;
      const m1 = net.m1.data, m2 = net.m2.data, k = net.c1.w.data;
      rows.forEach((t, j) => {
        c.fillStyle = color.get('muted'); c.textAlign = 'left'; c.textBaseline = 'middle'; c.fillText(t, 0, j * rh + s / 2);
        for (let f = 0; f < F; f++) {
          const x = lab + f * gap, y = j * rh; let mx = 1e-6;
          const [d, off, n] = j === 0 ? [k, f * 9, 3] : j === 1 ? [m1, f * N * N, N] : [m2, (f + (j - 2) * F) * 64, 8];
          for (let i = 0; i < n * n; i++) mx = Math.max(mx, Math.abs(d[off + i]));
          paintImage(c, (i) => d[off + i] / mx, n, n, x, y, s, s, 'diverge'); c.strokeStyle = color.get('line'); c.lineWidth = 1; c.strokeRect(x + .5, y + .5, s - 1, s - 1);
        }
      });
    } });
    const stats = ui.stats(perf, ['loss', 'held-out accuracy', 'weights']);
    const chart = ui.chart(perf, { label: 'Training loss and held-out accuracy', series: [{ name: 'loss', color: 'ink' }, { name: 'accuracy', color: 'good' }], min: 0 });

    function example() { const d = ex.int(10); strokes = fitStrokes(digitStrokes(d, ex, .7), .74); mine = false; guessed = true; meant.set(String(d), true); changed(); }
    /** The learner starts a drawing: forget what the page said the example was. */
    function own() { mine = true; if (guessed) meant.set('', true); }
    function changed() { input = prepare(strokes); dirty = true; whyAge = 1e9; still = 0; }
    function judge() {
      if (!mine || !strokes.length || meant.value === '') return;
      const b = best(probs); if (String(b) === meant.value && probs[b] >= .9) achieve('read'); if (String(b) !== meant.value && probs[b] > .8 && acc >= .8) achieve('fool');
    }
    function look() {
      const p = net.probs(input); if (whyAge > 350) { why = strokes.length ? occlusion(net, input, best(p), p[best(p)]) : new Float32Array(N * N); whyAge = 0; probs = net.probs(input); } else probs = p;
      dirty = false; [pad, bars, whyCv, inside].forEach((c) => c.redraw());
    }
    function tally() {
      const m = new Float32Array(100); let ok = 0, n = 0; answers.forEach((a, i) => { if (a >= 0) { m[held.y[i] * 10 + a]++; n++; ok += a === held.y[i]; } });
      acc = n ? ok / n : 0; conf.set(m); stats.set({ loss, 'held-out accuracy': n ? `${Math.round(acc * 100)}%` : '–' });
    }
    function check(count) { const w = N * N; if (cursor + count > HELD) cursor = 0; const p = net.probs(held.x.slice(cursor * w, (cursor + count) * w), count); for (let i = 0; i < count; i++) answers[cursor + i] = best(p, i); cursor = (cursor + count) % HELD; }
    function reset() {
      r = rng(seed * 77); net = new CNN(filters.value, seed); opt = new Optimizer(net.params, { lr: lr.value }); seen = 0; loss = undefined; answers = Array(HELD).fill(-1); cursor = 0; chart.clear();
      stats.set({ weights: String(net.params.reduce((n, p) => n + p.size, 0)) }); tally(); dirty = true; whyAge = 1e9;
    }
    const step = () => {
      const b = digitBatch(BATCH, r, N), L = crossEntropy(net.f(b.x, BATCH), b.y); loss = L.item(); L.backward(); opt.step(); seen++;
      check(10); return loss;
    };
    example(); reset();
    ui.trainer({ step, parent: g, stepsPerFrame: 1, maxSteps: 3000, restart() { seed++; reset(); }, onFrame() {
      tally(); if (loss !== undefined) chart.push({ loss, accuracy: acc }); dirty = true;
      if (seen >= 60 && net.k === 1 && acc >= .85) achieve('one');
      if (seen >= 150 && acc < .25 && lr.value > .003) achieve('break');
    } });
    ui.frames((dt) => { whyAge += dt; if (dirty) look(); still = drawing ? 0 : still + dt; if (still > 900) judge(); }); // wait for the last stroke
  },
};
