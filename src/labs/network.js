import { Linear, Optimizer, bceLogits, noGrad, rng, tanh, relu, sigmoid, tensor } from '../core/engine.js';
import { color, contrast } from '../core/ui.js';

const ACT = { tanh, relu, sigmoid };

/** Two-class points in [-1, 1]². */
export function makeData(kind, n, noise, seed = 1) {
  const r = rng(seed), out = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2; let x, y;
    if (kind === 'circle') { const a = r() * 6.283, d = c ? r() * 0.4 : 0.62 + r() * 0.33; x = d * Math.cos(a); y = d * Math.sin(a); }
    else if (kind === 'xor') { x = (0.08 + r() * 0.87) * (r() < 0.5 ? 1 : -1); y = (0.08 + r() * 0.87) * (c ? 1 : -1) * Math.sign(x); }
    else if (kind === 'spiral') { const t = 0.08 + (i / n) * 0.87, a = t * 8 + c * Math.PI; x = t * Math.cos(a); y = t * Math.sin(a); }
    else { x = (c ? 0.45 : -0.45) + r.normal() * 0.16; y = (c ? 0.4 : -0.4) + r.normal() * 0.16; }
    out.push({ x: x + r.normal() * noise, y: y + r.normal() * noise, c });
  }
  return out;
}

export class MLP {
  constructor(sizes, act, seed = 1) {
    const r = rng(seed); this.sizes = sizes; this.act = ACT[act];
    this.layers = sizes.slice(1).map((o, i) => new Linear(sizes[i], o, r));
  }
  get params() { return this.layers.flatMap((l) => l.params); }
  /** Raw score; also keeps every layer's output in this.outs so we can draw it. */
  f(x) { this.outs = []; this.layers.forEach((l, i) => { x = l.f(x); if (i < this.layers.length - 1) x = this.act(x); this.outs.push(x); }); return x; }
}

const grids = {};
export const gridInput = (res) => (grids[res] ??= tensor(Float32Array.from({ length: res * res * 2 }, (_, i) => { const k = i >> 1; return i % 2 ? 1 - 2 * (Math.floor(k / res) + .5) / res : -1 + 2 * (k % res + .5) / res; }), [res * res, 2]));

/** Paint a res×res grid of values in -1..1 into a rectangle, smoothly scaled. */
export function paintGrid(g, values, res, x, y, w, h) {
  const c = document.createElement('canvas'); c.width = c.height = res;
  const cg = c.getContext('2d'), im = cg.createImageData(res, res);
  for (let i = 0; i < res * res; i++) { const [a, b, d] = color.divergeRGB(values(i)); im.data.set([a, b, d, 255], i * 4); }
  cg.putImageData(im, 0, 0); g.imageSmoothingEnabled = true; g.drawImage(c, x, y, w, h);
}

export function drawField(g, w, h, net, data, { res = 48 } = {}) {
  const z = noGrad(() => net.f(gridInput(res))).data;
  paintGrid(g, (i) => Math.tanh(z[i] / 2) * 0.62, res, 0, 0, w, h);
  for (const p of data) {
    const x = (p.x + 1) / 2 * w, y = (1 - p.y) / 2 * h;
    g.beginPath(); if (p.c) g.arc(x, y, 4, 0, 7); else g.rect(x - 3.5, y - 3.5, 7, 7); // shape as well as colour
    g.fillStyle = color.get(p.c ? 'pos' : 'neg'); g.fill(); g.strokeStyle = color.get('paper'); g.lineWidth = 1.2; g.stroke();
  }
}

export default {
  id: 'network',
  tagline: 'Each neuron draws one line. Stack them and the lines become curves, islands and spirals.',
  depths: {
    intuition: `<p>The network must colour the square so that circles sit on orange and squares sit on blue. It starts with random weights, so its first guess is nonsense.</p>
      <p>Look at the small pictures inside the network. In the first layer every neuron can only split the square with one straight edge. The next layer adds those splits together, so its neurons show corners and curves. The output adds those up once more.</p>
      <p>Nobody tells a neuron which edge to draw. Each training step nudges every weight a little in the direction that should make the total error smaller.</p>`,
    mechanics: `<p>A layer multiplies its inputs by a weight matrix, adds a bias, then applies an <b>activation</b>. Without the activation, any number of layers would collapse into a single straight line.</p>
      <p>One step here is: run every point forward, measure the error with <b>binary cross-entropy</b>, run backwards to get each weight’s gradient, and let Adam update the weights.</p>
      <p>More neurons give more edges to work with. More layers let edges be reused. The spiral is hard because its shape needs many edges in the right order.</p>`,
    maths: `<p>For layer <i>l</i> with input <i>a</i>:</p><p class="eq">a<sub>l</sub> = φ(a<sub>l−1</sub> W<sub>l</sub> + b<sub>l</sub>)</p>
      <p>The last layer gives a score <i>z</i>, read as a probability p = σ(z) = 1 / (1 + e<sup>−z</sup>). The loss over <i>n</i> points is</p>
      <p class="eq">L = −(1/n) Σ [ y log p + (1 − y) log(1 − p) ]</p><p>and its slope at the output is simply</p><p class="eq">∂L/∂z = (p − y) / n</p>
      <p>so a confident wrong answer pushes hardest.</p>`,
  },
  code: `
import torch, torch.nn as nn

net = nn.Sequential(nn.Linear(2, 5), nn.Tanh(),
                    nn.Linear(5, 5), nn.Tanh(),
                    nn.Linear(5, 1))
opt = torch.optim.Adam(net.parameters(), lr=0.03)

for step in range(2000):
    # x: [200, 2], y: [200] of 0. or 1.
    loss = nn.functional.binary_cross_entropy_with_logits(net(x).squeeze(), y)
    opt.zero_grad()
    loss.backward()
    opt.step()`,
  experiments: [
    { id: 'circle', text: 'Reach 98% accuracy on the circle with a single hidden layer.' },
    { id: 'minimal', text: 'Solve XOR (98%) with only 3 neurons in one hidden layer. If it gets stuck, press Restart.' },
    { id: 'spiral', text: 'Reach 95% on the spiral.' },
    { id: 'diverge', text: 'Break it: push the learning rate until the loss climbs above 2.' },
  ],
  mount({ stage, ui, achieve }) {
    const field = ui.panel(stage, 'What the network believes', { note: 'Orange: circles. Blue: squares. Pale: unsure.' });
    const wires = ui.panel(stage, 'Inside the network', { note: 'Each tile is the square as one neuron sees it. Thick line: large weight. Orange: positive.' });
    const perf = ui.panel(stage, 'Performance', { wide: true });

    let g = ui.group('Data');
    const kind = ui.select({ key: 'data', label: 'Pattern', options: [['circle', 'Circle'], ['xor', 'XOR'], ['blobs', 'Blobs'], ['spiral', 'Spiral']], value: 'circle', parent: g }, () => reset(true));
    const noise = ui.slider({ key: 'noise', label: 'Noise', min: 0, max: 0.3, step: 0.01, value: 0.03, parent: g }, () => reset(true));
    g = ui.group('Network');
    const depth = ui.slider({ key: 'layers', label: 'Hidden layers', min: 1, max: 3, step: 1, value: 2, parent: g }, () => reset());
    const width = ui.slider({ key: 'width', label: 'Neurons per layer', min: 1, max: 8, step: 1, value: 5, parent: g }, () => reset());
    const act = ui.select({ key: 'act', label: 'Activation', options: ['tanh', 'relu', 'sigmoid'], value: 'tanh', parent: g }, () => reset());
    g = ui.group('Training');
    const lr = ui.slider({ key: 'lr', label: 'Learning rate', min: 0.0005, max: 3, log: true, value: 0.03, parent: g }, (v) => { opt.lr = v; });

    let data, x, y, net, opt, loss, acc, seed = 2;
    const fieldCv = ui.canvas(field, { label: 'Decision regions with training points', height: (w) => Math.min(w, 420), draw: (c, w, h) => drawField(c, w, h, net, data) });
    const netCv = ui.canvas(wires, { label: 'Network diagram with each neuron’s response', height: (w) => Math.min(w, 420), draw: drawNet });
    const stats = ui.stats(perf, ['loss', 'accuracy', 'weights and biases']);
    const chart = ui.chart(perf, { label: 'Loss and accuracy over training', series: [{ name: 'loss', color: 'ink' }, { name: 'accuracy', color: 'good' }], min: 0 });

    function reset(newData) {
      if (newData || !data) { data = makeData(kind.value, 200, noise.value); x = tensor(data.flatMap((p) => [p.x, p.y]), [data.length, 2]); y = data.map((p) => p.c); }
      net = new MLP([2, ...Array(depth.value).fill(width.value), 1], act.value, seed);
      opt = new Optimizer(net.params, { lr: lr.value });
      stats.set({ 'weights and biases': String(net.params.reduce((n, p) => n + p.size, 0)) }); chart.clear(); fieldCv.redraw(); netCv.redraw();
    }
    function step() {
      const z = net.f(x), L = bceLogits(z, y); loss = L.item();
      acc = y.reduce((n, c, i) => n + ((z.data[i] > 0) === !!c), 0) / y.length;
      L.backward(); opt.step(); chart.push({ loss, accuracy: acc }); return loss;
    }
    function drawNet(c, w, h) {
      const res = 20; noGrad(() => net.f(gridInput(res)));
      const cols = net.sizes, s = Math.min(w / (cols.length * 1.75), h / (Math.max(...cols) * 1.2), 54);
      const X = (l) => (cols.length === 1 ? 0 : l * (w - s - 2) / (cols.length - 1)) + 1, Y = (l, i) => h / 2 + (i - (cols[l] - 1) / 2) * s * 1.18 - s / 2;
      net.layers.forEach((L, l) => { const [a, b] = L.w.shape; for (let i = 0; i < a; i++) for (let j = 0; j < b; j++) {
        const v = L.w.data[i * b + j], x0 = X(l) + s, y0 = Y(l, i) + s / 2, x1 = X(l + 1), y1 = Y(l + 1, j) + s / 2, m = (x0 + x1) / 2;
        c.strokeStyle = color.get(v >= 0 ? 'pos' : 'neg'); c.globalAlpha = Math.min(1, 0.12 + Math.abs(v) / 3); c.lineWidth = Math.min(6, 0.4 + Math.abs(v) * 1.3);
        c.beginPath(); c.moveTo(x0, y0); c.bezierCurveTo(m, y0, m, y1, x1, y1); c.stroke(); } });
      c.globalAlpha = 1;
      cols.forEach((n, l) => { for (let i = 0; i < n; i++) {
        const d = l ? net.outs[l - 1].data : gridInput(res).data;
        paintGrid(c, (k) => Math.tanh(d[k * n + i]) * 0.9, res, X(l), Y(l, i), s, s);
        c.strokeStyle = color.get('ink'); c.lineWidth = 1; c.strokeRect(X(l) + .5, Y(l, i) + .5, s - 1, s - 1);
        if (!l) { c.fillStyle = contrast(color.divergeRGB(0)); c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText(i ? 'y' : 'x', X(l) + s / 2, Y(l, i) + s / 2); }
      } });
    }

    reset();
    ui.trainer({ step, parent: g, stepsPerFrame: 2, restart: () => { seed++; reset(); }, onFrame() {
      fieldCv.redraw(); netCv.redraw(); stats.set({ loss, accuracy: `${+(acc * 100).toFixed(1)}%` });
      if (kind.value === 'circle' && depth.value === 1 && acc >= 0.98) achieve('circle');
      if (kind.value === 'xor' && depth.value === 1 && width.value <= 3 && acc >= 0.98) achieve('minimal');
      if (kind.value === 'spiral' && acc >= 0.95) achieve('spiral');
      if (loss > 2) achieve('diverge');
    } });
  },
};
