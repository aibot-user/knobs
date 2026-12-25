import { Linear, Optimizer, add, bceLogits, matmul, mul, noGrad, randn, rng, tanh, tensor, zeros } from '../core/engine.js';
import { color } from '../core/ui.js';

export const HIDDEN = 24, PRETRAIN = 600;
const wave = (x, y) => y - 0.45 * Math.sin(4 * x);
/** Which side of each boundary a point is on. Task A is `wave`; the others are candidates for task B. */
export const TASKS = {
  wave,
  shift: (x, y) => y - 0.45 * Math.sin(4 * x + 2),
  turn: (x, y) => x - 0.45 * Math.sin(4 * y),
  ring: (x, y) => 0.6 - Math.hypot(x, y),
};
export function makeTask(name, n, seed) {
  const r = rng(seed), out = [];
  while (out.length < n) { const x = r() * 2 - 1, y = r() * 2 - 1, m = TASKS[name](x, y); if (Math.abs(m) > 0.05) out.push({ x, y, c: m > 0 ? 1 : 0 }); }
  return out;
}
export const inputs = (d) => tensor(Float32Array.from(d.flatMap((p) => [p.x, p.y])), [d.length, 2]);

/** 2 → 24 → 24 → 1, with an optional low-rank update beside the first two weight matrices. */
export class AdaptNet {
  constructor(seed = 3) {
    const r = rng(seed);
    this.layers = [new Linear(2, HIDDEN, r, { gain: 2 }), new Linear(HIDDEN, HIDDEN, r), new Linear(HIDDEN, 1, r)];
    this.lora = null; this.scale = 1; this.on = true;
  }
  get base() { return this.layers.flatMap((l) => l.params); }
  save() { return this.base.map((p) => p.data.slice()); }
  load(w) { this.base.forEach((p, i) => { p.data.set(w[i]); p.grad = null; }); }
  /** Choose what may learn. Returns the trainable parameters; everything else is frozen. */
  prepare(method, rank = 2, seed = 9) {
    this.lora = null; this.on = true;
    const r = rng(seed);
    if (method === 'lora') this.lora = this.layers.slice(0, 2).map((l) => ({ A: randn([l.w.shape[0], rank], r, 1 / Math.sqrt(rank), true), B: zeros([rank, HIDDEN], true) }));
    const train = method === 'lora' ? this.lora.flatMap((l) => [l.A, l.B]) : method === 'head' ? this.layers[2].params : this.base;
    this.base.forEach((p) => { p.requiresGrad = train.includes(p); });
    return train;
  }
  f(x) {
    this.layers.forEach((l, i) => {
      let y = l.f(x); const a = this.on && this.lora?.[i];
      if (a) y = add(y, mul(matmul(matmul(x, a.A), a.B), this.scale));
      x = i < 2 ? tanh(y) : y;
    });
    return x;
  }
}
export const count = (ps) => ps.reduce((n, p) => n + p.size, 0);
export const accuracy = (net, d, x = inputs(d)) => { const z = noGrad(() => net.f(x)).data; return d.reduce((n, p, i) => n + ((z[i] > 0) === !!p.c), 0) / d.length; };
/** One training step; returns the loss. */
export function trainStep(net, opt, x, y) { const L = bceLogits(net.f(x), y); L.backward(); opt.step(); return L.item(); }

const RES = 44;
const grid = tensor(Float32Array.from({ length: RES * RES * 2 }, (_, i) => { const k = i >> 1; return i % 2 ? 1 - 2 * (Math.floor(k / RES) + .5) / RES : -1 + 2 * (k % RES + .5) / RES; }), [RES * RES, 2]);
function drawField(g, w, h, net, data) {
  const z = noGrad(() => net.f(grid)).data, c = document.createElement('canvas'); c.width = c.height = RES;
  const cg = c.getContext('2d'), im = cg.createImageData(RES, RES);
  for (let i = 0; i < RES * RES; i++) im.data.set([...color.divergeRGB(Math.tanh(z[i] / 2) * 0.62), 255], i * 4);
  cg.putImageData(im, 0, 0); g.imageSmoothingEnabled = true; g.drawImage(c, 0, 0, w, h);
  data.forEach((p) => {
    const x = (p.x + 1) / 2 * w, y = (1 - p.y) / 2 * h;
    g.beginPath(); if (p.c) g.arc(x, y, 3.6, 0, 7); else g.rect(x - 3.2, y - 3.2, 6.4, 6.4);
    g.fillStyle = color.get(p.c ? 'pos' : 'neg'); g.fill(); g.strokeStyle = color.get('paper'); g.lineWidth = 1; g.stroke();
  });
}
const pct = (v) => `${Math.floor(v * 100 + 1e-6)}%`; // round down, so 100% means all of them
const NAMES = { full: 'Everything', head: 'Last layer', lora: 'LoRA' };

export default {
  id: 'lora',
  tagline: 'A trained network must learn a second task. Retrain all of it, or clip on a small, removable part?',
  depths: {
    intuition: `<p>First the network learns <b>task A</b>: which side of a wave is a point on? Then we ask for <b>task B</b>, a different boundary on the same square.</p>
      <p>Retraining <b>everything</b> works, but it writes over the old weights, so task A is gone. Training only the <b>last layer</b> is cheap, but it can only re-mix features that were made for task A.</p>
      <p><b>LoRA</b> freezes the original network and trains a thin add-on beside it. Task A still fails while the add-on is plugged in, because the two tasks give the same point different answers. Unplug it and the original network is back, bit for bit.</p>`,
    mechanics: `<p>Each frozen weight matrix <i>W</i> gets two thin matrices, <i>A</i> and <i>B</i>. Their product has the same shape as <i>W</i> and is added to it. A 24 × 24 matrix has 576 numbers; at rank 2 the pair needs only 96.</p>
      <p><i>A</i> starts random and <i>B</i> starts at zero, so the update starts at zero and training begins from exactly the pretrained behaviour.</p>
      <p>Look at the update’s heatmap. At rank 1 every row is a multiple of one pattern, which shows as stripes. A higher rank allows more independent patterns.</p>
      <p>Here LoRA sits on both hidden layers and the last layer stays frozen. This network is tiny, so the saving is modest. For a 4096 × 4096 matrix at rank 8, the pair is 65,536 numbers against 16.8 million: 0.4%.</p>`,
    maths: `<p>With inputs as rows, as in this site’s engine:</p><p class="eq">y = x W + (α / r) · x A B + b</p>
      <p class="eq">W: n × m (frozen)   A: n × r   B: r × m</p>
      <p>The update ΔW = (α/r) A B, with rows and columns laid out like W, has rank at most <i>r</i>. Trainable numbers per matrix fall from <i>nm</i> to</p><p class="eq">r (n + m)</p>
      <p>The original paper (Hu et al., 2021, “LoRA: Low-Rank Adaptation of Large Language Models”) treats inputs as columns and so writes W + BA. It is the same idea with the letters swapped.</p>
      <p>Dividing by <i>r</i> helps keep the update’s size roughly steady when you change rank. α scales it, and with Adam it acts much like a learning rate for the add-on.</p>
      <p>To deploy, either keep A and B separate, so adapters can be swapped, or add ΔW into W once, so running costs nothing extra.</p>`,
  },
  code: `
import torch, torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=2, alpha=8):
        super().__init__()
        self.base = base.requires_grad_(False)          # frozen W and b
        self.A = nn.Parameter(torch.randn(base.in_features, r) / r**0.5)
        self.B = nn.Parameter(torch.zeros(r, base.out_features))
        self.scale, self.on = alpha / r, True

    def forward(self, x):
        y = self.base(x)
        return y + self.scale * (x @ self.A @ self.B) if self.on else y

net.requires_grad_(False)
net[0], net[2] = LoRALinear(net[0]), LoRALinear(net[2])
opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=0.01)`,
  experiments: [
    { id: 'forget', text: 'Train everything until task B passes 95% and watch task A fall below 75%.' },
    { id: 'cheap', text: 'Pass 95% on task B with LoRA while training under 15% as many numbers as the network has.' },
    { id: 'unplug', text: 'After LoRA passes 90% on task B, unplug the adapter and get task A back exactly.' },
    { id: 'break', text: 'Break it: find a method that is still under 92% on the ring after 600 steps.' },
  ],
  mount({ stage, ui, achieve }) {
    const pa = ui.panel(stage, 'Task A: the old job'), pb = ui.panel(stage, 'Task B: the new job');
    const perf = ui.panel(stage, 'Performance', { wide: true });
    const mats = ui.panel(stage, 'Inside the second layer', { wide: true, note: 'Orange adds, blue subtracts. The three squares share one colour scale. With LoRA, the thin strips on the update are A (left) and B (top), each on its own scale.' });
    const table = ui.panel(stage, 'Your runs', { wide: true, note: 'The latest result for each method on the current task B.' });

    let g = ui.group('New task');
    const task = ui.select({ key: 'task', label: 'Task B', options: [['shift', 'Shifted'], ['turn', 'Turned'], ['ring', 'Ring']], value: 'turn', parent: g }, () => { runs = {}; paintRuns(); adapt(true); });
    g = ui.group('What may learn');
    const method = ui.select({ key: 'method', label: 'Train', options: [['full', 'Everything'], ['head', 'Last layer'], ['lora', 'LoRA']], value: 'lora', parent: g }, () => adapt(true));
    const rank = ui.slider({ key: 'rank', label: 'Rank r', min: 1, max: 8, step: 1, value: 2, parent: g }, () => method.value === 'lora' && adapt(true));
    const alpha = ui.slider({ key: 'alpha', label: 'Strength α', min: 1, max: 64, log: true, value: 8, format: (v) => v.toFixed(v < 10 ? 1 : 0), hint: 'Rank and strength apply to LoRA only.', parent: g }, () => method.value === 'lora' && adapt(true));
    const plug = ui.toggle({ label: 'Adapter plugged in', value: true, parent: g }, (v) => {
      if (!net.lora) { plug.set(true, true); note.textContent = 'Only LoRA has an adapter to unplug.'; return; }
      if (!v) trainer.pause(); // a switched-off adapter gets no gradient
      net.on = v; measure(); redraw();
      if (!v && bestB >= 0.9 && net.save().every((w, i) => w.every((n, j) => n === pre[i][j])) && accA === preA) achieve('unplug');
    });
    g = ui.group('Training');
    const lr = ui.slider({ key: 'lr', label: 'Learning rate', min: 0.0005, max: 0.3, log: true, value: 0.01, parent: g }, (v) => { opt.lr = v; });

    const A = makeTask('wave', 240, 1), At = makeTask('wave', 500, 2), xA = inputs(A), yA = A.map((p) => p.c), xAt = inputs(At);
    let net = new AdaptNet(), opt = new Optimizer(net.prepare('full'), { lr: 0.01 }), pre = null, preA = 0;
    let B, Bt, xB, yB, xBt, accA = 0, accB = 0, bestB = 0, loss, n = 0, runs = {}, trainable = 0, trainer;
    const total = count(net.base);

    const cap = (p) => { const e = ui.el('p', { class: 'note' }); p.append(e); return e; };
    const capA = cap(pa), capB = cap(pb), square = (w) => Math.min(w, 340);
    const cvA = ui.canvas(pa, { label: 'Network output over the square, with task A points', height: square, draw: (c, w, h) => drawField(c, w, h, net, A) });
    const cvB = ui.canvas(pb, { label: 'Network output over the square, with task B points', height: square, draw: (c, w, h) => drawField(c, w, h, net, B) });
    const stats = ui.stats(perf, ['phase', 'numbers trained', 'share of network', 'task A', 'task B']);
    const note = cap(perf);
    const chart = ui.chart(perf, { label: 'Accuracy on both tasks while adapting', series: [{ name: 'task A', color: 'neg' }, { name: 'task B', color: 'pos' }], min: 0, max: 1 });

    const trio = ui.el('div', { style: 'display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,190px),1fr));gap:14px' }); mats.append(trio);
    const titles = {};
    const tile = (key, label) => { const d = ui.el('div'); titles[key] = ui.el('p', { class: 'note' }); d.append(titles[key]); trio.append(d);
      return ui.canvas(d, { label, height: (w) => Math.min(w, 260), draw: (c, w, h) => drawMatrix(c, w, h, key) }); };
    const cvM = [tile('old', 'Original weights'), tile('upd', 'Change to the weights'), tile('sum', 'Weights in use')];
    let M = null;
    /** Weight matrix 24×24; for LoRA the update also shows its two thin factors along the edges. */
    function drawMatrix(c, w, h, key) {
      if (!M) return;
      const thin = key === 'upd' && net.lora, r = thin ? net.lora[1].A.shape[1] : 0, s = Math.min(w, h), t = thin ? Math.min(9, s * 0.03) : 0;
      const off = thin ? r * t + 7 : 0, cell = (s - off) / HIDDEN;
      const put = (v, x, y, a, b) => { c.fillStyle = color.diverge(v); c.fillRect(x, y, a + .4, b + .4); };
      for (let i = 0; i < HIDDEN; i++) for (let j = 0; j < HIDDEN; j++) put(M[key][i * HIDDEN + j] / M.max, off + j * cell, off + i * cell, cell, cell);
      const frame = (x, y, a, b) => { c.strokeStyle = color.get('muted'); c.lineWidth = 1; c.strokeRect(x + .5, y + .5, a - 1, b - 1); };
      frame(off, off, cell * HIDDEN, cell * HIDDEN);
      if (!thin) return;
      const { A: a, B: b } = net.lora[1], ma = Math.max(...a.data.map(Math.abs)), mb = Math.max(1e-6, ...b.data.map(Math.abs));
      for (let i = 0; i < HIDDEN; i++) for (let k = 0; k < r; k++) { put(a.data[i * r + k] / ma, k * t, off + i * cell, t, cell); put(b.data[k * HIDDEN + i] / mb, off + i * cell, k * t, cell, t); }
      frame(0, off, r * t, cell * HIDDEN); frame(off, 0, cell * HIDDEN, r * t);
    }
    function matrices() {
      const now = net.layers[1].w.data, old = pre ? pre[2] : now, a = net.on && net.lora?.[1];
      const ab = a ? noGrad(() => mul(matmul(a.A, a.B), net.scale)).data : null;
      const upd = Float32Array.from(old, (v, i) => now[i] - v + (ab ? ab[i] : 0)), sum = Float32Array.from(old, (v, i) => v + upd[i]);
      M = { old, upd, sum, max: Math.max(1e-6, ...old.map(Math.abs), ...upd.map(Math.abs)) * 0.7 };
      titles.old.textContent = net.lora ? 'Original W, frozen' : 'Original W';
      titles.upd.textContent = !pre ? 'Change: none yet, still learning task A' : !net.lora ? (method.value === 'head' ? 'Change: none, this layer is frozen' : 'Change, any shape allowed') : net.on ? `Update (α/r) A·B, rank ${net.lora[1].A.shape[1]}` : 'Update, unplugged';
      titles.sum.textContent = 'Weights in use';
    }
    function paintRuns() {
      table.querySelector('table')?.remove();
      const cell = 'padding:5px 18px 5px 0;text-align:left;border-bottom:1px solid var(--line)', row = (tag, xs) => ui.el('tr', {}, xs.map((x) => ui.el(tag, { style: cell, scope: tag === 'th' ? 'col' : null }, x)));
      table.append(ui.el('table', { style: 'border-collapse:collapse;font-size:14px;width:100%' }, ui.el('thead', {}, row('th', ['Trained', 'Numbers', 'Task B', 'Task A'])),
        ui.el('tbody', {}, Object.keys(NAMES).map((k) => { const r = runs[k]; return row('td', r ? [r.name, String(r.n), pct(r.b), `${pct(r.a)}${k === 'lora' ? ` (${pct(preA)} unplugged)` : ''}`] : [NAMES[k], '–', 'not run yet', '–']); }))));
    }
    const measure = () => { accA = accuracy(net, At, xAt); accB = accuracy(net, Bt, xBt); };
    function redraw() {
      matrices(); cvA.redraw(); cvB.redraw(); cvM.forEach((c) => c.redraw());
      capA.textContent = `${pct(accA)} right on unseen points`; capB.textContent = `${pct(accB)} right on unseen points`;
      stats.set({ phase: pre ? (net.on ? 'learning B' : 'unplugged') : 'learning A', 'numbers trained': String(trainable), 'share of network': `${(trainable / total * 100).toFixed(trainable / total < 0.1 ? 1 : 0)}%`, 'task A': pct(accA), 'task B': pct(accB) });
    }
    /** Start task B from the saved pretrained weights. */
    function adapt(fresh) {
      B = makeTask(task.value, 240, 4); Bt = makeTask(task.value, 500, 5); xB = inputs(B); yB = B.map((p) => p.c); xBt = inputs(Bt);
      if (pre) {
        net.load(pre); const ps = net.prepare(method.value, rank.value); net.scale = alpha.value / rank.value;
        trainable = count(ps); opt = new Optimizer(ps, { lr: lr.value });
        note.textContent = { full: `All ${total} numbers may change. To keep task A you would have to store a second full copy.`, head: 'Only the final 25 numbers may change. The hidden layers still compute features made for task A.', lora: `The ${total} original numbers are frozen. Only A and B learn.` }[method.value];
      } else { trainable = total; note.textContent = 'Pretraining on task A. This takes a few seconds, then task B begins.'; }
      n = 0; bestB = 0; plug.set(true, true); chart.clear(); measure(); redraw();
      if (fresh && trainer) { trainer.steps = 0; trainer.play(); }
    }
    function step() {
      if (!pre) {
        const t = performance.now(); // pretraining is the warm-up, so it may fill the frame
        do { loss = trainStep(net, opt, xA, yA); n++; } while (n < PRETRAIN && performance.now() - t < 10);
        if (n >= PRETRAIN) { pre = net.save(); preA = accuracy(net, At, xAt); adapt(); trainer.steps = 0; }
        return loss;
      }
      if (!net.on) { net.on = true; plug.set(true, true); }
      n++; chart.push({ 'task A': accA, 'task B': accB }); // as last measured, once a frame
      return (loss = trainStep(net, opt, xB, yB));
    }
    adapt(); paintRuns();
    trainer = ui.trainer({ step, parent: g, stepsPerFrame: 1, maxSteps: 1500, restart: () => adapt(), onFrame() {
      measure(); redraw(); if (!pre || !n) return;
      bestB = Math.max(bestB, accB);
      if (n % 10 < 2 || !trainer.playing) { runs[method.value] = { name: method.value === 'lora' ? `LoRA, rank ${rank.value}` : NAMES[method.value], n: trainable, a: accA, b: accB }; paintRuns(); }
      if (method.value === 'full' && accB >= 0.95 && accA < 0.75) achieve('forget');
      if (method.value === 'lora' && accB >= 0.95 && trainable < total * 0.15) achieve('cheap');
      if (task.value === 'ring' && n >= 600 && accB < 0.92) achieve('break');
    } });
  },
};
