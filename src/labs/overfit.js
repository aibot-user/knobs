import { Linear, Optimizer, dropout, mse, noGrad, op, rng, tanh, tensor } from '../core/engine.js';
import { color } from '../core/ui.js';

/** Sine as a differentiable operation: a wavy first layer lets the curve bend sharply enough to memorise. */
const sin = (a) => op(a.data.map(Math.sin), a.shape, [a], (o) => { const g = a.g(); for (let i = 0; i < g.length; i++) g[i] += o.grad[i] * Math.cos(a.data[i]); });

export const truth = (x) => 0.65 * Math.sin(3.2 * x) + 0.25 * x;

/** Noisy samples of the truth, spread over [-1, 1]. */
export function sample(n, noise, seed) {
  const r = rng(seed), x = [], y = [];
  for (let i = 0; i < n; i++) { const v = -0.97 + 1.94 * (i + r()) / n; x.push(v); y.push(truth(v) + r.normal() * noise); }
  return { x, y, X: tensor(x, [n, 1]), Y: tensor(y, [n, 1]) };
}

export class Curve {
  constructor(width, seed = 1) {
    const r = rng(seed); this.r = r; this.p = 0;
    this.layers = [new Linear(1, width, r, { gain: 5 }), new Linear(width, width, r), new Linear(width, 1, r, { gain: 0.5 })];
    const b = this.layers[0].b.data; for (let i = 0; i < b.length; i++) b[i] = r.normal() * 3; // start each wave at a different point
  }
  get params() { return this.layers.flatMap((l) => l.params); }
  get size() { return this.params.reduce((n, p) => n + p.size, 0); }
  f(x) {
    x = sin(this.layers[0].f(x));
    x = dropout(tanh(this.layers[1].f(x)), this.p, this.r);
    return this.layers[2].f(x);
  }
  copy() { return this.params.map((p) => p.data.slice()); }
  load(w) { this.params.forEach((p, i) => p.data.set(w[i])); }
}

/** One full-batch step. Returns the losses with dropout off, as they were before the update. */
export function trainStep(net, opt, train, held) {
  const [a, b] = noGrad(() => [mse(net.f(train.X), train.Y).item(), mse(net.f(held.X), held.Y).item()]);
  mse(net.f(train.X), train.Y).backward(); opt.step();
  return { train: a, held: b };
}

const N = 161, axis = Array.from({ length: N }, (_, i) => -1 + 2 * i / (N - 1)), AX = tensor(axis, [N, 1]);

export default {
  id: 'overfit',
  tagline: 'A big network can hit every training point and still be wrong in between.',
  depths: {
    intuition: `<p>The dashed line is the truth. The network never sees it. It sees only the solid circles, and each of those is knocked off the line by random noise.</p>
      <p>At first the curve finds the broad shape, and it gets better on both sets of points. Then it runs out of real pattern to learn, so it starts bending to touch each circle. It is now memorising noise. The training loss keeps falling, but the loss on the hollow squares, which it never trained on, climbs.</p>
      <p>That split is <b>overfitting</b>. The remedies all make memorising harder: more data, a smaller network, weight decay, dropout, or simply stopping in time.</p>`,
    mechanics: `<p>The points are divided into a <b>training set</b>, which sets the weights, and a <b>held-out set</b>, which only measures. The gap between the two losses is what to watch. The chart is cut off at 0.001, though training loss can go far lower.</p>
      <ul><li><b>Model size</b> sets how wiggly the curve can be. The first layer here uses sine waves rather than tanh, so that this small network can bend as sharply as a big one.</li>
      <li><b>Weight decay</b> shrinks every weight a little at each step. Large weights make sharp bends, so the curve stays smoother.</li>
      <li><b>Dropout</b> switches off random neurons in the second hidden layer during training, so no single neuron can own one data point. It is off when we measure and draw.</li>
      <li><b>Early stopping</b> keeps the weights from the step where held-out loss was lowest. The marker shows that step.</li></ul>
      <p>If you use the held-out set to choose when to stop, it has influenced the result. Real projects keep a third set, the test set, untouched until the end.</p>`,
    maths: `<p>With noise ε of variance σ², the expected squared error at a point splits into three parts:</p>
      <p class="eq">E[(y − f̂(x))²] = bias² + variance + σ²</p>
      <p>The σ² part is the noise itself. It is why the held-out loss cannot reach zero, and why it rises by a modest factor here rather than exploding. A tiny network has high bias: it cannot follow the curve. A huge one trained on few points has high variance: another sample of points would give a very different curve. The dotted noise floor in the chart is σ².</p>
      <p>Weight decay here is the decoupled kind used by AdamW, with learning rate η and strength λ:</p><p class="eq">w ← w − ηλw − η · AdamStep(∂L/∂w)</p>
      <p>Dropout with rate p multiplies each activation by 0 with probability p, and otherwise by 1/(1 − p), so its average is unchanged.</p>`,
  },
  code: `
import copy, torch, torch.nn as nn
from torch.nn.functional import mse_loss

class Sine(nn.Module):
    def forward(self, x): return torch.sin(x)

net = nn.Sequential(nn.Linear(1, 40), Sine(),
                    nn.Linear(40, 40), nn.Tanh(), nn.Dropout(0.2),
                    nn.Linear(40, 1))
nn.init.normal_(net[0].weight, std=5)           # many waves, from slow to fast
nn.init.normal_(net[0].bias, std=3)
opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=1.0)
best, best_weights = float("inf"), None

for step in range(4000):
    net.train()
    loss = mse_loss(net(x_train), y_train)
    opt.zero_grad(); loss.backward(); opt.step()

    net.eval()                                  # dropout off
    with torch.no_grad():
        held_out = mse_loss(net(x_val), y_val).item()
    if held_out < best:                         # early stopping
        best, best_weights = held_out, copy.deepcopy(net.state_dict())`,
  experiments: [
    { id: 'overfit', text: 'More data does not make it immune: with 60 or more training points, let held-out loss reach twice its best value.' },
    { id: 'rewind', text: 'Let held-out loss climb to 1.25 times its best, then rescue the network by rewinding.' },
    { id: 'tame', text: 'Keep 40 or more neurons, 20 or fewer training points and noise of at least 0.1, but use weight decay or dropout to hold held-out loss within 1.3 times its best for 1,500 steps in a row.' },
    { id: 'break', text: 'Underfit: make even the <em>training</em> loss stay above 0.15 after 500 steps.' },
  ],
  mount({ stage, ui, achieve, say }) {
    const fit = ui.panel(stage, 'The fit', { wide: true, note: 'Dashed: the truth. Orange line: the network. Solid circles: training points. Hollow squares: held out, never trained on.' });
    const perf = ui.panel(stage, 'Loss on both sets', { wide: true, note: 'Log scale. When the lines separate, the network is memorising.' });

    let g = ui.group('Data');
    const count = ui.slider({ key: 'n', label: 'Training points', min: 4, max: 100, step: 1, value: 20, parent: g }, () => reset(true));
    const noise = ui.slider({ key: 'noise', label: 'Noise', min: 0, max: 0.5, step: 0.01, value: 0.25, parent: g }, () => reset(true));
    g = ui.group('Model');
    const width = ui.slider({ key: 'width', label: 'Neurons per layer', min: 1, max: 64, step: 1, value: 40, hint: 'Two hidden layers.', parent: g }, () => reset());
    g = ui.group('Regularisation');
    const decay = ui.slider({ key: 'decay', label: 'Weight decay', min: 0, max: 4, step: 0.05, value: 0, parent: g }, (v) => { opt.decay = v; tame = 0; });
    const drop = ui.slider({ key: 'drop', label: 'Dropout', min: 0, max: 0.8, step: 0.05, value: 0, format: (v) => `${Math.round(v * 100)}%`, parent: g }, (v) => { net.p = v; tame = 0; });
    const showBest = ui.toggle({ key: 'best', label: 'Show the best-step curve', value: true, parent: g }, () => fitCv.redraw());
    g = ui.group('Training');

    let train, held, net, opt, last, best, log, stride, n = 0, seed = 3, dataSeed = 4, tame = 0;
    const fitCv = ui.canvas(fit, { label: 'Training points, held-out points, the true curve and the network’s curve', height: (w) => Math.min(380, w * 0.62), draw: drawFit });
    const stats = ui.stats(perf, ['training', 'held-out', 'held-out ÷ training', 'best held-out', 'weights and biases']);
    const lossCv = ui.canvas(perf, { label: 'Training and held-out loss, with the best step marked', height: 210, draw: drawLoss });

    function reset(newData) {
      if (newData || !train) { train = sample(count.value, noise.value, dataSeed); held = sample(60, noise.value, dataSeed + 1000); }
      net = new Curve(width.value, seed); net.p = drop.value;
      opt = new Optimizer(net.params, { lr: 0.003, decay: decay.value });
      n = 0; tame = 0; log = []; stride = 1; last = null; best = { loss: Infinity, step: 0, w: null, curve: null };
      stats.set({ 'weights and biases': String(net.size), training: '–', 'held-out': '–', 'held-out ÷ training': '–', 'best held-out': '–' });
      fitCv.redraw(); lossCv.redraw();
    }
    const ratio = () => { const r = last.held / Math.max(last.train, 1e-12); return r > 1000 ? 'over 1000×' : `${r.toFixed(r < 10 ? 1 : 0)}×`; };
    const curve = () => noGrad(() => net.f(AX)).data;
    function step() {
      const weights = net.copy();
      last = trainStep(net, opt, train, held); n++;
      if (last.held < best.loss) best = { loss: last.held, step: n, w: weights, curve: null };
      if (n % stride === 0) log.push([n, last.train, last.held]);
      if (log.length > 700) { log = log.filter((_, i) => i % 2); stride *= 2; }
      tame = width.value >= 40 && count.value <= 20 && noise.value >= 0.1 && (decay.value > 0 || drop.value > 0) && last.held < best.loss * 1.3 ? tame + 1 : 0;
      if (count.value >= 60 && last.held > best.loss * 2 && n > 100) achieve('overfit');
      if (tame >= 1500) achieve('tame');
      if (n >= 500 && last.train > 0.15) achieve('break');
      return last.train + last.held;
    }
    function bestCurve() {
      if (best.w && !best.curve) { const now = net.copy(); net.load(best.w); best.curve = curve().slice(); net.load(now); }
      return best.curve;
    }

    function drawFit(c, w, h) {
      const X = (v) => (v + 1) / 2 * (w - 16) + 8, Y = (v) => h / 2 - v * h / 3.9;
      const line = (ys, col, wd, dash = []) => { c.beginPath(); c.setLineDash(dash); axis.forEach((x, i) => c.lineTo(X(x), Y(ys[i]))); c.strokeStyle = col; c.lineWidth = wd; c.lineJoin = 'round'; c.stroke(); c.setLineDash([]); };
      c.strokeStyle = color.get('line'); c.beginPath(); c.moveTo(0, Y(0)); c.lineTo(w, Y(0)); c.stroke();
      line(axis.map(truth), color.get('muted'), 1.5, [6, 5]);
      c.lineWidth = 1.4; c.strokeStyle = color.get('neg'); c.globalAlpha = 0.65;
      held.x.forEach((x, i) => c.strokeRect(X(x) - 3, Y(held.y[i]) - 3, 6, 6)); c.globalAlpha = 1;
      if (showBest.value && best.w && n - best.step > 40) line(bestCurve(), color.get('good'), 2, [2, 4]);
      line(curve(), color.get('pos'), 2.6);
      c.fillStyle = color.get('ink'); c.strokeStyle = color.get('panel'); c.lineWidth = 1.5;
      train.x.forEach((x, i) => { c.beginPath(); c.arc(X(x), Y(train.y[i]), 5, 0, 7); c.fill(); c.stroke(); });
      if (showBest.value && best.w && n - best.step > 40) { c.fillStyle = color.get('good'); c.textAlign = 'left'; c.textBaseline = 'top'; c.fillText(`green dots: the curve at best step ${best.step}`, 8, 4); }
    }

    function drawLoss(c, w, h) {
      const L = 46, R = w - 10, T = 26, B = h - 20, lo = 0.001, hi = 1, floor = noise.value ** 2;
      const Y = (v) => B - Math.max(0, Math.min(1, Math.log(v / lo) / Math.log(hi / lo))) * (B - T), X = (s) => L + s / Math.max(n, 1) * (R - L);
      c.textBaseline = 'middle'; c.lineWidth = 1;
      for (const t of [0.001, 0.01, 0.1, 1]) { c.strokeStyle = color.get('line'); c.beginPath(); c.moveTo(L, Y(t)); c.lineTo(R, Y(t)); c.stroke(); c.fillStyle = color.get('muted'); c.textAlign = 'right'; c.fillText(String(t), L - 6, Y(t)); }
      if (floor > lo) { c.setLineDash([3, 4]); c.strokeStyle = color.get('muted'); c.beginPath(); c.moveTo(L, Y(floor)); c.lineTo(R, Y(floor)); c.stroke(); c.setLineDash([]); c.textAlign = 'right'; c.fillStyle = color.get('muted'); c.fillText('noise floor', R - 4, Y(floor) + 9); }
      if (log.length > 1) { // shade the gap
        c.beginPath(); log.forEach(([s, a]) => c.lineTo(X(s), Y(a))); [...log].reverse().forEach(([s, , b]) => c.lineTo(X(s), Y(b))); c.fillStyle = color.get('neg'); c.globalAlpha = 0.12; c.fill(); c.globalAlpha = 1;
      }
      [[1, 'ink'], [2, 'neg']].forEach(([k, col]) => { c.beginPath(); log.forEach((r) => c.lineTo(X(r[0]), Y(r[k]))); c.strokeStyle = color.get(col); c.lineWidth = 2; c.stroke(); });
      if (best.w) { const x = X(best.step); c.strokeStyle = c.fillStyle = color.get('good'); c.lineWidth = 1.5; c.beginPath(); c.moveTo(x, T); c.lineTo(x, B); c.stroke(); c.textAlign = x > w * 0.6 ? 'right' : 'left'; c.fillText(`best: step ${best.step}`, x + (x > w * 0.6 ? -6 : 6), T + 6); }
      c.textAlign = 'left'; let x = L;
      for (const [t, col] of [['training', 'ink'], ['held-out', 'neg']]) { c.fillStyle = color.get(col); c.fillRect(x, 5, 9, 9); c.fillStyle = color.get('ink'); c.fillText(t, x + 14, 10); x += 86; }
      c.textAlign = 'right'; c.fillStyle = color.get('muted'); c.fillText(`${n} steps`, R, h - 7);
    }

    reset();
    const loop = ui.trainer({ step, parent: g, stepsPerFrame: 3, restart: () => { seed++; dataSeed++; reset(true); }, onFrame() {
      fitCv.redraw(); lossCv.redraw();
      if (last) stats.set({ training: last.train, 'held-out': last.held, 'held-out ÷ training': ratio(), 'best held-out': best.loss });
    } });
    ui.buttons([{ label: 'Rewind to best step', onClick: () => {
      if (!best.w) return;
      const bad = n > 100 && last.held > best.loss * 1.25; // early wobbles do not count
      net.load(best.w); loop.pause(); last = noGrad(() => ({ train: mse(net.f(train.X), train.Y).item(), held: mse(net.f(held.X), held.Y).item() }));
      stats.set({ training: last.train, 'held-out': last.held, 'held-out ÷ training': ratio() }); fitCv.redraw();
      if (bad) achieve('rewind'); else say('Rewound, but there was little to rescue yet. Train for longer first.');
    } }], g);
  },
};
