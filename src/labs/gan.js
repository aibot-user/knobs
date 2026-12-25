import { Linear, Optimizer, Tensor, bceLogits, leakyRelu, noGrad, relu, rng, tensor } from '../core/engine.js';
import { color } from '../core/ui.js';
import { gridInput, paintGrid } from './network.js';

const SPREAD = 0.045; // width of each clump of real points
/** Centres of the clumps in each real pattern, inside [-1, 1]². */
export const PATTERNS = {
  ring: Array.from({ length: 8 }, (_, i) => [0.68 * Math.cos(i * Math.PI / 4), 0.68 * Math.sin(i * Math.PI / 4)]),
  grid: Array.from({ length: 9 }, (_, i) => [(i % 3 - 1) * 0.62, (Math.floor(i / 3) - 1) * 0.62]),
  pair: [[-0.5, 0.35], [0.5, -0.35]],
};
export function realBatch(kind, n, r) {
  const c = PATTERNS[kind], d = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) { const [x, y] = c[r.int(c.length)]; d[2 * i] = x + r.normal() * SPREAD; d[2 * i + 1] = y + r.normal() * SPREAD; }
  return tensor(d, [n, 2]);
}

/** Which clumps does the generator reach? A clump counts when at least a fifth of its fair share of points lands near it. */
export function coverage(points, kind) {
  const c = PATTERNS[kind], n = points.length / 2, hits = new Array(c.length).fill(0); let near = 0;
  for (let i = 0; i < n; i++) {
    let best = 0, bd = 9;
    c.forEach(([x, y], k) => { const d = Math.hypot(points[2 * i] - x, points[2 * i + 1] - y); if (d < bd) { bd = d; best = k; } });
    if (bd < SPREAD * 4) { hits[best]++; near++; }
  }
  return { hits, covered: hits.filter((h) => h >= n / c.length / 5).length, total: c.length, quality: near / n };
}

class Net {
  constructor(sizes, act, r) { this.act = act; this.layers = sizes.slice(1).map((o, i) => new Linear(sizes[i], o, r, { gain: i === sizes.length - 2 ? 1 : 1.4 })); }
  get params() { return this.layers.flatMap((l) => l.params); }
  f(x) { this.layers.forEach((l, i) => { x = l.f(x); if (i < this.layers.length - 1) x = this.act(x); }); return x; }
}

export class GAN {
  constructor({ noise = 4, seed = 1, width = 32, lr = 0.002, dBoost = 1, batch = 64, kind = 'ring' } = {}) {
    this.r = rng(seed); this.noise = noise; this.batch = batch; this.kind = kind;
    this.g = new Net([noise, width, width, 2], relu, this.r);
    this.d = new Net([2, width, width, 1], leakyRelu, this.r);
    this.gOpt = new Optimizer(this.g.params, { kind: 'rmsprop', lr }); this.dOpt = new Optimizer(this.d.params, { kind: 'rmsprop', lr: lr * dBoost });
    this.blur = 0;
  }
  z(n) { return tensor(Float32Array.from({ length: n * this.noise }, () => this.r.normal()), [n, this.noise]); }
  /** Optional noise on everything the discriminator sees. It keeps the discriminator from becoming certain. */
  soften(x) { return this.blur ? x.add(tensor(Float32Array.from({ length: x.size }, () => this.r.normal() * this.blur), x.shape)) : x; }
  clear(net) { net.params.forEach((p) => { p.grad = null; }); }
  stepD() {
    const n = this.batch, fake = noGrad(() => this.g.f(this.z(n))), real = realBatch(this.kind, n, this.r);
    const x = new Float32Array(n * 4); x.set(real.data); x.set(fake.data, n * 2);
    const y = new Float32Array(n * 2).fill(1, 0, n), L = bceLogits(this.d.f(this.soften(tensor(x, [n * 2, 2]))), y);
    L.backward(); this.dOpt.step(); return L.item();
  }
  stepG() {
    const n = this.batch, L = bceLogits(this.d.f(this.soften(this.g.f(this.z(n)))), new Float32Array(n).fill(1));
    L.backward(); this.gOpt.step(); this.clear(this.d); return L.item();
  }
}

const NAMES = { ring: 'Ring of 8', grid: 'Grid of 9', pair: 'Two' };

export default {
  id: 'gan',
  tagline: 'One network forges points. The other tries to catch it. Each only improves because the other does.',
  depths: {
    intuition: `<p>The blue squares are real. The orange circles are forgeries, made by the <b>generator</b> out of pure random numbers. It never sees a real point.</p>
      <p>The <b>discriminator</b> does see both, and the background is its opinion: blue where it thinks a point is real, orange where it thinks it is forged. The thin lines on the forgeries show which way they should move to look more real. That hint is all the generator ever gets.</p>
      <p>When the forgeries are good, the background turns pale: the discriminator can no longer tell.</p>
      <p>The classic failure is <b>mode collapse</b>. If a few clumps fool the discriminator, the generator has no reason to visit the others. Watch the “clumps reached” figure.</p>`,
    mechanics: `<p>Each round has two halves. First the discriminator gets a batch of 64 real and 64 forged points and learns to label them. Then the generator makes a fresh batch, and gradients flow <em>through</em> the discriminator back into the generator’s weights, nudging it to earn the label “real”.</p>
      <p>There is no single loss going down. A falling loss for one side usually means the other is losing, so neither curve tells you whether the forgeries are any good. That is why this lab counts directly: a clump is <b>reached</b> when it receives at least a fifth of its fair share of points, and <b>on target</b> is the share of forgeries that land near any clump.</p>
      <p>If the discriminator gets too certain, its opinion goes flat and the hints vanish. If the generator moves too much between corrections, it chases the current weak spot and the pair can go round in circles. <b>Blur</b> adds noise to everything the discriminator sees, which keeps it from being too certain.</p>
      <p>Real image GANs do the same with convolutional networks in place of these small ones.</p>`,
    maths: `<p>The original game, for data <i>x</i> and noise <i>z</i>:</p><p class="eq">min<sub>G</sub> max<sub>D</sub> E[log D(x)] + E[log(1 − D(G(z)))]</p>
      <p>Early on, log(1 − D(G(z))) is nearly flat for the generator, so in practice, and here, it minimises the <b>non-saturating</b> loss instead:</p><p class="eq">L<sub>G</sub> = −E[log D(G(z))]</p>
      <p>For a fixed generator the best discriminator is</p><p class="eq">D*(x) = p<sub>data</sub>(x) / (p<sub>data</sub>(x) + p<sub>G</sub>(x))</p>
      <p>At a perfect match D* = ½ everywhere. Both losses then equal log 2 ≈ 0.69.</p>`,
  },
  code: `
G = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))
D = nn.Sequential(nn.Linear(2, 32), nn.LeakyReLU(0.1), nn.Linear(32, 32), nn.LeakyReLU(0.1), nn.Linear(32, 1))
opt_g = torch.optim.RMSprop(G.parameters(), lr=3e-3)
opt_d = torch.optim.RMSprop(D.parameters(), lr=3e-3)
bce = nn.functional.binary_cross_entropy_with_logits

for real in batches:
    fake = G(torch.randn(64, 4))
    loss_d = (bce(D(real), torch.ones(64, 1)) + bce(D(fake.detach()), torch.zeros(64, 1))) / 2
    opt_d.zero_grad(); loss_d.backward(); opt_d.step()

    loss_g = bce(D(G(torch.randn(64, 4))), torch.ones(64, 1))
    opt_g.zero_grad(); loss_g.backward(); opt_g.step()`,
  experiments: [
    { id: 'all', text: 'Feed the generator only 1 or 2 noise inputs, and still reach every clump of the ring with 70% of forgeries on target.' },
    { id: 'collapse', text: 'Break it: give the generator more turns than the discriminator, and after round 300 have it reach half of the ring’s clumps or fewer.' },
    { id: 'recover', text: 'Then rescue that collapsed ring back to all 8 clumps without pressing Restart.' },
    { id: 'grid', text: 'Cover all 9 clumps of the grid. Less blur helps.' },
  ],
  mount({ stage, ui, achieve }) {
    const arena = ui.panel(stage, 'The contest', { note: 'Blue squares: real. Orange circles: forged. Background: the discriminator’s verdict.' });
    const modes = ui.panel(stage, 'Clumps reached', { note: 'Share of forgeries landing near each real clump. The line is a fair share.' });
    const perf = ui.panel(stage, 'Losses', { wide: true, note: 'Balanced play sits near 0.69 for both. Low is not the same as good.' });

    let g = ui.group('Real data');
    const kind = ui.select({ key: 'data', label: 'Pattern', options: Object.entries(NAMES), value: 'ring', parent: g }, () => reset());
    g = ui.group('Balance');
    const dn = ui.slider({ key: 'd', label: 'Discriminator turns', min: 0, max: 5, step: 1, value: 1, hint: 'Updates per round.', parent: g });
    const gn = ui.slider({ key: 'g', label: 'Generator turns', min: 0, max: 15, step: 1, value: 1, parent: g });
    const lr = ui.slider({ key: 'lr', label: 'Learning rate', min: 0.0003, max: 0.05, log: true, value: 0.003, parent: g }, (v) => { gan.gOpt.lr = gan.dOpt.lr = v; });
    const blur = ui.slider({ key: 'blur', label: 'Blur', min: 0, max: 0.4, step: 0.01, value: 0.05, hint: 'Noise on what the discriminator sees.', parent: g }, (v) => { gan.blur = v; });
    g = ui.group('Generator');
    const noise = ui.slider({ key: 'z', label: 'Noise inputs', min: 1, max: 8, step: 1, value: 4, hint: 'Random numbers fed in per point.', parent: g }, () => reset());

    let gan, seed = 1, probe, fakes, hints, cov, real, dl, gl, wasCollapsed, age;
    const cv = ui.canvas(arena, { label: 'Real and forged points over the discriminator’s verdict', height: (w) => Math.min(w, 460), draw });
    const bars = ui.canvas(modes, { label: 'Share of forged points near each clump', height: 270, draw: drawBars });
    const stats = ui.stats(modes, ['clumps reached', 'on target']);
    const chart = ui.chart(perf, { label: 'Discriminator and generator loss', series: [{ name: 'discriminator', color: 'neg' }, { name: 'generator', color: 'pos' }], min: 0 });

    function reset() {
      gan = new GAN({ kind: kind.value, noise: noise.value, lr: lr.value, seed }); gan.blur = blur.value; age = 0; wasCollapsed = false;
      probe = gan.z(240); real = realBatch(kind.value, 240, rng(9)).data; chart.clear(); look();
    }
    /** Forge the same 240 points again, and ask the discriminator which way each should move. */
    function look() {
      fakes = noGrad(() => gan.g.f(probe)).data;
      const x = new Tensor(fakes, [240, 2], true); gan.d.f(x).sum().backward(); gan.clear(gan.d); hints = x.grad;
      cov = coverage(fakes, kind.value); cv.redraw(); bars.redraw();
      stats.set({ 'clumps reached': `${cov.covered} of ${cov.total}`, 'on target': `${Math.round(cov.quality * 100)}%` });
    }
    function step() {
      for (let i = 0; i < dn.value; i++) dl = gan.stepD();
      for (let i = 0; i < gn.value; i++) gl = gan.stepG();
      age++; chart.push({ discriminator: dl, generator: gl });
      return (dl ?? 0) + (gl ?? 0);
    }
    function draw(c, w, h) {
      const res = 44, d = noGrad(() => gan.d.f(gridInput(res))).data, X = (v) => (v + 1) / 2 * w, Y = (v) => (1 - v) / 2 * h;
      paintGrid(c, (i) => -Math.tanh(d[i] / 2) * .55, res, 0, 0, w, h);
      c.fillStyle = color.get('neg'); for (let i = 0; i < real.length; i += 2) c.fillRect(X(real[i]) - 2.5, Y(real[i + 1]) - 2.5, 5, 5);
      c.lineWidth = 1; c.strokeStyle = color.get('ink'); c.globalAlpha = .55; c.beginPath();
      for (let i = 0; i < fakes.length; i += 2) {
        const gx = hints[i], gy = hints[i + 1], m = Math.hypot(gx, gy) || 1, len = Math.min(16, m * 5); // length grows with the pull, up to 16 px
        c.moveTo(X(fakes[i]), Y(fakes[i + 1])); c.lineTo(X(fakes[i]) + gx / m * len, Y(fakes[i + 1]) - gy / m * len);
      }
      c.stroke(); c.globalAlpha = 1; c.lineWidth = 1.2;
      for (let i = 0; i < fakes.length; i += 2) { c.beginPath(); c.arc(X(fakes[i]), Y(fakes[i + 1]), 3.6, 0, 7); c.fillStyle = color.get('pos'); c.fill(); c.strokeStyle = color.get('paper'); c.stroke(); }
    }
    function drawBars(c, w, h) {
      const n = cov.total, bw = w / n, fair = 1 / n, top = Math.max(2 * fair, ...cov.hits.map((x) => x / 240)), B = h - 22;
      c.textAlign = 'center'; c.textBaseline = 'middle';
      cov.hits.forEach((x, i) => {
        const v = x / 240, bh = v / top * (B - 18), ok = v >= fair / 5;
        c.fillStyle = color.get('pos'); c.fillRect(i * bw + 3, B - bh, bw - 6, bh);
        c.fillStyle = color.get(ok ? 'ink' : 'muted'); c.fillText(`${Math.round(v * 100)}%`, (i + .5) * bw, B - bh - 9); c.fillText(ok ? '✓' : '✗', (i + .5) * bw, h - 9);
      });
      const y = B - fair / top * (B - 18); c.strokeStyle = color.get('ink'); c.setLineDash([4, 4]); c.beginPath(); c.moveTo(0, y); c.lineTo(w, y); c.stroke(); c.setLineDash([]);
    }
    reset();
    ui.trainer({ step, parent: g, stepsPerFrame: 2, restart: () => { seed++; reset(); }, onFrame() {
      look();
      const ring = kind.value === 'ring', full = cov.covered === cov.total && cov.quality >= .7;
      if (ring && full) { if (noise.value <= 2) achieve('all'); if (wasCollapsed) achieve('recover'); }
      if (ring && gn.value > dn.value && age > 300 && cov.covered <= 4) { wasCollapsed = true; achieve('collapse'); }
      if (kind.value === 'grid' && cov.covered === 9) achieve('grid');
    } });
  },
};
