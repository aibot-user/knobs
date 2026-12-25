import { Embedding, Linear, Optimizer, Tensor, add, gelu, mse, noGrad, rng } from '../core/engine.js';
import { color, fmt } from '../core/ui.js';

// ---------- the pictures: each function returns one random point on the shape ----------
const line = (segs) => {
  const len = segs.map(([a, b, c, d]) => Math.hypot(c - a, d - b)), total = len.reduce((a, b) => a + b);
  return (r) => { let u = r() * total, i = 0; while (i < segs.length - 1 && u > len[i]) u -= len[i++]; const [a, b, c, d] = segs[i], k = Math.min(1, u / len[i]); return [a + (c - a) * k, b + (d - b) * k]; };
};
const ring = (cx, cy, R, a) => [cx + R * Math.cos(a), cy + R * Math.sin(a)];
export const SHAPES = {
  spiral: (r) => { const t = Math.sqrt(0.03 + 0.97 * r()); return ring(0, 0, 1.6 * t, t * 10); },
  heart: (r) => { const a = r() * 2 * Math.PI; return [1.6 * Math.sin(a) ** 3, (13 * Math.cos(a) - 5 * Math.cos(2 * a) - 2 * Math.cos(3 * a) - Math.cos(4 * a)) / 10.5 + 0.2]; },
  smiley: (r) => { const u = r(), a = r() * 2 * Math.PI; return u < 0.6 ? ring(0, 0, 1.6, a) : u < 0.7 ? ring(-0.55, 0.5, 0.14, a) : u < 0.8 ? ring(0.55, 0.5, 0.14, a) : ring(0, 0, 0.9, -Math.PI * (0.15 + 0.7 * r())); },
  letters: line([[-1.6, -1.2, -0.8, 1.2], [-0.8, 1.2, 0, -1.2], [-1.3, -0.35, -0.3, -0.35], [1, -1.2, 1, 1.2], [0.6, 1.2, 1.4, 1.2], [0.6, -1.2, 1.4, -1.2]]),
};
export const CLASSES = Object.keys(SHAPES), NONE = CLASSES.length;
export const cloud = (name, n, seed = 3) => { const r = rng(seed), d = new Float32Array(2 * n); for (let i = 0; i < n; i++) d.set(SHAPES[name](r), 2 * i); return d; };

// ---------- noise level ----------
// x = cos(θ)·picture + sin(θ)·noise. θ runs from 0 (clean) to 90° (pure noise).
// The network is told θ, so any schedule, which only says how θ grows with time, can be swapped in after training.
const lo = 0.01, hi = Math.PI / 2 - 0.02;
export const SCHEDULES = {
  cosine: (t) => lo + (hi - lo) * t,
  linear: (t) => Math.min(hi, Math.max(lo, Math.acos(Math.exp(-0.5 * (0.1 * t + 9.95 * t * t))))),
  rushed: (t) => lo + (hi - lo) * (1 - (1 - t) ** 4),
};

// ---------- the network ----------
const FX = [1, 2, 4], FT = [2, 4, 8], IN = 2 + FX.length * 4 + FT.length * 2;
function features(x, theta) {
  const n = x.length / 2, d = new Float32Array(n * IN); let k = 0;
  for (let i = 0; i < n; i++) {
    const a = x[2 * i], b = x[2 * i + 1], t = theta.length ? theta[i] : theta;
    d[k++] = a; d[k++] = b;
    for (const f of FX) { d[k++] = Math.sin(f * a); d[k++] = Math.cos(f * a); d[k++] = Math.sin(f * b); d[k++] = Math.cos(f * b); }
    for (const f of FT) { d[k++] = Math.sin(f * t); d[k++] = Math.cos(f * t); }
  }
  return new Tensor(d, [n, IN]);
}
export class Denoiser {
  constructor(seed = 1, width = 64) {
    const r = rng(seed);
    this.a = new Linear(IN, width, r); this.b = new Linear(width, width, r); this.c = new Linear(width, width, r);
    this.out = new Linear(width, 2, r, { gain: 0.1 }); this.label = new Embedding(NONE + 1, width, r, 0.3);
  }
  get params() { return [this.a, this.b, this.c, this.out, this.label].flatMap((l) => l.params); }
  /** Predict the noise inside x. labels: one class per point; NONE means "not told". */
  f(x, theta, labels) {
    let h = gelu(add(this.a.f(features(x, theta)), this.label.f(labels)));
    h = add(h, gelu(this.b.f(h))); h = add(h, gelu(this.c.f(h)));
    return this.out.f(h);
  }
}

export class Diffusion {
  constructor({ seed = 1, lr = 0.004, batch = 128 } = {}) {
    this.net = new Denoiser(seed); this.avg = new Denoiser(seed); this.batch = batch; this.lr = lr; this.steps = 0;
    this.opt = new Optimizer(this.net.params, { lr }); this.r = rng(seed + 50);
  }
  step() {
    const { r, batch: n } = this, x = new Float32Array(2 * n), e = new Float32Array(2 * n), th = new Float32Array(n), c = [];
    for (let i = 0; i < n; i++) {
      const k = r.int(CLASSES.length), p = SHAPES[CLASSES[k]](r), t = th[i] = SCHEDULES.cosine((i + r()) / n); // spread evenly over noise levels
      c.push(r() < 0.15 ? NONE : k); // sometimes hide the label, so the network also learns to work without one
      for (let j = 0; j < 2; j++) { e[2 * i + j] = r.normal(); x[2 * i + j] = Math.cos(t) * p[j] + Math.sin(t) * e[2 * i + j]; }
    }
    const L = mse(this.net.f(x, th, c), new Tensor(e, [n, 2]));
    this.steps++; this.opt.lr = this.lr * Math.min(1, this.steps / 50) / (1 + this.steps / 1500);
    L.backward(); this.opt.step();
    // Pictures come from a running average of the weights, which is steadier than the latest ones.
    const keep = Math.min(0.99, this.steps / (this.steps + 10)), to = this.avg.params;
    this.net.params.forEach((p, i) => { const q = to[i].data; for (let j = 0; j < q.length; j++) q[j] = keep * q[j] + (1 - keep) * p.data[j]; });
    return L.item();
  }
  /** Noise estimate with classifier-free guidance: 0 ignores the label, 1 follows it, above 1 exaggerates it. */
  noise(x, theta, cls, guide) {
    const n = x.length / 2, ask = (k) => noGrad(() => this.avg.f(x, theta, new Array(n).fill(k))).data;
    if (guide === 1) return ask(cls);
    const u = ask(NONE); if (guide === 0) return u;
    const c = ask(cls); return u.map((v, i) => v + guide * (c[i] - v));
  }
}

/** One move from noise level a down to b. random: DDPM adds fresh noise, DDIM does not. → { x, clean } where clean is the current guess of the picture. */
export function denoise(model, x, a, b, { cls, guide = 1, random = false, r }) {
  const e = model.noise(x, a, cls, guide), n = x.length, out = new Float32Array(n), clean = new Float32Array(n);
  const ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
  const s = random ? Math.sqrt(Math.max(0, (sb / sa) ** 2 * (1 - (ca / cb) ** 2))) : 0, keep = Math.sqrt(Math.max(0, sb * sb - s * s));
  for (let i = 0; i < n; i++) {
    clean[i] = Math.max(-2, Math.min(2, (x[i] - sa * e[i]) / ca)); // the picture is known to lie within ±2
    out[i] = cb * clean[i] + keep * (x[i] - ca * clean[i]) / sa + (s ? s * r.normal() : 0);
  }
  return { x: out, clean };
}
export function sample(model, { cls, n = 240, steps = 20, schedule = 'cosine', seed = 1, ...o }) {
  const r = rng(seed); let x = Float32Array.from({ length: 2 * n }, () => r.normal());
  for (let k = steps; k > 0; k--) x = denoise(model, x, SCHEDULES[schedule](k / steps), SCHEDULES[schedule]((k - 1) / steps), { cls, r, ...o }).x;
  return x;
}
/** Average gap between two clouds, measured both ways, so missing part of the shape counts too. */
export function gap(a, b) {
  const one = (p, q) => { let s = 0; for (let i = 0; i < p.length; i += 2) { let m = 1e9; for (let j = 0; j < q.length; j += 2) m = Math.min(m, (p[i] - q[j]) ** 2 + (p[i + 1] - q[j + 1]) ** 2); s += Math.sqrt(m); } return s / (p.length / 2); };
  return (one(a, b) + one(b, a)) / 2;
}

const VIEW = 2.7; // half-width of the window on the plane

export default {
  id: 'diffusion',
  tagline: 'Wreck a picture with noise, a little at a time. Learn to undo one small step. Then start from nothing but noise and keep undoing.',
  depths: {
    intuition: `<p>Here a picture is a cloud of points rather than pixels, so you can see everything. Slide <b>Time</b> on the left panel: the shape dissolves into noise. That direction is easy and needs no learning.</p>
      <p>The network practises the reverse. It is shown a noisy point and asked: <em>which part of this is noise?</em> The arrows are its answers, pointing towards where it thinks the shape is. At high noise they all point roughly to the middle. At low noise they point to the nearest stroke.</p>
      <p>On the right, points that start as pure noise follow those arrows in small steps, and a shape appears. Early in training it is a smudge. Give it about a thousand training steps.</p>
      <p>Image generators do the same thing with millions of numbers per picture, and with a sentence in place of the shape’s name.</p>`,
    mechanics: `<p>Each training step takes 128 random points from all four shapes, mixes each with a random amount of noise, and asks the network to predict that noise. The error is a plain average of squares. No forger, no detective, so training is much calmer than a GAN’s.</p>
      <p>To generate, start from noise and repeat: predict the noise, work out what the clean picture would be, then move to a slightly lower noise level. <b>DDIM</b> does exactly that and is repeatable. <b>DDPM</b> also adds a little fresh noise each time.</p>
      <p>The <b>schedule</b> decides how noise levels are spaced. With few steps it matters a lot: “Rushed” spends most of its steps in near-total noise and leaves big jumps for the part where detail forms. This network is told the noise level itself, so you can switch schedule without retraining.</p>
      <p><b>Guidance</b>: in training the shape’s name is hidden 15% of the time, so one network can answer both with and without it. Generation exaggerates the difference between those answers. At 0 the name is ignored and you get a mixture of every shape. Far above 1 the shape gets distorted.</p>
      <p>Generation uses a running average of the weights, as real systems do, and limits its guess of the clean picture to the area the shapes live in.</p>`,
    maths: `<p>With <i>x</i><sub>0</sub> the clean point, ε standard normal noise and ᾱ<sub>t</sub> the share of signal left at time <i>t</i>:</p>
      <p class="eq">x<sub>t</sub> = √ᾱ<sub>t</sub> x<sub>0</sub> + √(1 − ᾱ<sub>t</sub>) ε</p><p class="eq">L = E ‖ε − ε<sub>θ</sub>(x<sub>t</sub>, t, c)‖²</p>
      <p>Guidance with weight <i>w</i>, where ∅ means “no label”:</p><p class="eq">ε̂ = ε<sub>θ</sub>(x<sub>t</sub>, ∅) + w [ε<sub>θ</sub>(x<sub>t</sub>, c) − ε<sub>θ</sub>(x<sub>t</sub>, ∅)]</p>
      <p>One step down from <i>t</i> to <i>s</i>:</p><p class="eq">x̂<sub>0</sub> = (x<sub>t</sub> − √(1 − ᾱ<sub>t</sub>) ε̂) / √ᾱ<sub>t</sub></p><p class="eq">x<sub>s</sub> = √ᾱ<sub>s</sub> x̂<sub>0</sub> + √(1 − ᾱ<sub>s</sub> − σ²) ε̂ + σ z</p>
      <p>σ = 0 gives DDIM. DDPM uses σ² = (1 − ᾱ<sub>s</sub>)/(1 − ᾱ<sub>t</sub>) · (1 − ᾱ<sub>t</sub>/ᾱ<sub>s</sub>).</p>
      <p>The noise prediction is, up to scale, the slope of the log-density: ∇ log p(x<sub>t</sub>) = −ε / √(1 − ᾱ<sub>t</sub>) on average. The arrows climb towards where data is likely.</p>`,
  },
  code: `
for step in range(3000):
    x0, label = next(batches)
    label = torch.where(torch.rand(len(label)) < 0.15, NO_LABEL, label)
    t = torch.rand(len(x0), 1)
    a = torch.cos(t * math.pi / 2) ** 2            # signal left
    eps = torch.randn_like(x0)
    xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
    loss = ((net(xt, t, label) - eps) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()

x = torch.randn(240, 2)                            # generate with DDIM
for t, s in zip(times[:-1], times[1:]):            # from 1 down to 0
    e = net(x, t, NO_LABEL)
    e = e + guidance * (net(x, t, label) - e)
    x0 = (x - (1 - a(t)).sqrt() * e) / a(t).sqrt()
    x = a(s).sqrt() * x0 + (1 - a(s)).sqrt() * e`,
  experiments: [
    { id: 'smiley', text: 'Generate a smiley with an average miss of 0.10 or less.' },
    { id: 'fast', text: 'Get a miss of 0.15 or less using at most 8 sampling steps.' },
    { id: 'mix', text: 'Set guidance to 0 and see every shape at once.' },
    { id: 'one', text: 'Break it: jump from noise to picture in a single step.' },
  ],
  mount({ stage, ui, achieve }) {
    const wreck = ui.panel(stage, 'Adding noise', { note: 'Arrows: which way the network thinks the shape is.' });
    const make = ui.panel(stage, 'Removing noise', { note: 'New points, starting as pure noise. Tails show the last move.' });
    const plan = ui.panel(stage, 'Schedule', { note: 'How much of the picture is left. Squares: the sampling steps.' });
    const perf = ui.panel(stage, 'Training', { note: 'Error in guessing the noise. It cannot reach zero: some noise is unguessable.' });

    let g = ui.group('Picture');
    const shape = ui.select({ key: 'shape', label: 'Shape', options: [['heart', 'Heart'], ['smiley', 'Smiley'], ['spiral', 'Spiral'], ['letters', 'Letters']], value: 'heart', parent: g }, () => { fresh(); regenerate(); });
    const time = ui.slider({ key: 't', label: 'Time', min: 0, max: 1, step: 0.01, value: 0.35, format: (v) => `${Math.round(v * 100)}%`, hint: '0% is the picture, 100% is noise.', parent: g }, () => fresh());
    g = ui.group('Generating');
    const steps = ui.slider({ key: 'steps', label: 'Sampling steps', min: 1, max: 60, step: 1, value: 20, parent: g }, () => regenerate());
    const method = ui.select({ key: 'method', label: 'Method', options: [['ddim', 'DDIM'], ['ddpm', 'DDPM']], value: 'ddim', parent: g }, () => regenerate());
    const schedule = ui.select({ key: 'schedule', label: 'Schedule', options: [['cosine', 'Cosine'], ['linear', 'Linear'], ['rushed', 'Rushed']], value: 'cosine', parent: g }, () => { fresh(); regenerate(); });
    const guide = ui.slider({ key: 'guide', label: 'Guidance', min: 0, max: 6, step: 0.25, value: 1, parent: g }, () => { fresh(); regenerate(); });
    const show = ui.select({ key: 'show', label: 'Show', options: [['x', 'Points'], ['clean', 'Current guess']], value: 'x', parent: g }, () => makeCv.redraw());
    const loop = ui.toggle({ key: 'loop', label: 'Keep generating', value: true, parent: g });
    ui.buttons([{ label: 'Generate', onClick: () => regenerate() }], g);
    g = ui.group('Training');

    const N = 240, M = 15, fixed = rng(11), eps = Float32Array.from({ length: 2 * N }, () => fixed.normal());
    const spots = Float32Array.from({ length: 2 * M * M }, (_, i) => { const k = i >> 1; return ((i % 2 ? Math.floor(k / M) : k % M) + .5) / M * 2 * VIEW - VIEW; });
    let model, seed = 1, base, field, run, draws = 0;
    const cls = () => CLASSES.indexOf(shape.value), level = (t) => SCHEDULES[schedule.value](t);
    const square = (w) => Math.min(w, 440);
    const P = (w, h) => { const s = Math.min(w, h) / (2 * VIEW); return [(x) => w / 2 + x * s, (y) => h / 2 - y * s]; };
    const dots = (c, w, h, p, name) => { const [X, Y] = P(w, h); c.fillStyle = color.get(name); for (let i = 0; i < p.length; i += 2) { c.beginPath(); c.arc(X(p[i]), Y(p[i + 1]), 2.6, 0, 7); c.fill(); } };

    const wreckCv = ui.canvas(wreck, { label: 'A shape partly dissolved into noise, with the learned denoising direction', height: square, draw(c, w, h) {
      const [X, Y] = P(w, h), th = level(time.value), x = base.map((v, i) => Math.cos(th) * v + Math.sin(th) * eps[i]);
      c.strokeStyle = c.fillStyle = color.get('muted'); c.lineWidth = 1.2;
      const len = Math.min(w, h) / M * .42;
      for (let i = 0; i < spots.length; i += 2) {
        const dx = -field[i], dy = field[i + 1], m = Math.hypot(dx, dy) || 1, k = Math.min(1, m / 1.2) * len, a = X(spots[i]), b = Y(spots[i + 1]), ux = dx / m, uy = dy / m;
        c.beginPath(); c.moveTo(a - ux * k, b - uy * k); c.lineTo(a + ux * k, b + uy * k); c.stroke();
        c.beginPath(); c.moveTo(a + ux * (k + 3), b + uy * (k + 3)); c.lineTo(a + ux * k - uy * 3, b + uy * k + ux * 3); c.lineTo(a + ux * k + uy * 3, b + uy * k - ux * 3); c.fill();
      }
      dots(c, w, h, x, 'neg');
    } });
    const makeCv = ui.canvas(make, { label: 'Points moving from noise to a shape', height: square, draw(c, w, h) {
      const [X, Y] = P(w, h), f = run.f, now = run.x.map((v, i) => run.from[i] + (v - run.from[i]) * f);
      if (show.value === 'x' && !run.done) { c.strokeStyle = color.get('pos'); c.globalAlpha = .35; c.lineWidth = 1; c.beginPath(); for (let i = 0; i < now.length; i += 2) { c.moveTo(X(run.from[i]), Y(run.from[i + 1])); c.lineTo(X(now[i]), Y(now[i + 1])); } c.stroke(); c.globalAlpha = 1; }
      dots(c, w, h, show.value === 'x' ? now : run.clean, 'pos');
    } });
    const made = ui.stats(make, ['step', 'noise left', 'average miss']);
    const planCv = ui.canvas(plan, { label: 'Share of the picture left over time, with sampling steps marked', height: 190, draw(c, w, h) {
      const L = 40, R = w - 10, T = 12, B = h - 24, X = (t) => L + t * (R - L), Y = (t) => B - Math.cos(level(t)) * (B - T);
      c.strokeStyle = color.get('line'); c.fillStyle = color.get('muted'); c.textBaseline = 'middle'; c.textAlign = 'right';
      for (const v of [0, .5, 1]) { const y = B - v * (B - T); c.beginPath(); c.moveTo(L, y); c.lineTo(R, y); c.stroke(); c.fillText(`${v * 100}%`, L - 5, y); }
      c.fillText('noise', R, h - 8); c.textAlign = 'left'; c.fillText('picture', L, h - 8); c.textAlign = 'center'; c.fillText('time', (L + R) / 2, h - 8);
      c.strokeStyle = color.get('ink'); c.lineWidth = 2; c.beginPath(); for (let i = 0; i <= 80; i++) c.lineTo(X(i / 80), Y(i / 80)); c.stroke();
      for (let k = 0; k <= steps.value; k++) { const t = k / steps.value, here = !run.done && k === run.k; c.fillStyle = color.get('pos'); const s = here ? 6 : 2.5; c.fillRect(X(t) - s, Y(t) - s, 2 * s, 2 * s); }
      c.fillStyle = color.get('neg'); c.beginPath(); c.arc(X(time.value), Y(time.value), 6, 0, 7); c.fill();
    } });
    const chart = ui.chart(perf, { label: 'Noise prediction error during training', series: [{ name: 'error', color: 'ink' }, { name: 'average', color: 'pos' }], min: 0, max: 1.2, height: 190 });

    /** The left panel's picture and arrows. */
    function fresh() { base = cloud(shape.value, N); field = model.noise(spots, level(time.value), cls(), guide.value); wreckCv.redraw(); planCv.redraw(); }
    function regenerate() {
      const r = rng(100 + draws++), x = Float32Array.from({ length: 2 * N }, () => r.normal());
      run = { x, from: x, clean: x, k: steps.value, f: 1, wait: 400, r, done: false, trained: model.steps };
      made.set({ step: `0 of ${steps.value}`, 'noise left': '100%' }); makeCv.redraw(); planCv.redraw();
    }
    ui.frames((dt) => {
      if (run.done) { if (loop.value && !document.hidden && (run.wait -= dt) < 0) regenerate(); return; }
      if (run.wait > 0) { run.wait -= dt; return; }
      const each = Math.max(50, 2200 / steps.value);
      if (run.f < 1) { run.f = ui.reducedMotion() ? 1 : Math.min(1, run.f + dt / each); makeCv.redraw(); if (run.f < 1) return; }
      if (run.k > 0) {
        const a = level(run.k / steps.value), b = level((run.k - 1) / steps.value), out = denoise(model, run.x, a, b, { cls: cls(), guide: guide.value, random: method.value === 'ddpm', r: run.r });
        run.from = run.x; run.x = out.x; run.clean = out.clean; run.k--; run.f = 0;
        made.set({ step: `${steps.value - run.k} of ${steps.value}`, 'noise left': `${Math.round(Math.sin(b) * 100)}%` }); planCv.redraw(); return;
      }
      run.done = true; run.wait = 1500; const miss = gap(run.x, base); made.set({ 'average miss': fmt(miss, 2) }); makeCv.redraw(); planCv.redraw();
      if (shape.value === 'smiley' && miss <= 0.1) achieve('smiley');
      if (steps.value <= 8 && miss <= 0.15) achieve('fast');
      if (guide.value === 0 && run.trained >= 300) achieve('mix');
      if (steps.value === 1 && run.trained >= 300) achieve('one');
    });

    let average;
    const reset = () => { model = new Diffusion({ seed }); average = null; chart.clear(); fresh(); regenerate(); };
    reset();
    ui.trainer({ parent: g, stepsPerFrame: 1, restart: () => { seed++; reset(); },
      step() { const l = model.step(); average = average == null ? l : average + (l - average) * Math.max(.02, 1 / model.steps); chart.push({ error: l, average }); return l; },
      onFrame() { if (model.steps % 12 === 0) fresh(); } });
  },
};
