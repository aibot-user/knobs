import { Tensor, Optimizer, rng } from '../core/engine.js';
import { color, fmt } from '../core/ui.js';

const R = 2; // every map covers [-2, 2]²
/** f: height, g: slope. start: a drop point that makes a good race. Every surface has its lowest value at 0. */
export const SURFACES = {
  bowl: { f: (x, y) => 0.5 * (x * x + y * y), g: (x, y) => [x, y], start: [-1.6, 1.3] },
  ravine: { f: (x, y) => 0.1 * x * x + 2 * y * y, g: (x, y) => [0.2 * x, 4 * y], start: [-1.8, 0.9] },
  saddle: { f: (x, y) => 0.5 * x * x - 0.5 * y * y + 0.125 * y ** 4 + 0.5, g: (x, y) => [x, -y + 0.5 * y ** 3], start: [-1.6, 0.02] },
  valleys: { f: (x, y) => 0.3 * (x * x + y * y) + 0.35 * (2 - Math.cos(4 * x) - Math.cos(4 * y)), g: (x, y) => [0.6 * x + 1.4 * Math.sin(4 * x), 0.6 * y + 1.4 * Math.sin(4 * y)], start: [-1.75, 1.1] },
};
export const KINDS = [['sgd', 'SGD'], ['momentum', 'Momentum'], ['rmsprop', 'RMSProp'], ['adam', 'Adam']];

/** One ball rolling with one optimiser. */
export class Runner {
  constructor(kind, x, y, lr) { this.p = new Tensor([x, y], [2], true); this.opt = new Optimizer([this.p], { kind, lr }); this.kind = kind; this.path = [[x, y]]; this.lost = false; this.arrived = 0; }
  get x() { return this.p.data[0]; } get y() { return this.p.data[1]; }
  step(S, noise, r) {
    if (this.lost) return;
    const [gx, gy] = S.g(this.x, this.y);
    this.p.grad = Float32Array.of(gx + noise * r.normal(), gy + noise * r.normal()); this.opt.step();
    if (!(Math.hypot(this.x, this.y) < 50)) this.lost = true; else { this.path.push([this.x, this.y]); if (!this.arrived && S.f(this.x, this.y) < 0.01) this.arrived = this.path.length - 1; }
  }
  loss(S) { return this.lost ? Infinity : S.f(this.x, this.y); }
}

function marker(c, i, x, y, r = 7) {
  c.beginPath();
  if (i === 0) c.arc(x, y, r, 0, 7); else if (i === 1) c.rect(x - r * .9, y - r * .9, r * 1.8, r * 1.8);
  else if (i === 2) { c.moveTo(x, y - r * 1.2); c.lineTo(x + r * 1.15, y + r * .85); c.lineTo(x - r * 1.15, y + r * .85); c.closePath(); }
  else { c.moveTo(x, y - r * 1.3); c.lineTo(x + r * 1.3, y); c.lineTo(x, y + r * 1.3); c.lineTo(x - r * 1.3, y); c.closePath(); }
  c.fillStyle = color.cat(i); c.fill(); c.strokeStyle = color.get('panel'); c.lineWidth = 1.5; c.stroke();
}

export default {
  id: 'descent',
  tagline: 'Learning is walking downhill in fog. These four walkers start at the same spot and take different steps.',
  depths: {
    intuition: `<p>Picture the map as hilly ground. A position is one setting of a model’s weights, and the height is how wrong the model is there. Training means finding low ground when all you can feel is the slope under your feet.</p>
      <p><b>SGD</b> steps straight downhill, further when it is steep. <b>Momentum</b> is a heavy ball that keeps some of its speed. <b>RMSProp</b> and <b>Adam</b> adjust their stride in each direction separately, so gentle slopes are not ignored just because another direction is steep.</p>
      <p>Click anywhere on the map to drop all four and race them. The best walker depends on the ground, and that is the point.</p>`,
    mechanics: `<p>All four get the same learning rate, but it does not mean the same thing to each. For SGD it multiplies the slope. For Adam and RMSProp it is roughly the length of each step in each direction, whatever the slope. So a rate that suits one may be hopeless for another, and in practice each is tuned on its own.</p>
      <p>RMSProp often leaps ahead at the start. Its running average of the slope begins at zero, so its first steps are up to ten times longer. Adam corrects for this.</p>
      <ul><li><b>Ravine:</b> steep across, gentle along. SGD must keep its rate small to avoid bouncing off the walls, and then crawls along the floor.</li>
      <li><b>Saddle:</b> flat in the middle, downhill two ways. A small slope gives SGD a small step, so it lingers.</li>
      <li><b>Many valleys:</b> any walker can settle in a dip that is not the lowest. Momentum or noise can carry it out.</li></ul>
      <p>Real training estimates the slope from a small batch of data, so the slope is noisy. The noise slider imitates that with random numbers added to the true slope. A real model has millions of directions rather than two, so treat the map as a guide to behaviour, not a photograph.</p>`,
    maths: `<p>With gradient g and learning rate η, at each step:</p>
      <p class="eq">SGD: θ ← θ − η g</p><p class="eq">Momentum: m ← 0.9 m + g;  θ ← θ − η m</p>
      <p class="eq">RMSProp: v ← 0.99 v + 0.01 g²;  θ ← θ − η g / √v</p>
      <p class="eq">Adam: m ← 0.9 m + 0.1 g;  v ← 0.999 v + 0.001 g²;  θ ← θ − η m̂ / √v̂</p>
      <p>where m̂ = m / (1 − 0.9<sup>t</sup>) and v̂ = v / (1 − 0.999<sup>t</sup>) correct for starting at zero, and t counts steps. RMSProp has no such correction: its first step is η g / √(0.01 g²) = 10 η in each direction. Real code also adds a tiny number to each √v so that it never divides by zero.</p>
      <p><b>When does SGD blow up?</b> Along a direction with curvature λ, each step multiplies the distance to the bottom by (1 − ηλ). It grows if η &gt; 2/λ. The ravine’s walls have λ = 4, so SGD fails there above η = 0.5.</p>`,
  },
  code: `
import torch

def ravine(p):
    return 0.1 * p[0]**2 + 2 * p[1]**2

p = torch.tensor([-1.8, 0.9], requires_grad=True)
opt = torch.optim.Adam([p], lr=0.03)
# or: SGD([p], lr=0.03), SGD([p], lr=0.03, momentum=0.9), RMSprop([p], lr=0.03)

for step in range(600):
    loss = ravine(p)
    opt.zero_grad()
    loss.backward()
    opt.step()`,
  experiments: [
    { id: 'ravine', text: 'In the ravine, tune the learning rate until SGD gets below 0.01 within 60 steps.' },
    { id: 'saddle', text: 'On the saddle, have another walker reach the bottom while SGD is still above 0.4.' },
    { id: 'deepest', text: 'In many valleys, start near a corner and get any walker to settle in the lowest dip, in the centre. A higher learning rate or some noise can help.' },
    { id: 'fling', text: 'Break it: make SGD fly off the map.' },
  ],
  mount({ stage, ui, achieve, say }) {
    const map = ui.panel(stage, 'The map', { note: 'Click to drop the four walkers. Each band of shading is one level; the cross marks a lowest point.' });
    const hill = ui.panel(stage, 'The same ground from the side', { note: 'Drag to turn it.' });
    const perf = ui.panel(stage, 'Height over time', { wide: true, note: 'Log scale: each gridline is ten times lower. Flat and high up means stuck. The chart stops at 10⁻⁶.' });

    let g = ui.group('Ground');
    const kind = ui.select({ key: 'map', label: 'Surface', options: [['bowl', 'Bowl'], ['ravine', 'Ravine'], ['saddle', 'Saddle'], ['valleys', 'Valleys']], value: 'ravine', parent: g }, () => { const [x, y] = SURFACES[kind.value].start; sx.set(x, true); sy.set(y, true); grid = null; drop(); });
    const sx = ui.slider({ key: 'x', label: 'Start x', min: -R, max: R, step: 0.01, value: SURFACES[kind.value].start[0], parent: g }, () => drop());
    const sy = ui.slider({ key: 'y', label: 'Start y', min: -R, max: R, step: 0.01, value: SURFACES[kind.value].start[1], parent: g }, () => drop());
    const turn = ui.slider({ key: 'turn', label: 'View angle', min: 0, max: 360, step: 1, value: 30, format: (v) => `${Math.round(v)}°`, parent: g }, () => hillCv.redraw());
    g = ui.group('Walkers');
    const lr = ui.slider({ key: 'lr', label: 'Learning rate', min: 0.001, max: 2, log: true, value: 0.03, parent: g }, () => drop());
    const noise = ui.slider({ key: 'noise', label: 'Slope noise', min: 0, max: 3, step: 0.05, value: 0, hint: 'Imitates training on small batches.', parent: g }, () => drop());

    let runners = [], hist = [], r = rng(1), steps = 0, grid = null, drag = null;
    const S = () => SURFACES[kind.value], N = 72;
    /** Heights on an (N+1)² lattice, scaled 0..1 with a square root so that low ground shows detail. */
    const heights = () => { if (grid) return grid; const v = new Float32Array((N + 1) ** 2); let top = 0; for (let i = 0; i < v.length; i++) top = Math.max(top, v[i] = Math.max(0, S().f((i % (N + 1)) / N * 2 * R - R, Math.floor(i / (N + 1)) / N * 2 * R - R))); for (let i = 0; i < v.length; i++) v[i] = Math.sqrt(v[i] / top); return (grid = { v, top }); };

    const mapCv = ui.canvas(map, { label: 'Contour map of the loss surface with four optimiser paths', height: (w) => Math.min(w, 420), draw: drawMap, onPointer(e) {
      if (e.type === 'down') { const c = (v) => +Math.max(-R, Math.min(R, v)).toFixed(2); sx.set(c(e.x / mapCv.w * 2 * R - R), true); sy.set(c(R - e.y / mapCv.h * 2 * R), true); drop(); }
    } });
    const hillCv = ui.canvas(hill, { label: 'The loss surface in three dimensions with the four walkers on it', height: (w) => Math.min(w, 420), draw: drawHill, onPointer(e) {
      if (e.type === 'down') drag = [e.x, turn.value]; else if (e.type === 'move' && e.down && drag) { turn.value = ((drag[1] + (e.x - drag[0]) * 0.6) % 360 + 360) % 360; hillCv.redraw(); } else if (e.type === 'up' && drag) { turn.set(Math.round(turn.value), true); drag = null; }
    } });
    const stats = ui.stats(perf, KINDS.map((k) => k[1]));
    [...stats.el.querySelectorAll('dt')].forEach((dt, i) => { const m = document.createElement('span'); m.textContent = ['●', '■', '▲', '◆'][i] + ' '; m.style.color = `var(--c${i})`; dt.prepend(m); });
    const lossCv = ui.canvas(perf, { label: 'Height of each walker at every step, log scale', height: 180, draw: drawLoss });

    const X = (x, w) => (x + R) / (2 * R) * w, Y = (y, h) => (R - y) / (2 * R) * h;
    function drawMap(c, w, h) {
      const n = 144, off = document.createElement('canvas'); off.width = off.height = n; const og = off.getContext('2d'), im = og.createImageData(n, n);
      const top = heights().top; // contour bands: 14 steps from ink (low) to panel (high)
      for (let i = 0; i < n * n; i++) { const t = Math.sqrt(Math.max(0, S().f((i % n + .5) / n * 2 * R - R, R - (Math.floor(i / n) + .5) / n * 2 * R)) / top); im.data.set([...color.seqRGB((1 - Math.floor(t * 14) / 13) * 0.5), 255], i * 4); }
      og.putImageData(im, 0, 0); c.drawImage(off, 0, 0, w, h);
      c.strokeStyle = color.get('ink'); c.lineWidth = 2;
      for (const [mx, my] of kind.value === 'saddle' ? [[0, Math.SQRT2], [0, -Math.SQRT2]] : [[0, 0]]) { const a = X(mx, w), b = Y(my, h); c.beginPath(); c.moveTo(a - 6, b); c.lineTo(a + 6, b); c.moveTo(a, b - 6); c.lineTo(a, b + 6); c.stroke(); }
      runners.forEach((u, i) => {
        for (const [style, lw] of [[color.get('panel'), 4.5], [color.cat(i), 2.2]]) { c.strokeStyle = style; c.lineWidth = lw; c.lineJoin = 'round'; c.beginPath(); u.path.forEach(([x, y]) => c.lineTo(X(x, w), Y(y, h))); c.stroke(); }
      });
      runners.forEach((u, i) => { const [x, y] = u.path.at(-1); marker(c, i, X(x, w), Y(y, h)); });
    }
    function drawHill(c, w, h) {
      const { v, top } = heights(), a = turn.value / 57.2958, ca = Math.cos(a), sa = Math.sin(a), k = w / (2 * R * 1.5), M = 36, st = N / M;
      const P = (x, y, z) => { const px = x * ca - y * sa, py = x * sa + y * ca; return [w / 2 + px * k, h * 0.7 - py * k * 0.45 - z * h * 0.4, py]; };
      const at = (i, j) => { const z = v[j * st * (N + 1) + i * st]; return P(i / M * 2 * R - R, j / M * 2 * R - R, z * z); };
      const pts = []; for (let j = 0; j <= M; j++) for (let i = 0; i <= M; i++) pts.push(at(i, j));
      const quads = []; for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) { const o = j * (M + 1) + i, q = [pts[o], pts[o + 1], pts[o + M + 2], pts[o + M + 1]]; quads.push([q, q[0][2] + q[2][2], v[j * st * (N + 1) + i * st]]); }
      quads.sort((p, q) => q[1] - p[1]);
      c.lineWidth = 0.6;
      for (const [q, , z] of quads) { c.fillStyle = color.seq((1 - z) * 0.5); c.strokeStyle = color.seq((1 - z) * 0.5 + 0.12); c.beginPath(); q.forEach((p) => c.lineTo(p[0], p[1])); c.closePath(); c.fill(); c.stroke(); }
      const on = ([x, y]) => (Math.abs(x) <= R && Math.abs(y) <= R ? P(x, y, Math.max(0, S().f(x, y)) / top) : null);
      runners.forEach((u, i) => { c.strokeStyle = color.cat(i); c.lineWidth = 2; c.beginPath(); let pen = false; for (const p of u.path) { const q = on(p); if (q) pen ? c.lineTo(q[0], q[1]) : c.moveTo(q[0], q[1]); pen = !!q; } c.stroke(); });
      runners.forEach((u, i) => { const q = on(u.path.at(-1)); if (q) marker(c, i, q[0], q[1] - 3); });
    }
    function drawLoss(c, w, h) {
      const L = 44, B = h - 18, T = 8, lo = -6, hi = 1, Yv = (v) => B - (Math.max(lo, Math.min(hi, Math.log10(Math.max(v, 1e-9)))) - lo) / (hi - lo) * (B - T), n = Math.max(60, hist.length - 1);
      c.textBaseline = 'middle'; c.lineWidth = 1;
      for (let e = lo; e <= hi; e++) { c.strokeStyle = color.get('line'); c.beginPath(); c.moveTo(L, Yv(10 ** e)); c.lineTo(w, Yv(10 ** e)); c.stroke(); if (e % 2 === 0) { c.fillStyle = color.get('muted'); c.textAlign = 'right'; c.fillText(e === 0 ? '1' : e > -4 ? String(10 ** e) : `10${e === -6 ? '⁻⁶' : '⁻⁴'}`, L - 6, Yv(10 ** e)); } }
      c.textAlign = 'right'; c.fillStyle = color.get('muted'); c.fillText(`${steps} steps`, w, h - 6);
      runners.forEach((_, i) => { c.strokeStyle = color.cat(i); c.lineWidth = 2; c.beginPath(); let last = null; hist.forEach((row, t) => { if (Number.isFinite(row[i])) c.lineTo(...(last = [L + t / n * (w - L - 10), Yv(row[i])])); }); c.stroke(); if (last) marker(c, i, last[0], last[1], 4.5); });
    }

    function drop() {
      r = rng(7 + steps); steps = 0; say('');
      runners = KINDS.map(([k]) => new Runner(k, sx.value, sy.value, lr.value)); hist = [runners.map((u) => u.loss(S()))];
      trainer?.play(); if (trainer) trainer.steps = 0; show();
    }
    function show() {
      stats.set(Object.fromEntries(runners.map((u, i) => [KINDS[i][1], u.lost ? 'gone' : fmt(u.loss(S()), 2)]))); mapCv.redraw(); hillCv.redraw(); lossCv.redraw();
      const sgd = runners[0], L = runners.map((u) => u.loss(S()));
      if (kind.value === 'ravine' && noise.value === 0 && Math.abs(sx.value) >= 1 && sgd.arrived && sgd.arrived <= 60) achieve('ravine');
      if (kind.value === 'saddle' && L[0] > 0.4 && L[0] < 1e3 && runners.slice(1).some((u) => u.arrived)) achieve('saddle');
      if (kind.value === 'valleys' && Math.abs(sx.value) > 1 && Math.abs(sy.value) > 1 && runners.some((u, i) => u.arrived && hist.length > 30 && hist.slice(-30).every((row) => row[i] < 0.5))) achieve('deepest'); // below 0.5 only the central dip remains
      if (sgd.lost) { achieve('fling'); say('SGD left the map: its steps were too long, so it overshot further and further. A lower learning rate keeps it on.'); }
    }
    let trainer = null; drop();
    trainer = ui.trainer({ parent: g, stepsPerFrame: 1, maxSteps: 600, step() { const s = S(); runners.forEach((u) => u.step(s, noise.value, r)); steps++; hist.push(runners.map((u) => u.loss(s))); return 0; }, onFrame: show, restart: () => drop() });
  },
};
