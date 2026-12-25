import { Tensor, Optimizer, matmul, add, mse, op, relu, rng, sigmoid, tanh, tensor } from '../core/engine.js';
import { color, contrast, fmt } from '../core/ui.js';

/** A hard yes/no. Its slope is zero everywhere, so no gradient gets back through it. */
const step = (a) => op(a.data.map((v) => (v > 0 ? 1 : 0)), a.shape, [a], () => { a.g(); }); // passes back zeros
// f: the activation. off/on: the outputs we ask for. cut: the weighted sum at which the answer flips.
export const ACT = {
  step: { f: step, js: (z) => (z > 0 ? 1 : 0), off: 0, on: 1, cut: 0 },
  sigmoid: { f: sigmoid, js: (z) => 1 / (1 + Math.exp(-z)), off: 0, on: 1, cut: 0 },
  tanh: { f: tanh, js: Math.tanh, off: -1, on: 1, cut: 0 },
  relu: { f: relu, js: (z) => Math.max(0, z), off: 0, on: 1, cut: 0.5 },
};

/** Sixteen points in [-1, 1]²; c is the class, 1 or 0. */
export function makePoints(kind, seed = 3) {
  const r = rng(seed), out = [];
  for (let i = 0; i < 16; i++) {
    const a = i % 2, b = (i >> 1) % 2;
    if (kind === 'sides') { const c = i % 2; out.push({ x: (c ? 0.42 : -0.4) + r.normal() * 0.17, y: (c ? -0.3 : 0.34) + r.normal() * 0.17, c }); continue; }
    const c = kind === 'and' ? a & b : kind === 'or' ? a | b : a ^ b;
    out.push({ x: (a ? 0.6 : -0.6) + r.normal() * 0.08, y: (b ? 0.6 : -0.6) + r.normal() * 0.08, c });
  }
  return out.map((p) => ({ ...p, x: Math.max(-0.95, Math.min(0.95, p.x)), y: Math.max(-0.95, Math.min(0.95, p.y)) }));
}

/** One neuron: output = activation(w1·x + w2·y + b). */
export class Neuron {
  constructor(w1, w2, b) { this.w = new Tensor([w1, w2], [2, 1], true); this.b = new Tensor([b], [1], true); this.opt = new Optimizer([this.w, this.b], { kind: 'sgd' }); }
  z(p) { return this.w.data[0] * p.x + this.w.data[1] * p.y + this.b.data[0]; }
  /** One full-batch gradient step on squared error. Returns the loss before the step. */
  train(points, act, lr) {
    const A = ACT[act], x = tensor(points.flatMap((p) => [p.x, p.y]), [points.length, 2]);
    const loss = mse(A.f(add(matmul(x, this.w), this.b)), tensor(points.map((p) => (p.c ? A.on : A.off)), [points.length, 1]));
    loss.backward(); this.opt.lr = lr; this.opt.step(); return loss.item();
  }
  loss(points, act) { const A = ACT[act]; return points.reduce((s, p) => s + (A.js(this.z(p)) - (p.c ? A.on : A.off)) ** 2, 0) / points.length; }
  accuracy(points, act) { return points.filter((p) => (this.z(p) > ACT[act].cut) === !!p.c).length / points.length; }
}

export default {
  id: 'neuron',
  tagline: 'Multiply, add, squash. That is all a neuron does, and it draws one straight line.',
  depths: {
    intuition: `<p>A neuron is a small vote counter. Each input gets a <b>weight</b>: how much it matters, and in which direction. The <b>bias</b> is a head start, for or against. Add it all up, and a positive total means “orange”. A white cross marks a point on the wrong side.</p>
      <p>Seen as a picture, that vote is a straight line across the square. The arrow is the pair of weights. It always points towards the orange side, at a right angle to the line. Turning the arrow turns the line; the bias slides the line without turning it.</p>
      <p>Choose a point to see its own sum worked out. Drag points around, and the arithmetic follows.</p>
      <p>One straight line is also the limit. In XOR, opposite corners belong together, and no single line can do that. The best it can do is three corners out of four. This is why we need networks.</p>`,
    mechanics: `<p>The neuron computes <b>z = w₁x + w₂y + b</b> and passes z through an <b>activation</b>:</p>
      <ul><li><b>step</b> answers yes or no. It cannot be trained by gradients, because a flat curve has no slope to follow.</li>
      <li><b>sigmoid</b> is a softened step from 0 to 1.</li><li><b>tanh</b> is the same shape from −1 to 1.</li><li><b>relu</b> passes positive sums through and blocks the rest.</li></ul>
      <p>Pressing Train measures the squared gap between the output and the wanted answer over all 16 points, then moves both weights and the bias a little downhill. Doubling both weights and the bias together leaves the line where it is. It only makes the change from blue to orange sharper, so the neuron sounds more certain. (With relu the line does shift a little, because its cut-off is not 0.)</p>
      <p>For relu we call an output above 0.5 “orange”, so its line sits where z = 0.5 rather than 0.</p>`,
    maths: `<p class="eq">output = φ(w·x + b)</p><p>Here x stands for the whole input, (x, y). The boundary is every x where w·x + b = 0 (0.5 for relu here). It is perpendicular to w, at distance |b| / ‖w‖ from the centre (|0.5 − b| / ‖w‖ for relu).</p>
      <p>With wanted answers t over n points:</p><p class="eq">L = (1/n) Σ (φ(z) − t)²</p><p class="eq">∂L/∂w = (2/n) Σ (φ(z) − t) · φ′(z) · x</p>
      <p>For the step, φ′(z) = 0 wherever it is defined, so the whole sum is zero.</p>
      <p><b>Why XOR fails.</b> Put its corners at (±1, ±1). Orange needs z &gt; 0 at (1, −1) and (−1, 1); adding those two gives 2b &gt; 0. Blue needs z &lt; 0 at (1, 1) and (−1, −1); adding those gives 2b &lt; 0. Both cannot be true.</p>`,
  },
  code: `
import torch

w = torch.tensor([1.0, 2.0], requires_grad=True)
b = torch.tensor([0.5], requires_grad=True)
opt = torch.optim.SGD([w, b], lr=0.5)

for step in range(300):
    out = torch.sigmoid(x @ w + b)      # x: [16, 2]
    loss = ((out - target) ** 2).mean()  # target: [16], 0 or 1
    opt.zero_grad()
    loss.backward()
    opt.step()`,
  experiments: [
    { id: 'hand', text: 'Get all 16 points right on “Two sides” by hand, without pressing Train.' },
    { id: 'wrong', text: 'Get every single point wrong. How far is that from being right?' },
    { id: 'xor', text: 'Give XOR 300 training steps. Then take over by hand: can one line get 12 of the 16 points right?' },
    { id: 'flat', text: 'Break it: train with the step activation for 60 steps and see what moves.' },
  ],
  mount({ stage, ui, achieve, say }) {
    const plane = ui.panel(stage, 'The line it draws', { note: 'Move the weights and bias until circles sit on orange and squares on blue. You can drag the points too.' });
    const sum = ui.panel(stage, 'The sum for the ringed point', { note: 'Orange pushes towards yes, blue towards no.' });
    const perf = ui.panel(stage, 'Performance', { wide: true });

    let g = ui.group('The neuron');
    const touched = () => { neuron.w.data[0] = w1.value; neuron.w.data[1] = w2.value; neuron.b.data[0] = b.value; steps = 0; trainer.pause(); paint();
      const a = neuron.accuracy(pts, act.value); if (a < 0.8) helped = false; // the learner has undone the training
      if (kind.value === 'sides' && !moved && !helped && a === 1) achieve('hand');
      if (kind.value === 'xor' && !moved && tried && a >= 0.75) achieve('xor'); };
    const w1 = ui.slider({ key: 'w1', label: 'Weight on x (w₁)', min: -8, max: 8, step: 0.1, value: 1, parent: g }, touched);
    const w2 = ui.slider({ key: 'w2', label: 'Weight on y (w₂)', min: -8, max: 8, step: 0.1, value: 2, parent: g }, touched);
    const b = ui.slider({ key: 'b', label: 'Bias (b)', min: -8, max: 8, step: 0.1, value: 0.5, parent: g }, touched);
    const act = ui.select({ key: 'act', label: 'Activation', options: ['step', 'sigmoid', 'tanh', 'relu'], value: 'sigmoid', parent: g }, () => { steps = 0; chart.clear(); say(''); paint(); });
    g = ui.group('Points');
    const kind = ui.select({ key: 'data', label: 'Pattern', options: [['sides', 'Two sides'], ['and', 'AND'], ['or', 'OR'], ['xor', 'XOR']], value: 'sides', parent: g }, () => { pts = makePoints(kind.value); moved = tried = false; steps = 0; chart.clear(); say(''); paint(); });
    const pick = ui.slider({ key: 'point', label: 'Ringed point', min: 1, max: 16, step: 1, value: 4, hint: 'With the picture focused, arrow keys move this point.', parent: g }, () => paint());
    g = ui.group('Training');
    const lr = ui.slider({ key: 'lr', label: 'Learning rate', min: 0.01, max: 10, log: true, value: 0.5, parent: g });

    let pts = makePoints(kind.value), moved = false, steps = 0, held = false, helped = false, tried = false; // helped: training set the line; tried: XOR has had its 300 steps
    const neuron = new Neuron(w1.value, w2.value, b.value);
    const cv = ui.canvas(plane, { label: 'Square split by the neuron’s line, with sixteen points and the weight arrow', height: (w) => Math.min(w, 420), draw: drawPlane, onPointer(e) {
      const x = e.x / cv.w * 2 - 1, y = 1 - e.y / cv.h * 2;
      if (e.type === 'down') { let best = 1e9; pts.forEach((p, i) => { const d = Math.hypot(p.x - x, p.y - y); if (d < best) { best = d; pick.value = i + 1; } }); held = best < 0.25; if (held) pick.set(pick.value); }
      else if (e.type === 'move' && e.down && held) move(x, y);
      else if (e.type === 'up') held = false;
    } });
    cv.el.tabIndex = 0; cv.el.setAttribute('role', 'application');
    cv.el.addEventListener('keydown', (e) => { const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key]; if (d) { e.preventDefault(); const p = pts[pick.value - 1]; move(p.x + d[0] * 0.05, p.y + d[1] * 0.05); } });
    const sumCv = ui.canvas(sum, { label: 'Bars adding w1 times x, w2 times y and the bias, then the activation curve', height: (w) => Math.min(Math.max(w, 330), 420), draw: drawSum });
    const stats = ui.stats(perf, ['right', 'loss', 'steps']);
    const chart = ui.chart(perf, { label: 'Loss and share of points right during training', series: [{ name: 'loss', color: 'ink' }, { name: 'share right', color: 'good' }], min: 0, height: 140 });

    function move(x, y) { const c = (v) => Math.max(-0.97, Math.min(0.97, v)); Object.assign(pts[pick.value - 1], { x: c(x), y: c(y) }); moved = true; paint(); }
    function paint() {
      const a = neuron.accuracy(pts, act.value);
      stats.set({ right: `${Math.round(a * pts.length)} of ${pts.length}`, loss: neuron.loss(pts, act.value), steps: String(steps) });
      cv.redraw(); sumCv.redraw(); if (a === 0) achieve('wrong');
    }

    function drawPlane(c, w, h) {
      const res = 44, A = ACT[act.value], [a1, a2] = neuron.w.data, bias = neuron.b.data[0];
      const off = document.createElement('canvas'); off.width = off.height = res; const og = off.getContext('2d'), im = og.createImageData(res, res);
      for (let i = 0; i < res * res; i++) { const o = A.js(a1 * ((i % res + .5) / res * 2 - 1) + a2 * (1 - (Math.floor(i / res) + .5) / res * 2) + bias); im.data.set([...color.divergeRGB(Math.max(-1, Math.min(1, A.off ? o : o * 2 - 1)) * 0.6), 255], i * 4); }
      og.putImageData(im, 0, 0); c.imageSmoothingEnabled = act.value !== 'step'; c.drawImage(off, 0, 0, w, h);
      const X = (x) => (x + 1) / 2 * w, Y = (y) => (1 - y) / 2 * h, n = Math.hypot(a1, a2);
      c.strokeStyle = c.fillStyle = color.get('ink');
      if (n > 0.01) {
        const d = (A.cut - bias) / n, ux = a1 / n, uy = a2 / n, px = ux * d, py = uy * d; // foot of the perpendicular from the centre
        c.lineWidth = 2.5; c.beginPath(); c.moveTo(X(px - uy * 4), Y(py + ux * 4)); c.lineTo(X(px + uy * 4), Y(py - ux * 4)); c.stroke();
        if (Math.abs(px) < 1 && Math.abs(py) < 1) {
          const L = Math.min(0.6, 0.1 + n * 0.08), tx = X(px + ux * L), ty = Y(py + uy * L), t = Math.atan2(ty - Y(py), tx - X(px));
          c.beginPath(); c.moveTo(X(px), Y(py)); c.lineTo(tx, ty); c.stroke();
          c.beginPath(); c.moveTo(tx + 5 * Math.cos(t), ty + 5 * Math.sin(t)); c.lineTo(tx + 11 * Math.cos(t + 2.5), ty + 11 * Math.sin(t + 2.5)); c.lineTo(tx + 11 * Math.cos(t - 2.5), ty + 11 * Math.sin(t - 2.5)); c.fill();
        }
      }
      pts.forEach((p, i) => {
        const x = X(p.x), y = Y(p.y), ok = (neuron.z(p) > A.cut) === !!p.c;
        c.beginPath(); if (p.c) c.arc(x, y, 7, 0, 7); else c.rect(x - 6.5, y - 6.5, 13, 13);
        c.fillStyle = color.get(p.c ? 'pos' : 'neg'); c.fill(); c.lineWidth = 1.5; c.strokeStyle = color.get('paper'); c.stroke();
        if (!ok) { c.strokeStyle = '#fff'; c.lineWidth = 2; c.beginPath(); c.moveTo(x - 3.5, y - 3.5); c.lineTo(x + 3.5, y + 3.5); c.moveTo(x + 3.5, y - 3.5); c.lineTo(x - 3.5, y + 3.5); c.stroke(); }
        if (i === pick.value - 1) { c.strokeStyle = color.get('ink'); c.lineWidth = 2.5; c.beginPath(); c.arc(x, y, 14, 0, 7); c.stroke(); }
      });
      c.fillStyle = color.get('ink'); c.textBaseline = 'alphabetic'; c.textAlign = 'right'; c.fillText('x →', w - 8, h - 8); c.textAlign = 'left'; c.fillText('↑ y', 8, 18);
    }

    function drawSum(c, w, h) {
      const A = ACT[act.value], p = pts[pick.value - 1], [a1, a2] = neuron.w.data, bias = neuron.b.data[0], z = neuron.z(p), out = A.js(z);
      const parts = [[`w₁·x = ${fmt(a1, 2)} × ${fmt(p.x, 2)}`, a1 * p.x], [`w₂·y = ${fmt(a2, 2)} × ${fmt(p.y, 2)}`, a2 * p.y], ['bias', bias]];
      const ink = color.get('ink'), muted = color.get('muted'), row = 34, mid = w * 0.5;
      let run = 0, m = 1; for (const [, v] of parts) { run += v; m = Math.max(m, Math.abs(run)); } m = Math.max(m, Math.abs(z));
      const X = (v) => mid + v / m * (w * 0.5 - 6);
      c.textBaseline = 'middle'; run = 0;
      const bar = (i, from, to, label, v, strong) => {
        const y = i * row; c.fillStyle = ink; c.textAlign = 'left'; c.font = `${strong ? 700 : 400} 12px ui-monospace, Menlo, Consolas, monospace`; c.fillText(label, 0, y + 7); c.textAlign = 'right'; c.fillText(fmt(v, 3), w, y + 7);
        c.fillStyle = color.get(v >= 0 ? 'pos' : 'neg'); c.fillRect(Math.min(X(from), X(to)), y + 15, Math.max(1.5, Math.abs(X(to) - X(from))), 12);
      };
      parts.forEach(([label, v], i) => { bar(i, run, run + v, label, v); run += v; });
      c.strokeStyle = color.get('line'); c.lineWidth = 1; c.beginPath(); c.moveTo(0, 3 * row + .5); c.lineTo(w, 3 * row + .5); c.stroke();
      c.translate(0, 5); bar(3, 0, z, 'z = sum', z, true); c.translate(0, -5);
      c.strokeStyle = muted; c.setLineDash([2, 3]); c.beginPath(); c.moveTo(mid + .5, 14); c.lineTo(mid + .5, 4 * row); c.stroke(); c.setLineDash([]);
      // the activation curve, with this point on it
      const T = 4 * row + 34, B = h - 18, span = Math.max(4, Math.abs(z) * 1.15), lo = Math.min(-0.05, A.off), hi = Math.max(1, act.value === 'relu' ? span : 1);
      const GX = (v) => mid + v / span * (w * 0.5 - 6), GY = (v) => B - (v - lo) / (hi - lo) * (B - T);
      c.strokeStyle = color.get('line'); c.beginPath(); c.moveTo(0, GY(0)); c.lineTo(w, GY(0)); c.moveTo(mid, T); c.lineTo(mid, B); c.stroke();
      c.strokeStyle = ink; c.lineWidth = 2; c.beginPath(); for (let i = 0; i <= 200; i++) { const v = (i / 200 * 2 - 1) * span; c.lineTo(GX(v), GY(A.js(v))); } c.stroke();
      c.setLineDash([3, 3]); c.lineWidth = 1.2; c.beginPath(); c.moveTo(GX(z), GY(0)); c.lineTo(GX(z), GY(out)); c.stroke(); c.setLineDash([]);
      const yes = z > A.cut; c.fillStyle = color.get(yes ? 'pos' : 'neg'); c.beginPath(); c.arc(GX(z), GY(out), 6, 0, 7); c.fill();
      c.fillStyle = ink; c.textAlign = 'left'; c.font = '700 12px ui-monospace, Menlo, Consolas, monospace'; c.fillText(`${act.value}(z) = ${fmt(out, 3)} → ${yes ? 'orange' : 'blue'}, ${yes === !!p.c ? 'right' : 'wrong'}`, 0, T - 18);
      c.fillStyle = muted; c.font = '12px ui-monospace, Menlo, Consolas, monospace'; c.textAlign = 'right'; c.fillText('z →', w, B + 10);
    }

    // While training, move the sliders without rewriting the address every frame.
    const mirror = (save) => [[w1, neuron.w.data[0]], [w2, neuron.w.data[1]], [b, neuron.b.data[0]]].forEach(([s, v]) => {
      if (save) s.set(+v.toFixed(3), true); s.value = v; s.el.querySelector('input').value = v; s.el.querySelector('output').textContent = fmt(v);
    });
    const trainer = ui.trainer({ parent: g, stepsPerFrame: 1, autoplay: false, maxSteps: 1200,
      step() { const l = neuron.train(pts, act.value, lr.value); steps++; helped = true; chart.push({ loss: l, 'share right': neuron.accuracy(pts, act.value) }); return l; },
      restart() { const r = rng(Date.now()); neuron.w.data.set([r.normal() * 1.5, r.normal() * 1.5]); neuron.b.data[0] = r.normal() * 0.5; steps = 0; helped = false; chart.clear(); },
      onFrame() {
        mirror(!trainer.playing); paint();
        if (act.value === 'step' && steps >= 60) { achieve('flat'); say('Nothing moved. The step is flat on both sides, so its slope is zero and training has no direction to follow.'); }
        if (kind.value === 'xor' && !moved && steps >= 300 && act.value !== 'step' && !tried) { tried = true; say(`After 300 steps the line gets ${Math.round(neuron.accuracy(pts, act.value) * 16)} of 16 right. Now move the weights and bias by hand and look for 12.`); }
      } });
    const pause = trainer.pause; trainer.pause = () => { const was = trainer.playing; pause(); if (was) mirror(true); };
    paint();
  },
};
