import { Tensor, add, matmul, mul, randn, relu, rng, sigmoid, square, sum, tanh } from '../core/engine.js';
import { color, fmt } from '../core/ui.js';

/** Run L = (tanh(w·x + b) − y)² on the real engine. Returns every node's value and gradient. */
export function run({ x, w, b, y }) {
  const t = Object.fromEntries(Object.entries({ x, w, b, y }).map(([k, v]) => [k, new Tensor([v], [1], true)]));
  t.m = mul(t.w, t.x); t.z = add(t.m, t.b); t.a = tanh(t.z); t.e = add(t.a, mul(t.y, -1)); t.L = square(t.e); t.L.backward();
  return { v: Object.fromEntries(Object.keys(t).map((k) => [k, t[k].item()])), g: Object.fromEntries(Object.keys(t).map((k) => [k, t[k].grad[0]])) };
}
export const lossAt = (i) => (Math.tanh(i.w * i.x + i.b) - i.y) ** 2;

const ACTS = { none: (x) => x, tanh, sigmoid, relu };
/**
 * A real stack of layers, 32 neurons wide. Returns the size (root mean square) of the loss gradient
 * arriving at each layer's output, first layer first, divided by the size at the last layer.
 */
export function gradientSizes(depth, act, scale, skip = false, seed = 4) {
  const r = rng(seed), W = 32, layers = Array.from({ length: depth }, () => randn([W, W], r, scale / Math.sqrt(W)));
  let h = randn([4, W], r); h.requiresGrad = true; const outs = [];
  for (const w of layers) { const f = ACTS[act](matmul(h, w)); h = skip ? add(h, f) : act === 'none' ? add(f, 0) : f; outs.push(h); }
  sum(mul(h, randn([4, W], r))).backward();
  const rms = outs.map((o) => { let s = 0; for (const g of o.g()) s += g * g; return Math.sqrt(s / o.size); });
  return rms.map((v) => v / rms.at(-1));
}

const NODES = { x: 'x', w: 'w', b: 'b', y: 'target', m: 'w × x', z: '+ b', a: 'tanh', e: '− target', L: 'square' };
const EDGES = [['x', 'm'], ['w', 'm'], ['m', 'z'], ['b', 'z'], ['z', 'a'], ['a', 'e'], ['y', 'e'], ['e', 'L']];
const FORWARD = ['m', 'z', 'a', 'e', 'L'];
// Backward stages: which node hands its gradient to which inputs.
const BACK = [['L', ['e']], ['e', ['a', 'y']], ['a', ['z']], ['z', ['m', 'b']], ['m', ['w', 'x']]];
const LAST = FORWARD.length + BACK.length;
const n2 = (v) => fmt(v, 3);
const par = (v) => (v < 0 ? `(${n2(v)})` : n2(v));

/** Plain-language record of each stage, using the real numbers. */
export function ledger({ v, g }) {
  const f = { m: `w × x = ${par(v.w)} × ${par(v.x)} = ${n2(v.m)}`, z: `add the bias: ${par(v.m)} + ${par(v.b)} = ${n2(v.z)}`, a: `tanh(${n2(v.z)}) = ${n2(v.a)}`, e: `subtract the target: ${par(v.a)} − ${par(v.y)} = ${n2(v.e)}`, L: `square it: loss = ${n2(v.L)}` };
  const slope = { e: ['2 × error', 2 * v.e, 'L'], a: ['1', 1, 'e'], y: ['−1', -1, 'e'], z: ['1 − tanh²', 1 - v.a ** 2, 'a'], m: ['1', 1, 'z'], b: ['1', 1, 'z'], w: ['x', v.x, 'm'], x: ['w', v.w, 'm'] };
  const name = { e: 'error', a: 'tanh output', y: 'target', z: 'sum', m: 'w × x', b: 'b', w: 'w', x: 'x' };
  return [...FORWARD.map((k) => [f[k]]), ...BACK.map(([, to]) => to.map((k) => { const [t, s, from] = slope[k]; return `${name[k]}: incoming ${n2(g[from])} × local slope ${/x|w|error|tanh/.test(t) ? `${t}, ${n2(s)}` : t.replace('-', '−')} = ${n2(g[k])}`; }))];
}

export default {
  id: 'backprop',
  tagline: 'Run the sum forwards, then pass the blame backwards. One multiplication at a time.',
  depths: {
    intuition: `<p>The neuron made a guess and the guess was off. Which knob should change, and by how much? Backpropagation answers for every knob in a single sweep.</p>
      <p>Going <b>forward</b>, each box takes numbers in and passes one number on, until the last box says how wrong we were. Going <b>backward</b>, each box is told “the loss changes this much when <i>you</i> change” and works out the same statement for whatever fed it. It only needs its own small rule. No box ever sees the whole network.</p>
      <p>The second number in each box is that statement: its <b>gradient</b>. Orange means raising this number raises the loss. Blue means raising it lowers the loss.</p>
      <p>The bottom chart shows the catch. Pass a message through many layers and it is multiplied many times, so it can fade to nothing or grow out of control.</p>`,
    mechanics: `<p>Each step backwards is <b>incoming gradient × local slope</b>:</p>
      <table><tr><th>Box</th><th>Local slope</th></tr><tr><td>multiply w × x</td><td>for w it is x; for x it is w</td></tr><tr><td>add the bias</td><td>1: passes the gradient on unchanged</td></tr><tr><td>tanh</td><td>1 − tanh²: near 0 when the output is near ±1</td></tr><tr><td>subtract the target</td><td>1 for the output, −1 for the target</td></tr><tr><td>square</td><td>2 × error</td></tr></table>
      <p>The <b>nudge check</b> tests the claim. The gradient predicts how the loss changes if we move one input slightly. The prediction is the straight line; the truth is the curve. They agree for small nudges and part for large ones, which is why learning takes small steps. The same comparison, automated, tests the engine behind this site.</p>
      <p>The <b>deep stack</b> is a real network of 32-neuron layers with random, untrained weights. At <b>weight scale</b> 1 a typical weight is 1/√32, which keeps signals about the same size when there is no activation. A <b>skip connection</b> adds each layer’s input to its output, giving the gradient a path with a slope of 1. Skips do not cure exploding: try relu with skips at scale 1. Then try smaller weights.</p>`,
    maths: `<p>For L = (a − y)², a = tanh(z), z = wx + b, the chain rule gives</p>
      <p class="eq">∂L/∂w = ∂L/∂a · ∂a/∂z · ∂z/∂w = 2(a − y) · (1 − a²) · x</p>
      <p>The nudge check is the first-order Taylor expansion:</p><p class="eq">L(w + δ) − L(w) = δ · ∂L/∂w + O(δ²)</p>
      <p>Through N layers h<sub>l</sub> = φ(h<sub>l−1</sub>W<sub>l</sub>), the gradient is multiplied by N matrices, last layer first:</p>
      <p class="eq">∂L/∂h<sub>0</sub> = ∂L/∂h<sub>N</sub> · Π<sub>l=N…1</sub> diag(φ′<sub>l</sub>) W<sub>l</sub><sup>T</sup></p>
      <p>If each factor scales length by about s, the total is about s<sup>N</sup>: 0.5<sup>30</sup> ≈ 10<sup>−9</sup> and 1.5<sup>30</sup> ≈ 190,000. For sigmoid, φ′ is never above 0.25, so at weight scale 1 each layer shrinks the gradient at least fourfold or so.</p>`,
  },
  code: `
import torch

x, y = torch.tensor(1.5), torch.tensor(-0.5)
w = torch.tensor(0.8, requires_grad=True)
b = torch.tensor(-0.3, requires_grad=True)

a = torch.tanh(w * x + b)      # forward
loss = (a - y) ** 2
loss.backward()                # backward

print(w.grad)                  # 2 * (a - y) * (1 - a**2) * x = 1.78`,
  experiments: [
    { id: 'zero', text: 'Bring the loss to zero (below 0.001). What do the gradients do?' },
    { id: 'stuck', text: 'Get stuck: loss above 1 while the gradient on w is under 0.01.' },
    { id: 'fooled', text: 'Fool the slope: find a nudge where the loss moves the opposite way to the prediction.' },
    { id: 'explode', text: 'Break it: make the first layer’s gradient 1,000 times the last layer’s.' },
    { id: 'deep', text: 'Go 40 or more layers deep and keep the first layer within 10 times of the last, either way.' },
  ],
  mount({ stage, ui, achieve }) {
    const graph = ui.panel(stage, 'One neuron, box by box', { wide: true, note: 'Upper number: value, computed forwards. Lower number: gradient, computed backwards.' });
    const check = ui.panel(stage, 'Nudge check', { note: 'Dashed line: what the gradient predicts. Curve: what the loss does. Green dot: where you are now.' });
    const steps = ui.panel(stage, 'What just happened');
    const deep = ui.panel(stage, 'Gradient reaching each layer of a deep stack', { wide: true, note: 'Relative to the last layer. Log scale: each gridline is 1,000 times.' });

    let g = ui.group('Walk through');
    let at = ui.reducedMotion() ? LAST : 0, playing = !ui.reducedMotion(), clock = 0;
    const [play] = ui.buttons([{ label: 'Pause', primary: true, onClick: () => { if (at >= LAST) at = 0; playing = !playing; clock = 0; paint(); } },
      { label: 'Back', onClick: () => { playing = false; at = Math.max(0, at - 1); paint(); } }, { label: 'Next', onClick: () => { playing = false; at = Math.min(LAST, at + 1); paint(); } }], g);
    g = ui.group('Numbers in');
    const S = {};
    for (const [k, label, min, max, value] of [['x', 'Input x', -3, 3, 1.5], ['w', 'Weight w', -3, 3, 0.8], ['b', 'Bias b', -3, 3, -0.3], ['y', 'Target', -1, 1, -0.5]]) S[k] = ui.slider({ key: k, label, min, max, step: 0.01, value, parent: g }, () => update());
    g = ui.group('Nudge check');
    const which = ui.select({ key: 'which', label: 'Nudge', options: ['w', 'b', 'x'], value: 'w', parent: g }, () => update());
    const nudge = ui.slider({ key: 'nudge', label: 'By how much', min: -2, max: 2, step: 0.01, value: -0.4, parent: g }, () => update());
    g = ui.group('Deep stack');
    const depth = ui.slider({ key: 'depth', label: 'Layers', min: 2, max: 60, step: 1, value: 30, parent: g }, () => stack());
    const act = ui.select({ key: 'act', label: 'Activation', options: ['none', 'tanh', 'sigmoid', 'relu'], value: 'sigmoid', parent: g }, () => stack());
    const scale = ui.slider({ key: 'scale', label: 'Weight scale', min: 0.1, max: 4, step: 0.05, value: 1, parent: g }, () => stack());
    const skip = ui.toggle({ key: 'skip', label: 'Skip connections', value: false, parent: g }, () => stack());

    let R, sizes, lines;
    const inputs = () => Object.fromEntries(Object.entries(S).map(([k, s]) => [k, s.value]));
    const tall = (w) => w < 560;
    const graphCv = ui.canvas(graph, { label: 'Computation graph from inputs to loss, with values and gradients', height: (w) => (tall(w) ? 480 : 250), draw: drawGraph });
    const nstats = ui.stats(check, ['predicted', 'actual']);
    const checkCv = ui.canvas(check, { label: 'Loss curve against the nudged input, with its tangent', height: 230, draw: drawCheck });
    const list = ui.el('ol', { style: 'margin:8px 0 0;padding-left:26px;font-size:13.5px;line-height:1.45', 'aria-live': 'off' }); steps.append(list);
    const dstats = ui.stats(deep, ['first layer ÷ last layer', 'verdict']);
    const deepCv = ui.canvas(deep, { label: 'Gradient size at each layer, log scale', height: 200, draw: drawDeep });

    function update() {
      const i = inputs(); R = run(i); lines = ledger(R);
      const predicted = R.g[which.value] * nudge.value, actual = lossAt({ ...i, [which.value]: i[which.value] + nudge.value }) - lossAt(i);
      nstats.set({ predicted: signed(predicted), actual: signed(actual) });
      if (R.v.L < 0.001) achieve('zero');
      if (R.v.L > 1 && Math.abs(R.g.w) < 0.01) achieve('stuck');
      if (predicted * actual < 0 && Math.abs(predicted) > 0.01 && Math.abs(actual) > 0.01) achieve('fooled');
      paint(); checkCv.redraw();
    }
    const signed = (v) => (v > 0 ? '+' : '') + n2(v);
    function paint() {
      play.textContent = playing ? 'Pause' : at >= LAST ? 'Replay' : 'Play';
      list.replaceChildren(...lines.map((l, i) => { const li = ui.el('li', { style: `visibility:${i < at ? 'visible' : 'hidden'};font-weight:${i === at - 1 ? 700 : 400}` }); l.forEach((t, k) => li.append(k ? ui.el('br') : '', t)); return li; }));
      graphCv.redraw();
    }
    function stack() {
      sizes = gradientSizes(depth.value, act.value, scale.value, skip.value); const q = sizes[0], ok = q >= 0.1 && q <= 10;
      dstats.set({ 'first layer ÷ last layer': Number.isFinite(q) ? n2(q) : '–', verdict: Number.isNaN(q) ? 'signal died' : ok ? 'healthy' : q < 0.1 ? 'vanishing' : 'exploding' });
      if (q > 1000) achieve('explode'); if (ok && depth.value >= 40) achieve('deep');
      deepCv.redraw();
    }

    function place(w, h) {
      const P = {}, bw = tall(w) ? Math.min(104, (w - 34) / 2) : Math.min(104, (w - 5 * 18) / 6), bh = 66;
      if (tall(w)) { const L = bw / 2 + 1, C = w - bw / 2 - 1, Y = (i) => 34 + i * (h - 68) / 5; Object.assign(P, { x: [L, Y(0)], w: [C, Y(0)], m: [C, Y(1)], b: [L, Y(1)], z: [C, Y(2)], a: [C, Y(3)], y: [L, Y(3)], e: [C, Y(4)], L: [C, Y(5)] }); }
      else { const X = (i) => bw / 2 + 1 + i * (w - bw - 2) / 5; Object.assign(P, { x: [X(0), 46], w: [X(0), 124], m: [X(1), 85], z: [X(2), 85], b: [X(1), 205], a: [X(3), 85], y: [X(3), 205], e: [X(4), 85], L: [X(5), 85] }); }
      return { P, bw, bh };
    }
    function drawGraph(c, w, h) {
      const { P, bw, bh } = place(w, h), ink = color.get('ink'), muted = color.get('muted');
      const nf = Math.min(at, 5), nb = Math.max(0, at - 5), hasV = (k) => !FORWARD.includes(k) || FORWARD.indexOf(k) < nf;
      const got = new Set(nb || at >= 5 ? ['L'] : []); BACK.slice(0, nb).forEach(([, to]) => to.forEach((k) => got.add(k)));
      const nowF = at > 0 && at <= 5 ? FORWARD[at - 1] : null, nowB = nb ? BACK[nb - 1] : null;
      const rim = (a, b) => { const dx = b[0] - a[0], dy = b[1] - a[1], t = Math.min(Math.abs(bw / 2 / (dx || 1e-9)), Math.abs(bh / 2 / (dy || 1e-9))); return [a[0] + dx * t, a[1] + dy * t]; };
      for (const [a, b] of EDGES) {
        const back = nowB && nowB[0] === b && nowB[1].includes(a), fwd = nowF === b; let p = rim(P[a], P[b]), q = rim(P[b], P[a]); if (back) [p, q] = [q, p];
        c.strokeStyle = c.fillStyle = back ? color.get(R.g[a] >= 0 ? 'pos' : 'neg') : fwd ? ink : muted; c.lineWidth = back || fwd ? 3.5 : 1.2;
        const t = Math.atan2(q[1] - p[1], q[0] - p[0]); c.beginPath(); c.moveTo(...p); c.lineTo(q[0] - 6 * Math.cos(t), q[1] - 6 * Math.sin(t)); c.stroke();
        c.beginPath(); c.moveTo(...q); c.lineTo(q[0] - 10 * Math.cos(t - .45), q[1] - 10 * Math.sin(t - .45)); c.lineTo(q[0] - 10 * Math.cos(t + .45), q[1] - 10 * Math.sin(t + .45)); c.fill();
      }
      c.textAlign = 'center'; c.textBaseline = 'middle';
      for (const k in NODES) {
        const [x, y] = P[k], l = x - bw / 2, t = y - bh / 2, on = nowF === k || nowB?.[1].includes(k);
        c.fillStyle = color.get(FORWARD.includes(k) ? 'panel' : 'paper'); c.fillRect(l, t, bw, bh);
        c.strokeStyle = on ? ink : muted; c.lineWidth = on ? 2.5 : 1; c.strokeRect(l + .5, t + .5, bw - 1, bh - 1);
        c.fillStyle = muted; c.font = '12px ui-monospace, Menlo, Consolas, monospace'; c.fillText(k === 'L' && bw > 90 ? 'square = loss' : NODES[k], x, t + 12);
        c.fillStyle = ink; c.font = '700 15px ui-monospace, Menlo, Consolas, monospace'; c.fillText(hasV(k) ? n2(R.v[k]) : '?', x, t + 31);
        c.font = '13px ui-monospace, Menlo, Consolas, monospace'; if (got.has(k)) { c.fillStyle = color.get(R.g[k] >= 0 ? 'pos' : 'neg'); c.fillText(`${R.g[k] >= 0 ? '▲' : '▼'} ${n2(R.g[k])}`, x, t + 51); }
      }
    }
    function drawCheck(c, w, h) {
      const i = inputs(), k = which.value, c0 = i[k], span = 2.4, L0 = R.v.L, s = R.g[k], f = (d) => lossAt({ ...i, [k]: c0 + d }); let hi = 0.1;
      for (let j = 0; j <= 100; j++) hi = Math.max(hi, f((j / 50 - 1) * span)); hi *= 1.1;
      const lo = -hi * 0.15, X = (d) => w / 2 + d / span * (w / 2), Y = (v) => h - 18 - (v - lo) / (hi - lo) * (h - 24), ink = color.get('ink');
      c.strokeStyle = color.get('line'); c.beginPath(); c.moveTo(0, Y(0)); c.lineTo(w, Y(0)); c.stroke();
      c.save(); c.beginPath(); c.rect(0, 0, w, h - 16); c.clip();
      c.strokeStyle = ink; c.lineWidth = 2.5; c.beginPath(); for (let j = 0; j <= 160; j++) { const d = (j / 80 - 1) * span; c.lineTo(X(d), Y(f(d))); } c.stroke();
      c.strokeStyle = color.get(s >= 0 ? 'pos' : 'neg'); c.lineWidth = 2; c.setLineDash([6, 4]); c.beginPath(); c.moveTo(X(-span), Y(L0 - s * span)); c.lineTo(X(span), Y(L0 + s * span)); c.stroke(); c.setLineDash([]);
      const d = nudge.value; c.lineWidth = 3; c.beginPath(); c.moveTo(X(d), Y(f(d))); c.lineTo(X(d), Y(L0 + s * d)); c.strokeStyle = color.get('muted'); c.stroke();
      const dot = (x, y, fill) => { c.beginPath(); c.arc(x, y, 6, 0, 7); c.fillStyle = fill; c.fill(); c.strokeStyle = ink; c.lineWidth = 2; c.stroke(); };
      dot(X(d), Y(L0 + s * d), color.get('panel')); dot(X(d), Y(f(d)), ink); dot(X(0), Y(L0), color.get('good')); c.restore();
      c.fillStyle = color.get('muted'); c.textBaseline = 'alphabetic'; c.textAlign = 'left'; c.fillText('loss', 0, 12); c.textAlign = 'center'; c.fillText(`${k} = ${n2(c0)}`, w / 2, h - 3); c.textAlign = 'right'; c.fillText(`${k} →`, w, h - 3);
    }
    function drawDeep(c, w, h) {
      const L = 48, B = h - 20, T = 8, ex = sizes.map((v) => Math.max(-30, Math.min(30, Math.log10(v || 1e-30)))), lo = Math.min(-3, Math.floor(Math.min(...ex) / 3) * 3), hi = Math.max(3, Math.ceil(Math.max(...ex) / 3) * 3);
      const Y = (e) => B - (e - lo) / (hi - lo) * (B - T), n = sizes.length, bw = (w - L) / n, every = hi - lo > 21 ? 6 : 3;
      c.textBaseline = 'middle'; c.textAlign = 'right';
      for (let e = lo; e <= hi; e += 3) { c.strokeStyle = color.get(e ? 'line' : 'ink'); c.lineWidth = 1; c.beginPath(); c.moveTo(L, Y(e)); c.lineTo(w, Y(e)); c.stroke(); if (e % every === 0) { c.fillStyle = color.get('muted'); c.fillText(e ? `1e${String(e).replace('-', '−')}` : '1', L - 6, Y(e)); } }
      ex.forEach((e, i) => { c.fillStyle = color.get(Math.abs(e) <= 1 ? 'good' : e > 0 ? 'pos' : 'neg'); const y = Y(e), y0 = Y(0); c.fillRect(L + i * bw + 1, Math.min(y, y0) - (Math.abs(y - y0) < 2 ? 1 : 0), Math.max(1, bw - 2), Math.max(2, Math.abs(y - y0))); });
      c.fillStyle = color.get('muted'); c.textAlign = 'left'; c.fillText('first layer', L, h - 7); c.textAlign = 'right'; c.fillText('last layer', w, h - 7);
    }

    update(); stack();
    ui.frames((dt) => { if (!playing) return; clock += dt; if (clock < 1100) return; clock = 0; at++; if (at >= LAST) playing = false; paint(); });
  },
};
