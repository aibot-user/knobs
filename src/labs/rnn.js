import { Embedding, Linear, Optimizer, add, concatLast, crossEntropy, matmul, noGrad, reshape, rng, softmax, tanh, zeros } from '../core/engine.js';

export const TEXTS = {
  rhyme: 'the cat sat on the mat. the dog sat on the log. the frog sat on the dog. the cat ran to the log. the dog ran to the mat. ',
  numbers: 'one two three four five six seven eight nine ten. ten nine eight seven six five four three two one. ',
  hamlet: 'to be, or not to be, that is the question: whether tis nobler in the mind to suffer the slings and arrows of outrageous fortune, or to take arms against a sea of troubles, and by opposing end them. ',
};

/** Turn text into ids. Short texts are repeated so that a training window always fits. */
export function encode(text, least = 80) {
  let chars = [...text.toLowerCase().replace(/\s+/g, ' ')];
  if (new Set(chars).size < 2) return null;
  if (chars.at(-1) !== ' ') chars.push(' ');
  const once = chars; while (chars.length < least) chars = chars.concat(once);
  const vocab = [...new Set(chars)].sort(), index = new Map(vocab.map((c, i) => [c, i]));
  return { vocab, index, ids: chars.map((c) => index.get(c)) };
}

export class CharRNN {
  constructor(vocab, hidden, seed = 1) {
    const r = rng(seed); this.hidden = hidden; this.vocab = vocab;
    this.wx = new Embedding(vocab, hidden, r, 0.3);              // letter → hidden
    this.wh = new Linear(hidden, hidden, r);                     // hidden → hidden: the loop
    this.wy = new Linear(hidden, vocab, r);                      // hidden → scores for the next letter
  }
  get params() { return [this.wx, this.wh, this.wy].flatMap((l) => l.params); }
  start(batch = 1) { return zeros([batch, this.hidden]); }
  step(ids, h) { return tanh(add(this.wx.f(ids), this.wh.f(h))); }
  /** columns: one array of batch ids per time step. Returns every hidden state and every score. */
  run(columns, h = this.start(columns[0].length)) {
    const hs = [], ys = [];
    for (const ids of columns) { h = this.step(ids, h); hs.push(h); ys.push(this.wy.f(h)); }
    return { hs, ys };
  }
}

/** Mean loss over a batch of random windows. Every step in a window is a prediction. */
export function windowLoss(net, ids, length, batch, r) {
  const at = Array.from({ length: batch }, () => r.int(ids.length - length)), cols = [], targets = [];
  for (let t = 0; t < length; t++) cols.push(at.map((s) => ids[s + t]));
  for (const s of at) for (let t = 0; t < length; t++) targets.push(ids[s + t + 1]);
  return crossEntropy(reshape(concatLast(net.run(cols).ys), [batch * length, net.vocab]), targets);
}

/** Size of the gradient that the LAST prediction sends to the hidden state at each earlier step. */
export function gradientReach(net, ids, length) {
  const { hs, ys } = net.run(ids.slice(0, length).map((i) => [i]));
  crossEntropy(ys.at(-1), [ids[length]]).backward();
  net.params.forEach((p) => { p.grad = null; }); // a measurement only: do not disturb training
  return hs.map((h) => Math.hypot(...h.grad));
}

export function sample(net, data, n, temperature, r) {
  return noGrad(() => {
    let h = net.start(), id = data.index.get(' ') ?? 0, out = '';
    for (let i = 0; i < n; i++) {
      h = net.step([id], h);
      const s = net.wy.f(h); s.data.forEach((v, j) => { s.data[j] = v / temperature; });
      const p = softmax(s).data; let u = r(); id = p.length - 1;
      for (let j = 0; j < p.length; j++) { u -= p[j]; if (u <= 0) { id = j; break; } }
      out += data.vocab[id];
    }
    return out;
  });
}

const glyph = (c) => (c === ' ' ? '␣' : c);
const MARKS = [0, 30, 100, 300, 1000, 3000];
const SHOWN = 24;
const OWN = 'she sells sea shells on the sea shore. ', LR = 0.001, WINDOW = 20;

export default {
  id: 'rnn',
  tagline: 'It reads one letter at a time and carries a memory forward. Watch gibberish turn into words.',
  depths: {
    intuition: `<p>Cover all but one letter of a sentence and guess what comes next. It is hard, because one letter says little. Now read from the start and keep a running impression in your head. Guessing gets much easier.</p>
      <p>That running impression is the <b>hidden state</b>: one column of coloured squares for each letter read. The same small network is used at every letter. It mixes the new letter with the previous column to make the next column.</p>
      <p>It is only ever trained to guess the next letter. Spelling and spacing appear because they make that guess better. To write, it guesses a letter, reads its own guess, and carries on.</p>`,
    mechanics: `<p>Each training step takes eight random windows of the text. The network starts each window with an empty memory, predicts every next letter, and is corrected through the whole window. This is <b>backpropagation through time</b>.</p>
      <p>The gradient chart shows the weakness of the design. To correct an early step, blame has to pass back through every step in between, and each one multiplies it by the same loop weights and the slope of tanh. The bars usually shrink: a <b>vanishing gradient</b>. Early letters then teach the network very little. If the multiplications grow instead, the gradient <b>explodes</b>.</p>
      <p><b>Clipping</b> shrinks a sudden large gradient before it is used, so one bad window does less harm. It cannot rescue a learning rate that is far too high, and it does nothing for vanishing. The next lab, LSTM and GRU, deals with that.</p>
      <p>The three supplied texts are tiny, so a good score here means the network has nearly memorised the text. It has not learned English.</p>`,
    maths: `<p>With letter <i>x<sub>t</sub></i>, one update and one prediction are</p><p class="eq">h<sub>t</sub> = tanh(E[x<sub>t</sub>] + h<sub>t−1</sub> W + b)<br>p<sub>t</sub> = softmax(h<sub>t</sub> V + c)</p>
      <p>The loss is the average of −log p<sub>t</sub>[next letter]. Pure guessing over <i>K</i> different letters scores log K, which is the “guessing” figure above the chart.</p>
      <p>The gradient reaching step <i>k</i> from a loss at step <i>T</i> is a product of T − k factors:</p>
      <p class="eq">∂L/∂h<sub>k</sub> = ∂L/∂h<sub>T</sub> · ∏<sub>t=T..k+1</sub> diag(1 − h<sub>t</sub>²) Wᵀ</p><p>Here h is a row of numbers, L is the last loss alone, and the product runs from the latest step back.</p>
      <p>If those factors shrink vectors on average, the product decays exponentially with distance. The bars show ‖∂L/∂h<sub>k</sub>‖ divided by ‖∂L/∂h<sub>T</sub>‖ on a log scale, taken from a real backward pass.</p>`,
  },
  code: `
import torch, torch.nn as nn

class CharRNN(nn.Module):
    def __init__(self, vocab, hidden=32):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.loop = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, vocab)

    def forward(self, ids):                      # ids: [batch, time]
        h = torch.zeros(ids.shape[0], self.loop.in_features)
        scores = []
        for t in range(ids.shape[1]):
            h = torch.tanh(self.embed(ids[:, t]) + self.loop(h))
            scores.append(self.out(h))
        return torch.stack(scores, 1)

net = CharRNN(vocab)
opt = torch.optim.Adam(net.parameters(), lr=0.001)
for x, y in windows:                             # y is x shifted by one letter
    loss = nn.functional.cross_entropy(net(x).flatten(0, 1), y.flatten())
    opt.zero_grad(); loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()`,
  experiments: [
    { id: 'learn', text: 'Choose “Yours”, type at least 40 characters of your own, and get the smoothed loss below 0.5.' },
    { id: 'small', text: 'Get the smoothed loss on the rhyme below 0.8 with 12 hidden units or fewer.' },
    { id: 'vanish', text: 'Make the gradient vanish: lengthen the window until less than 0.1% of it reaches the first letter.' },
    { id: 'break', text: 'Break it: turn clipping off and raise the learning rate until the loss is worse than guessing.' },
  ],
  mount({ stage, ui, achieve, say }) {
    const read = ui.panel(stage, 'Reading, one letter at a time', { wide: true, note: 'Bottom: the letter read. Middle: the memory after reading it, orange positive and blue negative. Top: its best guess for the next letter, solid when it is confident and underlined when it is right. Select a column.' });
    const write = ui.panel(stage, 'What it writes', { note: 'Its own text, with no help. Older attempts stay for comparison.' });
    const next = ui.panel(stage, 'Next letter');
    const reach = ui.panel(stage, 'How far back can it learn?', { note: 'Gradient from the last guess in a training window, measured at each earlier letter. Log scale.' });
    const perf = ui.panel(stage, 'Performance');

    let g = ui.group('Text');
    const kind = ui.select({ key: 'text', label: 'Learn from', options: [['rhyme', 'Rhyme'], ['numbers', 'Numbers'], ['hamlet', 'Hamlet'], ['own', 'Yours']], value: 'rhyme', parent: g }, () => { showOwn(); reset(); });
    const own = ui.text({ key: 'own', label: 'Your text', rows: 3, maxLength: 400, value: OWN, hint: 'It starts again as you type.', parent: g }, () => { if (kind.value === 'own') reset(); });
    const showOwn = () => { own.el.style.display = kind.value === 'own' ? '' : 'none'; }; showOwn();
    g = ui.group('Network');
    const hidden = ui.slider({ key: 'hidden', label: 'Hidden units', min: 4, max: 64, step: 4, value: 32, parent: g }, () => reset());
    const length = ui.slider({ key: 'window', label: 'Letters per window', min: 4, max: 40, step: 1, value: WINDOW, parent: g }, () => measure());
    g = ui.group('Training');
    const lr = ui.slider({ key: 'lr', label: 'Learning rate', min: 0.0003, max: 1, log: true, value: LR, parent: g }, (v) => { opt.lr = v; });
    const clip = ui.toggle({ key: 'clip', label: 'Clip large gradients', value: true, parent: g }, (v) => { opt.clip = v ? 1 : 0; });
    const trainAt = g;
    g = ui.group('Look closer');
    const at = ui.slider({ key: 'at', label: 'Column', min: 1, max: SHOWN, step: 1, value: 12, parent: g }, () => { readCv.redraw(); nextCv.redraw(); });
    const heat = ui.slider({ key: 'temp', label: 'Boldness of writing', min: 0.2, max: 2, step: 0.1, value: 0.6, hint: 'Temperature. Low plays safe, high takes risks.', parent: g }, () => { latest = sample(net, data, 60, heat.value, rng(5)); paintLog(); });

    let data, net, opt, r, seed = 1, steps = 0, smooth = null, log = [], latest = '', probe, norms = [], tick = 0;
    const readCv = ui.canvas(read, { label: 'Hidden state of the network after each letter, with its guess for the next letter', height: (w) => Math.max(230, Math.min(330, w * 0.42)), draw: drawRead, onPointer: (e) => { if (e.type === 'down' || (e.type === 'move' && e.down)) at.set(Math.max(1, Math.min(SHOWN, Math.floor(e.x / readCv.w * SHOWN) + 1))); } });
    const list = ui.el('ol', { style: 'list-style:none;margin:0;padding:0;font:13px/1.45 ui-monospace,Menlo,Consolas,monospace' }); write.append(list);
    const nextCv = ui.canvas(next, { label: 'Probability of each possible next letter at the selected column', height: 230, draw: drawNext });
    const reachCv = ui.canvas(reach, { label: 'Gradient size at each step of the window, relative to the last step', height: 210, draw: drawReach });
    const stats = ui.stats(perf, ['smoothed loss', 'guessing', 'weights']);
    const chart = ui.chart(perf, { label: 'Training loss', series: [{ name: 'loss', color: 'ink' }], min: 0 });

    function reset() {
      data = encode(kind.value === 'own' ? own.value : TEXTS[kind.value]);
      say(data ? '' : 'Your text needs at least two different letters, so the rhyme is being used for now.');
      data ??= encode(TEXTS.rhyme);
      net = new CharRNN(data.vocab.length, hidden.value, seed); r = rng(seed + 50);
      opt = new Optimizer(net.params, { lr: lr.value, clip: clip.value ? 1 : 0 });
      steps = 0; smooth = null; log = []; chart.clear();
      stats.set({ 'smoothed loss': '–', guessing: Math.log(data.vocab.length), weights: String(net.params.reduce((n, p) => n + p.size, 0)) });
      inspect(); measure();
    }
    /** Read a fixed stretch of the text with the current weights. */
    function inspect() {
      probe = noGrad(() => { const { hs, ys } = net.run(data.ids.slice(0, SHOWN).map((i) => [i])); return { h: hs.map((x) => x.data), p: ys.map((y) => softmax(y).data) }; });
      latest = sample(net, data, 60, heat.value, rng(5 + steps)); // a new roll each time, so it is not one lucky sample
      if (MARKS.includes(steps) && log.at(-1)?.steps !== steps) log.push({ steps, text: latest });
      paintLog(); readCv.redraw(); nextCv.redraw();
    }
    function measure() { norms = gradientReach(net, data.ids, length.value); reachCv.redraw(); }
    function paintLog() {
      const row = (head, text) => ui.el('li', { style: 'padding:5px 0;border-bottom:1px solid var(--line);overflow-wrap:anywhere' }, ui.el('span', { style: 'color:var(--muted)' }, head), ui.el('div', { style: 'white-space:pre-wrap' }, text));
      list.replaceChildren(row(`now, step ${steps}`, latest), ...log.slice(-4).reverse().map((x) => row(`step ${x.steps}`, x.text)));
    }
    function step() {
      const L = windowLoss(net, data.ids, length.value, 8, r), v = L.item(); L.backward(); opt.step(); steps++;
      smooth = smooth == null ? v : 0.95 * smooth + 0.05 * v; chart.push({ loss: v });
      if (MARKS.includes(steps)) inspect();
      return v;
    }

    function drawRead(c, w, h) {
      const cw = w / SHOWN, top = 26, bottom = 26, H = net.hidden, ch = (h - top - bottom) / H, sel = at.value - 1, gap = Math.max(2, cw * 0.22);
      c.textAlign = 'center'; c.textBaseline = 'middle'; c.font = `${Math.min(17, cw * 1.05)}px ui-monospace, Menlo, monospace`;
      for (let t = 0; t < SHOWN; t++) {
        const x = t * cw, m = x + cw / 2;
        for (let i = 0; i < H; i++) { c.fillStyle = ui.color.diverge(probe.h[t][i]); c.fillRect(x + gap / 2, top + i * ch, cw - gap, Math.ceil(ch)); }
        c.fillStyle = ui.color.get('ink'); c.fillText(glyph(data.vocab[data.ids[t]]), m, h - 11);
        const p = probe.p[t]; let best = 0; p.forEach((v, i) => { if (v > p[best]) best = i; });
        c.globalAlpha = 0.25 + 0.75 * p[best]; c.fillText(glyph(data.vocab[best]), m, 10); c.globalAlpha = 1;
        if (best === data.ids[t + 1]) c.fillRect(m - 4, 20, 8, 2); // correct guess: underlined, not only coloured
      }
      c.strokeStyle = ui.color.get('ink'); c.lineWidth = 2; c.strokeRect(sel * cw + 1, 1, cw - 2, h - 2);
    }
    function drawNext(c, w, h) {
      const t = at.value - 1, p = probe.p[t], truth = data.ids[t + 1], order = [...p.keys()].sort((a, b) => p[b] - p[a]).slice(0, 7), rh = (h - 26) / order.length;
      const so = data.ids.slice(Math.max(0, t - 15), t + 1).map((i) => data.vocab[i]).join('');
      c.textBaseline = 'middle'; c.textAlign = 'left'; c.fillStyle = ui.color.get('muted'); c.fillText(`after “${so.trimStart()}”`, 0, 9);
      order.forEach((i, k) => {
        const y = 24 + k * rh, L = 26, R = w - 52;
        c.fillStyle = ui.color.get('ink'); c.textAlign = 'center'; c.fillText(glyph(data.vocab[i]), 10, y + rh / 2);
        c.fillStyle = ui.color.get(i === truth ? 'good' : 'muted'); c.fillRect(L, y + 3, Math.max(1, p[i] * (R - L)), rh - 6);
        c.fillStyle = ui.color.get('ink'); c.textAlign = 'left'; c.fillText(`${Math.round(p[i] * 100)}%${i === truth ? ' ✓' : ''}`, L + p[i] * (R - L) + 6, y + rh / 2);
      });
    }
    function drawReach(c, w, h) {
      const n = norms.length, last = norms.at(-1) || 1, L = 54, T = 24, B = h - 22, bw = (w - L) / n, low = -6;
      c.textBaseline = 'middle'; c.textAlign = 'right';
      for (const [e, s] of [[0, '100%'], [-2, '1%'], [-4, '0.01%'], [-6, '.0001%']]) { const y = T + e / low * (B - T); c.strokeStyle = ui.color.get('line'); c.beginPath(); c.moveTo(L, y); c.lineTo(w, y); c.stroke(); c.fillStyle = ui.color.get('muted'); c.fillText(s, L - 5, y); }
      norms.forEach((v, t) => {
        const e = Math.max(low, Math.min(0.12, Math.log10(v / last + 1e-30))), y = T + e / low * (B - T);
        c.fillStyle = ui.color.get('ink'); c.fillRect(L + t * bw + 1, y, Math.max(1, bw - 2), B - y);
        c.fillStyle = ui.color.get('muted'); c.textAlign = 'center'; if (bw > 7) c.fillText(glyph(data.vocab[data.ids[t]]), L + (t + .5) * bw, h - 9);
      });
      c.fillStyle = ui.color.get('ink'); c.textAlign = 'left'; c.fillText(`first letter gets ${ui.fmt(norms[0] / last * 100, 2)}%`, L, 8);
    }

    reset();
    ui.trainer({ step, parent: trainAt, stepsPerFrame: 1, restart: () => { seed++; reset(); }, onFrame() {
      stats.set({ 'smoothed loss': smooth }); if (tick++ % 12) return;
      inspect(); measure();
      const mine = own.value.trim();
      if (kind.value === 'own' && mine.length >= 40 && mine !== OWN.trim() && steps > 60 && smooth < 0.5) achieve('learn');
      if (kind.value === 'rhyme' && steps > 60 && smooth < 0.8 && hidden.value <= 12) achieve('small');
      if (length.value > WINDOW && norms[0] / norms.at(-1) < 1e-3) achieve('vanish');
      if (!clip.value && lr.value > LR && steps > 20 && smooth > Math.log(data.vocab.length) * 1.1) achieve('break');
    } });
  },
};
