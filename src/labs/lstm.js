import { Linear, Optimizer, add, crossEntropy, matmul, mul, noGrad, rng, sigmoid, sliceLast, softmax, tanh, tensor, zeros } from '../core/engine.js';

export const SYMBOLS = ['A', 'B', 'C', 'D'], NOISE = ['w', 'x', 'y', 'z'];
export const GATES = { rnn: [], gru: ['keep', 'reset'], lstm: ['forget', 'input', 'output'] };

/** One recurrent layer of the chosen kind, then a 4-way answer from the final hidden state. */
export class Cell {
  constructor(kind, hidden, seed = 1, keepBias = 1) {
    const r = rng(seed), parts = { rnn: 1, gru: 3, lstm: 4 }[kind];
    this.kind = kind; this.hidden = hidden;
    this.x = new Linear(8, parts * hidden, r); this.h = new Linear(hidden, parts * hidden, r, { bias: false }); this.y = new Linear(hidden, 4, r);
    if (kind !== 'rnn') this.x.b.data.fill(keepBias, 0, hidden); // the first gate decides what survives
  }
  get params() { return [this.x, this.h, this.y].flatMap((l) => l.params); }
  /** xs: one [batch, 8] tensor per step. trace, if given, collects { state, gates... } per step. */
  f(xs, trace) {
    const H = this.hidden, part = (t, i) => sliceLast(t, i * H, (i + 1) * H), not = (t) => add(mul(t, -1), 1);
    let h = zeros([xs[0].shape[0], H]), c = h;
    for (const x of xs) {
      const a = this.x.f(x);
      if (this.kind === 'gru') {
        const u = matmul(h, this.h.w), keep = sigmoid(add(part(a, 0), part(u, 0))), reset = sigmoid(add(part(a, 1), part(u, 1)));
        const fresh = tanh(add(part(a, 2), mul(reset, part(u, 2))));
        h = add(mul(keep, h), mul(not(keep), fresh));
        trace?.push({ state: h.data, keep: keep.data, reset: reset.data });
      } else {
        const z = add(a, this.h.f(h));
        if (this.kind === 'rnn') { h = tanh(z); trace?.push({ state: h.data }); continue; }
        const forget = sigmoid(part(z, 0)), input = sigmoid(part(z, 1)), output = sigmoid(part(z, 2)), fresh = tanh(part(z, 3));
        c = add(mul(forget, c), mul(input, fresh));
        h = mul(output, tanh(c));
        trace?.push({ state: c.data, forget: forget.data, input: input.data, output: output.data });
      }
    }
    return this.y.f(h);
  }
}

/** First a symbol to remember, then `gap` random distractions. */
export function makeBatch(gap, n, r, first = null) {
  const y = Array.from({ length: n }, () => first ?? r.int(4)), ids = [];
  const xs = Array.from({ length: gap + 1 }, (_, t) => {
    const d = new Float32Array(n * 8), row = y.map((s) => (t ? 4 + r.int(4) : s));
    row.forEach((s, b) => { d[b * 8 + s] = 1; }); ids.push(row); return tensor(d, [n, 8]);
  });
  return { xs, y, ids };
}
export function trainStep(cell, opt, { xs, y }) {
  const z = cell.f(xs), L = crossEntropy(z, y); let right = 0;
  y.forEach((c, b) => { const v = z.data.subarray(b * 4, b * 4 + 4); if (v[c] === Math.max(...v)) right++; });
  const loss = L.item(); L.backward(); opt.step(); return { loss, acc: right / y.length };
}
/** A hand-set LSTM cell: a symbol worth +1 arrives at step 0, then noise. Gates are numbers you choose. */
export function handCell({ forget, first, later, output }, steps = 30, seed = 4) {
  const r = rng(seed), out = []; let c = 0;
  for (let t = 0; t < steps; t++) { const x = t ? Math.max(-1, Math.min(1, r.normal() * 0.6)) : 1; c = forget * c + (t ? later : first) * x; out.push({ x, c, h: output * Math.tanh(c) }); }
  return out;
}

const GAP = 30, KINDS = ['rnn', 'gru', 'lstm'], NAME = { rnn: 'RNN', gru: 'GRU', lstm: 'LSTM' };

export default {
  id: 'lstm',
  tagline: 'A plain RNN overwrites its memory at every step. Gates let a network choose what to keep.',
  depths: {
    intuition: `<p>All three networks play the same game. They see one letter, A to D, then a stretch of random distractions. At the end they must say which letter came first. Blind guessing scores 25%.</p>
      <p>A plain RNN rewrites its whole memory at every step, like a message whispered down a line of people. An LSTM writes the message on a card and passes the card along. <b>Gates</b> decide when to write on the card, when to wipe it, and when to read it out.</p>
      <p>The plain RNN is not hopeless. Some random starts happen to preserve the letter, and then it wins. In our checks at these default settings it reached 95% within 350 steps on 1 of 6 starts, while the GRU and LSTM did so on all 6. Press Restart and keep score yourself.</p>
      <p>Nobody sets those gates. Each is a small layer with its own weights, learned with everything else. Use the hand-set cell to feel what they have to learn.</p>`,
    mechanics: `<p>A gate gives a number from 0 (closed) to 1 (open) for every memory unit.</p>
      <table><tr><th>LSTM gate</th><th>Question it answers</th></tr><tr><td>Forget</td><td>How much of the old memory stays? 1 keeps it all, despite the name.</td></tr><tr><td>Input</td><td>How much of the new content is written?</td></tr><tr><td>Output</td><td>How much of the memory is shown to the rest of the network?</td></tr></table>
      <p>A <b>GRU</b> has two gates and no separate memory cell. One gate handles both sides: whatever is not kept is replaced. (It is labelled “keep” here; papers call it the update gate, and some define it the other way round.) The reset gate decides how much of the past to use when writing new content.</p>
      <p>The starting bias matters. If the keep gates start nearly closed, the memory is almost wiped at every step, hardly any gradient reaches the first letter, and the network never finds out that remembering would help.</p>
      <p>All three networks see the same data and have the same number of hidden units. The LSTM therefore has about four times the RNN’s recurrent weights, and the GRU three times.</p>`,
    maths: `<p>With [·] for a separate linear layer of x<sub>t</sub> and h<sub>t−1</sub> in each line, the LSTM is</p>
      <p class="eq">f = σ[·] &nbsp; i = σ[·] &nbsp; o = σ[·]<br>c<sub>t</sub> = f ⊙ c<sub>t−1</sub> + i ⊙ tanh[·]<br>h<sub>t</sub> = o ⊙ tanh(c<sub>t</sub>)</p>
      <p>Along the direct path through the cell,</p><p class="eq">∂c<sub>T</sub>/∂c<sub>0</sub> ≈ ∏ f<sub>t</sub></p>
      <p>With f = 0.99 over 30 steps that is 0.74. With f = 0.7 it is about 0.00002. In a plain RNN the matching factor is diag(1 − h²)Wᵀ, which the network cannot easily hold near 1.</p>
      <p>The GRU uses h<sub>t</sub> = k ⊙ h<sub>t−1</sub> + (1 − k) ⊙ tanh(W x<sub>t</sub> + r ⊙ U h<sub>t−1</sub> + b), where k is the keep gate and r the reset gate. This is the PyTorch form. The original paper applies r to h<sub>t−1</sub> before U.</p>`,
  },
  code: `
import torch, torch.nn as nn

class Remember(nn.Module):
    def __init__(self, kind=nn.LSTM, hidden=12):     # or nn.GRU, nn.RNN
        super().__init__()
        self.loop = kind(8, hidden, batch_first=True)
        self.answer = nn.Linear(hidden, 4)

    def forward(self, x):                            # x: [batch, gap + 1, 8], one-hot
        states, _ = self.loop(x)
        return self.answer(states[:, -1])

# Start an LSTM with its forget gates 98% open. PyTorch keeps two biases per gate
# and orders them input, forget, cell, output.
net = Remember()
h = net.loop.hidden_size
net.loop.bias_ih_l0.data[h:2*h] = 4.0          # sigmoid(4) = 0.98

loss = nn.functional.cross_entropy(net(x), first_symbol)`,
  experiments: [
    { id: 'all', text: 'Shorten the gap until all three networks reach 95%.' },
    { id: 'fair', text: 'Rule out luck: score at least three random starts of 200 steps or more, and have the LSTM ahead of the RNN in the tally.' },
    { id: 'hold', text: 'In “Your own cell”, finish within 10% of +1 in memory <i>and</i> show at least 0.7 as output.' },
    { id: 'break', text: 'Break the LSTM: start its keep gates closed and leave it under 45% after 300 steps.' },
  ],
  mount({ stage, ui, achieve }) {
    const race = ui.panel(stage, 'Who remembers?', { wide: true, note: 'Accuracy at naming the first letter, smoothed over recent batches. 0.25 is guessing.' });
    const game = ui.panel(stage, 'One round of the game', { wide: true, note: 'The same sequence for all three, using their current weights.' });
    const inside = ui.panel(stage, 'Gates through time', { note: 'One row per memory unit, one column per step. Solid is open (1), faint is closed (0).' });
    const mem = ui.panel(stage, 'Memory through time', { note: 'One row per memory unit, one column per step. A row that keeps its colour is holding on to something.' });
    const hand = ui.panel(stage, 'Your own cell', { wide: true, note: 'One LSTM memory unit with gates set by you, not learned. It should hold on to the +1 at the start and ignore the noise. Bars: input. Solid line: memory. Dashed line: output.' });

    let g = ui.group('Game');
    const gap = ui.slider({ key: 'gap', label: 'Distractions to survive', min: 1, max: 36, step: 1, value: GAP, parent: g }, () => fresh());
    const hidden = ui.slider({ key: 'hidden', label: 'Memory units', min: 4, max: 16, step: 1, value: 12, parent: g }, () => fresh());
    const bias = ui.slider({ key: 'bias', label: 'Keep gates start', min: -4, max: 5, step: 0.5, value: 4, format: (v) => `${Math.round(100 / (1 + Math.exp(-v)))}% open`, parent: g }, () => fresh());
    const lr = ui.slider({ key: 'lr', label: 'Learning rate', min: 0.001, max: 0.3, log: true, value: 0.01, parent: g }, (v) => KINDS.forEach((k) => { nets[k].opt.lr = v; }));
    const trainAt = g;
    g = ui.group('Look inside');
    const first = ui.select({ key: 'first', label: 'First letter', options: SYMBOLS.map((s, i) => [i, s]), value: 0, parent: g }, () => look());
    const which = ui.select({ key: 'gate', label: 'Show', options: [['lstm.forget', 'LSTM forget gate'], ['lstm.input', 'LSTM input gate'], ['lstm.output', 'LSTM output gate'], ['gru.keep', 'GRU keep gate'], ['gru.reset', 'GRU reset gate']], value: 'lstm.input', parent: g }, () => look());
    g = ui.group('Your own cell');
    const pct = (v) => v.toFixed(2);
    const forget = ui.slider({ key: 'f', label: 'Forget gate', min: 0, max: 1, step: 0.01, value: 0.85, format: pct, hint: '1 keeps everything.', parent: g }, () => drawHand());
    const inFirst = ui.slider({ key: 'i0', label: 'Input gate, first step', min: 0, max: 1, step: 0.01, value: 1, format: pct, parent: g }, () => drawHand());
    const inLater = ui.slider({ key: 'i1', label: 'Input gate, later steps', min: 0, max: 1, step: 0.01, value: 0.3, format: pct, parent: g }, () => drawHand());
    const out = ui.slider({ key: 'o', label: 'Output gate', min: 0, max: 1, step: 0.01, value: 0.5, format: pct, parent: g }, () => drawHand());

    let nets, r, seed = 2, steps = 0, tick = 0, view = null, runs = 0, wins = { rnn: 0, gru: 0, lstm: 0 };
    const stats = ui.stats(race, ['RNN', 'GRU', 'LSTM']);
    const chart = ui.chart(race, { label: 'Accuracy of each network over training', series: [{ name: 'RNN', color: 'c3' }, { name: 'GRU', color: 'c4' }, { name: 'LSTM', color: 'c2' }], min: 0, max: 1, height: 190 });
    const tally = ui.el('p', { class: 'note', style: 'margin:8px 0 0' }); race.append(tally);
    const gameCv = ui.canvas(game, { label: 'The input sequence and each network’s answer', height: 138, draw: drawGame });
    const gateMap = ui.heatmap(inside, { label: 'Gate values by unit and step', mode: 'seq', max: 1, height: 190 });
    const memMap = ui.heatmap(mem, { label: 'Memory values by unit and step', height: 190 });
    const handStats = ui.stats(hand, ['memory at the end', 'output at the end']);
    const handCv = ui.canvas(hand, { label: 'Memory and output of the hand-set cell over 30 steps', height: 210, draw: paintHand });

    /** New settings start a new tally; Restart keeps it and tries another random start. */
    function fresh() { runs = 0; wins = { rnn: 0, gru: 0, lstm: 0 }; reset(); }
    function paintTally() {
      tally.textContent = runs ? `Reached 95% with these settings, over ${runs} ${runs === 1 ? 'start' : 'random starts'}: ${KINDS.map((k) => `${NAME[k]} ${wins[k]}`).join(', ')}.`
        : 'After 200 steps, press Restart to score this run and try another random start. Luck matters here, so one run proves little.';
    }
    function endRun() { if (steps >= 200) { runs++; KINDS.forEach((k) => { if (nets[k].solved) wins[k]++; }); if (runs >= 3 && wins.lstm > wins.rnn) achieve('fair'); } }
    function reset() {
      nets = Object.fromEntries(KINDS.map((k) => { const cell = new Cell(k, hidden.value, seed, bias.value); return [k, { cell, opt: new Optimizer(cell.params, { lr: lr.value, clip: 1 }), acc: 0.25 }]; }));
      r = rng(seed * 9); steps = 0; chart.clear(); stats.set({ RNN: '–', GRU: '–', LSTM: '–' }); paintTally(); look();
    }
    function step() {
      const batch = makeBatch(gap.value, 16, r); let worst = 0;
      for (const k of KINDS) { const n = nets[k], { loss, acc } = trainStep(n.cell, n.opt, batch); n.acc = 0.95 * n.acc + 0.05 * acc; n.solved ||= n.acc >= 0.95; worst = Math.max(worst, Number.isFinite(loss) ? loss : Infinity); }
      steps++; chart.push({ RNN: nets.rnn.acc, GRU: nets.gru.acc, LSTM: nets.lstm.acc }); return worst;
    }
    function look() {
      const b = makeBatch(gap.value, 1, rng(77), +first.value), traces = {}, answers = {};
      noGrad(() => KINDS.forEach((k) => { traces[k] = []; answers[k] = softmax(nets[k].cell.f(b.xs, traces[k])).data; }));
      view = { ids: b.ids.map((x) => x[0]), answers };
      const [k, name] = which.value.split('.'), T = gap.value + 1, H = hidden.value;
      const grid = (key) => { const d = new Float32Array(H * T); traces[k].forEach((s, t) => s[key].forEach((v, u) => { d[u * T + t] = v; })); return d; };
      inside.querySelector('h3').textContent = `${NAME[k]} ${name} gate through time`; mem.querySelector('h3').textContent = `${NAME[k]} memory through time`;
      gateMap.set(grid(name), H, T); memMap.set(grid('state'), H, T); gameCv.redraw();
    }
    function drawGame(c, w) {
      const n = view.ids.length, bw = Math.min(28, w / n);
      c.textBaseline = 'middle'; c.textAlign = 'center';
      view.ids.forEach((id, t) => {
        c.fillStyle = ui.color.get(t ? 'line' : 'ink'); c.fillRect(t * bw + 1, 0, bw - 2, 26);
        c.fillStyle = ui.color.get(t ? 'muted' : 'paper'); if (bw > 7) c.fillText(t ? NOISE[id - 4] : SYMBOLS[id], (t + .5) * bw, 13);
      });
      KINDS.forEach((k, i) => {
        const y = 44 + i * 32, p = view.answers[k], best = p.indexOf(Math.max(...p)), cw = Math.min(92, (w - 48) / 4);
        c.textAlign = 'left'; c.fillStyle = ui.color.get('ink'); c.fillText(NAME[k], 0, y + 12);
        p.forEach((v, j) => {
          const x = 48 + j * cw; c.fillStyle = ui.color.get('line'); c.fillRect(x, y, cw - 6, 24);
          c.fillStyle = ui.color.get(j === view.ids[0] ? 'good' : 'muted'); c.fillRect(x, y + 20, (cw - 6) * v, 4);
          c.fillStyle = ui.color.get('ink'); c.fillText(`${SYMBOLS[j]} ${Math.round(v * 100)}%`, x + 6, y + 10);
          if (j === best) { c.strokeStyle = ui.color.get('ink'); c.lineWidth = 1.5; c.strokeRect(x + .75, y + .75, cw - 7.5, 22.5); }
        });
      });
    }
    let run = [];
    function drawHand() {
      run = handCell({ forget: forget.value, first: inFirst.value, later: inLater.value, output: out.value });
      const e = run.at(-1); handStats.set({ 'memory at the end': e.c, 'output at the end': e.h }); handCv.redraw();
      if (Math.abs(e.c - 1) <= 0.1 && e.h >= 0.7) achieve('hold');
    }
    function paintHand(c, w, h) {
      const L = 30, T = 8, B = h - 8, mx = Math.max(1.1, ...run.map((s) => Math.abs(s.c))), X = (t) => L + (t + .5) / run.length * (w - L), Y = (v) => (T + B) / 2 - v / mx * (B - T) / 2;
      c.textBaseline = 'middle'; c.textAlign = 'right';
      for (const v of [1, 0, -1]) { c.strokeStyle = ui.color.get('line'); c.beginPath(); c.moveTo(L, Y(v)); c.lineTo(w, Y(v)); c.stroke(); c.fillStyle = ui.color.get('muted'); c.fillText(v > 0 ? '+1' : v < 0 ? '−1' : '0', L - 6, Y(v)); }
      const bw = (w - L) / run.length * 0.55;
      run.forEach((s, t) => { c.fillStyle = ui.color.get(s.x >= 0 ? 'pos' : 'neg'); c.globalAlpha = t ? 0.35 : 1; c.fillRect(X(t) - bw / 2, Math.min(Y(0), Y(s.x)), bw, Math.abs(Y(s.x) - Y(0))); }); c.globalAlpha = 1;
      const line = (key, col, dash) => { c.strokeStyle = col; c.lineWidth = 2.5; c.setLineDash(dash); c.beginPath(); run.forEach((s, t) => c.lineTo(X(t), Y(s[key]))); c.stroke(); c.setLineDash([]); };
      line('c', ui.color.get('ink'), []); line('h', ui.color.get('good'), [6, 4]);
    }

    reset(); drawHand();
    ui.trainer({ step, parent: trainAt, stepsPerFrame: 1, maxSteps: 3000, restart: () => { endRun(); seed++; reset(); }, onFrame() {
      const a = (k) => `${Math.round(nets[k].acc * 100)}%`; stats.set({ RNN: a('rnn'), GRU: a('gru'), LSTM: a('lstm') });
      if (tick++ % 8 === 0) look();
      if (gap.value < GAP && KINDS.every((k) => nets[k].acc >= 0.95)) achieve('all');
      if (bias.value < 0 && steps >= 300 && nets.lstm.acc < 0.45) achieve('break');
    } });
  },
};
