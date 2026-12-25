import { GPT } from '../core/gpt.js';
import { Optimizer, crossEntropy, noGrad, rng, softmax } from '../core/engine.js';
import { contrast } from '../core/ui.js';

// ---------- data ----------
/** Written for this lab. Few words, often repeated, so a tiny model can learn it in a minute. */
export const BOOK = `the little fox lived by the river. every night the moon came up over the river, and every night the little fox went out to look at the moon. "come down," said the fox to the moon. but the moon did not come down.
so the fox went to the old owl in the old tree. "how can i reach the moon?" said the fox. "you can not reach the moon," said the owl. "but the river can." the fox did not know what the owl was saying, so the fox went home to sleep.
the next night the fox went down to the river. the river was still, and the moon was in the river. "you came down!" said the fox. the fox put a paw in the water, and the moon broke into a hundred little moons. the fox was sad, and sat by the river, and did not move.
then the water was still again, and the moon came back. "now i know," said the little fox. "when i am still, the moon will come down to me."
the old owl saw the fox by the river, and the old owl was happy. every night the moon came up over the river, and every night the little fox sat still by the water, and the moon came down to the fox.
one night there was no moon. the fox went to the old owl in the old tree. "where is the moon?" said the fox. "the moon is there," said the owl, "but you can not see it. wait, and the moon will come back." so the little fox sat by the river and waited, and the next night the moon came back.`.replace(/\s+/g, ' ');

const LETTERS = 'abcdefgh';
/** task: 'story' | 'reverse' | 'sort'. Batches come from batch(r, B, ctx) → { ids, targets, B, T }. */
export function makeTask(kind) {
  if (kind === 'story') {
    const chars = [...new Set(BOOK)].sort(), at = Object.fromEntries(chars.map((c, i) => [c, i])), data = [...BOOK].map((c) => at[c]);
    const count = chars.map((_, i) => data.filter((d) => d === i).length / data.length);
    return {
      kind, chars, at, uniform: Math.log(chars.length), frequency: -count.reduce((s, p) => s + p * Math.log(p), 0),
      prompt: (s) => [...s.toLowerCase()].filter((c) => c in at).join('') || ' ',
      batch(r, B, ctx) {
        const ids = [], targets = [];
        for (let b = 0; b < B; b++) { const s = r.int(data.length - ctx); for (let i = 0; i < ctx; i++) { ids.push(data[s + i]); targets.push(data[s + i + 1]); } }
        return { ids, targets, B, T: ctx };
      },
    };
  }
  const chars = [...LETTERS, '>'], at = Object.fromEntries(chars.map((c, i) => [c, i]));
  const solve = (s) => (kind === 'reverse' ? [...s].reverse() : [...s].sort()).join('');
  const length = (ctx) => Math.min(5, ctx >> 1);
  return {
    kind, chars, at, solve, length, uniform: Math.log(chars.length), frequency: Math.log(LETTERS.length),
    prompt: (s, ctx) => { const n = length(ctx); return `${([...s.toLowerCase()].filter((c) => LETTERS.includes(c)).join('') + 'fadcb').slice(0, n)}>`; },
    batch(r, B, ctx) {
      const n = length(ctx), ids = [], targets = [];
      for (let b = 0; b < B; b++) {
        const q = Array.from({ length: n }, () => LETTERS[r.int(8)]).join(''), s = [...`${q}>${solve(q)}`].map((c) => at[c]);
        for (let i = 0; i < 2 * n; i++) { ids.push(s[i]); targets.push(i < n ? -1 : s[i + 1]); } // graded on the answer only
      }
      return { ids, targets, B, T: 2 * n };
    },
  };
}

/** One training step. → { loss, acc } where acc is the share of graded characters predicted exactly. */
export function trainStep(net, opt, { ids, targets, B, T }) {
  const z = net.f(ids, B, T), L = crossEntropy(z, targets), V = net.vocab;
  let hit = 0, n = 0;
  targets.forEach((t, i) => { if (t < 0) return; n++; let k = 0; for (let j = 1; j < V; j++) if (z.data[i * V + j] > z.data[i * V + k]) k = j; hit += k === t; });
  L.backward(); opt.step();
  return { loss: L.item(), acc: hit / n };
}
export const newOptimizer = (net, lr) => new Optimizer(net.params, { lr, clip: 1 });
/** Bigger models get fewer examples a step, so that a step never freezes the page. */
export function batchFor(task, r, net) {
  const T = task.solve ? 2 * task.length(net.ctx) : net.ctx, room = 8 * 32 ** 3 * 2 / (T * net.dim ** 2 * net.blocks.length);
  return task.batch(r, Math.max(2, Math.min(task.solve ? 8 : 16, Math.round(room))), net.ctx);
}

const seen = (c) => (c === ' ' ? '␣' : c);
const MAXL = 3, SHOWN = 24;

export default {
  id: 'transformer',
  tagline: 'The design behind ChatGPT, Claude and Gemini, small enough to train in this tab and open enough to see every number.',
  depths: {
    intuition: `<p>A GPT plays one game: <b>given the text so far, guess the next character</b>. To write, it guesses, adds the guess to the text, and guesses again.</p>
      <p>This one starts out knowing nothing. Watch its writing: first noise, then spaces in the right places, then real words, then phrases about the fox and the moon. Nobody gave it spelling rules. They were useful for guessing, so it found them.</p>
      <p>Follow the pipeline from left to right. Every character becomes a row of numbers. In <b>attention</b>, each row looks back at earlier rows and copies in what it needs. In the <b>MLP</b>, each row is processed alone. After each part the result is <b>added</b> to the row, so nothing already known is thrown away.</p>
      <p>Large models do the same thing with word pieces instead of letters, and with billions of weights instead of a few tens of thousands.</p>`,
    mechanics: `<p>What each part buys. The loss column is one run on the story, default size, trained from scratch for 300 steps without that part. With everything on it reached 0.71.</p>
      <table><tr><th>Part</th><th>Without it</th><th>Loss</th></tr>
      <tr><td>Position</td><td>The model can’t tell directly which character came first. Reversing collapses; sorting suffers less, since the order of the question does not matter.</td><td>0.89</td></tr>
      <tr><td>Attention</td><td>Every character is alone. The best it can do is guess from the current letter and its place in line.</td><td>1.75</td></tr>
      <tr><td>MLP</td><td>Characters can still share information, but have less power to process it.</td><td>0.83</td></tr>
      <tr><td>Residuals</td><td>Each part replaces the row instead of adding to it, so early information and gradients fade.</td><td>2.12</td></tr>
      <tr><td>Layer norm</td><td>Number sizes drift. This small model still learns, but more slowly; deep ones become hard to train.</td><td>1.08</td></tr></table>
      <p>Flip a switch on a trained model to see how much it <i>relied</i> on that part. Then press Restart to see how well it can <i>learn</i> without it. Those are different questions, and the answers often differ.</p>
      <p><b>The causal mask</b> hides the future: the attention maps are empty above the diagonal. That is what lets one pass practise on every position at once.</p>
      <p><b>The logit lens</b> takes the row after each block and asks the output layer to read it early. It is a rough probe, because middle layers were not trained to be read this way.</p>
      <p>Each step practises on a few random snippets. Bigger models get fewer, so the page stays smooth.</p>
      <p>The story is only about 1,300 characters, so good scores here come partly from learning it by heart. The reversing and sorting tasks use new random letters on every step, so high accuracy there means it has found a method.</p>`,
    maths: `<p>With rows <i>X</i> (one per character), each head computes</p>
      <p class="eq">Q = XW<sub>Q</sub>, K = XW<sub>K</sub>, V = XW<sub>V</sub></p>
      <p class="eq">A = softmax( QKᵀ / √d + M ), head = AV</p>
      <p>where <i>d</i> is the width of one head and <i>M</i> is 0 on and below the diagonal and −∞ above it. Dividing by √d keeps the scores from growing with width, which would make softmax pick a single winner too early.</p>
      <p>A block is two additions to the residual stream:</p>
      <p class="eq">x ← x + W<sub>O</sub>[head₁; …; head<sub>h</sub>](LN(x))</p>
      <p class="eq">x ← x + W₂ GELU(W₁ LN(x))</p>
      <p>The loss is the average surprise at the true next character:</p>
      <p class="eq">L = −(1/n) Σ log p(x<sub>t+1</sub> | x<sub>1…t</sub>)</p>
      <p>Guessing evenly among V characters costs ln V. Guessing by letter frequency costs the entropy of those frequencies. Anything below that line had to come from context. e<sup>L</sup> is the <b>perplexity</b>: roughly how many characters it is still choosing between.</p>`,
  },
  code: `
import torch, torch.nn as nn, torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = (y.view(B, T, self.heads, -1).transpose(1, 2)
                   for y in self.qkv(self.ln1(x)).chunk(3, dim=-1))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))

class GPT(nn.Module):
    def __init__(self, vocab, ctx=32, dim=32, heads=4, layers=2):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, dim), nn.Embedding(ctx, dim)
        self.blocks = nn.Sequential(*[Block(dim, heads) for _ in range(layers)])
        self.ln, self.head = nn.LayerNorm(dim), nn.Linear(dim, vocab, bias=False)

    def forward(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        return self.head(self.ln(self.blocks(x)))

loss = F.cross_entropy(model(ids).flatten(0, 1), targets.flatten())`,
  experiments: [
    { id: 'context', text: 'Let it see only 8 characters at a time, and still beat the letter-frequency line on the story by 1 or more.' },
    { id: 'words', text: 'Shrink it to one layer with one head, and still get the story loss below 1. Read what it writes.' },
    { id: 'reverse', text: 'Teach it to reverse letters with 98% accuracy.' },
    { id: 'blind', text: 'Break it: once it can reverse, switch off <b>Position</b> and watch accuracy drop below 50%.' },
    { id: 'alone', text: 'Train the story for 300 steps from a restart with <b>Attention</b> off. See where the loss gets stuck.' },
  ],

  mount({ stage, ui, achieve }) {
    const { el, color, fmt } = ui;
    // ---------- layout ----------
    const writing = ui.panel(stage, 'What it writes'), perf = ui.panel(stage, 'How surprised it is', { note: 'Loss: lower is better. Dashed lines are what simple guessing scores.' });
    const now = el('p', { class: 'mono', style: 'font-size:15px;line-height:1.55;min-height:6.4em;margin:8px 0 10px;overflow-wrap:anywhere;white-space:pre-wrap' });
    const log = el('ol', { class: 'mono', style: 'list-style:none;margin:0;padding:8px 0 0;border-top:1px solid var(--line);font-size:12.5px;line-height:1.45;color:var(--muted);min-height:13em' });
    writing.append(now, log);
    const pipe = ui.panel(stage, 'Inside the model', { wide: true, note: 'Live numbers for your prompt: one row per character. Orange is positive, blue is negative. Pick any stage to open it.' });
    const flow = el('div', { style: 'display:flex;flex-wrap:wrap;gap:8px 6px;align-items:stretch' }), detail = el('div', { style: 'margin-top:14px;border-top:1px solid var(--line);padding-top:12px', role: 'region', 'aria-label': 'Selected stage' });
    pipe.append(flow, detail);
    const lensP = ui.panel(stage, 'Its best guess after each layer', { wide: true, note: 'The logit lens: read the answer early. Each column guesses the character that comes next. The stronger the shade, the more certain.' });

    // ---------- controls ----------
    let g = ui.group('Task');
    const DEFAULTS = { story: 'the little fox ', reverse: 'headf', sort: 'headf' }, HINT = { story: 'Small letters, spaces and . , ? ! "', reverse: 'Five letters from a to h', sort: 'Five letters from a to h' };
    const kind = ui.select({ key: 'task', label: 'Learn to', options: [['story', 'Write'], ['reverse', 'Reverse'], ['sort', 'Sort']], value: 'story', parent: g }, (k) => { prompt.set(DEFAULTS[k], true); setHint(); reset(); });
    const pipeNote = pipe.querySelector('.note'), storyNote = pipeNote.textContent;
    const prompt = ui.text({ key: 'prompt', label: 'Prompt', value: DEFAULTS[kind.value], maxLength: 48, hint: HINT.story, parent: g }, () => { startSample(); refresh(); });
    const setHint = () => { const story = kind.value === 'story'; prompt.el.querySelector('small').textContent = HINT[kind.value]; temp.el.hidden = !story; pipeNote.textContent = story ? storyNote : 'Live numbers for your letters followed by the right answer: one row per letter. Orange is positive, blue is negative. Pick any stage to open it.'; };
    const temp = ui.slider({ key: 'temp', label: 'Temperature', min: 0.1, max: 2, step: 0.1, value: 0.7, hint: 'Low plays safe, high takes risks', parent: g }, () => startSample()); setHint();
    const g2 = ui.group('Training');
    const lr = ui.slider({ key: 'lr', label: 'Learning rate', min: 0.0001, max: 0.1, log: true, value: 0.004, parent: g2 }, (v) => { if (opt) opt.lr = v; });
    g = ui.group('Parts (untick to remove)');
    const PARTS = { position: 'Position', attention: 'Attention', mlp: 'MLP', residual: 'Residuals', norm: 'Layer norm' };
    const parts = Object.fromEntries(Object.entries(PARTS).map(([k, label]) => [k, ui.toggle({ key: k, label, value: true, parent: g }, () => { setOff(); refresh(); startSample(); })]));
    g = ui.group('Size');
    const layers = ui.slider({ key: 'layers', label: 'Layers', min: 1, max: MAXL, step: 1, value: 2, parent: g }, () => reset());
    const heads = ui.select({ key: 'heads', label: 'Heads', options: ['1', '2', '4'], value: '4', parent: g }, () => reset());
    const dim = ui.select({ key: 'width', label: 'Width', options: ['16', '32', '48', '64'], value: '32', parent: g }, () => reset());
    const ctx = ui.select({ key: 'context', label: 'Context (characters)', options: ['8', '16', '32', '48'], value: '32', parent: g }, () => reset());

    // ---------- state ----------
    let task, net, opt, r, seed = 1, loss, acc, history = [], ms = 0, untouched = true, couldReverse = false, view = null, stageId = 'att0';
    const stats = ui.stats(perf, ['loss', 'choosing between', 'accuracy', 'weights', 'ms a step']);
    const lossCv = ui.canvas(perf, { label: 'Training loss with the scores of random guessing and letter-frequency guessing', height: 210, draw: drawLoss });
    const setOff = () => { for (const k in parts) net.off[k] = !parts[k].value; if (parts.attention.value) untouched = false; };

    function reset() {
      task = makeTask(kind.value); seed++; r = rng(seed);
      net = new GPT({ vocab: task.chars.length, ctx: +ctx.value, dim: +dim.value, heads: +heads.value, layers: layers.value, seed });
      opt = newOptimizer(net, lr.value); setOff(); untouched = !parts.attention.value;
      history = []; loss = acc = undefined; couldReverse = false; log.replaceChildren();
      if (stageId.match(/\d/) && +stageId.match(/\d/)[0] >= layers.value) stageId = 'att0';
      blockBoxes.forEach((b, i) => { b.hidden = i >= layers.value; });
      stats.set({ loss: '–', 'choosing between': '–', accuracy: '–', weights: net.params.reduce((n, p) => n + p.size, 0).toLocaleString('en') });
      startSample(); refresh();
    }

    // ---------- writing, a little each frame ----------
    let sample, wait = 0;
    const encode = (s) => [...s].map((c) => task.at[c]);
    const promptText = () => task.prompt(prompt.value, net.ctx);
    function startSample() {
      if (!net) return;
      const p = promptText(); sample = { prompt: p, ids: encode(p), out: '', step: history.length }; wait = 0; showSample();
    }
    function showSample() {
      const right = task.solve && sample.out.length === sample.prompt.length - 1 ? (sample.out === task.solve(sample.prompt.slice(0, -1)) ? '  ✓ correct' : `  ✗ should be ${task.solve(sample.prompt.slice(0, -1))}`) : '';
      now.replaceChildren(el('span', { style: 'color:var(--muted)' }, sample.prompt), el('strong', {}, sample.out), right);
      return right;
    }
    ui.frames((dt) => {
      if (document.hidden) return;
      const goal = task.solve ? sample.prompt.length - 1 : 110;
      for (let i = task.solve ? 1 : 3; i-- && sample.out.length < goal;) {
        const p = net.next(sample.ids, task.solve ? 0.01 : temp.value); let u = Math.random(), k = 0;
        while (k < p.length - 1 && (u -= p[k]) > 0) k++;
        sample.ids.push(k); sample.out += task.chars[k];
        if (showSample() || sample.out.length === goal) wait = task.solve ? 700 : 1200;
      }
      if (sample.out.length >= goal && trainer?.playing && (wait -= dt) <= 0) {
        const mark = task.solve ? (sample.out === task.solve(sample.prompt.slice(0, -1)) ? ' ✓' : ' ✗') : '';
        log.prepend(el('li', { style: 'display:grid;grid-template-columns:5.5em 1fr;gap:8px' }, el('span', {}, `step ${sample.step}`), el('span', { style: 'overflow-wrap:anywhere' }, sample.out + mark)));
        while (log.children.length > (task.solve ? 8 : 4)) log.lastChild.remove();
        startSample();
      }
    });

    // ---------- pictures ----------
    function matrix(c, data, rows, cols, x, y, w, h, scale, seq) {
      const o = document.createElement('canvas'); o.width = cols; o.height = rows; const oc = o.getContext('2d'), im = oc.createImageData(cols, rows);
      for (let i = 0; i < rows * cols; i++) { const v = data[i] / scale, p = seq ? color.seqRGB(v) : color.divergeRGB(v); im.data.set([p[0], p[1], p[2], 255], i * 4); }
      oc.putImageData(im, 0, 0); c.imageSmoothingEnabled = false; c.drawImage(o, x, y, w, h);
    }
    /** Typical size of the numbers, so one outlier does not wash out the picture. */
    const spread = (d) => { let s = 0; for (const v of d) s += v * v; return 2.2 * Math.sqrt(s / d.length) || 1; };

    // Every stage: which tensor, and what it means.
    const last = () => view.text.length - 1;
    const stages = {
      tokens: { name: 'Text', what: () => `Your prompt as the model receives it. Each character is swapped for its number in a list of ${task.chars.length}.` },
      embed: { name: 'Embed', get: (t) => t.embed, what: () => `Each character looks up its own learned row of ${net.dim} numbers. A second learned row, for its place in line, is ${parts.position.value ? 'added' : 'normally added, but you switched it off'}.` },
      logits: { name: 'Scores', get: (t) => t.logits, what: () => 'The final row is compared with every character in the list. Orange columns are likely next characters; blue ones are ruled out.' },
      probs: { name: 'Next', what: () => `Softmax turns the scores of the last row into chances that add up to 100%. This is the guess for what follows “${seen(view.text.at(-1))}”${task.solve ? ', the last letter of the answer' : ''}.` },
    };
    for (let i = 0; i < MAXL; i++) Object.assign(stages, {
      [`att${i}`]: { name: 'Attention', i, what: () => `Each row is one character choosing which earlier characters to read. ${net.heads === 1 ? 'There is one head.' : `The ${net.heads} heads choose separately, so they can look for different things.`} Point at a square to read it.` },
      [`mid${i}`]: { name: 'Add', i, get: (t) => t.blocks[i]?.mid, what: () => (parts.residual.value ? 'What attention found is added to each row. The old content stays.' : 'Residuals are off, so attention’s result replaces the row. The old content is lost.') },
      [`mlp${i}`]: { name: 'MLP', i, get: (t) => t.blocks[i]?.hidden, what: () => `Each row alone is spread over ${4 * net.dim} detectors, shown here. Orange detectors are firing for that character. Their results are then packed back into ${net.dim} numbers.` },
      [`out${i}`]: { name: 'Add', i, get: (t) => t.blocks[i]?.out, what: () => `${parts.residual.value ? 'The MLP’s result is added' : 'Residuals are off, so the MLP’s result replaces the row'}. This is what block ${i + 1} passes on.` },
    });
    const thumbs = {};
    function stageButton(id) {
      const s = stages[id], full = s.i == null ? s.name : `Block ${s.i + 1} ${s.name}`;
      const b = el('button', { type: 'button', 'aria-label': full, 'aria-pressed': false, style: 'padding:5px 4px;flex:1 1 60px;min-width:0;display:grid;gap:5px;align-content:start;font-size:12px;text-align:left', onclick: () => { stageId = id; refresh(); } }, s.name);
      const cv = ui.canvas(b, { label: `${full}, thumbnail`, height: 54, draw: (c, w, h) => thumb(id, c, w, h) });
      thumbs[id] = { b, cv }; return b;
    }
    const blockBoxes = Array.from({ length: MAXL }, (_, i) => el('div', { style: 'display:flex;flex:1 1 288px;min-width:0;flex-wrap:wrap;gap:5px;border:1px solid var(--muted);border-radius:var(--radius);padding:4px 6px 6px;align-items:end' },
      el('span', { style: 'flex:1 0 100%;font-size:12.5px;color:var(--muted)' }, `Block ${i + 1}`), ['att', 'mid', 'mlp', 'out'].map((k) => stageButton(k + i))));
    const side = (...ids) => el('div', { style: 'display:flex;flex:1 1 130px;gap:5px;align-items:end;padding-bottom:7px' }, ids.map(stageButton));
    flow.append(side('tokens', 'embed'), ...blockBoxes, side('logits', 'probs'));

    function thumb(id, c, w, h) {
      if (!view) return;
      const t = view.t, s = stages[id], T = view.text.length;
      const none = () => { c.fillStyle = color.get('muted'); c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText('off', w / 2, h / 2); c.strokeStyle = color.get('line'); c.strokeRect(.5, .5, w - 1, h - 1); };
      if (id === 'tokens') { c.fillStyle = color.get('ink'); c.textAlign = 'left'; c.textBaseline = 'top'; const n = Math.floor(w / 7.3); [...view.text].slice(-n * 4).forEach((ch, i) => c.fillText(seen(ch), (i % n) * 7.3, Math.floor(i / n) * 13)); return; }
      if (id === 'probs') { const top = view.top; top.slice(0, 4).forEach(([ch, p], i) => { c.fillStyle = color.get('ink'); c.textAlign = 'left'; c.textBaseline = 'middle'; c.fillText(ch, 0, 7 + i * 13.5); c.fillRect(12, 2 + i * 13.5, Math.max(1, (w - 12) * p), 10); }); return; }
      if (s.name === 'Attention') { const a = t.blocks[s.i]?.att; if (!a) return none(); matrix(c, a.data, T, T, 0, 0, w, h, 1, true); return; }
      const d = s.get(t); if (!d || (s.name === 'MLP' && !d)) return none();
      matrix(c, d.data, T, d.shape.at(-1), 0, 0, w, h, spread(d.data));
    }

    const title = el('h3', {}), what = el('p', { class: 'note', style: 'min-height:2.8em' }), readout = el('p', { class: 'mono', style: 'font-size:13px;margin-top:8px;min-height:1.6em' });
    detail.append(title, what);
    let hover = null, maps = [];
    const big = ui.canvas(detail, { label: 'The selected stage in detail', height: (w) => (w < 560 ? 300 : 212), draw: drawDetail, onPointer(e) {
      hover = null;
      if (stages[stageId].name === 'Attention') for (const m of maps) { const q = Math.floor((e.y - m.y) / m.s * m.n), k = Math.floor((e.x - m.x) / m.s * m.n); if (q >= 0 && k >= 0 && q < m.n && k < m.n) hover = { head: m.head, q, k }; }
      if (e.type === 'leave') hover = null; read(); big.redraw();
    } });
    detail.append(readout);

    /** Rows shown in the detail view: the last SHOWN characters. */
    const from = () => Math.max(0, view.text.length - SHOWN);
    function drawDetail(c, w, h) {
      if (!view) return;
      const s = stages[stageId], t = view.t, all = view.text.length, f = from(), T = all - f, chars = [...view.text].slice(f).map(seen), ink = color.get('ink'), muted = color.get('muted');
      c.textBaseline = 'middle'; maps = [];
      const message = (m) => { c.fillStyle = muted; c.textAlign = 'center'; c.fillText(m, w / 2, h / 2); };
      if (stageId === 'tokens') {
        const cw = 42, n = Math.floor(w / cw); chars.forEach((ch, i) => { const x = (i % n) * cw, y = Math.floor(i / n) * 58; c.fillStyle = color.get('paper'); c.fillRect(x, y, cw - 4, 52); c.textAlign = 'center'; c.fillStyle = ink; c.font = '20px ui-monospace, Menlo, monospace'; c.fillText(ch, x + cw / 2 - 2, y + 19); c.fillStyle = muted; c.font = '12px ui-monospace, Menlo, monospace'; c.fillText(task.at[view.text[f + i]], x + cw / 2 - 2, y + 40); });
        return;
      }
      if (stageId === 'probs') {
        const top = view.top.slice(0, 10), bh = h / 10;
        top.forEach(([ch, p], i) => { const y = i * bh; c.fillStyle = ink; c.textAlign = 'left'; c.font = '15px ui-monospace, Menlo, monospace'; c.fillText(ch, 4, y + bh / 2); c.fillRect(26, y + 4, Math.max(1, (w - 90) * p), bh - 8); c.fillStyle = muted; c.font = '12px ui-monospace, Menlo, monospace'; c.fillText(`${(p * 100).toFixed(p < 0.0995 ? 1 : 0)}%`, 32 + (w - 90) * p, y + bh / 2); });
        return;
      }
      if (s.name === 'Attention') {
        const a = t.blocks[s.i]?.att; if (!a) return message('Attention is switched off');
        const H = net.heads, per = w < 560 && H > 1 ? 2 : H, rows = Math.ceil(H / per), gap = 22, sz = Math.floor(Math.min(w / per - gap, h / rows - 20)), lab = sz / T >= 9;
        for (let k = 0; k < H; k++) {
          const cell = new Float32Array(T * T); for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) cell[i * T + j] = a.data[(k * all + f + i) * all + f + j];
          const x = (k % per) * (w / per) + gap - 6, y = Math.floor(k / per) * (h / rows) + 16;
          matrix(c, cell, T, T, x, y, sz, sz, 1, true); c.strokeStyle = color.get('line'); c.strokeRect(x - .5, y - .5, sz + 1, sz + 1); maps.push({ head: k, x, y, s: sz, n: T });
          c.fillStyle = muted; c.textAlign = 'left'; c.fillText(H > 1 ? `head ${k + 1}` : 'the only head', x, y - 8);
          if (lab) { c.textAlign = 'right'; chars.forEach((ch, i) => c.fillText(ch, x - 4, y + (i + .5) * sz / T)); }
          if (hover?.head === k) { c.strokeStyle = color.get('pos'); c.lineWidth = 2; c.strokeRect(x + hover.k * sz / T, y + hover.q * sz / T, sz / T, sz / T); c.lineWidth = 1; }
        }
        return;
      }
      const d = s.get(t); if (!d) return message(`${s.name} is switched off`);
      const D = d.shape.at(-1), L = 18, top = stageId === 'logits' ? 18 : 0, bh = Math.min(26, (h - top) / T), sub = d.data.subarray(f * D, all * D);
      matrix(c, sub, T, D, L, top, w - L, bh * T, spread(sub));
      c.fillStyle = muted; c.textAlign = 'right'; if (bh > 8.5) chars.forEach((ch, i) => c.fillText(ch, L - 6, top + (i + .5) * bh));
      if (top) { c.textAlign = 'center'; const cw = (w - L) / D; if (cw > 7.4) task.chars.forEach((ch, i) => c.fillText(seen(ch), L + (i + .5) * cw, 8)); }
    }
    function read() {
      const s = stages[stageId]; let t = '';
      if (s.name === 'Attention' && view.t.blocks[s.i]?.att) {
        const n = view.text.length, f = from(), a = view.t.blocks[s.i].att.data, at = hover ? { head: hover.head, q: hover.q + f, k: hover.k + f } : null;
        if (at) t = at.k > at.q ? `“${seen(view.text[at.q])}” may not look ahead` : `head ${at.head + 1}: “${seen(view.text[at.q])}” gives ${Math.round(a[(at.head * n + at.q) * n + at.k] * 100)}% of its attention to “${seen(view.text[at.k])}”`;
        else { let b = [0, 0, -1]; for (let h = 0; h < net.heads; h++) for (let k = 0; k < n; k++) { const v = a[(h * n + n - 1) * n + k]; if (v > b[2]) b = [h, k, v]; } t = `Strongest link from the last character: head ${b[0] + 1} gives ${Math.round(b[2] * 100)}% to “${seen(view.text[b[1]])}”${b[1] === n - 1 ? ' (itself)' : `, ${n - 1 - b[1]} back`}`; }
      }
      readout.textContent = t;
    }

    const lensCv = ui.canvas(lensP, { label: 'Best guess for the next character after each layer', height: 150, draw(c, w, h) {
      if (!view) return;
      const L = 84, n = Math.min(task.solve ? task.length(net.ctx) : view.text.length, Math.floor((w - L) / 27)), f = view.text.length - n, rows = view.lens, V = net.vocab, cw = Math.min(46, (w - L) / n), top = 24, ch = Math.min(46, (h - top) / rows.length);
      c.textBaseline = 'middle'; c.fillStyle = color.get('muted'); c.textAlign = 'left'; c.fillText('after', 0, 9);
      for (let i = 0; i < n; i++) { c.textAlign = 'center'; c.fillStyle = color.get('ink'); c.fillText(seen(view.text[f + i]), L + (i + .5) * cw, 9); }
      rows.forEach(({ name, p }, y) => {
        c.fillStyle = color.get('muted'); c.textAlign = 'left'; c.fillText(name, 0, top + (y + .5) * ch); c.textAlign = 'center';
        for (let i = 0; i < n; i++) {
          let k = 0; for (let j = 1; j < V; j++) if (p[(f + i) * V + j] > p[(f + i) * V + k]) k = j;
          const rgb = color.seqRGB(0.06 + 0.8 * p[(f + i) * V + k]), x = L + i * cw, yy = top + y * ch;
          c.fillStyle = `rgb(${rgb})`; c.fillRect(x + 1, yy + 1, cw - 2, ch - 2);
          c.fillStyle = contrast(rgb); c.fillText(seen(task.chars[k]), x + cw / 2, yy + ch / 2);
          if (f + i < view.text.length - 1 && task.chars[k] === view.text[f + i + 1]) { c.fillStyle = color.get('good'); c.fillRect(x + 1, yy + ch - 4, cw - 2, 3); }
        }
      });
    } });
    lensP.append(el('p', { class: 'note', style: 'margin:6px 0 0' }, 'A green underline marks a guess that matches the character that really comes next.'));

    function refresh() {
      if (!net) return;
      const q = promptText(), text = (task.solve ? q + task.solve(q.slice(0, -1)).slice(0, -1) : q).slice(-net.ctx), ids = encode(text);
      noGrad(() => {
        net.f(ids, 1, ids.length); const t = net.trace, V = net.vocab, probs = (x) => softmax(net.read(x)).data;
        const lens = [{ name: 'embedding', p: probs(t.embed) }, ...t.blocks.map((b, i) => ({ name: `block ${i + 1}`, p: probs(b.out) }))], end = lens.at(-1).p.slice(-V);
        view = { text, t, lens, top: task.chars.map((c, i) => [seen(c), end[i]]).sort((a, b) => b[1] - a[1]) };
      });
      const s = stages[stageId]; title.textContent = s.i == null ? s.name : `Block ${s.i + 1}: ${s.name === 'Add' ? 'add to the row' : s.name}`; what.textContent = s.what();
      for (const id in thumbs) { const on = id === stageId, { b, cv } = thumbs[id]; b.setAttribute('aria-pressed', on); b.style.boxShadow = on ? '0 0 0 2px var(--pos)' : ''; b.style.borderColor = on ? 'var(--pos)' : ''; if (stages[id].i == null || stages[id].i < layers.value) cv.redraw(); }
      read(); big.redraw(); lensCv.redraw(); lossCv.redraw();
    }

    function drawLoss(c, w, h) {
      const L = 34, R = w - 6, T = 8, B = h - 20, hi = Math.max(task.uniform * 1.12, 0.1), n = Math.max(history.length, 1);
      const Y = (v) => B - Math.min(1, v / hi) * (B - T), ink = color.get('ink'), muted = color.get('muted');
      c.textBaseline = 'middle'; c.lineWidth = 1; c.textAlign = 'right'; c.fillStyle = muted; c.strokeStyle = color.get('line');
      for (let v = 0; v <= hi; v++) { c.beginPath(); c.moveTo(L, Y(v)); c.lineTo(R, Y(v)); c.stroke(); c.fillText(v, L - 8, Y(v)); }
      c.fillText(`${history.length} steps`, R, h - 6);
      // smoothed curve over the raw one
      const every = Math.max(1, Math.floor(n / (R - L))); c.strokeStyle = ink;
      for (const smooth of [false, true]) { c.globalAlpha = smooth ? 1 : 0.25; c.lineWidth = smooth ? 2 : 1; c.beginPath(); let m = history[0]; history.forEach((v, i) => { m = smooth ? m * 0.85 + v * 0.15 : v; if (i % every === 0) c.lineTo(L + i / n * (R - L), Y(m)); }); c.stroke(); }
      c.globalAlpha = 1; c.lineWidth = 1.5; c.setLineDash([5, 4]);
      const lines = task.solve ? [[task.frequency, 'random letters', 'neg']] : [[task.uniform, 'random guessing', 'neg'], [task.frequency, 'letter frequency', 'pos']];
      for (const [v, name, col] of lines) { c.strokeStyle = color.get(col); c.beginPath(); c.moveTo(L, Y(v)); c.lineTo(R, Y(v)); c.stroke(); const t = `${name} ${fmt(v)}`; c.fillStyle = color.get('panel'); c.fillRect(R - t.length * 7.3 - 6, Y(v) + 3, t.length * 7.3 + 6, 15); c.fillStyle = color.get(col); c.fillText(t, R - 2, Y(v) + 11); }
      c.setLineDash([]);
    }

    // ---------- training ----------
    reset();
    let drawn = 0;
    const trainer = ui.trainer({ parent: g2, stepsPerFrame: 1, restart: reset,
      step() {
        const t = performance.now(), out = trainStep(net, opt, batchFor(task, r, net)); const d = performance.now() - t; ms = ms ? ms * 0.95 + d * 0.05 : d;
        loss = loss == null ? out.loss : loss * 0.9 + out.loss * 0.1; acc = acc == null ? out.acc : acc * 0.9 + out.acc * 0.1; history.push(out.loss);
        return out.loss;
      },
      onFrame() {
        if (loss == null || performance.now() - drawn < 90 && trainer?.playing) return;
        drawn = performance.now();
        stats.set({ loss, 'choosing between': `${fmt(Math.exp(loss), 2)}`, accuracy: `${Math.round(acc * 100)}%`, 'ms a step': fmt(ms, 2) }); refresh();
        const n = history.length;
        if (n < 20) return;
        if (task.kind === 'story' && ctx.value === '8' && loss < task.frequency - 1) achieve('context');
        if (task.kind === 'story' && layers.value === 1 && heads.value === '1' && loss < 1) achieve('words');
        if (task.kind === 'reverse' && parts.position.value && acc >= 0.98) { couldReverse = true; achieve('reverse'); }
        if (couldReverse && !parts.position.value && acc < 0.5) achieve('blind');
        if (task.kind === 'story' && untouched && n >= 300) achieve('alone');
      } });
  },
};
