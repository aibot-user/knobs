import { Embedding, Linear, Optimizer, add, crossEntropy, matmul, mul, permute, reshape, rng, softmax, noGrad } from '../core/engine.js';

const round = (x, d) => (Number.isFinite(x) ? Math.round(x * 10 ** d) / 10 ** d : x); // keeps numbers short enough for a cell

// ---------- part 1: vectors set by hand ----------
export const WORDS = ['the', 'cat', 'chased', 'a', 'mouse', 'because', 'it', 'was', 'hungry'];
export const DIMS = ['thing', 'doer', 'action', 'quality'];
//                    the           cat           chased        a             mouse         because       it            was           hungry
const K = [[0, 0, 0, 0], [2, 2, 0, 0], [0, 0, 3, 0], [0, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 3]];
const Q = {
  noun: [[2, 0, 0, 0], [0, 0, 0, 2], [0, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 2], [0, 0, 2, 0], [2, 1, 0, 0], [0, 0, 0, 2], [2, 1, 0, 0]],
  action: [[0, 0, 1, 0], [0, 0, 2, 0], [0, 2, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 0, 2], [0, 0, 0, 2], [0, 2, 0, 0], [0, 0, 2, 0]],
};
export const handSet = () => ({ K: K.map((r) => [...r]), V: K.map((r) => [...r]), Q: { noun: Q.noun.map((r) => [...r]), action: Q.action.map((r) => [...r]) } });

/** Every stage of attention, for rows of queries, keys and values. */
export function attend(q, k, v, { scale = true, causal = false, temperature = 1 } = {}) {
  const d = k[0].length, dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  const scores = q.map((a) => k.map((b) => dot(a, b)));
  const scaled = scores.map((r) => r.map((s) => s / (scale ? Math.sqrt(d) : 1) / temperature));
  const masked = scaled.map((r, i) => r.map((s, j) => (causal && j > i ? -Infinity : s)));
  const weights = masked.map((r) => { const m = Math.max(...r), e = r.map((s) => Math.exp(s - m)), t = e.reduce((a, b) => a + b, 0); return e.map((x) => x / t); });
  const output = weights.map((w) => v[0].map((_, c) => w.reduce((s, x, j) => s + x * v[j][c], 0)));
  return { scores, scaled, masked, weights, output };
}

// ---------- part 2: a layer that learns where to look ----------
export const LETTERS = 'ABCDEFGH', N = 8, CARDS = 6;
/** A row of cards such as C5 A2 F7…, then one letter. The answer is the number on that letter's card. */
export function makeGame(r) {
  const letters = r.shuffle([...Array(N).keys()]).slice(0, CARDS), digits = letters.map(() => r.int(N)), ask = r.int(CARDS);
  return { letters, digits, ask };
}
export class Recall {
  constructor({ dk = 8, heads = 1, d = 24, lr = 0.01, seed = 1, scale = true } = {}) {
    const r = rng(seed); Object.assign(this, { dk, heads, d, scale, r: rng(seed + 100) });
    this.letter = new Embedding(N, d, r, 0.3); this.digit = new Embedding(N, d, r, 0.3); this.asked = new Embedding(N, d, r, 0.3);
    const no = { bias: false };
    this.q = new Linear(d, dk * heads, r, no); this.k = new Linear(d, dk * heads, r, no); this.v = new Linear(d, dk * heads, r, no); this.out = new Linear(dk * heads, N, r);
    this.opt = new Optimizer([this.letter, this.digit, this.asked, this.q, this.k, this.v, this.out].flatMap((l) => l.params), { lr });
  }
  /** Logits [games, 8]. Keeps attention weights [games, heads, 1, cards] in this.att. */
  f(games) {
    const B = games.length, { heads: H, dk } = this;
    const x = add(this.letter.f(games.flatMap((g) => g.letters)), this.digit.f(games.flatMap((g) => g.digits)));
    const split = (t, n) => permute(reshape(t, [B, n, H, dk]), [0, 2, 1, 3]);
    const q = split(this.q.f(this.asked.f(games.map((g) => g.letters[g.ask]))), 1), k = split(this.k.f(x), CARDS), v = split(this.v.f(x), CARDS);
    this.att = softmax(mul(matmul(q, permute(k, [0, 1, 3, 2])), this.scale ? 1 / Math.sqrt(dk) : 1));
    return this.out.f(reshape(permute(matmul(this.att, v), [0, 2, 1, 3]), [B, H * dk]));
  }
  step(B = 32) {
    const g = Array.from({ length: B }, () => makeGame(this.r)), y = g.map((s) => s.digits[s.ask]), z = this.f(g), loss = crossEntropy(z, y);
    loss.backward(); this.opt.step();
    return { loss: loss.item(), accuracy: y.filter((t, i) => { const row = z.data.subarray(i * N, i * N + N); return row.indexOf(Math.max(...row)) === t; }).length / B };
  }
  /** Scores of every asked letter against every card letter, for one head: 8×8. */
  match(h) {
    return noGrad(() => {
      const ids = [...Array(N).keys()], q = this.q.f(this.asked.f(ids)).data, k = this.k.f(this.letter.f(ids)).data, w = this.dk * this.heads;
      return Array.from({ length: N * N }, (_, i) => { let s = 0; for (let c = h * this.dk; c < (h + 1) * this.dk; c++) s += q[Math.floor(i / N) * w + c] * k[(i % N) * w + c]; return s / (this.scale ? Math.sqrt(this.dk) : 1); });
    });
  }
}

export default {
  id: 'attention',
  tagline: 'Each word asks a question, every word offers a label, and good matches pass their meaning along.',
  depths: {
    intuition: `<p>On its own, the word “it” means almost nothing. To understand it, you look back for the thing it refers to. Attention lets a model do that.</p>
      <p>Every word gets three short lists of numbers:</p>
      <ul><li>a <b>query</b>: what am I looking for?</li><li>a <b>key</b>: what do I offer?</li><li>a <b>value</b>: what do I pass on if you pick me?</li></ul>
      <p>In <b>Set by hand</b>, we chose the numbers so that you can follow them. The query of “it” wants a <i>thing</i> that is a <i>doer</i>. The key of “cat” offers both, and “mouse” only one, so “it” looks mostly at “cat”.</p>
      <p>In <b>Trained</b>, nobody chooses. The layer sees six cards and a letter, and must say the number on that letter’s card. It starts by looking everywhere at once. Within seconds it learns to look at the right card, because that is the only way to be right every time.</p>`,
    mechanics: `<p>The five steps, which you can walk through with <b>Step shown</b>:</p>
      <ol><li><b>Score</b>: multiply each query by each key and add up. Bigger means a better match.</li>
      <li><b>Scale</b>: divide by √d, where d is the length of a key. Long vectors give large scores, and large scores make the next step all-or-nothing, which stalls learning.</li>
      <li><b>Mask</b>: a model that writes text must not see words that come later, so those scores become −∞.</li>
      <li><b>Softmax</b>: turn each row into shares that add up to 100%.</li>
      <li><b>Blend</b>: mix the values using those shares.</li></ol>
      <p><b>Multi-head</b> attention does this several times side by side with different queries, keys and values, then joins the results. One head can track what “it” refers to while another tracks who did what.</p>
      <p>In <b>Trained</b>, the query comes from the letter while the keys and values come from the cards. That is called cross-attention. If the layer looked at all six cards equally, its best plan would be to name the commonest number, which is right only about 36% of the time.</p>
      <p>Some simplifications: our two hand-set heads share their keys and values, while real heads each have their own. Both views ignore word order, which real transformers must be told about, and neither has a feed-forward part. The next lab has both.</p>`,
    maths: `<p>With queries, keys and values as the rows of Q, K and V:</p><p class="eq">Attention(Q, K, V) = softmax( Q K<sup>T</sup> / √d ) V</p>
      <p>In a real sentence model, the three matrices come from the same input X through learned weights:</p><p class="eq">Q = X W<sub>Q</sub> &nbsp; K = X W<sub>K</sub> &nbsp; V = X W<sub>V</sub></p>
      <p>Why √d? If the entries of q and k are independent with mean 0 and variance 1, then q · k has variance d. Dividing by √d brings the variance back to 1.</p>
      <p>With h heads:</p><p class="eq">MultiHead(X) = concat(head<sub>1</sub>, …, head<sub>h</sub>) W<sub>O</sub></p>
      <p>Every word is compared with every other, so n words need n² scores. That is one reason long contexts are expensive.</p>
      <p>Temperature here divides the scaled scores once more. It is a teaching knob, and ordinary attention layers keep it at 1.</p>`,
  },
  code: `
import torch, torch.nn.functional as F

def attention(q, k, v, causal=False):
    score = q @ k.transpose(-2, -1) / k.shape[-1] ** 0.5
    if causal:
        n = q.shape[-2]
        later = torch.ones(n, n, dtype=torch.bool).triu(1)
        score = score.masked_fill(later, float("-inf"))
    share = F.softmax(score, dim=-1)
    return share @ v, share

# several heads: split the last axis, attend, join again
def split(x):                       # [batch, words, heads * d]
    return x.unflatten(-1, (heads, -1)).transpose(1, 2)

out, share = attention(split(W_q(x)), split(W_k(x)), split(W_v(x)))
out = W_o(out.transpose(1, 2).flatten(2))`,
  experiments: [
    { id: 'mouse', text: 'By hand: change the numbers for <i>it</i> so that head 1 gives <i>mouse</i> more than half of its attention.' },
    { id: 'sharp', text: 'By hand: make <i>it</i> give a single word more than 95% of its attention in head 1. Leave its numbers alone and change the rules.' },
    { id: 'learn', text: 'Trained: switch the vectors to Trained, let the layer reach 95% accuracy and watch the diagonal appear.' },
    { id: 'small', text: 'Trained: reach 95% with a key size of only 2 or 3.' },
    { id: 'break', text: 'Break it: with one head, find a key size that is still under 50% accurate after 500 steps.' },
  ],
  mount({ stage, ui, achieve }) {
    const { color, el, fmt } = ui, hand = handSet(), n = WORDS.length;
    const HEADS = { noun: 'Head 1: which thing?', action: 'Head 2: what happened?' };
    const view = ui.select({ key: 'view', label: 'Vectors', options: [['hand', 'Set by hand'], ['trained', 'Trained']], value: 'hand' }, show);
    // Each view keeps its own panels and control groups; only one is in the page at a time.
    const views = { hand: { panels: [], groups: [] }, trained: { panels: [], groups: [] } };
    const panel = (v, ...a) => { const p = ui.panel(stage, ...a); views[v].panels.push(p); return p; };
    const group = (v, t) => { const x = ui.group(t); views[v].groups.push(x); return x; };

    // ---------- set by hand ----------
    const looks = panel('hand', 'Where each word looks', { wide: true, note: 'Pick a word. Arcs above are head 1, arcs below are head 2. Thicker means more attention.' });
    const work = panel('hand', 'The sum for one word', { wide: true });
    const matrix = panel('hand', 'Every word at once');
    const blend = panel('hand', 'What the word becomes', { note: 'Before: its own value. After: the blend each head hands back.' });
    let g = group('hand', 'Look');
    const word = ui.select({ key: 'word', label: 'Word', options: WORDS.map((w, i) => [i, w]), value: 6, parent: g }, loadWord);
    const head = ui.select({ key: 'head', label: 'Head to inspect', options: [['noun', 'Head 1'], ['action', 'Head 2']], value: 'noun', parent: g }, loadWord);
    const STEPS = ['Score', 'Scale', 'Mask', 'Softmax'];
    const stage4 = ui.select({ key: 'step', label: 'Step shown', options: STEPS.map((s, i) => [i, `${i + 1}. ${s}`]), value: 3, parent: g }, paint);
    g = group('hand', 'Change the rules');
    const temp = ui.slider({ key: 'temp', label: 'Temperature', min: 0.1, max: 10, log: true, value: 1, hint: 'Low: pick one word. High: look everywhere.', parent: g }, paint);
    const scale = ui.toggle({ key: 'scale', label: 'Divide by √d', value: true, parent: g }, paint);
    const causal = ui.toggle({ key: 'causal', label: 'Hide later words (causal mask)', value: false, parent: g }, paint);
    g = group('hand', 'Change the numbers');
    const edit = el('p', { style: 'font-size:13.5px' }); g.append(edit);
    const knobs = (what, tag, at) => DIMS.map((d, c) => ui.slider({ key: `${tag}${c}`, label: `${what}: ${d}`, min: -3, max: 3, step: 0.5, value: at()[c], parent: g }, (v) => { at()[c] = v; paint(); }));
    const W = () => +word.value, qRow = () => hand.Q[head.value][W()], kRow = () => hand.K[W()];
    const qs = knobs('Query', 'q', qRow), ks = knobs('Key', 'k', kRow);
    qs.forEach((s, c) => { qRow()[c] = s.value; }); ks.forEach((s, c) => { kRow()[c] = s.value; }); // numbers from a shared link
    function loadWord() { qs.forEach((s, c) => s.set(qRow()[c], true)); ks.forEach((s, c) => s.set(kRow()[c], true)); paint(); }

    let out = {}, matScale = 1;
    const place = (c, w) => { // word centres and font, spread by word length
      const chars = WORDS.reduce((s, x) => s + x.length, 0), size = Math.min(17, (w - 8 * n) / chars / 0.61), cw = size * 0.61, gap = (w - chars * cw) / n; let x = gap / 2;
      c.font = `${size}px ui-monospace, Menlo, Consolas, monospace`; return WORDS.map((t) => { const m = x + t.length * cw / 2; x += t.length * cw + gap; return { x: m, w: t.length * cw + 8 }; });
    };
    let spots = [];
    const arcs = ui.canvas(looks, { label: 'The sentence, with arcs from the chosen word to the words it attends to', height: (w) => Math.min(330, 150 + w * 0.24), draw(c, w, h) {
      spots = place(c, w); const s = W(), y = h / 2; c.textAlign = 'center'; c.textBaseline = 'middle';
      Object.keys(HEADS).forEach((k, i) => {
        const up = i ? 1 : -1, col = color.cat(i ? 2 : 3); c.strokeStyle = col; c.fillStyle = col;
        out[k].weights[s].forEach((a, j) => {
          if (a < 0.02) return; const x0 = spots[s].x, x1 = spots[j].x, H = Math.min(h / 2 - 34, 26 + Math.abs(x1 - x0) * 0.42); c.globalAlpha = 0.25 + 0.75 * a; c.lineWidth = 1 + a * 13;
          const loop = j === s ? 14 : 0, peak = (y + up * 17) + up * H; c.beginPath(); c.moveTo(x0 - loop, y + up * 17); c.bezierCurveTo(x0 - loop, peak + up * H * .2, x1 + loop, peak + up * H * .2, x1 + loop, y + up * 17); c.stroke();
          c.globalAlpha = 1; if (a >= 0.15) { const f = c.font; c.font = '12px ui-monospace, Menlo, Consolas, monospace'; const ty = y + up * (17 + H * 0.9 + 14 + a * 6), t = `${Math.round(a * 100)}%`; const lx = (x0 + x1) / 2, ly = Math.max(8, Math.min(h - 8, ty)), lw = c.lineWidth; c.lineWidth = 5; c.strokeStyle = color.get('panel'); c.strokeText(t, lx, ly); c.strokeStyle = col; c.lineWidth = lw; c.fillStyle = color.get('ink'); c.fillText(t, lx, ly); c.fillStyle = col; c.font = f; }
        });
      });
      WORDS.forEach((t, j) => { if (j === s) { c.fillStyle = color.get('ink'); c.fillRect(spots[j].x - spots[j].w / 2, y - 14, spots[j].w, 28); } c.fillStyle = color.get(j === s ? 'paper' : 'ink'); c.fillText(t, spots[j].x, y + 1); });
    }, onPointer(e) { if (e.type !== 'down') return; const j = spots.map((p, i) => [Math.abs(p.x - e.x), i]).sort((a, b) => a[0] - b[0])[0]; word.set(j[1]); } });
    looks.append(el('p', { class: 'note', style: 'margin:8px 0 0' }, 'These vectors were set by hand to make the idea visible. No model was trained here.'));
    const scroller = el('div', { style: 'overflow-x:auto', tabindex: 0, role: 'region', 'aria-label': 'Attention worked out for one word' }); work.append(scroller);
    const cellStyle = 'padding:4px 5px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap';
    const matOpts = { label: 'Matrix with a row for each asking word and a column for each word looked at', rows: n, cols: n, rowLabels: WORDS, values: true, height: (w) => Math.min(w * 0.9, 330), get max() { return matScale; } };
    const matNote = el('p', { class: 'note' }); matrix.append(matNote);
    matOpts.onHover = (r) => { if (r >= 0) matNote.textContent = `Row “${WORDS[r]}”: ${rowText(r)}`; else describe(); };
    const mat = ui.heatmap(matrix, matOpts);
    const blendMap = ui.heatmap(blend, { label: 'The word’s own value and the output of each head', rows: 3, cols: 4, rowLabels: ['before', 'head 1', 'head 2'], colLabels: DIMS, values: true, max: 3, height: 170 });
    const sentence = el('p', { style: 'font-size:14.5px;margin-top:10px' }); blend.append(sentence);

    const table = () => ['scores', 'scaled', 'masked', 'weights'][+stage4.value];
    const rowText = (r) => { const w = out[head.value].weights[r], j = w.indexOf(Math.max(...w)); return `most attention on “${WORDS[j]}” (${Math.round(w[j] * 100)}%).`; };
    function describe() { matNote.textContent = ['Raw match between each query (row) and key (column).', 'The same scores after scaling and temperature.', 'Later words are now −∞, if the mask is on.', 'Share of attention, in %. Each row adds up to 100.'][+stage4.value] + ' Columns are the same words, in the same order.'; }
    function paint() {
      for (const k in HEADS) out[k] = attend(hand.Q[k], hand.K, hand.V, { scale: scale.value, causal: causal.value, temperature: temp.value });
      const o = out[head.value], s = W(), q = qRow();
      edit.textContent = `These sliders set “${WORDS[s]}” in head ${head.value === 'noun' ? 1 : 2}. Both heads share the keys.`;
      work.querySelector('h3').textContent = `The sum for “${WORDS[s]}” in head ${head.value === 'noun' ? 1 : 2}`;
      const row = (name, cells, step) => el('tr', step === +stage4.value ? { style: 'background:var(--paper);font-weight:700' } : {}, el('th', { scope: 'row', style: `${cellStyle};text-align:left;font-weight:inherit` }, name), cells.map((c) => el('td', { class: 'mono', style: cellStyle }, c)));
      const num = (v) => (Number.isFinite(v) ? v.toFixed(2).replace('-', '−') : '−∞');
      scroller.replaceChildren(el('p', { class: 'note' }, `Query of “${WORDS[s]}”: ${DIMS.map((d, c) => `${d} ${fmt(q[c])}`).join(', ')}`),
        el('table', { style: 'border-collapse:collapse;font-size:13px;width:100%' },
          el('thead', {}, row('', WORDS)), el('tbody', {},
            row('Key', hand.K.map((k) => k.map((x) => fmt(x)).join(' '))), row('1. Score: query · key', o.scores[s].map(num), 0),
            row(`2. Scale: ÷ ${scale.value ? '√4' : '1'}${Math.abs(temp.value - 1) > 0.005 ? ` ÷ ${fmt(temp.value, 2)}` : ''}`, o.scaled[s].map(num), 1), row('3. Mask', o.masked[s].map(num), 2), row('4. Softmax', o.weights[s].map((x) => `${Math.round(x * 100)}%`), 3))));
      const data = o[table()].flat(); // −∞ is drawn as the strongest blue
      const share = table() === 'weights'; matScale = share ? 100 : Math.max(1e-6, ...data.filter(Number.isFinite).map(Math.abs)); mat.set(data.map((x) => (share ? Math.round(x * 100) : round(x, 1)))); describe();
      const v = hand.V[s], h1 = out.noun.output[s], h2 = out.action.output[s]; blendMap.set([...v, ...h1, ...h2]);
      const best = (a) => { const m = Math.max(...a); return m < 0.25 ? 'nothing in particular' : a.map((x, i) => [x, DIMS[i]]).filter((x) => x[0] > m * 0.6).map((x) => x[1]).join(' and '); };
      sentence.textContent = `After attention, “${WORDS[s]}” carries: ${best(h1)} from head 1, and ${best(h2)} from head 2. The two rows are joined and passed on.`;
      arcs.redraw();
      const it = out.noun.weights[6], original = handSet(), untouched = hand.Q.noun[6].every((x, i) => x === original.Q.noun[6][i]) && hand.K.every((r, i) => r.every((x, c) => x === original.K[i][c]));
      if (it.indexOf(Math.max(...it)) === 4 && it[4] > 0.5) achieve('mouse');
      if (untouched && Math.max(...it) > 0.95) achieve('sharp');
    }

    // ---------- trained ----------
    const cards = panel('trained', 'Which card does it look at?', { wide: true, note: 'It is shown six cards and one letter, and must say the number on that letter’s card. Pick a card to ask about it.' });
    const matchP = panel('trained', 'What it has learned to match', { note: 'Query of each asked letter (row) against the key of each card letter (column). Orange is a match.' });
    const perf = panel('trained', 'Performance');
    g = group('trained', 'Layer');
    const dk = ui.slider({ key: 'dk', label: 'Key size', min: 1, max: 16, step: 1, value: 8, hint: 'Numbers in each query, key and value.', parent: g }, () => reset());
    const heads = ui.select({ key: 'heads', label: 'Heads', options: ['1', '2', '4'], value: '1', parent: g }, () => reset());
    const headNo = ui.slider({ key: 'show', label: 'Head in the match picture', min: 1, max: 4, step: 1, value: 1, parent: g }, () => matchMap && refresh());
    g = group('trained', 'Training');
    const lr = ui.slider({ key: 'lr', label: 'Learning rate', min: 0.0003, max: 0.3, log: true, value: 0.002, parent: g }, (v) => { model.opt.lr = v; });
    const deal = rng(11); let game = makeGame(deal), model, seed = 1, acc = 0, loss = 0, steps = 0, probs = [];
    let cardW = 1;
    const cardCv = ui.canvas(cards, { label: 'Six cards with the share of attention each one gets, and the predicted number', height: 330, draw(c, w) {
      const gap = 8, cw = cardW = (w + gap) / CARDS, H = model.heads, ink = color.get('ink'); c.textAlign = 'center'; c.textBaseline = 'middle';
      game.letters.forEach((l, i) => {
        const x = i * cw, ww = cw - gap, on = i === game.ask;
        c.fillStyle = color.get('paper'); c.fillRect(x, 0, ww, 58); c.strokeStyle = on ? ink : color.get('line'); c.lineWidth = on ? 3 : 1; c.strokeRect(x + 1.5, 1.5, ww - 3, 55);
        c.fillStyle = ink; c.font = 'bold 20px ui-monospace, Menlo, Consolas, monospace'; c.fillText(`${LETTERS[l]}${game.digits[i]}`, x + ww / 2, 30);
        const bw = Math.min(24, (ww - 4) / H - 2); let total = 0;
        for (let k = 0; k < H; k++) { const a = model.att.data[k * CARDS + i]; total += a / H; const bx = x + ww / 2 + (k - (H - 1) / 2) * (bw + 2) - bw / 2; c.fillStyle = color.get('line'); c.fillRect(bx, 66, bw, 84); c.fillStyle = color.cat([3, 2, 4, 5][k]); c.fillRect(bx, 66 + 84 * (1 - a), bw, 84 * a); }
        c.fillStyle = ink; c.font = '12px ui-monospace, Menlo, Consolas, monospace'; c.fillText(`${Math.round(total * 100)}%`, x + ww / 2, 162);
      });
      const guess = probs.indexOf(Math.max(...probs)), truth = game.digits[game.ask], pw = (w + gap) / N;
      c.textAlign = 'left'; c.font = 'bold 14px ui-monospace, Menlo, Consolas, monospace'; c.fillStyle = ink; c.fillText(`${LETTERS[game.letters[game.ask]]}? It says ${guess} ${guess === truth ? '✓' : `✗ (${truth})`}`, 0, 200);
      c.textAlign = 'center'; c.font = '12px ui-monospace, Menlo, Consolas, monospace';
      probs.forEach((p, i) => { const x = i * pw, ww = pw - gap; c.fillStyle = color.get('line'); c.fillRect(x, 220, ww, 70); c.fillStyle = i === truth ? color.get('good') : color.get('muted'); c.fillRect(x, 220 + 70 * (1 - p), ww, 70 * p); c.fillStyle = ink; c.fillText(String(i), x + ww / 2, 302); });
      c.textAlign = 'left'; c.fillStyle = color.get('muted'); c.fillText('Chance it gives each number', 0, 322);
    }, onPointer(e) { if (e.type === 'down' && e.y < 170) { game.ask = Math.max(0, Math.min(CARDS - 1, Math.floor(e.x / cardW))); refresh(); } } });
    const holder = el('div', { style: 'margin-top:10px' }); cards.append(holder);
    ui.buttons([{ label: 'New cards', onClick() { game = makeGame(deal); refresh(); } }, { label: 'Ask the next card', onClick() { game.ask = (game.ask + 1) % CARDS; refresh(); } }], holder);
    const matchMap = ui.heatmap(matchP, { label: 'Learned match between asked letters and card letters', rows: N, cols: N, rowLabels: [...LETTERS].map((l) => `${l}?`), colLabels: [...LETTERS], values: true, height: (w) => Math.min(w, 330) });
    const stats = ui.stats(perf, ['loss', 'accuracy', 'blind guess']); stats.set({ 'blind guess': '13%' });
    const chart = ui.chart(perf, { label: 'Loss and accuracy over training', series: [{ name: 'loss', color: 'ink' }, { name: 'accuracy', color: 'good' }], min: 0, height: 200 });
    function refresh() {
      probs = noGrad(() => [...softmax(model.f([game])).data]); cardCv.redraw(); matchMap.set(model.match(Math.min(headNo.value, model.heads) - 1).map((x) => round(x, 1)));
      stats.set(steps ? { loss, accuracy: `${Math.round(acc * 100)}%` } : { loss: '–', accuracy: '–' });
    }
    function reset() { const H = +heads.value, pick = headNo.el.querySelector('input'); headNo.el.hidden = H === 1; pick.max = H; if (headNo.value > H) headNo.set(H, true);
      model = new Recall({ dk: dk.value, heads: +heads.value, lr: lr.value, seed }); acc = 1 / N; steps = 0; chart.clear(); refresh(); }
    reset();
    const run = ui.trainer({ parent: g, stepsPerFrame: 1, autoplay: false, restart() { seed++; reset(); }, step() {
      const r = model.step(); steps++; loss = r.loss; acc += 0.05 * (r.accuracy - acc); chart.push({ loss, accuracy: acc }); return loss;
    }, onFrame() {
      refresh();
      if (acc >= 0.95) { achieve('learn'); if (dk.value === 2 || dk.value === 3) achieve('small'); }
      if (steps >= 500 && acc < 0.5 && dk.value === 1 && model.heads === 1 && lr.value < 0.05) achieve('break');
    } });

    function show() {
      stage.replaceChildren(...views[view.value].panels);
      for (const v in views) views[v].groups.forEach((x) => { x.hidden = v !== view.value; });
      if (view.value === 'trained') run.play(); else { run.pause(); paint(); }
    }
    paint(); show();
  },
};
